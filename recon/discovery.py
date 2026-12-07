"""Passive/active discovery from the live target.

These are the deterministic, high-information channels we reach for *before*
anything resembling a wordlist: fingerprint the homepage, follow the links and
scripts it actually gives us, and read the handful of conventional metadata
files a well-behaved server publishes (robots, sitemap, security.txt).

Everything here only ever issues GET/HEAD through :class:`SafeHTTPClient`, and
every endpoint it records carries the evidence that produced it.
"""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlparse

from .http import SafeHTTPClient, Response
from .models import Endpoint, Provenance, RunState, runtime_provenance_for

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover - dependency is declared in requirements
    BeautifulSoup = None


# Cookie-name -> stack hint. A cheap, reliable fingerprinting signal.
_COOKIE_HINTS = {
    "phpsessid": "PHP",
    "laravel_session": "Laravel (PHP)",
    "ci_session": "CodeIgniter (PHP)",
    "connect.sid": "Express/Node.js",
    "sessionid": "Django (Python)",
    "csrftoken": "Django (Python)",
    "jsessionid": "Java (servlet)",
    "asp.net_sessionid": "ASP.NET",
    "_rails_session": "Ruby on Rails",
    "flask": "Flask (Python)",
    "session": "generic-session",
}

# Extensions we treat as static assets: worth recording, not worth crawling.
_STATIC_EXT = re.compile(
    r"\.(?:png|jpe?g|gif|svg|ico|webp|css|woff2?|ttf|eot|map|mp4|webm|pdf|zip)(?:$|\?)",
    re.I,
)
_JS_EXT = re.compile(r"\.js(?:$|\?)", re.I)

# Anything that smells like an API/spec reference we want to chase later.
_SPEC_HINTS = re.compile(
    r"(swagger|openapi|api-docs|redoc|graphql|\.well-known)", re.I
)


def fingerprint(client: SafeHTTPClient, state: RunState) -> Response:
    """GET the homepage and derive a technology fingerprint from the response."""
    resp = client.get("/")
    fp: dict = {
        "status": resp.status,
        "final_url": resp.final_url,
        "server": resp.header("server"),
        "x_powered_by": resp.header("x-powered-by"),
        "content_type": resp.content_type,
        "hints": [],
        "title": None,
    }

    hints: list[str] = []
    if resp.header("server"):
        hints.append(f"Server: {resp.header('server')}")
    if resp.header("x-powered-by"):
        hints.append(f"X-Powered-By: {resp.header('x-powered-by')}")

    # Set-Cookie names are a strong, low-cost framework tell.
    set_cookie = resp.header("set-cookie").lower()
    for needle, tech in _COOKIE_HINTS.items():
        if needle in set_cookie:
            hints.append(tech)

    # Common security / proxy headers worth noting for the pentester.
    for h in ("via", "cf-ray", "x-amz-cf-id", "x-cache", "x-frame-options"):
        if resp.header(h):
            fp.setdefault("notable_headers", {})[h] = resp.header(h)
    if "cf-ray" in resp.headers or "cloudflare" in resp.header("server").lower():
        hints.append("Cloudflare (CDN/WAF)")

    if resp.body and BeautifulSoup is not None and "html" in resp.content_type:
        soup = BeautifulSoup(resp.body, "html.parser")
        if soup.title and soup.title.string:
            fp["title"] = soup.title.string.strip()[:200]
        gen = soup.find("meta", attrs={"name": "generator"})
        if gen and gen.get("content"):
            hints.append(f"generator: {gen['content']}")

    fp["hints"] = _dedupe(hints)
    state.fingerprint = fp

    # The homepage itself is an endpoint (and our first runtime observation).
    home = Endpoint(method="GET", path=_path_of(resp.url), category="page", confidence=0.9)
    hint_ev = "; ".join(fp["hints"][:4])
    if resp.final_url and client.normalize(resp.final_url) != client.normalize(resp.url):
        # "/" redirected: the final status is the destination's, not the homepage's.
        # Record "/" as present but don't claim that 200, and read a login redirect
        # as an auth boundary rather than a public, unauthenticated homepage.
        dest = _path_of(resp.final_url)
        home.mark("fingerprint", Provenance.RUNTIME_CONFIRMED)
        home.add_evidence(f"GET / -> redirect to {dest} (home's own status not observed); {hint_ev}")
        home.notes.append(f"redirects to {dest}")
        if _LOGIN_PATH.search(dest):
            home.auth = "likely-authenticated"
    elif resp.status in (429, 503):
        # Transient throttle/unavailable — don't fix it as the homepage's status.
        home.add_evidence(f"GET / -> {resp.status} (transient; home's own status not observed); {hint_ev}")
    else:
        home.status = resp.status
        home.content_type = resp.content_type or None
        home.mark("fingerprint", runtime_provenance_for(resp.status))
        home.add_evidence(f"GET / -> {resp.status}; {hint_ev}")
    state.add(home)
    return resp


def crawl(client: SafeHTTPClient, state: RunState, seed: Response,
          max_pages: int = 20, max_depth: int = 2) -> int:
    """Bounded, same-scope BFS. Records links/forms/scripts as endpoints/artifacts.

    Returns the number of endpoints newly discovered by this channel.
    """
    if BeautifulSoup is None:
        return 0

    before = len(state.endpoints)
    seen_pages: set[str] = set()
    queue: list[tuple[str, str, int]] = []  # (url, html, depth)

    if seed.ok and "html" in seed.content_type and seed.body:
        seen_pages.add(client.normalize(seed.url))
        # Resolve relative links against where the body actually came from — the
        # final URL after any redirects — not the originally requested one.
        queue.append((seed.final_url or seed.url, seed.body, 0))

    pages_fetched = 0
    # Drain the queue fully — extraction of an already-fetched page costs nothing,
    # so even the last page (whether the max_pages or the request budget ran out)
    # is still parsed for links. New fetches below are bounded by both caps.
    while queue:
        url, html, depth = queue.pop(0)
        links, forms, scripts = _extract(client, state, url, html)

        # A form action or script src can point off-origin (a third-party POST
        # collector, a CDN bundle); only record same-scope ones as target endpoints.
        for form in forms:
            if client.in_scope(client.normalize(form["action"])):
                _record_form(state, form)
        for script in scripts:
            if client.in_scope(client.normalize(script)):
                _record_script(state, script)

        for link in links:
            norm = client.normalize(link)
            # An off-site link (an advertised GitHub repo, a social profile) is
            # surfaced as an artifact by _extract, not recorded as a local route.
            if not client.in_scope(norm):
                continue
            # Record the *normalized* URL so a "/api//x" href keys the same route
            # as "/api/x" from another channel, instead of a non-merging duplicate.
            ep = _record_link(state, norm)
            # Decide whether to descend: HTML-ish, unseen, within depth.
            if (
                depth < max_depth
                and norm not in seen_pages
                and not _STATIC_EXT.search(norm)
                and not _JS_EXT.search(norm)
                # Bound by pages actually fetched. A queued page is already counted
                # in pages_fetched, so adding len(queue) would double-count and halve
                # the real crawl breadth.
                and pages_fetched < max_pages
                and client.budget_remaining() > 0
            ):
                seen_pages.add(norm)
                resp = client.get(norm)
                pages_fetched += 1
                if ep is not None:
                    _record_crawl_result(client, ep, norm, resp)
                if resp.ok and "html" in resp.content_type and resp.body:
                    queue.append((resp.final_url or resp.url, resp.body, depth + 1))

    gained = len(state.endpoints) - before
    state.stats.channel_yield("crawl", gained)
    return gained


def well_known(client: SafeHTTPClient, state: RunState) -> int:
    """Read robots.txt, sitemap.xml and security.txt — cheap, high-signal metadata."""
    before = len(state.endpoints)

    robots = client.get("/robots.txt")
    if robots.ok and robots.body and "html" not in robots.content_type:
        state.note("robots.txt present")
        for path, kind in _parse_robots(robots.body):
            if kind == "sitemap":
                state.artifact("sitemap_url", client.normalize(path))
                continue
            ep = Endpoint(method="GET", path=_path_of(client.normalize(path)),
                          confidence=0.6)
            ep.mark("robots", Provenance.DOCUMENTED)
            ep.add_evidence(f"referenced in robots.txt ({kind})")
            state.add(ep)

    # Sitemaps: the advertised one(s), then the conventional location.
    sitemaps = list(state.get_artifacts("sitemap_url")) or [client.normalize("/sitemap.xml")]
    for sm in sitemaps[:2]:
        resp = client.get(sm)
        if resp.ok and resp.body and ("xml" in resp.content_type or "<urlset" in resp.body):
            for loc in _parse_sitemap(resp.body):
                if not client.in_scope(client.normalize(loc)):
                    continue
                ep = Endpoint(method="GET", path=_path_of(client.normalize(loc)),
                              confidence=0.6)
                ep.mark("sitemap", Provenance.DOCUMENTED)
                ep.add_evidence("listed in sitemap.xml")
                state.add(ep)

    sec = client.get("/.well-known/security.txt")
    if sec.ok and sec.body and "html" not in sec.content_type:
        state.note("security.txt present: " + _first_line(sec.body))

    gained = len(state.endpoints) - before
    state.stats.channel_yield("well_known", gained)
    return gained


# ---------------------------------------------------------------------------
# HTML extraction helpers
# ---------------------------------------------------------------------------

_LOGIN_PATH = re.compile(r"/(login|signin|sign-in|auth|sso|account/login)\b", re.I)


def _record_crawl_result(client: SafeHTTPClient, ep, requested: str, resp) -> None:
    """Attach a crawl observation to its endpoint, honestly handling redirects.

    If the request redirected elsewhere, the final status belongs to the
    *destination*, not to this path — assigning e.g. a login page's 200 to a
    protected route would misclassify it as a public, unauthenticated page. So we
    record the route as present (it responded, then redirected) but leave its own
    status unobserved, and read a redirect to a login/auth path as an auth boundary.
    """
    redirected = resp.final_url and client.normalize(resp.final_url) != requested
    if redirected:
        dest = _path_of(resp.final_url)
        ep.mark("crawl", Provenance.RUNTIME_CONFIRMED)  # it exists; it responded with a redirect
        ep.add_evidence(f"crawled -> redirect to {dest} (route's own status not observed)")
        ep.notes.append(f"redirects to {dest}")
        if _LOGIN_PATH.search(dest):
            ep.auth = "likely-authenticated"
            ep.add_evidence("redirects to a login/auth path: authentication boundary")
    elif resp.status in (429, 503):
        # A throttle/unavailable is not the route's real state — leave `status`
        # unobserved (as the confirmation pass does) so the route can still be
        # re-probed and isn't reported with a transient 429/503 as its status.
        ep.add_evidence(f"crawled -> {resp.status} (transient; route's own status not observed)")
    else:
        ep.status = resp.status
        ep.content_type = resp.content_type or None
        ep.mark("crawl", runtime_provenance_for(resp.status))
        ep.add_evidence(f"crawled -> {resp.status}")


def _extract(client: SafeHTTPClient, state: RunState, base_url: str, html: str):
    """Pull (links, forms, scripts) out of one HTML document.

    Inline ``<script>`` bodies are captured onto ``state`` for the JS channel to
    analyse — SPAs often call ``fetch()``/``axios`` from inline scripts, not only
    from external bundles, so ignoring them misses that part of the API surface.
    """
    soup = BeautifulSoup(html, "html.parser")
    links, forms, scripts = [], [], []

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href and not href.startswith(("mailto:", "tel:", "javascript:", "#")):
            links.append(urljoin(base_url, href))

    for form in soup.find_all("form"):
        action = urljoin(base_url, (form.get("action") or base_url).strip())
        method = (form.get("method") or "GET").upper()
        inputs = [i.get("name") for i in form.find_all(("input", "select", "textarea"))
                  if i.get("name")]
        forms.append({"action": action, "method": method, "inputs": inputs})

    for s in soup.find_all("script"):
        if s.get("src"):
            scripts.append(urljoin(base_url, s["src"].strip()))
        elif s.string:
            state.add_inline_script(s.string)

    # Surface API/spec-looking links as artifacts and record source repos.
    for url in links + scripts:
        _surface_artifact(client, state, base_url, url)

    return links, forms, scripts


def _surface_artifact(client: SafeHTTPClient, state: RunState, base_url: str, url: str) -> None:
    host = (urlparse(url).hostname or "").lower()
    if (host == "github.com" or host.endswith(".github.com")) and url.count("/") >= 4:
        # A target-advertised source repository — a high-value artifact. Match the
        # host exactly so a look-alike like github.com.evil.example isn't followed.
        state.artifact("source_repo", url)
    if _SPEC_HINTS.search(url):
        state.artifact("spec_hint", client.normalize(url))
    if _JS_EXT.search(url) and client.in_scope(client.normalize(url)):
        state.artifact("js", client.normalize(url))


def _record_link(state: RunState, url: str) -> Endpoint | None:
    parsed = urlparse(url)
    path = parsed.path + (("?" + parsed.query) if parsed.query else "")
    if not path:
        return None
    category = "static-asset" if _STATIC_EXT.search(url) else "unknown"
    ep = Endpoint(method="GET", path=path, category=category, confidence=0.5)
    ep.mark("crawl", Provenance.CLIENT_DISCOVERED)
    ep.add_evidence("linked from crawled HTML")
    return state.add(ep)


def _record_form(state: RunState, form: dict) -> None:
    parsed = urlparse(form["action"])
    path = (parsed.path or "/") + (("?" + parsed.query) if parsed.query else "")
    ep = Endpoint(method=form["method"], path=path, category="form-endpoint",
                  confidence=0.7)
    ep.mark("crawl", Provenance.CLIENT_DISCOVERED)
    detail = f"HTML form ({form['method']})"
    if form["inputs"]:
        detail += f"; fields: {', '.join(form['inputs'][:8])}"
    ep.add_evidence(detail)
    if form["method"] not in ("GET", "HEAD", "OPTIONS"):
        ep.notes.append("state-changing form: recorded as intel, never submitted")
    state.add(ep)


def _record_script(state: RunState, url: str) -> None:
    path = urlparse(url).path
    if not path:
        return
    ep = Endpoint(method="GET", path=path, category="static-asset", confidence=0.6)
    ep.mark("crawl", Provenance.CLIENT_DISCOVERED)
    ep.add_evidence("script referenced by page")
    state.add(ep)


# ---------------------------------------------------------------------------
# metadata-file parsing
# ---------------------------------------------------------------------------

def _parse_robots(text: str):
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower()
        value = value.strip()
        if not value:
            continue
        if key in ("disallow", "allow"):
            yield value, key
        elif key == "sitemap":
            yield value, "sitemap"


def _parse_sitemap(text: str):
    return re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", text, re.I)


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------

def _path_of(url: str) -> str:
    parsed = urlparse(url)
    return (parsed.path or "/") + (("?" + parsed.query) if parsed.query else "")


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for x in items:
        if x and x not in out:
            out.append(x)
    return out


def _first_line(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line[:120]
    return ""
