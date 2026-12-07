"""Client-side JavaScript analysis.

Single-page apps leak their API surface in the bundle: ``fetch()`` targets,
Axios calls, and base-URL constants. Reading the JS the site already shipped to
our browser is passive with respect to the *API* — we only download static
assets the page told us to load — yet it routinely reveals routes that never
appear in the rendered HTML.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from .http import SafeHTTPClient
from .models import Endpoint, Provenance, RunState, version_from_path

# Each pattern is tagged by the verb it implies. "axios"/"fetch-verb" carry an
# explicit method; "fetch" (no options) and "literal" are GET-by-default and only
# become a GET endpoint if no call site gave that same path an explicit verb.
# The brace body of a fetch/axios options object, allowing one level of nesting
# (so `{ headers: {...}, method: 'POST' }` is still matched past the inner object).
_OPTS = r"""\{(?:[^{}]|\{[^{}]*\})*?"""
_PATTERNS = [
    # fetch('/x', { ...opts..., method: 'POST' }) — capture the declared method.
    # The key may be quoted ({"method": "POST"}) or bare ({ method: 'POST' }).
    ("fetch-verb", re.compile(
        r"""fetch\(\s*[`'"]([^`'"]+)[`'"]\s*,\s*""" + _OPTS +
        r"""["']?method["']?\s*:\s*[`'"](get|post|put|delete|patch)[`'"]""", re.I)),
    ("fetch", re.compile(r"""fetch\(\s*[`'"]([^`'"]+)[`'"]""")),
    ("axios", re.compile(
        r"""axios\s*\.\s*(get|post|put|delete|patch|request)\(\s*[`'"]([^`'"]+)[`'"]""",
        re.I)),
    # axios({url, method}) / axios.request({url, method}) — a config-object call.
    ("axios-config", re.compile(
        r"""axios\s*(?:\.\s*request\s*)?\(\s*(\{(?:[^{}]|\{[^{}]*\})*\})""", re.I)),
    ("literal", re.compile(r"""["']?(?:url|baseURL|endpoint|apiUrl|path)["']?\s*[:=]\s*[`'"]([^`'"]+)[`'"]""", re.I)),
    ("literal", re.compile(r"""[`'"](/(?:api|rest|graphql|v\d)[A-Za-z0-9_\-./{}:%]*)[`'"]""")),
]

# A candidate path is "interesting" if it looks like an application/API route
# rather than a static asset or a template fragment.
_API_PATH = re.compile(
    r"^/(?:api|rest|graphql|v\d|auth|admin|internal|users?|accounts?|"
    r"transactions?|transfer|balance|login|logout|register|profile|"
    r"payments?|cards?|statements?|loans?)\b",
    re.I,
)
_STATIC = re.compile(r"\.(?:js|css|png|jpe?g|svg|gif|ico|woff2?|map)(?:$|\?)", re.I)


def analyze(client: SafeHTTPClient, state: RunState,
            inline_sources: list[str] | None = None, max_bundles: int = 6) -> int:
    """Extract API paths from JS bundles + any inline scripts; returns new count."""
    before = len(state.endpoints)

    texts: list[tuple[str, str]] = []  # (origin_label, source_text)
    # Inline <script> bodies the crawler collected, plus any passed directly.
    for text in list(state.inline_scripts) + list(inline_sources or []):
        if text:
            texts.append(("inline <script>", text))

    for url in state.get_artifacts("js")[:max_bundles]:
        if client.budget_remaining() <= 0:
            break
        resp = client.get(url)
        if resp.ok and resp.body:
            texts.append((urlparse(url).path or url, resp.body))

    explicit: dict[tuple[str, str], str] = {}   # verb from a call site -> origin
    inferred_get: dict[str, str] = {}           # bare-URL GET-by-default path -> origin
    for origin, text in texts:
        exp, inf = _harvest_raw(text, client.host)
        for mp in exp:
            explicit.setdefault(mp, origin)
        for p in inf:
            inferred_get.setdefault(p, origin)

    verbed = {p for (m, p) in explicit if m != "GET"}
    explicit_get_paths = {p for (m, p) in explicit if m == "GET"}

    def _record(method: str, path: str, origin: str, note: str) -> None:
        ep = Endpoint(
            method=method, path=path,
            category="rest-api" if _API_PATH.match(path) else "unknown",
            confidence=0.55, api_version=version_from_path(path),
        )
        ep.mark("javascript", Provenance.CLIENT_DISCOVERED)
        ep.add_evidence(f"referenced in client JS ({origin}, {note})")
        state.add(ep)

    recorded = 0
    # 1) Explicit call-site verbs — including an explicit GET (axios.get) — are real
    #    operations and are always recorded. GET /items and POST /items co-exist.
    for (method, path), origin in sorted(explicit.items(), key=lambda kv: kv[0][0] == "GET"):
        if recorded >= 80:
            state.note("javascript: candidate cap (80) reached; extraction truncated")
            break
        _record(method, path, origin, method)
        recorded += 1

    # 2) Bare-URL GET-by-default references. If the same path already has an explicit
    #    verb (a write, or an explicit GET) it's covered; otherwise a GET reference to
    #    a known write route is the client hitting it by URL (attach provenance there),
    #    and anything else is a genuine GET endpoint.
    for path, origin in inferred_get.items():
        if recorded >= 80:
            break
        if path in verbed or path in explicit_get_paths:
            continue
        write_ep = next((e for e in state.endpoint_list()
                         if e.path == path
                         and (e.method or "GET") not in ("GET", "HEAD", "OPTIONS")), None)
        if write_ep is not None:
            write_ep.mark("javascript", Provenance.CLIENT_DISCOVERED)
            write_ep.add_evidence(f"referenced in client JS ({origin}, as a bare URL)")
            continue
        _record("GET", path, origin, "bare URL")
        recorded += 1

    gained = len(state.endpoints) - before
    state.stats.channel_yield("javascript", gained)
    return gained


def _harvest_raw(text: str, host: str) -> tuple[set[tuple[str, str]], set[str]]:
    """Split a JS text's references into two sets:

    * ``explicit`` -- ``(method, path)`` where the call site names a verb, INCLUDING
      an explicit GET (``axios.get(...)``, ``fetch(..., {method: 'get'})``). These
      are real operations and must not be suppressed by a co-existing write method.
    * ``inferred_get`` -- paths that only *default* to GET (a plain ``fetch`` or a
      bare URL literal), which the caller may drop if the path is verbed elsewhere.
    """
    explicit: set[tuple[str, str]] = set()
    inferred_get: set[str] = set()
    for kind, pattern in _PATTERNS:
        for match in pattern.findall(text):
            explicit_verb = True
            if kind == "axios":
                method, raw = match[0].upper(), match[1]
            elif kind == "fetch-verb":
                raw, method = match[0], match[1].upper()
            elif kind == "axios-config":
                obj = match if isinstance(match, str) else match[-1]
                um = re.search(r"""["']?\burl\b["']?\s*:\s*[`'"]([^`'"]+)[`'"]""", obj, re.I)
                if not um:
                    continue
                raw = um.group(1)
                mm = re.search(r"""["']?\bmethod\b["']?\s*:\s*[`'"](get|post|put|delete|patch)[`'"]""", obj, re.I)
                if mm:
                    method = mm.group(1).upper()
                else:
                    method, explicit_verb = "GET", False
            else:  # "fetch" (no options) / "literal" — GET by default (inferred)
                method, raw, explicit_verb = "GET", (match if isinstance(match, str) else match[-1]), False
            path = _to_path(raw, host)
            if not (path and _keep(path)):
                continue
            if explicit_verb:
                explicit.add((method, path))
            else:
                inferred_get.add(path)
    return explicit, inferred_get


def _harvest(text: str, host: str) -> set[tuple[str, str]]:
    """Resolved ``(method, path)`` set: explicit verbs plus each inferred GET that no
    call site gave a write verb (a bare GET twin of a POST is dropped)."""
    explicit, inferred_get = _harvest_raw(text, host)
    verbed = {p for (m, p) in explicit if m != "GET"}
    return explicit | {("GET", p) for p in inferred_get if p not in verbed}


def _to_path(raw: str, host: str) -> str | None:
    raw = raw.strip()
    if not raw or raw.startswith(("data:", "blob:", "mailto:", "tel:", "#")):
        return None
    # Absolute or protocol-relative ("//host/path") — resolve the host and keep the
    # path only if it's same-origin. A protocol-relative URL must NOT fall through
    # to the "/"-prefixed branch, which would return "//host/path" verbatim.
    if raw.startswith(("http://", "https://", "//")):
        parsed = urlparse(raw if raw.startswith("http") else "https:" + raw)
        h = (parsed.hostname or "").lower()
        # Same host, or its www<->apex canonical variant (both are in scope).
        variant = h[4:] if h.startswith("www.") else "www." + h
        if h != host and variant != host:
            return None  # third-party API (analytics, CDNs) — out of scope
        return parsed.path + (("?" + parsed.query) if parsed.query else "")
    if raw.startswith("/"):
        return raw.split("#")[0]
    # A bare, browser-relative API call (fetch('api/accounts')) resolves same-origin;
    # treat an api-shaped relative path as root-relative rather than dropping it.
    if re.match(r"(?:api|rest|graphql|v\d+)/", raw, re.I):
        return "/" + raw.split("#")[0]
    return None


def _keep(path: str) -> bool:
    if _STATIC.search(path):
        return False
    if len(path) < 2 or path in ("/", "/#"):
        return False
    # Keep obvious API routes, or anything with a path parameter placeholder.
    return bool(_API_PATH.match(path)) or "{" in path or ":" in path or "/api" in path.lower()
