"""Target-linked public source inspection.

If the target *itself* advertises a public source repository (a GitHub link on
its homepage), that repository is a legitimately-discovered, high-information
artifact — often the fastest route to the complete list of server routes. We do
not hard-code any repository; we only follow one the target links to, and we
only read it (unauthenticated GitHub API + raw file fetches, all GET).

The endpoints found here are tagged ``SOURCE_DISCOVERED`` and kept strictly
distinct from live routes. A route in the code is a *claim* about the running
service, not a confirmed observation of it — and where the two disagree is
itself a finding worth handing to the pentester.
"""

from __future__ import annotations

import json
import re
from urllib.parse import urlparse

from . import openapi
from .http import SafeHTTPClient
from .models import Endpoint, Provenance, RunState, version_from_path

# Framework route declarations, method-aware where the framework encodes it.
# FastAPI/NestJS decorators: @app.get("/x") — the decorated function is the handler,
# so no second argument appears on this line.
_DECORATOR_ROUTE = re.compile(
    r"""@\w+\s*\.\s*(get|post|put|delete|patch)\(\s*[`'"]([^`'"]+)[`'"]""", re.I)
# Express/router calls: app.get("/x", handler). Require the handler argument (a
# comma after the path) so a settings getter — app.get("env") — isn't read as a route.
_CALL_ROUTE = re.compile(
    r"""\b(?:app|router)\s*\.\s*(get|post|put|delete|patch)\(\s*[`'"]([^`'"]+)[`'"]\s*,""", re.I)
# Flask: @app.route("/x", methods=[...] / (...)) in any keyword order, possibly
# spanning several lines. Capture the path plus the decorator's remaining
# arguments up to its closing paren (allowing one level of nested parens for a
# methods=(...) tuple), then find methods= within them.
_FLASK_ROUTE = re.compile(
    r"""@\w+\.route\(\s*[`'"]([^`'"]+)[`'"]([^()]*(?:\([^()]*\)[^()]*)*)\)""", re.I)
_FLASK_METHODS = re.compile(r"""methods\s*=\s*[\[\(]([^\]\)]*)[\]\)]""", re.I)
# Django URLconf: path("x/", view), re_path(r"^x/$", view) — method lives in the view.
# The capture keeps the trailing "$" (Django regexes are $-anchored); it is stripped
# with the leading "^" in _extract_routes so "^accounts/$" -> "/accounts/".
_DJANGO_ROUTE = re.compile(r"""(?:re_path|path|url)\(\s*r?[`'"]\^?([^`'"]+?)\$?[`'"]""")
# Spring: @GetMapping("/x"), @PostMapping("/x")
_SPRING_ROUTE = re.compile(
    r"""@(Get|Post|Put|Delete|Patch)Mapping\(\s*[`'"]([^`'"]+)[`'"]""", re.I,
)
_QUOTED = re.compile(r"""[`'"](\w+)[`'"]""")

# Files worth reading, by name/extension. Keeps the tree walk cheap.
_ROUTE_FILE = re.compile(
    r"(rout|url|controller|endpoint|api|view|handler|server|app|main|index)"
    r".*\.(py|js|ts|rb|go|java|php)$"
    r"|\.(ya?ml|json)$",
    re.I,
)
_SPEC_FILE = re.compile(r"(openapi|swagger)", re.I)
# Big, low-signal files a route regex would still match — skip them so the tiny
# fetch budget goes to actual route-defining source, not dependency manifests.
_SKIP_FILE = re.compile(
    r"(package-lock|package\.json|composer\.lock|yarn\.lock|\.min\.|"
    r"node_modules/|vendor/|dist/|build/)", re.I)


def inspect(client: SafeHTTPClient, state: RunState, max_files: int = 8) -> int:
    """Statically inspect any target-advertised GitHub repo; returns new count."""
    repos = state.get_artifacts("source_repo")
    if not repos:
        return 0

    before = len(state.endpoints)
    client.allow_host("api.github.com")
    client.allow_host("raw.githubusercontent.com")

    for repo_url in repos[:2]:  # at most two advertised repos
        owner, repo = _parse_repo(repo_url)
        if not owner:
            continue
        state.note(f"target-linked source repository: {owner}/{repo}")

        meta = _get_json(client, f"https://api.github.com/repos/{owner}/{repo}")
        if not meta:
            continue
        branch = meta.get("default_branch", "main")

        tree = _get_json(
            client,
            f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1",
        )
        files = [
            node["path"]
            for node in (tree or {}).get("tree", [])
            if node.get("type") == "blob" and _ROUTE_FILE.search(node.get("path", ""))
            and not _SKIP_FILE.search(node.get("path", ""))
        ]
        # Prefer spec files, then route-ish files; cap the number we fetch.
        files.sort(key=lambda p: (0 if _SPEC_FILE.search(p) else 1, len(p)))

        fetched = 0
        for path in files:
            if fetched >= max_files or client.budget_remaining() <= 0:
                break
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}"
            resp = client.get(raw_url)  # host is on the allowlist (allow_host above)
            if not (resp.ok and resp.body):
                continue
            fetched += 1
            source_ref = f"{owner}/{repo}:{path}"
            spec = openapi._as_spec(resp.body, resp.content_type)
            if spec is not None:
                # A structured OpenAPI/Swagger document in the source: ingest it
                # via the spec parser so operations carry DOCUMENTED provenance,
                # while also marking SOURCE_DISCOVERED — distinct from a live route.
                openapi._ingest_spec(
                    state, spec, source_url=source_ref, channel="source",
                    provenances=(Provenance.SOURCE_DISCOVERED, Provenance.DOCUMENTED))
                state.note(f"OpenAPI document ingested from source {source_ref}")
            else:
                for method, route in _extract_routes(resp.body):
                    _record(state, method, route, source=source_ref)

    gained = len(state.endpoints) - before
    state.stats.channel_yield("source", gained)
    return gained


def _extract_routes(text: str):
    """Yield distinct (method, path) pairs declared in a source file.

    Method is captured where the framework encodes it in the route declaration
    (FastAPI/Express verbs, Flask ``methods=[...]``, Spring ``@GetMapping``).
    A Flask route with no ``methods=`` defaults to GET, as Flask itself does;
    a route with ``methods=["POST"]`` yields a POST endpoint — which is how the
    dangerous write routes end up correctly recorded as intel rather than GETs.
    """
    raw: list[tuple[str | None, str]] = []

    for method, route in _DECORATOR_ROUTE.findall(text):
        raw.append((method.upper(), route))
    for method, route in _CALL_ROUTE.findall(text):
        raw.append((method.upper(), route))
    for route, decorator_args in _FLASK_ROUTE.findall(text):
        m = _FLASK_METHODS.search(decorator_args)
        methods = [x.upper() for x in _QUOTED.findall(m.group(1))] if m else []
        for method in (methods or ["GET"]):
            raw.append((method, route))
    for route in _DJANGO_ROUTE.findall(text):
        raw.append((None, route))
    for method, route in _SPRING_ROUTE.findall(text):
        raw.append((method.upper(), route))

    seen: set[tuple[str | None, str]] = set()
    for method, route in raw:
        route = route.strip()
        if not route.startswith("/"):
            route = "/" + route
        route = route.rstrip("$").replace("//", "/")
        if not _plausible_route(route):
            continue
        key = (method, route)
        if key not in seen:
            seen.add(key)
            yield method, route


def _normalize_params(path: str) -> str:
    """Canonicalize framework path parameters to ``{name}`` form.

    Source code uses Flask-style ``<int:user_id>`` / ``<account_number>`` (and
    ``:id``), while an OpenAPI document uses ``{user_id}``. Normalizing to one
    form lets the same logical route from both channels merge into a single
    endpoint carrying both provenances, instead of appearing twice.
    """
    path = re.sub(r"<(?:[^:>]+:)?([^>]+)>", r"{\1}", path)   # <int:user_id> -> {user_id}
    path = re.sub(r"/:([A-Za-z_]\w*)", r"/{\1}", path)        # /:id -> /{id}
    return path


def _record(state: RunState, method: str | None, route: str, source: str) -> None:
    route = _normalize_params(route)
    low = route.lower()
    if "graphql" in low:
        category = "graphql"
    elif re.search(r"/(api|v\d)\b", low):
        category = "rest-api"
    else:
        category = "unknown"
    ep = Endpoint(
        method=method or "GET",
        path=route,
        category=category,
        confidence=0.5,
        api_version=version_from_path(route),
    )
    ep.mark("source", Provenance.SOURCE_DISCOVERED)
    ep.add_evidence(f"route declared in source {source}")
    # Provenance encodes state (source vs runtime); avoid temporal notes that go
    # stale once a route is later confirmed at runtime.
    if method is None:
        # Django URLconf carries no verb — it lives in the class/function view — so
        # this is a GET *candidate*, not a confirmed GET route. Flag the uncertainty
        # rather than presenting an assumed verb as fact.
        ep.notes.append("HTTP method not declared in the URLconf (defined in the "
                        "view); listed as a GET candidate")
    elif method.upper() not in ("GET", "HEAD", "OPTIONS"):
        ep.notes.append("state-changing operation: recorded as intel, never invoked")
    state.add(ep)


def _plausible_route(route: str) -> bool:
    if len(route) < 2 or " " in route or route.count("/") > 8:
        return False
    if re.search(r"\.(png|jpg|css|js|svg|ico|md|txt)$", route, re.I):
        return False
    return True


def _parse_repo(url: str):
    parts = urlparse(url).path.strip("/").split("/")
    if len(parts) >= 2 and parts[0] and parts[1]:
        return parts[0], parts[1].replace(".git", "")
    return None, None


def _get_json(client: SafeHTTPClient, url: str):
    resp = client.get(url)  # api.github.com is on the allowlist (allow_host above)
    if not (resp.ok and resp.body):
        return None
    try:
        return json.loads(resp.body)
    except ValueError:
        return None
