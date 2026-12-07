"""OpenAPI / Swagger discovery and parsing, plus lightweight GraphQL detection.

A machine-readable API description is the single highest-value artifact a recon
run can find: it hands us paths, methods, parameters and — crucially — the
declared authentication requirements, all without guessing. We follow spec
links surfaced by other channels first, and only fall back to a *small*,
conventional set of well-known spec locations.

Write operations declared in a spec (POST/PUT/DELETE/PATCH) are recorded as
attack-surface intelligence. They are never invoked: knowing an operation
exists is not permission to execute it.
"""

from __future__ import annotations

import json
from urllib.parse import urljoin, urlparse

from .http import SafeHTTPClient
from .models import Endpoint, Provenance, RunState, has_object_id_segment, version_from_path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

# Conventional spec locations. Deliberately short — this is a fallback, not a
# wordlist, and it only runs when no spec was surfaced from crawling/JS.
WELL_KNOWN_SPECS = (
    "/openapi.json",
    "/swagger.json",
    "/v2/api-docs",
    "/v3/api-docs",
    "/api/openapi.json",
    "/api-docs",
    "/swagger/v1/swagger.json",
)

_HTTP_METHODS = ("get", "post", "put", "delete", "patch", "options", "head")

# Conventional Swagger-UI / Redoc pages. These are HTML that *embeds* the spec
# URL in its JavaScript, so we fetch them and read the inline config.
DOC_UI_PAGES = ("/api/docs/", "/api/docs", "/docs", "/docs/", "/swagger",
                "/swagger-ui/", "/redoc")


def discover_and_parse(client: SafeHTTPClient, state: RunState) -> int:
    """Find and parse an OpenAPI document; return endpoints newly discovered."""
    before = len(state.endpoints)

    # 0) Read Swagger/Redoc UI pages for a spec URL advertised only in their
    #    inline JS (e.g. user_config = {"url": "/static/openapi.json"}). No link
    #    or script src exposes it, so this is the evidence-derived pivot the
    #    plain URL-hint scan misses. Crawled docs pages are cache hits here.
    for doc in DOC_UI_PAGES:
        if client.budget_remaining() <= 0:
            break
        resp = client.get(doc)
        if resp.ok and "html" in resp.content_type and resp.body:
            base = resp.final_url or resp.url
            for ref in _spec_refs_in_html(resp.body):
                # Resolve a relative ref ("openapi.json") against the docs page URL,
                # as a browser would — not against the site root.
                full = client.normalize(urljoin(base, ref))
                if state.artifact("spec_hint", full):
                    state.note(f"OpenAPI spec URL {ref} extracted from {doc} Swagger config")

    # Work a growing list: evidence-derived hints first, then a few conventional
    # locations. A spec URL surfaced *while* processing (a docs page that points at
    # the real spec) is enqueued and handled in this same pass, not dropped.
    worklist: list[str] = []
    seen: set[str] = set()
    hint_urls: set[str] = set()

    def _enqueue(u: str, *, is_hint: bool) -> None:
        if u and u not in seen:
            seen.add(u)
            worklist.append(u)
        if is_hint:
            hint_urls.add(u)

    for hint in state.get_artifacts("spec_hint"):
        _enqueue(hint, is_hint=True)
    for path in WELL_KNOWN_SPECS:
        _enqueue(client.normalize(path), is_hint=False)

    parsed_any = False
    i = 0
    while i < len(worklist):
        url = worklist[i]
        i += 1
        if client.budget_remaining() <= 0:
            break
        # Once a spec is parsed, stop probing the speculative well-known list
        # (evidence-derived hints are still all followed).
        if parsed_any and url not in hint_urls:
            break
        resp = client.get(url)
        spec = _as_spec(resp.body, resp.content_type) if resp.ok else None
        if spec is None:
            # A Swagger-UI/Redoc HTML page points at the real spec — chase it,
            # resolving relative refs against the page URL, and follow it this pass.
            if resp.ok and "html" in resp.content_type and resp.body:
                base = resp.final_url or resp.url
                for ref in _spec_refs_in_html(resp.body):
                    full = client.normalize(urljoin(base, ref))
                    if state.artifact("spec_hint", full):
                        _enqueue(full, is_hint=True)
            continue
        _ingest_spec(state, spec, source_url=url)
        parsed_any = True

    gained = len(state.endpoints) - before
    state.stats.channel_yield("openapi", gained)
    return gained


def detect_graphql(client: SafeHTTPClient, state: RunState) -> int:
    """Note a GraphQL surface if one responds, without issuing any query."""
    before = len(state.endpoints)
    for path in ("/graphql", "/api/graphql", "/v1/graphql"):
        if client.budget_remaining() <= 0:
            break
        resp = client.get(path)  # a bare GET; we never send a query/mutation
        body = (resp.body or "").lower()
        # A 404/miss (or a transient throttle) means nothing is served here — even
        # if its "not found" body happens to contain the word "graphql". Require a
        # routed response before trusting any GraphQL signal in the body.
        routed = resp.status is not None and resp.status not in (404, 429, 500, 502, 503, 504)
        looks_graphql = (
            "graphql" in body
            or "graphiql" in body
            # a GET on a GraphQL POST endpoint typically 400/405s asking for a query
            or (resp.status in (400, 405) and "query" in body)
        )
        if routed and (looks_graphql or "graphql" in resp.header("content-type")):
            # The GET response confirms a GraphQL *surface* exists, but that status
            # is a GET observation — not the POST route's own status, which we
            # never issue. Record it as evidence and leave the route's status unset.
            ep = Endpoint(method="POST", path=path, category="graphql", confidence=0.7)
            ep.mark("graphql", Provenance.RUNTIME_CONFIRMED)
            if resp.status in (401, 403):
                ep.auth = "likely-authenticated"
            ep.add_evidence(f"GraphQL surface present: GET {path} -> {resp.status} "
                            f"(POST method status not observed)")
            ep.notes.append("introspection not attempted (recon-only)")
            state.add(ep)
    gained = len(state.endpoints) - before
    state.stats.channel_yield("graphql", gained)
    return gained


# ---------------------------------------------------------------------------
# spec ingestion
# ---------------------------------------------------------------------------

def _ingest_spec(state: RunState, spec: dict, source_url: str, *,
                 channel: str = "openapi",
                 provenances: tuple = (Provenance.DOCUMENTED,)) -> None:
    version_label = spec.get("openapi") or spec.get("swagger") or "unknown"
    info = spec.get("info", {}) if isinstance(spec.get("info"), dict) else {}
    # This is the *document* version (e.g. "1.0.0"), NOT a per-route API version.
    # Only path segments like /v1/ /v2/ mark a route as versioned, so it is not
    # assigned to every operation (that would falsely flag 39 routes as versioned).
    doc_version = info.get("version")

    base_path = _server_base_path(spec)
    # A runtime-fetched spec whose server points at a *different* host is describing
    # another service — flag those operations so they aren't taken as target routes.
    # (Source specs carry dev-placeholder servers like localhost, so skip the check.)
    server_host = _server_host(spec)
    target_variants = {state.host, _www_variant(state.host)}
    external_host = (channel != "source" and server_host
                     and server_host not in target_variants)
    global_security = spec.get("security")
    state.note(f"OpenAPI {version_label} document parsed from {source_url}"
               + (f" (doc v{doc_version})" if doc_version else ""))

    paths = spec.get("paths")
    if not isinstance(paths, dict):
        return

    for raw_path, item in paths.items():
        if not isinstance(item, dict):
            continue
        shared_params = item.get("parameters", [])
        full_path = _join(base_path, raw_path)
        for method in _HTTP_METHODS:
            operation = item.get(method)
            if not isinstance(operation, dict):
                continue
            security = operation.get("security", global_security)
            requires_auth = _requires_auth(security)
            params = _param_names(shared_params) + _param_names(operation.get("parameters", []))
            # Use the same object-id segment test as the classifier so a versioned
            # template like /v{version}/ is not mislabelled IDOR-shaped.
            has_id = has_object_id_segment(full_path) or any(
                p.lower() in ("id", "account", "accountid", "userid") for p in params
            )

            ep = Endpoint(
                method=method.upper(),
                path=full_path,
                category="graphql" if "graphql" in full_path.lower() else "rest-api",
                auth="likely-authenticated" if requires_auth else "unauthenticated",
                confidence=0.85,
                api_version=version_from_path(full_path),
            )
            for prov in provenances:
                ep.mark(channel, prov)
            summary = operation.get("summary") or operation.get("operationId") or ""
            evidence = f"declared in OpenAPI ({method.upper()} {full_path})"
            if summary:
                evidence += f": {summary[:80]}"
            ep.add_evidence(evidence)
            if requires_auth:
                ep.add_evidence(f"security: {_describe_security(security)}")
            if params:
                ep.notes.append("params: " + ", ".join(params[:10]))
            if has_id:
                ep.notes.append("object identifier in path/params")
            if method.upper() not in ("GET", "HEAD", "OPTIONS"):
                ep.notes.append("state-changing operation: recorded as intel, never invoked")
            if external_host:
                ep.notes.append(f"declared for host {server_host} (external to target "
                                f"{state.host}); not a route on the scanned host")
            state.add(ep)


def _as_spec(body: str, content_type: str):
    """Parse a response body into a spec dict if it plausibly is one."""
    if not body:
        return None
    text = body.strip()
    data = None
    if text[:1] in "{[":
        try:
            data = json.loads(text)
        except ValueError:
            data = None
    if data is None and yaml is not None and ("yaml" in content_type or text[:1] not in "{["):
        try:
            data = yaml.safe_load(text)
        except Exception:
            data = None
    if isinstance(data, dict) and ("openapi" in data or "swagger" in data) and "paths" in data:
        return data
    return None


def _spec_refs_in_html(html: str) -> list[str]:
    """Find spec URLs referenced by inline Swagger-UI / Redoc initialisation.

    Applications advertise their spec inside the docs page's JavaScript, not as a
    link or script ``src``. This handles the common forms, including quoted-key
    config objects such as ``var user_config = { "url": "/static/openapi.json" }``
    and ``SwaggerUIBundle({ url: "/openapi.json" })``.
    """
    import re
    refs: list[str] = []
    # url: / "url": / 'url' = "....json|yaml"   (SwaggerUIBundle, user_config, …)
    refs += re.findall(r"""["']?\burl["']?\s*[:=]\s*["']([^"']+\.(?:json|ya?ml))["']""", html, re.I)
    # Redoc.init("/openapi.yaml", …) and <redoc spec-url="…">
    refs += re.findall(r"""Redoc\.init\s*\(\s*["']([^"']+)["']""", html, re.I)
    refs += re.findall(r"""spec[-_]?url\s*=\s*["']([^"']+)["']""", html, re.I)
    # last resort: any path that itself looks like a spec / api-docs artifact
    refs += re.findall(
        r"""["'](/[^"']*(?:api-docs|swagger[^"']*\.json|openapi[^"']*\.(?:json|ya?ml)))["']""",
        html, re.I)
    return _dedupe(refs)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _www_variant(host: str) -> str:
    return host[4:] if host.startswith("www.") else "www." + host


def _server_host(spec: dict) -> str:
    servers = spec.get("servers")
    if isinstance(servers, list) and servers and isinstance(servers[0], dict):
        return (urlparse(servers[0].get("url", "")).hostname or "").lower()
    # Swagger 2.0 declares the host separately from basePath.
    return str(spec.get("host", "")).split(":")[0].lower()


def _server_base_path(spec: dict) -> str:
    servers = spec.get("servers")
    if isinstance(servers, list) and servers and isinstance(servers[0], dict):
        server = servers[0]
        url = server.get("url", "")
        # Substitute server-variable defaults, e.g. url "https://x/api/{version}"
        # with variables.version.default "v1" -> ".../api/v1". OpenAPI requires the
        # default to be used when no value is supplied; leaving "{version}" literal
        # would emit an un-callable templated base path.
        variables = server.get("variables")
        if isinstance(variables, dict):
            for name, spec_var in variables.items():
                if isinstance(spec_var, dict) and spec_var.get("default") is not None:
                    url = url.replace("{" + name + "}", str(spec_var["default"]))
        return urlparse(url).path or ""
    # Swagger 2.0
    return spec.get("basePath", "") or ""


def _join(base: str, path: str) -> str:
    if not base:
        return path if path.startswith("/") else "/" + path
    return (base.rstrip("/") + "/" + path.lstrip("/")).replace("//", "/")


def _param_names(params) -> list[str]:
    out = []
    if isinstance(params, list):
        for p in params:
            if isinstance(p, dict) and p.get("name"):
                out.append(str(p["name"]))
    return out


def _requires_auth(security) -> bool:
    """Does this operation actually require authentication?

    Per the OpenAPI spec, an *empty* Security Requirement Object ``{}`` in the
    list permits anonymous access, so ``[{}, {"BearerAuth": []}]`` means auth is
    optional — not required. Treating a non-empty list as "authenticated" (the
    naive ``bool(security)``) would wrongly flag such routes as protected.
    """
    if not security:
        return False
    if isinstance(security, list):
        return not any(isinstance(req, dict) and not req for req in security)
    return bool(security)


def _describe_security(security) -> str:
    names = set()
    if isinstance(security, list):
        for req in security:
            if isinstance(req, dict):
                names.update(req.keys())
    return ", ".join(sorted(names)) or "required"


def _dedupe(items) -> list[str]:
    out: list[str] = []
    for x in items:
        if x and x not in out:
            out.append(x)
    return out
