"""Deterministic classification.

This runs *before* the LLM and does all the work that rules do reliably:
category from URL shape and content type, auth state from observed status
codes and declared security. The LLM is then asked about — and only about —
the residue: endpoints whose *semantics* are genuinely ambiguous from their
shape alone (e.g. ``/check_balance/123`` or ``/getStatement``).

Keeping this boundary sharp is the whole point. Facts (status, provenance,
scope) are decided here in Python; judgement calls are delegated, never the
other way around.
"""

from __future__ import annotations

import re

from .models import Endpoint, RunState, version_from_path

_STATIC_EXT = re.compile(
    r"\.(?:png|jpe?g|gif|svg|ico|webp|css|woff2?|ttf|eot|map|mp4|webm|pdf|zip|txt)(?:$|\?)",
    re.I,
)
_DOC_PATH = re.compile(r"(swagger|redoc|api-docs|/docs(?:/|$)|openapi)", re.I)
_API_PATH = re.compile(r"(^/api(?:/|$)|/v\d+(?:/|$)|/rest(?:/|$))", re.I)
_ID_SEGMENT = re.compile(r"/(?:\d+|\{[^}]+\}|:[a-zA-Z_]+)(?:/|$)")

# Banking/business nouns worth calling out as object-oriented operations. The
# boundaries are letter-only lookarounds (not \b) so an underscore-joined route
# like /request_loan or /approve_loan still matches "loan" — `_` is a \w char, so
# \b would miss it — while /balancer still won't match "balance".
_BUSINESS = re.compile(
    r"(?<![A-Za-z])(account|accounts|transaction|transactions|transfer|balance|statement|"
    r"loan|loans|card|cards|payment|payments|customer|profile|invoice|beneficiary)(?![A-Za-z])",
    re.I,
)
# Action-shaped route segments that read like RPC rather than a page. Matches an
# action verb at a word boundary followed by another word char, so camelCase
# (getBalance), snake_case (get_balance) and run-on (checkbalance) all register.
_ACTION = re.compile(r"\b(get|check|list|create|update|delete|send|make|fetch)[A-Za-z_]", re.I)

# Markers that make a *page*-looking route worth a second opinion: a path that
# renders like a page but is named for admin/debug/internal machinery is often a
# JSON/diagnostic endpoint the shape rules can't tell apart from an HTML page.
_SENSITIVE_MARKER = re.compile(
    r"(debug|internal|admin|secret|sudo|backup|dump|export|config|"
    r"metrics|status|health|diagnostic)", re.I)


def classify_all(state: RunState) -> list[Endpoint]:
    """Classify every endpoint deterministically; return the ambiguous residue."""
    ambiguous: list[Endpoint] = []
    for ep in state.endpoint_list():
        classify_one(ep)
        state.stats.classified += 1
        if _needs_semantic_help(ep):
            ambiguous.append(ep)
    return ambiguous


def classify_one(ep: Endpoint) -> None:
    path = ep.path or "/"

    # -- category -----------------------------------------------------------
    # Respect a category a discovery channel was confident about (forms,
    # graphql). Otherwise decide from URL shape / observed content type.
    if ep.category in ("unknown", "page", None):
        ctype = (ep.content_type or "").lower()
        if _STATIC_EXT.search(path):
            ep.category = "static-asset"
        elif _DOC_PATH.search(path):
            ep.category = "documentation"
        elif "graphql" in path.lower():
            ep.category = "graphql"
        elif "json" in ctype and "html" not in ctype:
            # An observed JSON response body is a data API, whatever the path shape
            # looks like — content-type analysis, not just URL guessing.
            ep.category = "rest-api"
            ep.add_evidence(f"content-type {ep.content_type} indicates a data API")
        elif _API_PATH.search(path):
            ep.category = "rest-api"
        elif (ep.method or "GET") in ("GET", "HEAD") and _looks_like_page(ep):
            ep.category = "page"           # a page is a GET-able content resource
        elif ep.category != "page":
            ep.category = "unknown"        # a write method is never a page

    # -- api version --------------------------------------------------------
    if not ep.api_version:
        ep.api_version = version_from_path(path)

    # -- auth state ---------------------------------------------------------
    # Observed runtime status is the strongest signal and wins over guesses.
    if ep.status in (401, 403):
        ep.auth = "likely-authenticated"
        ep.add_evidence(f"auth boundary: HTTP {ep.status}")
    elif (ep.status is not None and 200 <= ep.status < 300
          and (ep.method or "GET") in ("GET", "HEAD")):
        # Only conclude anything from a method we actually exercised safely. A 2xx
        # from an OPTIONS existence-probe on a write route says nothing about
        # whether the write itself is authenticated.
        if ep.auth == "unknown":
            ep.auth = "unauthenticated"
        elif ep.auth == "likely-authenticated":
            # Documented/inferred as authenticated, yet reachable anonymously — a
            # conflict worth surfacing (possible broken access control), not hiding.
            ep.auth = "mixed"
            ep.add_evidence("documented/inferred as authenticated but returned "
                            f"HTTP {ep.status} anonymously — possible broken auth")
    # (A `documented` security requirement already set auth in openapi.py.)

    # Object-identifier note helps the prioritiser spot IDOR-shaped routes.
    if _ID_SEGMENT.search(path) and "object identifier in path/params" not in ep.notes:
        ep.notes.append("object identifier in path/params")


def _looks_like_page(ep: Endpoint) -> bool:
    # Root, or a short human-looking path with no API markers, most likely a page.
    if ep.path in ("/", ""):
        return True
    return ep.path.count("/") <= 2 and not _API_PATH.search(ep.path)


def _needs_semantic_help(ep: Endpoint) -> bool:
    """True only for endpoints whose *meaning* rules can't settle.

    We deliberately keep this set small so LLM calls stay few and cheap:
      * genuinely unclassified routes that aren't static assets, and
      * object-style operations (an identifier + a business noun / action)
        where "is this a data API or just a page?" is a real judgement call.
    """
    if ep.category == "static-asset":
        return False
    if ep.category == "unknown":
        return True
    # A "page" named for admin/debug/internal machinery is the "is this a real data
    # endpoint or just an HTML page?" call the model resolves well — but only when
    # the page-ness is a guess. An *observed* HTML content-type is a fact, so we
    # don't let the model second-guess it into a rest-api.
    if (ep.category == "page" and _SENSITIVE_MARKER.search(ep.path)
            and ep.business_object is None
            and not (ep.content_type and "html" in ep.content_type.lower())):
        return True
    has_id = bool(_ID_SEGMENT.search(ep.path))
    business_or_action = bool(_BUSINESS.search(ep.path) or _ACTION.search(ep.path))
    if has_id and business_or_action and ep.business_object is None:
        return True
    return False
