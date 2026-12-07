"""Deterministic prioritisation.

The score is computed in Python from evidence, so it is explainable and stable.
The LLM's ranking (Job B) enters as *one bounded term*: model interest can lift
a borderline endpoint, but it is capped so it can never outweigh missing
provenance or a stronger runtime observation. This is the deliberate answer to
the classic failure mode where a model over-values a security-sounding name.

Every endpoint ends up with a ``priority_score`` and a human-readable
``priority_reason`` list naming exactly which signals fired.
"""

from __future__ import annotations

import re

from .models import Endpoint, RunState

# Signal weights (positive = more interesting to a pentester).
W = {
    "documented": 2.0,
    "programmatic": 1.0,       # rest-api / graphql category
    "business_object": 1.5,
    "auth_boundary": 1.5,
    "object_id": 1.5,
    "admin_internal": 2.0,
    "versioned": 1.0,
    "runtime_confirmed": 1.0,
    "multi_source": 1.0,
    "form_write": 0.8,
    # penalties
    "static_asset": -3.0,
    "content_page": -0.6,
    "weak_provenance": -0.7,
    "not_found": -1.2,
}
# The LLM can contribute at most this much, regardless of how interested it is.
LLM_INTEREST_CAP = 1.5

_BUSINESS = re.compile(
    r"(?<![A-Za-z])(account|accounts|transaction|transactions|transfer|balance|statement|"
    r"loan|loans|card|cards|payment|payments|customer|profile|invoice|beneficiary)(?![A-Za-z])",
    re.I,
)
# Segment-anchor the short/ambiguous markers so "/sys" doesn't fire on
# "/system-info" and "/root" doesn't fire on "/rootkit-scanner".
_ADMIN = re.compile(
    r"(admin|internal|debug|config|actuator|management|/root(?:/|$)|/sys(?:/|$))", re.I)
_ID_SEGMENT = re.compile(r"/(?:\d+|\{[^}]+\}|:[a-zA-Z_]+)(?:/|$)")


def apply_llm_rankings(state: RunState, rankings: dict | None) -> None:
    """Fold Job B output onto endpoints we actually discovered (by identity)."""
    if not rankings:
        return
    index = state.endpoints
    # Path-only fallback is restricted to paths with a single method, so a model
    # that mangles the method can't attach interest to the wrong same-path route.
    unique_path = {}
    for ep_ in state.endpoint_list():
        unique_path[ep_.path] = None if ep_.path in unique_path else ep_
    for item in rankings.get("rankings", []):
        key = f"{item['method']} {item['path']}"
        ep = index.get(key) or unique_path.get(item["path"])
        if ep is None:
            continue  # the model referenced something we never observed — ignore it
        ep.llm_interest = max(ep.llm_interest, item["interest"])
        if item.get("reason"):
            ep.llm_reason = item["reason"]


def score_all(state: RunState) -> None:
    for ep in state.endpoint_list():
        ep.priority_score, ep.priority_reason = _score(ep)


def _score(ep: Endpoint) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []

    def add(signal: str, label: str):
        nonlocal score
        score += W[signal]
        reasons.append(label)

    provenance = set(ep.provenance)
    path = ep.path or "/"

    # -- positive signals ---------------------------------------------------
    if "documented" in provenance:
        # `documented` covers both an OpenAPI/spec declaration and a robots/sitemap
        # reference — name the actual source so the reason isn't misattributed.
        if set(ep.discovered_by) & {"openapi", "source"}:
            add("documented", "documented API (declared in OpenAPI/spec)")
        else:
            add("documented", "documented reference (robots.txt / sitemap)")
    if ep.category in ("rest-api", "graphql"):
        add("programmatic", f"programmatic surface ({ep.category})")
    if ep.business_object or _BUSINESS.search(path):
        add("business_object", "business-object operation"
            + (f" ({ep.business_object})" if ep.business_object else ""))
    # Distinguish an *observed* auth boundary (a real 401/403) from one that is
    # only declared in a spec or inferred by the model — same weight, honest wording.
    if ep.status in (401, 403):
        add("auth_boundary", f"authentication boundary observed (HTTP {ep.status})")
    elif ep.auth == "likely-authenticated":
        add("auth_boundary", "authentication required (documented or inferred)")
    if _ID_SEGMENT.search(path) or any("object identifier" in n for n in ep.notes):
        # Path-segment IDs and OpenAPI-declared id-like query/path params (which
        # record the "object identifier…" note) both earn the IDOR-shaped signal.
        add("object_id", "object identifier in route (IDOR-shaped)")
    if _ADMIN.search(path):
        add("admin_internal", "admin/internal semantics")
    if ep.api_version:
        add("versioned", f"versioned API ({ep.api_version})")
    # Only a genuine confirmation counts as "live". A runtime *observation* of a
    # 404 is captured in the evidence trail but is not a confirmation, and does
    # not earn this signal (a returned-404 endpoint is penalised below instead).
    if "runtime_confirmed" in provenance:
        add("runtime_confirmed", "confirmed live at runtime")
    if len(ep.discovered_by) > 1:
        add("multi_source", "found via multiple independent channels "
            f"({', '.join(ep.discovered_by)})")
    if ep.category == "form-endpoint" and (ep.method or "GET") not in ("GET", "HEAD", "OPTIONS"):
        add("form_write", "state-changing form endpoint")

    # -- LLM interest (bounded) --------------------------------------------
    if ep.llm_interest > 0:
        contribution = round(LLM_INTEREST_CAP * ep.llm_interest, 2)
        score += contribution
        label = f"model-flagged interest (+{contribution}, capped)"
        if ep.llm_reason:
            label += f": {ep.llm_reason}"
        reasons.append(label)

    # -- penalties ----------------------------------------------------------
    if ep.category == "static-asset":
        add("static_asset", "static asset (low value)")
    elif ep.category == "page" and ep.status is not None and 200 <= ep.status < 300:
        add("content_page", "public content page")
    if provenance == {"source_discovered"}:
        # Known only from source, never seen live and not documented.
        add("weak_provenance", "source-only (unconfirmed against live service)")
    if ep.status == 404:
        add("not_found", "returned 404 at runtime")

    return round(score, 2), reasons


def ranked(state: RunState) -> list[Endpoint]:
    """Endpoints sorted by descending priority (ties broken by confidence)."""
    return sorted(
        state.endpoint_list(),
        key=lambda e: (e.priority_score, e.confidence),
        reverse=True,
    )
