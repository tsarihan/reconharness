"""Deterministic classification: category from shape, auth from observed status."""

from recon.models import Endpoint, RunState
from recon import classify


def _ep(path, **kw):
    return Endpoint(method=kw.pop("method", "GET"), path=path, **kw)


def test_static_asset_detected():
    ep = _ep("/static/app.css")
    classify.classify_one(ep)
    assert ep.category == "static-asset"


def test_rest_api_and_version_from_path():
    ep = _ep("/api/v2/accounts")
    classify.classify_one(ep)
    assert ep.category == "rest-api"
    assert ep.api_version == "v2"


def test_graphql_and_documentation():
    g = _ep("/graphql")
    classify.classify_one(g)
    assert g.category == "graphql"

    d = _ep("/swagger-ui.html")
    classify.classify_one(d)
    assert d.category == "documentation"


def test_auth_from_status_code():
    protected = _ep("/api/accounts", status=401)
    classify.classify_one(protected)
    assert protected.auth == "likely-authenticated"

    public = _ep("/api/health", status=200)
    classify.classify_one(public)
    assert public.auth == "unauthenticated"


def test_observed_status_beats_guess_and_records_id():
    ep = _ep("/api/accounts/123", status=403)
    classify.classify_one(ep)
    assert ep.auth == "likely-authenticated"
    assert any("object identifier" in n for n in ep.notes)


def test_ambiguous_endpoints_are_flagged_for_llm():
    state = RunState(target="https://target.test", host="target.test")
    state.add(_ep("/check_balance/123"))       # ambiguous action + id -> flag
    state.add(_ep("/api/v1/accounts"))         # clearly rest-api -> not flagged
    state.add(_ep("/static/logo.png"))         # static -> never flagged

    ambiguous = classify.classify_all(state)
    paths = {e.path for e in ambiguous}
    assert "/check_balance/123" in paths
    assert "/static/logo.png" not in paths
    assert "/api/v1/accounts" not in paths
