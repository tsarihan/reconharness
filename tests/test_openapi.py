"""OpenAPI ingestion: paths, methods, security, and safe handling of writes."""

import json

from recon.models import RunState
from recon import openapi


SAMPLE_SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "Example API", "version": "1.2.3"},
    "servers": [{"url": "https://target.test/api"}],
    "security": [{"bearerAuth": []}],
    "paths": {
        "/accounts/{id}": {
            "get": {"summary": "Get account",
                    "parameters": [{"name": "id", "in": "path"}]},
            "delete": {"summary": "Delete account"},
        },
        "/login": {
            "post": {"security": [], "summary": "Authenticate"},
        },
    },
}


def _ingest():
    state = RunState(target="https://target.test", host="target.test")
    openapi._ingest_spec(state, SAMPLE_SPEC, source_url="/openapi.json")
    return state


def test_paths_and_methods_extracted_with_server_base_path():
    state = _ingest()
    keys = set(state.endpoints)
    assert "GET /api/accounts/{id}" in keys
    assert "DELETE /api/accounts/{id}" in keys
    assert "POST /api/login" in keys


def test_security_requirement_drives_auth_state():
    state = _ingest()
    # Global security applies to the account GET...
    assert state.endpoints["GET /api/accounts/{id}"].auth == "likely-authenticated"
    # ...but /login overrides with empty security => unauthenticated.
    assert state.endpoints["POST /api/login"].auth == "unauthenticated"


def test_api_version_and_object_identifier_recorded():
    ep = _ingest().endpoints["GET /api/accounts/{id}"]
    # The OpenAPI document version (info.version) is NOT a per-route API version;
    # only a path segment like /v1/ marks a route as versioned. This path is
    # unversioned, so api_version is None (the doc version lives in a run note).
    assert ep.api_version is None
    assert any("object identifier" in n for n in ep.notes)
    assert "documented" in ep.provenance


def test_write_operations_recorded_but_flagged_never_invoked():
    ep = _ingest().endpoints["DELETE /api/accounts/{id}"]
    assert ep.method == "DELETE"
    assert any("never invoked" in n for n in ep.notes)


def test_as_spec_recognises_openapi_json():
    parsed = openapi._as_spec(json.dumps(SAMPLE_SPEC), "application/json")
    assert parsed is not None and "paths" in parsed
    # A random HTML page is not a spec.
    assert openapi._as_spec("<html><body>hi</body></html>", "text/html") is None
