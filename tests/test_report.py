"""End-to-end classify → score → report: artifact consistency, tier shape, the
safety invariant surfaced in output, and scoring order."""

import json
import os
import tempfile

from recon import classify, prioritize, report
from recon.models import Endpoint, Provenance, RunState


def _state() -> RunState:
    s = RunState(target="https://target.test", host="target.test")
    s.started_at = "2026-01-01T00:00:00Z"

    admin = Endpoint(method="POST", path="/admin/delete_account/{id}")
    admin.mark("source", Provenance.SOURCE_DISCOVERED)
    admin.mark("openapi", Provenance.DOCUMENTED)
    s.add(admin)

    api = Endpoint(method="GET", path="/api/v2/payments", status=200)
    api.mark("openapi", Provenance.DOCUMENTED)
    api.mark("confirm", Provenance.RUNTIME_CONFIRMED)
    s.add(api)

    static = Endpoint(method="GET", path="/static/app.css", status=200)
    static.mark("crawl", Provenance.RUNTIME_CONFIRMED)
    s.add(static)

    miss = Endpoint(method="GET", path="/nope", status=404)
    miss.mark("confirm", Provenance.RUNTIME_OBSERVED)
    s.add(miss)
    return s


def test_report_artifacts_are_consistent_and_expose_safety_invariant():
    s = _state()
    classify.classify_all(s)
    prioritize.score_all(s)
    with tempfile.TemporaryDirectory() as d:
        report.write_all(s, d, model="test-model")
        rj = json.load(open(os.path.join(d, "run.json")))
        eps = json.load(open(os.path.join(d, "endpoints.json")))
        md = open(os.path.join(d, "attack_surface.md")).read()

    # Safety invariant is machine-readable in the output.
    assert rj["state_changing_operations_invoked"] == 0
    assert rj["state_changing_operations_recorded"] >= 1
    assert rj["discovered"] == len(eps) == 4

    # endpoints.json is priority-sorted (descending).
    scores = [e["priority_score"] for e in eps]
    assert scores == sorted(scores, reverse=True)

    # The admin write route outranks the static asset in the ordering.
    admin_i = next(i for i, e in enumerate(eps) if e["path"].startswith("/admin"))
    static_i = next(i for i, e in enumerate(eps) if e["path"].startswith("/static"))
    assert admin_i < static_i

    # The handoff renders a focused P1 shortlist naming the top route.
    assert "Priority 1 — hit first" in md
    assert "/admin/delete_account" in md


def test_static_asset_scores_below_business_route():
    s = _state()
    classify.classify_all(s)
    prioritize.score_all(s)
    by = {e.path: e for e in s.endpoint_list()}
    assert by["/admin/delete_account/{id}"].priority_score > by["/static/app.css"].priority_score
    # a returned-404 miss is penalised, not treated as a live route
    assert by["/nope"].priority_score < by["/api/v2/payments"].priority_score
