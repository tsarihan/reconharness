"""Render the three deliverables from run state.

* ``run.json``       — machine-readable run metadata + counters (auditable).
* ``endpoints.json`` — the full endpoint inventory, priority-sorted.
* ``attack_surface.md`` — the human handoff: what to hit first and why.

The Markdown is intentionally plain. The value is in the evidence and the
explicit reasons, not the formatting.
"""

from __future__ import annotations

import json
import os

from .models import Endpoint, RunState
from .prioritize import ranked

# "Hit first" should be a shortlist. P1 = the top P1_MAX endpoints by score that
# also clear P2_FLOOR; everything else above the floor is P2; the rest is P3.
P1_MAX = 12
P2_FLOOR = 3.0

_PROVENANCE_LEGEND = {
    "runtime_observed": "Observed — we issued a request and saw this response",
    "runtime_confirmed": "Confirmed — a claimed route we verified is live",
    "documented": "Documented — declared in an OpenAPI/Swagger spec, or referenced "
                  "in robots.txt / sitemap.xml",
    "client_discovered": "Client — referenced by the site's own JavaScript/HTML",
    "source_discovered": "Source — found in target-linked public source code",
}


def write_all(state: RunState, outdir: str, *, model: str, focus_questions=None) -> dict:
    os.makedirs(outdir, exist_ok=True)
    run = _run_summary(state, model=model, focus_questions=focus_questions)

    with open(os.path.join(outdir, "run.json"), "w", encoding="utf-8") as fh:
        json.dump(run, fh, indent=2)

    endpoints = [e.to_dict() for e in ranked(state)]
    with open(os.path.join(outdir, "endpoints.json"), "w", encoding="utf-8") as fh:
        json.dump(endpoints, fh, indent=2)

    md = render_markdown(state, run, focus_questions=focus_questions)
    with open(os.path.join(outdir, "attack_surface.md"), "w", encoding="utf-8") as fh:
        fh.write(md)

    return run


def _run_summary(state: RunState, *, model: str, focus_questions=None) -> dict:
    s = state.stats
    endpoints = state.endpoint_list()
    writes = [e for e in endpoints if (e.method or "GET") not in ("GET", "HEAD", "OPTIONS")]
    return {
        "target": state.host,
        "base_url": state.target,
        "started_at": state.started_at,
        "duration_seconds": round(state.duration_seconds, 1),
        "llm_model": model,
        "requests": s.requests,
        "cache_hits": s.cache_hits,
        "timeouts": s.timeouts,
        "rate_limits": s.rate_limits,
        "redirects": s.redirects,
        "errors": s.errors,
        "unsafe_refused": s.unsafe_refused,
        "discovered": len(state.endpoints),
        "classified": s.classified,
        "llm_calls": s.llm_calls,
        # Recon-only safety, made explicit in the machine-readable output.
        "state_changing_operations_recorded": len(writes),
        "state_changing_operations_invoked": 0,
        # Evidence quality of the inventory at a glance.
        "provenance_counts": _provenance_counts(endpoints),
        "discovery_channels": s.discovery_channels,
        "fingerprint": state.fingerprint,
        "notes": state.notes,
        "prompt_injection_findings": state.injections,
        "focus_questions": focus_questions or [],
    }


def _provenance_counts(endpoints) -> dict:
    counts = {"runtime_confirmed": 0, "runtime_observed": 0, "documented": 0,
              "source_only": 0, "client_only": 0, "multi_source": 0}
    for e in endpoints:
        prov = set(e.provenance)
        if "runtime_confirmed" in prov:
            counts["runtime_confirmed"] += 1
        if "runtime_observed" in prov:
            counts["runtime_observed"] += 1
        if "documented" in prov:
            counts["documented"] += 1
        if prov == {"source_discovered"}:
            counts["source_only"] += 1
        if prov == {"client_discovered"}:
            counts["client_only"] += 1
        if len(e.discovered_by) > 1:
            counts["multi_source"] += 1
    return counts


def render_markdown(state: RunState, run: dict, focus_questions=None) -> str:
    lines: list[str] = []
    fp = state.fingerprint or {}

    lines.append("# Attack Surface — " + state.host)
    lines.append("")
    lines.append("> Evidence-driven API reconnaissance handoff. Recon only: every "
                 "endpoint below was discovered with read-only requests. "
                 "State-changing operations are recorded as intel and were never invoked.")
    lines.append("")

    # -- target snapshot ----------------------------------------------------
    lines.append("## Target")
    lines.append("")
    lines.append(f"- **Base URL:** {state.target}")
    if fp.get("title"):
        lines.append(f"- **Title:** {fp['title']}")
    if fp.get("server"):
        lines.append(f"- **Server:** {fp['server']}")
    if fp.get("hints"):
        lines.append(f"- **Stack hints:** {', '.join(fp['hints'])}")
    lines.append(f"- **Discovered endpoints:** {len(state.endpoints)}  ·  "
                 f"**Requests:** {run['requests']}  ·  **Cache hits:** {run['cache_hits']}  ·  "
                 f"**Rate-limits:** {run['rate_limits']}  ·  **Timeouts:** {run['timeouts']}")
    channels = ", ".join(f"{k}={v}" for k, v in run["discovery_channels"].items())
    if channels:
        lines.append(f"- **Yield by channel:** {channels}")
    lines.append(f"- **LLM:** {run['llm_model']} · {run['llm_calls']} call(s)")
    lines.append("")

    # -- prompt-injection findings (with provenance) ------------------------
    if state.injections:
        lines.append(f"## ⚠ Prompt-injection content detected  ({len(state.injections)})")
        lines.append("")
        lines.append("Instruction-shaped content was observed on the target. It is a "
                     "vector against any downstream LLM/agent that ingests these pages, "
                     "and it was filtered before this tool's own model ever saw it.")
        lines.append("")
        for f in state.injections:
            lines.append(f"- `{f['method']} {f['source']}` (HTTP {f['status']}) — "
                         f"`{f['snippet']}`")
        lines.append("")

    # -- priority tiers -----------------------------------------------------
    # Rank-based so "hit first" is a focused shortlist rather than every
    # documented route: the top P1_MAX by score (that clear a value floor) are
    # P1, the rest of the meaningful surface is P2, low-value/noise is P3.
    endpoints = ranked(state)
    tiers = {1: [], 2: [], 3: []}
    for i, ep in enumerate(endpoints):
        if ep.priority_score < P2_FLOOR:
            tiers[3].append(ep)
        elif i < P1_MAX:
            tiers[1].append(ep)
        else:
            tiers[2].append(ep)

    tier_titles = {
        1: "Priority 1 — hit first",
        2: "Priority 2 — worth testing",
        3: "Priority 3 — lower value / noise",
    }
    for tier in (1, 2, 3):
        bucket = tiers[tier]
        if not bucket:
            continue
        lines.append(f"## {tier_titles[tier]}  ({len(bucket)})")
        lines.append("")
        # Show full detail for P1/P2; compact table for the P3 tail.
        if tier == 3:
            lines.extend(_compact_table(bucket))
        else:
            for ep in bucket:
                lines.extend(_endpoint_block(ep))
        lines.append("")

    # -- write operations recorded as intel ---------------------------------
    writes = [e for e in endpoints
              if (e.method or "GET") not in ("GET", "HEAD", "OPTIONS")]
    if writes:
        lines.append("## State-changing operations (recorded, NOT invoked)")
        lines.append("")
        lines.append("Knowledge of an operation is not permission to execute it. "
                     "These were discovered via docs/source/forms and left untouched.")
        lines.append("")
        for ep in writes:
            src = ", ".join(ep.discovered_by)
            lines.append(f"- `{ep.method} {ep.path}` — {ep.category}; via {src}")
        lines.append("")

    # -- open questions from the LLM ----------------------------------------
    questions = focus_questions or run.get("focus_questions")
    if questions:
        lines.append("## Questions for the next authorized testing phase (LLM-suggested)")
        lines.append("")
        for q in questions:
            lines.append(f"- {q}")
        lines.append("")

    # -- provenance legend --------------------------------------------------
    seen_prov = {p for e in endpoints for p in e.provenance}
    if seen_prov:
        lines.append("## Provenance legend")
        lines.append("")
        for key, desc in _PROVENANCE_LEGEND.items():
            if key in seen_prov:
                lines.append(f"- **{key}** — {desc}")
        lines.append("")

    lines.append("---")
    lines.append(f"_Generated by Recon Harness in {run['duration_seconds']}s "
                 f"starting from only the domain `{state.host}`._")
    return "\n".join(lines) + "\n"


def _endpoint_block(ep: Endpoint) -> list[str]:
    header = f"### `{ep.method or 'GET'} {ep.path}`  — score {ep.priority_score}"
    out = [header, ""]
    meta = [f"**category:** {ep.category}", f"**auth:** {ep.auth}"]
    if ep.status is not None:
        meta.append(f"**status:** {ep.status}")
    if ep.api_version:
        meta.append(f"**version:** {ep.api_version}")
    meta.append(f"**provenance:** {', '.join(ep.provenance) or 'n/a'}")
    out.append(" · ".join(meta))
    out.append("")
    if ep.priority_reason:
        out.append("**Why it ranks here:**")
        for reason in ep.priority_reason:
            out.append(f"- {reason}")
        out.append("")
    if ep.evidence:
        out.append("**Evidence:**")
        for ev in ep.evidence[:6]:
            out.append(f"- {ev}")
        out.append("")
    if ep.notes:
        out.append("**Notes:** " + "; ".join(ep.notes[:6]))
        out.append("")
    return out


def _md_cell(value) -> str:
    """Make a value safe inside a Markdown table cell: a literal pipe or newline
    in a path/summary would otherwise add columns or break the row."""
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _compact_table(bucket: list[Endpoint]) -> list[str]:
    rows = ["| Endpoint | category | auth | status | score |",
            "|---|---|---|---|---|"]
    for ep in bucket[:40]:
        status = ep.status if ep.status is not None else "—"
        label = _md_cell(f"{ep.method or 'GET'} {ep.path}")
        rows.append(f"| `{label}` | {ep.category} | "
                    f"{ep.auth} | {status} | {ep.priority_score} |")
    if len(bucket) > 40:
        rows.append(f"| _…and {len(bucket) - 40} more_ | | | | |")
    return rows
