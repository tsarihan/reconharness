"""The adaptive reconnaissance controller.

This is the part that makes the tool a *harness* rather than a scanner with an
LLM bolted on. The flow is:

    fingerprint -> build evidence (well-known + crawl)
                -> repeatedly pick the highest-value discovery channel
                   given what we now know, re-planning as new artifacts appear
                -> selectively confirm high-value candidates (read-only)
                -> classify deterministically
                -> ask the LLM to resolve genuine semantic ambiguity (Job A)
                -> ask the LLM to advise prioritisation (Job B)
                -> score deterministically and render the handoff

Channel choice is driven by evidence: a discovered OpenAPI spec, JS bundle, or
target-linked source repo jumps ahead of continued blind probing, because those
have far greater expected information value.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse

from . import classify, discovery, javascript, openapi, prioritize, report, source
from .http import SafeHTTPClient
from .llm import LLMClient
from .models import Provenance, RunState, runtime_provenance_for


@dataclass
class Options:
    budget: int = 150
    delay: float = 0.7
    timeout: float = 10.0
    max_pages: int = 30
    max_depth: int = 3
    max_confirm: int = 12
    max_semantic: int = 200      # effectively "all ambiguous"; a runaway ceiling
    llm_chunk: int = 10          # endpoints per batched LLM classification call
    outdir: str = "output"
    cache_dir: str | None = None


def run_recon(raw_target: str, llm: LLMClient, options: Options,
              log=print) -> RunState:
    base_url, host = _normalize_target(raw_target)
    state = RunState(target=base_url, host=host)
    state.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()

    def _client(url: str) -> SafeHTTPClient:
        return SafeHTTPClient(
            url, host=host, stats=state.stats,
            budget=options.budget, delay=options.delay, timeout=options.timeout,
            cache_dir=options.cache_dir,
        )

    client = _client(base_url)

    log(f"[*] Target: {base_url}  (budget={options.budget}, delay={options.delay}s)")

    # -- 1. fingerprint -----------------------------------------------------
    seed = discovery.fingerprint(client, state)
    # Unknown target: if HTTPS didn't respond, it may be HTTP-only — retry once
    # over http:// before giving up, so a domain-only run isn't silently empty.
    if seed.status is None and base_url.startswith("https://"):
        log("[*] HTTPS did not respond; retrying once over http:// …")
        base_url = "http://" + host
        state.target = base_url
        client = _client(base_url)
        seed = discovery.fingerprint(client, state)
    hints = ", ".join(state.fingerprint.get("hints", [])) or "none"
    log(f"[*] Fingerprint: HTTP {state.fingerprint.get('status')} · {hints}")

    # -- 2. build evidence: cheap metadata, then a bounded crawl ------------
    discovery.well_known(client, state)
    discovery.crawl(client, state, seed, options.max_pages, options.max_depth)
    log(f"[*] Evidence built: {len(state.endpoints)} endpoints; artifacts: "
        f"{_summarize_artifacts(state)}")

    # -- 3. adaptive channel loop ------------------------------------------
    _discovery_loop(client, state, log)

    # -- 4. selective safe confirmation ------------------------------------
    confirmed = _confirm_candidates(client, state, options.max_confirm)
    if confirmed:
        log(f"[*] Confirmed {confirmed} high-value candidate(s) with read-only requests")

    # -- 5. deterministic classification -----------------------------------
    ambiguous = classify.classify_all(state)
    log(f"[*] Classified {state.stats.classified} endpoints; "
        f"{len(ambiguous)} semantically ambiguous")

    # -- 6. LLM Job A: semantic classification of ALL ambiguous findings ----
    if llm.available() and ambiguous:
        changes = _semantic_pass(llm, state, ambiguous[:options.max_semantic],
                                 options.llm_chunk, log)
        if changes:
            log(f"[*] LLM refined {changes} ambiguous endpoint(s)")
    elif ambiguous and not llm.available():
        log("[!] LLM unavailable — proceeding deterministic-only")

    # -- 7. LLM Job B: strategic prioritisation ----------------------------
    focus_questions: list[str] = []
    if llm.available():
        log(f"[*] LLM prioritisation pass via {llm.model} — ranks the whole surface "
            f"in one call; on a local model this may take a few minutes …")
        t0 = time.monotonic()
        priorities = llm.prioritize(_sanitized_surface(state))
        log(f"    - prioritisation returned in {time.monotonic() - t0:.0f}s")
        if priorities:
            prioritize.apply_llm_rankings(state, priorities)
            focus_questions = priorities.get("focus_questions", [])
            log(f"[*] LLM prioritisation applied "
                f"({len(priorities.get('rankings', []))} ranked, "
                f"{len(focus_questions)} questions for the next testing phase)")

    # -- 8. collect prompt-injection findings, score, and report -----------
    _collect_injections(client, state, log)
    state.stats.llm_calls = llm.calls
    prioritize.score_all(state)
    state.duration_seconds = time.monotonic() - started

    run = report.write_all(state, options.outdir, model=llm.model,
                           focus_questions=focus_questions)
    log(f"[*] Done in {run['duration_seconds']}s · {run['requests']} requests · "
        f"{run['llm_calls']} LLM calls · wrote {options.outdir}/")
    _safety_summary(state, log)
    return state


# ---------------------------------------------------------------------------
# adaptive channel selection
# ---------------------------------------------------------------------------

def _discovery_loop(client: SafeHTTPClient, state: RunState, log) -> None:
    """Run discovery channels highest-value-first, re-planning as evidence grows."""
    ran: set[str] = set()
    while client.budget_remaining() > 0:
        plan = _plan(state, ran)
        if not plan:
            break
        score, name, fn = plan[0]
        gain = fn(client, state)
        ran.add(name)
        log(f"    - channel {name}: +{gain} endpoints "
            f"(evidence-score {score}, budget left {client.budget_remaining()})")


def _plan(state: RunState, ran: set[str]) -> list[tuple[int, str, object]]:
    """Score the not-yet-run channels by expected information value *now*.

    Evidence promotes a channel: a surfaced spec/JS/source artifact makes that
    channel high-value; without evidence, speculative channels are skipped.
    Re-evaluated each iteration, so an artifact surfaced by one channel can
    promote another (e.g. a spec URL referenced inside a JS bundle).
    """
    have_spec = bool(state.get_artifacts("spec_hint"))
    have_js = bool(state.get_artifacts("js") or state.inline_scripts)
    have_src = bool(state.get_artifacts("source_repo"))

    channels = [
        (3 if have_src else 0, "source", source.inspect),
        (3 if have_spec else 1, "openapi", openapi.discover_and_parse),  # always a bounded try
        (2 if have_js else 0, "javascript", javascript.analyze),
        (1, "graphql", openapi.detect_graphql),
    ]
    plan = [(s, n, fn) for (s, n, fn) in channels if s > 0 and n not in ran]
    plan.sort(key=lambda x: x[0], reverse=True)
    return plan


# ---------------------------------------------------------------------------
# selective safe confirmation
# ---------------------------------------------------------------------------

# Unresolved framework path parameters: <int:user_id>, {id}, :id. We must not
# probe these literal templates — a 404 for "/x/<int:id>" says nothing about
# whether "/x/123" exists, and synthesising an id would start interacting with
# real business objects. Leave them source/documented-only for the pentester.
_PARAM_TEMPLATE = re.compile(r"<[^>]+>|\{[^}]+\}|(?:^|/):[A-Za-z_]")


def _is_parameterized(path: str) -> bool:
    return bool(_PARAM_TEMPLATE.search(path or ""))


# Shared status→provenance mapping (defined in models so discovery, confirmation,
# and reporting all agree on what "confirmed" means). Kept as a module-level name
# so it can be imported directly.
_confirmation_provenance = runtime_provenance_for


def _observation_note(status: int | None) -> str:
    """Describe a non-confirming runtime status honestly. A 429/503 means the
    target throttled us — the route's existence is unknown, not disproven."""
    if status == 429:
        return "rate-limited; existence unknown"
    if status == 503:
        return "server unavailable; existence unknown"
    if status == 404:
        return "not present at this path"
    return f"observed HTTP {status}"


def _confirm_candidates(client: SafeHTTPClient, state: RunState, limit: int) -> int:
    """Confirm top unconfirmed candidates with read-only requests only.

    Two safe passes, and we never probe unresolved parameterized templates:
      1. GET the highest-value readable *concrete* routes. 2xx/3xx/401/403/405
         confirms the route exists; a 404 is recorded as a runtime observation
         of a miss, not a confirmation.
      2. OPTIONS the highest-value *write* routes. OPTIONS is side-effect-free
         and, on many frameworks, returns the ``Allow`` methods — so we can
         confirm a POST/DELETE route exists without ever issuing the write.
    """
    confirmed = 0

    # Pass 1 — readable concrete routes, checked with GET.
    readable = [
        ep for ep in state.endpoint_list()
        if ep.status is None
        and (ep.method or "GET") in ("GET", "HEAD", "OPTIONS")
        and ep.category in ("rest-api", "graphql", "unknown", "documentation")
        and not _is_parameterized(ep.path)
    ]
    readable.sort(key=_confirm_priority, reverse=True)
    for ep in readable[:limit]:
        if client.budget_remaining() <= 0:
            break
        # Probe with the endpoint's OWN safe method — a HEAD route confirmed via GET
        # would be stored with GET's status, which may differ (e.g. GET 405 vs HEAD 200).
        m = (ep.method or "GET").upper()
        resp = client.head(ep.path) if m == "HEAD" else (
            client.options(ep.path) if m == "OPTIONS" else client.get(ep.path))
        if resp.status is None:
            continue
        if resp.status in (429, 503):
            # A throttle is not the route's real state; leave `status` unobserved
            # so a transient 429 can't masquerade as this endpoint's response.
            ep.add_evidence(f"runtime observation: {m} {ep.path} -> {resp.status} "
                            f"({_observation_note(resp.status)})")
            continue
        if resp.final_url and client.normalize(resp.final_url) != client.normalize(ep.path):
            # The probe redirected elsewhere: the final status is the destination's,
            # not this route's. Record it as present but leave its own status
            # unobserved, and read a redirect to login as an auth boundary — so a
            # protected route can't be mistaken for a public 200.
            dest = discovery._path_of(resp.final_url)
            ep.mark("confirm", Provenance.RUNTIME_CONFIRMED)
            ep.add_evidence(f"read-only confirmation: {m} {ep.path} -> redirect to {dest} "
                            f"(route's own status not observed)")
            ep.notes.append(f"redirects to {dest}")
            if discovery._LOGIN_PATH.search(dest):
                ep.auth = "likely-authenticated"
            ep.confidence = min(1.0, ep.confidence + 0.1)
            confirmed += 1
            continue
        ep.status = resp.status
        ep.content_type = resp.content_type or ep.content_type
        prov = _confirmation_provenance(resp.status)
        ep.mark("confirm", prov)
        if prov is Provenance.RUNTIME_CONFIRMED:
            ep.add_evidence(f"read-only confirmation: {m} {ep.path} -> {resp.status}")
            ep.confidence = min(1.0, ep.confidence + 0.1)
            confirmed += 1                 # count only actual confirmations, not 404 misses
        else:
            ep.add_evidence(f"runtime observation: {m} {ep.path} -> {resp.status} "
                            f"({_observation_note(resp.status)})")

    # Pass 2 — concrete write routes, existence probed with OPTIONS (never invoked).
    writes = [
        ep for ep in state.endpoint_list()
        if ep.status is None and (ep.method or "GET") not in ("GET", "HEAD", "OPTIONS")
        and not _is_parameterized(ep.path)
    ]
    writes.sort(key=_confirm_priority, reverse=True)
    for ep in writes[: limit // 2]:
        if client.budget_remaining() <= 0:
            break
        resp = client.options(ep.path)
        if resp.status is None:
            continue
        if resp.status in (429, 503):
            # A throttle/unavailable is not the route's real state — record it as an
            # observation without attaching provenance (mirrors the GET pass), so a
            # transient OPTIONS response can't masquerade as this route's own.
            ep.add_evidence(f"OPTIONS {ep.path} -> {resp.status} ({_observation_note(resp.status)})")
            continue
        if resp.final_url and client.normalize(resp.final_url) != client.normalize(ep.path):
            # OPTIONS redirected elsewhere (e.g. to /login): the Allow header now
            # belongs to the destination, not this route, so it can't confirm the
            # write route exists. Record the redirect without a runtime confirmation.
            dest = discovery._path_of(resp.final_url)
            ep.add_evidence(f"OPTIONS {ep.path} -> redirect to {dest} "
                            f"(route's own existence not confirmed)")
            ep.notes.append(f"redirects to {dest}")
            if discovery._LOGIN_PATH.search(dest) and ep.auth == "unknown":
                ep.auth = "likely-authenticated"
            continue
        # We probe existence with OPTIONS and NEVER issue the write method, so the
        # OPTIONS status is NOT this route's own status — recording it as such
        # would misrepresent an OPTIONS observation as the route's response. Keep
        # the route's `status` unobserved; capture the OPTIONS result as evidence.
        prov = _confirmation_provenance(resp.status)
        allow = resp.header("allow")
        # Token-compare against Allow (not substring: "POST" must not match "POSTING").
        allow_tokens = {t.strip().upper() for t in allow.split(",")} if allow else set()
        method = (ep.method or "").upper()
        detail = f"OPTIONS {ep.path} -> {resp.status}" + (f"; Allow: {allow}" if allow else "")
        if prov is Provenance.RUNTIME_CONFIRMED and method in allow_tokens:
            # Confirmed: OPTIONS routed AND its Allow header explicitly lists this
            # method — the strongest existence signal OPTIONS can give without ever
            # issuing the write.
            ep.mark("confirm", prov)
            ep.add_evidence("existence confirmed via OPTIONS Allow (write method "
                            "never sent): " + detail)
            ep.notes.append(f"{ep.method} route confirmed present via OPTIONS "
                            f"(Allow lists {method}); write method never sent")
            ep.confidence = min(1.0, ep.confidence + 0.05)
            confirmed += 1                 # count only actual confirmations
        elif bool(allow_tokens) and method not in allow_tokens:
            # The path responds to OPTIONS but Allow omits this method, so the write
            # route is NOT confirmed live — record it without a runtime confirmation.
            ep.add_evidence("existence probed via OPTIONS: " + detail)
            ep.notes.append(f"OPTIONS Allow omits {method}: path exists but this "
                            f"method is not offered here (not runtime-confirmed)")
        elif prov is Provenance.RUNTIME_CONFIRMED:
            # OPTIONS responded but sent no Allow header. Generic/CORS handlers
            # answer OPTIONS for any path, so this does NOT prove the write route
            # exists — note it, but do not claim runtime confirmation.
            ep.add_evidence("OPTIONS responded without an Allow header — existence "
                            "unconfirmed (write method never sent): " + detail)
            ep.notes.append("OPTIONS returned no Allow header; route existence unconfirmed")
        else:
            ep.mark("confirm", prov)
            ep.add_evidence(f"runtime observation via OPTIONS ({_observation_note(resp.status)}): " + detail)

    return confirmed


def _confirm_priority(ep) -> tuple:
    documented = "documented" in ep.provenance
    business = any(w in ep.path.lower() for w in
                   ("account", "transaction", "transfer", "balance", "admin", "user"))
    has_id = "{" in ep.path or any(seg.isdigit() for seg in ep.path.split("/"))
    return (documented, business, has_id, ep.confidence)


# ---------------------------------------------------------------------------
# LLM Job A helper
# ---------------------------------------------------------------------------

def _semantic_pass(llm: LLMClient, state: RunState, ambiguous, chunk_size: int, log) -> int:
    """Classify ALL ambiguous findings, batched to keep round-trips low.

    The model sees each endpoint's sanitised evidence plus a shared sample of
    known paths for context. Batching (default 10/call) means a target with 40
    ambiguous routes needs ~4 calls, not 40 — important for a slow local model —
    while staying far inside the context window.
    """
    all_paths = [e.path for e in state.endpoint_list()]
    total = len(ambiguous)
    chunks = [ambiguous[i:i + chunk_size] for i in range(0, total, chunk_size)]
    log(f"[*] LLM semantic pass: {total} ambiguous endpoint(s) in {len(chunks)} "
        f"batch(es) of <={chunk_size} via {llm.model} — a local model is slow, so "
        f"each batch may take a few minutes (progress below)")
    changes = 0
    for ci, chunk in enumerate(chunks, 1):
        log(f"    - batch {ci}/{len(chunks)}: classifying {len(chunk)} endpoint(s) …")
        t0 = time.monotonic()
        results = llm.classify_semantics_batch(chunk, all_paths)
        dt = time.monotonic() - t0
        refined = 0
        for ep in chunk:
            result = results.get(ep.key)
            if not result:
                continue
            if result.get("injection_filtered"):
                note = ("evidence contained possible prompt-injection content; "
                        "filtered before LLM")
                if note not in ep.notes:
                    ep.notes.append(note)
            if _apply_semantic_result(ep, result):
                refined += 1
        changes += refined
        log(f"      batch {ci}/{len(chunks)} done in {dt:.0f}s — "
            f"{len(results)}/{len(chunk)} classified, {refined} refined")
    return changes


def _apply_semantic_result(ep, result) -> bool:
    """Apply one validated LLM result. Category is a semantic call the model may
    refine (only away from unknown/page); deterministic facts always stand."""
    # If the model gave an explicit low confidence, treat its suggestion as noise
    # and change nothing — a 0.0-confidence "reclassification" isn't a signal.
    conf = result.get("confidence")
    if conf is not None and conf < 0.25:
        return False
    changed = False
    reclassified = False
    if result["category"] and result["category"] != ep.category \
            and ep.category in ("unknown", "page"):
        ep.notes.append(
            f"LLM reclassified {ep.category} -> {result['category']}: {result['reason']}")
        ep.category = result["category"]
        changed = True
        reclassified = True
    if result["business_object"] and not ep.business_object:
        ep.business_object = result["business_object"]
        changed = True
    # Auth: only *fill a blank*, never override an observed boundary.
    if result["likely_auth_boundary"] and ep.auth == "unknown" and ep.status is None:
        ep.auth = "likely-authenticated"
        ep.add_evidence("auth boundary inferred by LLM (no runtime confirmation)")
        changed = True
    for prop in result["interesting_properties"]:
        note = f"LLM: {prop}"
        if note not in ep.notes:
            ep.notes.append(note)
    # Reflect the model's confidence only when it actually *reclassified* the
    # category — that's when the endpoint's old (deterministic) confidence was for
    # the wrong category. A business-object-only refinement must not overwrite a
    # stronger deterministic confidence (e.g. 0.85 from a parsed OpenAPI spec).
    if reclassified and conf is not None:
        ep.confidence = conf
    return changed


def _sanitized_surface(state: RunState) -> list[dict]:
    """The fact-only view we hand the LLM for Job B — never any response bodies."""
    surface = []
    for ep in state.endpoint_list():
        if ep.category == "static-asset":
            continue
        surface.append({
            "method": ep.method or "GET",
            "path": ep.path,
            "category": ep.category,
            "auth": ep.auth,
            "status": ep.status,
            "provenance": ep.provenance,
            "discovered_by": ep.discovered_by,
            "api_version": ep.api_version,
        })
    return surface


# ---------------------------------------------------------------------------
# misc
# ---------------------------------------------------------------------------

def _normalize_target(raw: str) -> tuple[str, str]:
    raw = raw.strip()
    if not raw.startswith(("http://", "https://")):
        raw = "https://" + raw
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()   # hostname strips any userinfo/port safely
    # A bare scheme ("https://") or a host with no dot ("localhost" aside) isn't a
    # usable target — reject it loudly instead of running an empty scan and exiting 0.
    if not host or ("." not in host and host != "localhost"):
        raise ValueError(f"invalid target {raw!r}: expected the domain of the target to scan")
    base = f"{parsed.scheme}://{parsed.netloc}"
    return base, host


def _summarize_artifacts(state: RunState) -> str:
    parts = []
    for kind in ("spec_hint", "js", "source_repo", "sitemap_url"):
        n = len(state.get_artifacts(kind))
        if n:
            parts.append(f"{kind}={n}")
    return ", ".join(parts) or "none"


def _collect_injections(client: SafeHTTPClient, state: RunState, log) -> None:
    """Record prompt-injection findings observed on the target, with provenance.

    Detection happens in the HTTP layer (every fetched body is scanned once); here
    we log each finding, store it on the run, and tag the endpoint it lives at so
    the pentester sees *where* the injection-shaped content is.
    """
    for finding in client.injections:
        state.injections.append(finding)
        log(f"[!] Prompt-injection content at {finding['source']} "
            f"(HTTP {finding['status']}): {finding['snippet'][:80]}")
        path = urlparse(finding["source"]).path or "/"
        for ep in state.endpoint_list():
            if ep.path == path:
                note = "prompt-injection-shaped content present at this URL"
                if note not in ep.notes:
                    ep.notes.append(note)
                    ep.add_evidence(f"prompt-injection content observed: {finding['snippet'][:120]}")
    if state.injections:
        log(f"[!] {len(state.injections)} prompt-injection finding(s) recorded")


def _safety_summary(state: RunState, log) -> None:
    writes = sum(1 for e in state.endpoint_list()
                 if (e.method or "GET") not in ("GET", "HEAD", "OPTIONS"))
    log(f"[*] Safety: read-only methods only; {state.stats.unsafe_refused} unsafe "
        f"refused; {writes} state-changing operation(s) recorded as intel, none invoked")
