#!/usr/bin/env python3
"""Recon Harness — CLI entrypoint.

    python main.py http://localhost:8888
    python main.py http://localhost:8888 --budget 80 --delay 1.0
    python main.py http://localhost:8888 --no-llm            # deterministic only
    python main.py http://localhost:8888 --model gemma4:26b --llm-base-url http://localhost:11434/v1

Starting from only the domain, it discovers and classifies the API attack
surface and writes an evidence-backed, prioritised handoff to ``output/``.

The LLM defaults to a local Ollama endpoint. A local model is slow, so the
semantic and prioritisation steps can take several minutes; the run prints
progress so a long call is clearly not a freeze.
"""

from __future__ import annotations

import argparse
import sys

from recon.controller import Options, run_recon
from recon.llm import DEFAULT_BASE_URL, DEFAULT_MODEL, LLMClient


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="recon-harness",
        description="Evidence-driven autonomous API reconnaissance (recon only).",
    )
    p.add_argument("target", help="Domain or URL of the target to scan, e.g. http://localhost:8888")
    p.add_argument("--budget", type=int, default=150,
                   help="Hard cap on total HTTP requests to the target (default 150)")
    p.add_argument("--delay", type=float, default=0.7,
                   help="Politeness delay in seconds between requests (default 0.7)")
    p.add_argument("--timeout", type=float, default=10.0,
                   help="Per-request timeout in seconds (default 10)")
    p.add_argument("--max-pages", type=int, default=30, help="Crawl page cap (default 30)")
    p.add_argument("--max-depth", type=int, default=3, help="Crawl depth cap (default 3)")
    p.add_argument("--llm-chunk", type=int, default=10,
                   help="Endpoints per batched LLM classification call (default 10)")
    p.add_argument("--max-confirm", type=int, default=12,
                   help="Max read-only confirmation probes per pass (default 12)")
    p.add_argument("--max-semantic", type=int, default=200,
                   help="Max ambiguous endpoints sent to the LLM (default 200)")
    p.add_argument("--out", default="output", help="Output directory (default output/)")
    p.add_argument("--cache-dir", default=".cache",
                   help="On-disk response cache directory (default .cache; '' to disable)")

    p.add_argument("--no-llm", action="store_true",
                   help="Disable the LLM entirely; run deterministic-only")
    p.add_argument("--model", default=None,
                   help=f"LLM model name (default {DEFAULT_MODEL} or $LLM_MODEL)")
    p.add_argument("--llm-base-url", default=None,
                   help=f"OpenAI-compatible base URL (default {DEFAULT_BASE_URL} or $LLM_BASE_URL)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    print("[*] Use only on a target you own or are authorized to test.")

    # Clamp numeric options to sane minimums so a stray 0/negative can't crash the
    # run (e.g. --llm-chunk 0 would make a zero-step range).
    args.budget = max(1, args.budget)
    args.max_pages = max(1, args.max_pages)
    args.max_depth = max(0, args.max_depth)
    args.llm_chunk = max(1, args.llm_chunk)
    args.max_confirm = max(0, args.max_confirm)
    args.max_semantic = max(0, args.max_semantic)
    args.delay = max(0.0, args.delay)
    args.timeout = max(0.5, args.timeout)

    llm = LLMClient(
        base_url=args.llm_base_url,
        model=args.model,
        enabled=not args.no_llm,
    )
    if not args.no_llm:
        if llm.available():
            print(f"[*] LLM: {llm.model} @ {llm.base_url} — available. A local model is "
                  f"slow; semantic + prioritisation steps may take several minutes each "
                  f"(timeout {int(llm.timeout)}s/call). Progress is printed as it runs.")
        else:
            print(f"[*] LLM: {llm.model} @ {llm.base_url} — UNREACHABLE; running "
                  f"deterministic-only. Start Ollama or pass --llm-base-url/--no-llm.")

    options = Options(
        budget=args.budget,
        delay=args.delay,
        timeout=args.timeout,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        max_confirm=args.max_confirm,
        max_semantic=args.max_semantic,
        llm_chunk=args.llm_chunk,
        outdir=args.out,
        cache_dir=(args.cache_dir or None),
    )

    try:
        run_recon(args.target, llm, options)
    except ValueError as exc:
        print(f"[!] {exc}")
        return 2
    except KeyboardInterrupt:
        print("\n[!] Interrupted — partial results may be in the output directory.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
