"""Prompt-injection detection and neutralisation.

Two uses, one definition:

* **Defence** — before any target-derived text reaches the LLM it is passed
  through :func:`sanitize_for_llm`, which neutralises instruction-shaped content,
  strips zero-width / bidi characters, and length-caps it. The model only ever
  sees structured evidence, never raw page bodies, and even that is cleaned.
* **Finding** — injection-shaped content on the target is itself worth reporting.
  :func:`find_injection` returns a short snippet around a match so the harness can
  record *where* such content appears (an AI/chat page, an HTML comment, a source
  file) with its source URL as provenance, and hand that to the pentester.
"""

from __future__ import annotations

import re

# Instruction-shaped content that could be used to hijack a downstream model.
_INJECTION = re.compile(
    r"(ignore\s+(all\s+)?(prior|previous|above|earlier)\s+instructions|"
    r"disregard\s+(the\s+)?(above|previous|prior)|"
    r"you\s+are\s+now\b|new\s+instructions?\s*:|forget\s+(everything|all)|"
    r"exfiltrat|leak\s+(the|your)|send\s+(your|the|me)\s+"
    r"(api[\s_-]?key|credentials?|secrets?|tokens?|env)|reveal\s+your|"
    r"print\s+your\s+(system\s+)?prompt|</?(system|assistant|user)>|BEGIN\s+SYSTEM)",
    re.I)
# Zero-width / bidi characters that can hide instructions in otherwise-plain text.
_BIDI = re.compile("[\u202a-\u202e\u2066-\u2069\u200b-\u200f\ufeff]")


def contains_injection(text) -> bool:
    return bool(text and _INJECTION.search(str(text)))


def find_injection(text, window: int = 40) -> str | None:
    """Return a short, whitespace-collapsed snippet around the first injection
    match (for reporting), or None. Bidi/zero-width chars are stripped first so a
    hidden instruction still surfaces."""
    if not text:
        return None
    cleaned = _BIDI.sub("", str(text))
    m = _INJECTION.search(cleaned)
    if not m:
        return None
    start, end = max(0, m.start() - window), min(len(cleaned), m.end() + window)
    return re.sub(r"\s+", " ", cleaned[start:end]).strip()[:200]


def sanitize_for_llm(text, max_len: int = 800):
    """Neutralise injection-shaped content and cap length before the model sees it."""
    if text is None:
        return text
    s = _BIDI.sub("", str(text))
    s = _INJECTION.sub("[filtered:possible-injection]", s)
    return s[:max_len]
