"""Core data model for the Recon Harness.

Everything the harness learns about a target is one of two things: an
``Endpoint`` record, or a piece of run-level bookkeeping (``RunStats`` /
``RunState``).  The model is deliberately flat and JSON-serialisable — the
deliverable is an auditable, evidence-backed handoff, not a clever object
graph.

The one idea worth internalising here is **provenance**.  We keep *how* we
learned about a route strictly separate from *what a live request returned*.
A path that appears in source code or an OpenAPI document is a claim; a path
we actually issued a request against is an observation.  Conflating the two
would throw away the most interesting recon signal there is — the places
where source, documentation and production disagree.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum

# A versioned route segment: numeric (/v1/), templated (/v{version}/), or a
# framework converter (/v<int:version>/). Recognising all three keeps the
# "this route is versioned" signal from silently dropping documented but
# parameterised versions. Shared so every channel extracts versions identically.
_VERSION_RE = re.compile(r"/v(\d+|\{[^}]+\}|<[^>]+>)(?:/|$)", re.I)


def version_from_path(path: str) -> str | None:
    m = _VERSION_RE.search(path or "")
    return f"v{m.group(1)}" if m else None


# An object-identifier path segment: a numeric id, a templated {id}, or a :id. A
# *version* template like "/v{version}/" is deliberately NOT matched (the segment
# is "v{version}", not a bare "{…}"), so every channel agrees on what is IDOR-shaped.
_ID_SEGMENT_RE = re.compile(r"/(?:\d+|\{[^}]+\}|:[a-zA-Z_]+)(?:/|$)")


def has_object_id_segment(path: str) -> bool:
    return bool(_ID_SEGMENT_RE.search(path or ""))


class Provenance(str, Enum):
    """How we came to know that an endpoint exists."""

    RUNTIME_OBSERVED = "runtime_observed"    # we issued a request but it was a miss (404/…)
    DOCUMENTED = "documented"                # declared in an OpenAPI/Swagger document
    CLIENT_DISCOVERED = "client_discovered"  # referenced by the front-end JavaScript
    SOURCE_DISCOVERED = "source_discovered"  # found in target-linked public source code
    RUNTIME_CONFIRMED = "runtime_confirmed"  # a routed response proved the route exists


def runtime_provenance_for(status: int | None) -> "Provenance":
    """Map an observed HTTP status to runtime provenance, consistently everywhere.

    A *routed* response confirms the route exists (2xx/3xx, or 401/403/405 — an
    auth boundary or method mismatch on a real resource). A 404 or a transport
    miss is only a runtime *observation*, never a confirmation.
    """
    if status is not None and ((200 <= status < 400) or status in (401, 403, 405)):
        return Provenance.RUNTIME_CONFIRMED
    return Provenance.RUNTIME_OBSERVED


# Classification vocabulary. Kept as plain strings (not an enum) because the
# LLM may legitimately propose a refinement and we want that to round-trip
# through JSON without ceremony.
CATEGORIES = (
    "rest-api",
    "graphql",
    "form-endpoint",
    "static-asset",
    "page",
    "documentation",
    "unknown",
)

AUTH_STATES = (
    "unauthenticated",       # observed reachable without credentials
    "likely-authenticated",  # 401/403, or evidence of an auth boundary
    "mixed",
    "unknown",
)


@dataclass
class Endpoint:
    """A single discovered surface. Merged in place when re-discovered."""

    method: str | None
    path: str

    category: str = "unknown"
    auth: str = "unknown"
    status: int | None = None
    content_type: str | None = None   # observed response Content-Type, when fetched

    # Free-form provenance markers. ``discovered_by`` names the *channel*
    # (crawl, openapi, javascript, source, ...); ``provenance`` names the
    # semantic class from the enum above. Both accumulate across channels.
    discovered_by: list[str] = field(default_factory=list)
    provenance: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)

    confidence: float = 0.5
    api_version: str | None = None
    notes: list[str] = field(default_factory=list)

    # Advisory fields written by the LLM semantic pass. They can *raise*
    # priority but never override a deterministic fact (status/provenance).
    business_object: str | None = None
    llm_interest: float = 0.0
    llm_reason: str | None = None

    priority_score: float = 0.0
    priority_reason: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Identity used for dedupe/merge: normalised method + path."""
        return f"{(self.method or 'GET').upper()} {self.path}"

    def add_evidence(self, note: str) -> None:
        if note and note not in self.evidence:
            self.evidence.append(note)

    def mark(self, channel: str, provenance: Provenance | str | None = None) -> None:
        if channel and channel not in self.discovered_by:
            self.discovered_by.append(channel)
        if provenance is not None:
            value = provenance.value if isinstance(provenance, Provenance) else str(provenance)
            if value not in self.provenance:
                self.provenance.append(value)

    def merge(self, other: "Endpoint") -> None:
        """Fold another observation of the same (method, path) into this one.

        Lists are unioned so multi-source discovery is preserved (an endpoint
        seen in both the OpenAPI spec *and* the client JS is a stronger signal
        than either alone). A concrete runtime status always wins over ``None``.
        """
        for chan in other.discovered_by:
            if chan not in self.discovered_by:
                self.discovered_by.append(chan)
        for prov in other.provenance:
            if prov not in self.provenance:
                self.provenance.append(prov)
        for ev in other.evidence:
            self.add_evidence(ev)
        for n in other.notes:
            if n not in self.notes:
                self.notes.append(n)

        # A real observation beats an unobserved claim.
        if other.status is not None and self.status is None:
            self.status = other.status
        if not self.content_type and other.content_type:
            self.content_type = other.content_type
        # Fill blanks, but never downgrade a decided classification to unknown.
        if self.category in ("unknown", None) and other.category not in ("unknown", None):
            self.category = other.category
        if self.auth in ("unknown", None) and other.auth not in ("unknown", None):
            self.auth = other.auth
        elif (self.auth not in ("unknown", None, "mixed")
              and other.auth not in ("unknown", None)
              and self.auth != other.auth):
            # Two channels disagree (e.g. source says public, live spec requires
            # auth) — record the conflict rather than letting discovery order decide.
            self.auth = "mixed"
        if not self.api_version and other.api_version:
            self.api_version = other.api_version
        if not self.business_object and other.business_object:
            self.business_object = other.business_object
        self.confidence = max(self.confidence, other.confidence)
        self.llm_interest = max(self.llm_interest, other.llm_interest)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunStats:
    """Counters that make the run auditable and drive adaptive backoff."""

    requests: int = 0
    cache_hits: int = 0
    timeouts: int = 0
    rate_limits: int = 0
    redirects: int = 0
    errors: int = 0
    discovered: int = 0
    classified: int = 0
    llm_calls: int = 0
    unsafe_refused: int = 0
    discovery_channels: dict[str, int] = field(default_factory=dict)

    def channel_yield(self, channel: str, n: int = 1) -> None:
        if n:
            self.discovery_channels[channel] = self.discovery_channels.get(channel, 0) + n

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunState:
    """Everything the controller accumulates over a single run."""

    target: str            # normalised base URL of the target
    host: str              # bare host of the target to scan
    endpoints: dict[str, Endpoint] = field(default_factory=dict)
    stats: RunStats = field(default_factory=RunStats)

    # Artifacts surfaced by one channel and consumed by another: discovered
    # spec URLs, JS bundle URLs, advertised source repositories, etc.
    artifacts: dict[str, list] = field(default_factory=dict)
    fingerprint: dict = field(default_factory=dict)
    started_at: str | None = None
    duration_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)
    # Prompt-injection-shaped content detected on the target (source URL + snippet).
    injections: list[dict] = field(default_factory=list)
    # Inline <script> bodies collected during the crawl, analysed by the JS channel
    # (bounded — see add_inline_script). Kept off the serialised report.
    inline_scripts: list[str] = field(default_factory=list)

    def add(self, endpoint: Endpoint) -> Endpoint:
        """Insert or merge an endpoint by identity; returns the stored record."""
        existing = self.endpoints.get(endpoint.key)
        if existing is not None:
            existing.merge(endpoint)
            return existing
        self.endpoints[endpoint.key] = endpoint
        self.stats.discovered += 1
        return endpoint

    def artifact(self, kind: str, value) -> bool:
        """Record a cross-channel artifact. Returns True if it was new."""
        bucket = self.artifacts.setdefault(kind, [])
        if value in bucket:
            return False
        bucket.append(value)
        return True

    def get_artifacts(self, kind: str) -> list:
        return self.artifacts.get(kind, [])

    def add_inline_script(self, body: str, *, cap: int = 12) -> None:
        """Keep a bounded, de-duplicated set of inline <script> bodies."""
        if body and body not in self.inline_scripts and len(self.inline_scripts) < cap:
            self.inline_scripts.append(body)

    def endpoint_list(self) -> list[Endpoint]:
        return list(self.endpoints.values())

    def note(self, message: str) -> None:
        if message and message not in self.notes:
            self.notes.append(message)
