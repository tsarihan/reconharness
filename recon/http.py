"""Deterministic, safety-first HTTP layer.

This module is where the recon-only guarantee lives *in code* rather than in a
comment, and where all the real-world messiness (timeouts, redirects, WAF-like
rate limiting) is handled in one auditable place. Nothing above this layer is
allowed to touch the network directly.

Design rules encoded here:

* **Read-only, always.** Only GET/HEAD/OPTIONS ever leave the process. Any
  attempt to issue a state-changing method raises ``UnsafeMethodError`` — the
  boundary is enforced, not merely documented.
* **Bounded and polite.** A hard global request budget, a per-request delay,
  a body-size cap, and adaptive backoff when the target pushes back (429).
* **In scope.** Requests (including redirect targets) must stay on the target
  host; the only exception is an explicitly allow-listed off-site host used for
  read-only inspection of a target-advertised source repository.
* **Deterministic and cheap to re-run.** Every observation is deduped in
  memory and cached to disk. Crucially, the cache preserves the *observed*
  status: a cached 404 is returned as a 404 observation, never silently
  normalised into a 200 or a "success from cache".
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse, urlunparse

import requests

from .injection import find_injection
from .models import RunStats

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class UnsafeMethodError(RuntimeError):
    """Raised when something asks the client to issue a state-changing request."""


@dataclass
class Response:
    """A normalised, cache-friendly view of one HTTP exchange."""

    url: str
    method: str
    status: int | None
    headers: dict = field(default_factory=dict)
    body: str = ""
    elapsed: float = 0.0
    from_cache: bool = False
    error: str | None = None
    final_url: str | None = None  # set when redirects were followed

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 400

    @property
    def content_type(self) -> str:
        return (self.headers.get("content-type") or "").split(";")[0].strip().lower()

    def header(self, name: str, default: str = "") -> str:
        return self.headers.get(name.lower(), default)

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "method": self.method,
            "status": self.status,
            "headers": self.headers,
            "body": self.body,
            "elapsed": self.elapsed,
            "from_cache": True,  # anything reloaded from disk is, by definition, cached
            "error": self.error,
            "final_url": self.final_url,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Response":
        return cls(
            url=d["url"],
            method=d["method"],
            status=d["status"],
            headers=d.get("headers", {}),
            body=d.get("body", ""),
            elapsed=d.get("elapsed", 0.0),
            from_cache=True,
            error=d.get("error"),
            final_url=d.get("final_url"),
        )


class SafeHTTPClient:
    """The single choke point for all network access."""

    REDIRECT_CODES = {301, 302, 303, 307, 308}

    def __init__(
        self,
        base_url: str,
        *,
        host: str,
        stats: RunStats | None = None,
        budget: int = 120,
        delay: float = 0.7,
        timeout: float = 10.0,
        max_retries: int = 2,
        max_redirects: int = 5,
        max_body: int = 500_000,
        cache_dir: str | None = None,
        cache_ttl: float | None = 6 * 3600,
        extra_hosts: set[str] | None = None,
        user_agent: str = "recon-harness/1.0 (+recon-only)",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.host = host.lower()
        self.stats = stats if stats is not None else RunStats()
        self.budget = budget
        self.delay = delay
        self.min_delay = delay
        self.max_delay = max(delay * 16, 8.0)
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_redirects = max_redirects
        self.max_body = max_body
        self.backoff_base = 0.8
        # A cached observation older than this is treated as a miss and re-fetched;
        # the target may have changed since, so we don't replay a stale status.
        self.cache_ttl = cache_ttl
        # Scope: the target host plus its www<->apex canonical variant (a domain-only
        # target commonly 301s between the two), plus any explicitly permitted host.
        self.allowed_hosts = {self.host, self._canonical_variant(self.host)}
        self.allowed_hosts |= {h.lower() for h in (extra_hosts or set())}

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept": "*/*"})

        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        self._seen: dict[str, Response] = {}   # in-memory dedupe within a run
        self._last_request_ts = 0.0
        # Prompt-injection-shaped content observed on the target, with the URL it
        # was found at as provenance. Reported as a finding, not just filtered.
        self.injections: list[dict] = []

    # -- scope / normalisation ------------------------------------------------

    def normalize(self, url: str) -> str:
        """Resolve relative URLs against the base and strip fragments."""
        absolute = urljoin(self.base_url + "/", url)
        parts = urlparse(absolute)
        # Drop fragments; keep query. Collapse duplicate slashes in the path.
        path = parts.path or "/"
        while "//" in path:
            path = path.replace("//", "/")
        return urlunparse((parts.scheme, parts.netloc, path, parts.params, parts.query, ""))

    @staticmethod
    def _canonical_variant(host: str) -> str:
        """The www<->apex counterpart of a host (www.<host> <-> <host>)."""
        return host[4:] if host.startswith("www.") else "www." + host

    def in_scope(self, url: str) -> bool:
        # Use hostname (never a raw netloc split): a URL that smuggles the
        # target host in as userinfo ("https://<target host>:443@<other host>/x")
        # has a netloc starting with the target host, but its real host is the
        # other one — hostname parses userinfo/port correctly.
        host = (urlparse(url).hostname or "").lower()
        return host in self.allowed_hosts

    def allow_host(self, host: str) -> None:
        """Permit read-only requests to an additional host (e.g. raw.githubusercontent.com)."""
        self.allowed_hosts.add(host.lower())

    # -- public request API ---------------------------------------------------

    def get(self, url: str) -> Response:
        return self.request("GET", url)

    def head(self, url: str) -> Response:
        return self.request("HEAD", url)

    def options(self, url: str) -> Response:
        return self.request("OPTIONS", url)

    def budget_remaining(self) -> int:
        return max(0, self.budget - self.stats.requests)

    def request(self, method: str, url: str) -> Response:
        method = method.upper()
        if method not in SAFE_METHODS:
            # This should never fire in normal operation — the discovery code
            # records write operations as intel instead of issuing them — but
            # the guard makes the boundary real.
            self.stats.unsafe_refused += 1
            raise UnsafeMethodError(f"refused {method} {url}: reconnaissance is read-only")

        url = self.normalize(url)
        # Every request is scope-locked to the allowlisted hosts (the target, plus
        # any host explicitly permitted via allow_host, e.g. a target-advertised
        # source repo). There is no bypass flag — off-allowlist requests never go out.
        if not self.in_scope(url):
            return Response(url, method, None, error="out-of-scope")

        key = self._cache_key(method, url)

        # 1) in-memory dedupe: never issue the same request twice in one run.
        if key in self._seen:
            self.stats.cache_hits += 1
            return self._seen[key]

        # 2) disk cache: cheap, deterministic re-runs. Observed status preserved.
        cached = self._load_cache(key)
        if cached is not None:
            self.stats.cache_hits += 1
            self._seen[key] = cached
            # Re-scan the cached body: a cached re-run must still report the same
            # prompt-injection findings, not silently drop them.
            self._scan_for_injection(url, method, cached)
            return cached

        # 3) budget: stop hammering once we've spent our allowance.
        if self.stats.requests >= self.budget:
            return Response(url, method, None, error="budget-exhausted")

        resp = self._request_with_retries(method, url)
        # Remember and persist only STABLE observations. A transient throttle or
        # server error (429/503/5xx) — or a transport failure (status None) — must
        # not be remembered, or a later reference to the same URL would replay the
        # stale "rate-limited"/"unavailable" from memory (or disk) instead of
        # re-observing the route's real state.
        stable = resp.status is not None and resp.status != 429 and resp.status < 500
        if stable:
            self._seen[key] = resp
            self._store_cache(key, resp)
        self._scan_for_injection(url, method, resp)
        return resp

    def _scan_for_injection(self, url: str, method: str, resp: "Response") -> None:
        """Flag prompt-injection-shaped content on the target (once per URL)."""
        if not resp.body or any(f["source"] == url for f in self.injections):
            return
        snippet = find_injection(resp.body)
        if snippet:
            self.injections.append({"source": url, "method": method,
                                    "status": resp.status, "snippet": snippet})

    # -- the messy part: retries, backoff, redirects --------------------------

    def _request_with_retries(self, method: str, url: str) -> Response:
        current = url
        hops = 0
        attempt = 0
        backoff = self.backoff_base
        throttled = False  # did this request hit a 429/503 during its retries?

        while True:
            # Count every network attempt against the budget — including retries
            # and redirect hops — and stop before exceeding it, so a timeout or
            # 429 storm can never push total requests past the cap.
            if self.stats.requests >= self.budget:
                return Response(url, method, None, error="budget-exhausted")
            self._pace()
            self.stats.requests += 1
            started = _monotonic()
            try:
                r = self.session.request(
                    method, current, timeout=self.timeout,
                    allow_redirects=False, stream=True,
                )
            except requests.Timeout:
                self.stats.timeouts += 1
                if attempt >= self.max_retries:
                    return Response(current, method, None, error="timeout")
                attempt += 1
                time.sleep(backoff)
                backoff *= 2
                continue
            except requests.RequestException as exc:
                self.stats.errors += 1
                if attempt >= self.max_retries:
                    return Response(current, method, None, error=type(exc).__name__)
                attempt += 1
                time.sleep(backoff)
                backoff *= 2
                continue

            elapsed = _monotonic() - started
            headers = {k.lower(): v for k, v in r.headers.items()}
            status = r.status_code
            body = self._read_body(r)

            # Rate limiting / WAF-like pushback: slow down and retry a bounded
            # number of times, honouring Retry-After when present. This also covers
            # a 403 that is a Cloudflare challenge or an API rate-limit (GitHub
            # returns 403 with x-ratelimit-remaining: 0) rather than a real auth
            # boundary — those must not be recorded as an authenticated live route.
            block = _soft_block_reason(status, headers, body)
            if block:
                # Only genuine rate-limiting increments the rate-limit counter; a
                # 503 (maintenance/overload) or a WAF challenge is pushback of a
                # different kind and shouldn't inflate that stat.
                if block == "rate-limited":
                    self.stats.rate_limits += 1
                self._throttle_up()
                throttled = True
                wait = self._retry_after(headers, backoff)
                # If the server asked us to wait longer than we're willing to (a
                # long Retry-After), stop retrying rather than come back early and
                # hammer it — that is the respectful response to explicit pushback.
                asked = self._retry_after_seconds(headers)
                give_up = attempt >= self.max_retries or (asked is not None and asked > self.max_delay)
                if give_up:
                    final_status = None if status == 403 else status
                    return Response(current, method, final_status, headers, body,
                                    elapsed, error=block)
                attempt += 1
                time.sleep(wait)
                backoff *= 2
                continue

            # Redirects: follow manually so we can count hops and re-check scope
            # on every hop. An off-scope redirect is recorded but not followed.
            if status in self.REDIRECT_CODES and headers.get("location"):
                self.stats.redirects += 1
                nxt = self.normalize(urljoin(current, headers["location"]))
                if hops >= self.max_redirects:
                    return Response(url, method, status, headers, body, elapsed,
                                    error="too-many-redirects", final_url=nxt)
                if not self.in_scope(nxt):
                    return Response(url, method, status, headers, body, elapsed,
                                    error="redirect-out-of-scope", final_url=nxt)
                hops += 1
                attempt = 0
                current = nxt
                continue

            # A request that completed without ever being throttled means the
            # target is healthy; decay any earlier 429-induced slowdown one step
            # back toward the base delay so a past rate-limit doesn't drag out the
            # whole run. A 429 seen *within this request* keeps the elevated delay
            # so the pushback still protects the next few requests.
            if not throttled and status is not None and status < 500:
                self.delay = max(self.min_delay, self.delay * 0.5)
            final = current if current != url else None
            return Response(url, method, status, headers, body, elapsed, final_url=final)

    # -- helpers --------------------------------------------------------------

    def _pace(self) -> None:
        """Respect the politeness delay between successive network requests."""
        wait = self.delay - (_monotonic() - self._last_request_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_request_ts = _monotonic()

    def _throttle_up(self) -> None:
        """Adaptive slow-down: back off globally when the target rate-limits us.

        A floor ensures a 429 introduces real pacing even when the base delay is 0
        (otherwise ``0 * 2`` stays 0 and the adaptive slow-down never engages)."""
        self.delay = min(max(self.delay * 2, 0.5), self.max_delay)

    def _retry_after_seconds(self, headers: dict) -> float | None:
        """The server's requested wait, in seconds, from Retry-After in either
        RFC 9110 form (delta-seconds or HTTP-date). None if the header is absent."""
        raw = headers.get("retry-after")
        if not raw:
            return None
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
        try:  # HTTP-date form, e.g. "Wed, 21 Oct 2026 07:28:00 GMT"
            from datetime import datetime, timezone
            from email.utils import parsedate_to_datetime
            when = parsedate_to_datetime(raw)
            now = datetime.now(when.tzinfo or timezone.utc)
            delta = (when - now).total_seconds()
            return delta if delta > 0 else 0.0
        except Exception:
            return None

    def _retry_after(self, headers: dict, fallback: float) -> float:
        """The wait to actually sleep before a retry — the server's Retry-After
        (capped at max_delay so a short retry doesn't stall), else the fallback.
        A Retry-After longer than max_delay is handled by the caller, which stops
        retrying rather than coming back early."""
        secs = self._retry_after_seconds(headers)
        return min(secs, self.max_delay) if secs is not None else fallback

    def _read_body(self, r: requests.Response) -> str:
        try:
            raw = r.raw.read(self.max_body + 1, decode_content=True) or b""
        except Exception:
            # The streamed read failed mid-body; the fallback re-reads the same
            # (possibly broken) stream, so guard it too rather than propagate.
            try:
                raw = (r.content or b"")[: self.max_body + 1]
            except Exception:
                raw = b""
        finally:
            r.close()
        if len(raw) > self.max_body:
            raw = raw[: self.max_body]
        encoding = r.encoding or "utf-8"
        try:
            return raw.decode(encoding, errors="replace")
        except (LookupError, TypeError):
            return raw.decode("utf-8", errors="replace")

    # -- cache ----------------------------------------------------------------

    def _cache_key(self, method: str, url: str) -> str:
        return hashlib.sha256(f"{method} {url}".encode("utf-8")).hexdigest()

    def _cache_file(self, key: str) -> str | None:
        if not self.cache_dir:
            return None
        return os.path.join(self.cache_dir, f"{key}.json")

    def _load_cache(self, key: str) -> Response | None:
        path = self._cache_file(key)
        if not path or not os.path.exists(path):
            return None
        # Past its TTL a cached observation may no longer reflect the live target,
        # so treat a stale entry as a miss and re-observe rather than replay it.
        if self.cache_ttl is not None:
            try:
                if (time.time() - os.path.getmtime(path)) > self.cache_ttl:
                    return None
            except OSError:
                return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return Response.from_dict(json.load(fh))
        except (OSError, ValueError, KeyError):
            return None

    def _store_cache(self, key: str, resp: Response) -> None:
        path = self._cache_file(key)
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(resp.to_dict(), fh)
        except OSError:
            pass


def _soft_block_reason(status: int | None, headers: dict, body: str | None) -> str | None:
    """Classify a response as transient pushback rather than a real observation.

    429/503 are always rate-limiting. A 403 is only pushback when it is a
    Cloudflare challenge (``cf-mitigated: challenge``, or a challenge-page body on
    a Cloudflare-fronted host) or an API rate-limit (``x-ratelimit-remaining: 0``);
    a plain 403 is a genuine auth boundary and is left alone.
    """
    if status == 429:
        return "rate-limited"
    if status == 503:               # maintenance/overload — pushback, not a rate-limit
        return "unavailable"
    if status != 403:
        return None
    if "challenge" in headers.get("cf-mitigated", "").lower():
        return "cf-challenge"
    if headers.get("x-ratelimit-remaining", "").strip() == "0":
        return "rate-limited"
    low = (body or "").lower()
    cloudflare = "cf-ray" in headers or "cloudflare" in headers.get("server", "").lower()
    if cloudflare and any(s in low for s in
                          ("just a moment", "cf-chl", "challenge-platform", "attention required")):
        return "cf-challenge"
    return None


def _monotonic() -> float:
    """Indirection kept so tests can stub timing without touching time.time."""
    return time.monotonic()
