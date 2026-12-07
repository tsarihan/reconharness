"""The cache must preserve the *observed* status.

The subtle failure this guards against: a cached 404 quietly turning into a 200
(or a "success, source=cache") on reload. A 404/401/403 is meaningful evidence
for the pentester, so the cache is an observation store, not a success store.
"""

import tempfile

from recon.http import Response, SafeHTTPClient, UnsafeMethodError, SAFE_METHODS


def _client(tmp):
    return SafeHTTPClient("https://target.test", host="target.test",
                          cache_dir=tmp, delay=0.0)


def test_cached_404_round_trips_as_404():
    with tempfile.TemporaryDirectory() as tmp:
        client = _client(tmp)
        url = client.normalize("/missing")
        key = client._cache_key("GET", url)

        # Store a genuine 404 observation.
        client._store_cache(key, Response(url, "GET", 404,
                                          headers={"content-type": "text/html"},
                                          body="not found"))

        reloaded = client._load_cache(key)
        assert reloaded is not None
        assert reloaded.status == 404          # <-- stays 404, not 200
        assert reloaded.from_cache is True
        assert reloaded.body == "not found"
        assert reloaded.ok is False


def test_get_serves_from_cache_without_network():
    with tempfile.TemporaryDirectory() as tmp:
        client = _client(tmp)
        url = client.normalize("/missing")
        key = client._cache_key("GET", url)
        client._store_cache(key, Response(url, "GET", 404, body="nope"))

        resp = client.get("/missing")

        assert resp.status == 404
        assert resp.from_cache is True
        assert client.stats.requests == 0     # no network request was issued
        assert client.stats.cache_hits == 1


def test_in_memory_dedupe_counts_hit():
    with tempfile.TemporaryDirectory() as tmp:
        client = _client(tmp)
        url = client.normalize("/seen")
        key = client._cache_key("GET", url)
        client._seen[key] = Response(url, "GET", 200, body="ok")

        first = client.get("/seen")
        assert first.status == 200
        assert client.stats.cache_hits == 1
        assert client.stats.requests == 0


def test_unsafe_methods_are_refused():
    with tempfile.TemporaryDirectory() as tmp:
        client = _client(tmp)
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            try:
                client.request(method, "/transfer")
            except UnsafeMethodError:
                continue
            raise AssertionError(f"{method} should have been refused")
        assert client.stats.unsafe_refused == 4
        assert "POST" not in SAFE_METHODS


def test_out_of_scope_is_not_fetched():
    with tempfile.TemporaryDirectory() as tmp:
        client = _client(tmp)
        resp = client.get("https://evil.test/x")
        assert resp.status is None
        assert resp.error == "out-of-scope"
        assert client.stats.requests == 0
