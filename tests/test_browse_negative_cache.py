import time
from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import app
from app.api.indexers import load_detailed_indexers
from app.config import get_settings
from app.services.cache import (
    clear_browse_backend_unsupported_in_cache,
    clear_browse_negative_cache,
    is_browse_backend_unsupported_in_cache,
    record_browse_backend_unsupported_in_cache,
)
from app.services.jackett_client import (
    JackettAuthError,
    circuit_breaker,
)
from app.services.jackett_client import probe as jc_probe
from app.services.jackett_client import search as jc_search
from app.services.jackett_client import (
    test_jackett_indexer as probe_jackett_indexer,
)
from app.services.jackett_client.search import _fetch_results_from_jackett
from tests.conftest import TEST_APP_AUTH_TOKEN, TEST_JACKETT_URL

AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}

SAMPLE_TORZNAB_OK = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">
  <channel>
    <item>
      <title>Browse Item 1</title>
      <size>1024</size>
      <torznab:attr name="seeders" value="10" />
    </item>
  </channel>
</rss>"""

SAMPLE_TORZNAB_UNSUPPORTED = b'<error code="202" description="No such function"/>'
SAMPLE_TORZNAB_AUTH_ERROR = b'<error code="100" description="Incorrect user credentials"/>'


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Item 3: In-memory negative cache for queryless browse
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_browse_negative_cache_short_circuits_both_backends_without_semaphore() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if "/results/torznab" in request.url.path:
            return httpx.Response(200, content=SAMPLE_TORZNAB_UNSUPPORTED)
        return httpx.Response(400, json={"error": "query required"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        # First browse call hits JSON (400) -> Torznab (202 unsupported) -> [].
        res1 = await _fetch_results_from_jackett("idx_nobrowse", "", "cookie=1", client=mock_client)
        assert res1 == []
        assert len(calls) == 2

        # Second browse call short-circuits before acquiring semaphore and makes 0 upstream calls.
        with patch.object(
            jc_search, "get_indexer_semaphore", side_effect=AssertionError("semaphore should not be acquired")
        ):
            res2 = await _fetch_results_from_jackett("idx_nobrowse", "", "cookie=1", client=mock_client)
        assert res2 == []
        assert len(calls) == 2

        # force=True bypasses the negative cache and re-probes upstream.
        res3 = await _fetch_results_from_jackett("idx_nobrowse", "", "cookie=1", client=mock_client, force=True)
        assert res3 == []
        assert len(calls) == 4


@pytest.mark.asyncio
async def test_browse_negative_cache_skips_json_when_torznab_succeeds() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if "/results/torznab" in request.url.path:
            return httpx.Response(200, content=SAMPLE_TORZNAB_OK)
        return httpx.Response(501, json={"error": "not implemented"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        res1 = await _fetch_results_from_jackett("idx_tz_only", "", "cookie=1", client=mock_client)
        assert len(res1) == 1
        assert calls == [
            "/api/v2.0/indexers/idx_tz_only/results",
            "/api/v2.0/indexers/idx_tz_only/results/torznab/api",
        ]

        # Second call skips JSON and goes straight to Torznab (1 upstream call).
        calls.clear()
        res2 = await _fetch_results_from_jackett("idx_tz_only", "", "cookie=1", client=mock_client)
        assert len(res2) == 1
        assert calls == ["/api/v2.0/indexers/idx_tz_only/results/torznab/api"]


@pytest.mark.asyncio
async def test_browse_negative_cache_category_scope_isolation() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, str(request.url.query)))
        if "Category" in str(request.url.query) or "cat=2000" in str(request.url.query):
            if "/results/torznab" in request.url.path:
                return httpx.Response(200, content=b'<error code="201" description="Missing parameter"/>')
            return httpx.Response(400, json={"error": "bad category"})
        return httpx.Response(200, json={"Results": [{"Title": "Uncategorized Hit"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        # Category-scoped browse fails with 400 + Torznab 201 (parameter-level).
        res_cat = await _fetch_results_from_jackett("idx_cat", "", "cookie=1", client=mock_client, categories=["2000"])
        assert res_cat == []

        # Uncategorized browse is NOT blocked by the category-scoped 400 cache entry.
        res_all = await _fetch_results_from_jackett("idx_cat", "", "cookie=1", client=mock_client)
        assert len(res_all) == 1
        assert res_all[0]["Title"] == "Uncategorized Hit"


@pytest.mark.asyncio
async def test_browse_negative_cache_does_not_cache_transient_or_auth_errors() -> None:
    def handler_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server error"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_500)) as mock_client:
        with pytest.raises(httpx.HTTPStatusError):
            await _fetch_results_from_jackett("idx_500", "", "cookie=1", client=mock_client)
    assert not is_browse_backend_unsupported_in_cache("idx_500", "json", ())

    def handler_tz_auth(request: httpx.Request) -> httpx.Response:
        if "/results/torznab" in request.url.path:
            return httpx.Response(200, content=SAMPLE_TORZNAB_AUTH_ERROR)
        return httpx.Response(400, json={"error": "bad request"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_tz_auth)) as mock_client:
        with pytest.raises(JackettAuthError):
            await _fetch_results_from_jackett("idx_auth", "", "cookie=1", client=mock_client)
    # JSON 400 was recorded, but Torznab auth error must NOT be negatively cached.
    assert is_browse_backend_unsupported_in_cache("idx_auth", "json", ())
    assert not is_browse_backend_unsupported_in_cache("idx_auth", "torznab", ())


def test_browse_negative_cache_ttl_and_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    import time as time_module

    now = 1000.0
    monkeypatch.setattr(time_module, "monotonic", lambda: now)

    record_browse_backend_unsupported_in_cache("idx_ttl", "json", (), ttl_seconds=10.0)
    assert is_browse_backend_unsupported_in_cache("idx_ttl", "json", ()) is True
    # Unscoped () entry also matches category-scoped lookups.
    assert is_browse_backend_unsupported_in_cache("idx_ttl", "json", ("2000",)) is True

    now = 1011.0
    assert is_browse_backend_unsupported_in_cache("idx_ttl", "json", ()) is False

    record_browse_backend_unsupported_in_cache("idx_ttl", "torznab", ("5000",), ttl_seconds=60.0)
    assert is_browse_backend_unsupported_in_cache("idx_ttl", "torznab", ("5000",)) is True
    clear_browse_negative_cache()
    assert is_browse_backend_unsupported_in_cache("idx_ttl", "torznab", ("5000",)) is False


@pytest.mark.asyncio
async def test_load_detailed_indexers_clears_browse_negative_cache() -> None:
    record_browse_backend_unsupported_in_cache("idx_refresh", "json", ())
    assert is_browse_backend_unsupported_in_cache("idx_refresh", "json", ()) is True

    with (
        patch("app.api.indexers.get_jackett_cookie_cached", new=AsyncMock(return_value="cookie=1")),
        patch("app.api.indexers.get_detailed_configured_indexers", new=AsyncMock(return_value=[])),
    ):
        await load_detailed_indexers(refresh=True)

    assert is_browse_backend_unsupported_in_cache("idx_refresh", "json", ()) is False


def test_browse_negative_cache_lru_eviction_sweep_and_zero_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    import time as time_module

    from app.config import Settings
    from app.services import cache as cache_module

    now = 2000.0
    monkeypatch.setattr(time_module, "monotonic", lambda: now)

    bounded = Settings(NEGATIVE_CACHE_MAX_ENTRIES=2)
    record_browse_backend_unsupported_in_cache("idx_a", "json", ("2000",), ttl_seconds=60.0, settings=bounded)
    record_browse_backend_unsupported_in_cache("idx_b", "json", ("5000",), ttl_seconds=60.0, settings=bounded)

    # Reading idx_a refreshes its recency so idx_b becomes the least-recently-used key.
    assert is_browse_backend_unsupported_in_cache("idx_a", "json", ("2000",)) is True

    # Updating an existing key does not grow cache size.
    record_browse_backend_unsupported_in_cache("idx_a", "json", ("2000",), ttl_seconds=120.0, settings=bounded)
    assert len(cache_module._browse_negative_cache) == 2

    # Inserting a third key evicts idx_b (LRU) while keeping idx_a and idx_c.
    record_browse_backend_unsupported_in_cache("idx_c", "json", ("3000",), ttl_seconds=60.0, settings=bounded)
    assert len(cache_module._browse_negative_cache) == 2
    assert is_browse_backend_unsupported_in_cache("idx_b", "json", ("5000",)) is False
    assert is_browse_backend_unsupported_in_cache("idx_a", "json", ("2000",)) is True
    assert is_browse_backend_unsupported_in_cache("idx_c", "json", ("3000",)) is True

    # Expired entries are swept before enforcing cap so active entries are not evicted.
    now = 2070.0  # idx_c (exp 2060) expired, idx_a (exp 2120) still active.
    record_browse_backend_unsupported_in_cache("idx_d", "json", ("4000",), ttl_seconds=60.0, settings=bounded)
    assert len(cache_module._browse_negative_cache) == 2
    assert is_browse_backend_unsupported_in_cache("idx_a", "json", ("2000",)) is True
    assert is_browse_backend_unsupported_in_cache("idx_d", "json", ("4000",)) is True

    # NEGATIVE_CACHE_MAX_ENTRIES=0 disables recording without raising.
    clear_browse_negative_cache()
    disabled = Settings(NEGATIVE_CACHE_MAX_ENTRIES=0)
    record_browse_backend_unsupported_in_cache("idx_zero", "json", (), ttl_seconds=60.0, settings=disabled)
    assert len(cache_module._browse_negative_cache) == 0


def test_clear_browse_backend_unsupported_in_cache_targets_indexer_backend_and_scope() -> None:
    record_browse_backend_unsupported_in_cache("idx_a", "json", ())
    record_browse_backend_unsupported_in_cache("idx_a", "json", ("2000",))
    record_browse_backend_unsupported_in_cache("idx_a", "json", ("5000",))
    record_browse_backend_unsupported_in_cache("idx_a", "torznab", ("2000",))
    record_browse_backend_unsupported_in_cache("idx_b", "json", ("2000",))

    clear_browse_backend_unsupported_in_cache("idx_a", "json", ("2000",))

    assert is_browse_backend_unsupported_in_cache("idx_a", "json", ()) is False
    assert is_browse_backend_unsupported_in_cache("idx_a", "json", ("2000",)) is False
    assert is_browse_backend_unsupported_in_cache("idx_a", "json", ("5000",)) is True
    assert is_browse_backend_unsupported_in_cache("idx_a", "torznab", ("2000",)) is True
    assert is_browse_backend_unsupported_in_cache("idx_b", "json", ("2000",)) is True


@pytest.mark.asyncio
async def test_browse_negative_cache_evicts_json_on_force_retry_recovery() -> None:
    calls: list[str] = []
    json_recovered = False

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if "/results/torznab" in request.url.path:
            return httpx.Response(200, content=SAMPLE_TORZNAB_UNSUPPORTED)
        if json_recovered:
            return httpx.Response(200, json={"Results": [{"Title": "Recovered JSON"}]})
        return httpx.Response(400, json={"error": "query required"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        assert await _fetch_results_from_jackett("idx_rec_json", "", "cookie=1", client=mock_client) == []
        assert is_browse_backend_unsupported_in_cache("idx_rec_json", "json", ()) is True
        assert is_browse_backend_unsupported_in_cache("idx_rec_json", "torznab", ()) is True

        # Non-empty text query with force=True must NOT evict browse negative cache.
        json_recovered = True
        text_res = await _fetch_results_from_jackett(
            "idx_rec_json", "ubuntu", "cookie=1", client=mock_client, force=True
        )
        assert len(text_res) == 1
        assert is_browse_backend_unsupported_in_cache("idx_rec_json", "json", ()) is True

        # Forced queryless browse recovers on JSON and evicts the JSON negative cache entry.
        forced_res = await _fetch_results_from_jackett("idx_rec_json", "", "cookie=1", client=mock_client, force=True)
        assert len(forced_res) == 1
        assert is_browse_backend_unsupported_in_cache("idx_rec_json", "json", ()) is False

        # Subsequent normal browse resumes using JSON directly.
        calls.clear()
        normal_res = await _fetch_results_from_jackett("idx_rec_json", "", "cookie=1", client=mock_client)
        assert len(normal_res) == 1
        assert calls == ["/api/v2.0/indexers/idx_rec_json/results"]


@pytest.mark.asyncio
async def test_browse_negative_cache_evicts_torznab_only_on_force_fallback_recovery() -> None:
    calls: list[str] = []
    torznab_recovered = False

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if "/results/torznab" in request.url.path:
            if torznab_recovered:
                return httpx.Response(200, content=SAMPLE_TORZNAB_OK)
            return httpx.Response(200, content=SAMPLE_TORZNAB_UNSUPPORTED)
        return httpx.Response(501, json={"error": "not implemented"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        assert await _fetch_results_from_jackett("idx_rec_tz", "", "cookie=1", client=mock_client) == []
        assert is_browse_backend_unsupported_in_cache("idx_rec_tz", "json", ()) is True
        assert is_browse_backend_unsupported_in_cache("idx_rec_tz", "torznab", ()) is True

        torznab_recovered = True
        forced_res = await _fetch_results_from_jackett("idx_rec_tz", "", "cookie=1", client=mock_client, force=True)
        assert len(forced_res) == 1
        assert is_browse_backend_unsupported_in_cache("idx_rec_tz", "json", ()) is True
        assert is_browse_backend_unsupported_in_cache("idx_rec_tz", "torznab", ()) is False

        # Subsequent normal browse skips JSON and uses recovered Torznab directly.
        calls.clear()
        normal_res = await _fetch_results_from_jackett("idx_rec_tz", "", "cookie=1", client=mock_client)
        assert len(normal_res) == 1
        assert calls == ["/api/v2.0/indexers/idx_rec_tz/results/torznab/api"]


# ---------------------------------------------------------------------------
# Item 5: Propagate Jackett auth & insecure URL errors from indexer test probe
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_test_jackett_indexer_raises_400_on_insecure_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JACKETT_API_URL", "http://public.example.com")
    monkeypatch.setenv("ALLOW_INSECURE_HTTP", "false")
    from app.config import reset_settings_cache

    reset_settings_cache()

    with pytest.raises(HTTPException) as exc_info:
        await probe_jackett_indexer("idx1", "cookie=1")
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_test_jackett_indexer_propagates_jackett_auth_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Unauthorized")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        with patch.object(jc_probe, "get_http_client", return_value=mock_client):
            with pytest.raises(JackettAuthError):
                await probe_jackett_indexer("idx1", "cookie=1")


def test_api_test_indexer_returns_502_on_auth_error_without_mutating_circuit_breaker(client: TestClient) -> None:
    # Closed circuit breaker stays closed.
    circuit_breaker.reset()
    assert circuit_breaker.get_state("idx_cb") == "closed"
    with (
        patch(
            "app.api.routes.ensure_jackett_auth_and_indexers",
            new=AsyncMock(return_value=("cookie=1", ["idx_cb"])),
        ),
        patch("app.api.routes.test_jackett_indexer", new=AsyncMock(side_effect=JackettAuthError("bad api key"))),
    ):
        resp = client.post("/indexers/idx_cb/test", headers=AUTH_HEADERS)
    assert resp.status_code == 502
    assert resp.json()["detail"] == "Authentication failed with Jackett API"
    assert circuit_breaker.get_state("idx_cb") == "closed"

    # Half-open circuit breaker stays half-open (not tripped back to open).
    circuit_breaker.reset()
    for _ in range(5):
        circuit_breaker.record_failure("idx_half")
    cooldown = get_settings().CIRCUIT_BREAKER_COOLDOWN_SECONDS
    circuit_breaker._states["idx_half"].opened_at = time.monotonic() - (cooldown + 1.0)
    assert circuit_breaker.get_state("idx_half") == "half_open"
    with (
        patch(
            "app.api.routes.ensure_jackett_auth_and_indexers",
            new=AsyncMock(return_value=("cookie=1", ["idx_half"])),
        ),
        patch("app.api.routes.test_jackett_indexer", new=AsyncMock(side_effect=JackettAuthError("bad api key"))),
    ):
        resp2 = client.post("/indexers/idx_half/test", headers=AUTH_HEADERS)
    assert resp2.status_code == 502
    assert circuit_breaker.get_state("idx_half") == "half_open"


def test_api_test_indexer_returns_400_on_insecure_url_without_mutating_circuit_breaker(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JACKETT_API_URL", "http://public.example.com")
    monkeypatch.setenv("ALLOW_INSECURE_HTTP", "false")
    from app.config import reset_settings_cache

    reset_settings_cache()
    circuit_breaker.reset()

    with patch(
        "app.api.routes.ensure_jackett_auth_and_indexers",
        new=AsyncMock(return_value=("cookie=1", ["idx_http"])),
    ):
        resp = client.post("/indexers/idx_http/test", headers=AUTH_HEADERS)
    assert resp.status_code == 400
    assert circuit_breaker.get_state("idx_http") == "closed"
    assert TEST_JACKETT_URL  # silence unused import check if any
