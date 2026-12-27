import asyncio
import json
import time
from concurrent.futures import BrokenExecutor
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import app
from app.api.indexers import (
    ensure_jackett_auth_and_indexers,
    get_indexer_ids_from_cache,
    load_detailed_indexers,
    reset_refresh_cooldown,
)
from app.api.streaming import managed_indexer_tasks, process_results_queue
from app.config import Settings, reset_settings_cache
from app.services import cache as cache_module
from app.services import utils as utils_module
from app.services.download_clients import (
    DownloadClientUpstreamError,
    TorrentAction,
    list_download_torrents_json,
    reset_download_client_state,
)
from app.services.download_clients.http import _qb_sessions
from app.services.download_clients.qbittorrent import (
    list_qb_torrents_with_telemetry,
    qb_perform_action,
)
from app.services.download_clients.qbittorrent.batch_helpers import _qb_fetch_existing_hashes_best_effort
from app.services.download_clients.schemas import ConfiguredClient, QbSessionState
from app.services.jackett_client.indexers import (
    _parse_indexers_json,
    fetch_indexers_data,
)
from app.services.jackett_client.pool import INVALID_RESPONSE_FORMAT
from app.services.jackett_client.retry import (
    _fetch_results_once,
    _parse_jackett_search_json,
)
from app.services.jackett_client.stream import (
    DEFAULT_RESULT_BATCH_SIZE,
    stream_jackett_results_for_indexer,
)
from app.services.resilience import CircuitBreaker
from app.services.torznab import StructuredSearchParams
from app.services.utils import ResultDeduplicator, trimmed_result

AUTH_HEADERS = {"Authorization": "Bearer test-token"}
TEST_JACKETT_URL = "https://jackett.test"
SAMPLE_TORRENT_BYTES = (
    b"d8:announce24:https://tracker.test/ann4:infod4:name10:sample.iso"
    b"12:piece lengthi16384e6:pieces20:12345678901234567890ee"
)


def _mock_async_client(handler: Any) -> httpx.AsyncClient:
    from tests.conftest import mock_async_client

    return mock_async_client(handler)


def _qb_cfg(
    url: str = "http://qbittorrent:8080",
    username: str = "admin",
    password: str = "secret",
) -> ConfiguredClient:
    from tests.conftest import make_qb_cfg

    return make_qb_cfg(url=url, username=username, password=password)


@pytest.fixture(autouse=True)
def _wave13_cleanup(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("JACKETT_API_URL", TEST_JACKETT_URL)
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("APP_AUTH_TOKEN", "test-token")
    reset_settings_cache()
    reset_download_client_state()
    reset_refresh_cooldown()
    cache_module.reset_cache_state()
    yield
    reset_download_client_state()
    reset_refresh_cooldown()
    cache_module.reset_cache_state()
    reset_settings_cache()


# ---------------------------------------------------------------------------
# 1. Offload large Jackett JSON parsing to the shared CPU pool
# ---------------------------------------------------------------------------


def test_jackett_json_process_pool_min_bytes_setting() -> None:
    assert Settings().JACKETT_JSON_PROCESS_POOL_MIN_BYTES == 65536
    assert Settings(JACKETT_JSON_PROCESS_POOL_MIN_BYTES=0).JACKETT_JSON_PROCESS_POOL_MIN_BYTES == 0
    with pytest.raises(ValidationError):
        Settings(JACKETT_JSON_PROCESS_POOL_MIN_BYTES=-1)


@pytest.mark.asyncio
async def test_fetch_results_once_threshold_gating_and_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JACKETT_JSON_PROCESS_POOL_MIN_BYTES", "256")
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "2")
    reset_settings_cache()

    req = httpx.Request("GET", f"{TEST_JACKETT_URL}/api/v2.0/indexers/idx1/results")
    small_resp = httpx.Response(200, json={"Results": [{"Title": "Small"}]}, request=req)
    large_resp = httpx.Response(200, json={"Results": [{"Title": "X" * 300}]}, request=req)

    mock_client = MagicMock(spec=httpx.AsyncClient)

    # Small payload parses inline without touching cpu_pool
    mock_client.get = AsyncMock(return_value=small_resp)
    with patch("app.services.jackett_client.retry.run_in_cpu_pool_with_fallback", new_callable=AsyncMock) as mock_pool:
        res = await _fetch_results_once(mock_client, str(req.url), {}, {}, "cookie")
        assert res == [{"Title": "Small"}]
        mock_pool.assert_not_awaited()

    # Large payload offloads to cpu_pool
    mock_client.get = AsyncMock(return_value=large_resp)
    with patch(
        "app.services.jackett_client.retry.run_in_cpu_pool_with_fallback",
        new_callable=AsyncMock,
        side_effect=lambda fn, content, **kw: fn(content),
    ) as mock_pool:
        res = await _fetch_results_once(mock_client, str(req.url), {}, {}, "cookie")
        assert res == [{"Title": "X" * 300}]
        mock_pool.assert_awaited_once()
        assert mock_pool.call_args.args[0] is _parse_jackett_search_json

    # Workers == 0 parses inline even for large payload
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "0")
    reset_settings_cache()
    with patch("app.services.jackett_client.retry.run_in_cpu_pool_with_fallback", new_callable=AsyncMock) as mock_pool:
        res = await _fetch_results_once(mock_client, str(req.url), {}, {}, "cookie")
        assert res == [{"Title": "X" * 300}]
        mock_pool.assert_not_awaited()


@pytest.mark.asyncio
async def test_fetch_indexers_data_threshold_gating_and_error_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JACKETT_JSON_PROCESS_POOL_MIN_BYTES", "128")
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "2")
    reset_settings_cache()

    req = httpx.Request("GET", f"{TEST_JACKETT_URL}/api/v2.0/indexers")
    small_resp = httpx.Response(200, json=[{"id": "a", "configured": True}], request=req)
    large_resp = httpx.Response(200, json=[{"id": "a", "configured": True, "pad": "Y" * 200}], request=req)

    mock_client = MagicMock(spec=httpx.AsyncClient)

    mock_client.get = AsyncMock(return_value=small_resp)
    with patch(
        "app.services.jackett_client.indexers.run_in_cpu_pool_with_fallback", new_callable=AsyncMock
    ) as mock_pool:
        data = await fetch_indexers_data("cookie", client=mock_client)
        assert data == [{"id": "a", "configured": True}]
        mock_pool.assert_not_awaited()

    mock_client.get = AsyncMock(return_value=large_resp)
    with patch(
        "app.services.jackett_client.indexers.run_in_cpu_pool_with_fallback",
        new_callable=AsyncMock,
        side_effect=lambda fn, content, **kw: fn(content),
    ) as mock_pool:
        data = await fetch_indexers_data("cookie", client=mock_client)
        assert len(data) == 1
        mock_pool.assert_awaited_once()
        assert mock_pool.call_args.args[0] is _parse_indexers_json

    # Error parity for malformed JSON and non-list catalog (offloaded path)
    bad_json_resp = httpx.Response(200, content=b"{" + b"x" * 200, request=req)
    mock_client.get = AsyncMock(return_value=bad_json_resp)
    with patch(
        "app.services.jackett_client.indexers.run_in_cpu_pool_with_fallback",
        new_callable=AsyncMock,
        side_effect=lambda fn, content, **kw: fn(content),
    ):
        with pytest.raises(HTTPException) as exc_bad:
            await fetch_indexers_data("cookie", client=mock_client)
        assert exc_bad.value.status_code == 500
        assert exc_bad.value.detail == INVALID_RESPONSE_FORMAT

    non_list_resp = httpx.Response(200, json={"not": "a list", "pad": "z" * 200}, request=req)
    mock_client.get = AsyncMock(return_value=non_list_resp)
    with patch(
        "app.services.jackett_client.indexers.run_in_cpu_pool_with_fallback",
        new_callable=AsyncMock,
        side_effect=lambda fn, content, **kw: fn(content),
    ):
        with pytest.raises(HTTPException) as exc_nonlist:
            await fetch_indexers_data("cookie", client=mock_client)
        assert exc_nonlist.value.status_code == 500
        assert exc_nonlist.value.detail == INVALID_RESPONSE_FORMAT


@pytest.mark.asyncio
async def test_search_json_error_parity_and_broken_executor_does_not_trip_breaker() -> None:
    with pytest.raises(ValueError, match=INVALID_RESPONSE_FORMAT):
        _parse_jackett_search_json(b"not-json")
    with pytest.raises(ValueError, match=INVALID_RESPONSE_FORMAT):
        _parse_jackett_search_json(b"[1, 2, 3]")
    with pytest.raises(ValueError, match="Invalid results format from Jackett API"):
        _parse_jackett_search_json(b'{"Results": "bad"}')

    cb = CircuitBreaker()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    with patch(
        "app.services.jackett_client.stream._fetch_results_from_jackett",
        new_callable=AsyncMock,
        side_effect=BrokenExecutor("worker crashed"),
    ):
        await stream_jackett_results_for_indexer("idx1", "ubuntu", queue, "cookie", circuit_breaker=cb)

    ev = await queue.get()
    assert ev["type"] == "indexer_error"
    assert cb.get_status("idx1")["consecutive_failures"] == 0


# ---------------------------------------------------------------------------
# 2. Pipeline ready magnets and parallelize hash checks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_fetch_existing_hashes_runs_chunks_concurrently_and_merges_partial() -> None:
    cfg = _qb_cfg()
    state = QbSessionState(authenticated=True, generation=1)
    hashes = [f"{i:040x}" for i in range(60)]  # 3 chunks of 25, 25, 10

    active = 0
    max_active = 0
    chunk_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, max_active, chunk_calls
        chunk_calls += 1
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0.03)
            chunk_hashes = (request.url.params.get("hashes") or "").split("|")
            # Fail the second chunk to verify best-effort partial merge
            if hashes[25] in chunk_hashes:
                return httpx.Response(500, text="error")
            return httpx.Response(200, json=[{"hash": chunk_hashes[0]}])
        finally:
            active -= 1

    async with _mock_async_client(handler) as client:
        found = await _qb_fetch_existing_hashes_best_effort(
            client, cfg, state, timeout=5.0, hashes=hashes, concurrency=3, deadline=time.monotonic() + 5.0
        )

    assert chunk_calls == 3
    assert max_active >= 2
    assert hashes[0] in found
    assert hashes[50] in found
    assert hashes[25] not in found


def test_send_batch_pipelines_ready_magnets_before_slow_torrent_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "secret")
    monkeypatch.setenv("DOWNLOAD_BATCH_CONCURRENCY", "4")
    reset_settings_cache()

    magnet_added_before_fetch = asyncio.Event()
    add_order: list[str] = []

    async def qb_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/add":
            body = request.content.decode("utf-8", errors="ignore")
            if "magnet" in body:
                add_order.append("magnet")
                magnet_added_before_fetch.set()
            else:
                add_order.append("torrent")
            return httpx.Response(200, text="Ok.")
        return httpx.Response(404)

    async def jackett_handler(request: httpx.Request) -> httpx.Response:
        # Block until ready magnet has ALREADY hit /api/v2/torrents/add!
        # If a prepare barrier exists, this would time out and fail the test.
        await asyncio.wait_for(magnet_added_before_fetch.wait(), timeout=2.0)
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    items = [
        {"id": "t1", "title": "slow-torrent", "download_url": f"{TEST_JACKETT_URL}/dl/tracker/slow"},
        {
            "id": "m1",
            "title": "fast-magnet",
            "magnet_uri": "magnet:?xt=urn:btih:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        },
    ]

    with (
        TestClient(app) as test_client,
        patch("app.services.download_clients.http.get_download_http_client", return_value=None),
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(qb_handler),
        ),
        patch(
            "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
            return_value=_mock_async_client(jackett_handler),
        ),
    ):
        resp = test_client.post("/downloads/send", headers=AUTH_HEADERS, json={"items": items})

    assert resp.status_code == 200
    data = resp.json()
    assert data["queued"] == 2
    assert data["failed"] == 0
    assert [r["id"] for r in data["results"]] == ["t1", "m1"]
    assert add_order == ["magnet", "torrent"]


# ---------------------------------------------------------------------------
# 3. Incremental qBittorrent rid sync with single-flight coalescing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_incremental_rid_sync_merges_deltas_and_normalizes_only_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _qb_cfg()
    rids_seen: list[str | None] = []
    h1 = "a" * 40
    h2 = "b" * 40
    h3 = "c" * 40

    responses = [
        # 1) Full snapshot (rid=0 -> rid=1)
        {
            "rid": 1,
            "full_update": True,
            "torrents": {
                h1: {"name": "One", "state": "downloading", "progress": 0.25, "size": 1000, "dlspeed": 100},
                h2: {"name": "Two", "state": "stalledUP", "progress": 1.0, "size": 2000, "dlspeed": 0},
            },
            "server_state": {
                "free_space_on_disk": 50000,
                "dl_info_speed": 100,
                "up_info_speed": 50,
                "use_alt_speed_limits": False,
            },
        },
        # 2) Incremental delta: update h1 progress, add h3, remove h2, update dl_info_speed
        {
            "rid": 2,
            "torrents": {
                h1: {"progress": 0.75, "dlspeed": 250},
                h3: {"name": "Three", "state": "downloading", "progress": 0.1, "size": 3000, "dlspeed": 50},
            },
            "torrents_removed": [h2],
            "server_state": {"dl_info_speed": 300},
        },
        # 3) Empty delta (no changes -> rid=3)
        {"rid": 3},
        # 4) full_update=True replaces catalog completely
        {
            "rid": 4,
            "full_update": True,
            "torrents": {
                h3: {"name": "ThreeOnly", "state": "uploading", "progress": 1.0, "size": 3000, "dlspeed": 0},
            },
            "server_state": {"free_space_on_disk": 40000, "dl_info_speed": 0, "up_info_speed": 10},
        },
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/sync/maindata":
            rids_seen.append(request.url.params.get("rid"))
            payload = responses[idx]
            idx += 1
            return httpx.Response(200, json=payload)
        return httpx.Response(404)

    monkeypatch.setenv("QBITTORRENT_URL", cfg.url)
    monkeypatch.setenv("QBITTORRENT_USERNAME", cfg.username)
    monkeypatch.setenv("QBITTORRENT_PASSWORD", cfg.password)
    reset_settings_cache()

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(handler),
        ),
        patch(
            "app.services.download_clients.qbittorrent.sync_state.normalize_qb_torrent",
            wraps=__import__("app.services.download_helpers", fromlist=["normalize_qb_torrent"]).normalize_qb_torrent,
        ) as spy_norm,
        patch(
            "app.services.download_clients.sync_common.assemble_torrents_response_json_from_fragments",
            wraps=__import__(
                "app.services.download_clients.sync_common",
                fromlist=["assemble_torrents_response_json_from_fragments"],
            ).assemble_torrents_response_json_from_fragments,
        ) as spy_assemble,
        patch(
            "app.services.download_clients.qbittorrent.sync_state._encode_torrents_response_json",
            wraps=__import__(
                "app.services.download_clients.qbittorrent.sync_state",
                fromlist=["_encode_torrents_response_json"],
            )._encode_torrents_response_json,
        ) as spy_encode,
    ):
        # Poll 1: full snapshot (2 torrents normalized, 1 fragment assembly, 0 full-list fallback encodes)
        raw1 = await list_download_torrents_json("qbittorrent")
        data1 = json.loads(raw1)
        assert len(data1["torrents"]) == 2
        assert data1["free_space_bytes"] == 50000
        assert spy_norm.call_count == 2
        assert spy_assemble.call_count == 1
        assert spy_encode.call_count == 0

        # Poll 2: delta (only h1 and h3 normalized -> +2 calls, not all existing; h2 removed)
        raw2 = await list_download_torrents_json("qbittorrent")
        data2 = json.loads(raw2)
        by_hash2 = {t["info_hash"]: t for t in data2["torrents"]}
        assert set(by_hash2.keys()) == {h1, h3}
        assert by_hash2[h1]["progress"] == 0.75
        assert by_hash2[h1]["name"] == "One"
        assert data2["download_speed"] == 300
        assert data2["free_space_bytes"] == 50000
        assert spy_norm.call_count == 4
        assert spy_assemble.call_count == 2
        assert spy_encode.call_count == 0

        # Poll 3: unchanged delta -> 0 normalizations, 0 re-assemblies (reuses cached JSON bytes!)
        raw3 = await list_download_torrents_json("qbittorrent")
        assert raw3 is raw2
        assert spy_norm.call_count == 4
        assert spy_assemble.call_count == 2
        assert spy_encode.call_count == 0

        # Poll 4: full_update=True replaces entire catalog
        raw4 = await list_download_torrents_json("qbittorrent")
        data4 = json.loads(raw4)
        assert [t["info_hash"] for t in data4["torrents"]] == [h3]
        assert data4["torrents"][0]["name"] == "ThreeOnly"

    assert rids_seen == ["0", "1", "2", "3"]


@pytest.mark.asyncio
async def test_qb_sync_singleflight_coalescing_and_per_caller_timeout() -> None:
    cfg = _qb_cfg()
    sync_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sync_calls
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/sync/maindata":
            sync_calls += 1
            await asyncio.sleep(0.15)
            return httpx.Response(
                200,
                json={
                    "rid": 1,
                    "full_update": True,
                    "torrents": {"a" * 40: {"name": "Shared", "state": "downloading", "progress": 0.5, "size": 100}},
                    "server_state": {},
                },
            )
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(handler),
    ):
        # Caller 1 has a generous timeout, Caller 2 has a very short timeout, Caller 3 has generous timeout
        t1 = asyncio.create_task(list_qb_torrents_with_telemetry(cfg, timeout=5.0))
        t2 = asyncio.create_task(list_qb_torrents_with_telemetry(cfg, timeout=0.03))
        t3 = asyncio.create_task(list_qb_torrents_with_telemetry(cfg, timeout=5.0))

        res1, res2, res3 = await asyncio.gather(t1, t2, t3, return_exceptions=True)

    assert sync_calls == 1
    assert isinstance(res2, TimeoutError)
    assert isinstance(res1, tuple)
    assert len(res1[0]) == 1
    assert isinstance(res3, tuple)
    assert len(res3[0]) == 1


@pytest.mark.asyncio
async def test_qb_sync_singleflight_last_waiter_timeout_does_not_poison_new_caller() -> None:
    cfg = _qb_cfg()
    first_started = asyncio.Event()
    first_cancelling = asyncio.Event()
    second_started = asyncio.Event()
    release_first_cancel = asyncio.Event()
    sync_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sync_calls
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/sync/maindata":
            sync_calls += 1
            if sync_calls == 1:
                first_started.set()
                try:
                    await asyncio.sleep(5.0)
                finally:
                    # Simulate non-instant teardown on cancellation while a new caller arrives.
                    first_cancelling.set()
                    await asyncio.wait_for(release_first_cancel.wait(), timeout=5.0)
            second_started.set()
            return httpx.Response(
                200,
                json={
                    "rid": sync_calls,
                    "full_update": True,
                    "torrents": {"b" * 40: {"name": "Fresh", "state": "downloading", "progress": 0.2, "size": 50}},
                    "server_state": {},
                },
            )
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(handler),
    ):
        t1 = asyncio.create_task(list_qb_torrents_with_telemetry(cfg, timeout=0.04))
        await asyncio.wait_for(first_started.wait(), timeout=5.0)
        # Wait deterministically until t1 times out and begins cancelling the orphaned flight.
        await asyncio.wait_for(first_cancelling.wait(), timeout=5.0)

        # New healthy caller arrives while first flight is still tearing down.
        t2 = asyncio.create_task(list_qb_torrents_with_telemetry(cfg, timeout=5.0))
        await asyncio.wait_for(second_started.wait(), timeout=5.0)
        release_first_cancel.set()

        res1, res2 = await asyncio.wait_for(asyncio.gather(t1, t2, return_exceptions=True), timeout=5.0)

    assert isinstance(res1, TimeoutError)
    assert isinstance(res2, tuple)
    assert len(res2[0]) == 1
    assert res2[0][0]["name"] == "Fresh"
    assert sync_calls == 2


@pytest.mark.asyncio
async def test_qb_sync_singleflight_last_waiter_cancel_does_not_poison_new_caller() -> None:
    cfg = _qb_cfg()
    first_started = asyncio.Event()
    first_cancelling = asyncio.Event()
    second_started = asyncio.Event()
    release_first_cancel = asyncio.Event()
    sync_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sync_calls
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/sync/maindata":
            sync_calls += 1
            if sync_calls == 1:
                first_started.set()
                try:
                    await asyncio.sleep(5.0)
                finally:
                    first_cancelling.set()
                    await asyncio.wait_for(release_first_cancel.wait(), timeout=5.0)
            second_started.set()
            return httpx.Response(
                200,
                json={
                    "rid": sync_calls,
                    "full_update": True,
                    "torrents": {
                        "c" * 40: {"name": "AfterDisconnect", "state": "seeding", "progress": 1.0, "size": 10}
                    },
                    "server_state": {},
                },
            )
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(handler),
    ):
        t1 = asyncio.create_task(list_qb_torrents_with_telemetry(cfg, timeout=5.0))
        await asyncio.wait_for(first_started.wait(), timeout=5.0)
        t1.cancel()
        # Wait deterministically until t1 enters teardown and starts cancelling the orphaned flight.
        await asyncio.wait_for(first_cancelling.wait(), timeout=5.0)

        t2 = asyncio.create_task(list_qb_torrents_with_telemetry(cfg, timeout=5.0))
        await asyncio.wait_for(second_started.wait(), timeout=5.0)
        release_first_cancel.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(t1, timeout=5.0)
        res2 = await asyncio.wait_for(t2, timeout=5.0)

    assert len(res2[0]) == 1
    assert res2[0][0]["name"] == "AfterDisconnect"
    assert sync_calls == 2


@pytest.mark.asyncio
async def test_qb_sync_resets_on_reset_state_and_reauth() -> None:
    cfg = _qb_cfg()
    rids_seen: list[str | None] = []
    call_num = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_num
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/sync/maindata":
            call_num += 1
            rids_seen.append(request.url.params.get("rid"))
            if call_num == 2:
                # Simulate expired session cookie -> triggers _qb_reauthenticate
                return httpx.Response(403, text="Forbidden")
            return httpx.Response(
                200,
                json={"rid": call_num, "full_update": True, "torrents": {}, "server_state": {}},
            )
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(handler),
    ):
        await list_qb_torrents_with_telemetry(cfg, timeout=5.0)
        # Re-auth happens on call 2; next sync must reset to rid=0
        await list_qb_torrents_with_telemetry(cfg, timeout=5.0)
        reset_download_client_state()
        await list_qb_torrents_with_telemetry(cfg, timeout=5.0)

    assert rids_seen[0] == "0"
    assert rids_seen[-1] == "0"


# ---------------------------------------------------------------------------
# 4. Cache qBittorrent v5 action endpoints on session state
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_v5_action_endpoints_cached_and_bidirectional_fallback() -> None:
    cfg = _qb_cfg()
    valid_hash = "a" * 40
    mode = "v5"
    posts: list[tuple[str, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if mode == "v5":
            status = 200 if request.url.path in ("/api/v2/torrents/stop", "/api/v2/torrents/start") else 404
        elif mode == "v4":
            status = 200 if request.url.path in ("/api/v2/torrents/pause", "/api/v2/torrents/resume") else 404
        else:
            status = 404
        posts.append((request.url.path, status))
        return httpx.Response(status)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(handler),
    ):
        # 20 warm v5 pause & resume calls -> 21 POSTs total, only 1 HTTP 404
        for i in range(20):
            action: TorrentAction = "pause" if i % 2 == 0 else "resume"
            await qb_perform_action(cfg, action, [valid_hash], False, timeout=5.0)

        assert len(posts) == 21
        assert sum(1 for _, code in posts if code == 404) == 1
        state = next(iter(_qb_sessions.values()))
        assert state.use_v5_action_endpoints is True

        # Bidirectional fallback: server downgrades to v4
        mode = "v4"
        posts.clear()
        await qb_perform_action(cfg, "pause", [valid_hash], False, timeout=5.0)
        assert posts == [("/api/v2/torrents/stop", 404), ("/api/v2/torrents/pause", 200)]
        assert state.use_v5_action_endpoints is False

        # Subsequent v4 call goes straight to /resume (1 POST, 0 404s)
        posts.clear()
        await qb_perform_action(cfg, "resume", [valid_hash], False, timeout=5.0)
        assert posts == [("/api/v2/torrents/resume", 200)]

        # Double 404 raises error and does NOT flip cached preference
        mode = "broken"
        with pytest.raises(DownloadClientUpstreamError):
            await qb_perform_action(cfg, "pause", [valid_hash], False, timeout=5.0)
        assert state.use_v5_action_endpoints is False


# ---------------------------------------------------------------------------
# 5. Batch SSE result queue handoffs and trim results in one pass
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_batches_results_and_process_queue_handles_batch_and_isolation() -> None:
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    raw_results = [{"Title": f"Item {i}", "InfoHash": f"{i:040x}"} for i in range(DEFAULT_RESULT_BATCH_SIZE + 1)]

    with patch(
        "app.services.jackett_client.stream._fetch_results_from_jackett",
        new_callable=AsyncMock,
        return_value=raw_results,
    ):
        await stream_jackett_results_for_indexer("idx1", "ubuntu", queue, "cookie")

    msg1 = await queue.get()
    msg2 = await queue.get()
    msg3 = await queue.get()
    assert msg1["type"] == "result_batch"
    assert len(msg1["data"]) == DEFAULT_RESULT_BATCH_SIZE
    assert msg2["type"] == "result"
    assert msg2["data"]["Title"] == f"Item {DEFAULT_RESULT_BATCH_SIZE}"
    assert msg3["type"] == "indexer_complete"

    # Now test process_results_queue with mid-batch _FrameBuffer flushes, malformed item isolation, and deduplication
    q2: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    dup_hash = "d" * 40
    await q2.put(
        {
            "type": "result_batch",
            "indexer_id": "idx1",
            "data": [
                {"Title": "Valid 1", "InfoHash": dup_hash},
                "malformed-non-dict",
                {"Title": "Duplicate", "InfoHash": dup_hash},
                {"Title": "Valid 2", "InfoHash": "e" * 40},
                {"Title": "Valid 3", "InfoHash": "f" * 40},
            ],
        }
    )
    await q2.put({"type": "result_batch", "indexer_id": "idx1", "data": "not-a-list"})
    await q2.put({"type": "indexer_complete", "indexer_id": "idx1", "data": None})

    chunks: list[bytes] = []
    stats: dict[str, Any] = {}
    async for ev in process_results_queue(
        q2,
        {"idx1"},
        deduplicator=ResultDeduplicator(),
        max_batch_frames=2,  # forces mid-batch flush after 2 valid items
    ):
        if isinstance(ev, dict):
            stats = ev
        elif isinstance(ev, bytes):
            chunks.append(ev)

    assert stats["results_streamed"] == 3
    assert len(chunks) == 2  # 2 frames flushed mid-batch, 1 frame flushed before indexer_complete
    combined = b"".join(chunks).decode("utf-8")
    assert "Valid 1" in combined
    assert "Valid 2" in combined
    assert "Valid 3" in combined
    assert "Duplicate" not in combined


def test_trimmed_result_single_pass_falsy_values_and_magnet_skip() -> None:
    raw: dict[str, Any] = {
        "Title": "Ubuntu",
        "Link": "magnet:?xt=urn:btih:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "Size": 0,
        "Seeders": 0,
        "Peers": 0,
        "DownloadVolumeFactor": 0.0,
        "UploadVolumeFactor": 0.0,
        "Category": [],
        "Tracker": "idx1",
        "Details": None,
        "Poster": None,
        "Imdb": None,
        "Description": None,
        "MagnetUri": None,
    }

    with patch("app.services.utils.sanitize_http_url", wraps=utils_module.sanitize_http_url) as spy_http:
        trimmed = trimmed_result(raw)
        # magnet: Link + None Details/Poster -> sanitize_http_url never called!
        assert spy_http.call_count == 0

    assert trimmed["Title"] == "Ubuntu"
    assert trimmed["Link"] == raw["Link"]
    assert trimmed["Size"] == 0
    assert trimmed["Seeders"] == 0
    assert trimmed["Leechers"] == 0
    assert trimmed["DownloadVolumeFactor"] == 0.0
    assert trimmed["UploadVolumeFactor"] == 0.0
    assert trimmed["Category"] == []
    assert trimmed["IndexerId"] == "idx1"
    assert "DownloadLink" not in trimmed
    assert "Details" not in trimmed


# ---------------------------------------------------------------------------
# 6. Add in-memory cache fast paths and derived indexer ID set
# ---------------------------------------------------------------------------


def test_cache_derived_indexer_ids_sync_and_peek_helpers() -> None:
    sample: list[cache_module.DetailedIndexer] = [
        {
            "id": "idx1",
            "site_link": "https://idx1.test",
            "categories": ["Movies"],
            "search_capabilities": {"movie_search": ["imdbid"]},
        },
        {
            "id": "idx2",
            "site_link": "https://idx2.test",
            "categories": ["TV"],
        },
    ]

    assert cache_module.peek_indexer_ids_from_memory() is None
    assert cache_module.peek_detailed_configured_indexers_from_memory() is None
    assert cache_module.peek_all_indexer_search_capabilities_from_memory() is None

    cache_module.set_detailed_configured_indexers_in_cache(sample)
    ids = cache_module.peek_indexer_ids_from_memory()
    assert isinstance(ids, frozenset)
    assert ids == frozenset({"idx1", "idx2"})
    assert cache_module.peek_all_indexer_search_capabilities_from_memory() == {"idx1": {"movie_search": ["imdbid"]}}

    # Empty list [] is preserved as a valid warm hit
    cache_module.set_detailed_configured_indexers_in_cache([])
    assert cache_module.peek_detailed_configured_indexers_from_memory() == []
    assert cache_module.peek_indexer_ids_from_memory() == frozenset()

    # Reset clears derived set
    cache_module.reset_cache_state()
    assert cache_module.peek_indexer_ids_from_memory() is None

    # Stale fallback updates derived set
    cache_module.set_stale_fallback_indexers_in_memory(sample, ttl_seconds=30.0)
    assert cache_module.peek_indexer_ids_from_memory() == frozenset({"idx1", "idx2"})

    # TTL expiry evicts derived set
    from app.services.cache import state as cache_state

    with cache_state.cache_lock:
        cache_state.indexer_memory_cache[cache_module.CACHE_KEY_DETAILED] = (sample, time.monotonic() - 1.0)
        cache_state.indexer_memory_cache.pop(cache_module.CACHE_KEY, None)
    assert cache_module.peek_indexer_ids_from_memory() is None
    assert cache_state.indexer_ids_set == frozenset()


@pytest.mark.asyncio
async def test_warm_cache_fast_paths_avoid_asyncio_to_thread() -> None:
    sample: list[cache_module.DetailedIndexer] = [
        {
            "id": "idx1",
            "site_link": "https://idx1.test",
            "categories": ["Movies"],
            "search_capabilities": {"movie_search": ["imdbid"]},
        },
    ]
    cache_module.set_detailed_configured_indexers_in_cache(sample)
    cache_module.set_jackett_cookie_in_cache("warm-cookie")

    with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_to_thread:
        detailed = await load_detailed_indexers(refresh=False)
        assert len(detailed) == 1

        cookie, ids = await ensure_jackett_auth_and_indexers()
        assert cookie == "warm-cookie"
        assert ids == frozenset({"idx1"})
        assert get_indexer_ids_from_cache() == frozenset({"idx1"})

        with patch("app.api.streaming.queue.stream_jackett_results_for_indexer", new_callable=AsyncMock):
            async with managed_indexer_tasks(
                ["idx1"],
                "matrix",
                "warm-cookie",
                structured=StructuredSearchParams(search_type="movie", imdb_id="tt0133093"),
            ):
                pass

        mock_to_thread.assert_not_awaited()
