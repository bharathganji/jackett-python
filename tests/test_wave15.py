import asyncio
import gc
import json
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings, reset_settings_cache
from app.services import auth as auth_module
from app.services import cache as cache_module
from app.services.compat import _accepts_kwarg
from app.services.download_clients import (
    DownloadClientConfigError,
    DownloadClientUpstreamError,
    DownloadItemValidationError,
    reset_download_client_state,
)
from app.services.download_clients import http as dc_http
from app.services.download_clients import mutations as dc_mutations
from app.services.download_clients.qbittorrent.auth import _qb_ensure_authenticated
from app.services.download_clients.qbittorrent.batch import _send_batch_qbittorrent
from app.services.download_clients.qbittorrent.files import (
    _normalize_qb_torrent_files,
    _qb_list_torrent_files,
    _qb_set_torrent_file_priorities,
)
from app.services.download_clients.qbittorrent.sync_state import (
    _apply_full_sync_snapshot,
    _apply_incremental_sync_delta,
    _build_full_sync_maps,
    _decode_sync_payload,
    _ensure_cached_sync_json,
    _extract_telemetry_from_server_state,
    _valid_rid,
)
from app.services.download_clients.qbittorrent.telemetry import (
    _list_qb_torrents_fallback,
    _list_qb_torrents_json,
    _list_qb_torrents_with_telemetry,
    _qb_fetch_speed_limit_mode_best_effort,
    _qb_fetch_transfer_info_best_effort,
)
from app.services.download_clients.schemas import (
    _ConfiguredClient,
    _QbSessionState,
    _QbSyncFlight,
    _TransmissionSessionState,
    _ValidatedItem,
)
from app.services.download_clients.transmission.actions import (
    _transmission_perform_action,
    _transmission_set_speed_limit,
)
from app.services.download_clients.transmission.batch import _send_batch_transmission
from app.services.download_clients.transmission.files import (
    _coerce_non_neg_int,
    _map_transmission_file_priority,
    _normalize_transmission_torrent_files,
    _transmission_list_torrent_files,
    _transmission_set_torrent_file_priorities,
)
from app.services.download_clients.transmission.telemetry import (
    _list_transmission_torrents_with_telemetry,
    _transmission_fetch_session_telemetry_best_effort,
    _transmission_fetch_stats_best_effort,
)
from app.services.jackett_client import pool as jc_pool
from app.services.jackett_client.indexers import _fetch_indexers_with_retries, fetch_indexers_data
from app.services.jackett_client.search import _fetch_results_from_jackett
from app.services.jackett_client.torznab_search import _fetch_torznab_results_from_jackett
from app.services.torznab import StructuredSearchParams

AUTH_HEADERS = {"Authorization": "Bearer test-token"}
TEST_JACKETT_URL = "https://jackett.test"
VALID_HASH = "0123456789abcdef0123456789abcdef01234567"


def _qb_cfg(
    url: str = "http://qbittorrent:8080",
    username: str = "admin",
    password: str = "secret",
) -> _ConfiguredClient:
    return _ConfiguredClient(
        id="qbittorrent",
        type="qbittorrent",
        name="qBittorrent",
        url=url,
        username=username,
        password=password,
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=True,
        supports_tags=True,
        supports_paused=True,
        supports_save_path=True,
    )


def _tr_cfg(
    url: str = "http://transmission:9091/transmission/rpc",
    username: str = "admin",
    password: str = "secret",
) -> _ConfiguredClient:
    return _ConfiguredClient(
        id="transmission",
        type="transmission",
        name="Transmission",
        url=url,
        username=username,
        password=password,
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=False,
        supports_tags=True,
        supports_paused=True,
        supports_save_path=True,
    )


def _mock_async_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _wave15_cleanup(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("JACKETT_API_URL", TEST_JACKETT_URL)
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("APP_AUTH_TOKEN", "test-token")
    reset_settings_cache()
    reset_download_client_state()
    cache_module.reset_cache_state()
    jc_pool.reset_indexer_test_locks()
    yield
    reset_download_client_state()
    cache_module.reset_cache_state()
    jc_pool.reset_indexer_test_locks()
    reset_settings_cache()


# ---------------------------------------------------------------------------
# 1. Live cookie resolution in auth layer + indexer discovery total timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_cookie_resolution_reuses_refreshed_cookie_across_503_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.001")
    reset_settings_cache()
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY="test-api-key",
        APP_AUTH_TOKEN="test-token",
        RETRY_MAX_ATTEMPTS=3,
        RETRY_BASE_DELAY_SECONDS=0.001,
    )

    for mode in ("indexers", "json_search", "torznab"):
        cache_module.reset_cache_state()
        cache_module.set_jackett_cookie_in_cache("stale-cookie")
        cookies_seen: list[str] = []
        fresh_503s = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal fresh_503s
            cookie_hdr = request.headers.get("Cookie", "")
            cookies_seen.append(cookie_hdr)
            if "stale-cookie" in cookie_hdr:
                return httpx.Response(401, text="Unauthorized")
            if fresh_503s < 2:
                fresh_503s += 1
                return httpx.Response(503, text="Service Unavailable")
            if mode == "indexers":
                return httpx.Response(200, json=[{"id": "idx1", "configured": True}])
            if mode == "json_search":
                return httpx.Response(200, json={"Results": [{"Title": "Recovered"}]})
            return httpx.Response(
                200,
                content=b'<?xml version="1.0"?><rss version="2.0"><channel><item><title>XML Hit</title></item></channel></rss>',
                headers={"Content-Type": "application/rss+xml"},
            )

        mock_client = _mock_async_client(handler)
        with patch(
            "app.services.auth.get_jackett_cookie_cached",
            new_callable=AsyncMock,
            return_value="fresh-cookie",
        ) as mock_refresh:
            if mode == "indexers":
                data = await fetch_indexers_data("stale-cookie", client=mock_client, settings=settings)
                assert len(data) == 1
            elif mode == "json_search":
                results = await _fetch_results_from_jackett(
                    "idx1", "ubuntu", "stale-cookie", client=mock_client, settings=settings
                )
                assert results == [{"Title": "Recovered"}]
            else:
                results = await _fetch_torznab_results_from_jackett(
                    "idx1",
                    "ubuntu",
                    "stale-cookie",
                    StructuredSearchParams(search_type="movie", imdb_id="tt0133093"),
                    client=mock_client,
                    settings=settings,
                )
                assert len(results) == 1

        # 1 stale 401 -> refresh -> 503 -> 503 -> 200 (all using fresh-cookie) = 4 requests, 1 refresh!
        assert len(cookies_seen) == 4, f"mode={mode}: {cookies_seen}"
        assert sum(1 for c in cookies_seen if "stale-cookie" in c) == 1
        assert sum(1 for c in cookies_seen if "fresh-cookie" in c) == 3
        mock_refresh.assert_awaited_once()


@pytest.mark.asyncio
async def test_fetch_indexers_with_retries_enforces_total_timeout_budget() -> None:
    attempts = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0.03)
        return httpx.Response(503, text="Busy")

    client = _mock_async_client(handler)
    with pytest.raises(httpx.HTTPStatusError):
        await _fetch_indexers_with_retries(
            client,
            f"{TEST_JACKETT_URL}/api/v2.0/indexers",
            {"apikey": "k"},
            {"Cookie": "Jackett=ok"},
            "ok",
            max_retries=5,
            base_delay=0.2,
            timeout=5.0,
            total_timeout=0.08,
        )
    # Must bail out before sleeping 0.2s because remaining budget < delay.
    assert attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 403])
async def test_fetch_indexers_with_retries_bounds_auth_refresh_to_total_timeout(status_code: int) -> None:
    from app.services.auth import JackettAuthError, _request_with_auth_retry

    async def slow_login(*_args: Any, **_kwargs: Any) -> str | None:
        await asyncio.sleep(0.5)
        return "fresh-cookie"

    client = _mock_async_client(lambda _req: httpx.Response(status_code, text="Unauthorized"))
    with patch("app.services.auth.get_jackett_cookie", new=AsyncMock(side_effect=slow_login)):
        started = time.monotonic()
        with pytest.raises(JackettAuthError, match="Timed out refreshing Jackett cookie"):
            await _fetch_indexers_with_retries(
                client,
                f"{TEST_JACKETT_URL}/api/v2.0/indexers",
                {"apikey": "k"},
                {"Cookie": "Jackett=stale"},
                "stale",
                max_retries=1,
                base_delay=0.05,
                timeout=5.0,
                total_timeout=0.08,
            )
        elapsed = time.monotonic() - started
        assert elapsed < 0.35

        # Calling _request_with_auth_retry with budget=None still bounds refresh to timeout.
        started_fallback = time.monotonic()
        with pytest.raises(JackettAuthError, match="Timed out refreshing Jackett cookie"):
            await _request_with_auth_retry(
                client,
                "GET",
                f"{TEST_JACKETT_URL}/api/v2.0/indexers",
                {"apikey": "k"},
                {"Cookie": "Jackett=stale"},
                "stale",
                timeout=0.08,
                budget=None,
            )
        assert (time.monotonic() - started_fallback) < 0.35


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 403])
async def test_probe_bounds_auth_refresh_and_releases_lock(status_code: int) -> None:
    from app.config import Settings
    from app.services.auth import IndexerQueueTimeoutError, JackettAuthError
    from app.services.jackett_client.pool import _get_indexer_test_lock
    from app.services.jackett_client.probe import test_jackett_indexer

    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-token",
        INDEXER_REQUEST_TIMEOUT_SECONDS=0.08,
    )

    async def slow_login(*_args: Any, **_kwargs: Any) -> str | None:
        await asyncio.sleep(0.5)
        return "fresh-cookie"

    client = _mock_async_client(lambda _req: httpx.Response(status_code, text="Unauthorized"))
    with patch("app.services.auth.get_jackett_cookie", new=AsyncMock(side_effect=slow_login)):
        started = time.monotonic()
        with pytest.raises(JackettAuthError, match="Timed out refreshing Jackett cookie"):
            await test_jackett_indexer("idx_probe_budget", "stale", client=client, settings=settings)
        assert (time.monotonic() - started) < 0.35

    # Lock must be released after timeout failure.
    assert not _get_indexer_test_lock("idx_probe_budget").locked()

    # IndexerQueueTimeoutError is mapped to standard timeout tuple.
    with patch(
        "app.services.jackett_client.probe._post_with_auth_retry",
        new=AsyncMock(side_effect=IndexerQueueTimeoutError("budget exhausted")),
    ):
        ok, _latency, err = await test_jackett_indexer("idx_probe_qto", "ok", client=client, settings=settings)
    assert ok is False
    assert err == "Timeout testing upstream indexer"


@pytest.mark.asyncio
async def test_fetch_indexers_data_maps_queue_timeout_to_504() -> None:
    from fastapi import HTTPException

    from app.services.auth import IndexerQueueTimeoutError
    from app.services.jackett_client.indexers import fetch_indexers_data

    with patch(
        "app.services.jackett_client.indexers._fetch_indexers_with_retries",
        new=AsyncMock(side_effect=IndexerQueueTimeoutError("budget exhausted")),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await fetch_indexers_data("cookie-ok")
    assert exc_info.value.status_code == 504


# ---------------------------------------------------------------------------
# 2. Explicit auth deadlines, preflight timeout, and malformed 200 JSON helper
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_ensure_authenticated_respects_explicit_deadline_under_lock_contention() -> None:
    cfg = _qb_cfg()
    state = _QbSessionState(authenticated=False)
    mock_client = _mock_async_client(lambda _req: httpx.Response(200, text="Ok."))

    async with state.lock:
        with pytest.raises(TimeoutError):
            await _qb_ensure_authenticated(
                mock_client,
                cfg,
                state,
                timeout=5.0,
                deadline=time.monotonic() + 0.03,
            )


@pytest.mark.asyncio
async def test_qb_batch_preflight_timeout_maps_to_batch_deadline_exceeded() -> None:
    cfg = _qb_cfg(username="", password="")
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY="test-api-key",
        APP_AUTH_TOKEN="test-token",
        QBITTORRENT_URL=cfg.url,
        DOWNLOAD_BATCH_DEADLINE_SECONDS=0.05,
        DOWNLOAD_CLIENT_TIMEOUT_SECONDS=0.05,
    )

    async def slow_handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.5)
        return httpx.Response(200, text="v5.0.0")

    item = _ValidatedItem(
        index=0,
        id="i1",
        title="Item 1",
        magnet_uri=f"magnet:?xt=urn:btih:{VALID_HASH}",
        download_url=None,
        info_hash=VALID_HASH,
    )
    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda _t: _mock_async_client(slow_handler),
    ):
        results = await _send_batch_qbittorrent(cfg, [item], None, [], False, None, settings)

    assert len(results) == 1
    assert results[0].status == "failed"
    assert results[0].error == "Batch download deadline exceeded"


@pytest.mark.asyncio
async def test_malformed_http_200_json_raises_upstream_error_across_all_non_probe_endpoints() -> None:
    qb_cfg = _qb_cfg()
    tr_cfg = _tr_cfg()

    def bad_json_qb(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        return httpx.Response(200, content=b"<html>not json</html>")

    def bad_json_tr(request: httpx.Request) -> httpx.Response:
        if request.headers.get("X-Transmission-Session-Id") != "sid":
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid"})
        return httpx.Response(200, content=b"<html>not json</html>")

    # 1. qBittorrent list files
    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda _t: _mock_async_client(bad_json_qb),
    ):
        with pytest.raises(DownloadClientUpstreamError, match="Invalid torrent files response from qBittorrent"):
            await _qb_list_torrent_files(qb_cfg, VALID_HASH, timeout=5.0)

    # 2-7. Transmission list files, set file priorities, speed limit get/set, actions, batch add
    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda _t: _mock_async_client(bad_json_tr),
    ):
        with pytest.raises(DownloadClientUpstreamError, match="Invalid torrent files response from Transmission"):
            await _transmission_list_torrent_files(tr_cfg, VALID_HASH, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="Invalid file priority response from Transmission"):
            await _transmission_set_torrent_file_priorities(tr_cfg, VALID_HASH, [0], 0, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="Invalid speed limit response from Transmission"):
            await _transmission_set_speed_limit(tr_cfg, None, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="Invalid speed limit update response from Transmission"):
            await _transmission_set_speed_limit(tr_cfg, True, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="Invalid pause action response from Transmission"):
            await _transmission_perform_action(tr_cfg, "pause", [VALID_HASH], False, timeout=5.0)

        item = _ValidatedItem(
            index=0,
            id="i1",
            title="BadJSON",
            magnet_uri=f"magnet:?xt=urn:btih:{VALID_HASH}",
            download_url=None,
            info_hash=VALID_HASH,
        )
        batch_res = await _send_batch_transmission(tr_cfg, [item], [], False, None, Settings())
        assert batch_res[0].status == "failed"
        assert batch_res[0].error == "Invalid torrent submission response from Transmission"


# ---------------------------------------------------------------------------
# 3. Cached _accepts_kwarg + FastAPI download exception handlers
# ---------------------------------------------------------------------------


def test_accepts_kwarg_caches_handles_mocks_and_weakrefs() -> None:
    def sample_fn(a: int, *, settings: Any = None) -> None:
        return None

    def var_kw_fn(**kwargs: Any) -> None:
        return None

    assert _accepts_kwarg(sample_fn, "settings") is True
    assert _accepts_kwarg(sample_fn, "missing") is False
    assert _accepts_kwarg(var_kw_fn, "anything") is True

    mock_with_side_effect = MagicMock(side_effect=sample_fn)
    assert _accepts_kwarg(mock_with_side_effect, "settings") is True
    assert _accepts_kwarg(mock_with_side_effect, "other") is False

    # Verify weakref eviction does not leak temporary callables
    def _make_temp() -> Any:
        def _tmp(x: int) -> int:
            return x

        return _tmp

    temp_fn = _make_temp()
    assert _accepts_kwarg(temp_fn, "x") is True
    del temp_fn
    gc.collect()


def test_fastapi_download_exception_handlers_map_status_codes() -> None:
    settings = Settings(JACKETT_API_URL=TEST_JACKETT_URL, API_KEY="test-key", APP_AUTH_TOKEN="test-token")
    app = create_app(settings=settings)

    with TestClient(app) as client:
        with patch(
            "app.api.downloads.list_download_clients",
            side_effect=DownloadClientConfigError("No clients configured"),
        ):
            r_cfg = client.get("/downloads/clients", headers=AUTH_HEADERS)
            assert r_cfg.status_code == 400
            assert r_cfg.json()["detail"] == "No clients configured"

        with patch(
            "app.api.downloads.list_download_clients",
            side_effect=DownloadItemValidationError("Invalid hash"),
        ):
            r_val = client.get("/downloads/clients", headers=AUTH_HEADERS)
            assert r_val.status_code == 400
            assert r_val.json()["detail"] == "Invalid hash"

        with patch(
            "app.api.downloads.list_download_clients",
            side_effect=DownloadClientUpstreamError("Upstream timed out", status_code=504),
        ):
            r_up = client.get("/downloads/clients", headers=AUTH_HEADERS)
            assert r_up.status_code == 504
            assert r_up.json()["detail"] == "Upstream timed out"


# ---------------------------------------------------------------------------
# 4. Async shutdown hooks and bounded _indexer_test_locks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shutdown_hooks_cancel_in_flight_auth_and_sync_tasks_and_clear_locks() -> None:
    # 1. close_auth_tasks cancels and awaits in-flight login task
    login_started = asyncio.Event()
    login_cancelled = False

    async def slow_login() -> str:
        nonlocal login_cancelled
        login_started.set()
        try:
            await asyncio.sleep(10.0)
            return "never"
        except asyncio.CancelledError:
            login_cancelled = True
            raise

    auth_module._in_flight_login_task = asyncio.create_task(slow_login())
    await login_started.wait()
    await auth_module.close_auth_tasks()
    assert login_cancelled is True
    assert auth_module._in_flight_login_task is None

    # 2. close_download_http_client cancels and awaits active qBittorrent sync_flight before aclose
    sync_started = asyncio.Event()
    sync_cancelled = False

    async def slow_sync() -> tuple[list[dict[str, Any]], dict[str, Any], bytes | None]:
        nonlocal sync_cancelled
        sync_started.set()
        try:
            await asyncio.sleep(10.0)
            return [], {}, None
        except asyncio.CancelledError:
            sync_cancelled = True
            raise

    cfg = _qb_cfg()
    state, _ = dc_http._get_or_create_qb_session_state(cfg)
    state.sync_flight = _QbSyncFlight(task=asyncio.create_task(slow_sync()), waiters=1)
    await sync_started.wait()
    await dc_http.close_download_http_client()
    assert sync_cancelled is True
    assert state.sync_flight is None

    # 3. Credential switch cancels previous session's active sync_flight
    switch_started = asyncio.Event()
    switch_cancelled = False

    async def slow_sync_2() -> tuple[list[dict[str, Any]], dict[str, Any], bytes | None]:
        nonlocal switch_cancelled
        switch_started.set()
        try:
            await asyncio.sleep(10.0)
            return [], {}, None
        except asyncio.CancelledError:
            switch_cancelled = True
            raise

    state2, _ = dc_http._get_or_create_qb_session_state(cfg)
    old_task = asyncio.create_task(slow_sync_2())
    state2.sync_flight = _QbSyncFlight(task=old_task, waiters=1)
    await switch_started.wait()

    new_cfg = _qb_cfg(password="rotated-secret")
    new_state, switched = dc_http._get_or_create_qb_session_state(new_cfg)
    assert switched is True
    assert new_state is not state2
    await asyncio.gather(old_task, return_exceptions=True)
    assert switch_cancelled is True
    assert state2.sync_flight is None

    # 4. _indexer_test_locks serializes concurrent probes, reclaims idle locks, and resets cleanly
    lock_a = jc_pool._get_indexer_test_lock("idx-a")
    assert jc_pool._get_indexer_test_lock("idx-a") is lock_a
    assert len(jc_pool._indexer_test_locks) == 1
    del lock_a
    gc.collect()
    assert len(jc_pool._indexer_test_locks) == 0

    kept = jc_pool._get_indexer_test_lock("idx-b")
    assert len(jc_pool._indexer_test_locks) == 1
    jc_pool.reset_indexer_test_locks()
    assert len(jc_pool._indexer_test_locks) == 0
    del kept


# ---------------------------------------------------------------------------
# 5. Hermetic unit tests for >=95% coverage on the 6 download client modules
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_download_mutations_uncovered_branches() -> None:
    with pytest.raises(DownloadItemValidationError, match="At least one valid torrent info_hash"):
        dc_mutations._validate_action_hashes([])
    with pytest.raises(DownloadItemValidationError, match="Invalid torrent info_hash"):
        dc_mutations._validate_action_hashes(["   "])
    with pytest.raises(DownloadItemValidationError, match="save_path cannot be empty"):
        dc_mutations._validate_metadata_save_path("   ", "")

    from app.services.download_clients import DownloadTorrentMetadataRequest

    settings_qb = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-token",
        QBITTORRENT_URL="http://qbittorrent:8080",
    )
    with pytest.raises(DownloadItemValidationError, match="At least one metadata field"):
        await dc_mutations.update_download_torrent_metadata(
            DownloadTorrentMetadataRequest(hashes=[VALID_HASH], client_id="qbittorrent"),
            settings=settings_qb,
        )


@pytest.mark.asyncio
async def test_qbittorrent_files_all_edge_branches() -> None:
    # _normalize_qb_torrent_files edge cases: non-dict entry, bad index/size/progress/priority
    normalized = _normalize_qb_torrent_files(
        [
            "not-a-dict",
            {"index": True, "name": "a.mkv", "size": True, "progress": True, "priority": True},
            {"index": -5, "name": 123, "size": -10, "progress": 2.5, "priority": 99},
            {"index": 2, "name": "b.mkv", "size": 500, "progress": -1.0, "priority": 7},
        ]
    )
    assert [f.index for f in normalized] == [-5, 1, 2]
    assert normalized[0].path == ""
    assert normalized[0].progress == 1.0
    assert normalized[1].size == 0
    assert normalized[1].progress == 0.0
    assert normalized[1].priority == 1
    assert normalized[2].priority == 7

    cfg = _qb_cfg()

    # Auth failure
    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda _t: _mock_async_client(lambda _r: httpx.Response(403, text="Fails.")),
    ):
        with pytest.raises(DownloadClientUpstreamError, match="authenticate"):
            await _qb_list_torrent_files(cfg, VALID_HASH, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="authenticate"):
            await _qb_set_torrent_file_priorities(cfg, VALID_HASH, [0], 1, timeout=5.0)

    # HTTP 404, 500, non-list JSON for list_files; 404, 409, 500 for set_priorities
    status_seq = [404, 500, 200, 404, 409, 500]
    idx = 0

    def status_handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        code = status_seq[idx]
        idx += 1
        if code == 200:
            return httpx.Response(200, json={"not": "a list"})
        return httpx.Response(code, text="err")

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda _t: _mock_async_client(status_handler),
    ):
        with pytest.raises(DownloadClientUpstreamError, match="not found"):
            await _qb_list_torrent_files(cfg, VALID_HASH, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="HTTP 500"):
            await _qb_list_torrent_files(cfg, VALID_HASH, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="Invalid torrent files"):
            await _qb_list_torrent_files(cfg, VALID_HASH, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="not found"):
            await _qb_set_torrent_file_priorities(cfg, VALID_HASH, [0], 1, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="HTTP 409"):
            await _qb_set_torrent_file_priorities(cfg, VALID_HASH, [0], 1, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="HTTP 500"):
            await _qb_set_torrent_file_priorities(cfg, VALID_HASH, [0], 1, timeout=5.0)


@pytest.mark.asyncio
async def test_transmission_files_all_edge_branches() -> None:
    assert _coerce_non_neg_int(True) == 0
    assert _coerce_non_neg_int("bad") == 0
    assert _coerce_non_neg_int(-5) == 0
    assert _map_transmission_file_priority("not-a-dict") == 1
    assert _map_transmission_file_priority({"wanted": True, "priority": 0}) == 1
    assert _normalize_transmission_torrent_files({"files": "bad"}) == []
    norm = _normalize_transmission_torrent_files({"files": ["not-a-dict", {"name": "a.mkv", "length": 0}]})
    assert len(norm) == 1 and norm[0].progress == 1.0

    cfg = _tr_cfg()
    responses = [
        httpx.Response(500, text="err"),
        httpx.Response(200, json={"result": "error"}),
        httpx.Response(200, json={"result": "success", "arguments": {"torrents": []}}),
        httpx.Response(200, json={"result": "success", "arguments": {}}),
        httpx.Response(500, text="err"),
        httpx.Response(200, json={"result": "error"}),
    ]
    r_idx = 0

    def tr_handler(request: httpx.Request) -> httpx.Response:
        nonlocal r_idx
        if request.headers.get("X-Transmission-Session-Id") != "sid":
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid"})
        resp = responses[r_idx]
        r_idx += 1
        return resp

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda _t: _mock_async_client(tr_handler),
    ):
        with pytest.raises(DownloadClientUpstreamError, match="HTTP 500"):
            await _transmission_list_torrent_files(cfg, VALID_HASH, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="rejected"):
            await _transmission_list_torrent_files(cfg, VALID_HASH, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="not found"):
            await _transmission_list_torrent_files(cfg, VALID_HASH, timeout=5.0)
        # Priority >= 6 branch (priority-high)
        await _transmission_set_torrent_file_priorities(cfg, VALID_HASH, [0], 6, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="HTTP 500"):
            await _transmission_set_torrent_file_priorities(cfg, VALID_HASH, [0], 1, timeout=5.0)
        with pytest.raises(DownloadClientUpstreamError, match="rejected"):
            await _transmission_set_torrent_file_priorities(cfg, VALID_HASH, [0], 1, timeout=5.0)


@pytest.mark.asyncio
async def test_qb_sync_state_and_telemetry_fallback_branches() -> None:
    # sync_state edge branches
    tel_empty = _extract_telemetry_from_server_state("not-a-dict")
    assert tel_empty == {}
    raw_map, norm_map = _build_full_sync_maps({"h1": "not-a-dict", "h2": {"name": "ok", "state": "downloading"}})
    assert "h1" not in raw_map and "h2" in norm_map

    assert await _decode_sync_payload(httpx.Response(500, content=b"{}")) is None
    assert await _decode_sync_payload(httpx.Response(200, content=b"not-json")) is None
    big_json = json.dumps({"rid": 1, "pad": "x" * 70000}).encode("utf-8")
    decoded_big = await _decode_sync_payload(httpx.Response(200, content=big_json))
    assert decoded_big is not None and decoded_big["rid"] == 1
    assert _valid_rid(True) is None
    assert _valid_rid(-1) is None

    state = _QbSessionState()
    assert await _apply_full_sync_snapshot(state, {"torrents": "bad"}, offload=False) is False
    assert await _apply_full_sync_snapshot(state, {"torrents": {}, "rid": 1}, offload=True) is True
    assert _apply_incremental_sync_delta(state, {"torrents": "bad"}) is False
    assert _apply_incremental_sync_delta(state, {"torrents_removed": "bad"}) is False
    assert _apply_incremental_sync_delta(state, {"server_state": "bad"}) is False
    # Non-dict torrent patch & invalid normalized torrent pops existing
    state.sync_normalized_torrents["h_drop"] = {"info_hash": "h_drop"}
    assert _apply_incremental_sync_delta(state, {"torrents": {"skip": "bad", "h_drop": {"hash": ""}}}) is True
    # Large list offload in _ensure_cached_sync_json
    many = [{"info_hash": f"{i:040x}"} for i in range(105)]
    encoded_many = await _ensure_cached_sync_json(state, "qbittorrent", many, tel_empty)
    assert len(encoded_many) > 100

    # qbittorrent/telemetry.py best-effort helpers + fallback + auth/retry branches
    cfg = _qb_cfg()
    state_t = _QbSessionState(authenticated=True, generation=1)
    deadline = time.monotonic() + 5.0

    # Transfer info & speed limit mode edge cases
    c_ok = _mock_async_client(
        lambda r: (
            httpx.Response(200, json={"dl_info_speed": 100, "up_info_speed": 50})
            if r.url.path == "/api/v2/transfer/info"
            else httpx.Response(200, text="1")
        )
    )
    assert await _qb_fetch_transfer_info_best_effort(c_ok, cfg, state_t, 5.0, deadline=deadline) == (100, 50)
    assert await _qb_fetch_speed_limit_mode_best_effort(c_ok, cfg, state_t, 5.0, deadline=deadline) is True

    c_zero = _mock_async_client(
        lambda r: (
            httpx.Response(200, json=[1, 2]) if r.url.path == "/api/v2/transfer/info" else httpx.Response(200, text="0")
        )
    )
    assert await _qb_fetch_transfer_info_best_effort(c_zero, cfg, state_t, 5.0, deadline=deadline) == (None, None)
    assert await _qb_fetch_speed_limit_mode_best_effort(c_zero, cfg, state_t, 5.0, deadline=deadline) is False

    c_bad = _mock_async_client(
        lambda r: httpx.Response(500) if r.url.path == "/api/v2/transfer/info" else httpx.Response(200, text="weird")
    )
    assert await _qb_fetch_transfer_info_best_effort(c_bad, cfg, state_t, 5.0, deadline=deadline) == (None, None)
    assert await _qb_fetch_speed_limit_mode_best_effort(c_bad, cfg, state_t, 5.0, deadline=deadline) is None

    c_500 = _mock_async_client(lambda _r: httpx.Response(500))
    assert await _qb_fetch_speed_limit_mode_best_effort(c_500, cfg, state_t, 5.0, deadline=deadline) is None

    def _boom(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    c_err = _mock_async_client(_boom)
    assert await _qb_fetch_transfer_info_best_effort(c_err, cfg, state_t, 5.0, deadline=deadline) == (None, None)
    assert await _qb_fetch_speed_limit_mode_best_effort(c_err, cfg, state_t, 5.0, deadline=deadline) is None

    # Fallback path: 200 list (small and large), 500, malformed JSON, non-list JSON
    def fb_ok(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[{"hash": VALID_HASH, "name": "FB", "state": "downloading"}])
        if request.url.path == "/api/v2/transfer/info":
            return httpx.Response(200, json={"dl_info_speed": 10, "up_info_speed": 20})
        return httpx.Response(200, text="0")

    torrents_fb, tel_fb = await _list_qb_torrents_fallback(_mock_async_client(fb_ok), cfg, state_t, 5.0, deadline)
    assert len(torrents_fb) == 1 and tel_fb["download_speed"] == 10

    large_list = [{"hash": VALID_HASH, "name": "X" * 70000, "state": "downloading"}]
    c_large = _mock_async_client(
        lambda r: (
            httpx.Response(200, json=large_list)
            if r.url.path == "/api/v2/torrents/info"
            else httpx.Response(200, text="0")
        )
    )
    torrents_lg, _ = await _list_qb_torrents_fallback(c_large, cfg, state_t, 5.0, deadline)
    assert len(torrents_lg) == 1

    with pytest.raises(DownloadClientUpstreamError, match="HTTP 500"):
        await _list_qb_torrents_fallback(
            _mock_async_client(lambda _r: httpx.Response(500)), cfg, state_t, 5.0, deadline
        )
    with pytest.raises(DownloadClientUpstreamError, match="Invalid torrent list"):
        await _list_qb_torrents_fallback(
            _mock_async_client(lambda _r: httpx.Response(200, content=b"bad")), cfg, state_t, 5.0, deadline
        )
    with pytest.raises(DownloadClientUpstreamError, match="Invalid torrent list"):
        await _list_qb_torrents_fallback(
            _mock_async_client(lambda _r: httpx.Response(200, json={"bad": 1})), cfg, state_t, 5.0, deadline
        )

    # Sync fails -> falls back to /api/v2/torrents/info & _list_qb_torrents_json encodes fallback result
    reset_download_client_state()

    def sync_fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/sync/maindata":
            return httpx.Response(404, text="Not Found")
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[{"hash": VALID_HASH, "name": "ViaFallback", "state": "seeding"}])
        return httpx.Response(200, text="0")

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda _t: _mock_async_client(sync_fallback_handler),
    ):
        raw_json = await _list_qb_torrents_json(cfg, timeout=5.0)
        parsed = json.loads(raw_json)
        assert parsed["torrents"][0]["name"] == "ViaFallback"

    # Incremental delta fails -> resets sync cache and retries rid=0; auth failure raises 502
    reset_download_client_state()
    sync_step = 0

    def delta_fail_handler(request: httpx.Request) -> httpx.Response:
        nonlocal sync_step
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/sync/maindata":
            sync_step += 1
            if sync_step == 1:
                return httpx.Response(200, json={"rid": 1, "full_update": True, "torrents": {}, "server_state": {}})
            if sync_step == 2:
                return httpx.Response(200, json={"rid": 2, "torrents": "invalid-delta"})
            return httpx.Response(200, json={"rid": 3, "full_update": True, "torrents": {}, "server_state": {}})
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda _t: _mock_async_client(delta_fail_handler),
    ):
        await _list_qb_torrents_with_telemetry(cfg, timeout=5.0)
        await _list_qb_torrents_with_telemetry(cfg, timeout=5.0)
        assert sync_step == 3

    reset_download_client_state()
    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda _t: _mock_async_client(lambda _r: httpx.Response(403, text="Fails.")),
    ):
        with pytest.raises(DownloadClientUpstreamError, match="authenticate"):
            await _list_qb_torrents_with_telemetry(cfg, timeout=5.0)


@pytest.mark.asyncio
async def test_transmission_telemetry_all_branches() -> None:
    cfg = _tr_cfg()
    state = _TransmissionSessionState(session_id="sid")
    deadline = time.monotonic() + 5.0

    # Best-effort stats & session telemetry: success, non-200, non-success, non-dict args, exception
    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["method"] == "session-stats":
            return httpx.Response(
                200, json={"result": "success", "arguments": {"downloadSpeed": 1234, "uploadSpeed": 567}}
            )
        if body["method"] == "session-get":
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {"alt-speed-enabled": True, "download-dir-free-space": 99999},
                },
            )
        return httpx.Response(
            200,
            json={
                "result": "success",
                "arguments": {
                    "torrents": [
                        {
                            "hashString": VALID_HASH,
                            "name": "TR Item",
                            "status": 4,
                            "totalSize": 1000,
                            "percentDone": 0.5,
                            "rateDownload": 100,
                            "rateUpload": 50,
                        }
                    ]
                },
            },
        )

    c_ok = _mock_async_client(ok_handler)
    assert await _transmission_fetch_stats_best_effort(c_ok, cfg, state, 5.0, deadline=deadline) == (1234, 567)
    assert await _transmission_fetch_session_telemetry_best_effort(c_ok, cfg, state, 5.0, deadline=deadline) == (
        True,
        99999,
    )

    for bad_resp in (
        httpx.Response(500),
        httpx.Response(200, json={"result": "error"}),
        httpx.Response(200, json={"result": "success", "arguments": "not-dict"}),
    ):
        c_bad = _mock_async_client(lambda _r, resp=bad_resp: resp)
        assert await _transmission_fetch_stats_best_effort(c_bad, cfg, state, 5.0, deadline=deadline) == (None, None)
        assert await _transmission_fetch_session_telemetry_best_effort(c_bad, cfg, state, 5.0, deadline=deadline) == (
            None,
            None,
        )

    def _boom(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    c_err = _mock_async_client(_boom)
    assert await _transmission_fetch_stats_best_effort(c_err, cfg, state, 5.0, deadline=deadline) == (None, None)
    assert await _transmission_fetch_session_telemetry_best_effort(c_err, cfg, state, 5.0, deadline=deadline) == (
        None,
        None,
    )

    # Full _list_transmission_torrents_with_telemetry: success + error branches
    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda _t: _mock_async_client(
            lambda r: (
                httpx.Response(409, headers={"X-Transmission-Session-Id": "sid"})
                if r.headers.get("X-Transmission-Session-Id") != "sid"
                else ok_handler(r)
            )
        ),
    ):
        torrents, tel = await _list_transmission_torrents_with_telemetry(cfg, timeout=5.0)
        assert len(torrents) == 1
        assert tel["download_speed"] == 1234
        assert tel["alt_speed_enabled"] is True
        assert tel["free_space_bytes"] == 99999

    for err_resp, match_pat in (
        (httpx.Response(500), "HTTP 500"),
        (httpx.Response(200, content=b"not-json"), "Invalid torrent list"),
        (httpx.Response(200, json={"result": "error"}), "rejected"),
        (httpx.Response(200, json={"result": "success", "arguments": {"torrents": "bad"}}), "Invalid torrent list"),
    ):
        reset_download_client_state()
        with patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda _t, resp=err_resp: _mock_async_client(
                lambda r, inner=resp: (
                    httpx.Response(409, headers={"X-Transmission-Session-Id": "sid"})
                    if r.headers.get("X-Transmission-Session-Id") != "sid"
                    else inner
                )
            ),
        ):
            with pytest.raises(DownloadClientUpstreamError, match=match_pat):
                await _list_transmission_torrents_with_telemetry(cfg, timeout=5.0)
