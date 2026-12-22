import asyncio
import json
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import app, create_app
from app.api.downloads import _close_stream_if_possible
from app.api.indexers import (
    AUTHENTICATION_ERROR,
    INDEXER_FETCH_ERROR,
    AuthError,
    _fetch_upstream_detailed_indexers_with_stale_fallback,
    ensure_jackett_auth_and_indexers,
    get_indexer_ids_from_cache,
)
from app.config import reset_settings_cache
from app.services import auth as auth_module
from app.services import download_clients as dc_pkg
from app.services import jackett_client as jc_pkg
from app.services import torrent_proxy as tp_pkg
from app.services.auth import (
    IndexerExecutionBudget,
    JackettAuthError,
    _perform_jackett_login_flow,
    _request_with_auth_retry,
)
from app.services.cache import (
    clear_jackett_cookie_cache,
    get_jackett_cookie_from_cache,
    set_configured_indexers_in_cache,
    set_jackett_cookie_in_cache,
)
from app.services.download_clients import (
    DownloadClientConfigError,
    DownloadClientUpstreamError,
    DownloadItemValidationError,
    DownloadSpeedLimitRequest,
    DownloadTorrentActionRequest,
    perform_download_torrent_action,
    set_download_speed_limit,
)
from app.services.download_clients.http import _get_transmission_session_state
from app.services.download_clients.schemas import _ConfiguredClient
from app.services.download_clients.service import _validate_action_hashes
from app.services.download_clients.transmission.rpc import _transmission_rpc_call_shared
from app.services.download_helpers import build_download_telemetry, safe_non_negative_int
from app.services.torrent_proxy import (
    TorrentFetchError,
    TorrentStreamResult,
    TorrentTimeoutError,
    TorrentTooLargeError,
    inspect_jackett_torrent,
    inspect_magnet_uri,
    open_jackett_torrent_stream,
)
from app.services.torrent_proxy.stream import _stream_remaining_chunks
from tests.conftest import TEST_APP_AUTH_TOKEN, TEST_JACKETT_URL

AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Item 1: Shared telemetry helpers & Transmission 409 lock deadline
# ---------------------------------------------------------------------------


def test_shared_telemetry_helpers_sanitize_and_build_payload() -> None:
    assert safe_non_negative_int(100) == 100
    assert safe_non_negative_int(42.9) == 42
    assert safe_non_negative_int(-5) is None
    assert safe_non_negative_int(True) is None
    assert safe_non_negative_int("123") == 123
    assert safe_non_negative_int("bad") is None
    assert safe_non_negative_int(None) is None

    telemetry = build_download_telemetry(
        free_space_bytes=999999,
        download_speed=1500,
        upload_speed=0,
        alt_speed_enabled=True,
    )
    assert telemetry == {
        "free_space_bytes": 999999,
        "download_speed": 1500,
        "upload_speed": 0,
        "alt_speed_enabled": True,
    }

    minimal = build_download_telemetry(
        free_space_bytes=None,
        download_speed=None,
        upload_speed=None,
        alt_speed_enabled=None,
    )
    assert minimal == {}


@pytest.mark.asyncio
async def test_transmission_409_lock_respects_monotonic_deadline() -> None:
    cfg = _ConfiguredClient(
        id="transmission",
        type="transmission",
        name="Transmission",
        url="https://tr-deadline.test/transmission/rpc",
        username="",
        password="",
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=False,
        supports_tags=True,
        supports_paused=True,
        supports_save_path=True,
    )
    state = _get_transmission_session_state(cfg)
    state.session_id = "stale-sid"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, headers={"X-Transmission-Session-Id": "fresh-sid"})

    async with state.lock:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(
                    _transmission_rpc_call_shared(
                        mock_client,
                        cfg,
                        {"method": "session-get"},
                        state,
                        timeout=5.0,
                        deadline=time.monotonic() + 0.05,
                    ),
                    timeout=5.0,
                )


# ---------------------------------------------------------------------------
# Item 2: App-scoped CircuitBreaker isolation & budget-bounded auth refresh
# ---------------------------------------------------------------------------


def test_create_app_isolates_circuit_breakers_across_instances(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")
    reset_settings_cache()

    app_a = create_app()
    app_b = create_app()

    detailed_payload = [
        {
            "id": "idx_iso",
            "name": "Isolated Indexer",
            "type": "public",
            "last_error": "",
            "site_link": "https://iso.test",
            "categories": [],
        }
    ]

    with TestClient(app_a) as client_a, TestClient(app_b) as client_b:
        with (
            patch(
                "app.api.streaming.ensure_jackett_auth_and_indexers",
                new=AsyncMock(return_value=("cookie=1", {"idx_iso"})),
            ),
            patch(
                "app.api.routes.load_detailed_indexers",
                new=AsyncMock(return_value=detailed_payload),
            ),
            patch(
                "app.services.jackett_client.stream._fetch_results_from_jackett",
                new=AsyncMock(side_effect=httpx.ConnectError("upstream down")),
            ),
        ):
            # Trigger 2 failures on app_a via single-indexer and multi-indexer routes.
            r1 = client_a.get("/search/idx_iso?query=ubuntu", headers=AUTH_HEADERS)
            assert r1.status_code == 200
            r2 = client_a.post(
                "/search/multiple?query=ubuntu",
                headers=AUTH_HEADERS,
                json={"indexer_ids": ["idx_iso"]},
            )
            assert r2.status_code == 200

            # app_a's /indexers sees idx_iso as open/degraded.
            idx_a = client_a.get("/indexers", headers=AUTH_HEADERS)
            assert idx_a.status_code == 200
            assert idx_a.json()["indexers"][0]["circuit_state"] == "open"

            # app_b's /indexers is completely unaffected (still closed/healthy).
            idx_b = client_b.get("/indexers", headers=AUTH_HEADERS)
            assert idx_b.status_code == 200
            assert idx_b.json()["indexers"][0]["circuit_state"] == "closed"


@pytest.mark.asyncio
async def test_auth_refresh_bounds_cookie_lock_and_preserves_fresh_cookie() -> None:
    clear_jackett_cookie_cache()
    set_jackett_cookie_in_cache("stale_cookie")

    # Hold _cookie_lock so the refreshing caller must wait and hit its short budget.
    async with auth_module._cookie_lock:
        budget = IndexerExecutionBudget(total_timeout=0.05, search_deadline=time.monotonic() + 0.05)

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, text="Unauthorized")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
            with pytest.raises(JackettAuthError, match="Timed out refreshing Jackett cookie"):
                await asyncio.wait_for(
                    _request_with_auth_retry(
                        mock_client,
                        "GET",
                        f"{TEST_JACKETT_URL}/api/v2.0/indexers/idx1/results",
                        {},
                        {"Cookie": "Jackett=stale_cookie"},
                        "stale_cookie",
                        timeout=5.0,
                        budget=budget,
                    ),
                    timeout=5.0,
                )
        # While lock was held, another caller populated a fresh cookie; the timed-out caller must NOT clear it.
        set_jackett_cookie_in_cache("fresh_cookie")

    assert get_jackett_cookie_from_cache() == "fresh_cookie"


@pytest.mark.asyncio
async def test_perform_jackett_login_flow_bounds_each_step_to_remaining_deadline() -> None:
    observed_timeouts: list[float] = []

    async def fake_get(url: str, **kwargs: Any) -> httpx.Response:
        observed_timeouts.append(float(kwargs["timeout"]))
        return httpx.Response(200, text="ok", request=httpx.Request("GET", url))

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=fake_get)
    mock_client.cookies = httpx.Cookies()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    deadline = time.monotonic() + 0.5
    with patch("app.services.auth.httpx.AsyncClient", return_value=mock_client):
        result = await _perform_jackett_login_flow(
            f"{TEST_JACKETT_URL}/UI/Dashboard",
            f"{TEST_JACKETT_URL}/UI/Login",
            deadline=deadline,
        )
    assert result is None
    assert len(observed_timeouts) == 4
    assert all(0.0 < t <= 0.51 for t in observed_timeouts)

    # Already-expired deadline raises httpx.TimeoutException immediately with 0 GETs.
    mock_client.get.reset_mock()
    with patch("app.services.auth.httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(httpx.TimeoutException):
            await _perform_jackett_login_flow(
                f"{TEST_JACKETT_URL}/UI/Dashboard",
                f"{TEST_JACKETT_URL}/UI/Login",
                deadline=time.monotonic() - 0.01,
            )
    mock_client.get.assert_not_awaited()


# ---------------------------------------------------------------------------
# Item 3: Error-path tests for downloads, service, torrent_proxy.stream, indexers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_close_stream_if_possible_and_proxy_response_build_cleanup(client: TestClient) -> None:
    await _close_stream_if_possible(None)

    closed = False

    class FakeStream:
        def __aiter__(self) -> AsyncIterator[bytes]:
            return self

        async def __anext__(self) -> bytes:
            raise StopAsyncIteration

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    stream = FakeStream()
    await _close_stream_if_possible(stream)
    assert closed is True

    # If _build_torrent_response raises after open_jackett_torrent_stream succeeds, stream is closed.
    closed2 = False

    class FakeStream2(FakeStream):
        async def aclose(self) -> None:
            nonlocal closed2
            closed2 = True

    with (
        patch(
            "app.api.downloads.open_jackett_torrent_stream",
            new=AsyncMock(return_value=TorrentStreamResult(stream=FakeStream2())),
        ),
        patch("app.api.downloads._build_torrent_response", side_effect=RuntimeError("header build boom")),
    ):
        with pytest.raises(RuntimeError, match="header build boom"):
            client.get(
                "/downloads/torrent",
                params={"url": f"{TEST_JACKETT_URL}/dl/test.torrent"},
                headers=AUTH_HEADERS,
            )
    assert closed2 is True


def test_downloads_api_error_mappings_for_action_inspect_and_speed_limit(client: TestClient) -> None:
    # /downloads/torrents/action -> 504 and 400
    with patch(
        "app.api.downloads.perform_download_torrent_action",
        new=AsyncMock(side_effect=DownloadClientUpstreamError("upstream timeout", status_code=504)),
    ):
        resp = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"action": "pause", "hashes": ["a" * 40]},
        )
    assert resp.status_code == 504

    # /downloads/torrent/inspect -> 413, 504, 502
    for exc, expected_status in [
        (TorrentTooLargeError("too large"), 413),
        (TorrentTimeoutError("timed out"), 504),
        (TorrentFetchError("bad gateway"), 502),
    ]:
        with patch("app.api.downloads.inspect_jackett_torrent", new=AsyncMock(side_effect=exc)):
            resp = client.get(
                "/downloads/torrent/inspect",
                params={"url": f"{TEST_JACKETT_URL}/dl/a.torrent"},
                headers=AUTH_HEADERS,
            )
        assert resp.status_code == expected_status

    # /downloads/speed-limit -> 502 and 400
    with patch(
        "app.api.downloads.set_download_speed_limit",
        new=AsyncMock(side_effect=DownloadClientUpstreamError("down", status_code=502)),
    ):
        resp = client.post("/downloads/speed-limit", headers=AUTH_HEADERS, json={"alt_speed_enabled": True})
    assert resp.status_code == 502

    with patch(
        "app.api.downloads.set_download_speed_limit",
        new=AsyncMock(side_effect=DownloadClientConfigError("not configured")),
    ):
        resp = client.post("/downloads/speed-limit", headers=AUTH_HEADERS, json={"alt_speed_enabled": True})
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_download_service_speed_limit_and_action_error_mappings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "https://qb-err.test")
    reset_settings_cache()

    with pytest.raises(DownloadItemValidationError, match="At least one valid"):
        _validate_action_hashes([])

    req_speed = DownloadSpeedLimitRequest(client_id="qbittorrent", alt_speed_enabled=True)
    with patch(
        "app.services.download_clients.service._qb_set_speed_limit",
        new=AsyncMock(side_effect=httpx.ReadTimeout("timeout")),
    ):
        with pytest.raises(DownloadClientUpstreamError) as exc_info:
            await set_download_speed_limit(req_speed)
    assert exc_info.value.status_code == 504

    with patch(
        "app.services.download_clients.service._qb_set_speed_limit",
        new=AsyncMock(side_effect=RuntimeError("unexpected")),
    ):
        with pytest.raises(DownloadClientUpstreamError) as exc_info2:
            await set_download_speed_limit(req_speed)
    assert exc_info2.value.status_code == 502

    with patch(
        "app.services.download_clients.service._qb_set_speed_limit",
        new=AsyncMock(side_effect=DownloadClientUpstreamError("already mapped", status_code=502)),
    ):
        with pytest.raises(DownloadClientUpstreamError, match="already mapped"):
            await set_download_speed_limit(req_speed)

    req_action = DownloadTorrentActionRequest(client_id="qbittorrent", action="pause", hashes=["a" * 40])
    with patch(
        "app.services.download_clients.service._qb_perform_action",
        new=AsyncMock(side_effect=TimeoutError("deadline")),
    ):
        with pytest.raises(DownloadClientUpstreamError) as exc_info3:
            await perform_download_torrent_action(req_action)
    assert exc_info3.value.status_code == 504

    with patch(
        "app.services.download_clients.service._qb_perform_action",
        new=AsyncMock(side_effect=RuntimeError("boom")),
    ):
        with pytest.raises(DownloadClientUpstreamError) as exc_info4:
            await perform_download_torrent_action(req_action)
    assert exc_info4.value.status_code == 502

    with patch(
        "app.services.download_clients.service._qb_perform_action",
        new=AsyncMock(side_effect=DownloadClientUpstreamError("passthrough", status_code=502)),
    ):
        with pytest.raises(DownloadClientUpstreamError, match="passthrough"):
            await perform_download_torrent_action(req_action)


@pytest.mark.asyncio
async def test_torrent_proxy_stream_midstream_errors_and_owned_client_cleanup() -> None:
    # 1. Mid-stream deadline expiry
    closed_timeout = False

    async def on_close_timeout() -> None:
        nonlocal closed_timeout
        closed_timeout = True

    async def slow_iter() -> AsyncIterator[bytes]:
        yield b"second"

    gen_timeout = _stream_remaining_chunks(
        b"first",
        slow_iter(),
        max_bytes=1024,
        deadline=time.monotonic() - 1.0,
        redacted_url="https://jackett.test/dl",
        on_close=on_close_timeout,
    )
    assert await anext(gen_timeout) == b"first"
    with pytest.raises(TorrentTimeoutError):
        await anext(gen_timeout)
    assert closed_timeout is True

    # 2. Mid-stream httpx.HTTPError
    closed_http = False

    async def on_close_http() -> None:
        nonlocal closed_http
        closed_http = True

    async def err_iter() -> AsyncIterator[bytes]:
        raise httpx.RemoteProtocolError("reset")
        yield b""  # pragma: no cover

    gen_http = _stream_remaining_chunks(
        b"first",
        err_iter(),
        max_bytes=1024,
        deadline=time.monotonic() + 5.0,
        redacted_url="https://jackett.test/dl",
        on_close=on_close_http,
    )
    assert await anext(gen_http) == b"first"
    with pytest.raises(TorrentFetchError):
        await anext(gen_http)
    assert closed_http is True

    # 3. Mid-stream empty chunk skipped + max_bytes overflow
    closed_large = False

    async def on_close_large() -> None:
        nonlocal closed_large
        closed_large = True

    async def big_iter() -> AsyncIterator[bytes]:
        yield b""
        yield b"x" * 20

    gen_large = _stream_remaining_chunks(
        b"first",
        big_iter(),
        max_bytes=10,
        deadline=time.monotonic() + 5.0,
        redacted_url="https://jackett.test/dl",
        on_close=on_close_large,
    )
    assert await anext(gen_large) == b"first"
    with pytest.raises(TorrentTooLargeError):
        await anext(gen_large)
    assert closed_large is True

    # 4. open_jackett_torrent_stream creates owned_client when pool is None and maps httpx.HTTPError -> TorrentFetchError
    fake_client = MagicMock(spec=httpx.AsyncClient)
    fake_client.build_request.return_value = httpx.Request("GET", f"{TEST_JACKETT_URL}/dl/x.torrent")
    fake_client.send = AsyncMock(side_effect=httpx.ConnectError("refused"))
    fake_client.aclose = AsyncMock()

    with (
        patch("app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=None),
        patch("app.services.torrent_proxy.stream.httpx.AsyncClient", return_value=fake_client),
    ):
        with pytest.raises(TorrentFetchError):
            await open_jackett_torrent_stream(f"{TEST_JACKETT_URL}/dl/x.torrent")
    fake_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_indexers_error_and_fallback_paths() -> None:
    # Simple indexers fallback when detailed cache is absent
    set_configured_indexers_in_cache(["idx_simple"])
    assert get_indexer_ids_from_cache() == {"idx_simple"}

    # Cookie failure serves stale cache if present
    stale_data = [{"id": "idx_stale", "name": "Stale", "categories": []}]
    with (
        patch("app.api.indexers.get_jackett_cookie_cached", new=AsyncMock(return_value=None)),
        patch("app.api.indexers.get_stale_detailed_indexers_from_cache", return_value=stale_data),
    ):
        res, is_stale = await _fetch_upstream_detailed_indexers_with_stale_fallback()
    assert res == stale_data
    assert is_stale is True

    # Cookie failure raises HTTP 500 when no stale cache exists
    with (
        patch("app.api.indexers.get_jackett_cookie_cached", new=AsyncMock(return_value=None)),
        patch("app.api.indexers.get_stale_detailed_indexers_from_cache", return_value=None),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await _fetch_upstream_detailed_indexers_with_stale_fallback()
    assert exc_info.value.status_code == 500

    # Upstream failure re-raises when no stale cache exists
    with (
        patch("app.api.indexers.get_jackett_cookie_cached", new=AsyncMock(return_value="cookie=1")),
        patch("app.api.indexers.get_detailed_configured_indexers", new=AsyncMock(side_effect=RuntimeError("boom"))),
        patch("app.api.indexers.get_stale_detailed_indexers_from_cache", return_value=None),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            await _fetch_upstream_detailed_indexers_with_stale_fallback()

    # ensure_jackett_auth_and_indexers: missing cookie -> AuthError
    with patch("app.api.indexers.get_jackett_cookie_cached", new=AsyncMock(return_value=None)):
        with pytest.raises(AuthError, match=AUTHENTICATION_ERROR):
            await ensure_jackett_auth_and_indexers()

    # ensure_jackett_auth_and_indexers: HTTPException with non-str detail sanitized into AuthError
    from app.services import cache as cache_module

    cache_module.reset_cache_state(reset_disk_cache=False)
    with (
        patch("app.api.indexers.get_jackett_cookie_cached", new=AsyncMock(return_value="cookie=1")),
        patch("app.api.indexers.get_indexer_ids_from_cache", return_value=None),
        patch(
            "app.api.indexers.load_detailed_indexers",
            new=AsyncMock(side_effect=HTTPException(status_code=502, detail={"msg": "upstream bad"})),
        ),
    ):
        with pytest.raises(AuthError) as auth_exc:
            await ensure_jackett_auth_and_indexers()
    assert json.loads(str(auth_exc.value)) == {"msg": "upstream bad"}

    # ensure_jackett_auth_and_indexers: unexpected Exception -> AuthError(INDEXER_FETCH_ERROR)
    with (
        patch("app.api.indexers.get_jackett_cookie_cached", new=AsyncMock(return_value="cookie=1")),
        patch("app.api.indexers.get_indexer_ids_from_cache", return_value=None),
        patch("app.api.indexers.load_detailed_indexers", new=AsyncMock(side_effect=RuntimeError("boom"))),
    ):
        with pytest.raises(AuthError, match=INDEXER_FETCH_ERROR):
            await ensure_jackett_auth_and_indexers()


# ---------------------------------------------------------------------------
# Item 4: Package export hygiene & module line-count bounds
# ---------------------------------------------------------------------------


def test_refactored_packages_export_no_private_symbols_and_respect_size_cap() -> None:
    for pkg in (dc_pkg, jc_pkg, tp_pkg):
        exported = getattr(pkg, "__all__", [])
        assert exported, f"{pkg.__name__}.__all__ must be non-empty"
        private = [name for name in exported if name.startswith("_")]
        assert not private, f"{pkg.__name__}.__all__ leaks private symbols: {private}"

    http_source = (REPO_ROOT / "app/services/download_clients/http.py").read_text(encoding="utf-8")
    assert "sys.modules" not in http_source

    for rel_dir in (
        "app/services/jackett_client",
        "app/services/torrent_proxy",
        "app/services/download_clients",
    ):
        for py_file in sorted((REPO_ROOT / rel_dir).rglob("*.py")):
            line_count = len(py_file.read_text(encoding="utf-8").splitlines())
            assert line_count <= 350, f"{py_file} has {line_count} lines (limit 350)"


# ---------------------------------------------------------------------------
# Item 5: Magnet tracker extraction/redaction & offloaded torrent inspection
# ---------------------------------------------------------------------------


def test_inspect_magnet_uri_extracts_redacts_deduplicates_and_sorts_trackers() -> None:
    magnet = (
        "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567"
        "&dn=Ubuntu%20ISO"
        "&tr=https%3A%2F%2Fuser%3Asecret%40tracker-b.example.org%3A8443%2Fannounce%3Fpasskey%3Dtopsecret"
        "&tr=udp%3A%2F%2Ftracker-a.example.org%3A6969%2Fannounce"
        "&tr=https%3A%2F%2Ftracker-b.example.org%3A8443%2Fother%3Ftoken%3Dxyz"
        "&tr="
        "&tr=not-a-valid-url"
    )
    summary = inspect_magnet_uri(magnet)
    assert summary["source"] == "magnet"
    assert summary["name"] == "Ubuntu ISO"
    assert summary["info_hash"] == "0123456789abcdef0123456789abcdef01234567"
    assert summary["trackers"] == [
        "https://tracker-b.example.org",
        "udp://tracker-a.example.org",
    ]
    # Ensure credentials and passkeys are completely redacted
    for tracker in summary["trackers"]:
        assert "secret" not in tracker
        assert "passkey" not in tracker
        assert "token" not in tracker


@pytest.mark.asyncio
async def test_inspect_jackett_torrent_offloads_small_payloads_to_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES", "65536")
    reset_settings_cache()

    small_torrent = b"d8:announce24:https://tracker.test/ann4:infod6:lengthi42e4:name4:testee"
    to_thread_calls: list[object] = []

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        to_thread_calls.append(fn)
        return fn(*args, **kwargs)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=small_torrent))
    ) as mock_client:
        with patch("app.services.torrent_proxy.inspect.asyncio.to_thread", side_effect=spy_to_thread):
            summary = await inspect_jackett_torrent(
                f"{TEST_JACKETT_URL}/dl/small.torrent",
                http_client=mock_client,
            )

    assert summary["name"] == "test"
    assert summary["total_size"] == 42
    assert len(to_thread_calls) == 1
