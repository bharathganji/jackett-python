import asyncio
import json
import time
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import get_settings, reset_settings_cache
from app.services.download_clients import (
    DownloadClientUpstreamError,
    list_download_torrents,
    reset_download_client_state,
)
from app.services.download_clients.http import _get_transmission_session_state, _run_primary_with_telemetry
from app.services.download_clients.qbittorrent import _list_qb_torrents_with_telemetry, _qb_set_speed_limit
from app.services.download_clients.schemas import _ConfiguredClient, _ValidatedItem
from app.services.download_clients.transmission import (
    _probe_transmission,
    _send_batch_transmission,
    _transmission_set_speed_limit,
)
from tests.conftest import TEST_APP_AUTH_TOKEN

AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}
MAGNET_1 = "magnet:?xt=urn:btih:1111111111111111111111111111111111111111"
MAGNET_2 = "magnet:?xt=urn:btih:2222222222222222222222222222222222222222"


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def _make_tr_cfg(url: str = "https://tr.test/transmission/rpc") -> _ConfiguredClient:
    return _ConfiguredClient(
        id="transmission",
        type="transmission",
        name="Transmission",
        url=url,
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


def _make_qb_cfg(url: str = "https://qb.test") -> _ConfiguredClient:
    return _ConfiguredClient(
        id="qbittorrent",
        type="qbittorrent",
        name="qBittorrent",
        url=url,
        username="",
        password="",
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=True,
        supports_tags=True,
        supports_paused=True,
        supports_save_path=True,
    )


# ---------------------------------------------------------------------------
# Item 1: Transmission probe field projection, warm parallelization & 30s label cache
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transmission_probe_projects_fields_caches_labels_and_invalidates_on_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rpc_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rpc_calls.append(body)
        if not request.headers.get("X-Transmission-Session-Id"):
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-1"})
        if body["method"] == "session-get":
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"rpc-version": 17, "download-dir": "/downloads"}},
            )
        if body["method"] == "torrent-get":
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"torrents": [{"labels": ["movies", "4k"]}]}},
            )
        if body["method"] == "torrent-add":
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"torrent-added": {"id": 99}}},
            )
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    cfg = _make_tr_cfg()
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    with (
        patch(
            "app.services.download_clients.transmission.probe._acquire_download_http_client",
            side_effect=lambda timeout, client_type="transmission": httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ),
        ),
        patch(
            "app.services.download_clients.transmission.batch._acquire_download_http_client",
            side_effect=lambda timeout, client_type="transmission": httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ),
        ),
    ):
        # First probe (cold): 409 handshake + projected session-get + torrent-get labels.
        probe1 = await _probe_transmission(cfg, timeout=5.0)
        assert probe1.reachable is True
        assert probe1.default_save_path == "/downloads"
        assert probe1.available_tags == ["4k", "movies"]
        session_calls = [c for c in rpc_calls if c["method"] == "session-get"]
        assert session_calls[-1]["arguments"]["fields"] == ["rpc-version", "download-dir", "download-dir-free-space"]
        assert len([c for c in rpc_calls if c["method"] == "torrent-get"]) == 1

        # Second probe within 30s TTL: uses cached labels, 0 torrent-get calls!
        rpc_calls.clear()
        now = 1010.0
        probe2 = await _probe_transmission(cfg, timeout=5.0)
        assert probe2.available_tags == ["4k", "movies"]
        assert len([c for c in rpc_calls if c["method"] == "torrent-get"]) == 0
        assert len([c for c in rpc_calls if c["method"] == "session-get"]) == 1

        # Sending a batch with non-empty labels invalidates the label cache.
        await _send_batch_transmission(
            cfg,
            [_ValidatedItem(index=0, id="1", title="T1", magnet_uri=MAGNET_1, download_url=None, info_hash=None)],
            tags=["new-label"],
            paused=False,
            save_path=None,
            settings=get_settings(),
        )
        state = _get_transmission_session_state(cfg)
        assert state.labels_cached_until == 0.0

        # Next probe (warm session id) runs session-get + torrent-get in parallel.
        rpc_calls.clear()
        probe3 = await _probe_transmission(cfg, timeout=5.0)
        assert probe3.available_tags == ["4k", "movies"]
        assert len([c for c in rpc_calls if c["method"] == "torrent-get"]) == 1


@pytest.mark.asyncio
async def test_transmission_probe_discards_labels_when_rpc_below_16_and_never_caches_empty() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["method"] == "session-get":
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"rpc-version": 15, "download-dir": "/dl"}},
            )
        if body["method"] == "torrent-get":
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"torrents": [{"labels": ["should-discard"]}]}},
            )
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    cfg = _make_tr_cfg("https://tr-old.test/transmission/rpc")
    # Warm session_id so probe runs parallel path.
    _get_transmission_session_state(cfg).session_id = "sid-warm"

    with patch(
        "app.services.download_clients.transmission.probe._acquire_download_http_client",
        side_effect=lambda timeout, client_type="transmission": httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    ):
        probe = await _probe_transmission(cfg, timeout=5.0)

    assert probe.reachable is True
    assert probe.available_tags == []
    state = _get_transmission_session_state(cfg)
    assert state.labels_cached_until == 0.0


# ---------------------------------------------------------------------------
# Item 7a: qBittorrent single sync/maindata snapshot + fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_queue_uses_single_sync_maindata_snapshot_without_legacy_calls() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.", headers={"Set-Cookie": "SID=abc"})
        if request.url.path == "/api/v2/sync/maindata":
            assert request.url.params.get("rid") == "0"
            return httpx.Response(
                200,
                json={
                    "rid": 1,
                    "full_update": True,
                    "torrents": {
                        "deadbeef01": {
                            "name": "Ubuntu ISO",
                            "size": 1000,
                            "progress": 0.5,
                            "dlspeed": 200,
                            "upspeed": 50,
                            "state": "downloading",
                            "category": "linux",
                            "tags": "iso, official",
                            "save_path": "/downloads",
                        }
                    },
                    "server_state": {
                        "dl_info_speed": 200,
                        "up_info_speed": 50,
                        "use_alt_speed_limits": True,
                        "dl_rate_limit": 1024,
                        "up_rate_limit": 512,
                        "free_space_on_disk": 999999,
                    },
                },
            )
        raise AssertionError(f"Unexpected legacy endpoint called: {request.url.path}")

    cfg = _make_qb_cfg()
    with patch(
        "app.services.download_clients.qbittorrent.telemetry._acquire_download_http_client",
        side_effect=lambda timeout, client_type="qbittorrent": httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    ):
        items, telemetry = await _list_qb_torrents_with_telemetry(cfg, timeout=5.0)

    assert paths == ["/api/v2/sync/maindata"]
    assert len(items) == 1
    # Map key was injected as hash when absent from entry dict.
    assert items[0]["info_hash"] == "deadbeef01"
    assert items[0]["name"] == "Ubuntu ISO"
    assert telemetry["alt_speed_enabled"] is True
    assert telemetry["download_speed"] == 200
    assert telemetry["upload_speed"] == 50
    assert telemetry["free_space_bytes"] == 999999


@pytest.mark.asyncio
async def test_qb_queue_falls_back_to_legacy_endpoints_when_sync_maindata_fails() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.", headers={"Set-Cookie": "SID=abc"})
        if request.url.path == "/api/v2/sync/maindata":
            return httpx.Response(404, text="Not Found")
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(
                200,
                json=[{"hash": "cafe01", "name": "Fallback Item", "size": 500, "progress": 1.0, "state": "uploading"}],
            )
        if request.url.path == "/api/v2/transfer/info":
            return httpx.Response(
                200,
                json={"dl_info_speed": 10, "up_info_speed": 20, "dl_rate_limit": 0, "up_rate_limit": 0},
            )
        if request.url.path == "/api/v2/transfer/speedLimitsMode":
            return httpx.Response(200, text="0")
        return httpx.Response(404)

    cfg = _make_qb_cfg("https://qb-legacy.test")
    with patch(
        "app.services.download_clients.qbittorrent.telemetry._acquire_download_http_client",
        side_effect=lambda timeout, client_type="qbittorrent": httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    ):
        items, telemetry = await _list_qb_torrents_with_telemetry(cfg, timeout=5.0)

    # sync/maindata called only once, then fell back cleanly to legacy endpoints.
    assert paths.count("/api/v2/sync/maindata") == 1
    assert "/api/v2/torrents/info" in paths
    assert len(items) == 1
    assert items[0]["info_hash"] == "cafe01"
    assert telemetry["alt_speed_enabled"] is False
    assert telemetry.get("free_space_bytes") is None


# ---------------------------------------------------------------------------
# Item 7b: Download telemetry timeout budgets & structured task cancellation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_primary_with_telemetry_cancels_siblings_on_primary_failure() -> None:
    telemetry_cancelled = asyncio.Event()

    async def failing_primary() -> str:
        await asyncio.sleep(0.01)
        raise RuntimeError("primary boom")

    async def slow_telemetry() -> int:
        try:
            await asyncio.sleep(10.0)
            return 1
        except asyncio.CancelledError:
            telemetry_cancelled.set()
            raise

    with pytest.raises(RuntimeError, match="primary boom"):
        await _run_primary_with_telemetry(
            failing_primary(),
            [(slow_telemetry(), None)],
            deadline=time.monotonic() + 5.0,
        )

    assert telemetry_cancelled.is_set()


@pytest.mark.asyncio
async def test_run_primary_with_telemetry_bounds_tail_wait_and_returns_fallback() -> None:
    telemetry_cancelled = asyncio.Event()

    async def fast_primary() -> str:
        return "ok"

    async def hanging_telemetry() -> int:
        try:
            await asyncio.sleep(10.0)
            return 42
        except asyncio.CancelledError:
            telemetry_cancelled.set()
            raise

    started = time.monotonic()
    primary_res, telemetry_res = await _run_primary_with_telemetry(
        fast_primary(),
        [(hanging_telemetry(), "fallback")],
        deadline=started + 5.0,
        tail_wait_cap=0.05,
    )
    elapsed = time.monotonic() - started
    assert primary_res == "ok"
    assert telemetry_res == ["fallback"]
    assert telemetry_cancelled.is_set()
    assert elapsed < 0.5


@pytest.mark.asyncio
async def test_download_queue_maps_timeout_error_to_504(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "https://qb-timeout.test")
    monkeypatch.setenv("DOWNLOAD_CLIENT_TIMEOUT_SECONDS", "0.05")
    reset_settings_cache()

    async def slow_list(*args: Any, **kwargs: Any) -> Any:
        raise TimeoutError("Download client request timed out")

    with patch("app.services.download_clients.service._list_qb_torrents_with_telemetry", side_effect=slow_list):
        with pytest.raises(DownloadClientUpstreamError) as exc_info:
            await list_download_torrents("qbittorrent")
    assert exc_info.value.status_code == 504


# ---------------------------------------------------------------------------
# Item 8: Per-client speed_limit_lock for concurrent speed-limit updates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_concurrent_alt_speed_enable_does_not_double_toggle() -> None:
    alt_mode = False
    toggle_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal alt_mode, toggle_count
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.", headers={"Set-Cookie": "SID=abc"})
        if request.url.path == "/api/v2/transfer/speedLimitsMode":
            await asyncio.sleep(0.02)
            return httpx.Response(200, text="1" if alt_mode else "0")
        if request.url.path == "/api/v2/transfer/toggleSpeedLimitsMode":
            await asyncio.sleep(0.02)
            alt_mode = not alt_mode
            toggle_count += 1
            return httpx.Response(200, text="")
        return httpx.Response(404)

    cfg = _make_qb_cfg("https://qb-lock.test")

    with patch(
        "app.services.download_clients.qbittorrent.actions._acquire_download_http_client",
        side_effect=lambda timeout, client_type="qbittorrent": httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    ):
        res1, res2 = await asyncio.gather(
            _qb_set_speed_limit(cfg, True, timeout=5.0),
            _qb_set_speed_limit(cfg, True, timeout=5.0),
        )

    assert alt_mode is True
    assert toggle_count == 1
    assert res1 is True
    assert res2 is True


@pytest.mark.asyncio
async def test_transmission_speed_limit_lock_serializes_concurrent_updates_and_releases_on_error() -> None:
    active = 0
    max_active = 0
    fail_once = True
    state_alt = False

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, max_active, fail_once, state_alt
        body = json.loads(request.content.decode("utf-8"))
        if body["method"] == "session-set":
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.02)
            active -= 1
            if fail_once:
                fail_once = False
                return httpx.Response(500, text="transient error")
            state_alt = bool(body["arguments"].get("alt-speed-enabled", state_alt))
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        if body["method"] == "session-get":
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"alt-speed-enabled": state_alt}},
            )
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    cfg = _make_tr_cfg("https://tr-lock.test/transmission/rpc")

    with patch(
        "app.services.download_clients.transmission.actions._acquire_download_http_client",
        side_effect=lambda timeout, client_type="transmission": httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    ):
        results = await asyncio.gather(
            _transmission_set_speed_limit(cfg, True, timeout=5.0),
            _transmission_set_speed_limit(cfg, True, timeout=5.0),
            return_exceptions=True,
        )

    assert max_active == 1
    assert any(isinstance(r, Exception) for r in results)
    assert any(r is True for r in results)
    # Lock must be released after error so subsequent calls succeed.
    assert not _get_transmission_session_state(cfg).speed_limit_lock.locked()


# ---------------------------------------------------------------------------
# Item 9: Per-item batch routing overrides on POST /downloads/send
# ---------------------------------------------------------------------------


def test_qb_per_item_batch_overrides_and_precedence(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "https://qb-batch.test")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_CATEGORY", "default-cat")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_TAGS", "default-tag")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_PAUSED", "true")
    monkeypatch.setenv("DOWNLOAD_ALLOWED_SAVE_PATHS", "/media")
    reset_settings_cache()

    add_forms: list[dict[str, list[str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.", headers={"Set-Cookie": "SID=abc"})
        if request.url.path == "/api/v2/torrents/add":
            add_forms.append(parse_qs(request.content.decode("utf-8")))
            return httpx.Response(200, text="Ok.")
        return httpx.Response(200, text="")

    with patch(
        "app.services.download_clients.qbittorrent.batch._acquire_download_http_client",
        side_effect=lambda timeout, client_type="qbittorrent": httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    ):
        resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client": "qbittorrent",
                "category": "req-cat",
                "tags": ["req-tag"],
                "paused": True,
                "save_path": "/media/shared",
                "items": [
                    {
                        "id": "i1",
                        "title": "Override Item",
                        "magnet_uri": MAGNET_1,
                        "category": "movies",
                        "tags": [],
                        "paused": False,
                        "save_path": "/media/movies",
                    },
                    {
                        "id": "i2",
                        "title": "Inherited Item",
                        "magnet_uri": MAGNET_2,
                    },
                ],
            },
        )

    assert resp.status_code == 200
    assert len(add_forms) == 2

    # First item uses explicit per-item overrides (including empty tags=[] and paused=False).
    form1 = add_forms[0]
    assert form1["category"] == ["movies"]
    assert "tags" not in form1  # explicit empty tags omits the field
    assert form1["paused"] == ["false"]
    assert form1["savepath"] == ["/media/movies"]

    # Second item inherits request-level values.
    form2 = add_forms[1]
    assert form2["category"] == ["req-cat"]
    assert form2["tags"] == ["req-tag"]
    assert form2["paused"] == ["true"]
    assert form2["savepath"] == ["/media/shared"]


def test_transmission_per_item_batch_overrides_and_fail_fast_save_path(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRANSMISSION_URL", "https://tr-batch.test/transmission/rpc")
    monkeypatch.setenv("TRANSMISSION_DEFAULT_LABELS", "default-lbl")
    monkeypatch.setenv("TRANSMISSION_DEFAULT_PAUSED", "false")
    monkeypatch.setenv("DOWNLOAD_ALLOWED_SAVE_PATHS", "/media")
    reset_settings_cache()

    rpc_adds: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["method"] == "session-get":
            return httpx.Response(200, json={"result": "success", "arguments": {"rpc-version": 17}})
        if body["method"] == "torrent-add":
            rpc_adds.append(body["arguments"])
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"torrent-added": {"id": len(rpc_adds)}}},
            )
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    with patch(
        "app.services.download_clients.transmission.batch._acquire_download_http_client",
        side_effect=lambda timeout, client_type="transmission": httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    ):
        # Fail-fast HTTP 400 if ANY item has a disallowed save_path — 0 items dispatched!
        bad_resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client": "transmission",
                "items": [
                    {"id": "ok", "title": "Good", "magnet_uri": MAGNET_1, "save_path": "/media/ok"},
                    {"id": "bad", "title": "Evil", "magnet_uri": MAGNET_2, "save_path": "/etc/passwd"},
                ],
            },
        )
        assert bad_resp.status_code == 400
        assert len(rpc_adds) == 0

        # Valid per-item overrides on Transmission (category ignored, tags->labels, paused, save_path).
        good_resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client": "transmission",
                "tags": ["req-lbl"],
                "paused": False,
                "items": [
                    {
                        "id": "t1",
                        "title": "Item 1",
                        "magnet_uri": MAGNET_1,
                        "category": "ignored-on-tr",
                        "tags": ["tv", "hd"],
                        "paused": True,
                        "save_path": "/media/tv",
                    },
                    {
                        "id": "t2",
                        "title": "Item 2",
                        "magnet_uri": MAGNET_2,
                        "tags": [],
                        "paused": False,
                    },
                ],
            },
        )

    assert good_resp.status_code == 200
    assert len(rpc_adds) == 2
    assert rpc_adds[0]["labels"] == ["tv", "hd"]
    assert rpc_adds[0]["paused"] is True
    assert rpc_adds[0]["download-dir"] == "/media/tv"
    assert "category" not in rpc_adds[0]

    assert "labels" not in rpc_adds[1]  # explicit empty tags=[] omits labels
    assert rpc_adds[1]["paused"] is False
    assert "download-dir" not in rpc_adds[1]
    reset_download_client_state()


# ---------------------------------------------------------------------------
# Wave 14 Item 1: Transmission probe telemetry cap & batch deadline safeguards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transmission_warm_probe_stays_reachable_when_labels_are_slow() -> None:
    label_cancelled = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["method"] == "session-get":
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"rpc-version": 17, "download-dir": "/downloads"}},
            )
        if body["method"] == "torrent-get":
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                label_cancelled.set()
                raise
            return httpx.Response(200, json={"result": "success", "arguments": {"torrents": []}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    cfg = _make_tr_cfg("https://tr-slow-labels.test/transmission/rpc")
    state = _get_transmission_session_state(cfg)
    state.session_id = "sid-warm"
    state.rpc_version = 17
    state.labels_cached_until = 0.0

    with patch(
        "app.services.download_clients.transmission.probe._acquire_download_http_client",
        side_effect=lambda timeout, client_type="transmission": httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    ):
        started = time.monotonic()
        info = await _probe_transmission(cfg, timeout=0.15)
        elapsed = time.monotonic() - started

    assert info.reachable is True
    assert info.default_save_path == "/downloads"
    assert info.available_tags == []
    assert info.supports_tags is True
    assert label_cancelled.is_set()
    assert elapsed < 0.4


@pytest.mark.asyncio
async def test_transmission_warm_probe_cancels_label_task_when_session_get_fails() -> None:
    label_started = asyncio.Event()
    label_cancelled = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["method"] == "session-get":
            await label_started.wait()
            raise httpx.ConnectError("connection refused")
        if body["method"] == "torrent-get":
            label_started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                label_cancelled.set()
                raise
            return httpx.Response(200, json={"result": "success", "arguments": {"torrents": []}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    cfg = _make_tr_cfg("https://tr-fail-session.test/transmission/rpc")
    state = _get_transmission_session_state(cfg)
    state.session_id = "sid-warm"
    state.rpc_version = 17
    state.labels_cached_until = 0.0

    with patch(
        "app.services.download_clients.transmission.probe._acquire_download_http_client",
        side_effect=lambda timeout, client_type="transmission": httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    ):
        info = await _probe_transmission(cfg, timeout=1.0)

    assert info.reachable is False
    assert label_cancelled.is_set()


@pytest.mark.asyncio
async def test_transmission_batch_enforces_deadline_across_lock_waits_and_409_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOWNLOAD_BATCH_DEADLINE_SECONDS", "0.12")
    monkeypatch.setenv("DOWNLOAD_CLIENT_TIMEOUT_SECONDS", "2.0")
    monkeypatch.setenv("DOWNLOAD_BATCH_CONCURRENCY", "2")
    reset_settings_cache()

    first_call_started = asyncio.Event()
    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        sid = request.headers.get("X-Transmission-Session-Id")
        if sid is None:
            # First worker holds state.lock during cold handshake past the batch deadline.
            first_call_started.set()
            await asyncio.sleep(0.08)
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-rotated"})
        # Second leg after 409 rotation sleeps past the remaining batch deadline.
        await asyncio.sleep(0.2)
        return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 1}}})

    cfg = _make_tr_cfg("https://tr-deadline.test/transmission/rpc")
    items = [
        _ValidatedItem(index=0, id="i0", title="T0", magnet_uri=MAGNET_1, download_url=None, info_hash=None),
        _ValidatedItem(index=1, id="i1", title="T1", magnet_uri=MAGNET_2, download_url=None, info_hash=None),
    ]

    with patch(
        "app.services.download_clients.transmission.batch._acquire_download_http_client",
        side_effect=lambda timeout, client_type="transmission": httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    ):
        started = time.monotonic()
        results = await _send_batch_transmission(
            cfg,
            items,
            tags=[],
            paused=False,
            save_path=None,
            settings=get_settings(),
        )
        elapsed = time.monotonic() - started

    assert len(results) == 2
    assert all(r.status == "failed" for r in results)
    assert all(r.error == "Batch download deadline exceeded" for r in results)
    assert elapsed < 0.5
    reset_download_client_state()


@pytest.mark.asyncio
async def test_transmission_409_guards_headerless_same_id_and_allows_concurrent_rotation() -> None:
    from app.services.download_clients.schemas import _TransmissionSessionState
    from app.services.download_clients.transmission.rpc import (
        _transmission_rpc_call,
        _transmission_rpc_call_shared,
    )

    cfg = _make_tr_cfg("https://tr-409-guard.test/transmission/rpc")
    payload = {"method": "session-get"}

    # 1. Headerless 409 must not retry with stale session ID.
    headerless_calls: list[str | None] = []

    def headerless_handler(request: httpx.Request) -> httpx.Response:
        headerless_calls.append(request.headers.get("X-Transmission-Session-Id"))
        return httpx.Response(409)

    state = _TransmissionSessionState(session_id="stale-sid")
    async with httpx.AsyncClient(transport=httpx.MockTransport(headerless_handler)) as client:
        resp = await _transmission_rpc_call_shared(client, cfg, payload, state, timeout=2.0)
    assert resp.status_code == 409
    assert headerless_calls == ["stale-sid"]

    # 2. Same-ID 409 must not retry in either shared or direct RPC helper.
    same_id_calls: list[str | None] = []

    def same_id_handler(request: httpx.Request) -> httpx.Response:
        same_id_calls.append(request.headers.get("X-Transmission-Session-Id"))
        return httpx.Response(409, headers={"X-Transmission-Session-Id": "stale-sid"})

    state_same = _TransmissionSessionState(session_id="stale-sid")
    async with httpx.AsyncClient(transport=httpx.MockTransport(same_id_handler)) as client:
        resp_shared = await _transmission_rpc_call_shared(client, cfg, payload, state_same, timeout=2.0)
        resp_direct, sid_after = await _transmission_rpc_call(client, cfg, payload, "stale-sid", timeout=2.0)
    assert resp_shared.status_code == 409
    assert resp_direct.status_code == 409
    assert sid_after == "stale-sid"
    assert same_id_calls == ["stale-sid", "stale-sid"]

    # 3. Concurrent rotation by another coroutine to a different ID still retries once.
    concurrent_calls: list[str | None] = []
    state_concurrent = _TransmissionSessionState(session_id="sid-old")

    def concurrent_handler(request: httpx.Request) -> httpx.Response:
        sid = request.headers.get("X-Transmission-Session-Id")
        concurrent_calls.append(sid)
        if sid == "sid-old":
            # Another coroutine rotates state.session_id while this 409 has no header.
            state_concurrent.session_id = "sid-new"
            return httpx.Response(409)
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(concurrent_handler)) as client:
        resp_ok = await _transmission_rpc_call_shared(client, cfg, payload, state_concurrent, timeout=2.0)
    assert resp_ok.status_code == 200
    assert concurrent_calls == ["sid-old", "sid-new"]
