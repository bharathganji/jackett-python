import httpx
import pytest

from app.services.download_clients.qbittorrent.diagnostics import (
    _normalize_qb_trackers,
    _qb_fetch_torrent_info_best_effort,
    _qb_get_torrent_diagnostics,
    _summarize_qb_swarm,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    DownloadTorrentTrackerItem,
    _ConfiguredClient,
    _QbSessionState,
)
from app.services.download_clients.transmission.diagnostics import (
    _normalize_tr_tracker_stats,
    _resolve_tr_tracker_status,
    _transmission_get_torrent_diagnostics,
)

HASH_A = "a" * 40


def _qb_client_cfg() -> _ConfiguredClient:
    return _ConfiguredClient(
        id="qbittorrent",
        type="qbittorrent",
        name="qBittorrent",
        url="https://qb.test",
        username="admin",
        password="secret",
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=True,
        supports_tags=True,
        supports_paused=True,
        supports_save_path=True,
    )


def _tr_client_cfg() -> _ConfiguredClient:
    return _ConfiguredClient(
        id="transmission",
        type="transmission",
        name="Transmission",
        url="https://tr.test/transmission/rpc",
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


def test_normalize_qb_trackers_handles_invalid_payloads_and_entries() -> None:
    with pytest.raises(DownloadClientUpstreamError, match="Invalid tracker list"):
        _normalize_qb_trackers({"not": "a list"})

    items = _normalize_qb_trackers(
        [
            "not-a-dict",
            {"url": "", "status": 2},
            {"url": "http://tracker.example/announce", "status": True, "tier": True, "msg": "ok"},
            {"url": "udp://tracker2.example:6969", "status": 0, "tier": -1, "num_seeds": 5},
        ]
    )
    assert len(items) == 2
    assert items[0].status == "unknown"
    assert items[0].tier is None
    assert items[1].status == "disabled"
    assert items[1].tier is None
    assert items[1].num_seeds == 5


def test_summarize_qb_swarm_tracker_fallback_and_empty_trackers() -> None:
    assert _summarize_qb_swarm([], None) == (None, None, None, None, None, None)

    trackers = [
        DownloadTorrentTrackerItem(
            url="http://t1.example/announce",
            status="working",
            num_seeds=3,
            num_leeches=2,
            num_peers=5,
        ),
        DownloadTorrentTrackerItem(
            url="http://t2.example/announce",
            status="working",
            num_seeds=10,
            num_leeches=4,
            num_peers=12,
        ),
    ]
    assert _summarize_qb_swarm(trackers, None) == (12, None, None, 10, 4, None)


@pytest.mark.asyncio
async def test_qb_fetch_torrent_info_best_effort_handles_non_200_empty_and_exceptions() -> None:
    cfg = _qb_client_cfg()
    state = _QbSessionState(authenticated=True)
    mode = "non200"

    def handler(_request: httpx.Request) -> httpx.Response:
        if mode == "non200":
            return httpx.Response(500, text="err")
        if mode == "empty":
            return httpx.Response(200, json=[])
        if mode == "bad_type":
            return httpx.Response(200, json={"not": "list"})
        raise httpx.ConnectError("boom")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await _qb_fetch_torrent_info_best_effort(client, cfg, state, HASH_A, 5.0) is None
        mode = "empty"
        assert await _qb_fetch_torrent_info_best_effort(client, cfg, state, HASH_A, 5.0) is None
        mode = "bad_type"
        assert await _qb_fetch_torrent_info_best_effort(client, cfg, state, HASH_A, 5.0) is None
        mode = "raise"
        assert await _qb_fetch_torrent_info_best_effort(client, cfg, state, HASH_A, 5.0) is None


@pytest.mark.asyncio
async def test_qb_get_torrent_diagnostics_auth_failure_and_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _qb_client_cfg()

    def auth_fail_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(403, text="Fails.")
        return httpx.Response(403)

    monkeypatch.setattr(
        "app.services.download_clients.http._create_download_http_client",
        lambda timeout: httpx.AsyncClient(transport=httpx.MockTransport(auth_fail_handler)),
    )
    with pytest.raises(DownloadClientUpstreamError, match="Failed to authenticate"):
        await _qb_get_torrent_diagnostics(cfg, HASH_A, 5.0)

    def tracker_500_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/trackers":
            return httpx.Response(500, text="server error")
        return httpx.Response(200, json=[])

    monkeypatch.setattr(
        "app.services.download_clients.http._create_download_http_client",
        lambda timeout: httpx.AsyncClient(transport=httpx.MockTransport(tracker_500_handler)),
    )
    with pytest.raises(DownloadClientUpstreamError, match="HTTP 500"):
        await _qb_get_torrent_diagnostics(cfg, HASH_A, 5.0)


def test_resolve_tr_tracker_status_all_branches_and_bool_guard() -> None:
    assert _resolve_tr_tracker_status({"lastAnnounceSucceeded": False, "announceState": 1}) == "error"
    assert _resolve_tr_tracker_status({"announceState": 0}) == "not_contacted"
    assert _resolve_tr_tracker_status({"announceState": 2}) == "updating"
    assert _resolve_tr_tracker_status({"announceState": 3}) == "updating"
    assert _resolve_tr_tracker_status({"lastAnnounceSucceeded": True, "announceState": 1}) == "working"
    # Boolean announceState must not match int 0 (False) or 1 (True)
    assert _resolve_tr_tracker_status({"announceState": False}) == "unknown"
    assert _resolve_tr_tracker_status({"announceState": True}) == "unknown"
    assert _resolve_tr_tracker_status({}) == "unknown"


def test_normalize_tr_tracker_stats_handles_malformed_inputs() -> None:
    assert _normalize_tr_tracker_stats("not-a-list") == []
    items = _normalize_tr_tracker_stats(
        [
            "not-a-dict",
            {"announce": ""},
            {
                "announce": "http://tracker.example/announce",
                "tier": 0,
                "lastAnnounceSucceeded": False,
                "lastAnnounceResult": "timeout",
            },
        ]
    )
    assert len(items) == 1
    assert items[0].status == "error"
    assert items[0].message == "timeout"


@pytest.mark.asyncio
async def test_transmission_get_torrent_diagnostics_http_error_and_rejected_rpc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tr_client_cfg()
    mode = "http500"

    def handler(_request: httpx.Request) -> httpx.Response:
        if mode == "http500":
            return httpx.Response(500, text="error")
        return httpx.Response(200, json={"result": "error", "arguments": {}})

    monkeypatch.setattr(
        "app.services.download_clients.http._create_download_http_client",
        lambda timeout: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(DownloadClientUpstreamError, match="HTTP 500"):
        await _transmission_get_torrent_diagnostics(cfg, HASH_A, 5.0)

    mode = "rejected"
    with pytest.raises(DownloadClientUpstreamError, match="rejected torrent-get diagnostics"):
        await _transmission_get_torrent_diagnostics(cfg, HASH_A, 5.0)
