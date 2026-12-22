"""Regression tests for Backend Performance Wave 2 (Transmission grouped torrent-set & qBittorrent hash coalescing)."""

import asyncio
import hashlib
import json
import time
from typing import Any

import httpx
import pytest

from app.config import Settings
from app.services.download_clients.http import (
    _get_or_create_qb_session_state,
    reset_download_client_state,
)
from app.services.download_clients.schemas import DownloadItemRequest, DownloadSendRequest, _ConfiguredClient
from app.services.download_clients.service import send_to_download_client
from app.services.torrent_proxy import TorrentFetchResult, TorrentTimeoutError


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "JACKETT_API_URL": "http://jackett:9117",
        "API_KEY": "test-key",
        "APP_AUTH_TOKEN": "secret-token",
        "DOWNLOAD_BATCH_CONCURRENCY": 5,
        "DOWNLOAD_BATCH_DEADLINE_SECONDS": 30.0,
        "DOWNLOAD_CLIENT_TIMEOUT_SECONDS": 5.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_bencoded_torrent(name: str) -> tuple[bytes, str]:
    info_dict = f"d4:name{len(name)}:{name}12:piece lengthi16384e6:pieces20:{'a' * 20}e".encode("ascii")
    raw = b"d4:info" + info_dict + b"e"
    info_hash = hashlib.sha1(info_dict).hexdigest().lower()
    return raw, info_hash


# ---------------------------------------------------------------------------
# Solution 1: Transmission post-add grouped multi-ID torrent-set flush
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transmission_uniform_limits_batches_single_multi_id_torrent_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    settings = _make_settings(TRANSMISSION_URL="http://transmission:9091")
    add_calls: list[dict[str, Any]] = []
    set_calls: list[dict[str, Any]] = []
    next_id = 100

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal next_id
        if not request.headers.get("X-Transmission-Session-Id"):
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-uniform"})
        body = json.loads(request.content)
        method = body["method"]
        if method == "torrent-add":
            add_calls.append(body)
            assigned_id = next_id
            next_id += 1
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"torrent-added": {"id": assigned_id}}},
            )
        if method == "torrent-set":
            set_calls.append(body)
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    items = [DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{i:040x}") for i in range(20)]
    req = DownloadSendRequest(
        client_id="transmission",
        ratio_limit=2.0,
        download_limit=500_000,
        items=items,
    )
    resp = await send_to_download_client(req, settings=settings)
    await mock_http.aclose()

    assert resp.queued == 20
    assert resp.duplicates == 0
    assert resp.failed == 0
    assert all(r.status == "queued" and r.error is None for r in resp.results)
    assert len(add_calls) == 20
    assert len(set_calls) == 1
    args = set_calls[0]["arguments"]
    assert sorted(args["ids"]) == list(range(100, 120))
    assert args["seedRatioMode"] == 1 and args["seedRatioLimit"] == 2.0
    assert args["downloadLimited"] is True and args["downloadLimit"] == 500


@pytest.mark.asyncio
async def test_transmission_mixed_limits_groups_by_identical_limit_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    settings = _make_settings(TRANSMISSION_URL="http://transmission:9091")
    set_calls: list[dict[str, Any]] = []
    id_by_magnet: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("X-Transmission-Session-Id"):
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-mixed"})
        body = json.loads(request.content)
        if body["method"] == "torrent-add":
            filename = body["arguments"]["filename"]
            assigned_id = len(id_by_magnet) + 1
            id_by_magnet[filename] = assigned_id
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": assigned_id}}})
        if body["method"] == "torrent-set":
            set_calls.append(body["arguments"])
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    req = DownloadSendRequest(
        client_id="transmission",
        items=[
            DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{1:040x}", ratio_limit=1.5),
            DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{2:040x}", ratio_limit=2.5, download_limit=1_000_000),
            DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{3:040x}", ratio_limit=1.5),
            DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{4:040x}"),
            DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{5:040x}", ratio_limit=2.5, download_limit=1_000_000),
        ],
    )
    resp = await send_to_download_client(req, settings=settings)
    await mock_http.aclose()

    assert resp.queued == 5
    assert len(set_calls) == 2
    by_ratio = {call["seedRatioLimit"]: sorted(call["ids"]) for call in set_calls}
    assert by_ratio[1.5] == sorted(
        [id_by_magnet[f"magnet:?xt=urn:btih:{1:040x}"], id_by_magnet[f"magnet:?xt=urn:btih:{3:040x}"]]
    )
    assert by_ratio[2.5] == sorted(
        [id_by_magnet[f"magnet:?xt=urn:btih:{2:040x}"], id_by_magnet[f"magnet:?xt=urn:btih:{5:040x}"]]
    )


@pytest.mark.asyncio
async def test_transmission_multi_id_torrent_set_partial_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    settings = _make_settings(TRANSMISSION_URL="http://transmission:9091")
    set_calls: list[list[int]] = []
    bad_id = 2

    def handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("X-Transmission-Session-Id"):
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-fallback"})
        body = json.loads(request.content)
        if body["method"] == "torrent-add":
            filename = body["arguments"]["filename"]
            idx = int(filename.split(":")[-1], 16)
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": idx}}})
        if body["method"] == "torrent-set":
            ids = body["arguments"]["ids"]
            set_calls.append(ids)
            if len(ids) > 1 or bad_id in ids:
                return httpx.Response(200, json={"result": "invalid argument", "arguments": {}})
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    req = DownloadSendRequest(
        client_id="transmission",
        ratio_limit=2.0,
        items=[DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{i:040x}") for i in (1, 2, 3)],
    )
    resp = await send_to_download_client(req, settings=settings)
    await mock_http.aclose()

    assert resp.queued == 3
    assert resp.results[0].status == "queued" and resp.results[0].error is None
    assert resp.results[1].status == "queued"
    assert resp.results[1].error == "Torrent queued, but Transmission rejected per-torrent limits"
    assert resp.results[2].status == "queued" and resp.results[2].error is None
    # 1 multi-ID call + 3 single-ID fallback calls
    assert len(set_calls) == 4
    assert sorted(set_calls[0]) == [1, 2, 3]


@pytest.mark.asyncio
async def test_transmission_post_add_limit_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    settings = _make_settings(TRANSMISSION_URL="http://transmission:9091")
    set_calls: list[dict[str, Any]] = []

    def edge_handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("X-Transmission-Session-Id"):
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-edge"})
        body = json.loads(request.content)
        if body["method"] == "torrent-add":
            filename = body["arguments"]["filename"]
            if filename.endswith("01"):
                return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {}}})
            if filename.endswith("02"):
                return httpx.Response(200, json={"result": "success", "arguments": {"torrent-duplicate": {"id": 99}}})
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 3}}})
        if body["method"] == "torrent-set":
            set_calls.append(body["arguments"])
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(edge_handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    req = DownloadSendRequest(
        client_id="transmission",
        ratio_limit=1.0,
        items=[
            DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{1:040x}"),
            DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{2:040x}"),
            DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{3:040x}"),
        ],
    )
    resp = await send_to_download_client(req, settings=settings)
    await mock_http.aclose()

    assert resp.results[0].status == "queued"
    assert resp.results[0].error == "Torrent queued, but Transmission did not return an ID to apply per-torrent limits"
    assert resp.results[1].status == "duplicate" and resp.results[1].error is None
    assert resp.results[2].status == "queued" and resp.results[2].error is None
    assert len(set_calls) == 1
    assert set_calls[0]["ids"] == [3]

    # Transport error during add phase sets abort_event -> flush attaches warning without sending torrent-set
    reset_download_client_state()
    abort_set_calls: list[dict[str, Any]] = []
    add_seen = 0

    def abort_handler(request: httpx.Request) -> httpx.Response:
        nonlocal add_seen
        if not request.headers.get("X-Transmission-Session-Id"):
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-abort"})
        body = json.loads(request.content)
        if body["method"] == "torrent-add":
            add_seen += 1
            if add_seen == 1:
                return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 10}}})
            raise httpx.ConnectError("connection reset")
        if body["method"] == "torrent-set":
            abort_set_calls.append(body)
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    abort_http = httpx.AsyncClient(transport=httpx.MockTransport(abort_handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: abort_http)

    req_abort = DownloadSendRequest(
        client_id="transmission",
        ratio_limit=1.0,
        items=[
            DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{1:040x}"),
            DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{2:040x}"),
        ],
    )
    resp_abort = await send_to_download_client(
        req_abort, settings=_make_settings(TRANSMISSION_URL="http://transmission:9091", DOWNLOAD_BATCH_CONCURRENCY=1)
    )
    await abort_http.aclose()

    assert abort_set_calls == []
    assert resp_abort.results[0].status == "queued"
    assert resp_abort.results[0].error == "Torrent queued, but applying per-torrent limits failed"
    assert resp_abort.results[1].status == "failed"

    # Expired batch deadline before flush -> attaches timeout warning without per-item fallback
    reset_download_client_state()
    deadline_set_calls: list[dict[str, Any]] = []
    now = 1000.0

    monkeypatch.setattr("app.services.download_clients.transmission.batch.time.monotonic", lambda: now)
    monkeypatch.setattr("app.services.download_clients.http.time.monotonic", lambda: now)

    def deadline_add_handler(request: httpx.Request) -> httpx.Response:
        nonlocal now
        if not request.headers.get("X-Transmission-Session-Id"):
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-deadline"})
        body = json.loads(request.content)
        if body["method"] == "torrent-add":
            # Expire deadline right as torrent-add completes
            now += 60.0
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 55}}})
        if body["method"] == "torrent-set":
            deadline_set_calls.append(body)
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    deadline_http = httpx.AsyncClient(transport=httpx.MockTransport(deadline_add_handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: deadline_http)

    req_deadline = DownloadSendRequest(
        client_id="transmission",
        ratio_limit=1.0,
        items=[DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{1:040x}")],
    )
    resp_deadline = await send_to_download_client(
        req_deadline,
        settings=_make_settings(
            TRANSMISSION_URL="http://transmission:9091",
            DOWNLOAD_BATCH_DEADLINE_SECONDS=30.0,
        ),
    )
    await deadline_http.aclose()

    assert deadline_set_calls == []
    assert resp_deadline.results[0].status == "queued"
    assert resp_deadline.results[0].error == "Torrent queued, but applying per-torrent limits timed out"


# ---------------------------------------------------------------------------
# Solution 3: qBittorrent warm sync fast-path & micro-batch hash coalescer
# ---------------------------------------------------------------------------


def _qb_cfg() -> _ConfiguredClient:
    return _ConfiguredClient(
        id="qbittorrent",
        type="qbittorrent",
        name="qBittorrent",
        url="http://qbittorrent:8080",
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


@pytest.mark.asyncio
async def test_qb_warm_sync_fast_path_skips_torrents_info_and_marks_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    settings = _make_settings(
        QBITTORRENT_URL="http://qbittorrent:8080",
        QBITTORRENT_USERNAME="admin",
        QBITTORRENT_PASSWORD="secret",
    )
    torrents_by_url: dict[str, tuple[bytes, str]] = {}
    for i in range(20):
        url = f"http://jackett:9117/dl/{i}.torrent"
        torrents_by_url[url] = _make_bencoded_torrent(f"warm-{i}")

    duplicate_hashes = {torrents_by_url[f"http://jackett:9117/dl/{i}.torrent"][1] for i in (2, 7, 15)}

    state, _ = _get_or_create_qb_session_state(_qb_cfg())
    state.authenticated = True
    state.generation = 1
    state.sync_initialized = True
    state.sync_auth_generation = 1
    state.sync_updated_at = time.monotonic()
    state.sync_raw_torrents = {h: {"hash": h, "name": "existing"} for h in duplicate_hashes}

    async def fake_fetch(url: str, **_kwargs: Any) -> TorrentFetchResult:
        raw, _ = torrents_by_url[url]
        return TorrentFetchResult(torrent_bytes=raw, magnet_uri=None)

    monkeypatch.setattr("app.services.download_clients.qbittorrent.payload.fetch_jackett_torrent", fake_fetch)

    info_calls: list[str] = []
    add_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal add_calls
        if request.url.path == "/api/v2/torrents/info":
            info_calls.append(request.url.params.get("hashes", ""))
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/add":
            add_calls += 1
            return httpx.Response(200, text="Ok.")
        return httpx.Response(200, text="Ok.")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    req = DownloadSendRequest(
        client_id="qbittorrent",
        items=[DownloadItemRequest(download_url=f"http://jackett:9117/dl/{i}.torrent") for i in range(20)],
    )
    resp = await send_to_download_client(req, settings=settings)
    await mock_http.aclose()

    assert info_calls == []
    assert resp.duplicates == 3
    assert resp.queued == 17
    assert add_calls == 17


@pytest.mark.asyncio
async def test_qb_stale_sync_or_generation_mismatch_falls_back_to_chunked_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for case in ("stale_age", "generation_mismatch"):
        reset_download_client_state()
        settings = _make_settings(
            QBITTORRENT_URL="http://qbittorrent:8080",
            QBITTORRENT_USERNAME="admin",
            QBITTORRENT_PASSWORD="secret",
        )
        torrents_by_url: dict[str, tuple[bytes, str]] = {}
        for i in range(10):
            url = f"http://jackett:9117/dl/{i}.torrent"
            torrents_by_url[url] = _make_bencoded_torrent(f"{case}-{i}")

        stale_hash = torrents_by_url["http://jackett:9117/dl/0.torrent"][1]
        state, _ = _get_or_create_qb_session_state(_qb_cfg())
        state.authenticated = True
        state.generation = 2
        state.sync_initialized = True
        state.sync_raw_torrents = {stale_hash: {"hash": stale_hash}}
        if case == "stale_age":
            state.sync_auth_generation = 2
            state.sync_updated_at = time.monotonic() - 10.0
        else:
            state.sync_auth_generation = 1
            state.sync_updated_at = time.monotonic()

        async def fake_fetch(url: str, **_kwargs: Any) -> TorrentFetchResult:
            raw, _ = torrents_by_url[url]
            return TorrentFetchResult(torrent_bytes=raw, magnet_uri=None)

        monkeypatch.setattr("app.services.download_clients.qbittorrent.payload.fetch_jackett_torrent", fake_fetch)

        info_calls: list[list[str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v2/torrents/info":
                hashes = request.url.params.get("hashes", "").split("|")
                info_calls.append(hashes)
                return httpx.Response(200, json=[])
            return httpx.Response(200, text="Ok.")

        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

        req = DownloadSendRequest(
            client_id="qbittorrent",
            items=[DownloadItemRequest(download_url=f"http://jackett:9117/dl/{i}.torrent") for i in range(10)],
        )
        resp = await send_to_download_client(req, settings=settings)
        await mock_http.aclose()

        assert len(info_calls) == 1
        assert len(info_calls[0]) == 10
        assert resp.queued == 10
        assert resp.duplicates == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("count", "max_info_calls"), [(25, 1), (50, 2)])
async def test_qb_cold_coalescing_batches_pipelined_hash_checks(
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    max_info_calls: int,
) -> None:
    reset_download_client_state()
    settings = _make_settings(
        QBITTORRENT_URL="http://qbittorrent:8080",
        QBITTORRENT_USERNAME="admin",
        QBITTORRENT_PASSWORD="secret",
    )
    torrents_by_url: dict[str, tuple[bytes, str]] = {}
    for i in range(count):
        url = f"http://jackett:9117/dl/{i}.torrent"
        torrents_by_url[url] = _make_bencoded_torrent(f"cold-{count}-{i}")

    async def fake_fetch(url: str, **_kwargs: Any) -> TorrentFetchResult:
        raw, _ = torrents_by_url[url]
        return TorrentFetchResult(torrent_bytes=raw, magnet_uri=None)

    monkeypatch.setattr("app.services.download_clients.qbittorrent.payload.fetch_jackett_torrent", fake_fetch)

    info_calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/info":
            hashes = [h for h in request.url.params.get("hashes", "").split("|") if h]
            info_calls.append(hashes)
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/add":
            return httpx.Response(200, text="Ok.")
        return httpx.Response(200, text="Ok.")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    req = DownloadSendRequest(
        client_id="qbittorrent",
        items=[DownloadItemRequest(download_url=f"http://jackett:9117/dl/{i}.torrent") for i in range(count)],
    )
    resp = await send_to_download_client(req, settings=settings)
    await mock_http.aclose()

    assert resp.queued == count
    assert 1 <= len(info_calls) <= max_info_calls
    assert all(len(chunk) <= 25 for chunk in info_calls)
    assert sum(len(chunk) for chunk in info_calls) == count


@pytest.mark.asyncio
async def test_qb_single_item_flushes_immediately_and_slow_fetch_does_not_block_fast_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    settings = _make_settings(
        QBITTORRENT_URL="http://qbittorrent:8080",
        QBITTORRENT_USERNAME="admin",
        QBITTORRENT_PASSWORD="secret",
    )
    raw_0, _ = _make_bencoded_torrent("single-0")
    raw_1, _ = _make_bencoded_torrent("slow-1")

    # 1. Single-item batch flushes immediately without waiting for the 15ms coalescing timer
    monkeypatch.setattr(
        "app.services.download_clients.qbittorrent.hash_coalescer._QB_HASH_COALESCE_WINDOW_SECONDS", 2.0
    )

    async def fast_fetch(_url: str, **_kwargs: Any) -> TorrentFetchResult:
        return TorrentFetchResult(torrent_bytes=raw_0, magnet_uri=None)

    monkeypatch.setattr("app.services.download_clients.qbittorrent.payload.fetch_jackett_torrent", fast_fetch)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        return httpx.Response(200, text="Ok.")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    started = time.monotonic()
    resp_single = await send_to_download_client(
        DownloadSendRequest(
            client_id="qbittorrent", items=[DownloadItemRequest(download_url="http://jackett:9117/dl/0.torrent")]
        ),
        settings=settings,
    )
    elapsed = time.monotonic() - started
    await mock_http.aclose()

    assert resp_single.queued == 1
    assert elapsed < 0.5  # Proves the 2.0s coalescing window was bypassed immediately

    # 2. Fast item submits without waiting for a stalled fetch worker
    reset_download_client_state()
    monkeypatch.setattr(
        "app.services.download_clients.qbittorrent.hash_coalescer._QB_HASH_COALESCE_WINDOW_SECONDS", 0.015
    )
    fast_submitted = asyncio.Event()
    release_slow = asyncio.Event()

    async def mixed_fetch(url: str, **_kwargs: Any) -> TorrentFetchResult:
        if url.endswith("/slow.torrent"):
            await release_slow.wait()
            return TorrentFetchResult(torrent_bytes=raw_1, magnet_uri=None)
        return TorrentFetchResult(torrent_bytes=raw_0, magnet_uri=None)

    monkeypatch.setattr("app.services.download_clients.qbittorrent.payload.fetch_jackett_torrent", mixed_fetch)

    def mixed_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/add":
            fast_submitted.set()
            return httpx.Response(200, text="Ok.")
        return httpx.Response(200, text="Ok.")

    mixed_http = httpx.AsyncClient(transport=httpx.MockTransport(mixed_handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mixed_http)

    batch_task = asyncio.create_task(
        send_to_download_client(
            DownloadSendRequest(
                client_id="qbittorrent",
                items=[
                    DownloadItemRequest(download_url="http://jackett:9117/dl/fast.torrent"),
                    DownloadItemRequest(download_url="http://jackett:9117/dl/slow.torrent"),
                ],
            ),
            settings=settings,
        )
    )
    # Fast item should submit promptly while slow item is still blocked
    await asyncio.wait_for(fast_submitted.wait(), timeout=0.5)
    release_slow.set()
    resp_mixed = await batch_task
    await mixed_http.aclose()

    assert resp_mixed.queued == 2


@pytest.mark.asyncio
async def test_qb_coalescer_handles_fetch_error_without_hanging_siblings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    settings = _make_settings(
        QBITTORRENT_URL="http://qbittorrent:8080",
        QBITTORRENT_USERNAME="admin",
        QBITTORRENT_PASSWORD="secret",
    )
    monkeypatch.setattr(
        "app.services.download_clients.qbittorrent.hash_coalescer._QB_HASH_COALESCE_WINDOW_SECONDS", 2.0
    )
    raw_ok, _ = _make_bencoded_torrent("ok-item")

    async def failing_fetch(url: str, **_kwargs: Any) -> TorrentFetchResult:
        if url.endswith("/fail.torrent"):
            raise TorrentTimeoutError("Jackett timed out")
        return TorrentFetchResult(torrent_bytes=raw_ok, magnet_uri=None)

    monkeypatch.setattr("app.services.download_clients.qbittorrent.payload.fetch_jackett_torrent", failing_fetch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        return httpx.Response(200, text="Ok.")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    started = time.monotonic()
    resp = await send_to_download_client(
        DownloadSendRequest(
            client_id="qbittorrent",
            items=[
                DownloadItemRequest(download_url="http://jackett:9117/dl/ok.torrent"),
                DownloadItemRequest(download_url="http://jackett:9117/dl/fail.torrent"),
            ],
        ),
        settings=settings,
    )
    elapsed = time.monotonic() - started
    await mock_http.aclose()

    assert resp.queued == 1
    assert resp.failed == 1
    assert elapsed < 0.5  # Failing worker decremented active_fetchers cleanly so sibling flushed immediately
