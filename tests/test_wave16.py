import asyncio
import gzip
import json
from collections.abc import MutableMapping
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.api.middleware import SelectiveGZipMiddleware
from app.config import Settings, reset_settings_cache
from app.services.download_clients import reset_download_client_state
from app.services.download_clients.http import (
    _get_or_create_qb_session_state,
    _get_transmission_session_state,
)
from app.services.download_clients.qbittorrent.actions import _qb_update_metadata
from app.services.download_clients.qbittorrent.batch import _send_batch_qbittorrent
from app.services.download_clients.qbittorrent.telemetry import _list_qb_torrents_with_telemetry
from app.services.download_clients.schemas import _ConfiguredClient, _ValidatedItem
from app.services.download_clients.transmission.actions import (
    _transmission_set_speed_limit,
    _transmission_update_metadata,
)
from app.services.download_clients.transmission.batch import _send_batch_transmission
from app.services.download_clients.transmission.telemetry import (
    _list_transmission_torrents_json,
    _list_transmission_torrents_with_telemetry,
)
from app.services.download_helpers import (
    normalize_qb_torrent,
    normalize_transmission_torrent,
    sanitize_tracker_url,
)

AUTH_TOKEN = "test-app-auth-token"
AUTH_HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"}
HASH_A = "0123456789abcdef0123456789abcdef01234567"
HASH_B = "fedcba9876543210fedcba9876543210fedcba98"
HASH_C = "1111111111111111111111111111111111111111"
HASH_D = "2222222222222222222222222222222222222222"


def _make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "JACKETT_API_URL": "https://jackett.test",
        "API_KEY": "test-key",
        "APP_AUTH_TOKEN": AUTH_TOKEN,
    }
    base.update(overrides)
    return Settings(**base)


def _qb_cfg() -> _ConfiguredClient:
    return _ConfiguredClient(
        id="qbittorrent",
        type="qbittorrent",
        name="qBittorrent",
        url="http://qbittorrent:8080",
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


def _tr_cfg() -> _ConfiguredClient:
    return _ConfiguredClient(
        id="transmission",
        type="transmission",
        name="Transmission",
        url="http://transmission:9091",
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


def _mock_async_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------------------
# Item 1: Transmission delta sync, singleflight, TTL session-get & cached JSON
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transmission_delta_sync_ttl_and_cached_json(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    cfg = _tr_cfg()
    calls: list[dict[str, Any]] = []
    poll_step = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_step
        body = json.loads(request.content)
        calls.append(body)
        if not request.headers.get("X-Transmission-Session-Id"):
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-1"})
        method = body["method"]
        if method == "session-stats":
            return httpx.Response(
                200, json={"result": "success", "arguments": {"downloadSpeed": 100, "uploadSpeed": 50}}
            )
        if method == "session-get":
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {"alt-speed-enabled": False, "download-dir-free-space": 500_000},
                },
            )
        if method == "session-set":
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        if method == "torrent-get":
            poll_step += 1
            if poll_step == 1:
                assert "ids" not in body["arguments"]
                return httpx.Response(
                    200,
                    json={
                        "result": "success",
                        "arguments": {
                            "torrents": [
                                {"id": 1, "hashString": HASH_A, "name": "Alpha", "status": 4, "percentDone": 0.2},
                                {"id": 2, "hashString": HASH_B, "name": "Beta", "status": 4, "percentDone": 0.5},
                            ]
                        },
                    },
                )
            if poll_step == 2:
                assert body["arguments"]["ids"] == "recently-active"
                return httpx.Response(
                    200,
                    json={
                        "result": "success",
                        "arguments": {
                            "torrents": [
                                {"id": 1, "hashString": HASH_A, "name": "Alpha", "status": 6, "percentDone": 1.0}
                            ],
                            "removed": [2],
                        },
                    },
                )
            assert body["arguments"]["ids"] == "recently-active"
            return httpx.Response(200, json={"result": "success", "arguments": {"torrents": [], "removed": []}})
        return httpx.Response(404)

    mock_http = _mock_async_client(handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    # Poll 1: full snapshot + session-get
    raw1 = await _list_transmission_torrents_json(cfg, timeout=5.0)
    data1 = json.loads(raw1)
    assert len(data1["torrents"]) == 2
    assert data1["free_space_bytes"] == 500_000
    assert len([c for c in calls if c["method"] == "session-get"]) == 1

    # Poll 2: delta sync updates HASH_A and removes HASH_B; session-get skipped due to TTL
    raw2 = await _list_transmission_torrents_json(cfg, timeout=5.0)
    data2 = json.loads(raw2)
    assert len(data2["torrents"]) == 1
    assert data2["torrents"][0]["info_hash"] == HASH_A
    assert data2["torrents"][0]["progress"] == 1.0
    assert len([c for c in calls if c["method"] == "session-get"]) == 1

    # Poll 3: empty delta reuses exact cached JSON bytes
    raw3 = await _list_transmission_torrents_json(cfg, timeout=5.0)
    assert raw3 is raw2

    # Speed limit mutation invalidates session-get TTL
    assert await _transmission_set_speed_limit(cfg, True, timeout=5.0) is True
    await _list_transmission_torrents_with_telemetry(cfg, timeout=5.0)
    assert len([c for c in calls if c["method"] == "session-get"]) == 2


@pytest.mark.asyncio
async def test_transmission_singleflight_and_409_delta_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    cfg = _tr_cfg()
    torrent_get_count = 0
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal torrent_get_count
        body = json.loads(request.content)
        sid = request.headers.get("X-Transmission-Session-Id")
        if body["method"] == "torrent-get":
            torrent_get_count += 1
            if torrent_get_count == 1:
                entered.set()
                await gate.wait()
                return httpx.Response(
                    200,
                    json={
                        "result": "success",
                        "arguments": {"torrents": [{"id": 10, "hashString": HASH_A, "name": "One", "status": 4}]},
                    },
                )
            # Simulate 409 session rotation on delta poll -> must fall back to full snapshot
            if body["arguments"].get("ids") == "recently-active" and sid == "sid-init":
                return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-rotated"})
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {"torrents": [{"id": 10, "hashString": HASH_A, "name": "Rotated", "status": 6}]},
                },
            )
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    state = _get_transmission_session_state(cfg)
    state.session_id = "sid-init"
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    t1 = asyncio.create_task(_list_transmission_torrents_json(cfg, timeout=5.0))
    await entered.wait()
    t2 = asyncio.create_task(_list_transmission_torrents_json(cfg, timeout=5.0))
    t3 = asyncio.create_task(_list_transmission_torrents_json(cfg, timeout=5.0))
    await asyncio.sleep(0)
    # Cancelling one waiter must not cancel siblings
    t2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t2
    gate.set()
    r1, r3 = await asyncio.gather(t1, t3)
    assert torrent_get_count == 1
    assert r1 == r3

    # Next poll triggers 409 rotation on delta -> automatically falls back to full snapshot
    torrents, _ = await _list_transmission_torrents_with_telemetry(cfg, timeout=5.0)
    assert torrents[0]["name"] == "Rotated"


# ---------------------------------------------------------------------------
# Item 2: Transmission label batching & concurrent RPCs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transmission_label_batching_and_concurrent_rpcs(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    cfg = _tr_cfg()
    in_flight = 0
    max_in_flight = 0
    write_calls: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        body = json.loads(request.content)
        method = body["method"]
        if method == "session-get":
            return httpx.Response(200, json={"result": "success", "arguments": {"rpc-version": 17}})
        if method == "torrent-get":
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {
                        "torrents": [
                            {"hashString": HASH_A, "labels": ["keep"]},
                            {"hashString": HASH_B, "labels": ["keep"]},
                            {"hashString": HASH_C, "labels": ["other"]},
                            {"hashString": HASH_D, "labels": ["other"]},
                        ]
                    },
                },
            )
        if method in ("torrent-set", "torrent-set-location"):
            write_calls.append(body)
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.03)
            in_flight -= 1
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(404)

    state = _get_transmission_session_state(cfg)
    state.session_id = "sid-1"
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    await _transmission_update_metadata(
        cfg,
        [HASH_A, HASH_B, HASH_C, HASH_D],
        add_tags=["new"],
        remove_tags=None,
        save_path="/downloads/movies",
        timeout=5.0,
        concurrency=4,
    )

    set_calls = [c for c in write_calls if c["method"] == "torrent-set"]
    loc_calls = [c for c in write_calls if c["method"] == "torrent-set-location"]
    # 4 hashes collapsed into 2 grouped label sets!
    assert len(set_calls) == 2
    assert len(loc_calls) == 1
    assert max_in_flight >= 2


# ---------------------------------------------------------------------------
# Item 3: Offload torrent file decoding, normalization, and JSON encoding
# ---------------------------------------------------------------------------


def test_torrent_files_offload_threshold_and_monkeypatch_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = _make_settings(QBITTORRENT_URL="http://qbittorrent:8080")
    to_thread_calls = 0
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(func, *args, **kwargs)

    small_files = [{"index": 0, "name": "a.mkv", "size": 100, "progress": 1.0, "priority": 1}]
    large_files = [
        {"index": i, "name": f"folder/video_{i:04d}_{'x' * 60}.mkv", "size": 1000, "progress": 0.5, "priority": 1}
        for i in range(600)
    ]
    current_payload: list[dict[str, Any]] = small_files

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/files":
            return httpx.Response(200, json=current_payload)
        return httpx.Response(404)

    mock_http = _mock_async_client(handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)
    monkeypatch.setattr("app.services.download_clients.qbittorrent.files.asyncio.to_thread", spy_to_thread)

    no_gzip_headers = {**AUTH_HEADERS, "Accept-Encoding": "identity"}
    with TestClient(create_app(settings=settings)) as client:
        r_small = client.get("/downloads/torrents/files", params={"hash": HASH_A}, headers=no_gzip_headers)
        assert r_small.status_code == 200
        assert r_small.json()["files"][0]["path"] == "a.mkv"
        assert to_thread_calls == 0

        current_payload = large_files
        r_large = client.get("/downloads/torrents/files", params={"hash": HASH_A}, headers=no_gzip_headers)
        assert r_large.status_code == 200
        assert len(r_large.json()["files"]) == 600
        assert to_thread_calls == 1

    # Monkeypatch fallback on app.api.downloads.list_download_torrent_files
    async def fake_list_files(*_a: Any, **_kw: Any) -> Any:
        from app.services.download_clients.schemas import DownloadTorrentFileItem, DownloadTorrentFilesResponse

        return DownloadTorrentFilesResponse(
            client_id="qbittorrent",
            info_hash=HASH_A,
            files=[DownloadTorrentFileItem(index=0, path="patched.mkv", size=42, progress=1.0, priority=1)],
        )

    monkeypatch.setattr("app.api.downloads.list_download_torrent_files", fake_list_files)
    with TestClient(create_app(settings=settings)) as client:
        r_patched = client.get("/downloads/torrents/files", params={"hash": HASH_A}, headers=AUTH_HEADERS)
        assert r_patched.status_code == 200
        assert r_patched.json()["files"][0]["path"] == "patched.mkv"


# ---------------------------------------------------------------------------
# Item 4: Concurrent qBittorrent metadata POSTs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_metadata_concurrent_overlap_and_overlapping_tags_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    cfg = _qb_cfg()
    in_flight = 0
    max_in_flight = 0
    order: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        order.append(request.url.path)
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.03)
        in_flight -= 1
        return httpx.Response(200, text="")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    # Disjoint tags + category + save_path + limits -> overlap concurrently, setCategory before setLocation
    await _qb_update_metadata(
        cfg,
        [HASH_A],
        category="movies",
        add_tags=["hd"],
        remove_tags=["old"],
        save_path="/downloads/movies",
        ratio_limit=2.0,
        seeding_time_limit=120,
        download_limit=500_000,
        upload_limit=100_000,
        timeout=5.0,
    )
    assert max_in_flight >= 3
    assert order.index("/api/v2/torrents/setCategory") < order.index("/api/v2/torrents/setLocation")

    # Overlapping tags -> addTags strictly before removeTags
    order.clear()
    await _qb_update_metadata(
        cfg,
        [HASH_A],
        category=None,
        add_tags=["shared"],
        remove_tags=["shared"],
        save_path=None,
        timeout=5.0,
    )
    assert order == ["/api/v2/torrents/addTags", "/api/v2/torrents/removeTags"]


# ---------------------------------------------------------------------------
# Item 5: Pipeline fetch-to-submit, split semaphores, and batched resumes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_batched_resumes_and_transmission_split_semaphores(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = _make_settings(DOWNLOAD_BATCH_CONCURRENCY=1)

    # 1. qBittorrent batched resumes for 2 items with unwanted_file_indices and paused=False
    resume_calls: list[dict[str, list[str]]] = []

    def qb_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/add":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/filePrio":
            return httpx.Response(200, text="")
        if request.url.path in ("/api/v2/torrents/resume", "/api/v2/torrents/start"):
            resume_calls.append(parse_qs(request.content.decode("utf-8")))
            return httpx.Response(200, text="")
        return httpx.Response(404)

    mock_qb = _mock_async_client(qb_handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_qb)

    qb_items = [
        _ValidatedItem(
            index=0,
            id="i0",
            title="Item 0",
            info_hash=HASH_A,
            magnet_uri=f"magnet:?xt=urn:btih:{HASH_A}",
            download_url=None,
            unwanted_file_indices=(0,),
        ),
        _ValidatedItem(
            index=1,
            id="i1",
            title="Item 1",
            info_hash=HASH_B,
            magnet_uri=f"magnet:?xt=urn:btih:{HASH_B}",
            download_url=None,
            unwanted_file_indices=(1,),
        ),
    ]
    qb_res = await _send_batch_qbittorrent(_qb_cfg(), qb_items, None, [], False, None, settings)
    assert [r.status for r in qb_res] == ["queued", "queued"]
    # Both hashes resumed in a single batched call!
    assert len(resume_calls) == 1
    assert set(resume_calls[0]["hashes"][0].split("|")) == {HASH_A, HASH_B}

    # 2. Transmission split semaphores: magnet submits while slow Jackett fetch holds fetch_semaphore
    fetch_started = asyncio.Event()
    release_fetch = asyncio.Event()
    magnet_submitted = asyncio.Event()

    async def slow_fetch(*_a: Any, **_kw: Any) -> Any:
        from types import SimpleNamespace

        fetch_started.set()
        await release_fetch.wait()
        return SimpleNamespace(torrent_bytes=b"d4:infod4:name4:testee", magnet_uri=None, filename="test.torrent")

    def tr_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["method"] == "torrent-add":
            if "filename" in body["arguments"]:
                magnet_submitted.set()
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 1}}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    tr_cfg = _tr_cfg()
    _get_transmission_session_state(tr_cfg).session_id = "sid-1"
    mock_tr = _mock_async_client(tr_handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_tr)
    monkeypatch.setattr("app.services.download_clients.transmission.batch.fetch_jackett_torrent", slow_fetch)

    tr_items = [
        _ValidatedItem(
            index=0,
            id="t0",
            title="Slow Torrent",
            info_hash=None,
            magnet_uri=None,
            download_url="https://jackett.test/dl/1",
        ),
        _ValidatedItem(
            index=1,
            id="t1",
            title="Fast Magnet",
            info_hash=HASH_A,
            magnet_uri=f"magnet:?xt=urn:btih:{HASH_A}",
            download_url=None,
        ),
    ]
    task = asyncio.create_task(_send_batch_transmission(tr_cfg, tr_items, [], False, None, settings))
    await asyncio.wait_for(fetch_started.wait(), timeout=2.0)
    # Magnet must submit even though fetch_semaphore (concurrency=1) is held by slow_fetch!
    await asyncio.wait_for(magnet_submitted.wait(), timeout=2.0)
    release_fetch.set()
    tr_res = await task
    assert [r.status for r in tr_res] == ["queued", "queued"]


# ---------------------------------------------------------------------------
# Item 6: Selective ASGI GZip middleware
# ---------------------------------------------------------------------------


def test_selective_gzip_middleware_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_settings_cache()
    settings = _make_settings(GZIP_ENABLED=True, GZIP_MIN_BYTES=100, GZIP_COMPRESS_LEVEL=5)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        # /health is small -> uncompressed
        r_health = client.get("/health", headers={"Accept-Encoding": "gzip"})
        assert r_health.status_code == 200
        assert "content-encoding" not in r_health.headers

        # /openapi.json is large JSON -> compressed with Vary: Accept-Encoding
        r_spec = client.get("/openapi.json", headers={"Accept-Encoding": "gzip"})
        assert r_spec.status_code == 200
        assert r_spec.headers.get("content-encoding") == "gzip"
        assert "accept-encoding" in r_spec.headers.get("vary", "").lower()

        # Accept-Encoding: gzip;q=0 -> uncompressed, still sets Vary: Accept-Encoding
        r_q0 = client.get("/openapi.json", headers={"Accept-Encoding": "gzip;q=0"})
        assert r_q0.status_code == 200
        assert "content-encoding" not in r_q0.headers
        assert "accept-encoding" in r_q0.headers.get("vary", "").lower()


@pytest.mark.asyncio
async def test_selective_gzip_middleware_bypass_and_thread_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    offload_count = 0
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal offload_count
        offload_count += 1
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr("app.api.middleware.asyncio.to_thread", spy_to_thread)

    async def make_call(
        content_type: bytes, body: bytes, extra_headers: list[tuple[bytes, bytes]] | None = None
    ) -> tuple[dict[str, str], bytes]:
        async def inner(scope: Any, receive: Any, send: Any) -> None:
            headers = [(b"content-type", content_type)] + (extra_headers or [])
            await send({"type": "http.response.start", "status": 200, "headers": headers})
            await send({"type": "http.response.body", "body": body, "more_body": False})

        mw = SelectiveGZipMiddleware(inner, minimum_size=100, compresslevel=5)
        sent: list[MutableMapping[str, Any]] = []

        async def capture(msg: MutableMapping[str, Any]) -> None:
            sent.append(msg)

        async def noop_receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {"type": "http", "method": "GET", "headers": [(b"accept-encoding", b"gzip")]}
        await mw(scope, noop_receive, capture)
        resp_headers = {k.decode().lower(): v.decode() for k, v in sent[0]["headers"]}
        resp_body = b"".join(m.get("body", b"") for m in sent[1:])
        return resp_headers, resp_body

    # Bypass SSE & torrent files & no-transform
    h_sse, _ = await make_call(b"text/event-stream", b"data: " + b"a" * 500)
    assert "content-encoding" not in h_sse

    h_tor, _ = await make_call(b"application/x-bittorrent", b"x" * 500)
    assert "content-encoding" not in h_tor

    h_nt, _ = await make_call(
        b"application/json", b'{"a":"' + b"x" * 500 + b'"}', [(b"cache-control", b"no-transform")]
    )
    assert "content-encoding" not in h_nt

    # Preserve Vary: Origin without duplicating
    big_json = json.dumps({"payload": "x" * 70_000}).encode("utf-8")
    h_big, b_big = await make_call(b"application/json", big_json, [(b"vary", b"Origin")])
    assert h_big["content-encoding"] == "gzip"
    assert h_big["vary"] == "Origin, Accept-Encoding"
    assert int(h_big["content-length"]) == len(b_big)
    assert gzip.decompress(b_big) == big_json
    assert offload_count == 1


# ---------------------------------------------------------------------------
# Item 7 & 10: Sequential/first-last controls + Per-torrent limits
# ---------------------------------------------------------------------------


def test_streaming_controls_and_per_torrent_limits_qb_and_transmission(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = _make_settings(
        QBITTORRENT_URL="http://qbittorrent:8080",
        TRANSMISSION_URL="http://transmission:9091",
    )
    qb_recorded: list[tuple[str, dict[str, list[str]]]] = []
    tr_recorded: list[dict[str, Any]] = []
    fail_tr_limit_set = False

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "qbittorrent":
            qb_recorded.append((request.url.path, parse_qs(request.content.decode("utf-8"))))
            if request.url.path == "/api/v2/torrents/info":
                return httpx.Response(200, json=[])
            return httpx.Response(200, text="Ok.")
        if request.url.host == "transmission":
            body = json.loads(request.content)
            tr_recorded.append(body)
            if not request.headers.get("X-Transmission-Session-Id"):
                return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-1"})
            if body["method"] == "torrent-add":
                return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 42}}})
            if body["method"] == "torrent-set" and fail_tr_limit_set:
                return httpx.Response(200, json={"result": "error", "arguments": {}})
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(404)

    mock_http = _mock_async_client(handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with TestClient(create_app(settings=settings)) as client:
        # Validation bounds -> 422
        bad = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "ratio_limit": -3,
                "items": [{"magnet_uri": f"magnet:?xt=urn:btih:{HASH_A}"}],
            },
        )
        assert bad.status_code == 422

        # qBittorrent send with streaming controls + per-torrent limits
        r_qb = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "sequential_download": True,
                "first_last_piece_prio": True,
                "ratio_limit": 2.5,
                "seeding_time_limit": 60,
                "download_limit": 1_000_000,
                "upload_limit": 250_000,
                "items": [{"magnet_uri": f"magnet:?xt=urn:btih:{HASH_A}"}],
            },
        )
        assert r_qb.status_code == 200
        add_form = [form for path, form in qb_recorded if path == "/api/v2/torrents/add"][-1]
        assert add_form["sequentialDownload"] == ["true"]
        assert add_form["firstLastPiecePrio"] == ["true"]
        assert add_form["ratioLimit"] == ["2.5"]
        assert add_form["seedingTimeLimit"] == ["60"]
        assert add_form["dlLimit"] == ["1000000"]
        assert add_form["upLimit"] == ["250000"]

        # toggle_first_last_prio: 200 on qBittorrent, 400 on Transmission
        r_act_qb = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"client_id": "qbittorrent", "action": "toggle_first_last_prio", "hashes": [HASH_A]},
        )
        assert r_act_qb.status_code == 200
        assert any(path == "/api/v2/torrents/toggleFirstLastPiecePrio" for path, _ in qb_recorded)

        r_act_tr = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"client_id": "transmission", "action": "toggle_first_last_prio", "hashes": [HASH_A]},
        )
        assert r_act_tr.status_code == 400

        # Transmission send with limits -> post-add torrent-set with KB/s conversion
        r_tr = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "transmission",
                "ratio_limit": 1.5,
                "seeding_time_limit": 90,
                "download_limit": 2_000_000,
                "upload_limit": -1,
                "items": [{"magnet_uri": f"magnet:?xt=urn:btih:{HASH_A}"}],
            },
        )
        assert r_tr.status_code == 200
        assert r_tr.json()["results"][0]["status"] == "queued"
        assert r_tr.json()["results"][0]["error"] is None
        set_args = [c["arguments"] for c in tr_recorded if c["method"] == "torrent-set"][-1]
        assert set_args["ids"] == [42]
        assert set_args["seedRatioMode"] == 1 and set_args["seedRatioLimit"] == 1.5
        assert set_args["seedIdleMode"] == 1 and set_args["seedIdleLimit"] == 90
        assert set_args["downloadLimited"] is True and set_args["downloadLimit"] == 2000
        assert set_args["uploadLimited"] is False

        # Best-effort post-add limit failure keeps status="queued" with warning in error
        fail_tr_limit_set = True
        r_tr_warn = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "transmission",
                "download_limit": 500_000,
                "items": [{"magnet_uri": f"magnet:?xt=urn:btih:{HASH_B}"}],
            },
        )
        assert r_tr_warn.status_code == 200
        assert r_tr_warn.json()["results"][0]["status"] == "queued"
        assert r_tr_warn.json()["results"][0]["error"] is not None


def test_normalizers_extract_streaming_and_limit_fields() -> None:
    qb = normalize_qb_torrent(
        {
            "hash": HASH_A,
            "name": "QB",
            "state": "downloading",
            "seq_dl": True,
            "f_l_piece_prio": False,
            "ratio_limit": 2.0,
            "seeding_time_limit": 1440,
            "dl_limit": 512_000,
            "up_limit": 0,
        }
    )
    assert qb is not None
    assert qb["sequential_download"] is True
    assert qb["first_last_piece_prio"] is False
    assert qb["ratio_limit"] == 2.0
    assert qb["seeding_time_limit"] == 1440
    assert qb["download_limit"] == 512_000
    assert qb["upload_limit"] is None

    tr = normalize_transmission_torrent(
        {
            "hashString": HASH_B,
            "name": "TR",
            "status": 4,
            "seedRatioMode": 1,
            "seedRatioLimit": 3.0,
            "seedIdleMode": 2,
            "downloadLimited": True,
            "downloadLimit": 1500,
            "uploadLimited": False,
            "uploadLimit": 500,
        }
    )
    assert tr is not None
    assert tr["sequential_download"] is None
    assert tr["first_last_piece_prio"] is None
    assert tr["ratio_limit"] == 3.0
    assert tr["seeding_time_limit"] is None
    assert tr["download_limit"] == 1_500_000
    assert tr["upload_limit"] is None


# ---------------------------------------------------------------------------
# Item 8: On-demand tracker & swarm diagnostics endpoint + URL redaction
# ---------------------------------------------------------------------------


def test_sanitize_tracker_url_and_diagnostics_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sanitize_tracker_url("https://user:pass@tracker.example.org:8443/announce/secretpasskey123?key=abc") == (
        "https://tracker.example.org:8443"
    )
    assert sanitize_tracker_url("udp://tracker.opentrackr.org:1337/announce") == "udp://tracker.opentrackr.org:1337"
    assert sanitize_tracker_url("** [DHT] **") == "** [DHT] **"
    assert sanitize_tracker_url("[PeX]") == "[PeX]"
    assert sanitize_tracker_url("[LSD]") == "[LSD]"

    reset_download_client_state()
    settings = _make_settings(
        QBITTORRENT_URL="http://qbittorrent:8080",
        TRANSMISSION_URL="http://transmission:9091",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "qbittorrent":
            if request.url.path == "/api/v2/torrents/trackers":
                if request.url.params.get("hash") == HASH_B:
                    return httpx.Response(404)
                return httpx.Response(
                    200,
                    json=[
                        {"url": "** [DHT] **", "status": 2, "num_peers": 12, "num_seeds": -1, "num_leeches": -1},
                        {
                            "url": "https://private.tracker.io:443/secretkey/announce?pass=xyz",
                            "tier": 0,
                            "status": 2,
                            "num_seeds": 10,
                            "num_leeches": 3,
                            "num_peers": 5,
                            "num_downloaded": 100,
                            "msg": "",
                        },
                    ],
                )
            if request.url.path == "/api/v2/torrents/info":
                return httpx.Response(
                    200,
                    json=[{"hash": HASH_A, "num_seeds": 4, "num_leechs": 3, "seeding_time": 3600}],
                )
        if request.url.host == "transmission":
            if not request.headers.get("X-Transmission-Session-Id"):
                return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-1"})
            body = json.loads(request.content)
            if body["arguments"]["ids"] == [HASH_B]:
                return httpx.Response(200, json={"result": "success", "arguments": {"torrents": []}})
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {
                        "torrents": [
                            {
                                "hashString": HASH_A,
                                "peersConnected": 9,
                                "peersSendingToUs": 3,
                                "peersGettingFromUs": 2,
                                "secondsSeeding": 7200,
                                "trackerStats": [
                                    {
                                        "announce": "https://tr.example.com/passkey999/announce",
                                        "tier": 0,
                                        "announceState": 1,
                                        "lastAnnounceSucceeded": True,
                                        "lastAnnounceResult": "Success",
                                        "seederCount": 15,
                                        "leecherCount": 4,
                                        "lastAnnouncePeerCount": 8,
                                        "downloadCount": 50,
                                        "nextAnnounceTime": 1_700_000_000,
                                    }
                                ],
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404)

    mock_http = _mock_async_client(handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with TestClient(create_app(settings=settings)) as client:
        r_qb = client.get(
            "/downloads/torrents/diagnostics", params={"client_id": "qbittorrent", "hash": HASH_A}, headers=AUTH_HEADERS
        )
        assert r_qb.status_code == 200
        d_qb = r_qb.json()
        assert d_qb["peers_connected"] == 7
        assert d_qb["seeding_time"] == 3600
        assert d_qb["trackers"][0]["url"] == "** [DHT] **"
        assert d_qb["trackers"][1]["url"] == "https://private.tracker.io:443"
        assert "secretkey" not in r_qb.text
        assert "pass=xyz" not in r_qb.text

        # Missing torrent -> 404
        r_qb_404 = client.get(
            "/downloads/torrents/diagnostics", params={"client_id": "qbittorrent", "hash": HASH_B}, headers=AUTH_HEADERS
        )
        assert r_qb_404.status_code == 404

        r_tr = client.get(
            "/downloads/torrents/diagnostics",
            params={"client_id": "transmission", "hash": HASH_A},
            headers=AUTH_HEADERS,
        )
        assert r_tr.status_code == 200
        d_tr = r_tr.json()
        assert d_tr["peers_connected"] == 9
        assert d_tr["peers_sending_to_us"] == 3
        assert d_tr["peers_getting_from_us"] == 2
        assert d_tr["num_seeds"] == 3
        assert d_tr["num_leeches"] == 2
        assert d_tr["seeding_time"] == 7200
        assert d_tr["trackers"][0]["url"] == "https://tr.example.com"
        assert d_tr["trackers"][0]["num_seeds"] == 15
        assert d_tr["trackers"][0]["num_leeches"] == 4
        assert "passkey999" not in r_tr.text

        r_tr_404 = client.get(
            "/downloads/torrents/diagnostics",
            params={"client_id": "transmission", "hash": HASH_B},
            headers=AUTH_HEADERS,
        )
        assert r_tr_404.status_code == 404


# ---------------------------------------------------------------------------
# Item 9: Free-space discovery on /downloads/clients & qB fallback preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_free_space_discovery_and_qb_fallback_preservation(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = _make_settings(
        QBITTORRENT_URL="http://qbittorrent:8080",
        TRANSMISSION_URL="http://transmission:9091",
    )
    qb_maindata_fails = False

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "qbittorrent":
            if request.url.path == "/api/v2/torrents/categories":
                return httpx.Response(200, json={})
            if request.url.path == "/api/v2/sync/maindata":
                if qb_maindata_fails:
                    return httpx.Response(500)
                return httpx.Response(
                    200,
                    json={
                        "rid": 1,
                        "full_update": True,
                        "torrents": {},
                        "server_state": {"free_space_on_disk": 9_876_543},
                    },
                )
            if request.url.path == "/api/v2/torrents/info":
                return httpx.Response(200, json=[])
            if request.url.path == "/api/v2/transfer/info":
                return httpx.Response(200, json={"dl_info_speed": 10, "up_info_speed": 20})
            if request.url.path == "/api/v2/transfer/speedLimitsMode":
                return httpx.Response(200, text="0")
            return httpx.Response(200, json={})
        if request.url.host == "transmission":
            if not request.headers.get("X-Transmission-Session-Id"):
                return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-1"})
            body = json.loads(request.content)
            if body["method"] == "session-get":
                return httpx.Response(
                    200,
                    json={
                        "result": "success",
                        "arguments": {
                            "rpc-version": 17,
                            "download-dir": "/downloads",
                            "download-dir-free-space": 1_234_567,
                        },
                    },
                )
            return httpx.Response(200, json={"result": "success", "arguments": {"torrents": []}})
        return httpx.Response(404)

    mock_http = _mock_async_client(handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with TestClient(create_app(settings=settings)) as client:
        resp = client.get("/downloads/clients", headers=AUTH_HEADERS)
        assert resp.status_code == 200
        clients_by_id = {c["id"]: c for c in resp.json()["clients"]}
        assert clients_by_id["qbittorrent"]["free_space_bytes"] == 9_876_543
        assert clients_by_id["transmission"]["free_space_bytes"] == 1_234_567

    # Now fail maindata -> fallback to /api/v2/torrents/info preserves last_free_space_bytes!
    qb_cfg = _qb_cfg()
    state, _ = _get_or_create_qb_session_state(qb_cfg)
    state.last_free_space_bytes = 9_876_543
    qb_maindata_fails = True
    _, telemetry = await _list_qb_torrents_with_telemetry(qb_cfg, timeout=5.0)
    assert telemetry["free_space_bytes"] == 9_876_543

    # Also verify /downloads/clients remains reachable even when maindata fails
    reset_download_client_state()
    with TestClient(create_app(settings=settings)) as client:
        resp2 = client.get("/downloads/clients", headers=AUTH_HEADERS)
        assert resp2.status_code == 200
        qb_info = next(c for c in resp2.json()["clients"] if c["id"] == "qbittorrent")
        assert qb_info["reachable"] is True
        assert qb_info["free_space_bytes"] is None


@pytest.mark.asyncio
async def test_transmission_delta_ttl_periodic_resync_and_request_start_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    cfg = _tr_cfg()
    now = 1000.0
    rpc_sleep_advance = 0.0
    torrent_get_requests: list[dict[str, Any]] = []
    live_torrents: list[dict[str, Any]] = [
        {"id": 1, "hashString": HASH_A, "name": "Alpha", "status": 4, "percentDone": 0.2},
        {"id": 2, "hashString": HASH_B, "name": "Beta", "status": 4, "percentDone": 0.5},
    ]

    def fake_monotonic() -> float:
        return now

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal now
        body = json.loads(request.content)
        if not request.headers.get("X-Transmission-Session-Id"):
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-ttl"})
        if body["method"] == "torrent-get":
            torrent_get_requests.append(body["arguments"])
            if rpc_sleep_advance > 0.0:
                now += rpc_sleep_advance
            if body["arguments"].get("ids") == "recently-active":
                return httpx.Response(200, json={"result": "success", "arguments": {"torrents": [], "removed": []}})
            return httpx.Response(200, json={"result": "success", "arguments": {"torrents": list(live_torrents)}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    mock_http = _mock_async_client(handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)
    monkeypatch.setattr("app.services.download_clients.transmission.telemetry.time.monotonic", fake_monotonic)

    # 1. Initial poll -> full snapshot at t=1000.0
    raw1 = await _list_transmission_torrents_json(cfg, timeout=5.0)
    assert len(json.loads(raw1)["torrents"]) == 2
    assert "ids" not in torrent_get_requests[-1]

    # 2. Active poll within 45s (t=1030.0) -> uses recently-active delta and reuses cached JSON
    now = 1030.0
    raw2 = await _list_transmission_torrents_json(cfg, timeout=5.0)
    assert torrent_get_requests[-1].get("ids") == "recently-active"
    assert raw2 is raw1

    # 3. Idle gap >= 45s (t=1075.0) while HASH_B was deleted -> forces full snapshot and removes ghost
    live_torrents = [{"id": 1, "hashString": HASH_A, "name": "Alpha", "status": 6, "percentDone": 1.0}]
    now = 1075.0
    raw3 = await _list_transmission_torrents_json(cfg, timeout=5.0)
    assert "ids" not in torrent_get_requests[-1]
    torrents3 = json.loads(raw3)["torrents"]
    assert [t["info_hash"] for t in torrents3] == [HASH_A]

    # 4. Periodic full reconciliation after 300s of consecutive active (<45s) delta polls
    state = _get_transmission_session_state(cfg)
    assert state.sync_last_full_at == 1075.0
    for step in range(1, 8):  # 7 * 40s = 280s (t=1355.0) -> still delta
        now = 1075.0 + step * 40.0
        await _list_transmission_torrents_json(cfg, timeout=5.0)
        assert torrent_get_requests[-1].get("ids") == "recently-active"
    # t=1375.0 -> 300s since last full snapshot -> triggers one full snapshot and updates sync_last_full_at
    now = 1375.0
    await _list_transmission_torrents_json(cfg, timeout=5.0)
    assert "ids" not in torrent_get_requests[-1]
    assert state.sync_last_full_at == 1375.0

    # 5. Request-start monotonic accounting: slow RPC (30s) at t=1400.0 records 1400.0, not 1430.0
    rpc_sleep_advance = 30.0
    now = 1400.0
    await _list_transmission_torrents_json(cfg, timeout=60.0)
    assert torrent_get_requests[-1].get("ids") == "recently-active"
    assert state.sync_last_updated_at == 1400.0
    # Next poll at t=1445.0 is 45s after 1400.0 (even though only 15s after completion 1430.0) -> full snapshot!
    rpc_sleep_advance = 0.0
    now = 1445.0
    await _list_transmission_torrents_json(cfg, timeout=5.0)
    assert "ids" not in torrent_get_requests[-1]


@pytest.mark.asyncio
async def test_transmission_mutations_reset_sync_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.download_clients.schemas import _ValidatedItem
    from app.services.download_clients.transmission.actions import (
        _transmission_perform_action,
        _transmission_update_metadata,
    )
    from app.services.download_clients.transmission.batch import _send_batch_transmission

    reset_download_client_state()
    cfg = _tr_cfg()
    torrent_get_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if not request.headers.get("X-Transmission-Session-Id"):
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-mut"})
        if body["method"] == "torrent-get":
            torrent_get_requests.append(body["arguments"])
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {"torrents": [{"id": 1, "hashString": HASH_A, "name": "Alpha", "status": 4}]},
                },
            )
        if body["method"] == "torrent-add":
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 2}}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    mock_http = _mock_async_client(handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)
    state = _get_transmission_session_state(cfg)

    # Seed initialized sync state, then verify each mutation resets it so next poll is full snapshot.
    await _list_transmission_torrents_json(cfg, timeout=5.0)
    assert state.sync_initialized is True

    await _transmission_perform_action(cfg, "pause", [HASH_A], delete_files=False, timeout=5.0)
    assert state.sync_initialized is False
    await _list_transmission_torrents_json(cfg, timeout=5.0)
    assert "ids" not in torrent_get_requests[-1]

    await _transmission_update_metadata(
        cfg, [HASH_A], add_tags=None, remove_tags=None, save_path="/downloads", timeout=5.0
    )
    assert state.sync_initialized is False
    await _list_transmission_torrents_json(cfg, timeout=5.0)
    assert "ids" not in torrent_get_requests[-1]

    item = _ValidatedItem(
        index=0, id="i0", title="T0", info_hash=None, magnet_uri=f"magnet:?xt=urn:btih:{HASH_B}", download_url=None
    )
    await _send_batch_transmission(cfg, [item], tags=[], paused=False, save_path=None, settings=_make_settings())
    assert state.sync_initialized is False
    await _list_transmission_torrents_json(cfg, timeout=5.0)
    assert "ids" not in torrent_get_requests[-1]


@pytest.mark.asyncio
async def test_qb_partial_share_limit_updates_preserve_live_sibling_and_group_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.download_clients.schemas import DownloadClientUpstreamError

    reset_download_client_state()
    cfg = _qb_cfg()
    set_share_calls: list[dict[str, list[str]]] = []
    info_calls: list[str] = []
    info_response: httpx.Response = httpx.Response(
        200,
        json=[
            {"hash": HASH_A.upper(), "ratio_limit": 1.5, "seeding_time_limit": 240},
            {"hash": HASH_B, "ratio_limit": -1.0, "seeding_time_limit": 600},
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/info":
            info_calls.append(request.url.params.get("hashes", ""))
            return info_response
        if request.url.path == "/api/v2/torrents/setShareLimits":
            set_share_calls.append(parse_qs(request.content.decode("utf-8")))
            return httpx.Response(200, text="")
        return httpx.Response(200, text="")

    mock_http = _mock_async_client(handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    # 1. Ratio-only update preserves live seeding_time_limit (240)
    await _qb_update_metadata(
        cfg, [HASH_A], category=None, add_tags=None, remove_tags=None, save_path=None, ratio_limit=2.5, timeout=5.0
    )
    assert info_calls == [HASH_A]
    assert set_share_calls == [{"hashes": [HASH_A], "ratioLimit": ["2.5"], "seedingTimeLimit": ["240"]}]

    # 2. Seeding-time-only explicit -2 reset preserves live ratio_limit (1.5)
    info_calls.clear()
    set_share_calls.clear()
    await _qb_update_metadata(
        cfg,
        [HASH_A],
        category=None,
        add_tags=None,
        remove_tags=None,
        save_path=None,
        seeding_time_limit=-2,
        timeout=5.0,
    )
    assert set_share_calls == [{"hashes": [HASH_A], "ratioLimit": ["1.5"], "seedingTimeLimit": ["-2"]}]

    # 3. Multi-torrent batch with different sibling limits + concurrently removed hash -> 2 grouped calls
    info_calls.clear()
    set_share_calls.clear()
    missing_hash = "c" * 40
    await _qb_update_metadata(
        cfg,
        [HASH_A, HASH_B, missing_hash],
        category=None,
        add_tags=None,
        remove_tags=None,
        save_path=None,
        ratio_limit=3.0,
        timeout=5.0,
    )
    assert len(set_share_calls) == 2
    assert {"hashes": [HASH_A], "ratioLimit": ["3.0"], "seedingTimeLimit": ["240"]} in set_share_calls
    assert {"hashes": [HASH_B], "ratioLimit": ["3.0"], "seedingTimeLimit": ["600"]} in set_share_calls

    # 4. Upstream torrents/info errors raise DownloadClientUpstreamError without posting setShareLimits
    for bad_resp in (
        httpx.Response(500, text="Server error"),
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json=[{"hash": HASH_A, "ratio_limit": 1.5, "seeding_time_limit": "bad"}]),
    ):
        set_share_calls.clear()
        info_response = bad_resp
        with pytest.raises(DownloadClientUpstreamError) as exc_info:
            await _qb_update_metadata(
                cfg,
                [HASH_A],
                category=None,
                add_tags=None,
                remove_tags=None,
                save_path=None,
                ratio_limit=2.0,
                timeout=5.0,
            )
        assert exc_info.value.status_code == 502
        assert set_share_calls == []


# ---------------------------------------------------------------------------
# Backend Performance Wave 2: qBittorrent cold probe sync seeding & sharing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_cold_probe_seeds_sync_state_for_subsequent_torrent_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.download_clients.qbittorrent.probe import _probe_qbittorrent

    reset_download_client_state()
    cfg = _qb_cfg()
    rids_requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/categories":
            return httpx.Response(200, json={})
        if request.url.path == "/api/v2/torrents/tags":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/app/defaultSavePath":
            return httpx.Response(200, text="/downloads")
        if request.url.path == "/api/v2/sync/maindata":
            rid = request.url.params.get("rid", "")
            rids_requested.append(rid)
            if rid == "0":
                return httpx.Response(
                    200,
                    json={
                        "rid": 7,
                        "full_update": True,
                        "torrents": {HASH_A: {"hash": HASH_A, "name": "Seeded", "state": "downloading"}},
                        "server_state": {"free_space_on_disk": 55_555_555, "dl_info_speed": 100},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "rid": 8,
                    "torrents": {HASH_A: {"progress": 0.75}},
                    "server_state": {"dl_info_speed": 250},
                },
            )
        return httpx.Response(404)

    mock_http = _mock_async_client(handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    info = await _probe_qbittorrent(cfg, timeout=5.0)
    assert info.reachable is True
    assert info.free_space_bytes == 55_555_555

    state, _ = _get_or_create_qb_session_state(cfg)
    assert state.sync_initialized is True
    assert state.sync_rid == 7
    assert state.sync_auth_generation == state.generation
    assert state.last_free_space_bytes == 55_555_555
    assert state.sync_updated_at > 0.0

    torrents, telemetry = await _list_qb_torrents_with_telemetry(cfg, timeout=5.0)
    assert rids_requested == ["0", "7"]
    assert len(torrents) == 1
    assert torrents[0]["info_hash"] == HASH_A
    assert telemetry["free_space_bytes"] == 55_555_555
    assert telemetry["download_speed"] == 250


@pytest.mark.asyncio
async def test_qb_concurrent_cold_probe_and_torrent_list_coalesce_single_rid0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.download_clients.qbittorrent.probe import _probe_qbittorrent

    reset_download_client_state()
    cfg = _qb_cfg()
    maindata_calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal maindata_calls
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/categories":
            return httpx.Response(200, json={})
        if request.url.path == "/api/v2/torrents/tags":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/app/defaultSavePath":
            return httpx.Response(200, text="/downloads")
        if request.url.path == "/api/v2/sync/maindata":
            maindata_calls += 1
            started.set()
            await release.wait()
            return httpx.Response(
                200,
                json={
                    "rid": 11,
                    "full_update": True,
                    "torrents": {HASH_A: {"hash": HASH_A, "name": "Shared", "state": "seeding"}},
                    "server_state": {"free_space_on_disk": 77_000_000},
                },
            )
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    probe_task = asyncio.create_task(_probe_qbittorrent(cfg, timeout=5.0))
    await started.wait()
    list_task = asyncio.create_task(_list_qb_torrents_with_telemetry(cfg, timeout=5.0))
    await asyncio.sleep(0.01)
    release.set()

    info, (torrents, telemetry) = await asyncio.gather(probe_task, list_task)
    await mock_http.aclose()

    assert maindata_calls == 1
    assert info.reachable is True
    assert info.free_space_bytes == 77_000_000
    assert len(torrents) == 1
    assert telemetry["free_space_bytes"] == 77_000_000


@pytest.mark.asyncio
async def test_qb_cold_probe_offloads_large_sync_decode_via_to_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.download_clients.qbittorrent.probe import _probe_qbittorrent

    reset_download_client_state()
    cfg = _qb_cfg()
    large_torrents = {
        f"{i:040x}": {"hash": f"{i:040x}", "name": f"Torrent-{i}-" + ("x" * 120), "state": "seeding"}
        for i in range(400)
    }
    raw_body = json.dumps(
        {
            "rid": 3,
            "full_update": True,
            "torrents": large_torrents,
            "server_state": {"free_space_on_disk": 88_000_000},
        }
    ).encode("utf-8")
    assert len(raw_body) >= 65536

    to_thread_funcs: list[str] = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        to_thread_funcs.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/categories":
            return httpx.Response(200, json={})
        if request.url.path == "/api/v2/torrents/tags":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/app/defaultSavePath":
            return httpx.Response(200, text="/downloads")
        if request.url.path == "/api/v2/sync/maindata":
            return httpx.Response(200, content=raw_body, headers={"content-type": "application/json"})
        return httpx.Response(404)

    mock_http = _mock_async_client(handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    info = await _probe_qbittorrent(cfg, timeout=5.0)
    assert info.reachable is True
    assert info.free_space_bytes == 88_000_000
    assert "loads" in to_thread_funcs
    assert "_build_full_sync_maps" in to_thread_funcs


@pytest.mark.asyncio
async def test_qb_cold_probe_maindata_failure_has_zero_fallback_calls_and_tail_wait_detaches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.download_clients.qbittorrent.probe import _probe_qbittorrent

    reset_download_client_state()
    cfg = _qb_cfg()
    requested_paths: list[str] = []

    def fail_handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/categories":
            return httpx.Response(200, json={})
        if request.url.path == "/api/v2/torrents/tags":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/app/defaultSavePath":
            return httpx.Response(200, text="/downloads")
        if request.url.path == "/api/v2/sync/maindata":
            return httpx.Response(500, text="boom")
        return httpx.Response(404)

    mock_http = _mock_async_client(fail_handler)
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    info = await _probe_qbittorrent(cfg, timeout=5.0)
    assert info.reachable is True
    assert info.free_space_bytes is None
    assert "/api/v2/torrents/info" not in requested_paths
    assert "/api/v2/transfer/info" not in requested_paths
    assert "/api/v2/transfer/speedLimitsMode" not in requested_paths

    # Probe tail-wait timeout detaches waiter without cancelling a concurrent GET /downloads/torrents flight
    reset_download_client_state()
    monkeypatch.setattr("app.services.download_clients.http._TELEMETRY_TAIL_WAIT_SECONDS", 0.03)
    sync_started = asyncio.Event()
    release_sync = asyncio.Event()

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/categories":
            return httpx.Response(200, json={})
        if request.url.path == "/api/v2/torrents/tags":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/app/defaultSavePath":
            return httpx.Response(200, text="/downloads")
        if request.url.path == "/api/v2/sync/maindata":
            sync_started.set()
            await release_sync.wait()
            return httpx.Response(
                200,
                json={
                    "rid": 19,
                    "full_update": True,
                    "torrents": {HASH_A: {"hash": HASH_A, "name": "Survived", "state": "seeding"}},
                    "server_state": {"free_space_on_disk": 99_000_000},
                },
            )
        return httpx.Response(404)

    slow_http = httpx.AsyncClient(transport=httpx.MockTransport(slow_handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: slow_http)

    list_task = asyncio.create_task(_list_qb_torrents_with_telemetry(cfg, timeout=5.0))
    await sync_started.wait()
    probe_info = await _probe_qbittorrent(cfg, timeout=5.0)
    assert probe_info.reachable is True
    assert probe_info.free_space_bytes is None
    assert not list_task.done()

    release_sync.set()
    torrents, telemetry = await list_task
    await slow_http.aclose()
    assert len(torrents) == 1
    assert torrents[0]["name"] == "Survived"
    assert telemetry["free_space_bytes"] == 99_000_000
