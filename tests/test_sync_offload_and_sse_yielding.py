"""Regression tests for Backend Wave 4 (Performance):
1. Worker-thread offload for qBittorrent/Transmission sync deltas and qBittorrent fallback.
2. Time-sliced cooperative yielding in SSE process_results_queue.
3. ETag + pre-compressed gzip cache, conditional 304 Not Modified, and CORS headers.
"""

import asyncio
import gzip
import json
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.api.middleware import build_cors_config
from app.api.streaming import process_results_queue
from app.config import Settings
from app.services.download_clients import (
    DownloadClientUpstreamError,
    reset_download_client_state,
)
from app.services.download_clients.qbittorrent.sync_state import (
    _QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS,
    _apply_full_sync_snapshot,
    _apply_incremental_sync_delta,
)
from app.services.download_clients.qbittorrent.telemetry import _list_qb_torrents_fallback
from app.services.download_clients.schemas import ConfiguredClient, QbSessionState, TransmissionSessionState
from app.services.download_clients.sync_common import (
    GZIP_OFFLOAD_MIN_BYTES,
    build_torrents_http_payload,
    compute_strong_etag,
    ensure_cached_sync_gzip,
    if_none_match_matches,
)
from app.services.download_clients.transmission.sync_state import (
    _TR_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS,
    _apply_tr_delta,
    _apply_tr_full_snapshot,
)
from app.services.utils import ResultDeduplicator

AUTH_HEADERS = {"Authorization": "Bearer test-token"}


def _qb_cfg() -> ConfiguredClient:
    return ConfiguredClient(
        id="qbittorrent",
        type="qbittorrent",
        name="qBittorrent",
        url="http://qb.local:8080",
        username="admin",
        password="secret",
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=True,
        supports_tags=True,
        supports_paused=True,
    )


def _mock_async_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _make_qb_raw(index: int, *, name: str | None = None) -> tuple[str, dict[str, Any]]:
    info_hash = f"{index:040x}"
    return info_hash, {
        "hash": info_hash,
        "name": name or f"Torrent-{index}",
        "state": "downloading",
        "progress": 0.5,
        "size": 1024,
        "dlspeed": 100,
        "upspeed": 10,
    }


def _make_tr_raw(index: int, *, name: str | None = None) -> dict[str, Any]:
    return {
        "id": index + 1,
        "hashString": f"{index:040x}",
        "name": name or f"TR-Torrent-{index}",
        "status": 4,
        "percentDone": 0.5,
        "totalSize": 2048,
        "rateDownload": 100,
        "rateUpload": 10,
    }


# ---------------------------------------------------------------------------
# Item 1: Sync delta and fallback normalization offload
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_incremental_sync_delta_offloads_at_threshold_and_stays_inline_below(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    to_thread_calls = 0
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    state = QbSessionState()
    small_torrents = dict(_make_qb_raw(i) for i in range(5))
    assert await _apply_incremental_sync_delta(state, {"torrents": small_torrents, "rid": 1}, offload=False) is True
    assert to_thread_calls == 0
    assert len(state.sync_normalized_torrents) == 5

    # Explicit offload=True triggers worker thread even for small delta
    assert await _apply_incremental_sync_delta(state, {"torrents": small_torrents, "rid": 2}, offload=True) is True
    assert to_thread_calls == 1

    # Item count >= 200 triggers worker thread even when offload=False
    large_torrents = dict(_make_qb_raw(i) for i in range(_QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS))
    assert await _apply_incremental_sync_delta(state, {"torrents": large_torrents, "rid": 3}, offload=False) is True
    assert to_thread_calls == 2
    assert len(state.sync_normalized_torrents) == _QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS


@pytest.mark.asyncio
async def test_qb_incremental_sync_delta_inline_vs_offloaded_parity_and_drop() -> None:
    h_keep, raw_keep = _make_qb_raw(1, name="Keep")
    h_drop, raw_drop = _make_qb_raw(2, name="WillDrop")
    h_new, raw_new = _make_qb_raw(3, name="NewOne")

    state_inline = QbSessionState()
    state_offload = QbSessionState()
    init_payload = {"torrents": {h_keep: dict(raw_keep), h_drop: dict(raw_drop)}, "rid": 1}
    assert await _apply_full_sync_snapshot(state_inline, init_payload, offload=False) is True
    assert await _apply_full_sync_snapshot(state_offload, init_payload, offload=False) is True

    delta_payload = {
        "torrents": {
            "non-dict": "ignored",
            h_keep: {"progress": 0.9},
            h_drop: {"hash": "   ", "name": ""},
            h_new: raw_new,
        },
        "rid": 2,
    }
    assert await _apply_incremental_sync_delta(state_inline, delta_payload, offload=False) is True
    assert await _apply_incremental_sync_delta(state_offload, delta_payload, offload=True) is True

    assert state_inline.sync_raw_torrents == state_offload.sync_raw_torrents
    assert state_inline.sync_normalized_torrents == state_offload.sync_normalized_torrents
    assert h_drop not in state_inline.sync_normalized_torrents
    assert h_keep in state_inline.sync_normalized_torrents
    assert h_new in state_inline.sync_normalized_torrents


@pytest.mark.asyncio
async def test_qb_incremental_sync_delta_cancellation_leaves_state_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocking_to_thread(_fn: Any, *_args: Any, **_kwargs: Any) -> Any:
        started.set()
        await release.wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(asyncio, "to_thread", blocking_to_thread)

    h1, raw1 = _make_qb_raw(1)
    state = QbSessionState()
    assert await _apply_full_sync_snapshot(state, {"torrents": {h1: raw1}, "rid": 7}, offload=False) is True
    state.sync_cached_json = b'{"cached":true}'
    raw_before = dict(state.sync_raw_torrents)
    norm_before = dict(state.sync_normalized_torrents)

    _, raw2 = _make_qb_raw(2)
    task = asyncio.create_task(
        _apply_incremental_sync_delta(state, {"torrents": {raw2["hash"]: raw2}, "rid": 8}, offload=True)
    )
    await asyncio.wait_for(started.wait(), timeout=5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert state.sync_raw_torrents == raw_before
    assert state.sync_normalized_torrents == norm_before
    assert state.sync_rid == 7
    assert state.sync_cached_json == b'{"cached":true}'


@pytest.mark.asyncio
async def test_qb_fallback_offloads_large_bytes_and_compact_item_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    to_thread_calls = 0
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    cfg = _qb_cfg()
    state = QbSessionState(authenticated=True, generation=1)
    deadline = time.monotonic() + 5.0

    def _make_client(torrents_body: bytes) -> httpx.AsyncClient:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v2/torrents/info":
                return httpx.Response(200, content=torrents_body)
            if request.url.path == "/api/v2/transfer/info":
                return httpx.Response(200, json={"dl_info_speed": 10, "up_info_speed": 20})
            return httpx.Response(200, text="0")

        return _mock_async_client(handler)

    # 1. Small payload (< 65536 bytes and < 200 items) stays inline
    small_bytes = json.dumps([_make_qb_raw(1)[1]]).encode("utf-8")
    torrents_small, _ = await _list_qb_torrents_fallback(_make_client(small_bytes), cfg, state, 5.0, deadline)
    assert len(torrents_small) == 1
    assert to_thread_calls == 0

    # 2. Large byte payload (>= 65536 bytes) uses a single combined decode+normalize offload
    large_bytes = json.dumps([_make_qb_raw(1, name="X" * 70000)[1]]).encode("utf-8")
    assert len(large_bytes) >= 65536
    torrents_large, _ = await _list_qb_torrents_fallback(_make_client(large_bytes), cfg, state, 5.0, deadline)
    assert len(torrents_large) == 1
    assert to_thread_calls == 1

    # 3. Compact payload (< 65536 bytes) with >= 200 items offloads normalization loop
    compact_items = [{"hash": f"{i:040x}", "name": "t"} for i in range(_QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS)]
    compact_bytes = json.dumps(compact_items, separators=(",", ":")).encode("utf-8")
    assert len(compact_bytes) < 65536
    torrents_compact, _ = await _list_qb_torrents_fallback(_make_client(compact_bytes), cfg, state, 5.0, deadline)
    assert len(torrents_compact) == _QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS
    assert to_thread_calls == 2

    # 4. Invalid large JSON raises DownloadClientUpstreamError(502)
    with pytest.raises(DownloadClientUpstreamError) as exc_info:
        await _list_qb_torrents_fallback(_make_client(b"{" + b" " * 70000), cfg, state, 5.0, deadline)
    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_tr_delta_offloads_at_threshold_stays_inline_below_and_cancellation_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    to_thread_calls = 0
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    state = TransmissionSessionState()
    await _apply_tr_full_snapshot(state, [_make_tr_raw(0)], {}, offload=False)
    state.sync_cached_json = b"{}"
    state.sync_cached_etag = '"etag-1"'
    state.sync_cached_gzip = b"gz"

    # Unchanged small delta stays inline and preserves cache
    await _apply_tr_delta(state, [_make_tr_raw(0)], None, {}, offload=False)
    assert to_thread_calls == 0
    assert state.sync_cached_json == b"{}"
    assert state.sync_cached_etag == '"etag-1"'
    assert state.sync_cached_gzip == b"gz"

    # Large delta (>= 200 items) offloads and invalidates all response cache fields
    large_tr = [_make_tr_raw(i) for i in range(_TR_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS)]
    await _apply_tr_delta(state, large_tr, None, {}, offload=False)
    assert to_thread_calls == 1
    assert len(state.sync_normalized_torrents) == _TR_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS
    assert state.sync_cached_json is None
    assert state.sync_cached_etag is None
    assert state.sync_cached_gzip is None

    # Cancellation during offload leaves state untouched
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocking_to_thread(_fn: Any, *_args: Any, **_kwargs: Any) -> Any:
        started.set()
        await release.wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(asyncio, "to_thread", blocking_to_thread)
    state.sync_cached_json = b'{"keep":1}'
    id_map_before = dict(state.sync_id_to_hash)
    norm_before = dict(state.sync_normalized_torrents)

    task = asyncio.create_task(_apply_tr_delta(state, [_make_tr_raw(999)], None, {}, offload=True))
    await asyncio.wait_for(started.wait(), timeout=5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert state.sync_id_to_hash == id_map_before
    assert state.sync_normalized_torrents == norm_before
    assert state.sync_cached_json == b'{"keep":1}'


# ---------------------------------------------------------------------------
# Item 2: Time-sliced cooperative yielding in SSE process_results_queue
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("duplicate_heavy", [False, True])
async def test_process_results_queue_yields_cooperatively_on_bursts(
    monkeypatch: pytest.MonkeyPatch,
    duplicate_heavy: bool,
) -> None:
    fake_now = 100.0

    def fake_monotonic() -> float:
        nonlocal fake_now
        fake_now += 0.002
        return fake_now

    monkeypatch.setattr("app.api.streaming.queue.time.monotonic", fake_monotonic)

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for batch_idx in range(10):
        batch = [
            {
                "Title": f"Item {0 if duplicate_heavy else batch_idx * 10 + i}",
                "InfoHash": f"{(0 if duplicate_heavy else batch_idx * 10 + i):040x}",
                "Size": 1000,
                "Seeders": 5,
            }
            for i in range(10)
        ]
        queue.put_nowait({"type": "result_batch", "indexer_id": "idx1", "data": batch})
    queue.put_nowait({"type": "indexer_complete", "indexer_id": "idx1"})

    loop = asyncio.get_running_loop()
    callback_ran_before_finish = False
    drain_finished = False

    def concurrent_callback() -> None:
        nonlocal callback_ran_before_finish
        if not drain_finished:
            callback_ran_before_finish = True

    loop.call_soon(concurrent_callback)

    result_chunks: list[bytes] = []
    stats: dict[str, Any] = {}
    async for event in process_results_queue(
        queue,
        {"idx1"},
        deduplicator=ResultDeduplicator(),
        max_batch_frames=50,
        yield_slice_seconds=0.005,
    ):
        if isinstance(event, dict):
            stats = event
        elif isinstance(event, bytes):
            result_chunks.append(event)
    drain_finished = True

    assert callback_ran_before_finish is True
    if duplicate_heavy:
        assert stats["results_streamed"] == 1
        assert len(result_chunks) == 1
    else:
        assert stats["results_streamed"] == 100
        # 100 results with max_batch_frames=50 coalesces into exactly 2 chunks (no early flush on yield)
        assert len(result_chunks) == 2


@pytest.mark.asyncio
async def test_process_results_queue_preserves_fast_path_and_resets_timer_on_suspend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_calls = 0
    real_sleep = asyncio.sleep

    async def spy_sleep(delay: float, *args: Any, **kwargs: Any) -> Any:
        nonlocal sleep_calls
        if delay == 0:
            sleep_calls += 1
        return await real_sleep(delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", spy_sleep)

    # Constant monotonic clock below threshold -> zero cooperative yields on small buffered burst
    now = 50.0
    monkeypatch.setattr("app.api.streaming.queue.time.monotonic", lambda: now)

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for i in range(3):
        queue.put_nowait({"type": "result", "indexer_id": "idx1", "data": {"Title": f"T{i}", "InfoHash": f"{i:040x}"}})

    async def delayed_complete() -> None:
        nonlocal now
        await real_sleep(0)
        # Advance clock well past slice while consumer is suspended on queue.get()
        now += 1.0
        queue.put_nowait({"type": "indexer_complete", "indexer_id": "idx1"})

    producer = asyncio.create_task(delayed_complete())
    events = [ev async for ev in process_results_queue(queue, {"idx1"}, yield_slice_seconds=0.005)]
    await producer

    assert any(isinstance(ev, dict) and ev["results_streamed"] == 3 for ev in events)
    assert sleep_calls == 0


# ---------------------------------------------------------------------------
# Item 3: ETag + pre-compressed gzip cache + conditional 304 + CORS
# ---------------------------------------------------------------------------


def test_if_none_match_matches_rfc_variants() -> None:
    etag = '"abcdef1234567890"'
    assert if_none_match_matches(etag, etag) is True
    assert if_none_match_matches(f"W/{etag}", etag) is True
    assert if_none_match_matches(f'"other", W/{etag}, "third"', etag) is True
    assert if_none_match_matches("*", etag) is True
    assert if_none_match_matches('"other", *', etag) is True
    assert if_none_match_matches('"other"', etag) is False
    assert if_none_match_matches("abcdef1234567890", etag) is False
    assert if_none_match_matches("", etag) is False
    assert if_none_match_matches("   ", etag) is False
    assert if_none_match_matches(None, etag) is False


@pytest.mark.asyncio
async def test_sync_gzip_cache_reuses_and_offloads_large_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    to_thread_calls = 0
    gzip_calls = 0
    real_to_thread = asyncio.to_thread
    real_gzip_compress = gzip.compress

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(fn, *args, **kwargs)

    def spy_gzip_compress(data: bytes, *args: Any, **kwargs: Any) -> bytes:
        nonlocal gzip_calls
        gzip_calls += 1
        return real_gzip_compress(data, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)
    monkeypatch.setattr(gzip, "compress", spy_gzip_compress)

    state = QbSessionState()
    large_json = json.dumps({"torrents": [{"name": "x" * 2000} for _ in range(40)]}).encode("utf-8")
    assert len(large_json) >= GZIP_OFFLOAD_MIN_BYTES
    state.sync_cached_json = large_json
    state.sync_cached_etag = compute_strong_etag(large_json)

    # Matching If-None-Match skips gzip compression completely
    p_304 = await build_torrents_http_payload(
        state,
        large_json,
        if_none_match=state.sync_cached_etag,
        accept_gzip=True,
    )
    assert p_304.gzip_bytes is None
    assert gzip_calls == 0
    assert to_thread_calls == 0

    # First gzip request offloads and caches
    gz1 = await ensure_cached_sync_gzip(state, large_json, compresslevel=5, min_bytes=500)
    assert gz1 is not None
    assert gzip.decompress(gz1) == large_json
    assert gzip_calls == 1
    assert to_thread_calls == 1

    # Second gzip request serves from cache with zero compression work
    gz2 = await ensure_cached_sync_gzip(state, large_json, compresslevel=5, min_bytes=500)
    assert gz2 is gz1
    assert gzip_calls == 1
    assert to_thread_calls == 1


def test_transmission_sync_cache_invalidation_clears_etag_and_gzip() -> None:
    state = TransmissionSessionState(
        sync_cached_client_id="transmission",
        sync_cached_json=b'{"torrents":[]}',
        sync_cached_etag='"abc"',
        sync_cached_gzip=b"gz",
        sync_cached_gzip_level=5,
    )
    state.invalidate_session_telemetry()
    assert state.sync_cached_json is None
    assert state.sync_cached_etag is None
    assert state.sync_cached_gzip is None
    assert state.sync_cached_gzip_level is None

    state.sync_cached_client_id = "transmission"
    state.sync_cached_json = b'{"torrents":[]}'
    state.sync_cached_etag = '"def"'
    state.sync_cached_gzip = b"gz2"
    state.sync_cached_gzip_level = 5
    state.reset_sync_cache()
    assert state.sync_cached_client_id is None
    assert state.sync_cached_json is None
    assert state.sync_cached_etag is None
    assert state.sync_cached_gzip is None
    assert state.sync_cached_gzip_level is None


def test_download_torrents_endpoint_etag_304_and_cached_gzip_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = Settings(
        APP_AUTH_TOKEN="test-token",
        QBITTORRENT_URL="http://localhost:8080",
        QBITTORRENT_USERNAME="admin",
        QBITTORRENT_PASSWORD="secret",
        GZIP_ENABLED=True,
        GZIP_MIN_BYTES=100,
    )
    app = create_app(settings=settings)

    poll_step = 0
    h1, raw1 = _make_qb_raw(1, name="A" * 300)

    def qb_handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_step
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/sync/maindata":
            poll_step += 1
            if poll_step == 1:
                return httpx.Response(
                    200,
                    json={"rid": 1, "full_update": True, "torrents": {h1: raw1}, "server_state": {"dl_info_speed": 10}},
                )
            if poll_step <= 4:
                return httpx.Response(200, json={"rid": poll_step})
            return httpx.Response(200, json={"rid": poll_step, "torrents": {h1: {"progress": 0.99}}})
        raise AssertionError(f"Unexpected path: {request.url.path}")

    gzip_calls = 0
    real_gzip_compress = gzip.compress

    def spy_gzip(data: bytes, *args: Any, **kwargs: Any) -> bytes:
        nonlocal gzip_calls
        gzip_calls += 1
        return real_gzip_compress(data, *args, **kwargs)

    monkeypatch.setattr(gzip, "compress", spy_gzip)

    mock_client = _mock_async_client(qb_handler)
    with (
        patch("app.services.download_clients.http.get_download_http_client", return_value=mock_client),
        TestClient(app) as client,
    ):
        # 1. First poll with gzip: 200 OK, ETag, Vary, Content-Encoding: gzip
        r1 = client.get("/downloads/torrents", headers={**AUTH_HEADERS, "Accept-Encoding": "gzip"})
        assert r1.status_code == 200
        etag1 = r1.headers.get("etag")
        assert etag1 is not None
        assert etag1.startswith('"')
        assert etag1.endswith('"')
        assert "Accept-Encoding" in r1.headers.get("vary", "")
        assert r1.headers.get("content-encoding") == "gzip"
        assert r1.json()["torrents"][0]["info_hash"] == h1
        assert gzip_calls == 1

        # 2. Second poll (unchanged): reuses pre-compressed gzip cache without calling gzip.compress again
        r2 = client.get("/downloads/torrents", headers={**AUTH_HEADERS, "Accept-Encoding": "gzip"})
        assert r2.status_code == 200
        assert r2.headers.get("etag") == etag1
        assert r2.headers.get("content-encoding") == "gzip"
        assert gzip_calls == 1

        # 3. Third poll with matching If-None-Match: 304 Not Modified
        r3 = client.get(
            "/downloads/torrents",
            headers={**AUTH_HEADERS, "Accept-Encoding": "gzip", "If-None-Match": etag1},
        )
        assert r3.status_code == 304
        assert r3.content == b""
        assert r3.headers.get("etag") == etag1
        assert "Accept-Encoding" in r3.headers.get("vary", "")
        assert gzip_calls == 1

        # 4. Fourth poll with weak + comma-separated If-None-Match: 304 Not Modified
        r4 = client.get(
            "/downloads/torrents",
            headers={**AUTH_HEADERS, "If-None-Match": f'"stale", W/{etag1}'},
        )
        assert r4.status_code == 304
        assert r4.headers.get("etag") == etag1

        # 5. Fifth poll after delta mutation: cache invalidated -> 200 OK with new ETag
        r5 = client.get(
            "/downloads/torrents",
            headers={**AUTH_HEADERS, "Accept-Encoding": "gzip", "If-None-Match": etag1},
        )
        assert r5.status_code == 200
        assert r5.headers.get("etag") != etag1
        assert r5.json()["torrents"][0]["progress"] == pytest.approx(0.99)
        assert gzip_calls == 2

    reset_download_client_state()


def test_build_cors_config_allows_if_none_match_and_exposes_etag() -> None:
    cfg = build_cors_config("https://ui.example.com", allow_credentials=True)
    assert "If-None-Match" in cfg["allow_headers"]
    assert "ETag" in cfg["expose_headers"]


@pytest.mark.asyncio
async def test_qb_and_tr_delta_pre_encode_fragments_off_event_loop_and_preserve_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from app.services.download_clients import sync_common
    from app.services.download_clients.qbittorrent import sync_state as qb_sync
    from app.services.download_clients.transmission import sync_state as tr_sync

    main_tid = threading.get_ident()
    qb_encode_tids: list[int] = []
    tr_encode_tids: list[int] = []
    real_encode = sync_common.encode_torrent_fragment_json

    def spy_qb_encode(torrent: dict[str, Any]) -> bytes:
        qb_encode_tids.append(threading.get_ident())
        return real_encode(torrent)

    def spy_tr_encode(torrent: dict[str, Any]) -> bytes:
        tr_encode_tids.append(threading.get_ident())
        return real_encode(torrent)

    # 1. qBittorrent: inline vs offloaded parity + fragments encoded off event loop
    h1, r1 = _make_qb_raw(1, name="One")
    h2, r2 = _make_qb_raw(2, name="Two")
    qb_inline = QbSessionState()
    qb_offload = QbSessionState()
    await _apply_full_sync_snapshot(qb_inline, {"torrents": {h1: dict(r1)}, "rid": 1}, offload=False)
    await _apply_full_sync_snapshot(qb_offload, {"torrents": {h1: dict(r1)}, "rid": 1}, offload=False)

    monkeypatch.setattr(qb_sync, "encode_torrent_fragment_json", spy_qb_encode)
    delta_qb = {"torrents": {h1: {"progress": 0.8}, h2: r2}, "rid": 2}
    await _apply_incremental_sync_delta(qb_inline, delta_qb, offload=False)
    qb_encode_tids.clear()
    await _apply_incremental_sync_delta(qb_offload, delta_qb, offload=True)
    assert qb_encode_tids
    assert all(tid != main_tid for tid in qb_encode_tids)
    assert qb_inline.sync_torrent_json_fragments == qb_offload.sync_torrent_json_fragments
    assert qb_inline.sync_normalized_torrents == qb_offload.sync_normalized_torrents

    # 2. Transmission: inline vs offloaded parity (including duplicate info_hash last-wins & label deltas)
    tr_inline = TransmissionSessionState()
    tr_offload = TransmissionSessionState()
    init_tr = [
        {**_make_tr_raw(1), "labels": ["movies", "hd"]},
        {**_make_tr_raw(2), "labels": ["tv"]},
    ]
    await _apply_tr_full_snapshot(tr_inline, init_tr, {}, offload=False)
    await _apply_tr_full_snapshot(tr_offload, init_tr, {}, offload=False)

    monkeypatch.setattr(tr_sync, "encode_torrent_fragment_json", spy_tr_encode)
    delta_tr = [
        {**_make_tr_raw(1), "percentDone": 0.5, "labels": ["movies"]},
        {**_make_tr_raw(1), "percentDone": 0.9, "labels": ["anime"]},  # duplicate info_hash -> last wins
        {**_make_tr_raw(3), "labels": ["tv", "4k"]},
    ]
    await _apply_tr_delta(tr_inline, delta_tr, None, {}, offload=False)
    tr_encode_tids.clear()
    await _apply_tr_delta(tr_offload, delta_tr, None, {}, offload=True)
    assert tr_encode_tids
    assert all(tid != main_tid for tid in tr_encode_tids)
    assert tr_inline.sync_torrent_json_fragments == tr_offload.sync_torrent_json_fragments
    assert tr_inline.sync_normalized_torrents == tr_offload.sync_normalized_torrents
    assert tr_inline.sync_label_counts == tr_offload.sync_label_counts
    assert tr_inline.cached_labels == tr_offload.cached_labels

    # 3. Stale sync_generation leaves Transmission state unmodified
    tr_offload.sync_generation = 5
    norm_before = dict(tr_offload.sync_normalized_torrents)
    frags_before = dict(tr_offload.sync_torrent_json_fragments)
    labels_before = dict(tr_offload.sync_label_counts)
    applied = await _apply_tr_delta(
        tr_offload,
        [{**_make_tr_raw(99), "labels": ["stale"]}],
        None,
        {},
        offload=True,
        expected_sync_generation=4,
    )
    assert applied is False
    assert tr_offload.sync_normalized_torrents == norm_before
    assert tr_offload.sync_torrent_json_fragments == frags_before
    assert tr_offload.sync_label_counts == labels_before


@pytest.mark.asyncio
async def test_ensure_cached_sync_json_offloads_fragment_assembly_at_threshold_and_stays_inline_below(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from app.services.download_clients import sync_common

    main_tid = threading.get_ident()
    assembly_tids: list[int] = []
    real_assemble = sync_common.assemble_torrents_response_json_from_fragments

    def spy_assemble(*args: Any, **kwargs: Any) -> bytes | None:
        assembly_tids.append(threading.get_ident())
        return real_assemble(*args, **kwargs)

    monkeypatch.setattr(sync_common, "assemble_torrents_response_json_from_fragments", spy_assemble)

    # Below threshold -> inline on event loop
    small_state = QbSessionState()
    small_torrents = dict(_make_qb_raw(i) for i in range(5))
    await _apply_full_sync_snapshot(small_state, {"torrents": small_torrents, "rid": 1}, offload=False)
    small_bytes = await sync_common.ensure_cached_sync_json(
        small_state,
        "qbittorrent",
        list(small_state.sync_normalized_torrents.values()),
        small_state.sync_telemetry,
        normalized_torrents=small_state.sync_normalized_torrents,
        fragments=small_state.sync_torrent_json_fragments,
    )
    assert assembly_tids == [main_tid]
    assert small_bytes == sync_common.encode_torrents_response_json(
        "qbittorrent",
        list(small_state.sync_normalized_torrents.values()),
        small_state.sync_telemetry,
    )

    # At threshold -> offloaded to worker thread with byte-identical output
    assembly_tids.clear()
    large_state = QbSessionState()
    large_torrents = dict(_make_qb_raw(i) for i in range(sync_common.JSON_ENCODE_OFFLOAD_MIN_ITEMS))
    await _apply_full_sync_snapshot(large_state, {"torrents": large_torrents, "rid": 1}, offload=False)
    large_bytes = await sync_common.ensure_cached_sync_json(
        large_state,
        "qbittorrent",
        list(large_state.sync_normalized_torrents.values()),
        large_state.sync_telemetry,
        normalized_torrents=large_state.sync_normalized_torrents,
        fragments=large_state.sync_torrent_json_fragments,
    )
    assert len(assembly_tids) == 1
    assert assembly_tids[0] != main_tid
    assert large_bytes == sync_common.encode_torrents_response_json(
        "qbittorrent",
        list(large_state.sync_normalized_torrents.values()),
        large_state.sync_telemetry,
    )
