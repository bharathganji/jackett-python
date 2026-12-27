import asyncio
import gzip
import json
import time
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import create_app
from app.api import indexers_http as indexers_http_module
from app.api.indexers_http import reset_indexers_http_cache
from app.api.routes import IndexerStatusItem, _serialize_indexers_response_json
from app.config import get_settings, reset_settings_cache
from app.services.cache import (
    DetailedIndexer,
    get_detailed_indexers_cache_generation,
    reset_cache_state,
    set_detailed_configured_indexers_in_cache,
    set_stale_fallback_indexers_in_memory,
)
from app.services.cpu_pool import close_cpu_pool, init_cpu_pool
from app.services.download_clients.http import _get_qb_session_state, _get_transmission_session_state
from app.services.download_clients.mutations import update_download_torrent_metadata
from app.services.download_clients.qbittorrent.actions import (
    _qb_update_metadata,
    _resolve_qb_partial_share_limit_groups,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    DownloadTorrentMetadataRequest,
    _QbSessionState,
    _TransmissionSessionState,
    _ValidatedItem,
)
from app.services.download_clients.sync_common import SYNC_JSON_OFFLOAD_MIN_BYTES
from app.services.download_clients.transmission.actions import _transmission_update_metadata
from app.services.download_clients.transmission.batch import _send_batch_transmission
from app.services.download_clients.transmission.probe import (
    _probe_transmission,
    _transmission_fetch_labels_best_effort,
)
from app.services.download_clients.transmission.sync_state import (
    _apply_tr_delta,
    _apply_tr_full_snapshot,
)
from app.services.jackett_client.indexers import (
    _decode_and_normalize_configured_indexers,
    _parse_indexer_caps,
    _parse_indexer_categories,
    _parse_indexer_subcategories,
    get_detailed_configured_indexers,
)
from app.services.jackett_client.pool import INVALID_RESPONSE_FORMAT
from tests.conftest import (
    TEST_APP_AUTH_TOKEN,
    make_qb_cfg,
    make_tr_cfg,
    mock_async_client,
    wait_event,
)

AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}


# ---------------------------------------------------------------------------
# 1. Transmission probe label reuse & singleflight fallback
# ---------------------------------------------------------------------------


def _make_tr_raw_torrent(tid: int, labels: list[str]) -> dict[str, Any]:
    return {
        "id": tid,
        "hashString": f"{tid:040x}",
        "name": f"Torrent {tid}",
        "status": 4,
        "percentDone": 0.5,
        "totalSize": 1000,
        "rateDownload": 0,
        "rateUpload": 0,
        "eta": -1,
        "labels": labels,
        "downloadDir": "/downloads",
        "uploadRatio": 0.0,
        "secondsSeeding": 0,
        "peersSendingToUs": 0,
        "peersGettingFromUs": 0,
        "addedDate": 1700000000,
        "error": 0,
        "errorString": "",
    }


@pytest.mark.asyncio
async def test_transmission_labels_warm_sync_reuse_skips_torrent_get() -> None:
    cfg = make_tr_cfg()
    state = _get_transmission_session_state(cfg)
    state.session_id = "sid-1"
    state.rpc_version = 17

    await _apply_tr_full_snapshot(
        state,
        [_make_tr_raw_torrent(1, ["  movies ", "hd"]), _make_tr_raw_torrent(2, ["hd", "anime", "  "])],
        {},
        offload=False,
    )
    assert state.cached_labels == ["anime", "hd", "movies"]
    assert state.labels_cached_until > time.monotonic()

    rpc_methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        method = body.get("method", "")
        rpc_methods.append(method)
        if method == "session-get":
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {"rpc-version": 17, "download-dir": "/downloads", "download-dir-free-space": 4096},
                },
            )
        raise AssertionError(f"Unexpected RPC method: {method}")

    async with mock_async_client(handler) as client:
        with patch("app.services.download_clients.transmission.probe._acquire_download_http_client") as mock_acquire:
            mock_acquire.return_value.__aenter__ = AsyncMock(return_value=client)
            mock_acquire.return_value.__aexit__ = AsyncMock(return_value=None)
            labels = await _transmission_fetch_labels_best_effort(cfg, state, 5.0)
            assert labels == ["anime", "hd", "movies"]

            # Delta sync updates cached labels on torrent add/removal
            await _apply_tr_delta(
                state,
                [_make_tr_raw_torrent(3, ["z-tag"])],
                [1],
                {},
                offload=False,
            )
            labels_after_delta = await _transmission_fetch_labels_best_effort(cfg, state, 5.0)
            assert labels_after_delta == ["anime", "hd", "z-tag"]

            # Warm sync_normalized_torrents reuse even when labels_cached_until was reset to 0.0
            state.labels_cached_until = 0.0
            labels_from_sync = await _transmission_fetch_labels_best_effort(cfg, state, 5.0)
            assert labels_from_sync == ["anime", "hd", "z-tag"]

            # _probe_transmission skips warm_parallel torrent-get when fresh labels exist
            info = await _probe_transmission(cfg, 5.0)

    assert info.reachable is True
    assert info.available_tags == ["anime", "hd", "z-tag"]
    assert rpc_methods == ["session-get"]


@pytest.mark.asyncio
async def test_transmission_labels_singleflight_coalesces_five_concurrent_callers() -> None:
    cfg = make_tr_cfg()
    state = _TransmissionSessionState(session_id="sid-cold", rpc_version=17)
    started = asyncio.Event()
    release = asyncio.Event()
    rpc_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal rpc_count
        body = json.loads(request.content)
        assert body["method"] == "torrent-get"
        rpc_count += 1
        started.set()
        await wait_event(release)
        return httpx.Response(
            200,
            json={
                "result": "success",
                "arguments": {"torrents": [{"labels": ["  beta", "alpha"]}, {"labels": ["alpha", ""]}]},
            },
        )

    async with mock_async_client(handler) as client:
        with patch("app.services.download_clients.transmission.probe._acquire_download_http_client") as mock_acquire:
            mock_acquire.return_value.__aenter__ = AsyncMock(return_value=client)
            mock_acquire.return_value.__aexit__ = AsyncMock(return_value=None)
            tasks = [asyncio.create_task(_transmission_fetch_labels_best_effort(cfg, state, 5.0)) for _ in range(5)]
            await wait_event(started)
            release.set()
            results = await asyncio.gather(*tasks)

    assert rpc_count == 1
    assert all(res == ["alpha", "beta"] for res in results)
    # Each caller gets its own list copy
    assert results[0] is not results[1]


@pytest.mark.asyncio
async def test_transmission_labels_offloads_large_payload_to_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = make_tr_cfg()
    state = _TransmissionSessionState(session_id="sid-large", rpc_version=17)
    large_torrents = [{"labels": [f"tag-{i:04d}"]} for i in range(3000)]
    payload_bytes = json.dumps({"result": "success", "arguments": {"torrents": large_torrents}}).encode("utf-8")
    assert len(payload_bytes) >= SYNC_JSON_OFFLOAD_MIN_BYTES

    to_thread_calls = 0
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    async with mock_async_client(lambda _req: httpx.Response(200, content=payload_bytes)) as client:
        with patch("app.services.download_clients.transmission.probe._acquire_download_http_client") as mock_acquire:
            mock_acquire.return_value.__aenter__ = AsyncMock(return_value=client)
            mock_acquire.return_value.__aexit__ = AsyncMock(return_value=None)
            labels = await _transmission_fetch_labels_best_effort(cfg, state, 5.0)

    assert to_thread_calls == 1
    assert len(labels) == 3000
    assert labels[0] == "tag-0000"
    assert labels[-1] == "tag-2999"


@pytest.mark.asyncio
async def test_transmission_labels_invalidation_on_edit_and_batch_add() -> None:
    cfg = make_tr_cfg()
    state = _get_transmission_session_state(cfg)
    state.session_id = "sid-inv"
    state.rpc_version = 17
    await _apply_tr_full_snapshot(state, [_make_tr_raw_torrent(1, ["old-tag"])], {}, offload=False)
    assert state.labels_cached_until > time.monotonic()

    def edit_handler(request: httpx.Request) -> httpx.Response:
        method = json.loads(request.content)["method"]
        if method == "torrent-get":
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {"torrents": [{"hashString": "a" * 40, "labels": ["old-tag"]}]},
                },
            )
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    async with mock_async_client(edit_handler) as client:
        with patch("app.services.download_clients.transmission.actions._acquire_download_http_client") as mock_acquire:
            mock_acquire.return_value.__aenter__ = AsyncMock(return_value=client)
            mock_acquire.return_value.__aexit__ = AsyncMock(return_value=None)
            await _transmission_update_metadata(
                cfg,
                ["a" * 40],
                add_tags=["new-tag"],
                remove_tags=None,
                save_path=None,
                timeout=5.0,
            )

    assert state.labels_cached_until == 0.0
    assert state.sync_initialized is False

    # Re-populate warm cache, then perform labeled batch add
    await _apply_tr_full_snapshot(state, [_make_tr_raw_torrent(1, ["old-tag"])], {}, offload=False)
    assert state.labels_cached_until > time.monotonic()

    def batch_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"result": "success", "arguments": {"torrent-added": {"id": 2, "hashString": "b" * 40}}},
        )

    item = _ValidatedItem(
        index=0,
        id="1",
        title="Test",
        info_hash="b" * 40,
        magnet_uri=f"magnet:?xt=urn:btih:{'b' * 40}",
        download_url=None,
    )
    async with mock_async_client(batch_handler) as client:
        with patch("app.services.download_clients.transmission.batch._acquire_download_http_client") as mock_acquire:
            mock_acquire.return_value.__aenter__ = AsyncMock(return_value=client)
            mock_acquire.return_value.__aexit__ = AsyncMock(return_value=None)
            await _send_batch_transmission(cfg, [item], ["batch-tag"], False, None, get_settings())

    assert state.labels_cached_until == 0.0
    assert state.sync_initialized is False


# ---------------------------------------------------------------------------
# 2. qBittorrent metadata write concurrency & warm sync reuse
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_metadata_bounds_write_concurrency_and_preserves_chained_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("DOWNLOAD_BATCH_CONCURRENCY", "4")
    reset_settings_cache()

    cfg = make_qb_cfg(username="", password="")
    hashes = [f"{i:040x}" for i in range(100)]

    active_posts = 0
    peak_posts = 0
    cat_loc_order: list[str] = []
    tag_order: list[str] = []
    info_get_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active_posts, peak_posts, info_get_count
        path = request.url.path
        if path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if path == "/api/v2/torrents/info":
            info_get_count += 1
            return httpx.Response(200, json=[])
        active_posts += 1
        peak_posts = max(peak_posts, active_posts)
        try:
            await asyncio.sleep(0)
            if path in ("/api/v2/torrents/setCategory", "/api/v2/torrents/setLocation"):
                cat_loc_order.append(path)
            if path in ("/api/v2/torrents/addTags", "/api/v2/torrents/removeTags"):
                tag_order.append(path)
            return httpx.Response(200, text="")
        finally:
            active_posts -= 1

    async with mock_async_client(handler) as client:
        state = _get_qb_session_state(cfg, client)
        state.authenticated = True
        state.sync_initialized = True
        state.sync_updated_at = time.monotonic()
        state.sync_raw_torrents = {
            h: {"hash": h, "ratio_limit": 1.0, "seeding_time_limit": idx + 1} for idx, h in enumerate(hashes)
        }

        with patch("app.services.download_clients.qbittorrent.actions._acquire_download_http_client") as mock_acquire:
            mock_acquire.return_value.__aenter__ = AsyncMock(return_value=client)
            mock_acquire.return_value.__aexit__ = AsyncMock(return_value=None)
            req = DownloadTorrentMetadataRequest(
                client_id="qbittorrent",
                hashes=hashes,
                category="movies",
                save_path=None,
                add_tags=["shared", "keep"],
                remove_tags=["shared"],
                ratio_limit=2.0,
            )
            resp = await update_download_torrent_metadata(req)

    assert resp.success is True
    assert info_get_count == 0
    assert 1 < peak_posts <= 4
    assert tag_order == ["/api/v2/torrents/addTags", "/api/v2/torrents/removeTags"]
    assert cat_loc_order == ["/api/v2/torrents/setCategory"]


@pytest.mark.asyncio
async def test_qb_partial_share_limits_chunks_25_and_handles_invalid_cache_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = make_qb_cfg()
    hashes = [f"{i:040x}" for i in range(60)]
    state = _QbSessionState(
        authenticated=True,
        sync_initialized=True,
        sync_updated_at=time.monotonic(),
        sync_raw_torrents={
            # Hash 0 is valid (warm hit, uppercase key tests case-insensitivity)
            hashes[0].upper(): {"hash": hashes[0].upper(), "ratio_limit": 1.5, "seeding_time_limit": 60},
            # Hash 1 has invalid seeding_time_limit -> treated as cache miss
            hashes[1]: {"hash": hashes[1], "ratio_limit": 1.5, "seeding_time_limit": "bad"},
        },
    )

    chunk_sizes: list[int] = []
    decode_calls = 0

    from app.services.download_clients import sync_common

    real_decode = sync_common.decode_json_bytes

    async def spy_decode(content: bytes, *, min_bytes: int = SYNC_JSON_OFFLOAD_MIN_BYTES) -> Any:
        nonlocal decode_calls
        decode_calls += 1
        return await real_decode(content, min_bytes=min_bytes)

    monkeypatch.setattr("app.services.download_clients.qbittorrent.metadata_helpers.decode_json_bytes", spy_decode)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v2/torrents/info"
        req_hashes = request.url.params["hashes"].split("|")
        chunk_sizes.append(len(req_hashes))
        assert len(req_hashes) <= 25
        return httpx.Response(
            200,
            json=[{"hash": h, "ratio_limit": 1.0, "seeding_time_limit": 120} for h in req_hashes],
        )

    async with mock_async_client(handler) as client:
        groups = await _resolve_qb_partial_share_limit_groups(
            client,
            cfg,
            state,
            hashes,
            "|".join(hashes),
            ratio_limit=2.0,
            seeding_time_limit=None,
            timeout=5.0,
            deadline=time.monotonic() + 5.0,
            semaphore=asyncio.Semaphore(5),
        )

    # 59 missing hashes -> chunks of 25, 25, 9
    assert sorted(chunk_sizes) == [9, 25, 25]
    assert decode_calls == 3
    by_seed = {seed: h_str.split("|") for h_str, _ratio, seed in groups}
    assert by_seed[60] == [hashes[0]]
    assert len(by_seed[120]) == 59


@pytest.mark.asyncio
async def test_qb_metadata_fail_fast_cancels_pending_writes() -> None:
    cfg = make_qb_cfg()
    hashes = [f"{i:040x}" for i in range(12)]
    started_posts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal started_posts
        if request.url.path == "/api/v2/torrents/setShareLimits":
            started_posts += 1
            if started_posts == 1:
                return httpx.Response(500, text="boom")
            await asyncio.sleep(10)
            return httpx.Response(200, text="")
        return httpx.Response(200, text="")

    async with mock_async_client(handler) as client:
        state = _get_qb_session_state(cfg, client)
        state.authenticated = True
        state.sync_initialized = True
        state.sync_updated_at = time.monotonic()
        state.sync_raw_torrents = {
            h: {"hash": h, "ratio_limit": 1.0, "seeding_time_limit": idx + 1} for idx, h in enumerate(hashes)
        }
        with patch("app.services.download_clients.qbittorrent.actions._acquire_download_http_client") as mock_acquire:
            mock_acquire.return_value.__aenter__ = AsyncMock(return_value=client)
            mock_acquire.return_value.__aexit__ = AsyncMock(return_value=None)
            with pytest.raises(DownloadClientUpstreamError) as exc_info:
                await asyncio.wait_for(
                    _qb_update_metadata(
                        cfg,
                        hashes,
                        category=None,
                        add_tags=None,
                        remove_tags=None,
                        save_path=None,
                        ratio_limit=2.0,
                        timeout=5.0,
                        concurrency=2,
                    ),
                    timeout=5.0,
                )

    assert exc_info.value.status_code == 502
    assert started_posts <= 3


@pytest.mark.asyncio
async def test_qb_metadata_back_to_back_partial_edits_preserve_both_limits() -> None:
    cfg = make_qb_cfg()
    h = "a" * 40
    posted_share_limits: list[dict[str, str]] = []
    info_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal info_calls
        if request.url.path == "/api/v2/torrents/info":
            info_calls += 1
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/setShareLimits":
            form = dict(httpx.QueryParams(request.content.decode("utf-8")))
            posted_share_limits.append(form)
            return httpx.Response(200, text="")
        return httpx.Response(200, text="")

    async with mock_async_client(handler) as client:
        state = _get_qb_session_state(cfg, client)
        state.authenticated = True
        state.sync_initialized = True
        state.sync_updated_at = time.monotonic()
        state.sync_raw_torrents = {h: {"hash": h, "ratio_limit": 1.0, "seeding_time_limit": 60}}

        with patch("app.services.download_clients.qbittorrent.actions._acquire_download_http_client") as mock_acquire:
            mock_acquire.return_value.__aenter__ = AsyncMock(return_value=client)
            mock_acquire.return_value.__aexit__ = AsyncMock(return_value=None)
            await _qb_update_metadata(
                cfg,
                [h],
                category=None,
                add_tags=None,
                remove_tags=None,
                save_path=None,
                ratio_limit=2.5,
                timeout=5.0,
            )
            await _qb_update_metadata(
                cfg,
                [h],
                category=None,
                add_tags=None,
                remove_tags=None,
                save_path=None,
                seeding_time_limit=180,
                timeout=5.0,
            )

    assert info_calls == 0
    assert posted_share_limits == [
        {"hashes": h, "ratioLimit": "2.5", "seedingTimeLimit": "60"},
        {"hashes": h, "ratioLimit": "2.5", "seedingTimeLimit": "180"},
    ]
    assert state.sync_raw_torrents[h]["ratio_limit"] == 2.5
    assert state.sync_raw_torrents[h]["seeding_time_limit"] == 180


# ---------------------------------------------------------------------------
# 3. Fuse Jackett indexer JSON decoding and single-pass normalization
# ---------------------------------------------------------------------------


def test_single_pass_indexer_caps_exact_parity_with_edge_cases() -> None:
    caps: list[Any] = [
        {"ID": 2000, "Name": "Movies"},
        {"id": "2040", "name": "Movies/HD"},
        {"ID": 2040, "Name": "Duplicate Should Be Ignored"},
        {"ID": "5000", "Name": "TV"},
        {"ID": "not-a-number", "Name": "Weird"},
        {"ID": 0, "Name": "Zero"},
        {"ID": -5, "Name": "Negative"},
        {"ID": True, "Name": "BoolId"},
        {"ID": 3000, "Name": "   "},
        {"ID": "  ", "Name": "EmptyId"},
        "not-a-dict",
        {"ID": 99999, "Name": "Custom High"},
    ]
    categories, subcategories = _parse_indexer_caps(caps)
    assert categories == _parse_indexer_categories(caps)
    assert subcategories == _parse_indexer_subcategories(caps)
    assert categories == ["Movies", "TV", "Other"]
    assert subcategories == [
        {"id": 2000, "name": "Movies", "group": "Movies"},
        {"id": 2040, "name": "Movies/HD", "group": "Movies"},
        {"id": 5000, "name": "TV", "group": "TV"},
        {"id": 99999, "name": "Custom High", "group": "Other"},
    ]
    assert _parse_indexer_caps(None) == ([], [])
    assert _parse_indexer_caps("bad") == ([], [])


def _make_raw_jackett_indexer(idx: int, caps_count: int = 5) -> dict[str, Any]:
    return {
        "id": f"idx-{idx}",
        "name": f"Indexer {idx}",
        "type": "public",
        "configured": True,
        "site_link": f"https://indexer-{idx}.example.test",
        "last_error": "",
        "language": "en-US",
        "description": f"Desc {idx}",
        "tags": ["freeleech", "hd"],
        "caps": [{"ID": 2000 + c, "Name": f"Movies/Sub{c}"} for c in range(caps_count)],
    }


@pytest.mark.asyncio
async def test_get_detailed_configured_indexers_dispatches_fused_worker_by_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "2")
    monkeypatch.setenv("JACKETT_JSON_PROCESS_POOL_MIN_BYTES", "512")
    reset_settings_cache()

    small_payload = json.dumps([_make_raw_jackett_indexer(1, caps_count=1)]).encode("utf-8")
    large_payload = json.dumps([_make_raw_jackett_indexer(i, caps_count=5) for i in range(10)]).encode("utf-8")
    assert len(small_payload) < 512 < len(large_payload)

    pool_calls: list[Any] = []

    async def spy_pool(fn: Any, *args: Any, **_kwargs: Any) -> Any:
        pool_calls.append(fn)
        return fn(*args)

    with patch("app.services.jackett_client.indexers.run_in_cpu_pool_with_fallback", side_effect=spy_pool):
        # Below threshold: inline
        async with mock_async_client(lambda _r: httpx.Response(200, content=small_payload)) as client:
            small_res = await get_detailed_configured_indexers("cookie=1", client=client)
        assert len(small_res) == 1
        assert pool_calls == []

        # Above threshold: dispatched to fused worker
        async with mock_async_client(lambda _r: httpx.Response(200, content=large_payload)) as client:
            large_res = await get_detailed_configured_indexers("cookie=1", client=client)
        assert len(large_res) == 10
        assert pool_calls == [_decode_and_normalize_configured_indexers]

        # Malformed JSON -> HTTP 500
        async with mock_async_client(lambda _r: httpx.Response(200, content=b"{bad" * 200)) as client:
            with pytest.raises(HTTPException) as exc_bad:
                await get_detailed_configured_indexers("cookie=1", client=client)
        assert exc_bad.value.status_code == 500
        assert exc_bad.value.detail == INVALID_RESPONSE_FORMAT

        # Non-list JSON -> HTTP 500
        non_list = json.dumps({"not": "a list", "pad": "x" * 600}).encode("utf-8")
        async with mock_async_client(lambda _r: httpx.Response(200, content=non_list)) as client:
            with pytest.raises(HTTPException) as exc_obj:
                await get_detailed_configured_indexers("cookie=1", client=client)
        assert exc_obj.value.status_code == 500
        assert exc_obj.value.detail == INVALID_RESPONSE_FORMAT


@pytest.mark.asyncio
async def test_get_detailed_configured_indexers_process_pool_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "1")
    monkeypatch.setenv("JACKETT_JSON_PROCESS_POOL_MIN_BYTES", "1024")
    reset_settings_cache()

    raw_payload = json.dumps([_make_raw_jackett_indexer(i, caps_count=20) for i in range(50)]).encode("utf-8")
    init_cpu_pool()
    try:
        async with mock_async_client(lambda _r: httpx.Response(200, content=raw_payload)) as client:
            result = await get_detailed_configured_indexers("cookie=1", client=client)
    finally:
        close_cpu_pool()

    assert len(result) == 50
    assert result[0]["id"] == "idx-0"
    assert result[0]["categories"] == ["Movies"]
    assert len(result[0].get("subcategories", [])) == 20


# ---------------------------------------------------------------------------
# 4. Cache serialized and gzipped GET /indexers payload with ETag and 304
# ---------------------------------------------------------------------------


def _sample_detailed_indexers(count: int = 10) -> list[DetailedIndexer]:
    return [
        {
            "id": f"idx-{i}",
            "name": f"Indexer {i}",
            "type": "public",
            "last_error": "",
            "site_link": f"https://idx-{i}.example.test",
            "categories": ["Movies", "TV"],
            "subcategories": [{"id": 2000 + j, "name": f"Movies/Sub{j}", "group": "Movies"} for j in range(10)],
            "tags": ["hd"],
            "language": "en-US",
            "description": f"Description for indexer {i}",
        }
        for i in range(count)
    ]


def test_get_indexers_caches_json_and_gzip_with_etag_and_304(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GZIP_ENABLED", "true")
    monkeypatch.setenv("GZIP_MIN_BYTES", "100")
    reset_settings_cache()
    reset_indexers_http_cache()

    indexers = _sample_detailed_indexers(10)
    set_detailed_configured_indexers_in_cache(indexers)

    validate_calls = 0
    real_validate = IndexerStatusItem.model_validate

    def spy_validate(obj: Any, *args: Any, **kwargs: Any) -> IndexerStatusItem:
        nonlocal validate_calls
        validate_calls += 1
        return real_validate(obj, *args, **kwargs)

    gzip_calls = 0
    real_gzip_compress = gzip.compress

    def spy_gzip(data: bytes, *args: Any, **kwargs: Any) -> bytes:
        nonlocal gzip_calls
        gzip_calls += 1
        return real_gzip_compress(data, *args, **kwargs)

    local_app = create_app()
    # Verify OpenAPI schema keeps IndexersResponse $ref
    schema = local_app.openapi()
    indexers_ref = schema["paths"]["/indexers"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
        "$ref"
    ]
    assert indexers_ref == "#/components/schemas/IndexersResponse"

    with TestClient(local_app) as client:
        with (
            patch.object(IndexerStatusItem, "model_validate", side_effect=spy_validate),
            patch("app.api.indexers_http.gzip.compress", side_effect=spy_gzip),
        ):
            r1 = client.get("/indexers", headers={**AUTH_HEADERS, "Accept-Encoding": "gzip"})
            assert r1.status_code == 200
            etag = r1.headers.get("etag")
            assert etag is not None and etag.startswith('"') and etag.endswith('"')
            assert "Accept-Encoding" in r1.headers.get("vary", "")
            assert r1.headers.get("content-encoding") == "gzip"
            assert validate_calls == 10
            assert gzip_calls == 1

            # Second warm-cache request reuses cached JSON and cached gzip
            r2 = client.get("/indexers", headers={**AUTH_HEADERS, "Accept-Encoding": "gzip"})
            assert r2.status_code == 200
            assert r2.headers.get("etag") == etag
            assert r2.json() == r1.json()
            assert validate_calls == 10
            assert gzip_calls == 1

            # Conditional request with matching strong and weak ETag returns 304 with empty body
            r3 = client.get("/indexers", headers={**AUTH_HEADERS, "If-None-Match": etag})
            assert r3.status_code == 304
            assert r3.content == b""
            assert r3.headers.get("etag") == etag
            assert "Accept-Encoding" in r3.headers.get("vary", "")

            r4 = client.get("/indexers", headers={**AUTH_HEADERS, "If-None-Match": f"W/{etag}"})
            assert r4.status_code == 304
            assert r4.content == b""


def test_get_indexers_circuit_breaker_invalidation_and_open_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "60")
    reset_settings_cache()
    reset_indexers_http_cache()

    set_detailed_configured_indexers_in_cache(_sample_detailed_indexers(2))
    local_app = create_app()

    with TestClient(local_app) as client:
        cb = local_app.state.app_state.circuit_breaker
        r0 = client.get("/indexers", headers=AUTH_HEADERS)
        assert r0.status_code == 200
        etag0 = r0.headers["etag"]
        assert r0.json()["indexers"][0]["consecutive_failures"] == 0

        # Single failure bumps generation and invalidates cached payload
        cb.record_failure("idx-0")
        r1 = client.get("/indexers", headers=AUTH_HEADERS)
        assert r1.status_code == 200
        assert r1.headers["etag"] != etag0
        assert r1.json()["indexers"][0]["consecutive_failures"] == 1
        assert r1.json()["indexers"][0]["circuit_state"] == "closed"

        # Second failure opens circuit -> payload cache bypassed for live ticking cooldown
        now_box = [1000.0]
        monkeypatch.setattr("app.services.resilience.time.monotonic", lambda: now_box[0])
        cb.record_failure("idx-0")
        assert cb.has_open_circuit() is True

        r_open_1 = client.get("/indexers", headers=AUTH_HEADERS)
        assert r_open_1.json()["indexers"][0]["circuit_state"] == "open"
        assert r_open_1.json()["indexers"][0]["cooldown_remaining_s"] == 60.0

        now_box[0] = 1015.0
        r_open_2 = client.get("/indexers", headers=AUTH_HEADERS)
        assert r_open_2.json()["indexers"][0]["cooldown_remaining_s"] == 45.0

        # Recovery restores closed state
        cb.record_success("idx-0")
        assert cb.has_open_circuit() is False
        r_closed = client.get("/indexers", headers=AUTH_HEADERS)
        assert r_closed.json()["indexers"][0]["circuit_state"] == "closed"
        assert r_closed.json()["indexers"][0]["consecutive_failures"] == 0


def test_get_indexers_cache_invalidation_and_patched_loader_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_indexers_http_cache()
    gen_start = get_detailed_indexers_cache_generation()
    set_detailed_configured_indexers_in_cache(_sample_detailed_indexers(2))
    assert get_detailed_indexers_cache_generation() > gen_start

    local_app = create_app()
    with TestClient(local_app) as client:
        r1 = client.get("/indexers", headers=AUTH_HEADERS)
        etag1 = r1.headers["etag"]
        assert r1.json()["total"] == 2

        # Cache update invalidates snapshot and changes ETag
        set_detailed_configured_indexers_in_cache(_sample_detailed_indexers(3))
        r2 = client.get("/indexers", headers=AUTH_HEADERS)
        assert r2.json()["total"] == 3
        assert r2.headers["etag"] != etag1

        # Stale fallback update increments generation
        gen_before_stale = get_detailed_indexers_cache_generation()
        reset_cache_state()
        assert get_detailed_indexers_cache_generation() > gen_before_stale
        set_stale_fallback_indexers_in_memory(_sample_detailed_indexers(1), 30.0)
        r3 = client.get("/indexers", headers=AUTH_HEADERS)
        assert r3.json()["total"] == 1

        # Test-patched load_detailed_indexers bypasses cached payload safely
        patched_list = _sample_detailed_indexers(4)
        with patch("app.api.routes.load_detailed_indexers", new=AsyncMock(return_value=patched_list)):
            r4 = client.get("/indexers", headers=AUTH_HEADERS)
        assert r4.json()["total"] == 4


def test_get_indexers_offloads_large_gzip_to_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GZIP_ENABLED", "true")
    monkeypatch.setenv("GZIP_MIN_BYTES", "500")
    reset_settings_cache()
    reset_indexers_http_cache()

    # Build > 65,536 bytes of JSON
    set_detailed_configured_indexers_in_cache(_sample_detailed_indexers(120))
    to_thread_fns: list[Any] = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        to_thread_fns.append(fn)
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr("app.api.indexers_http.asyncio.to_thread", spy_to_thread)

    local_app = create_app()
    with TestClient(local_app) as client:
        r = client.get("/indexers", headers={**AUTH_HEADERS, "Accept-Encoding": "gzip"})
        assert r.status_code == 200
        assert r.headers.get("content-encoding") == "gzip"
        assert r.json()["total"] == 120

    assert gzip.compress in to_thread_fns


def test_circuit_breaker_healthy_record_success_preserves_generation_and_http_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GZIP_ENABLED", "true")
    monkeypatch.setenv("GZIP_MIN_BYTES", "100")
    reset_settings_cache()
    reset_indexers_http_cache()

    indexers = _sample_detailed_indexers(15)
    set_detailed_configured_indexers_in_cache(indexers)

    validate_calls = 0
    real_validate = IndexerStatusItem.model_validate

    def spy_validate(obj: Any, *args: Any, **kwargs: Any) -> IndexerStatusItem:
        nonlocal validate_calls
        validate_calls += 1
        return real_validate(obj, *args, **kwargs)

    gzip_calls = 0
    real_gzip = gzip.compress

    def spy_gzip(data: bytes, *args: Any, **kwargs: Any) -> bytes:
        nonlocal gzip_calls
        gzip_calls += 1
        return real_gzip(data, *args, **kwargs)

    local_app = create_app()
    with TestClient(local_app) as client:
        cb = local_app.state.app_state.circuit_breaker
        with (
            patch.object(IndexerStatusItem, "model_validate", side_effect=spy_validate),
            patch("app.api.indexers_http.gzip.compress", side_effect=spy_gzip),
        ):
            r_warmup = client.get("/indexers", headers={**AUTH_HEADERS, "Accept-Encoding": "gzip"})
            assert r_warmup.status_code == 200
            etag = r_warmup.headers["etag"]
            gen_after_warmup = cb.generation
            assert validate_calls == 15
            assert gzip_calls == 1

            # Interleaved healthy record_success calls on absent circuits do not create state or bump generation
            for i in range(10):
                cb.record_success(f"idx-{i}")
                assert f"idx-{i}" not in cb._states
                assert cb.generation == gen_after_warmup

                r = client.get("/indexers", headers={**AUTH_HEADERS, "Accept-Encoding": "gzip"})
                assert r.status_code == 200
                assert r.headers["etag"] == etag

            # 100% post-warmup cache hits: no additional validations or gzip compressions
            assert validate_calls == 15
            assert gzip_calls == 1

            # Conditional request still returns 304 after healthy searches
            r_304 = client.get("/indexers", headers={**AUTH_HEADERS, "If-None-Match": etag})
            assert r_304.status_code == 304

            # After a failure + recovery, the entry exists in clean closed state; further record_success is a no-op
            cb.record_failure("idx-0")
            cb.record_success("idx-0")
            gen_after_recovery = cb.generation
            r_post_recovery = client.get("/indexers", headers={**AUTH_HEADERS, "Accept-Encoding": "gzip"})
            assert r_post_recovery.status_code == 200
            etag_post_recovery = r_post_recovery.headers["etag"]
            gzip_after_recovery = gzip_calls

            cb.record_success("idx-0")
            assert cb.generation == gen_after_recovery
            r_post_noop = client.get("/indexers", headers={**AUTH_HEADERS, "Accept-Encoding": "gzip"})
            assert r_post_noop.status_code == 200
            assert r_post_noop.headers["etag"] == etag_post_recovery
            assert gzip_calls == gzip_after_recovery
            # Base payload cache was reused across recovery too
            assert validate_calls == 15


def test_circuit_breaker_state_transitions_increment_generation_and_invalidate_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "30")
    reset_settings_cache()
    reset_indexers_http_cache()

    set_detailed_configured_indexers_in_cache(_sample_detailed_indexers(3))
    now_box = [500.0]
    monkeypatch.setattr("app.services.resilience.time.monotonic", lambda: now_box[0])

    local_app = create_app()
    with TestClient(local_app) as client:
        cb = local_app.state.app_state.circuit_breaker
        r0 = client.get("/indexers", headers=AUTH_HEADERS)
        etag0 = r0.headers["etag"]
        gen0 = cb.generation

        # 1. Failure increments generation and invalidates HTTP snapshot
        cb.record_failure("idx-0")
        assert cb.generation == gen0 + 1
        r1 = client.get("/indexers", headers=AUTH_HEADERS)
        assert r1.headers["etag"] != etag0
        assert r1.json()["indexers"][0]["consecutive_failures"] == 1

        # 2. Open transition increments generation
        gen1 = cb.generation
        cb.record_failure("idx-0")
        assert cb.generation == gen1 + 1
        assert cb.has_open_circuit() is True
        r_open = client.get("/indexers", headers=AUTH_HEADERS)
        assert r_open.json()["indexers"][0]["circuit_state"] == "open"
        assert r_open.json()["indexers"][0]["cooldown_remaining_s"] == 30.0

        # 3. Half-open probe increments generation and invalidates snapshot
        now_box[0] = 531.0
        gen_open = cb.generation
        assert cb.allow_request("idx-0") is True
        assert cb.generation == gen_open + 1
        assert cb.has_open_circuit() is False
        r_half_open = client.get("/indexers", headers=AUTH_HEADERS)
        etag_half_open = r_half_open.headers["etag"]
        assert r_half_open.json()["indexers"][0]["circuit_state"] == "half_open"

        # 4. Recovery from half-open probe increments generation and invalidates snapshot immediately
        gen_half_open = cb.generation
        cb.record_success("idx-0")
        assert cb.generation == gen_half_open + 1
        r_recovered = client.get("/indexers", headers=AUTH_HEADERS)
        assert r_recovered.headers["etag"] != etag_half_open
        assert r_recovered.json()["indexers"][0]["circuit_state"] == "closed"
        assert r_recovered.json()["indexers"][0]["consecutive_failures"] == 0


def test_open_circuit_polling_reuses_cached_base_payload_without_mutating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "60")
    reset_settings_cache()
    reset_indexers_http_cache()

    indexers = _sample_detailed_indexers(20)
    # Include a None optional field to verify exclude_none=True byte parity
    indexers[0]["description"] = None
    set_detailed_configured_indexers_in_cache(indexers)

    now_box = [2000.0]
    monkeypatch.setattr("app.services.resilience.time.monotonic", lambda: now_box[0])

    validate_calls = 0
    real_validate = IndexerStatusItem.model_validate

    def spy_validate(obj: Any, *args: Any, **kwargs: Any) -> IndexerStatusItem:
        nonlocal validate_calls
        validate_calls += 1
        return real_validate(obj, *args, **kwargs)

    local_app = create_app()
    with TestClient(local_app) as client:
        cb = local_app.state.app_state.circuit_breaker
        cb.record_failure("idx-0")
        cb.record_failure("idx-0")
        assert cb.has_open_circuit() is True

        with patch.object(IndexerStatusItem, "model_validate", side_effect=spy_validate):
            r1 = client.get("/indexers", headers=AUTH_HEADERS)
            assert r1.status_code == 200
            assert r1.json()["indexers"][0]["circuit_state"] == "open"
            assert r1.json()["indexers"][0]["cooldown_remaining_s"] == 60.0
            assert "description" not in r1.json()["indexers"][0]
            assert validate_calls == 20

            # Byte-for-byte parity with direct Pydantic serialization
            expected_bytes_1 = _serialize_indexers_response_json(indexers, cb)
            assert r1.content == expected_bytes_1
            # Reset spy count after direct reference comparison call
            validate_calls = 20

            # Advance monotonic time and poll again: live cooldown ticks down without re-validating
            now_box[0] = 2015.0
            r2 = client.get("/indexers", headers=AUTH_HEADERS)
            assert r2.status_code == 200
            assert r2.json()["indexers"][0]["cooldown_remaining_s"] == 45.0
            assert r2.headers["etag"] != r1.headers["etag"]
            assert validate_calls == 20

            now_box[0] = 2050.0
            r3 = client.get("/indexers", headers=AUTH_HEADERS)
            assert r3.status_code == 200
            assert r3.json()["indexers"][0]["cooldown_remaining_s"] == 10.0
            assert validate_calls == 20

            # Cached base dicts must never be mutated in place by open-circuit merges
            cached_base = indexers_http_module._cached_base_indexers_payload
            assert cached_base is not None
            assert cached_base.base_items[0]["circuit_state"] == "closed"
            assert cached_base.base_items[0]["cooldown_remaining_s"] == 0.0
            assert cached_base.base_items[0]["consecutive_failures"] == 0

            # New catalog cache generation triggers exactly one validation pass for the new generation
            updated_indexers = _sample_detailed_indexers(5)
            set_detailed_configured_indexers_in_cache(updated_indexers)
            r4 = client.get("/indexers", headers=AUTH_HEADERS)
            assert r4.status_code == 200
            assert r4.json()["total"] == 5
            assert validate_calls == 25


def test_non_snapshot_fallback_does_not_pollute_base_cache_and_reset_clears_both_caches() -> None:
    reset_indexers_http_cache()
    set_detailed_configured_indexers_in_cache(_sample_detailed_indexers(3))

    validate_calls = 0
    real_validate = IndexerStatusItem.model_validate

    def spy_validate(obj: Any, *args: Any, **kwargs: Any) -> IndexerStatusItem:
        nonlocal validate_calls
        validate_calls += 1
        return real_validate(obj, *args, **kwargs)

    local_app = create_app()
    with TestClient(local_app) as client:
        with patch.object(IndexerStatusItem, "model_validate", side_effect=spy_validate):
            r1 = client.get("/indexers", headers=AUTH_HEADERS)
            assert r1.status_code == 200
            assert r1.json()["total"] == 3
            assert validate_calls == 3

            cached_base_before = indexers_http_module._cached_base_indexers_payload
            assert cached_base_before is not None
            assert len(cached_base_before.base_items) == 3

            # Non-snapshot fallback uses direct validation without polluting the base cache
            patched_list = _sample_detailed_indexers(4)
            with patch("app.api.routes.load_detailed_indexers", new=AsyncMock(return_value=patched_list)):
                r_patched = client.get("/indexers", headers=AUTH_HEADERS)
            assert r_patched.status_code == 200
            assert r_patched.json()["total"] == 4
            assert validate_calls == 7
            assert indexers_http_module._cached_base_indexers_payload is cached_base_before

            # Real snapshot request still hits both caches without re-validating
            r_after_patched = client.get("/indexers", headers=AUTH_HEADERS)
            assert r_after_patched.status_code == 200
            assert r_after_patched.json()["total"] == 3
            assert validate_calls == 7

            # reset_indexers_http_cache clears both HTTP snapshot and base payload caches
            reset_indexers_http_cache()
            assert indexers_http_module._cached_indexers_http_snapshot is None
            assert indexers_http_module._cached_base_indexers_payload is None

            r_after_reset = client.get("/indexers", headers=AUTH_HEADERS)
            assert r_after_reset.status_code == 200
            assert r_after_reset.json()["total"] == 3
            assert validate_calls == 10
