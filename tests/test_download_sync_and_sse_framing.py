import asyncio
import gzip
import json
import time
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from app.api import streaming as streaming_mod
from app.config import Settings, reset_settings_cache
from app.services import utils as utils_mod
from app.services.download_clients import (
    close_download_http_client,
    list_download_clients,
    list_download_torrents_json,
    list_download_torrents_payload,
    reset_download_client_state,
    update_download_torrent_metadata,
)
from app.services.download_clients.config import client_info
from app.services.download_clients.http import (
    get_qb_session_state,
    get_transmission_session_state,
)
from app.services.download_clients.qbittorrent.metadata_helpers import _update_cached_qb_share_limits
from app.services.download_clients.qbittorrent.sync_state import _apply_incremental_sync_delta
from app.services.download_clients.schemas import (
    ConfiguredClient,
    DownloadClientUpstreamError,
    DownloadTorrentMetadataRequest,
    TransmissionSessionState,
)
from app.services.download_clients.sync_common import (
    ETAG_OFFLOAD_MIN_BYTES,
    compute_strong_etag,
    compute_strong_etag_async,
    encode_torrents_response_json,
)
from app.services.download_clients.transmission import probe as tr_probe_mod
from app.services.download_clients.transmission import sync_state as tr_sync_mod
from app.services.download_clients.transmission.actions import (
    transmission_perform_action,
    transmission_update_metadata,
)
from app.services.download_clients.transmission.batch import send_batch_transmission
from app.services.download_clients.transmission.probe import (
    _get_fresh_transmission_labels,
    transmission_fetch_labels_best_effort,
)
from app.services.download_clients.transmission.telemetry import list_transmission_torrents_json
from app.services.jackett_client import stream as stream_mod
from app.services.resilience import CircuitBreaker
from app.services.utils import ResultDeduplicator, frame_search_results, trimmed_result


def _mock_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _qb_cfg() -> ConfiguredClient:
    return ConfiguredClient(
        id="qbittorrent",
        type="qbittorrent",
        name="qBittorrent",
        url="http://qb:8080",
        username="admin",
        password="secret",
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=True,
        supports_tags=True,
        supports_paused=True,
        supports_save_path=False,
    )


def _tr_cfg() -> ConfiguredClient:
    return ConfiguredClient(
        id="transmission",
        type="transmission",
        name="Transmission",
        url="http://tr:9091/transmission/rpc",
        username="",
        password="",
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=False,
        supports_tags=False,
        supports_paused=True,
        supports_save_path=False,
    )


# ---------------------------------------------------------------------------
# Item 1: Isolate Transmission labels singleflight client and deadline
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transmission_labels_singleflight_isolates_caller_deadline_and_client() -> None:
    cfg = _tr_cfg()
    state = TransmissionSessionState(session_id="sid-1")
    rpc_started = asyncio.Event()
    release_rpc = asyncio.Event()
    rpc_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal rpc_calls
        rpc_calls += 1
        rpc_started.set()
        await release_rpc.wait()
        if request.headers.get("X-Transmission-Session-Id") == "sid-1":
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-2"})
        return httpx.Response(
            200,
            json={"result": "success", "arguments": {"torrents": [{"labels": ["movies", "4k"]}]}},
        )

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_client(handler),
    ):
        # Caller A has a very short deadline (0.04s); caller B has a generous deadline (5.0s).
        now = time.monotonic()
        task_a = asyncio.create_task(transmission_fetch_labels_best_effort(cfg, state, 0.04, deadline=now + 0.04))
        await rpc_started.wait()
        task_b = asyncio.create_task(transmission_fetch_labels_best_effort(cfg, state, 5.0, deadline=now + 5.0))

        # Caller A times out and returns [], but the shared flight keeps its own client & deadline.
        res_a = await task_a
        assert res_a == []

        release_rpc.set()
        res_b = await task_b
        assert res_b == ["4k", "movies"]
        # 2 HTTP requests total for the single flight (409 retry + 200), not aborted by caller A.
        assert rpc_calls == 2


# ---------------------------------------------------------------------------
# Item 2: Track sync generation to reject stale Transmission deltas
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transmission_sync_generation_rejects_stale_delta_on_concurrent_action() -> None:
    cfg = _tr_cfg()
    state = get_transmission_session_state(cfg)
    state.session_id = "sid-1"

    h1, h2, h3 = "1" * 40, "2" * 40, "3" * 40
    all_torrents = [
        {"id": 1, "hashString": h1, "name": "Alpha", "labels": ["anime"]},
        {"id": 2, "hashString": h2, "name": "Beta", "labels": ["movies", "4k"]},
        {"id": 3, "hashString": h3, "name": "Gamma", "labels": ["tv"]},
    ]
    delta_entered = asyncio.Event()
    allow_delta_return = asyncio.Event()
    full_calls = 0
    delta_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal full_calls, delta_calls
        payload = json.loads(request.content)
        method = payload.get("method")
        if method == "session-stats":
            return httpx.Response(200, json={"result": "success", "arguments": {"downloadSpeed": 10, "uploadSpeed": 5}})
        if method == "session-get":
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"alt-speed-enabled": False, "download-dir-free-space": 999}},
            )
        if method == "torrent-stop":
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        if method == "torrent-get":
            args = payload.get("arguments", {})
            if args.get("ids") == "recently-active":
                delta_calls += 1
                delta_entered.set()
                await allow_delta_return.wait()
                return httpx.Response(
                    200,
                    json={"result": "success", "arguments": {"torrents": [all_torrents[0]], "removed": []}},
                )
            full_calls += 1
            return httpx.Response(200, json={"result": "success", "arguments": {"torrents": all_torrents}})
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_client(handler),
    ):
        # Poll 1: full snapshot initializes sync cache.
        raw1 = await list_transmission_torrents_json(cfg, 5.0)
        assert len(json.loads(raw1)["torrents"]) == 3
        assert full_calls == 1

        # Poll 2: starts delta RPC and suspends.
        poll2 = asyncio.create_task(list_transmission_torrents_json(cfg, 5.0))
        await delta_entered.wait()

        # Concurrent pause resets sync cache and bumps sync_generation.
        gen_before = state.sync_generation
        await transmission_perform_action(cfg, "pause", [h1], False, 5.0)
        assert state.sync_generation == gen_before + 1

        allow_delta_return.set()
        raw2 = await poll2

        # Stale delta was discarded and replaced by a full snapshot with all 3 torrents & all 4 labels!
        data2 = json.loads(raw2)
        assert len(data2["torrents"]) == 3
        assert full_calls == 2
        assert delta_calls == 1
        assert _get_fresh_transmission_labels(state) == ["4k", "anime", "movies", "tv"]


@pytest.mark.asyncio
async def test_transmission_sync_generation_guards_reset_during_decode_and_metadata_and_batch() -> None:
    cfg = _tr_cfg()
    state = get_transmission_session_state(cfg)
    state.session_id = "sid-1"
    state.rpc_version = 16
    h1, h2 = "a" * 40, "b" * 40
    all_torrents = [
        {"id": 1, "hashString": h1, "name": "One", "labels": ["l1"]},
        {"id": 2, "hashString": h2, "name": "Two", "labels": ["l2"]},
    ]
    full_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal full_calls
        payload = json.loads(request.content)
        method = payload.get("method")
        if method in ("session-stats", "session-get"):
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        if method in ("torrent-set", "torrent-add"):
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"torrent-added": {"hashString": h2, "id": 2}}},
            )
        if method == "torrent-get":
            if payload.get("arguments", {}).get("ids") == "recently-active":
                return httpx.Response(
                    200,
                    json={"result": "success", "arguments": {"torrents": [all_torrents[0]], "removed": []}},
                )
            full_calls += 1
            return httpx.Response(200, json={"result": "success", "arguments": {"torrents": all_torrents}})
        return httpx.Response(404)

    real_decode = tr_sync_mod._decode_tr_sync_body
    reset_once = {"done": False}

    async def _decode_with_mid_reset(response: httpx.Response) -> dict[str, Any] | None:
        parsed = await real_decode(response)
        if not reset_once["done"] and parsed and parsed.get("arguments", {}).get("removed") is not None:
            reset_once["done"] = True
            state.reset_sync_cache()
        return parsed

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_client(handler),
        ),
        patch("app.services.download_clients.transmission.telemetry._decode_tr_sync_body", _decode_with_mid_reset),
    ):
        await list_transmission_torrents_json(cfg, 5.0)
        assert full_calls == 1
        raw2 = await list_transmission_torrents_json(cfg, 5.0)
        assert len(json.loads(raw2)["torrents"]) == 2
        assert full_calls == 2

        # Verify transmission_update_metadata and send_batch_transmission bump sync_generation too.
        g1 = state.sync_generation
        await transmission_update_metadata(
            cfg,
            [h1],
            add_tags=["l1"],
            remove_tags=None,
            save_path=None,
            timeout=5.0,
        )
        assert state.sync_generation > g1

        g2 = state.sync_generation
        from app.services.download_clients.schemas import ValidatedItem

        item = ValidatedItem(
            index=0,
            id="i1",
            title="One",
            info_hash=h2,
            magnet_uri=f"magnet:?xt=urn:btih:{h2}",
            download_url=None,
            category=None,
            tags=None,
            paused=False,
            save_path=None,
            unwanted_file_indices=None,
        )
        await send_batch_transmission(cfg, [item], [], False, None, Settings(JACKETT_API_URL="http://j:9117"))
        assert state.sync_generation > g2


# ---------------------------------------------------------------------------
# Item 3: Keep qBittorrent raw & normalized share-limit caches synced + failure reset
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_share_limits_sync_normalized_and_fragments_and_reset_on_partial_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qb:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "secret")
    reset_settings_cache()

    h1 = "a" * 40
    h1_upper = h1.upper()
    info_calls = 0
    set_limits_payloads: list[dict[str, str]] = []
    fail_add_tags = {"fail": False}

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal info_calls
        path = request.url.path
        if path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if path == "/api/v2/sync/maindata":
            rid = request.url.params.get("rid", "0")
            if rid == "0":
                return httpx.Response(
                    200,
                    json={
                        "rid": 1,
                        "full_update": True,
                        "server_state": {"free_space_on_disk": 1000, "dl_info_speed": 0, "up_info_speed": 0},
                        "torrents": {
                            h1: {
                                "name": "TestTorrent",
                                "state": "uploading",
                                "progress": 1.0,
                                "size": 100,
                                "ratio_limit": 2.0,
                                "seeding_time_limit": 60,
                            }
                        },
                    },
                )
            return httpx.Response(200, json={"rid": int(rid) + 1, "full_update": False})
        if path == "/api/v2/torrents/setShareLimits":
            from urllib.parse import parse_qs

            parsed = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
            set_limits_payloads.append(parsed)
            return httpx.Response(200, text="")
        if path == "/api/v2/torrents/addTags":
            if fail_add_tags["fail"]:
                return httpx.Response(502, text="bad gateway")
            return httpx.Response(200, text="")
        if path == "/api/v2/torrents/info":
            info_calls += 1
            return httpx.Response(
                200,
                json=[{"hash": h1, "ratio_limit": 3.5, "seeding_time_limit": 60}],
            )
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_client(handler),
    ):
        # 1. Warm sync cache.
        raw1 = await list_download_torrents_json("qbittorrent")
        t1 = json.loads(raw1)["torrents"][0]
        assert t1["ratio_limit"] == 2.0
        assert t1["seeding_time_limit"] == 60

        # 2. Direct write-through with case-insensitive hash + sentinel -1 -> None in normalized & fragments.
        cfg = _qb_cfg()
        state = get_qb_session_state(cfg, _mock_client(handler))
        _update_cached_qb_share_limits(
            state,
            [h1_upper],
            ratio_limit=4.0,
            seeding_time_limit=-1,
            share_limit_groups=None,
        )
        assert state.sync_raw_torrents[h1]["ratio_limit"] == 4.0
        assert state.sync_raw_torrents[h1]["seeding_time_limit"] == -1
        assert state.sync_normalized_torrents[h1]["ratio_limit"] == 4.0
        assert state.sync_normalized_torrents[h1]["seeding_time_limit"] is None
        assert json.loads(state.sync_torrent_json_fragments[h1])["ratio_limit"] == 4.0
        assert json.loads(state.sync_torrent_json_fragments[h1])["seeding_time_limit"] is None

        # Empty delta keeps updated limits visible in GET /downloads/torrents!
        await _apply_incremental_sync_delta(state, {"rid": 2, "full_update": False})
        raw2 = await list_download_torrents_json("qbittorrent")
        t2 = json.loads(raw2)["torrents"][0]
        assert t2["ratio_limit"] == 4.0
        assert t2["seeding_time_limit"] is None

        # 3. Partial metadata failure (setShareLimits + failing addTags 502) resets sync cache.
        fail_add_tags["fail"] = True
        with pytest.raises(DownloadClientUpstreamError):
            await update_download_torrent_metadata(
                DownloadTorrentMetadataRequest(
                    client_id="qbittorrent",
                    hashes=[h1],
                    ratio_limit=3.5,
                    add_tags=["broken"],
                )
            )
        assert state.sync_initialized is False
        assert state.sync_raw_torrents == {}
        assert state.sync_normalized_torrents == {}
        assert state.sync_torrent_json_fragments == {}

        # Follow-up partial edit fetches fresh /api/v2/torrents/info and preserves committed ratio_limit=3.5!
        fail_add_tags["fail"] = False
        await update_download_torrent_metadata(
            DownloadTorrentMetadataRequest(
                client_id="qbittorrent",
                hashes=[h1],
                seeding_time_limit=120,
            )
        )
        assert info_calls == 1
        assert set_limits_payloads[-1]["ratioLimit"] == "3.5"
        assert set_limits_payloads[-1]["seedingTimeLimit"] == "120"


# ---------------------------------------------------------------------------
# Item 5: Worker-framed SSE parsing (byte parity, zero main-loop framing, isolation)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_worker_framed_sse_byte_parity_and_zero_main_loop_framing(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_items = [
        {
            "Title": "Example Release 1080p",
            "Size": 1024,
            "Seeders": 42,
            "Peers": 50,
            "InfoHash": "ABCDEF0123456789ABCDEF0123456789ABCDEF01",
            "MagnetUri": "magnet:?xt=urn:btih:ABCDEF0123456789ABCDEF0123456789ABCDEF01",
            "Link": "http://localhost:9117/dl/test?file=1",
            "Category": [2000],
            "Tracker": "TestTracker",
        },
        {
            "Title": "Duplicate Mirror",
            "Size": 1024,
            "Seeders": 10,
            "InfoHash": "abcdef0123456789abcdef0123456789abcdef01",
        },
        {
            "Title": "No Hash Item",
            "Size": 512,
            "Seeders": 5,
        },
    ]

    # Build baseline SSE frames via raw-dict path.
    async def _collect_stream(items_msg: dict[str, Any], *, include_mirrors: bool) -> bytes:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        await queue.put(items_msg)
        await queue.put({"type": "indexer_complete", "indexer_id": "knaben"})
        dedup = None if include_mirrors else ResultDeduplicator()
        chunks: list[bytes] = []
        async for chunk in streaming_mod.process_results_queue(
            queue,
            valid_indexers={"knaben"},
            deduplicator=dedup,
            keepalive_interval_seconds=10.0,
        ):
            if isinstance(chunk, bytes):
                chunks.append(chunk)
            elif isinstance(chunk, str):
                chunks.append(chunk.encode("utf-8"))
        return b"".join(chunks)

    framed = frame_search_results(sample_items, "knaben")

    for include_mirrors in (False, True):
        raw_out = await _collect_stream(
            {"type": "result_batch", "indexer_id": "knaben", "data": [dict(x) for x in sample_items]},
            include_mirrors=include_mirrors,
        )

        # Fail if process_results_queue calls trimmed_result or format_sse_result_bytes on framed_result_batch!
        from app.api.streaming import formatting as streaming_formatting_mod

        with (
            patch.object(
                streaming_formatting_mod,
                "trimmed_result",
                side_effect=AssertionError("trimmed_result must not run on main loop for framed_result_batch"),
            ),
            patch.object(
                streaming_formatting_mod,
                "format_sse_result_bytes",
                side_effect=AssertionError("format_sse_result_bytes must not run on main loop for framed_result_batch"),
            ),
        ):
            framed_out = await _collect_stream(
                {"type": "framed_result_batch", "indexer_id": "knaben", "data": framed},
                include_mirrors=include_mirrors,
            )

        assert framed_out == raw_out


@pytest.mark.asyncio
async def test_worker_framed_sse_isolates_malformed_items_without_tripping_breaker() -> None:
    malformed_payload: list[Any] = [
        {"Title": "Valid One", "Size": 100, "InfoHash": "1" * 40},
        "not-a-dict",
        {"Title": "Unserializable", "BadField": object()},
        {"Title": "Valid Two", "Size": 200, "InfoHash": "2" * 40},
    ]
    # Note: trimmed_result only keeps allowed keys, so test a non-dict AND a dict whose allowed field is unserializable.
    malformed_payload[2] = {"Title": object(), "Size": 50}

    framed = frame_search_results(malformed_payload, "knaben")
    assert len(framed) == 2
    assert framed[0][0] == "1" * 40
    assert framed[1][0] == "2" * 40

    # End-to-end through stream_jackett_results_for_indexer -> circuit breaker remains healthy (0 failures).
    cb = CircuitBreaker(settings=Settings(CIRCUIT_BREAKER_FAILURE_THRESHOLD=1))
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def _fake_fetch(*_a: Any, **_kw: Any) -> list[tuple[str | None, bytes]]:
        return list(framed)

    with patch.object(stream_mod, "_fetch_results_from_jackett", _fake_fetch):
        await stream_mod.stream_jackett_results_for_indexer(
            "knaben",
            "query",
            queue,
            "cookie-val",
            circuit_breaker=cb,
            settings=Settings(JACKETT_API_URL="http://localhost:9117", API_KEY="key"),
        )

    assert cb.get_state("knaben") == "closed"
    assert cb.get_status("knaben")["consecutive_failures"] == 0
    msg = await queue.get()
    assert msg["type"] == "framed_result_batch"
    assert len(msg["data"]) == 2
    assert trimmed_result({"Title": "Valid One", "Size": 100, "InfoHash": "1" * 40})["Title"] == "Valid One"


# ---------------------------------------------------------------------------
# Item 6: Per-hash JSON fragments, offloaded ETag, incremental Transmission labels
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fragment_assembly_byte_etag_gzip_parity_and_async_etag_offload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify large payload ETag offloads to asyncio.to_thread while small payload stays inline.
    small = b"small-payload"
    large = b"x" * ETAG_OFFLOAD_MIN_BYTES
    to_thread_calls = 0
    real_to_thread = asyncio.to_thread

    async def _spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(fn, *args, **kwargs)

    with patch("asyncio.to_thread", _spy_to_thread):
        assert await compute_strong_etag_async(small) == compute_strong_etag(small)
        assert to_thread_calls == 0
        assert await compute_strong_etag_async(large) == compute_strong_etag(large)
        assert to_thread_calls == 1

    # Verify byte-for-byte JSON, ETag, and gzip parity for Transmission across full, speed-only delta,
    # label change, removal, and Unicode titles — AND verify speed-only delta skips full label rescan!
    monkeypatch.setenv("TRANSMISSION_URL", "http://tr:9091/transmission/rpc")
    reset_settings_cache()
    h1, h2 = "a" * 40, "b" * 40
    poll_num = {"n": 0}

    async def tr_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        method = payload.get("method")
        if method == "session-stats":
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"downloadSpeed": 100 * poll_num["n"], "uploadSpeed": 20}},
            )
        if method == "session-get":
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"alt-speed-enabled": False, "download-dir-free-space": 5000}},
            )
        if method == "torrent-get":
            poll_num["n"] += 1
            if poll_num["n"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "result": "success",
                        "arguments": {
                            "torrents": [
                                {"id": 1, "hashString": h1, "name": "日本語テスト", "labels": ["anime", "hd"]},
                                {"id": 2, "hashString": h2, "name": "Movie", "labels": ["movies"]},
                            ]
                        },
                    },
                )
            if poll_num["n"] == 2:
                # Speed-only delta (labels unchanged)
                return httpx.Response(
                    200,
                    json={
                        "result": "success",
                        "arguments": {
                            "torrents": [
                                {
                                    "id": 1,
                                    "hashString": h1,
                                    "name": "日本語テスト",
                                    "rateDownload": 500,
                                    "labels": ["anime", "hd"],
                                }
                            ],
                            "removed": [],
                        },
                    },
                )
            # Poll 3: label change + removal
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {
                        "torrents": [
                            {"id": 1, "hashString": h1, "name": "日本語テスト", "labels": ["4k"]},
                        ],
                        "removed": [2],
                    },
                },
            )
        return httpx.Response(404)

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_client(tr_handler),
        ),
        patch.object(
            tr_sync_mod,
            "_derive_sorted_labels_from_normalized",
            wraps=tr_sync_mod._derive_sorted_labels_from_normalized,
        ) as spy_derive,
    ):
        for expected_labels in (["anime", "hd", "movies"], ["anime", "hd", "movies"], ["4k"]):
            res = await list_download_torrents_payload("transmission", accept_gzip=True)
            assert res.json_bytes is not None
            parsed = json.loads(res.json_bytes)
            telemetry = {k: v for k, v in parsed.items() if k not in ("client_id", "torrents")}
            expected_json = encode_torrents_response_json("transmission", parsed["torrents"], telemetry)
            assert res.json_bytes == expected_json
            assert res.etag == compute_strong_etag(expected_json)
            if res.gzip_bytes is not None:
                assert gzip.decompress(res.gzip_bytes) == expected_json

            state = get_transmission_session_state(_tr_cfg())
            assert _get_fresh_transmission_labels(state) == expected_labels

        # Incremental label tracking never needed _derive_sorted_labels_from_normalized!
        assert spy_derive.call_count == 0


# ---------------------------------------------------------------------------
# Item 7: TTL caching and singleflight coalescing for GET /downloads/clients
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_download_clients_ttl_cache_singleflight_and_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qb:8080")
    monkeypatch.setenv("DOWNLOAD_CLIENTS_CACHE_TTL_SECONDS", "15.0")
    reset_settings_cache()

    probe_calls = 0
    probe_started = asyncio.Event()
    release_probe = asyncio.Event()
    reachable_flag = {"ok": True}

    async def _fake_probe_qb(cfg: ConfiguredClient, timeout: float) -> Any:
        nonlocal probe_calls
        probe_calls += 1
        probe_started.set()
        await release_probe.wait()
        return client_info(cfg, reachable=reachable_flag["ok"], categories=["movies"])

    with patch("app.services.download_clients.service.probe_qbittorrent", _fake_probe_qb):
        # 1. Concurrent cold calls coalesce into 1 shared probe.
        tasks = [asyncio.create_task(list_download_clients()) for _ in range(5)]
        await probe_started.wait()
        release_probe.set()
        results = await asyncio.gather(*tasks)
        assert probe_calls == 1
        assert all(r.clients[0].reachable is True for r in results)

        # Deep-copy isolation: mutating returned response does not pollute cache.
        results[0].clients[0].categories.append("mutated")

        # 2. Warm TTL hit makes 0 probe calls and returns unmutated copy.
        warm = await list_download_clients()
        assert probe_calls == 1
        assert warm.clients[0].categories == ["movies"]

        # 3. TTL expiry triggers a fresh probe.
        fake_now = time.monotonic() + 30.0
        with patch("app.services.download_clients.probe_cache.time.monotonic", return_value=fake_now):
            expired = await list_download_clients()
        assert probe_calls == 2
        assert expired.clients[0].reachable is True

        # 4. Settings change (different URL) uses a distinct cache key.
        monkeypatch.setenv("QBITTORRENT_URL", "http://qb-alt:8080")
        reset_settings_cache()
        await list_download_clients()
        assert probe_calls == 3

        # 5. Unreachable client is NOT cached (negative results bypass TTL cache).
        reset_download_client_state()
        reachable_flag["ok"] = False
        r_unreach1 = await list_download_clients()
        r_unreach2 = await list_download_clients()
        assert r_unreach1.clients[0].reachable is False
        assert r_unreach2.clients[0].reachable is False
        assert probe_calls == 5

        # 6. Single-waiter timeout shields remaining waiter; last-waiter timeout cancels flight.
        reachable_flag["ok"] = True
        probe_started.clear()
        release_probe.clear()
        flight_cancelled = asyncio.Event()

        async def _slow_probe_qb(cfg: ConfiguredClient, timeout: float) -> Any:
            nonlocal probe_calls
            probe_calls += 1
            probe_started.set()
            try:
                await release_probe.wait()
            except asyncio.CancelledError:
                flight_cancelled.set()
                raise
            return client_info(cfg, reachable=True, categories=["tv"])

        with patch("app.services.download_clients.service.probe_qbittorrent", _slow_probe_qb):
            short_settings = Settings(
                QBITTORRENT_URL="http://qb-alt:8080",
                DOWNLOAD_CLIENT_TIMEOUT_SECONDS=0.04,
                DOWNLOAD_CLIENTS_CACHE_TTL_SECONDS=15.0,
            )
            long_settings = Settings(
                QBITTORRENT_URL="http://qb-alt:8080",
                DOWNLOAD_CLIENT_TIMEOUT_SECONDS=5.0,
                DOWNLOAD_CLIENTS_CACHE_TTL_SECONDS=15.0,
            )
            t_short = asyncio.create_task(list_download_clients(settings=short_settings))
            await probe_started.wait()
            t_long = asyncio.create_task(list_download_clients(settings=long_settings))

            res_short = await t_short
            assert res_short.clients[0].reachable is False
            assert not flight_cancelled.is_set()

            release_probe.set()
            res_long = await t_long
            assert res_long.clients[0].reachable is True
            assert res_long.clients[0].categories == ["tv"]

            # Shutdown cancels active flight and clears cache.
            reset_download_client_state()
            probe_started.clear()
            release_probe.clear()
            t_shutdown = asyncio.create_task(list_download_clients(settings=long_settings))
            await probe_started.wait()
            await close_download_http_client()
            assert flight_cancelled.is_set()
            with pytest.raises(asyncio.CancelledError):
                await t_shutdown

    # Silence unused import check for utils_mod / tr_probe_mod if needed
    assert hasattr(utils_mod, "format_sse_result_bytes")
    assert hasattr(tr_probe_mod, "transmission_fetch_labels_best_effort")
