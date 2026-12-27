"""Hermetic unit tests covering error, rollback, timeout, abort, and fallback branches."""

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

from app.api.indexers import AuthError
from app.api.streaming.generators import (
    event_generator,
    multiple_indexers_event_generator,
    single_indexer_event_generator,
)
from app.config import Settings
from app.services.cache import disk as cache_disk
from app.services.cache import search as cache_search
from app.services.cache import state as cache_state
from app.services.download_clients.qbittorrent.batch import _ensure_pipelined_hash_checked
from app.services.download_clients.qbittorrent.batch_helpers import (
    _group_prepared_qb_items,
    _mark_duplicates_and_claim,
    _partition_ready_and_fetch_items,
    _qb_fetch_existing_hashes_best_effort,
    _qb_fetch_hash_chunk_best_effort,
    _qb_post_file_prio_once,
    _qb_rollback_added_torrent,
)
from app.services.download_clients.qbittorrent.batch_submit import _QbBatchRunState
from app.services.download_clients.qbittorrent.payload import _PreparedQbItem
from app.services.download_clients.schemas import (
    ConfiguredClient,
    DownloadItemResult,
    QbSessionState,
    TransmissionSessionState,
    ValidatedItem,
)
from app.services.download_clients.transmission.batch_limits import (
    _apply_transmission_limits_rpc,
    _apply_transmission_post_add_limits_best_effort,
    _flush_transmission_limit_group,
    _retry_transmission_limit_group_per_item,
)
from app.services.jackett_client.probe import _parse_probe_error_detail
from app.services.jackett_client.probe import test_jackett_indexer as probe_jackett_indexer
from app.services.mcp_search.inspect import _sanitize_indexer_item, mcp_inspect_torrent, mcp_list_indexers
from app.services.mcp_search.search import (
    _decode_framed_entry,
    _extract_raw_dicts_from_queue_item,
    _process_mcp_queue_item,
)
from app.services.mcp_serializer import issue_inspect_token
from app.services.torrent_proxy.validation import TorrentFetchError, TorrentUrlValidationError
from app.services.torznab import StructuredSearchParams
from tests.conftest import make_qb_cfg, make_settings, make_tr_cfg


def _make_settings(**overrides: Any) -> Settings:
    return make_settings(API_KEY="secret-api-key", **overrides)


def _make_qb_cfg() -> ConfiguredClient:
    return make_qb_cfg(url="http://qb.local:8080")


def _make_tr_cfg() -> ConfiguredClient:
    return make_tr_cfg(url="http://localhost:9091/transmission/rpc", username="admin", password="secret")


# ---------------------------------------------------------------------------
# jackett_client/probe.py error & fallback paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_probe_error_detail_non_json_and_sanitization() -> None:
    resp = httpx.Response(500, text="Boom with secret-api-key at https://jackett.test/secret")
    detail = _parse_probe_error_detail(resp, api_key="secret-api-key", base_url="https://jackett.test")
    assert "secret-api-key" not in detail
    assert "https://jackett.test" not in detail


@pytest.mark.asyncio
async def test_probe_http_error_unexpected_error_and_fallback_client(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _make_settings()
    monkeypatch.setattr("app.services.jackett_client.probe.get_http_client", lambda: None)

    # Fallback httpx.AsyncClient branch
    async def _ok_post(*_a: Any, **_kw: Any) -> httpx.Response:
        return httpx.Response(200, json={"result": "success"})

    with patch("app.services.jackett_client.probe.post_with_auth_retry", side_effect=_ok_post):
        res = await probe_jackett_indexer("1337x", "cookie=abc", settings=settings)
    assert res[0] is True
    assert res.should_record_circuit_failure is False

    # httpx.HTTPError branch
    with patch(
        "app.services.jackett_client.probe.post_with_auth_retry",
        side_effect=httpx.ConnectError("refused"),
    ):
        err_res = await probe_jackett_indexer(
            "1337x",
            "cookie=abc",
            client=httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200))),
            settings=settings,
        )
    assert err_res[0] is False
    assert err_res[2] == "Error connecting to upstream indexer"
    assert err_res.should_record_circuit_failure is True

    # Generic Exception branch with secret redaction
    with patch(
        "app.services.jackett_client.probe.post_with_auth_retry",
        side_effect=RuntimeError("crash secret-api-key"),
    ):
        exc_res = await probe_jackett_indexer(
            "1337x",
            "cookie=abc",
            client=httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200))),
            settings=settings,
        )
    assert exc_res[0] is False
    err = exc_res[2]
    assert err is not None
    assert "secret-api-key" not in err
    assert exc_res.should_record_circuit_failure is True


# ---------------------------------------------------------------------------
# transmission/batch_limits.py error, abort, and retry paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transmission_batch_limits_error_and_abort_paths() -> None:
    settings = _make_settings()
    cfg = _make_tr_cfg()
    state = TransmissionSessionState()
    deadline = time.monotonic() + 10.0

    # Non-200 HTTP response
    c500 = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="down")))
    try:
        err = await _apply_transmission_limits_rpc(c500, cfg, state, [1], {"downloadLimit": 100}, settings, deadline)
        assert err is not None
        assert "HTTP 503" in err
    finally:
        await c500.aclose()

    # Transport error sets abort_event
    abort_ev = asyncio.Event()

    def _raise_connect(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    c_err = httpx.AsyncClient(transport=httpx.MockTransport(_raise_connect))
    try:
        err = await _apply_transmission_limits_rpc(
            c_err, cfg, state, [1], {"downloadLimit": 100}, settings, deadline, abort_event=abort_ev
        )
        assert err is not None
        assert "failed" in err
        assert abort_ev.is_set()
    finally:
        await c_err.aclose()

    # Unexpected generic exception does not crash
    with patch(
        "app.services.download_clients.transmission.batch_limits._transmission_rpc_call_shared",
        side_effect=RuntimeError("boom"),
    ):
        c_ok = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
        try:
            err = await _apply_transmission_limits_rpc(
                c_ok, cfg, state, [1], {"downloadLimit": 100}, settings, deadline
            )
            assert err is not None
            assert "failed" in err
        finally:
            await c_ok.aclose()

    # added_id is None
    c_noop = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    try:
        none_err = await _apply_transmission_post_add_limits_best_effort(
            c_noop, cfg, state, None, {"downloadLimit": 100}, settings, deadline
        )
        assert none_err is not None
        assert "did not return an ID" in none_err

        # _retry_transmission_limit_group_per_item when abort_event is already set
        results_by_index = {
            0: DownloadItemResult(index=0, id="i0", title="T0", status="queued"),
            1: DownloadItemResult(index=1, id="i1", title="T1", status="queued"),
        }
        aborted = asyncio.Event()
        aborted.set()
        await _retry_transmission_limit_group_per_item(
            c_noop,
            cfg,
            state,
            [(0, 10, {"downloadLimit": 1}), (1, 11, {"downloadLimit": 1})],
            settings,
            deadline,
            aborted,
            asyncio.Semaphore(1),
            results_by_index,
        )
        assert results_by_index[0].error is not None
        assert results_by_index[1].error is not None

        # _flush_transmission_limit_group when abort_event is set after acquiring semaphore
        results2 = {0: DownloadItemResult(index=0, id="i0", title="T0", status="queued")}
        sem = asyncio.Semaphore(1)
        delayed_abort = asyncio.Event()

        async def _hold_and_abort() -> None:
            async with sem:
                await asyncio.sleep(0)
                delayed_abort.set()

        holder = asyncio.create_task(_hold_and_abort())
        await asyncio.sleep(0)
        await _flush_transmission_limit_group(
            c_noop,
            cfg,
            state,
            [(0, 10, {"downloadLimit": 1})],
            {"downloadLimit": 1},
            settings,
            deadline,
            delayed_abort,
            sem,
            results2,
        )
        await holder
        assert results2[0].error is not None
    finally:
        await c_noop.aclose()


# ---------------------------------------------------------------------------
# qbittorrent/batch_helpers.py & batch.py error, rollback, and edge paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qb_batch_helpers_error_and_edge_paths() -> None:
    cfg = _make_qb_cfg()
    state = QbSessionState()
    settings = _make_settings()
    sem = asyncio.Semaphore(2)

    # Expired deadline returns empty set
    c_ok = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"not": "list"})))
    try:
        expired = await _qb_fetch_hash_chunk_best_effort(
            c_ok, cfg, state, 5.0, ["a" * 40], sem, deadline=time.monotonic() - 1.0
        )
        assert expired == set()

        # Non-list JSON payload returns empty set
        non_list = await _qb_fetch_hash_chunk_best_effort(
            c_ok, cfg, state, 5.0, ["a" * 40], sem, deadline=time.monotonic() + 5.0
        )
        assert non_list == set()

        # Empty hashes list
        empty = await _qb_fetch_existing_hashes_best_effort(c_ok, cfg, state, 5.0, [])
        assert empty == set()

        # _qb_post_file_prio_once expired deadline
        status, err = await _qb_post_file_prio_once(
            c_ok, cfg, state, {"hash": "a" * 40}, settings, time.monotonic() - 1.0, sem
        )
        assert status is None
        assert err == "Batch download deadline exceeded"
    finally:
        await c_ok.aclose()

    # _qb_rollback_added_torrent swallows exceptions and returns False
    def _raise_err(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    c_fail = httpx.AsyncClient(transport=httpx.MockTransport(_raise_err))
    try:
        assert await _qb_rollback_added_torrent(c_fail, cfg, state, "a" * 40) is False
    finally:
        await c_fail.aclose()

    # _mark_duplicates_and_claim, _partition_ready_and_fetch_items, _group_prepared_qb_items
    h1 = "a" * 40
    fetch_item = ValidatedItem(index=0, id="i0", title="F", magnet_uri=None, download_url="https://j/t", info_hash=h1)
    deferred_magnet = ValidatedItem(
        index=1, id="i1", title="M", magnet_uri=f"magnet:?xt=urn:btih:{h1}", download_url=None, info_hash=h1
    )
    ready, fetch, deferred = _partition_ready_and_fetch_items([fetch_item, deferred_magnet])
    assert ready == []
    assert fetch == [fetch_item]
    assert deferred == [deferred_magnet]

    p_dup = _PreparedQbItem(item=fetch_item, resolved_hash=h1)
    p_early = _PreparedQbItem(
        item=deferred_magnet,
        resolved_hash=h1,
        early_result=DownloadItemResult(index=1, id="i1", title="M", status="failed", error="err"),
    )
    _mark_duplicates_and_claim([p_early, p_dup], {h1})
    assert p_dup.early_result is not None
    assert p_dup.early_result.status == "duplicate"

    groups = _group_prepared_qb_items([p_early, p_dup])
    assert len(groups) == 2


@pytest.mark.asyncio
async def test_qb_ensure_pipelined_hash_checked_fallback_direct_fetch() -> None:
    cfg = _make_qb_cfg()
    state = QbSessionState()
    settings = _make_settings()
    h1 = "b" * 40

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[{"hash": h1}])
        return httpx.Response(200, text="Ok.")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        run = _QbBatchRunState(
            client=client,
            cfg=cfg,
            session_state=state,
            settings=settings,
            deadline=time.monotonic() + 10.0,
            abort_event=asyncio.Event(),
            fetch_semaphore=asyncio.Semaphore(2),
            submit_semaphore=asyncio.Semaphore(2),
            pending_resumes=[],
            post_add=MagicMock(),
            present_hashes=set(),
            checked_hashes=set(),
            warm_sync_checked=False,
            hash_coalescer=None,
        )
        await _ensure_pipelined_hash_checked(run, h1, hash_check_future=None)
        assert h1 in run.present_hashes
        assert h1 in run.checked_hashes
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# cache/disk.py & cache/search.py edge and error paths
# ---------------------------------------------------------------------------


def test_cache_disk_and_search_edge_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    # remaining_ttl_seconds: expired timestamp & non-numeric timestamp
    assert cache_disk.remaining_ttl_seconds(time.time() - 10.0) is None
    assert cache_disk.remaining_ttl_seconds("not-a-number") == float(cache_state.CACHE_DURATION)

    # read_disk_entry when disk_cache.get returns non-tuple
    fake_disk = MagicMock()
    fake_disk.get.return_value = "plain_val"
    val, ttl = cache_disk.read_disk_entry(fake_disk, "k")
    assert val == "plain_val"
    assert ttl == float(cache_state.CACHE_DURATION)

    # _tighten_path_permissions and _tighten_cache_files_permissions OSError handling
    with patch("os.chmod", side_effect=OSError("perm denied")):
        cache_disk._tighten_path_permissions(str(tmp_path), 0o700)
    with patch("os.listdir", side_effect=OSError("no dir")):
        cache_disk._tighten_cache_files_permissions(str(tmp_path / "missing"))

    # get_disk_cache smoke test mismatch & exception handling
    cache_state.cache = cache_state.UNSET
    bad_cache = MagicMock()
    bad_cache.get.return_value = "wrong_value"
    with patch("app.services.cache.disk.Cache", return_value=bad_cache):
        assert cache_disk.get_disk_cache() is None
        bad_cache.close.assert_called_once()

    cache_state.cache = cache_state.UNSET
    with patch("app.services.cache.disk.Cache", side_effect=RuntimeError("disk fail")):
        assert cache_disk.get_disk_cache() is None

    # cache/search.py: structured optional fields, disk read/write errors, disk hydration, clear
    structured = StructuredSearchParams(
        search_type="music",
        artist="Daft Punk",
        album="Discovery",
        track="One More Time",
        label="Virgin",
        genre="Electronic",
        author="Auth",
        title="Title",
        publisher="Pub",
    )
    key = cache_search.build_search_cache_key(query="test", structured=structured)
    assert len(key) == 64

    settings = _make_settings(MCP_SEARCH_CACHE_TTL_SECONDS=60.0, MCP_SEARCH_CACHE_MAX_ENTRIES=4)

    # Disk hydration on memory miss
    hydrate_disk = MagicMock()
    hydrate_disk.get.return_value = ({"results": [{"Title": "Hit"}]}, time.time() + 30.0)
    monkeypatch.setattr(cache_state, "cache", hydrate_disk)
    got = cache_search.get_search_results_from_cache(key, settings=settings)
    assert got == {"results": [{"Title": "Hit"}]}

    cache_search.clear_search_result_cache()
    assert cache_state.search_result_cache == {}

    # Disk read error returns None gracefully
    failing_disk = MagicMock()
    failing_disk.get.side_effect = RuntimeError("read err")
    failing_disk.set.side_effect = RuntimeError("write err")
    monkeypatch.setattr(cache_state, "cache", failing_disk)
    assert cache_search.get_search_results_from_cache(key, settings=settings) is None

    # Disk write error does not raise
    cache_search.set_search_results_in_cache(key, {"ok": True}, settings=settings, now=100.0)
    # Prune expired key on next write
    cache_search.set_search_results_in_cache("other-key", {"ok": True}, settings=settings, now=200.0)
    assert key not in cache_state.search_result_cache


# ---------------------------------------------------------------------------
# mcp_search/search.py & inspect.py edge and error paths
# ---------------------------------------------------------------------------


def test_mcp_search_framed_entry_decoding_and_queue_processing() -> None:
    settings = _make_settings()
    assert _decode_framed_entry("bad") is None
    assert _decode_framed_entry(("hash", "not-bytes")) is None
    assert _decode_framed_entry(("hash", b"data: {invalid json")) is None
    assert _decode_framed_entry(("hash", b'data: ["not-a-dict"]')) is None
    assert _decode_framed_entry(("hash", b'data: {"Title":"Dune"}\n\n')) == {"Title": "Dune"}

    assert _extract_raw_dicts_from_queue_item({"type": "result", "data": {"Title": "A"}}) == [{"Title": "A"}]
    assert _extract_raw_dicts_from_queue_item(
        {"type": "framed_result_batch", "data": [("h", b'data: {"Title":"B"}\n\n'), "bad"]}
    ) == [{"Title": "B"}]
    assert _extract_raw_dicts_from_queue_item({"type": "unknown", "data": []}) == []

    collected: list[tuple[dict[str, Any], str | None]] = []
    completed: set[str] = set()
    failed: set[str] = set()
    errors: dict[str, str] = {}
    _process_mcp_queue_item(
        {"type": "indexer_error", "indexer_id": "idx1", "data": {"error": "bad secret-api-key"}},
        deduplicator=None,
        collected=collected,
        completed_indexers=completed,
        failed_indexers=failed,
        indexer_errors=errors,
        settings=settings,
    )
    assert "idx1" in failed
    assert "secret-api-key" not in errors["idx1"]


@pytest.mark.asyncio
async def test_mcp_inspect_and_list_indexers_error_paths() -> None:
    settings = _make_settings()

    # _sanitize_indexer_item strips internal site_link and redacts last_error/description
    cleaned = _sanitize_indexer_item(
        {
            "id": "idx1",
            "site_link": "https://jackett.test/dl?apikey=secret-api-key",
            "last_error": "failed secret-api-key",
            "description": "desc secret-api-key",
        },
        settings,
    )
    assert cleaned["site_link"] == ""
    assert "secret-api-key" not in cleaned["last_error"]
    assert "secret-api-key" not in cleaned["description"]

    # mcp_list_indexers HTTPException and generic Exception
    with patch(
        "app.services.mcp_search.inspect.load_detailed_indexers",
        new_callable=AsyncMock,
        side_effect=HTTPException(status_code=502, detail="bad secret-api-key"),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            await mcp_list_indexers(settings=settings)
        assert "secret-api-key" not in str(exc_info.value)

    with (
        patch(
            "app.services.mcp_search.inspect.load_detailed_indexers",
            new_callable=AsyncMock,
            side_effect=ValueError("unexpected"),
        ),
        pytest.raises(RuntimeError, match="Failed to load configured indexers"),
    ):
        await mcp_list_indexers(settings=settings)

    # mcp_inspect_torrent: TorrentUrlValidationError, TorrentFetchError, generic Exception
    token = issue_inspect_token("https://jackett.test/dl/idx1/t.torrent?apikey=secret-api-key")
    with (
        patch(
            "app.services.mcp_search.inspect.validate_jackett_torrent_url",
            side_effect=TorrentUrlValidationError("bad url"),
        ),
        pytest.raises(ValueError, match="Invalid or expired inspect_token"),
    ):
        await mcp_inspect_torrent(inspect_token=token, settings=settings)

    with patch(
        "app.services.mcp_search.inspect.inspect_jackett_torrent",
        new_callable=AsyncMock,
        side_effect=TorrentFetchError("upstream secret-api-key"),
    ):
        with pytest.raises(RuntimeError) as exc_info2:
            await mcp_inspect_torrent(inspect_token=token, settings=settings)
        assert "secret-api-key" not in str(exc_info2.value)

    with (
        patch(
            "app.services.mcp_search.inspect.inspect_jackett_torrent",
            new_callable=AsyncMock,
            side_effect=RuntimeError("boom"),
        ),
        pytest.raises(RuntimeError, match="Failed to inspect torrent"),
    ):
        await mcp_inspect_torrent(inspect_token=token, settings=settings)


# ---------------------------------------------------------------------------
# api/streaming/generators.py AuthError & critical error paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_streaming_generators_auth_and_critical_errors() -> None:
    settings = _make_settings()

    # AuthError paths across all three generators
    with patch(
        "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
        new_callable=AsyncMock,
        side_effect=AuthError("auth failed secret-api-key"),
    ):
        ev1 = [e async for e in event_generator("q", settings=settings)]
        ev2 = [e async for e in multiple_indexers_event_generator(["idx1"], "q", settings=settings)]
        ev3 = [e async for e in single_indexer_event_generator("idx1", "q", settings=settings)]
    for events in (ev1, ev2, ev3):
        joined = "".join(e if isinstance(e, str) else e.decode() for e in events)
        assert "event: error" in joined
        assert "secret-api-key" not in joined

    # Critical unexpected error paths across all three generators
    with patch(
        "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
        new_callable=AsyncMock,
        side_effect=RuntimeError("unexpected crash"),
    ):
        ce1 = [e async for e in event_generator("q", settings=settings)]
        ce2 = [e async for e in multiple_indexers_event_generator(["idx1"], "q", settings=settings)]
        ce3 = [e async for e in single_indexer_event_generator("idx1", "q", settings=settings)]
    for events in (ce1, ce2, ce3):
        joined = "".join(e if isinstance(e, str) else e.decode() for e in events)
        assert "Critical error occurred" in joined
