import asyncio
import json
from dataclasses import dataclass
from typing import Any

import pytest

from app.services.download_clients.schemas import _QbSyncFlight, _SyncFlight, _TransmissionSyncFlight
from app.services.download_clients.service import _validate_item_unwanted_indices
from app.services.download_clients.state import DownloadItemValidationError
from app.services.download_clients.sync_common import (
    FILES_JSON_OFFLOAD_MIN_BYTES,
    JSON_ENCODE_OFFLOAD_MIN_ITEMS,
    SYNC_JSON_OFFLOAD_MIN_BYTES,
    SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS,
    decode_json_bytes,
    encode_torrent_files_response_json,
    encode_torrents_json_fallback,
    encode_torrents_response_json,
    ensure_cached_sync_json,
    run_bytes_offload,
    run_sync_singleflight,
)


@dataclass
class _DummySyncState:
    sync_flight: _SyncFlight | None = None
    sync_cached_client_id: str | None = None
    sync_cached_json: bytes | None = None
    sync_cached_etag: str | None = None
    sync_cached_gzip: bytes | None = None
    sync_cached_gzip_level: int | None = None


def test_sync_flight_aliases_and_shared_constants() -> None:
    assert _QbSyncFlight is _SyncFlight
    assert _TransmissionSyncFlight is _SyncFlight
    assert SYNC_JSON_OFFLOAD_MIN_BYTES == 65536
    assert SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS == 200
    assert JSON_ENCODE_OFFLOAD_MIN_ITEMS == 100
    assert FILES_JSON_OFFLOAD_MIN_BYTES == 65536


def test_encode_torrents_and_files_json_helpers() -> None:
    encoded = encode_torrents_response_json("qb", [{"info_hash": "a"}], {"download_speed": 10})
    assert json.loads(encoded) == {"client_id": "qb", "torrents": [{"info_hash": "a"}], "download_speed": 10}

    files_encoded = encode_torrent_files_response_json("tr", "h1", [{"index": 0, "path": "a.mkv"}])
    assert json.loads(files_encoded) == {
        "client_id": "tr",
        "info_hash": "h1",
        "files": [{"index": 0, "path": "a.mkv"}],
    }


@pytest.mark.asyncio
async def test_decode_json_bytes_and_run_bytes_offload_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    to_thread_calls = 0
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    assert await decode_json_bytes(b'{"a":1}', min_bytes=32) == {"a": 1}
    assert to_thread_calls == 0

    large_json = json.dumps({"pad": "x" * 64}).encode("utf-8")
    assert (await decode_json_bytes(large_json, min_bytes=32))["pad"] == "x" * 64
    assert to_thread_calls == 1

    assert await run_bytes_offload(b"abc", lambda raw, suffix: raw + suffix, b"!", min_bytes=10) == b"abc!"
    assert to_thread_calls == 1

    assert (
        await run_bytes_offload(b"0123456789", lambda raw, suffix: raw + suffix, b"!", min_bytes=10) == b"0123456789!"
    )
    assert to_thread_calls == 2


@pytest.mark.asyncio
async def test_ensure_cached_sync_json_and_fallback_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    to_thread_calls = 0
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    state = _DummySyncState()
    encode_calls = 0

    def spy_encoder(cid: str, torrents: list[dict[str, Any]], telemetry: dict[str, Any]) -> bytes:
        nonlocal encode_calls
        encode_calls += 1
        return encode_torrents_response_json(cid, torrents, telemetry)

    first = await ensure_cached_sync_json(state, "qb", [{"id": 1}], {}, encoder=spy_encoder)
    second = await ensure_cached_sync_json(state, "qb", [{"id": 1}], {}, encoder=spy_encoder)
    assert first == second
    assert encode_calls == 1
    assert to_thread_calls == 0

    many_torrents = [{"id": i} for i in range(JSON_ENCODE_OFFLOAD_MIN_ITEMS)]
    encoded_many = await encode_torrents_json_fallback("qb", many_torrents, {}, encoder=spy_encoder)
    assert len(json.loads(encoded_many)["torrents"]) == JSON_ENCODE_OFFLOAD_MIN_ITEMS
    assert to_thread_calls == 1


@pytest.mark.asyncio
async def test_run_sync_singleflight_coalesces_and_cancels_when_last_waiter_leaves() -> None:
    state = _DummySyncState()
    started = asyncio.Event()
    release = asyncio.Event()
    cancelled = asyncio.Event()
    runs = 0

    async def worker() -> tuple[list[dict[str, Any]], dict[str, Any], bytes | None]:
        nonlocal runs
        runs += 1
        started.set()
        try:
            await asyncio.wait_for(release.wait(), timeout=5.0)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return ([{"id": runs}], {"ok": True}, b"{}")

    t1 = asyncio.create_task(run_sync_singleflight(state, worker, wait_timeout=5.0))
    t2 = asyncio.create_task(run_sync_singleflight(state, worker, wait_timeout=5.0))
    await asyncio.wait_for(started.wait(), timeout=5.0)
    release.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert r1 == r2
    assert runs == 1
    assert state.sync_flight is None

    # Last waiter cancellation cancels underlying task and clears state.sync_flight
    started.clear()
    release.clear()
    t3 = asyncio.create_task(run_sync_singleflight(state, worker, wait_timeout=5.0))
    await asyncio.wait_for(started.wait(), timeout=5.0)
    t3.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t3
    await asyncio.wait_for(cancelled.wait(), timeout=5.0)
    assert state.sync_flight is None


def test_validate_item_unwanted_indices_delegates_to_shared_validator() -> None:
    assert _validate_item_unwanted_indices(None, 0) is None
    assert _validate_item_unwanted_indices([], 0) is None
    assert _validate_item_unwanted_indices([0, 2], 1) == (0, 2)

    with pytest.raises(DownloadItemValidationError, match="Item 2:"):
        _validate_item_unwanted_indices([-1], 2)
    with pytest.raises(DownloadItemValidationError, match="Item 3:"):
        _validate_item_unwanted_indices([True], 3)
    with pytest.raises(DownloadItemValidationError, match="Item 4:.*Duplicate"):
        _validate_item_unwanted_indices([1, 1], 4)
