import asyncio
import json
from collections.abc import Callable, Coroutine
from typing import Any, Protocol

from app.services.download_clients.schemas import _SyncFlight

SYNC_JSON_OFFLOAD_MIN_BYTES = 65536
SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS = 200
JSON_ENCODE_OFFLOAD_MIN_ITEMS = 100
FILES_JSON_OFFLOAD_MIN_BYTES = 65536

SyncFlightResult = tuple[list[dict[str, Any]], dict[str, Any], bytes | None]
TorrentsJsonEncoder = Callable[[str, list[dict[str, Any]], dict[str, Any]], bytes]


class _HasSyncFlight(Protocol):
    sync_flight: _SyncFlight | None


class _HasCachedSyncJson(Protocol):
    sync_cached_client_id: str | None
    sync_cached_json: bytes | None


def encode_torrents_response_json(
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
) -> bytes:
    """Serialize a torrent list response with telemetry into compact UTF-8 JSON bytes."""
    payload = {"client_id": client_id, "torrents": torrents, **telemetry}
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def encode_torrent_files_response_json(
    client_id: str,
    info_hash: str,
    files: list[dict[str, Any]],
) -> bytes:
    """Serialize a torrent file list response into compact UTF-8 JSON bytes."""
    payload = {"client_id": client_id, "info_hash": info_hash, "files": files}
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


async def decode_json_bytes(
    content: bytes,
    *,
    min_bytes: int = SYNC_JSON_OFFLOAD_MIN_BYTES,
) -> Any:
    """Decode UTF-8 JSON bytes, offloading large payloads to a worker thread."""
    if len(content) >= min_bytes:
        return await asyncio.to_thread(json.loads, content)
    return json.loads(content)


async def run_bytes_offload[T](
    raw_bytes: bytes,
    fn: Callable[..., T],
    *args: Any,
    min_bytes: int = FILES_JSON_OFFLOAD_MIN_BYTES,
) -> T:
    """Run a CPU-bound bytes decoder/encoder in a worker thread when payload meets min_bytes."""
    if len(raw_bytes) >= min_bytes:
        return await asyncio.to_thread(fn, raw_bytes, *args)
    return fn(raw_bytes, *args)


async def ensure_cached_sync_json(
    state: _HasCachedSyncJson,
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
    *,
    encoder: TorrentsJsonEncoder = encode_torrents_response_json,
) -> bytes:
    """Return cached sync JSON bytes when unchanged, encoding (with offload) on cache miss."""
    if state.sync_cached_json is not None and state.sync_cached_client_id == client_id:
        return state.sync_cached_json
    encoded = await encode_torrents_json_fallback(
        client_id,
        torrents,
        telemetry,
        encoder=encoder,
    )
    state.sync_cached_client_id = client_id
    state.sync_cached_json = encoded
    return encoded


async def encode_torrents_json_fallback(
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
    *,
    encoder: TorrentsJsonEncoder = encode_torrents_response_json,
) -> bytes:
    """Encode torrents response JSON, offloading to a thread when item count meets threshold."""
    if len(torrents) >= JSON_ENCODE_OFFLOAD_MIN_ITEMS:
        return await asyncio.to_thread(encoder, client_id, torrents, telemetry)
    return encoder(client_id, torrents, telemetry)


async def run_sync_singleflight(
    state: _HasSyncFlight,
    coro_factory: Callable[[], Coroutine[Any, Any, SyncFlightResult]],
    wait_timeout: float,
) -> SyncFlightResult:
    """Coalesce concurrent sync polls on state.sync_flight with timeout, shielding, and last-waiter cancel."""
    flight = state.sync_flight
    if flight is None or flight.task.done() or flight.task.cancelling() > 0:
        task = asyncio.create_task(coro_factory())
        flight = _SyncFlight(task=task, waiters=0)
        state.sync_flight = flight

    flight.waiters += 1
    try:
        async with asyncio.timeout(wait_timeout):
            return await asyncio.shield(flight.task)
    finally:
        flight.waiters -= 1
        should_cancel = flight.waiters <= 0 and not flight.task.done()
        if state.sync_flight is flight and (flight.task.done() or flight.waiters <= 0):
            state.sync_flight = None
        if should_cancel:
            flight.task.cancel()
            await asyncio.gather(flight.task, return_exceptions=True)
