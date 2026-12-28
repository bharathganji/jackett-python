import asyncio
import gzip
import hashlib
import json
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from app.services.download_clients.schemas import SyncFlight

SYNC_JSON_OFFLOAD_MIN_BYTES = 65536
SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS = 200
JSON_ENCODE_OFFLOAD_MIN_ITEMS = 100
FILES_JSON_OFFLOAD_MIN_BYTES = 65536
GZIP_OFFLOAD_MIN_BYTES = 65536
ETAG_OFFLOAD_MIN_BYTES = 65536

SyncFlightResult = tuple[list[dict[str, Any]], dict[str, Any], bytes | None]
TorrentsJsonEncoder = Callable[[str, list[dict[str, Any]], dict[str, Any]], bytes]


@dataclass(frozen=True)
class CachedTorrentsPayload:
    """Serialized download torrents response with strong ETag and optional pre-compressed gzip bytes."""

    json_bytes: bytes
    etag: str
    gzip_bytes: bytes | None = None


class _HasSyncFlight(Protocol):
    sync_flight: SyncFlight | None


class _HasCachedSyncJson(Protocol):
    sync_cached_client_id: str | None
    sync_cached_json: bytes | None
    sync_cached_etag: str | None
    sync_cached_gzip: bytes | None
    sync_cached_gzip_level: int | None


def compute_strong_etag(payload: bytes) -> str:
    """Compute a quoted strong ETag from a UTF-8 JSON payload."""
    digest = hashlib.blake2b(payload, digest_size=16).hexdigest()
    return f'"{digest}"'


async def compute_strong_etag_async(
    payload: bytes,
    *,
    offload_min_bytes: int = ETAG_OFFLOAD_MIN_BYTES,
) -> str:
    """Compute a quoted strong ETag, offloading large payloads to a worker thread."""
    if len(payload) >= offload_min_bytes:
        return await asyncio.to_thread(compute_strong_etag, payload)
    return compute_strong_etag(payload)


def _strip_weak_etag_prefix(etag: str) -> str:
    return etag[2:] if etag.startswith("W/") else etag


def if_none_match_matches(header_value: str | None, current_etag: str) -> bool:
    """Evaluate HTTP If-None-Match using RFC 9110 weak comparison (supports *, weak/strong, and comma lists)."""
    if not header_value:
        return False
    stripped = header_value.strip()
    if not stripped:
        return False
    if stripped == "*":
        return True
    target = _strip_weak_etag_prefix(current_etag.strip())
    for raw_token in stripped.split(","):
        candidate = raw_token.strip()
        if not candidate:
            continue
        if candidate == "*" or _strip_weak_etag_prefix(candidate) == target:
            return True
    return False


def encode_torrent_fragment_json(torrent: dict[str, Any]) -> bytes:
    """Serialize a single normalized torrent dictionary into compact UTF-8 JSON bytes."""
    return json.dumps(torrent, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def assemble_torrents_response_json_from_fragments(
    client_id: str,
    normalized_torrents: Mapping[str, dict[str, Any]],
    fragments: Mapping[str, bytes],
    telemetry: dict[str, Any],
) -> bytes | None:
    """
    Assemble a torrents response JSON payload from per-hash cached JSON fragments.
    Returns None if any fragment is missing or telemetry overrides top-level keys,
    signaling the caller to fall back to full JSON serialization.
    """
    if "client_id" in telemetry or "torrents" in telemetry:
        return None
    ordered: list[bytes] = []
    for torrent_hash in normalized_torrents:
        fragment = fragments.get(torrent_hash)
        if fragment is None:
            return None
        ordered.append(fragment)

    client_id_json = json.dumps(client_id, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    prefix = b'{"client_id":' + client_id_json + b',"torrents":['
    body = b",".join(ordered)
    if telemetry:
        telemetry_json = json.dumps(telemetry, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        tail = b"]," + telemetry_json[1:]
    else:
        tail = b"]}"
    return prefix + body + tail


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
    normalized_torrents: Mapping[str, dict[str, Any]] | None = None,
    fragments: Mapping[str, bytes] | None = None,
    can_store: Callable[[], bool] | None = None,
) -> bytes:
    """Return cached sync JSON bytes when unchanged, assembling from fragments or encoding on cache miss."""
    cached_json = state.sync_cached_json
    if cached_json is not None and state.sync_cached_client_id == client_id:
        if state.sync_cached_etag is None:
            etag = await compute_strong_etag_async(cached_json)
            if state.sync_cached_json is cached_json and (can_store is None or can_store()):
                state.sync_cached_etag = etag
        return cached_json

    encoded: bytes | None = None
    if normalized_torrents is not None and fragments is not None and len(normalized_torrents) == len(torrents):
        if len(normalized_torrents) >= JSON_ENCODE_OFFLOAD_MIN_ITEMS:
            encoded = await asyncio.to_thread(
                assemble_torrents_response_json_from_fragments,
                client_id,
                dict(normalized_torrents),
                dict(fragments),
                dict(telemetry),
            )
        else:
            encoded = assemble_torrents_response_json_from_fragments(
                client_id,
                normalized_torrents,
                fragments,
                telemetry,
            )
    if encoded is None:
        encoded = await encode_torrents_json_fallback(
            client_id,
            torrents,
            telemetry,
            encoder=encoder,
        )

    etag = await compute_strong_etag_async(encoded)
    if can_store is None or can_store():
        state.sync_cached_client_id = client_id
        state.sync_cached_json = encoded
        state.sync_cached_etag = etag
        state.sync_cached_gzip = None
        state.sync_cached_gzip_level = None
    return encoded


async def ensure_cached_sync_gzip(
    state: _HasCachedSyncJson,
    json_bytes: bytes,
    *,
    compresslevel: int = 5,
    min_bytes: int = 500,
    offload_min_bytes: int = GZIP_OFFLOAD_MIN_BYTES,
) -> bytes | None:
    """Lazily compress and cache gzip bytes for json_bytes, offloading large payloads to a worker thread."""
    if len(json_bytes) < min_bytes:
        return None
    if (
        state.sync_cached_json is json_bytes
        and state.sync_cached_gzip is not None
        and state.sync_cached_gzip_level == compresslevel
    ):
        return state.sync_cached_gzip

    if len(json_bytes) >= offload_min_bytes:
        compressed = await asyncio.to_thread(gzip.compress, json_bytes, compresslevel=compresslevel)
    else:
        compressed = gzip.compress(json_bytes, compresslevel=compresslevel)

    if state.sync_cached_json is json_bytes:
        state.sync_cached_gzip = compressed
        state.sync_cached_gzip_level = compresslevel
    return compressed


async def build_torrents_http_payload(
    state: _HasCachedSyncJson,
    json_bytes: bytes,
    *,
    if_none_match: str | None = None,
    accept_gzip: bool = False,
    gzip_enabled: bool = True,
    gzip_min_bytes: int = 500,
    gzip_compress_level: int = 5,
) -> CachedTorrentsPayload:
    """Resolve ETag and optional cached gzip bytes for a download torrents HTTP response."""
    if state.sync_cached_json is json_bytes and state.sync_cached_etag is not None:
        etag = state.sync_cached_etag
    else:
        etag = await compute_strong_etag_async(json_bytes)
        if state.sync_cached_json is json_bytes:
            state.sync_cached_etag = etag

    if if_none_match_matches(if_none_match, etag):
        return CachedTorrentsPayload(json_bytes=json_bytes, etag=etag, gzip_bytes=None)

    gzip_bytes: bytes | None = None
    if gzip_enabled and accept_gzip:
        gzip_bytes = await ensure_cached_sync_gzip(
            state,
            json_bytes,
            compresslevel=gzip_compress_level,
            min_bytes=gzip_min_bytes,
        )
    return CachedTorrentsPayload(json_bytes=json_bytes, etag=etag, gzip_bytes=gzip_bytes)


async def finalize_torrents_http_payload(
    state: _HasCachedSyncJson,
    client_id: str,
    flight_result: SyncFlightResult,
    *,
    encoder: TorrentsJsonEncoder = encode_torrents_response_json,
    if_none_match: str | None = None,
    accept_gzip: bool = False,
    gzip_enabled: bool = True,
    gzip_min_bytes: int = 500,
    gzip_compress_level: int = 5,
) -> CachedTorrentsPayload:
    """Resolve fallback JSON encoding (if uncached) and build the HTTP ETag/gzip response payload."""
    torrents, telemetry, encoded = flight_result
    if encoded is None:
        encoded = await encode_torrents_json_fallback(client_id, torrents, telemetry, encoder=encoder)
    return await build_torrents_http_payload(
        state,
        encoded,
        if_none_match=if_none_match,
        accept_gzip=accept_gzip,
        gzip_enabled=gzip_enabled,
        gzip_min_bytes=gzip_min_bytes,
        gzip_compress_level=gzip_compress_level,
    )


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
        flight = SyncFlight(task=task, waiters=0)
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
