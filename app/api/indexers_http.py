import asyncio
import gzip
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fastapi import Request, Response

from app.api.middleware import _GZIP_OFFLOAD_MIN_BYTES, _accepts_gzip
from app.config import Settings
from app.services.cache import DetailedIndexer, is_current_detailed_indexers_cache_snapshot
from app.services.download_clients.sync_common import compute_strong_etag, if_none_match_matches
from app.services.resilience import CircuitBreaker


@dataclass
class _CachedIndexersHttpSnapshot:
    cache_generation: int
    cb_id: int
    cb_generation: int
    json_bytes: bytes
    etag: str
    gzip_bytes: bytes | None = None
    gzip_level: int | None = None


@dataclass
class _CachedBaseIndexersPayload:
    cache_generation: int
    base_items: tuple[dict[str, Any], ...]


_cached_indexers_http_snapshot: _CachedIndexersHttpSnapshot | None = None
_cached_base_indexers_payload: _CachedBaseIndexersPayload | None = None


def reset_indexers_http_cache() -> None:
    """Clear the derived GET /indexers HTTP snapshot and base payload caches (for tests)."""
    global _cached_indexers_http_snapshot, _cached_base_indexers_payload
    _cached_indexers_http_snapshot = None
    _cached_base_indexers_payload = None


def _get_or_build_base_indexers_payload(
    detailed_indexers: list[DetailedIndexer],
    cache_gen: int,
    build_base_items_fn: Callable[[list[DetailedIndexer]], list[dict[str, Any]]],
) -> tuple[dict[str, Any], ...]:
    global _cached_base_indexers_payload

    cached_base = _cached_base_indexers_payload
    if cached_base is not None and cached_base.cache_generation == cache_gen:
        return cached_base.base_items

    base_items = tuple(build_base_items_fn(detailed_indexers))
    _cached_base_indexers_payload = _CachedBaseIndexersPayload(
        cache_generation=cache_gen,
        base_items=base_items,
    )
    return base_items


def _encode_indexers_from_base_items(
    base_items: tuple[dict[str, Any], ...],
    active_cb: CircuitBreaker,
) -> bytes:
    enriched_indexers: list[dict[str, Any]] = []
    for base_item in base_items:
        merged = dict(base_item)
        status = active_cb.get_status(str(base_item["id"]))
        for key, value in status.items():
            if value is None:
                merged.pop(key, None)
            else:
                merged[key] = value
        enriched_indexers.append(merged)
    payload = {
        "indexers": enriched_indexers,
        "total": len(enriched_indexers),
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _serialize_indexers_payload(
    detailed_indexers: list[DetailedIndexer],
    active_cb: CircuitBreaker,
    *,
    cache_matches: bool,
    cache_gen: int,
    serialize_fn: object,
    build_base_items_fn: Callable[[list[DetailedIndexer]], list[dict[str, Any]]] | None,
) -> bytes:
    if cache_matches and build_base_items_fn is not None:
        base_items = _get_or_build_base_indexers_payload(
            detailed_indexers,
            cache_gen,
            build_base_items_fn,
        )
        return _encode_indexers_from_base_items(base_items, active_cb)

    if not callable(serialize_fn):
        raise TypeError("serialize_fn must be callable")
    json_bytes = serialize_fn(detailed_indexers, active_cb)
    if not isinstance(json_bytes, bytes):
        raise TypeError("serialize_fn must return UTF-8 JSON bytes")
    return json_bytes


async def _compress_indexers_json(
    json_bytes: bytes,
    *,
    compresslevel: int,
    offload_min_bytes: int = _GZIP_OFFLOAD_MIN_BYTES,
) -> bytes:
    if len(json_bytes) >= offload_min_bytes:
        return await asyncio.to_thread(gzip.compress, json_bytes, compresslevel=compresslevel)
    return gzip.compress(json_bytes, compresslevel=compresslevel)


async def build_indexers_http_response(
    detailed_indexers: list[DetailedIndexer],
    active_cb: CircuitBreaker,
    request: Request,
    settings: Settings,
    *,
    serialize_fn: object,
    build_base_items_fn: Callable[[list[DetailedIndexer]], list[dict[str, Any]]] | None = None,
) -> Response:
    """
    Build the GET /indexers HTTP response with cached pre-validated JSON bytes,
    lazily compressed gzip bytes, strong ETag, and RFC 9110 If-None-Match / 304 support.
    Reuses cached pre-validated base indexer dicts keyed by catalog cache_generation on
    snapshot misses and while any circuit breaker is open, falling back to direct
    serialization when detailed_indexers does not match the current in-memory cache snapshot.
    """
    global _cached_indexers_http_snapshot

    cb_id = id(active_cb)
    cb_gen = active_cb.generation
    cache_matches, cache_gen = is_current_detailed_indexers_cache_snapshot(detailed_indexers)
    cacheable = cache_matches and not active_cb.has_open_circuit()

    snapshot = _cached_indexers_http_snapshot
    if (
        cacheable
        and snapshot is not None
        and snapshot.cache_generation == cache_gen
        and snapshot.cb_id == cb_id
        and snapshot.cb_generation == cb_gen
    ):
        json_bytes = snapshot.json_bytes
        etag = snapshot.etag
    else:
        json_bytes = _serialize_indexers_payload(
            detailed_indexers,
            active_cb,
            cache_matches=cache_matches,
            cache_gen=cache_gen,
            serialize_fn=serialize_fn,
            build_base_items_fn=build_base_items_fn,
        )
        etag = compute_strong_etag(json_bytes)
        if cacheable:
            snapshot = _CachedIndexersHttpSnapshot(
                cache_generation=cache_gen,
                cb_id=cb_id,
                cb_generation=cb_gen,
                json_bytes=json_bytes,
                etag=etag,
            )
            _cached_indexers_http_snapshot = snapshot
        else:
            snapshot = None

    base_headers = {"ETag": etag, "Vary": "Accept-Encoding"}
    if_none_match = request.headers.get("if-none-match")
    if if_none_match_matches(if_none_match, etag):
        return Response(status_code=304, headers=base_headers)

    accept_gzip = _accepts_gzip(list(request.scope.get("headers", [])))
    if settings.GZIP_ENABLED and accept_gzip and len(json_bytes) >= settings.GZIP_MIN_BYTES:
        compresslevel = settings.GZIP_COMPRESS_LEVEL
        if snapshot is not None and snapshot.gzip_bytes is not None and snapshot.gzip_level == compresslevel:
            gzip_bytes = snapshot.gzip_bytes
        else:
            gzip_bytes = await _compress_indexers_json(json_bytes, compresslevel=compresslevel)
            if snapshot is not None and _cached_indexers_http_snapshot is snapshot:
                snapshot.gzip_bytes = gzip_bytes
                snapshot.gzip_level = compresslevel
        return Response(
            content=gzip_bytes,
            media_type="application/json",
            headers={**base_headers, "Content-Encoding": "gzip"},
        )

    return Response(content=json_bytes, media_type="application/json", headers=base_headers)
