"""Bounded TTL + LRU cache and single-flight coalescing for torrent inspection."""

import asyncio
import copy
import hashlib
import heapq
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

from app.config import Settings

_inspect_cache_lock = threading.Lock()
# Bounded LRU + TTL store: sha256(canonical_url) -> (inspect_result_dict, expires_at_monotonic)
_torrent_inspect_cache: OrderedDict[str, tuple[dict[str, Any], float]] = OrderedDict()
_torrent_inspect_expiry_heap: list[tuple[float, str]] = []
_in_flight_torrent_inspects: dict[str, asyncio.Task[dict[str, Any]]] = {}


def make_torrent_inspect_cache_key(canonical_url: str) -> str:
    """Hash a validated canonical Jackett URL so raw API keys never appear in cache keys or logs."""
    return hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()


def reset_torrent_inspect_state() -> None:
    """Clear torrent inspect cache, expiration heap, and cancel pending single-flight tasks."""
    with _inspect_cache_lock:
        _torrent_inspect_cache.clear()
        _torrent_inspect_expiry_heap.clear()
    tasks = list(_in_flight_torrent_inspects.values())
    _in_flight_torrent_inspects.clear()
    for task in tasks:
        if not task.done():
            task.cancel()


async def close_in_flight_torrent_inspects() -> None:
    """Cancel and await any detached in-flight torrent inspect tasks during shutdown."""
    tasks = list(_in_flight_torrent_inspects.values())
    _in_flight_torrent_inspects.clear()
    pending = [task for task in tasks if not task.done()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def _consume_inspect_task_exception(task: asyncio.Task[dict[str, Any]]) -> None:
    if not task.cancelled():
        task.exception()


def _prune_torrent_inspect_cache_locked(now: float, max_entries: int) -> None:
    if not _torrent_inspect_cache:
        _torrent_inspect_expiry_heap.clear()
        return

    while _torrent_inspect_expiry_heap and _torrent_inspect_expiry_heap[0][0] <= now:
        _, key = heapq.heappop(_torrent_inspect_expiry_heap)
        entry = _torrent_inspect_cache.get(key)
        if entry is not None and entry[1] <= now:
            _torrent_inspect_cache.pop(key, None)

    while len(_torrent_inspect_cache) > max_entries:
        _torrent_inspect_cache.popitem(last=False)

    if len(_torrent_inspect_expiry_heap) > max(max_entries * 2, 64):
        _torrent_inspect_expiry_heap[:] = [(exp, key) for key, (_, exp) in _torrent_inspect_cache.items()]
        heapq.heapify(_torrent_inspect_expiry_heap)


def get_cached_torrent_inspect(
    cache_key: str,
    *,
    settings: Settings,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Return a deep copy of cached inspection metadata if present and unexpired."""
    if settings.TORRENT_INSPECT_CACHE_TTL_SECONDS <= 0.0 or settings.TORRENT_INSPECT_CACHE_MAX_ENTRIES <= 0:
        return None
    current_time = time.monotonic() if now is None else now
    with _inspect_cache_lock:
        entry = _torrent_inspect_cache.get(cache_key)
        if entry is None:
            return None
        cached_result, expires_at = entry
        if current_time >= expires_at:
            _torrent_inspect_cache.pop(cache_key, None)
            return None
        _torrent_inspect_cache.move_to_end(cache_key)
        return copy.deepcopy(cached_result)


def set_cached_torrent_inspect(
    cache_key: str,
    result: dict[str, Any],
    *,
    settings: Settings,
    now: float | None = None,
) -> None:
    """Store a deep copy of inspection metadata under a bounded LRU + TTL cache."""
    ttl = settings.TORRENT_INSPECT_CACHE_TTL_SECONDS
    max_entries = settings.TORRENT_INSPECT_CACHE_MAX_ENTRIES
    if ttl <= 0.0 or max_entries <= 0:
        return
    current_time = time.monotonic() if now is None else now
    expires_at = current_time + ttl
    snapshot = copy.deepcopy(result)
    with _inspect_cache_lock:
        _torrent_inspect_cache[cache_key] = (snapshot, expires_at)
        _torrent_inspect_cache.move_to_end(cache_key)
        heapq.heappush(_torrent_inspect_expiry_heap, (expires_at, cache_key))
        _prune_torrent_inspect_cache_locked(current_time, max_entries)


async def run_single_flight_torrent_inspect(
    cache_key: str,
    fetch_and_inspect: Callable[[], Awaitable[dict[str, Any]]],
    *,
    settings: Settings,
) -> dict[str, Any]:
    """Return cached metadata or coalesce concurrent misses for the same canonical URL."""
    cached = get_cached_torrent_inspect(cache_key, settings=settings)
    if cached is not None:
        return cached

    in_flight = _in_flight_torrent_inspects.get(cache_key)
    if in_flight is None or in_flight.done():

        async def _runner() -> dict[str, Any]:
            try:
                result = await fetch_and_inspect()
                set_cached_torrent_inspect(cache_key, result, settings=settings)
                return result
            finally:
                if _in_flight_torrent_inspects.get(cache_key) is asyncio.current_task():
                    _in_flight_torrent_inspects.pop(cache_key, None)

        in_flight = asyncio.create_task(_runner())
        in_flight.add_done_callback(_consume_inspect_task_exception)
        _in_flight_torrent_inspects[cache_key] = in_flight

    result = await asyncio.shield(in_flight)
    return copy.deepcopy(result)
