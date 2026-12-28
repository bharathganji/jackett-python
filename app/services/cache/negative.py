import heapq
import time
from collections import OrderedDict

from app.config import Settings, get_settings
from app.services.cache import state

_NegativeCacheKey = tuple[str, str, tuple[str, ...]]


def _is_negative_cached(
    store: OrderedDict[_NegativeCacheKey, float],
    keys_to_check: list[_NegativeCacheKey],
) -> bool:
    now = time.monotonic()
    with state.cache_lock:
        for key in keys_to_check:
            expires_at = store.get(key)
            if expires_at is None:
                continue
            if now < expires_at:
                store.move_to_end(key)
                return True
            store.pop(key, None)
    return False


def _record_negative_cache_entry(
    store: OrderedDict[_NegativeCacheKey, float],
    expiry_heap: list[tuple[float, _NegativeCacheKey]],
    key: _NegativeCacheKey,
    *,
    ttl_seconds: float | None = None,
    settings: Settings | None = None,
) -> None:
    current = settings or get_settings()
    ttl = current.TORZNAB_UNSUPPORTED_CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    max_entries = current.NEGATIVE_CACHE_MAX_ENTRIES
    if ttl <= 0.0 or max_entries <= 0:
        return

    now = time.monotonic()
    expires_at = now + ttl
    with state.cache_lock:
        if not store:
            expiry_heap.clear()
        else:
            while expiry_heap and expiry_heap[0][0] <= now:
                _, expired_key = heapq.heappop(expiry_heap)
                live_exp = store.get(expired_key)
                if live_exp is not None and live_exp <= now:
                    store.pop(expired_key, None)
        store[key] = expires_at
        store.move_to_end(key)
        heapq.heappush(expiry_heap, (expires_at, key))
        while len(store) > max_entries:
            store.popitem(last=False)
        if len(expiry_heap) > max(max_entries * 2, 64):
            expiry_heap[:] = [(exp, entry_key) for entry_key, exp in store.items()]
            heapq.heapify(expiry_heap)


def is_torznab_query_unsupported_in_cache(
    indexer_id: str,
    torznab_func: str,
    param_scope: tuple[str, ...],
) -> bool:
    """Check whether a Torznab function or parameter scope is negatively cached for indexer_id."""
    keys_to_check: list[_NegativeCacheKey] = [(indexer_id, torznab_func, ())]
    if param_scope:
        keys_to_check.append((indexer_id, torznab_func, param_scope))
    return _is_negative_cached(state.torznab_negative_cache, keys_to_check)


def record_torznab_unsupported_in_cache(
    indexer_id: str,
    torznab_func: str,
    param_scope: tuple[str, ...],
    ttl_seconds: float | None = None,
    *,
    settings: Settings | None = None,
) -> None:
    """Record a Torznab function or parameter-scope rejection in memory with a monotonic TTL and LRU bound."""
    _record_negative_cache_entry(
        state.torznab_negative_cache,
        state.torznab_negative_expiry_heap,
        (indexer_id, torznab_func, param_scope),
        ttl_seconds=ttl_seconds,
        settings=settings,
    )


def clear_torznab_unsupported_in_cache(
    indexer_id: str,
    torznab_func: str,
    param_scope: tuple[str, ...],
) -> None:
    """Evict function-level and param-scope Torznab negative-cache entries for an indexer."""
    with state.cache_lock:
        state.torznab_negative_cache.pop((indexer_id, torznab_func, ()), None)
        if param_scope:
            state.torznab_negative_cache.pop((indexer_id, torznab_func, param_scope), None)


def clear_torznab_negative_cache() -> None:
    """Clear all negative Torznab capability entries from memory."""
    with state.cache_lock:
        state.torznab_negative_cache.clear()
        state.torznab_negative_expiry_heap.clear()


def is_browse_backend_unsupported_in_cache(
    indexer_id: str,
    backend: str,
    category_scope: tuple[str, ...],
) -> bool:
    """Check whether queryless browse is negatively cached for (indexer_id, backend, category_scope)."""
    keys_to_check: list[_NegativeCacheKey] = [(indexer_id, backend, ())]
    if category_scope:
        keys_to_check.append((indexer_id, backend, category_scope))
    return _is_negative_cached(state.browse_negative_cache, keys_to_check)


def record_browse_backend_unsupported_in_cache(
    indexer_id: str,
    backend: str,
    category_scope: tuple[str, ...],
    ttl_seconds: float | None = None,
    *,
    settings: Settings | None = None,
) -> None:
    """Record a queryless browse rejection in memory with a monotonic TTL and LRU bound."""
    _record_negative_cache_entry(
        state.browse_negative_cache,
        state.browse_negative_expiry_heap,
        (indexer_id, backend, category_scope),
        ttl_seconds=ttl_seconds,
        settings=settings,
    )


def clear_browse_backend_unsupported_in_cache(
    indexer_id: str,
    backend: str,
    category_scope: tuple[str, ...],
) -> None:
    """Evict backend-level and category-scope browse negative-cache entries for an indexer."""
    with state.cache_lock:
        state.browse_negative_cache.pop((indexer_id, backend, ()), None)
        if category_scope:
            state.browse_negative_cache.pop((indexer_id, backend, category_scope), None)


def clear_browse_negative_cache() -> None:
    """Clear all negative queryless browse entries from memory."""
    with state.cache_lock:
        state.browse_negative_cache.clear()
        state.browse_negative_expiry_heap.clear()
