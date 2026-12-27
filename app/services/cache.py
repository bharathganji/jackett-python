import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any, NotRequired, TypedDict

from diskcache import Cache

from app.config import Settings, get_settings
from app.services.torznab import IndexerSearchCapabilities, StructuredSearchParams

logger = logging.getLogger(__name__)


class IndexerSubcategory(TypedDict):
    id: int
    name: str
    group: str


class DetailedIndexer(TypedDict):
    id: str
    site_link: str
    categories: list[str]
    subcategories: NotRequired[list[IndexerSubcategory]]
    tags: NotRequired[list[str]]
    language: NotRequired[str | None]
    description: NotRequired[str | None]
    name: NotRequired[str]
    type: NotRequired[str]
    last_error: NotRequired[str]
    search_capabilities: NotRequired[IndexerSearchCapabilities]


CACHE_DIR = os.path.join(os.getcwd(), "cache_dir")
CACHE_KEY = "configured_indexers"
CACHE_KEY_DETAILED = "configured_indexers_detailed_v6"
CACHE_KEY_COOKIE = "jackett_cookie"
CACHE_DURATION = 86400  # seconds (24 hours)
CACHE_COOKIE_DURATION = 1209600  # seconds (14 days)

_UNSET: Any = object()
cache: Any = _UNSET

_cache_lock = threading.Lock()
# In-memory-only cookie cache: key -> (cookie_value, expires_at_monotonic)
_memory_cache: dict[str, tuple[str, float]] = {}
# In-memory TTL cache for indexers: key -> (payload, expires_at_monotonic)
_indexer_memory_cache: dict[str, tuple[Any, float]] = {}
# Derived O(1) map of indexer_id -> IndexerSearchCapabilities synchronized with CACHE_KEY_DETAILED
_indexer_capabilities_map: dict[str, IndexerSearchCapabilities] = {}
# Derived immutable set of indexer IDs synchronized with CACHE_KEY_DETAILED
_indexer_ids_set: frozenset[str] = frozenset()
# In-memory negative Torznab cache: (indexer_id, torznab_func, param_scope) -> expires_at_monotonic
_torznab_negative_cache: OrderedDict[tuple[str, str, tuple[str, ...]], float] = OrderedDict()
# In-memory negative queryless browse cache: (indexer_id, backend, category_scope) -> expires_at_monotonic
_browse_negative_cache: OrderedDict[tuple[str, str, tuple[str, ...]], float] = OrderedDict()
# In-memory LRU-bounded TTL cache for normalized public MCP search results: key -> (payload, expires_at_monotonic)
_search_result_cache: OrderedDict[str, tuple[dict[str, Any], float]] = OrderedDict()
_SEARCH_CACHE_DISK_PREFIX = "mcp_search_v1:"
# Stale fallback copy of detailed indexers for transient upstream failures
_stale_detailed_indexers: list[DetailedIndexer] | None = None
# Monotonic generation counter incremented whenever detailed indexers cache changes or is evicted
_detailed_indexers_generation: int = 0


def _build_capabilities_map(indexers: list[DetailedIndexer]) -> dict[str, IndexerSearchCapabilities]:
    caps_map: dict[str, IndexerSearchCapabilities] = {}
    for item in indexers:
        idx_id = item.get("id")
        caps = item.get("search_capabilities")
        if idx_id and caps is not None:
            caps_map[idx_id] = caps
    return caps_map


def _build_indexer_ids_set(indexers: list[DetailedIndexer]) -> frozenset[str]:
    return frozenset(item["id"] for item in indexers if "id" in item)


def _update_detailed_derived_state_locked(indexers: list[DetailedIndexer]) -> None:
    global _indexer_ids_set, _detailed_indexers_generation
    _indexer_capabilities_map.clear()
    _indexer_capabilities_map.update(_build_capabilities_map(indexers))
    _indexer_ids_set = _build_indexer_ids_set(indexers)
    _detailed_indexers_generation += 1


def _clear_detailed_derived_state_locked() -> None:
    global _indexer_ids_set, _detailed_indexers_generation
    _indexer_capabilities_map.clear()
    _indexer_ids_set = frozenset()
    _detailed_indexers_generation += 1


def get_detailed_indexers_cache_generation() -> int:
    """Return the monotonic generation counter for detailed configured indexers cache updates."""
    with _cache_lock:
        return _detailed_indexers_generation


def is_current_detailed_indexers_cache_snapshot(indexers: list[DetailedIndexer]) -> tuple[bool, int]:
    """
    Check whether `indexers` matches the current unexpired in-memory detailed indexers cache
    by object identity (O(I), immune to test-patched loaders bypassing cache).
    Returns (matches_cache, cache_generation).
    """
    now = time.monotonic()
    with _cache_lock:
        mem_entry = _indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if mem_entry is None:
            return False, _detailed_indexers_generation
        cached_val, expires_at = mem_entry
        if now >= expires_at or not isinstance(cached_val, list):
            _indexer_memory_cache.pop(CACHE_KEY_DETAILED, None)
            _clear_detailed_derived_state_locked()
            return False, _detailed_indexers_generation
        if len(indexers) != len(cached_val):
            return False, _detailed_indexers_generation
        matches = all(a is b for a, b in zip(indexers, cached_val, strict=True))
        return matches, _detailed_indexers_generation


def _resolve_cache_dir(settings: Settings | None = None) -> str:
    """Resolve diskcache directory lazily from Settings.CACHE_DIR with fallback to module CACHE_DIR."""
    current = settings or get_settings()
    configured = current.CACHE_DIR.strip()
    return configured if configured else CACHE_DIR


def _remaining_ttl_seconds(expire_time: Any) -> float | None:
    """
    Convert a diskcache wall-clock expiry timestamp into remaining monotonic seconds,
    capped at CACHE_DURATION. Returns None if already expired.
    """
    if expire_time is None:
        return float(CACHE_DURATION)
    if isinstance(expire_time, (int, float)):
        remaining = float(expire_time) - time.time()
        if remaining <= 0.0:
            return None
        return min(float(CACHE_DURATION), remaining)
    return float(CACHE_DURATION)


def _read_disk_entry(disk_cache: Any, key: str) -> tuple[Any, float | None]:
    """Read an entry and its remaining TTL from diskcache using expire_time=True."""
    raw = disk_cache.get(key, expire_time=True)
    if isinstance(raw, tuple) and len(raw) == 2:
        value, expire_ts = raw
    else:
        value, expire_ts = raw, None
    return value, _remaining_ttl_seconds(expire_ts)


def _tighten_path_permissions(path: str, mode: int) -> None:
    """Restrict filesystem permissions where supported by the OS."""
    try:
        os.chmod(path, mode)
    except OSError as e:
        logger.warning(f"Could not set permissions {oct(mode)} on {path}: {type(e).__name__}")


def _tighten_cache_files_permissions(cache_dir: str) -> None:
    """Restrict SQLite cache files inside cache_dir to owner-only (0o600)."""
    try:
        for entry in os.listdir(cache_dir):
            full_path = os.path.join(cache_dir, entry)
            if os.path.isfile(full_path):
                _tighten_path_permissions(full_path, 0o600)
    except OSError as e:
        logger.warning(f"Could not inspect cache directory permissions: {type(e).__name__}")


def _get_disk_cache(settings: Settings | None = None) -> Any | None:
    """
    Lazily initialize diskcache.Cache on first use with owner-only permissions.
    Respects explicit test overrides (including None) on the module-level `cache` attribute.
    """
    global cache

    if cache is not _UNSET:
        return cache

    with _cache_lock:
        if cache is not _UNSET:
            return cache

        cache_dir = _resolve_cache_dir(settings=settings)
        try:
            os.makedirs(cache_dir, mode=0o700, exist_ok=True)
            _tighten_path_permissions(cache_dir, 0o700)
            disk_cache = Cache(cache_dir)
            # Remove any legacy plaintext cookie persisted by older versions
            disk_cache.delete(CACHE_KEY_COOKIE)
            # Smoke-test the cache
            disk_cache.set("test_key", "test_value", expire=10)
            test_result = disk_cache.get("test_key")
            disk_cache.delete("test_key")
            _tighten_cache_files_permissions(cache_dir)
            if test_result == "test_value":
                logger.info(f"Cache initialized and tested successfully at {cache_dir}")
                cache = disk_cache
            else:
                logger.warning(f"Cache initialized but test failed at {cache_dir}")
                disk_cache.close()
                cache = None
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to initialize cache: {type(e).__name__}")
            cache = None

        return cache


def close_cache() -> None:
    """Close the initialized diskcache handle safely and reset it to _UNSET."""
    global cache

    with _cache_lock:
        if cache is not _UNSET and cache is not None and hasattr(cache, "close"):
            try:
                cache.close()
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Error closing diskcache: {type(e).__name__}")
        cache = _UNSET


def reset_cache_state(reset_disk_cache: bool = False) -> None:
    """Clear in-memory caches and optionally close/reset the lazy diskcache handle (for tests)."""
    global cache, _stale_detailed_indexers

    with _cache_lock:
        _memory_cache.clear()
        _indexer_memory_cache.clear()
        _clear_detailed_derived_state_locked()
        _torznab_negative_cache.clear()
        _browse_negative_cache.clear()
        _search_result_cache.clear()
        _stale_detailed_indexers = None
        if reset_disk_cache:
            if cache is not _UNSET and cache is not None and hasattr(cache, "close"):
                try:
                    cache.close()
                except Exception:  # noqa: BLE001
                    pass
            cache = _UNSET


def get_configured_indexers_from_cache(*, settings: Settings | None = None) -> list[str] | None:
    """
    Loads configured indexers from in-memory TTL cache first, falling back to diskcache on miss or expiry.
    Treats empty lists `[]` as valid cache hits and preserves remaining TTL from diskcache.
    Returns None if not found or unavailable.
    """
    now = time.monotonic()
    with _cache_lock:
        mem_entry = _indexer_memory_cache.get(CACHE_KEY)
        if mem_entry is not None:
            cached_val, expires_at = mem_entry
            if now < expires_at and isinstance(cached_val, list):
                return list(cached_val)
            _indexer_memory_cache.pop(CACHE_KEY, None)

    disk_cache = _get_disk_cache(settings=settings)
    if disk_cache is None:
        logger.debug("Cache not available")
        return None

    try:
        result, ttl = _read_disk_entry(disk_cache, CACHE_KEY)
        if isinstance(result, list) and ttl is not None:
            with _cache_lock:
                _indexer_memory_cache[CACHE_KEY] = (list(result), time.monotonic() + ttl)
            logger.debug(f"Retrieved {len(result)} indexers from cache")
            return list(result)
        return None
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error reading from cache: {type(e).__name__}")
        return None


def set_configured_indexers_in_cache(indexers: list[str], *, settings: Settings | None = None) -> bool:
    """
    Saves configured indexers to in-memory TTL cache first, with best-effort diskcache persistence.
    Returns True if the in-memory write succeeded, False on invalid input.
    """
    if not isinstance(indexers, list):
        logger.error("Invalid indexers data type for cache")
        return False

    with _cache_lock:
        _indexer_memory_cache[CACHE_KEY] = (list(indexers), time.monotonic() + CACHE_DURATION)

    disk_cache = _get_disk_cache(settings=settings)
    if disk_cache is None:
        logger.debug("Disk cache not available for writing; kept in-memory cache")
        return True

    try:
        disk_cache.set(CACHE_KEY, indexers, expire=CACHE_DURATION)
        logger.debug(f"Cached {len(indexers)} indexers")
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error writing to disk cache: {type(e).__name__}")

    return True


def peek_detailed_configured_indexers_from_memory() -> list[DetailedIndexer] | None:
    """
    Non-blocking memory-only read of cached detailed configured indexers.
    Evicts expired entries and returns None on miss without touching diskcache.
    """
    now = time.monotonic()
    with _cache_lock:
        mem_entry = _indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if mem_entry is None:
            return None
        cached_val, expires_at = mem_entry
        if now < expires_at and isinstance(cached_val, list):
            return list(cached_val)
        _indexer_memory_cache.pop(CACHE_KEY_DETAILED, None)
        _clear_detailed_derived_state_locked()
        return None


def peek_indexer_ids_from_memory() -> frozenset[str] | None:
    """
    Non-blocking memory-only read of configured indexer IDs from the derived set
    (or simple list fallback). Evicts expired entries and returns None on miss
    without touching diskcache.
    """
    now = time.monotonic()
    with _cache_lock:
        detailed_entry = _indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if detailed_entry is not None:
            cached_val, expires_at = detailed_entry
            if now < expires_at and isinstance(cached_val, list):
                return _indexer_ids_set
            _indexer_memory_cache.pop(CACHE_KEY_DETAILED, None)
            _clear_detailed_derived_state_locked()

        simple_entry = _indexer_memory_cache.get(CACHE_KEY)
        if simple_entry is not None:
            cached_simple, expires_at = simple_entry
            if now < expires_at and isinstance(cached_simple, list):
                return frozenset(cached_simple)
            _indexer_memory_cache.pop(CACHE_KEY, None)

        return None


def peek_all_indexer_search_capabilities_from_memory() -> dict[str, IndexerSearchCapabilities] | None:
    """
    Non-blocking memory-only read of cached Torznab search capabilities.
    Evicts expired entries and returns None on miss without touching diskcache.
    """
    now = time.monotonic()
    with _cache_lock:
        mem_entry = _indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if mem_entry is None:
            return None
        _, expires_at = mem_entry
        if now < expires_at:
            return dict(_indexer_capabilities_map)
        _indexer_memory_cache.pop(CACHE_KEY_DETAILED, None)
        _clear_detailed_derived_state_locked()
        return None


def get_detailed_configured_indexers_from_cache(*, settings: Settings | None = None) -> list[DetailedIndexer] | None:
    """
    Loads detailed configured indexers from in-memory TTL cache first, falling back to diskcache on miss or expiry.
    Treats empty lists `[]` as valid cache hits and preserves remaining TTL from diskcache.
    Returns None if not found or unavailable.
    """
    global _stale_detailed_indexers

    mem_cached = peek_detailed_configured_indexers_from_memory()
    if mem_cached is not None:
        return mem_cached

    disk_cache = _get_disk_cache(settings=settings)
    if disk_cache is None:
        logger.warning("Cache not available for detailed indexers")
        return None

    try:
        logger.info(f"Attempting to read detailed indexers from cache key: {CACHE_KEY_DETAILED}")
        result, ttl = _read_disk_entry(disk_cache, CACHE_KEY_DETAILED)
        logger.info(f"Cache get result: {type(result)}, length: {len(result) if isinstance(result, list) else 'N/A'}")

        if isinstance(result, list) and ttl is not None:
            with _cache_lock:
                _indexer_memory_cache[CACHE_KEY_DETAILED] = (list(result), time.monotonic() + ttl)
                _update_detailed_derived_state_locked(result)
                if result:
                    _stale_detailed_indexers = list(result)
            logger.info(f"Retrieved {len(result)} detailed indexers from cache")
            return list(result)
        logger.info("No valid detailed indexers found in cache")
        return None
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error reading detailed indexers from cache: {type(e).__name__}")
        return None


def set_detailed_configured_indexers_in_cache(
    indexers: list[DetailedIndexer],
    *,
    settings: Settings | None = None,
) -> bool:
    """
    Saves detailed configured indexers to in-memory TTL cache and stale fallback first,
    with best-effort diskcache persistence.
    Returns True if the in-memory write succeeded, False on invalid input.
    """
    global _stale_detailed_indexers

    if not isinstance(indexers, list):
        logger.error("Invalid detailed indexers data type for cache")
        return False

    # Validate structure
    if not all(
        isinstance(item, dict)
        and "id" in item
        and "site_link" in item
        and "categories" in item
        and isinstance(item["categories"], list)
        and all(isinstance(cat, str) for cat in item["categories"])
        for item in indexers
    ):
        logger.error("Invalid detailed indexers structure for cache")
        return False

    with _cache_lock:
        _indexer_memory_cache[CACHE_KEY_DETAILED] = (list(indexers), time.monotonic() + CACHE_DURATION)
        _update_detailed_derived_state_locked(indexers)
        if indexers:
            _stale_detailed_indexers = list(indexers)

    disk_cache = _get_disk_cache(settings=settings)
    if disk_cache is None:
        logger.warning("Disk cache not available for writing detailed indexers; kept in-memory cache")
        return True

    try:
        logger.info(f"Attempting to cache {len(indexers)} detailed indexers with key: {CACHE_KEY_DETAILED}")
        disk_cache.set(CACHE_KEY_DETAILED, indexers, expire=CACHE_DURATION)
        logger.info(f"Successfully cached {len(indexers)} detailed indexers")
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error writing detailed indexers to disk cache: {type(e).__name__}")

    return True


def get_all_indexer_search_capabilities_from_cache(
    *,
    settings: Settings | None = None,
) -> dict[str, IndexerSearchCapabilities]:
    """
    Return a shallow snapshot of cached Torznab search capabilities keyed by indexer ID.
    Reads from the O(1) derived map on warm hits and hydrates from diskcache on memory miss or expiry.
    """
    mem_caps = peek_all_indexer_search_capabilities_from_memory()
    if mem_caps is not None:
        return mem_caps

    if get_detailed_configured_indexers_from_cache(settings=settings) is None:
        return {}
    with _cache_lock:
        return dict(_indexer_capabilities_map)


def get_indexer_search_capabilities_from_cache(
    indexer_id: str,
    *,
    settings: Settings | None = None,
) -> IndexerSearchCapabilities | None:
    """Return cached Torznab search capabilities for a single indexer ID in O(1), or None if unavailable."""
    now = time.monotonic()
    with _cache_lock:
        mem_entry = _indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if mem_entry is not None:
            _, expires_at = mem_entry
            if now < expires_at:
                return _indexer_capabilities_map.get(indexer_id)
            _indexer_memory_cache.pop(CACHE_KEY_DETAILED, None)
            _clear_detailed_derived_state_locked()

    if get_detailed_configured_indexers_from_cache(settings=settings) is None:
        return None
    with _cache_lock:
        return _indexer_capabilities_map.get(indexer_id)


_NegativeCacheKey = tuple[str, str, tuple[str, ...]]


def _is_negative_cached(
    store: OrderedDict[_NegativeCacheKey, float],
    keys_to_check: list[_NegativeCacheKey],
) -> bool:
    now = time.monotonic()
    with _cache_lock:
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
    with _cache_lock:
        expired_keys = [k for k, exp in store.items() if exp <= now]
        for expired_key in expired_keys:
            store.pop(expired_key, None)
        store[key] = now + ttl
        store.move_to_end(key)
        while len(store) > max_entries:
            store.popitem(last=False)


def is_torznab_query_unsupported_in_cache(
    indexer_id: str,
    torznab_func: str,
    param_scope: tuple[str, ...],
) -> bool:
    """Check whether a Torznab function or parameter scope is negatively cached for indexer_id."""
    keys_to_check: list[_NegativeCacheKey] = [(indexer_id, torznab_func, ())]
    if param_scope:
        keys_to_check.append((indexer_id, torznab_func, param_scope))
    return _is_negative_cached(_torznab_negative_cache, keys_to_check)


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
        _torznab_negative_cache,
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
    with _cache_lock:
        _torznab_negative_cache.pop((indexer_id, torznab_func, ()), None)
        if param_scope:
            _torznab_negative_cache.pop((indexer_id, torznab_func, param_scope), None)


def clear_torznab_negative_cache() -> None:
    """Clear all negative Torznab capability entries from memory."""
    with _cache_lock:
        _torznab_negative_cache.clear()


def is_browse_backend_unsupported_in_cache(
    indexer_id: str,
    backend: str,
    category_scope: tuple[str, ...],
) -> bool:
    """Check whether queryless browse is negatively cached for (indexer_id, backend, category_scope)."""
    keys_to_check: list[_NegativeCacheKey] = [(indexer_id, backend, ())]
    if category_scope:
        keys_to_check.append((indexer_id, backend, category_scope))
    return _is_negative_cached(_browse_negative_cache, keys_to_check)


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
        _browse_negative_cache,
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
    with _cache_lock:
        _browse_negative_cache.pop((indexer_id, backend, ()), None)
        if category_scope:
            _browse_negative_cache.pop((indexer_id, backend, category_scope), None)


def clear_browse_negative_cache() -> None:
    """Clear all negative queryless browse entries from memory."""
    with _cache_lock:
        _browse_negative_cache.clear()


def get_stale_detailed_indexers_from_cache() -> list[DetailedIndexer] | None:
    """Return the last known detailed indexers for stale fallback during upstream failures."""
    with _cache_lock:
        if _stale_detailed_indexers:
            return list(_stale_detailed_indexers)
    return None


def set_stale_fallback_indexers_in_memory(
    detailed_indexers: list[DetailedIndexer],
    ttl_seconds: float,
) -> None:
    """
    Store stale fallback indexers in memory only with a short retry TTL without touching diskcache.
    Does not overwrite an existing unexpired in-memory entry that has a longer remaining TTL.
    """
    if ttl_seconds <= 0.0:
        return

    now = time.monotonic()
    new_expires_at = now + ttl_seconds
    simple_indexers = [indexer["id"] for indexer in detailed_indexers if "id" in indexer]

    with _cache_lock:
        existing_detailed = _indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if existing_detailed is None or existing_detailed[1] < new_expires_at:
            _indexer_memory_cache[CACHE_KEY_DETAILED] = (list(detailed_indexers), new_expires_at)
            _update_detailed_derived_state_locked(detailed_indexers)

        existing_simple = _indexer_memory_cache.get(CACHE_KEY)
        if existing_simple is None or existing_simple[1] < new_expires_at:
            _indexer_memory_cache[CACHE_KEY] = (simple_indexers, new_expires_at)


def get_jackett_cookie_from_cache() -> str | None:
    """
    Loads Jackett cookie from in-memory TTL cache only (never persisted to disk).
    Returns None if not found or expired.
    """
    now = time.monotonic()
    with _cache_lock:
        entry = _memory_cache.get(CACHE_KEY_COOKIE)
        if entry is not None:
            cookie, expires_at = entry
            if now < expires_at and isinstance(cookie, str):
                logger.debug("Retrieved Jackett cookie from in-memory cache")
                return cookie
            _memory_cache.pop(CACHE_KEY_COOKIE, None)
            logger.debug("Cached Jackett cookie expired and was evicted")

    logger.debug("No cached cookie found in memory")
    return None


def set_jackett_cookie_in_cache(cookie: str) -> bool:
    """
    Saves Jackett cookie to in-memory TTL cache only (never persisted to disk).
    Returns True if successful, False otherwise.
    """
    if not isinstance(cookie, str) or not cookie.strip():
        logger.error("Invalid cookie data type for cache")
        return False

    with _cache_lock:
        _memory_cache[CACHE_KEY_COOKIE] = (cookie, time.monotonic() + CACHE_COOKIE_DURATION)

    logger.info("Successfully cached Jackett cookie in memory")
    return True


def clear_jackett_cookie_cache() -> None:
    """
    Clears Jackett cookie from in-memory cache.
    """
    with _cache_lock:
        _memory_cache.pop(CACHE_KEY_COOKIE, None)
    logger.info("Cleared Jackett cookie from in-memory cache")


def _normalize_search_query(query: str) -> str:
    return " ".join(query.strip().lower().split())


def build_search_cache_key(
    *,
    query: str,
    categories: Iterable[str] | None = None,
    indexer_ids: Iterable[str] | None = None,
    structured: StructuredSearchParams | None = None,
    include_mirrors: bool = False,
) -> str:
    """Build a deterministic SHA-256 cache key for normalized public MCP search parameters."""
    normalized_categories = sorted({cat.strip() for cat in (categories or ()) if cat and cat.strip()})
    normalized_indexers: list[str] | str
    if indexer_ids is None:
        normalized_indexers = "*"
    else:
        normalized_indexers = sorted({idx.strip().lower() for idx in indexer_ids if idx and idx.strip()})

    structured_payload: dict[str, Any] | None = None
    if structured is not None and structured.is_structured:
        structured_payload = {
            "search_type": structured.search_type,
            "imdb_id": structured.imdb_id,
            "tmdb_id": structured.tmdb_id,
            "tvdb_id": structured.tvdb_id,
            "season": structured.season,
            "ep": structured.ep,
            "year": structured.year,
        }
        for key, value in (
            ("artist", structured.artist),
            ("album", structured.album),
            ("track", structured.track),
            ("label", structured.label),
            ("genre", structured.genre),
            ("author", structured.author),
            ("title", structured.title),
            ("publisher", structured.publisher),
        ):
            if value is not None:
                structured_payload[key] = value

    canonical = {
        "q": _normalize_search_query(query),
        "cats": normalized_categories,
        "indexers": normalized_indexers,
        "structured": structured_payload,
        "mirrors": bool(include_mirrors),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _prune_search_cache_locked(now: float, max_entries: int) -> None:
    expired_keys = [k for k, (_, exp) in _search_result_cache.items() if now >= exp]
    for k in expired_keys:
        _search_result_cache.pop(k, None)
    while len(_search_result_cache) > max_entries:
        _search_result_cache.popitem(last=False)


def get_search_results_from_cache(
    cache_key: str,
    *,
    settings: Settings | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """
    Look up cached normalized search results from the LRU-bounded in-memory OrderedDict,
    falling back to diskcache on miss. Returns None on miss, expiry, or when caching is disabled.
    """
    current = settings or get_settings()
    if current.MCP_SEARCH_CACHE_TTL_SECONDS <= 0.0 or current.MCP_SEARCH_CACHE_MAX_ENTRIES <= 0:
        return None

    current_time = time.monotonic() if now is None else now
    with _cache_lock:
        entry = _search_result_cache.get(cache_key)
        if entry is not None:
            payload, expires_at = entry
            if current_time < expires_at:
                _search_result_cache.move_to_end(cache_key)
                return payload
            _search_result_cache.pop(cache_key, None)

    disk_cache = _get_disk_cache(settings=current)
    if disk_cache is None:
        return None

    try:
        raw_val, remaining_ttl = _read_disk_entry(disk_cache, f"{_SEARCH_CACHE_DISK_PREFIX}{cache_key}")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed reading MCP search cache from diskcache (%s)", type(exc).__name__)
        return None

    if not isinstance(raw_val, dict) or remaining_ttl is None or remaining_ttl <= 0.0:
        return None

    bounded_ttl = min(remaining_ttl, current.MCP_SEARCH_CACHE_TTL_SECONDS)
    with _cache_lock:
        _search_result_cache[cache_key] = (raw_val, current_time + bounded_ttl)
        _search_result_cache.move_to_end(cache_key)
        _prune_search_cache_locked(current_time, current.MCP_SEARCH_CACHE_MAX_ENTRIES)
    return raw_val


def set_search_results_in_cache(
    cache_key: str,
    payload: dict[str, Any],
    *,
    ttl_seconds: float | None = None,
    max_entries: int | None = None,
    settings: Settings | None = None,
    now: float | None = None,
) -> None:
    """Store normalized public search results in the LRU-bounded in-memory cache and optional diskcache."""
    current = settings or get_settings()
    effective_ttl = current.MCP_SEARCH_CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    effective_max = current.MCP_SEARCH_CACHE_MAX_ENTRIES if max_entries is None else max_entries
    if effective_ttl <= 0.0 or effective_max <= 0:
        return

    current_time = time.monotonic() if now is None else now
    with _cache_lock:
        _search_result_cache[cache_key] = (payload, current_time + effective_ttl)
        _search_result_cache.move_to_end(cache_key)
        _prune_search_cache_locked(current_time, effective_max)

    disk_cache = _get_disk_cache(settings=current)
    if disk_cache is not None:
        try:
            disk_cache.set(f"{_SEARCH_CACHE_DISK_PREFIX}{cache_key}", payload, expire=effective_ttl)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed writing MCP search cache to diskcache (%s)", type(exc).__name__)


def clear_search_result_cache() -> None:
    """Clear all normalized MCP search results from the in-memory cache."""
    with _cache_lock:
        _search_result_cache.clear()
