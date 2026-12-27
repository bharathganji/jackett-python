import logging
import time

from app.config import Settings
from app.services.cache import state
from app.services.cache.disk import get_disk_cache, read_disk_entry
from app.services.cache.state import (
    CACHE_DURATION,
    CACHE_KEY,
    CACHE_KEY_DETAILED,
    DetailedIndexer,
    clear_detailed_derived_state_locked,
    update_detailed_derived_state_locked,
)
from app.services.torznab import IndexerSearchCapabilities

logger = logging.getLogger(__name__)


def get_configured_indexers_from_cache(*, settings: Settings | None = None) -> list[str] | None:
    """
    Loads configured indexers from in-memory TTL cache first, falling back to diskcache on miss or expiry.
    Treats empty lists `[]` as valid cache hits and preserves remaining TTL from diskcache.
    Returns None if not found or unavailable.
    """
    now = time.monotonic()
    with state.cache_lock:
        mem_entry = state.indexer_memory_cache.get(CACHE_KEY)
        if mem_entry is not None:
            cached_val, expires_at = mem_entry
            if now < expires_at and isinstance(cached_val, list):
                return list(cached_val)
            state.indexer_memory_cache.pop(CACHE_KEY, None)

    disk_cache = get_disk_cache(settings=settings)
    if disk_cache is None:
        logger.debug("Cache not available")
        return None

    try:
        result, ttl = read_disk_entry(disk_cache, CACHE_KEY)
        if isinstance(result, list) and ttl is not None:
            with state.cache_lock:
                state.indexer_memory_cache[CACHE_KEY] = (list(result), time.monotonic() + ttl)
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

    with state.cache_lock:
        state.indexer_memory_cache[CACHE_KEY] = (list(indexers), time.monotonic() + CACHE_DURATION)

    disk_cache = get_disk_cache(settings=settings)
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
    with state.cache_lock:
        mem_entry = state.indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if mem_entry is None:
            return None
        cached_val, expires_at = mem_entry
        if now < expires_at and isinstance(cached_val, list):
            return list(cached_val)
        state.indexer_memory_cache.pop(CACHE_KEY_DETAILED, None)
        clear_detailed_derived_state_locked()
        return None


def peek_indexer_ids_from_memory() -> frozenset[str] | None:
    """
    Non-blocking memory-only read of configured indexer IDs from the derived set
    (or simple list fallback). Evicts expired entries and returns None on miss
    without touching diskcache.
    """
    now = time.monotonic()
    with state.cache_lock:
        detailed_entry = state.indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if detailed_entry is not None:
            cached_val, expires_at = detailed_entry
            if now < expires_at and isinstance(cached_val, list):
                return state.indexer_ids_set
            state.indexer_memory_cache.pop(CACHE_KEY_DETAILED, None)
            clear_detailed_derived_state_locked()

        simple_entry = state.indexer_memory_cache.get(CACHE_KEY)
        if simple_entry is not None:
            cached_simple, expires_at = simple_entry
            if now < expires_at and isinstance(cached_simple, list):
                return frozenset(cached_simple)
            state.indexer_memory_cache.pop(CACHE_KEY, None)

        return None


def peek_all_indexer_search_capabilities_from_memory() -> dict[str, IndexerSearchCapabilities] | None:
    """
    Non-blocking memory-only read of cached Torznab search capabilities.
    Evicts expired entries and returns None on miss without touching diskcache.
    """
    now = time.monotonic()
    with state.cache_lock:
        mem_entry = state.indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if mem_entry is None:
            return None
        _, expires_at = mem_entry
        if now < expires_at:
            return dict(state.indexer_capabilities_map)
        state.indexer_memory_cache.pop(CACHE_KEY_DETAILED, None)
        clear_detailed_derived_state_locked()
        return None


def get_detailed_configured_indexers_from_cache(*, settings: Settings | None = None) -> list[DetailedIndexer] | None:
    """
    Loads detailed configured indexers from in-memory TTL cache first, falling back to diskcache on miss or expiry.
    Treats empty lists `[]` as valid cache hits and preserves remaining TTL from diskcache.
    Returns None if not found or unavailable.
    """
    mem_cached = peek_detailed_configured_indexers_from_memory()
    if mem_cached is not None:
        return mem_cached

    disk_cache = get_disk_cache(settings=settings)
    if disk_cache is None:
        logger.warning("Cache not available for detailed indexers")
        return None

    try:
        logger.info(f"Attempting to read detailed indexers from cache key: {CACHE_KEY_DETAILED}")
        result, ttl = read_disk_entry(disk_cache, CACHE_KEY_DETAILED)
        logger.info(f"Cache get result: {type(result)}, length: {len(result) if isinstance(result, list) else 'N/A'}")

        if isinstance(result, list) and ttl is not None:
            with state.cache_lock:
                state.indexer_memory_cache[CACHE_KEY_DETAILED] = (list(result), time.monotonic() + ttl)
                update_detailed_derived_state_locked(result)
                if result:
                    state.stale_detailed_indexers = list(result)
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

    with state.cache_lock:
        state.indexer_memory_cache[CACHE_KEY_DETAILED] = (list(indexers), time.monotonic() + CACHE_DURATION)
        update_detailed_derived_state_locked(indexers)
        if indexers:
            state.stale_detailed_indexers = list(indexers)

    disk_cache = get_disk_cache(settings=settings)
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
    with state.cache_lock:
        return dict(state.indexer_capabilities_map)


def get_indexer_search_capabilities_from_cache(
    indexer_id: str,
    *,
    settings: Settings | None = None,
) -> IndexerSearchCapabilities | None:
    """Return cached Torznab search capabilities for a single indexer ID in O(1), or None if unavailable."""
    now = time.monotonic()
    with state.cache_lock:
        mem_entry = state.indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if mem_entry is not None:
            _, expires_at = mem_entry
            if now < expires_at:
                return state.indexer_capabilities_map.get(indexer_id)
            state.indexer_memory_cache.pop(CACHE_KEY_DETAILED, None)
            clear_detailed_derived_state_locked()

    if get_detailed_configured_indexers_from_cache(settings=settings) is None:
        return None
    with state.cache_lock:
        return state.indexer_capabilities_map.get(indexer_id)


def get_stale_detailed_indexers_from_cache() -> list[DetailedIndexer] | None:
    """Return the last known detailed indexers for stale fallback during upstream failures."""
    with state.cache_lock:
        if state.stale_detailed_indexers:
            return list(state.stale_detailed_indexers)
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

    with state.cache_lock:
        existing_detailed = state.indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if existing_detailed is None or existing_detailed[1] < new_expires_at:
            state.indexer_memory_cache[CACHE_KEY_DETAILED] = (list(detailed_indexers), new_expires_at)
            update_detailed_derived_state_locked(detailed_indexers)

        existing_simple = state.indexer_memory_cache.get(CACHE_KEY)
        if existing_simple is None or existing_simple[1] < new_expires_at:
            state.indexer_memory_cache[CACHE_KEY] = (simple_indexers, new_expires_at)
