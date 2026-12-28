import contextlib
import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any, NotRequired, TypedDict

from app.services.torznab import IndexerSearchCapabilities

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
SEARCH_CACHE_DISK_PREFIX = "mcp_search_v1:"

UNSET: Any = object()
cache: Any = UNSET

cache_lock = threading.Lock()
# In-memory-only cookie cache: key -> (cookie_value, expires_at_monotonic)
memory_cache: dict[str, tuple[str, float]] = {}
# In-memory TTL cache for indexers: key -> (payload, expires_at_monotonic)
indexer_memory_cache: dict[str, tuple[Any, float]] = {}
# Derived O(1) map of indexer_id -> IndexerSearchCapabilities synchronized with CACHE_KEY_DETAILED
indexer_capabilities_map: dict[str, IndexerSearchCapabilities] = {}
# Derived immutable set of indexer IDs synchronized with CACHE_KEY_DETAILED
indexer_ids_set: frozenset[str] = frozenset()
# In-memory negative Torznab cache: (indexer_id, torznab_func, param_scope) -> expires_at_monotonic
torznab_negative_cache: OrderedDict[tuple[str, str, tuple[str, ...]], float] = OrderedDict()
torznab_negative_expiry_heap: list[tuple[float, tuple[str, str, tuple[str, ...]]]] = []
# In-memory negative queryless browse cache: (indexer_id, backend, category_scope) -> expires_at_monotonic
browse_negative_cache: OrderedDict[tuple[str, str, tuple[str, ...]], float] = OrderedDict()
browse_negative_expiry_heap: list[tuple[float, tuple[str, str, tuple[str, ...]]]] = []
# In-memory LRU-bounded TTL cache for normalized public MCP search results: key -> (payload, expires_at_monotonic)
search_result_cache: OrderedDict[str, tuple[dict[str, Any], float]] = OrderedDict()
search_result_expiry_heap: list[tuple[float, str]] = []
# Stale fallback copy of detailed indexers for transient upstream failures
stale_detailed_indexers: list[DetailedIndexer] | None = None
# Monotonic generation counter incremented whenever detailed indexers cache changes or is evicted
detailed_indexers_generation: int = 0


def build_capabilities_map(indexers: list[DetailedIndexer]) -> dict[str, IndexerSearchCapabilities]:
    caps_map: dict[str, IndexerSearchCapabilities] = {}
    for item in indexers:
        idx_id = item.get("id")
        caps = item.get("search_capabilities")
        if idx_id and caps is not None:
            caps_map[idx_id] = caps
    return caps_map


def build_indexer_ids_set(indexers: list[DetailedIndexer]) -> frozenset[str]:
    return frozenset(item["id"] for item in indexers if "id" in item)


def update_detailed_derived_state_locked(indexers: list[DetailedIndexer]) -> None:
    global indexer_ids_set, detailed_indexers_generation
    indexer_capabilities_map.clear()
    indexer_capabilities_map.update(build_capabilities_map(indexers))
    indexer_ids_set = build_indexer_ids_set(indexers)
    detailed_indexers_generation += 1


def clear_detailed_derived_state_locked() -> None:
    global indexer_ids_set, detailed_indexers_generation
    indexer_capabilities_map.clear()
    indexer_ids_set = frozenset()
    detailed_indexers_generation += 1


def get_detailed_indexers_cache_generation() -> int:
    """Return the monotonic generation counter for detailed configured indexers cache updates."""
    with cache_lock:
        return detailed_indexers_generation


def is_current_detailed_indexers_cache_snapshot(indexers: list[DetailedIndexer]) -> tuple[bool, int]:
    """
    Check whether `indexers` matches the current unexpired in-memory detailed indexers cache
    by object identity (O(I), immune to test-patched loaders bypassing cache).
    Returns (matches_cache, cache_generation).
    """
    now = time.monotonic()
    with cache_lock:
        mem_entry = indexer_memory_cache.get(CACHE_KEY_DETAILED)
        if mem_entry is None:
            return False, detailed_indexers_generation
        cached_val, expires_at = mem_entry
        if now >= expires_at or not isinstance(cached_val, list):
            indexer_memory_cache.pop(CACHE_KEY_DETAILED, None)
            clear_detailed_derived_state_locked()
            return False, detailed_indexers_generation
        if len(indexers) != len(cached_val):
            return False, detailed_indexers_generation
        matches = all(a is b for a, b in zip(indexers, cached_val, strict=True))
        return matches, detailed_indexers_generation


def close_cache() -> None:
    """Close the initialized diskcache handle safely and reset it to UNSET."""
    global cache

    with cache_lock:
        if cache is not UNSET and cache is not None and hasattr(cache, "close"):
            try:
                cache.close()
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Error closing diskcache: {type(e).__name__}")
        cache = UNSET


def reset_cache_state(reset_disk_cache: bool = False) -> None:
    """Clear in-memory caches and optionally close/reset the lazy diskcache handle (for tests)."""
    global cache, stale_detailed_indexers

    with cache_lock:
        memory_cache.clear()
        indexer_memory_cache.clear()
        clear_detailed_derived_state_locked()
        torznab_negative_cache.clear()
        torznab_negative_expiry_heap.clear()
        browse_negative_cache.clear()
        browse_negative_expiry_heap.clear()
        search_result_cache.clear()
        search_result_expiry_heap.clear()
        stale_detailed_indexers = None
        if reset_disk_cache:
            if cache is not UNSET and cache is not None and hasattr(cache, "close"):
                with contextlib.suppress(Exception):
                    cache.close()
            cache = UNSET
