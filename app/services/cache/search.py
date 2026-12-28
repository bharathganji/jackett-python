import hashlib
import heapq
import json
import logging
import time
from collections.abc import Iterable
from typing import Any

from app.config import Settings, get_settings
from app.services.cache import state
from app.services.cache.disk import get_disk_cache, read_disk_entry
from app.services.cache.state import SEARCH_CACHE_DISK_PREFIX
from app.services.torznab import StructuredSearchParams

logger = logging.getLogger(__name__)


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
    if not state.search_result_cache:
        state.search_result_expiry_heap.clear()
        return

    while state.search_result_expiry_heap and state.search_result_expiry_heap[0][0] <= now:
        _, key = heapq.heappop(state.search_result_expiry_heap)
        entry = state.search_result_cache.get(key)
        if entry is not None and entry[1] <= now:
            state.search_result_cache.pop(key, None)

    while len(state.search_result_cache) > max_entries:
        state.search_result_cache.popitem(last=False)

    if len(state.search_result_expiry_heap) > max(max_entries * 2, 64):
        state.search_result_expiry_heap[:] = [(exp, key) for key, (_, exp) in state.search_result_cache.items()]
        heapq.heapify(state.search_result_expiry_heap)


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
    with state.cache_lock:
        entry = state.search_result_cache.get(cache_key)
        if entry is not None:
            payload, expires_at = entry
            if current_time < expires_at:
                state.search_result_cache.move_to_end(cache_key)
                return payload
            state.search_result_cache.pop(cache_key, None)

    disk_cache = get_disk_cache(settings=current)
    if disk_cache is None:
        return None

    try:
        raw_val, remaining_ttl = read_disk_entry(disk_cache, f"{SEARCH_CACHE_DISK_PREFIX}{cache_key}")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed reading MCP search cache from diskcache (%s)", type(exc).__name__)
        return None

    if not isinstance(raw_val, dict) or remaining_ttl is None or remaining_ttl <= 0.0:
        return None

    bounded_ttl = min(remaining_ttl, current.MCP_SEARCH_CACHE_TTL_SECONDS)
    expires_at = current_time + bounded_ttl
    with state.cache_lock:
        state.search_result_cache[cache_key] = (raw_val, expires_at)
        state.search_result_cache.move_to_end(cache_key)
        heapq.heappush(state.search_result_expiry_heap, (expires_at, cache_key))
        _prune_search_cache_locked(current_time, current.MCP_SEARCH_CACHE_MAX_ENTRIES)
    return raw_val


def _strip_ephemeral_tokens_for_disk(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of payload with memory-only inspect_token values omitted for diskcache."""
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        return payload
    cleaned_results = [
        {k: v for k, v in item.items() if k != "inspect_token"} if isinstance(item, dict) else item
        for item in raw_results
    ]
    return {**payload, "results": cleaned_results}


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
    expires_at = current_time + effective_ttl
    with state.cache_lock:
        state.search_result_cache[cache_key] = (payload, expires_at)
        state.search_result_cache.move_to_end(cache_key)
        heapq.heappush(state.search_result_expiry_heap, (expires_at, cache_key))
        _prune_search_cache_locked(current_time, effective_max)

    disk_cache = get_disk_cache(settings=current)
    if disk_cache is not None:
        disk_payload = _strip_ephemeral_tokens_for_disk(payload)
        try:
            disk_cache.set(f"{SEARCH_CACHE_DISK_PREFIX}{cache_key}", disk_payload, expire=effective_ttl)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed writing MCP search cache to diskcache (%s)", type(exc).__name__)


def clear_search_result_cache() -> None:
    """Clear all normalized MCP search results from the in-memory cache."""
    with state.cache_lock:
        state.search_result_cache.clear()
        state.search_result_expiry_heap.clear()
