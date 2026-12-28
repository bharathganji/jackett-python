"""Thread-safe generation-keyed derived caches for sanitized MCP list_indexers snapshots."""

import hashlib
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from app.api.routes import IndexerStatusItem
from app.config import Settings
from app.services.cache.state import DetailedIndexer, is_current_detailed_indexers_cache_snapshot
from app.services.mcp_search.schemas import McpIndexerListOutput
from app.services.resilience import CircuitBreaker

DEFAULT_CIRCUIT_STATUS: dict[str, str | float | int] = {
    "circuit_state": "closed",
    "cooldown_remaining_s": 0.0,
    "consecutive_failures": 0,
}


@dataclass(frozen=True)
class _CachedMcpBaseIndexers:
    cache_generation: int
    settings_fingerprint: str
    items: tuple[IndexerStatusItem, ...]


@dataclass(frozen=True)
class _CachedMcpIndexersSnapshot:
    cache_generation: int
    cb_id: int
    cb_generation: int
    settings_fingerprint: str
    items: tuple[IndexerStatusItem, ...]


_mcp_indexers_cache_lock = threading.Lock()
_cached_mcp_base_indexers: _CachedMcpBaseIndexers | None = None
_cached_mcp_indexers_snapshot: _CachedMcpIndexersSnapshot | None = None


def reset_mcp_indexers_cache() -> None:
    """Clear derived MCP base indexer and snapshot caches."""
    global _cached_mcp_base_indexers, _cached_mcp_indexers_snapshot
    with _mcp_indexers_cache_lock:
        _cached_mcp_base_indexers = None
        _cached_mcp_indexers_snapshot = None


def compute_settings_fingerprint(settings: Settings) -> str:
    """Compute a SHA-256 fingerprint of redaction settings without storing plaintext secrets."""
    raw = "\0".join(
        (
            settings.JACKETT_API_URL,
            settings.QBITTORRENT_URL,
            settings.TRANSMISSION_URL,
            settings.API_KEY,
            settings.APP_AUTH_TOKEN,
            settings.QBITTORRENT_PASSWORD,
            settings.TRANSMISSION_PASSWORD,
        )
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached_mcp_indexers_snapshot(
    cache_generation: int,
    cb_id: int,
    cb_generation: int,
    settings_fingerprint: str,
) -> tuple[IndexerStatusItem, ...] | None:
    """Return cached full snapshot items when generation, circuit breaker, and settings match."""
    with _mcp_indexers_cache_lock:
        snapshot = _cached_mcp_indexers_snapshot
        if (
            snapshot is not None
            and snapshot.cache_generation == cache_generation
            and snapshot.cb_id == cb_id
            and snapshot.cb_generation == cb_generation
            and snapshot.settings_fingerprint == settings_fingerprint
        ):
            return snapshot.items
    return None


def set_cached_mcp_indexers_snapshot(
    cache_generation: int,
    cb_id: int,
    cb_generation: int,
    settings_fingerprint: str,
    items: tuple[IndexerStatusItem, ...],
) -> None:
    """Store a full generation-keyed MCP list_indexers snapshot."""
    global _cached_mcp_indexers_snapshot
    with _mcp_indexers_cache_lock:
        _cached_mcp_indexers_snapshot = _CachedMcpIndexersSnapshot(
            cache_generation=cache_generation,
            cb_id=cb_id,
            cb_generation=cb_generation,
            settings_fingerprint=settings_fingerprint,
            items=items,
        )


def get_or_build_base_mcp_indexers(
    cache_generation: int,
    settings_fingerprint: str,
    build_fn: Callable[[], list[IndexerStatusItem]],
) -> tuple[IndexerStatusItem, ...]:
    """Return cached sanitized base IndexerStatusItem entries or build and cache them."""
    global _cached_mcp_base_indexers
    with _mcp_indexers_cache_lock:
        cached = _cached_mcp_base_indexers
        if (
            cached is not None
            and cached.cache_generation == cache_generation
            and cached.settings_fingerprint == settings_fingerprint
        ):
            return cached.items

    built = tuple(build_fn())
    with _mcp_indexers_cache_lock:
        _cached_mcp_base_indexers = _CachedMcpBaseIndexers(
            cache_generation=cache_generation,
            settings_fingerprint=settings_fingerprint,
            items=built,
        )
    return built


def build_cached_mcp_indexer_list(
    detailed_indexers: list[DetailedIndexer],
    active_cb: CircuitBreaker,
    settings: Settings,
    sanitize_fn: Callable[[Mapping[str, Any], Settings], dict[str, Any]],
) -> McpIndexerListOutput:
    """Build McpIndexerListOutput using generation-keyed snapshot and base-item caches."""
    cache_matches, cache_gen = is_current_detailed_indexers_cache_snapshot(detailed_indexers)
    settings_fp = compute_settings_fingerprint(settings)
    cb_id = id(active_cb)
    cb_gen = active_cb.generation
    cacheable = cache_matches and not active_cb.has_open_circuit()

    if cacheable:
        snapshot_items = get_cached_mcp_indexers_snapshot(cache_gen, cb_id, cb_gen, settings_fp)
        if snapshot_items is not None:
            return McpIndexerListOutput(indexers=list(snapshot_items), total=len(snapshot_items))

    if cache_matches:
        base_items = get_or_build_base_mcp_indexers(
            cache_gen,
            settings_fp,
            lambda: [
                IndexerStatusItem.model_validate({**sanitize_fn(indexer, settings), **DEFAULT_CIRCUIT_STATUS})
                for indexer in detailed_indexers
            ],
        )
        items = [base_item.model_copy(update=active_cb.get_status(base_item.id)) for base_item in base_items]
        if cacheable:
            set_cached_mcp_indexers_snapshot(cache_gen, cb_id, cb_gen, settings_fp, tuple(items))
        return McpIndexerListOutput(indexers=items, total=len(items))

    items = [
        IndexerStatusItem.model_validate({**sanitize_fn(indexer, settings), **active_cb.get_status(indexer["id"])})
        for indexer in detailed_indexers
    ]
    return McpIndexerListOutput(indexers=items, total=len(items))
