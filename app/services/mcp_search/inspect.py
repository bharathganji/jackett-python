"""MCP indexer listing and safe torrent/magnet inspection."""

import asyncio
import heapq
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any
from weakref import WeakKeyDictionary

import httpx
from fastapi import HTTPException

from app.api.indexers import load_detailed_indexers
from app.config import Settings, get_settings
from app.services.mcp_search.indexers_cache import (
    build_cached_mcp_indexer_list,
    reset_mcp_indexers_cache,
)
from app.services.mcp_search.schemas import (
    McpIndexerListOutput,
    McpInspectExtensionItem,
    McpInspectFileItem,
    McpInspectOutput,
    _safe_error,
)
from app.services.mcp_serializer import is_internal_or_secret_url, resolve_inspect_token
from app.services.mcp_url_policy import is_public_tracker_url
from app.services.resilience import CircuitBreaker
from app.services.resilience import circuit_breaker as default_circuit_breaker
from app.services.torrent_proxy.inspect import inspect_jackett_torrent, inspect_magnet_uri
from app.services.torrent_proxy.validation import (
    TorrentFetchError,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    validate_jackett_torrent_url,
)
from app.services.utils import sanitize_magnet_uri

logger = logging.getLogger(__name__)

_inspect_cache_lock = threading.Lock()
# Bounded LRU + TTL store: opaque inspect_token -> (sanitized McpInspectOutput, expires_at_monotonic)
_inspect_result_cache: OrderedDict[str, tuple[McpInspectOutput, float]] = OrderedDict()
_inspect_result_expiry_heap: list[tuple[float, str]] = []
_in_flight_inspects: dict[str, asyncio.Task[McpInspectOutput]] = {}
_inspect_semaphores: WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]] = WeakKeyDictionary()


def reset_mcp_inspect_state() -> None:
    """Clear inspect cache, derived indexers cache, cancel pending single-flight tasks, and reset semaphores."""
    with _inspect_cache_lock:
        _inspect_result_cache.clear()
        _inspect_result_expiry_heap.clear()
    reset_mcp_indexers_cache()
    tasks = list(_in_flight_inspects.values())
    _in_flight_inspects.clear()
    for task in tasks:
        if not task.done():
            task.cancel()
    _inspect_semaphores.clear()


async def close_in_flight_inspects() -> None:
    """Cancel and await any detached in-flight MCP torrent inspect tasks during shutdown."""
    tasks = list(_in_flight_inspects.values())
    _in_flight_inspects.clear()
    pending = [task for task in tasks if not task.done()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def _consume_inspect_task_exception(task: asyncio.Task[McpInspectOutput]) -> None:
    if not task.cancelled():
        task.exception()


def _get_inspect_semaphore(settings: Settings) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    limit = settings.MCP_INSPECT_MAX_CONCURRENT_FETCHES
    existing = _inspect_semaphores.get(loop)
    if existing is None or existing[0] != limit:
        sem = asyncio.Semaphore(limit)
        _inspect_semaphores[loop] = (limit, sem)
        return sem
    return existing[1]


def _prune_inspect_cache_locked(now: float, max_entries: int) -> None:
    if not _inspect_result_cache:
        _inspect_result_expiry_heap.clear()
        return

    while _inspect_result_expiry_heap and _inspect_result_expiry_heap[0][0] <= now:
        _, tok = heapq.heappop(_inspect_result_expiry_heap)
        entry = _inspect_result_cache.get(tok)
        if entry is not None and entry[1] <= now:
            _inspect_result_cache.pop(tok, None)

    while len(_inspect_result_cache) > max_entries:
        _inspect_result_cache.popitem(last=False)

    if len(_inspect_result_expiry_heap) > max(max_entries * 2, 64):
        _inspect_result_expiry_heap[:] = [(exp, tok) for tok, (_, exp) in _inspect_result_cache.items()]
        heapq.heapify(_inspect_result_expiry_heap)


def _get_cached_inspect_result(
    token: str,
    *,
    settings: Settings,
    now: float | None = None,
) -> McpInspectOutput | None:
    if settings.MCP_INSPECT_CACHE_TTL_SECONDS <= 0.0 or settings.MCP_INSPECT_CACHE_MAX_ENTRIES <= 0:
        return None
    current_time = time.monotonic() if now is None else now
    with _inspect_cache_lock:
        entry = _inspect_result_cache.get(token)
        if entry is None:
            return None
        cached_output, expires_at = entry
        if current_time >= expires_at:
            _inspect_result_cache.pop(token, None)
            return None
        _inspect_result_cache.move_to_end(token)
        return cached_output.model_copy(deep=True, update={"cached": True})


def _set_cached_inspect_result(
    token: str,
    output: McpInspectOutput,
    *,
    settings: Settings,
    now: float | None = None,
) -> None:
    ttl = settings.MCP_INSPECT_CACHE_TTL_SECONDS
    max_entries = settings.MCP_INSPECT_CACHE_MAX_ENTRIES
    if ttl <= 0.0 or max_entries <= 0:
        return
    current_time = time.monotonic() if now is None else now
    expires_at = current_time + ttl
    snapshot = output.model_copy(deep=True, update={"cached": False})
    with _inspect_cache_lock:
        _inspect_result_cache[token] = (snapshot, expires_at)
        _inspect_result_cache.move_to_end(token)
        heapq.heappush(_inspect_result_expiry_heap, (expires_at, token))
        _prune_inspect_cache_locked(current_time, max_entries)


def _sanitize_indexer_item(raw_indexer: Mapping[str, Any], settings: Settings) -> dict[str, Any]:
    cleaned = dict(raw_indexer)
    site_link = cleaned.get("site_link")
    if isinstance(site_link, str) and is_internal_or_secret_url(
        site_link,
        settings.JACKETT_API_URL,
        extra_internal_urls=(settings.QBITTORRENT_URL, settings.TRANSMISSION_URL),
    ):
        cleaned["site_link"] = ""
    last_error = cleaned.get("last_error")
    if isinstance(last_error, str) and last_error:
        cleaned["last_error"] = _safe_error(last_error, settings)
    description = cleaned.get("description")
    if isinstance(description, str) and description:
        cleaned["description"] = _safe_error(description, settings)
    return cleaned


async def mcp_list_indexers(
    *,
    settings: Settings | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> McpIndexerListOutput:
    """
    List configured indexers with categories, subcategories, tags, search capabilities,
    and live circuit breaker status. Always enforces refresh=False.
    """
    current = settings or get_settings()
    active_cb = circuit_breaker if circuit_breaker is not None else default_circuit_breaker

    try:
        detailed_indexers = await load_detailed_indexers(refresh=False, settings=current)
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else "Failed to load indexers"
        raise RuntimeError(_safe_error(detail, current)) from exc
    except Exception as exc:
        logger.error("MCP list_indexers failed (%s)", type(exc).__name__)
        raise RuntimeError("Failed to load configured indexers") from exc

    return build_cached_mcp_indexer_list(detailed_indexers, active_cb, current, _sanitize_indexer_item)


def _apply_mcp_inspect_caps(
    raw_meta: dict[str, Any],
    settings: Settings,
    *,
    cached: bool = False,
) -> McpInspectOutput:
    max_files = settings.MCP_INSPECT_MAX_FILES
    files = list(raw_meta.get("files", []))
    truncated = bool(raw_meta.get("truncated", False))
    if len(files) > max_files:
        files = files[:max_files]
        truncated = True

    max_extensions = settings.MCP_INSPECT_MAX_EXTENSIONS
    raw_extensions = list(raw_meta.get("extensions", []))
    extensions_truncated = len(raw_extensions) > max_extensions
    if extensions_truncated:
        raw_extensions = raw_extensions[:max_extensions]

    suspicious = list(raw_meta.get("suspicious_files", []))[:max_files]
    comment = raw_meta.get("comment")
    safe_comment = _safe_error(comment, settings) if isinstance(comment, str) and comment else None
    extra_internal = (settings.QBITTORRENT_URL, settings.TRANSMISSION_URL)
    trackers = [
        tracker
        for tracker in raw_meta.get("trackers", [])
        if isinstance(tracker, str)
        and is_public_tracker_url(tracker, settings.JACKETT_API_URL, extra_internal_urls=extra_internal)
    ][: settings.MCP_INSPECT_MAX_TRACKERS]

    return McpInspectOutput(
        source=raw_meta["source"],
        name=raw_meta.get("name"),
        total_size=int(raw_meta.get("total_size", 0)),
        total_files=int(raw_meta.get("total_files", 0)),
        truncated=truncated,
        extensions_truncated=extensions_truncated,
        cached=cached,
        files=[McpInspectFileItem.model_validate(entry) for entry in files],
        extensions=[McpInspectExtensionItem.model_validate(entry) for entry in raw_extensions],
        suspicious_files=suspicious,
        is_private=bool(raw_meta.get("is_private", False)),
        comment=safe_comment,
        creation_date=raw_meta.get("creation_date"),
        piece_length=raw_meta.get("piece_length"),
        piece_count=raw_meta.get("piece_count"),
        trackers=trackers,
        info_hash=raw_meta.get("info_hash"),
    )


async def _fetch_and_sanitize_torrent(
    validated_url: str,
    *,
    settings: Settings,
    http_client: httpx.AsyncClient | None,
) -> McpInspectOutput:
    semaphore = _get_inspect_semaphore(settings)
    async with semaphore:
        try:
            raw_meta = await inspect_jackett_torrent(validated_url, settings=settings, http_client=http_client)
        except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError) as exc:
            raise RuntimeError(_safe_error(str(exc), settings)) from exc
        except Exception as exc:
            logger.error("MCP inspect_torrent failed (%s)", type(exc).__name__)
            raise RuntimeError("Failed to inspect torrent") from exc
    return _apply_mcp_inspect_caps(raw_meta, settings, cached=False)


async def mcp_inspect_torrent(
    *,
    magnet_uri: str | None = None,
    inspect_token: str | None = None,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> McpInspectOutput:
    """
    Safely inspect a magnet: URI or an opaque inspect_token issued by search_torrents.
    Rejects raw HTTP(S) URLs, forged tokens, and expired tokens without making outbound HTTP requests.
    """
    current = settings or get_settings()
    has_magnet = bool(magnet_uri and magnet_uri.strip())
    has_token = bool(inspect_token and inspect_token.strip())

    if has_magnet == has_token:
        raise ValueError("Provide exactly one of 'magnet_uri' or 'inspect_token'")

    if has_magnet:
        assert magnet_uri is not None
        validated_magnet = sanitize_magnet_uri(magnet_uri)
        if validated_magnet is None:
            raise ValueError("Invalid magnet_uri: expected a valid magnet: URI")
        return _apply_mcp_inspect_caps(inspect_magnet_uri(validated_magnet), current, cached=False)

    assert inspect_token is not None
    normalized_token = inspect_token.strip()
    resolved_url = resolve_inspect_token(normalized_token)
    if resolved_url is None:
        raise ValueError("Invalid or expired inspect_token")

    try:
        validated_url = validate_jackett_torrent_url(resolved_url, current.JACKETT_API_URL)
    except TorrentUrlValidationError as exc:
        raise ValueError("Invalid or expired inspect_token") from exc

    cached_output = _get_cached_inspect_result(normalized_token, settings=current)
    if cached_output is not None:
        return cached_output

    in_flight = _in_flight_inspects.get(normalized_token)
    if in_flight is None or in_flight.done():

        async def _single_flight_inspect_runner() -> McpInspectOutput:
            try:
                output = await _fetch_and_sanitize_torrent(
                    validated_url,
                    settings=current,
                    http_client=http_client,
                )
                _set_cached_inspect_result(normalized_token, output, settings=current)
                return output
            finally:
                if _in_flight_inspects.get(normalized_token) is asyncio.current_task():
                    _in_flight_inspects.pop(normalized_token, None)

        in_flight = asyncio.create_task(_single_flight_inspect_runner())
        in_flight.add_done_callback(_consume_inspect_task_exception)
        _in_flight_inspects[normalized_token] = in_flight

    result = await asyncio.shield(in_flight)
    return result.model_copy(deep=True, update={"cached": False})
