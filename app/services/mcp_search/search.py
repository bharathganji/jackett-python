"""Non-SSE torrent search aggregation with single-flight coalescing for MCP."""

import asyncio
import time
from typing import Any

from fastapi import HTTPException

from app.api.indexers import AuthError, ensure_jackett_auth_and_indexers
from app.api.security import (
    validate_and_deduplicate_indexer_ids,
    validate_categories,
    validate_query,
    validate_structured_search_params,
)
from app.api.streaming import managed_indexer_tasks
from app.config import Settings, get_settings
from app.services.cache import (
    build_search_cache_key,
    get_search_results_from_cache,
    set_search_results_in_cache,
)
from app.services.mcp_search.collect import (
    _decode_framed_entry as _decode_framed_entry,
)
from app.services.mcp_search.collect import (
    _extract_raw_dicts_from_queue_item as _extract_raw_dicts_from_queue_item,
)
from app.services.mcp_search.collect import (
    _process_mcp_queue_item as _process_mcp_queue_item,
)
from app.services.mcp_search.collect import (
    _sort_key_for_result as _sort_key_for_result,
)
from app.services.mcp_search.collect import (
    build_output_from_cached,
    collect_queue_results,
    finalize_top_results,
)
from app.services.mcp_search.schemas import McpSearchOutput, _safe_error
from app.services.resilience import CircuitBreaker
from app.services.resilience import circuit_breaker as default_circuit_breaker
from app.services.torznab import StructuredSearchParams
from app.services.utils import ResultDeduplicator

_in_flight_searches: dict[str, asyncio.Task[dict[str, Any]]] = {}


def reset_in_flight_searches() -> None:
    """Cancel and clear the in-memory single-flight search table (for tests and shutdown)."""
    tasks = list(_in_flight_searches.values())
    _in_flight_searches.clear()
    for task in tasks:
        if not task.done():
            task.cancel()


async def close_in_flight_searches() -> None:
    """Cancel and await any detached in-flight MCP search tasks during application shutdown."""
    tasks = list(_in_flight_searches.values())
    _in_flight_searches.clear()
    pending = [task for task in tasks if not task.done()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def _consume_task_exception(task: asyncio.Task[dict[str, Any]]) -> None:
    if not task.cancelled():
        task.exception()


def _resolve_mcp_limit(limit: int | None, settings: Settings) -> int:
    if limit is None:
        return settings.MCP_SEARCH_DEFAULT_LIMIT
    if limit < 1 or limit > settings.MCP_SEARCH_MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {settings.MCP_SEARCH_MAX_LIMIT}")
    return limit


def _validate_mcp_search_inputs(
    *,
    query: str,
    indexer_ids: list[str] | None,
    categories: list[str] | None,
    search_type: str | None,
    imdb_id: str | None,
    tmdb_id: str | None,
    tvdb_id: str | None,
    season: int | None,
    episode: int | None,
    year: int | None,
    artist: str | None,
    album: str | None,
    track: str | None,
    label: str | None,
    genre: str | None,
    author: str | None,
    title: str | None,
    publisher: str | None,
    limit: int | None,
    settings: Settings,
) -> tuple[str, list[str] | None, list[str] | None, StructuredSearchParams, int]:
    effective_limit = _resolve_mcp_limit(limit, settings)
    try:
        validated_structured = validate_structured_search_params(
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
            episode=episode,
            year=year,
            artist=artist,
            album=album,
            track=track,
            label=label,
            genre=genre,
            author=author,
            title=title,
            publisher=publisher,
        )
        validated_categories = validate_categories(categories)
        validated_query = validate_query(
            query,
            max_length=settings.MAX_QUERY_LENGTH,
            allow_empty=validated_structured.allows_empty_query or bool(validated_categories),
        )
        validated_indexers = (
            validate_and_deduplicate_indexer_ids(indexer_ids, max_ids=settings.MCP_MAX_INDEXER_IDS)
            if indexer_ids is not None
            else None
        )
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else "Invalid search parameters"
        raise ValueError(_safe_error(detail, settings)) from exc

    return validated_query, validated_indexers, validated_categories, validated_structured, effective_limit


async def _execute_mcp_search(
    *,
    cache_key: str,
    validated_query: str,
    validated_indexers: list[str] | None,
    validated_categories: list[str] | None,
    structured: StructuredSearchParams,
    include_mirrors: bool,
    settings: Settings,
    circuit_breaker: CircuitBreaker,
) -> dict[str, Any]:
    try:
        jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers(settings=settings)
    except AuthError as exc:
        raise RuntimeError(_safe_error(str(exc), settings)) from exc

    invalid_indexers: list[str] = []
    if validated_indexers is not None:
        invalid_indexers = [idx for idx in validated_indexers if idx not in configured_indexers]
        target_indexers = [idx for idx in validated_indexers if idx in configured_indexers]
    else:
        target_indexers = sorted(configured_indexers)[: settings.MCP_MAX_INDEXER_IDS]

    indexer_errors: dict[str, str] = {idx: "Indexer not found or not configured" for idx in invalid_indexers}
    if not target_indexers:
        return {
            "results": [],
            "total_found": 0,
            "completed_indexers": [],
            "failed_indexers": sorted(invalid_indexers),
            "indexer_errors": indexer_errors,
        }

    deduplicator = None if include_mirrors else ResultDeduplicator()
    deadline_seconds = settings.MCP_SEARCH_DEADLINE_SECONDS
    search_deadline = time.monotonic() + deadline_seconds

    async with managed_indexer_tasks(
        target_indexers,
        validated_query,
        jackett_cookie,
        categories=validated_categories,
        force=False,
        structured=structured if structured.is_structured else None,
        search_deadline=search_deadline,
        circuit_breaker=circuit_breaker,
        settings=settings,
        preframe_sse=False,
    ) as result_queue:
        collected, completed, failed, run_errors = await collect_queue_results(
            result_queue,
            target_indexers,
            deduplicator=deduplicator,
            deadline_seconds=deadline_seconds,
            settings=settings,
        )

    indexer_errors.update(run_errors)
    all_failed = sorted(failed.union(invalid_indexers))
    all_completed = sorted(completed)
    max_cached_results, total_found = finalize_top_results(collected, settings)

    payload: dict[str, Any] = {
        "results": max_cached_results,
        "total_found": total_found,
        "completed_indexers": all_completed,
        "failed_indexers": all_failed,
        "indexer_errors": indexer_errors,
    }
    if all_completed or not all_failed:
        await asyncio.to_thread(set_search_results_in_cache, cache_key, payload, settings=settings)
    return payload


async def mcp_search_torrents(
    *,
    query: str = "",
    indexer_ids: list[str] | None = None,
    categories: list[str] | None = None,
    search_type: str | None = None,
    imdb_id: str | None = None,
    tmdb_id: str | None = None,
    tvdb_id: str | None = None,
    season: int | None = None,
    episode: int | None = None,
    year: int | None = None,
    artist: str | None = None,
    album: str | None = None,
    track: str | None = None,
    label: str | None = None,
    genre: str | None = None,
    author: str | None = None,
    title: str | None = None,
    publisher: str | None = None,
    include_mirrors: bool = False,
    limit: int | None = None,
    settings: Settings | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> McpSearchOutput:
    """
    Execute a bounded, non-SSE, public read-only torrent search across configured Jackett indexers.
    Always runs with force=False, consults the normalized TTL search cache, coalesces concurrent
    identical cold-cache misses via single-flight, and scrubs all secrets.
    """
    current = settings or get_settings()
    active_cb = circuit_breaker if circuit_breaker is not None else default_circuit_breaker

    validated_query, validated_indexers, validated_categories, structured, effective_limit = (
        _validate_mcp_search_inputs(
            query=query,
            indexer_ids=indexer_ids,
            categories=categories,
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
            episode=episode,
            year=year,
            artist=artist,
            album=album,
            track=track,
            label=label,
            genre=genre,
            author=author,
            title=title,
            publisher=publisher,
            limit=limit,
            settings=current,
        )
    )

    cache_key = build_search_cache_key(
        query=validated_query,
        categories=validated_categories,
        indexer_ids=validated_indexers,
        structured=structured if structured.is_structured else None,
        include_mirrors=include_mirrors,
    )
    cached_payload = await asyncio.to_thread(get_search_results_from_cache, cache_key, settings=current)
    if cached_payload is not None:
        return build_output_from_cached(cached_payload, effective_limit, cached=True)

    in_flight = _in_flight_searches.get(cache_key)
    if in_flight is None:

        async def _single_flight_runner() -> dict[str, Any]:
            try:
                return await _execute_mcp_search(
                    cache_key=cache_key,
                    validated_query=validated_query,
                    validated_indexers=validated_indexers,
                    validated_categories=validated_categories,
                    structured=structured,
                    include_mirrors=include_mirrors,
                    settings=current,
                    circuit_breaker=active_cb,
                )
            finally:
                if _in_flight_searches.get(cache_key) is asyncio.current_task():
                    _in_flight_searches.pop(cache_key, None)

        in_flight = asyncio.create_task(_single_flight_runner())
        in_flight.add_done_callback(_consume_task_exception)
        _in_flight_searches[cache_key] = in_flight

    payload = await asyncio.shield(in_flight)
    return build_output_from_cached(payload, effective_limit, cached=False)
