"""Non-SSE torrent search aggregation for MCP."""

import asyncio
import json
import logging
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
from app.services.mcp_search.schemas import McpSearchOutput, McpSearchResultItem, _safe_error
from app.services.mcp_serializer import serialize_mcp_result
from app.services.resilience import CircuitBreaker
from app.services.resilience import circuit_breaker as default_circuit_breaker
from app.services.torznab import StructuredSearchParams
from app.services.utils import ResultDeduplicator

logger = logging.getLogger(__name__)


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
        )
        validated_categories = validate_categories(categories)
        validated_query = validate_query(
            query,
            max_length=settings.MAX_QUERY_LENGTH,
            allow_empty=validated_structured.has_media_id or bool(validated_categories),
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


def _decode_framed_entry(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, tuple) or len(entry) != 2:
        return None
    _, frame = entry
    if not isinstance(frame, bytes):
        return None
    raw = frame.strip()
    if raw.startswith(b"data:"):
        raw = raw[5:].strip()
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return decoded if isinstance(decoded, dict) else None


def _extract_raw_dicts_from_queue_item(item: dict[str, Any]) -> list[dict[str, Any]]:
    item_type = item.get("type")
    data = item.get("data")
    if item_type == "result" and isinstance(data, dict):
        return [data]
    if item_type == "result_batch" and isinstance(data, list):
        return [entry for entry in data if isinstance(entry, dict)]
    if item_type == "framed_result_batch" and isinstance(data, list):
        decoded = [_decode_framed_entry(entry) for entry in data]
        return [entry for entry in decoded if entry is not None]
    return []


def _sort_key_for_result(item: dict[str, Any]) -> tuple[int, int, str]:
    raw_seeders = item.get("Seeders")
    seeders = int(raw_seeders) if isinstance(raw_seeders, (int, float)) else -1
    raw_size = item.get("Size")
    size = int(raw_size) if isinstance(raw_size, (int, float)) else -1
    title = str(item.get("Title") or "")
    return (-seeders, -size, title.lower())


def _process_mcp_queue_item(
    item: dict[str, Any],
    *,
    deduplicator: ResultDeduplicator | None,
    collected: list[dict[str, Any]],
    completed_indexers: set[str],
    failed_indexers: set[str],
    indexer_errors: dict[str, str],
    settings: Settings,
) -> None:
    item_type = item.get("type")
    indexer_id = str(item.get("indexer_id", ""))
    if item_type in ("result", "result_batch", "framed_result_batch"):
        for raw_entry in _extract_raw_dicts_from_queue_item(item):
            if deduplicator is not None and deduplicator.is_duplicate(raw_entry):
                continue
            serialized = serialize_mcp_result(raw_entry, indexer_id=indexer_id, settings=settings)
            collected.append(serialized)
        return

    if item_type == "indexer_complete":
        completed_indexers.add(indexer_id)
    elif item_type == "indexer_error":
        failed_indexers.add(indexer_id)
        err_payload = item.get("data")
        raw_err = str(err_payload.get("error", "Upstream indexer error")) if isinstance(err_payload, dict) else "Error"
        indexer_errors[indexer_id] = _safe_error(raw_err, settings)


async def _collect_queue_results(
    result_queue: asyncio.Queue[dict[str, Any]],
    target_indexers: list[str],
    *,
    deduplicator: ResultDeduplicator | None,
    deadline_seconds: float,
    settings: Settings,
) -> tuple[list[dict[str, Any]], set[str], set[str], dict[str, str]]:
    collected: list[dict[str, Any]] = []
    completed: set[str] = set()
    failed: set[str] = set()
    indexer_errors: dict[str, str] = {}
    total_indexers = len(target_indexers)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, deadline_seconds)

    while len(completed) + len(failed) < total_indexers:
        remaining = deadline - loop.time()
        if remaining <= 0.0:
            break
        try:
            item = await asyncio.wait_for(result_queue.get(), timeout=remaining)
        except TimeoutError:
            break
        _process_mcp_queue_item(
            item,
            deduplicator=deduplicator,
            collected=collected,
            completed_indexers=completed,
            failed_indexers=failed,
            indexer_errors=indexer_errors,
            settings=settings,
        )

    for idx_id in target_indexers:
        if idx_id not in completed and idx_id not in failed:
            failed.add(idx_id)
            indexer_errors[idx_id] = "Timeout"

    return collected, completed, failed, indexer_errors


def _build_output_from_cached(cached_payload: dict[str, Any], limit: int) -> McpSearchOutput:
    raw_results = list(cached_payload.get("results", []))
    total_found = int(cached_payload.get("total_found", len(raw_results)))
    sliced = raw_results[:limit]
    return McpSearchOutput(
        results=[McpSearchResultItem.model_validate(item) for item in sliced],
        total_returned=len(sliced),
        total_found=total_found,
        truncated=total_found > len(sliced),
        cached=True,
        completed_indexers=list(cached_payload.get("completed_indexers", [])),
        failed_indexers=list(cached_payload.get("failed_indexers", [])),
        indexer_errors=dict(cached_payload.get("indexer_errors", {})),
    )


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
    include_mirrors: bool = False,
    limit: int | None = None,
    settings: Settings | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> McpSearchOutput:
    """
    Execute a bounded, non-SSE, public read-only torrent search across configured Jackett indexers.
    Always runs with force=False, consults the normalized TTL search cache, and scrubs all secrets.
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
        return _build_output_from_cached(cached_payload, effective_limit)

    try:
        jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers(settings=current)
    except AuthError as exc:
        raise RuntimeError(_safe_error(str(exc), current)) from exc

    invalid_indexers: list[str] = []
    if validated_indexers is not None:
        invalid_indexers = [idx for idx in validated_indexers if idx not in configured_indexers]
        target_indexers = [idx for idx in validated_indexers if idx in configured_indexers]
    else:
        target_indexers = sorted(configured_indexers)[: current.MCP_MAX_INDEXER_IDS]

    indexer_errors: dict[str, str] = {idx: "Indexer not found or not configured" for idx in invalid_indexers}
    if not target_indexers:
        return McpSearchOutput(
            results=[],
            total_returned=0,
            total_found=0,
            truncated=False,
            cached=False,
            completed_indexers=[],
            failed_indexers=sorted(invalid_indexers),
            indexer_errors=indexer_errors,
        )

    deduplicator = None if include_mirrors else ResultDeduplicator()
    deadline_seconds = current.MCP_SEARCH_DEADLINE_SECONDS
    search_deadline = time.monotonic() + deadline_seconds

    async with managed_indexer_tasks(
        target_indexers,
        validated_query,
        jackett_cookie,
        categories=validated_categories,
        force=False,
        structured=structured if structured.is_structured else None,
        search_deadline=search_deadline,
        circuit_breaker=active_cb,
        settings=current,
        preframe_sse=False,
    ) as result_queue:
        collected, completed, failed, run_errors = await _collect_queue_results(
            result_queue,
            target_indexers,
            deduplicator=deduplicator,
            deadline_seconds=deadline_seconds,
            settings=current,
        )

    indexer_errors.update(run_errors)
    all_failed = sorted(failed.union(invalid_indexers))
    all_completed = sorted(completed)

    collected.sort(key=_sort_key_for_result)
    total_found = len(collected)
    max_cached_results = collected[: current.MCP_SEARCH_MAX_LIMIT]

    cacheable_payload = {
        "results": max_cached_results,
        "total_found": total_found,
        "completed_indexers": all_completed,
        "failed_indexers": all_failed,
        "indexer_errors": indexer_errors,
    }
    await asyncio.to_thread(set_search_results_in_cache, cache_key, cacheable_payload, settings=current)

    sliced = max_cached_results[:effective_limit]
    return McpSearchOutput(
        results=[McpSearchResultItem.model_validate(item) for item in sliced],
        total_returned=len(sliced),
        total_found=total_found,
        truncated=total_found > len(sliced),
        cached=False,
        completed_indexers=all_completed,
        failed_indexers=all_failed,
        indexer_errors=indexer_errors,
    )
