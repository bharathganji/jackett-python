"""Queue draining, result sorting, validation, and deferred inspect-token finalization for MCP search."""

import asyncio
import json
import logging
import time
from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.services.mcp_search.schemas import McpSearchOutput, McpSearchResultItem, _safe_error
from app.services.mcp_serializer import (
    extract_candidate_dl_url,
    is_inspect_token_live,
    issue_inspect_token,
    serialize_mcp_result,
)
from app.services.utils import ResultDeduplicator

logger = logging.getLogger(__name__)
DEFAULT_MCP_DRAIN_SLICE_SECONDS = 0.005


async def _maybe_yield_drain_slice(slice_started_at: float, yield_slice_seconds: float) -> float:
    """Yield control cooperatively when synchronous queue draining reaches the time-slice budget."""
    if yield_slice_seconds > 0.0 and (time.monotonic() - slice_started_at) >= yield_slice_seconds:
        await asyncio.sleep(0)
        return time.monotonic()
    return slice_started_at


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
    collected: list[tuple[dict[str, Any], str]],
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
            collected.append((raw_entry, indexer_id))
        return

    if item_type == "indexer_complete":
        completed_indexers.add(indexer_id)
    elif item_type == "indexer_error":
        failed_indexers.add(indexer_id)
        err_payload = item.get("data")
        raw_err = str(err_payload.get("error", "Upstream indexer error")) if isinstance(err_payload, dict) else "Error"
        indexer_errors[indexer_id] = _safe_error(raw_err, settings)


async def collect_queue_results(
    result_queue: asyncio.Queue[dict[str, Any]],
    target_indexers: list[str],
    *,
    deduplicator: ResultDeduplicator | None,
    deadline_seconds: float,
    settings: Settings,
    yield_slice_seconds: float = DEFAULT_MCP_DRAIN_SLICE_SECONDS,
) -> tuple[list[tuple[dict[str, Any], str]], set[str], set[str], dict[str, str]]:
    collected: list[tuple[dict[str, Any], str]] = []
    completed: set[str] = set()
    failed: set[str] = set()
    indexer_errors: dict[str, str] = {}
    total_indexers = len(target_indexers)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, deadline_seconds)
    slice_started_at = time.monotonic()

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
        slice_started_at = await _maybe_yield_drain_slice(slice_started_at, yield_slice_seconds)

    for idx_id in target_indexers:
        if idx_id not in completed and idx_id not in failed:
            failed.add(idx_id)
            indexer_errors[idx_id] = "Timeout"

    return collected, completed, failed, indexer_errors


def finalize_top_results(
    collected: list[tuple[dict[str, Any], str]],
    settings: Settings,
) -> tuple[list[dict[str, Any]], int]:
    """Sort raw candidates, slice to MCP_SEARCH_MAX_LIMIT, serialize, validate, and mint inspect tokens."""
    collected.sort(key=lambda pair: _sort_key_for_result(pair[0]))
    top_entries = collected[: settings.MCP_SEARCH_MAX_LIMIT]
    validated_items: list[dict[str, Any]] = []
    skipped_count = 0

    for raw_entry, indexer_id in top_entries:
        item_dict = serialize_mcp_result(
            raw_entry,
            indexer_id=indexer_id,
            settings=settings,
            include_inspect_token=False,
        )
        try:
            McpSearchResultItem.model_validate(item_dict)
        except ValidationError as exc:
            skipped_count += 1
            logger.warning("Skipping malformed MCP search result (%s)", type(exc).__name__)
            continue
        dl_url = extract_candidate_dl_url(raw_entry)
        if dl_url is not None:
            token = issue_inspect_token(dl_url, settings=settings)
            if token is not None:
                item_dict["inspect_token"] = token
        validated_items.append(item_dict)

    total_found = max(len(validated_items), len(collected) - skipped_count)
    return validated_items, total_found


def _strip_dead_inspect_token(item: dict[str, Any]) -> dict[str, Any]:
    token = item.get("inspect_token")
    if token is None:
        return item
    if isinstance(token, str) and is_inspect_token_live(token):
        return item
    return {k: v for k, v in item.items() if k != "inspect_token"}


def build_output_from_cached(cached_payload: dict[str, Any], limit: int, *, cached: bool = True) -> McpSearchOutput:
    raw_results = list(cached_payload.get("results", []))
    total_found = int(cached_payload.get("total_found", len(raw_results)))
    sliced = raw_results[:limit]
    validated_results: list[McpSearchResultItem] = []
    for raw_item in sliced:
        if not isinstance(raw_item, dict):
            continue
        clean_item = _strip_dead_inspect_token(raw_item) if cached else raw_item
        try:
            validated_results.append(McpSearchResultItem.model_validate(clean_item))
        except ValidationError as exc:
            logger.warning("Skipping invalid cached MCP search result (%s)", type(exc).__name__)
    return McpSearchOutput(
        results=validated_results,
        total_returned=len(validated_results),
        total_found=total_found,
        truncated=total_found > len(validated_results),
        cached=cached,
        completed_indexers=list(cached_payload.get("completed_indexers", [])),
        failed_indexers=list(cached_payload.get("failed_indexers", [])),
        indexer_errors=dict(cached_payload.get("indexer_errors", {})),
    )
