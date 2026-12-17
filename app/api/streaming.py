import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Any

import orjson
from pydantic import BaseModel

from app.api.indexers import AuthError, _format_single_line_text, ensure_jackett_auth_and_indexers
from app.config import get_settings
from app.services.jackett_client import stream_jackett_results_for_indexer
from app.services.utils import ResultDeduplicator, trimmed_result

logger = logging.getLogger(__name__)

SEARCH_ERROR = "Unexpected error occurred during search"
CRITICAL_ERROR = "Critical error occurred"
STREAM_MEDIA_TYPE = "text/event-stream"
DEFAULT_QUEUE_MAXSIZE = 1000


class SearchCompletePayload(BaseModel):
    completed: list[str]
    failed: list[str]
    results_count: int = 0
    message: str | None = None


def format_sse_event(data: str, event: str | None = None) -> str:
    """
    Format a Server-Sent Events frame safely, preventing CR/LF frame injection.
    """
    if event is not None and ("\r" in event or "\n" in event):
        raise ValueError("SSE event name cannot contain line breaks")

    lines = data.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    parts: list[str] = []
    if event is not None:
        parts.append(f"event: {event}\n")
    for line in lines:
        parts.append(f"data: {line}\n")
    parts.append("\n")
    return "".join(parts)


def format_sse_result_bytes(result_data: dict[str, Any]) -> bytes:
    """
    Frame a compact JSON result payload directly as UTF-8 SSE bytes without decoding or line-splitting.
    Compact orjson.dumps output contains zero raw CR or LF bytes, preserving SSE frame safety.
    """
    return b"data: " + orjson.dumps(result_data) + b"\n\n"


def _format_search_complete(payload: SearchCompletePayload) -> str:
    encoded = orjson.dumps(payload.model_dump(exclude_none=True)).decode()
    return format_sse_event(encoded, event="search_complete")


@asynccontextmanager
async def managed_indexer_tasks(
    indexer_ids: Iterable[str],
    query: str,
    jackett_cookie: str,
    max_queue_size: int = DEFAULT_QUEUE_MAXSIZE,
    categories: list[str] | None = None,
    force: bool = False,
) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
    """
    Shared async context manager owning indexer search tasks.
    Cancels and awaits all unfinished tasks in a finally block on normal exit, timeout,
    GeneratorExit, or asyncio.CancelledError so zero tasks leak.
    """
    result_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max_queue_size)
    extra_kwargs: dict[str, Any] = {}
    if categories:
        extra_kwargs["categories"] = categories
    if force:
        extra_kwargs["force"] = True
    tasks: list[asyncio.Task[None]] = [
        asyncio.create_task(
            stream_jackett_results_for_indexer(indexer_id, query, result_queue, jackett_cookie, **extra_kwargs)
        )
        for indexer_id in indexer_ids
    ]
    try:
        yield result_queue
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


async def _dequeue_next_item(
    result_queue: asyncio.Queue[dict[str, Any]],
    deadline: float,
    loop: asyncio.AbstractEventLoop,
) -> dict[str, Any]:
    """Check deadline, drain buffered items via get_nowait(), and fall back to wait_for on QueueEmpty."""
    remaining = deadline - loop.time()
    if remaining <= 0:
        raise TimeoutError

    try:
        return result_queue.get_nowait()
    except asyncio.QueueEmpty:
        return await asyncio.wait_for(result_queue.get(), timeout=remaining)


def _format_result_item(
    item: dict[str, Any],
    indexer_id: str,
    deduplicator: ResultDeduplicator | None,
) -> bytes | None:
    """Validate, deduplicate, trim, and frame a single result item as compact SSE bytes."""
    try:
        raw_data = item.get("data")
        if not isinstance(raw_data, dict):
            raise TypeError(f"Expected dict result item, got {type(raw_data).__name__}")

        if deduplicator is not None and deduplicator.is_duplicate(raw_data):
            return None

        result_data = trimmed_result(raw_data)
        result_data["IndexerId"] = indexer_id
        return format_sse_result_bytes(result_data)
    except Exception as item_err:  # noqa: BLE001
        logger.warning(f"Skipping malformed result from indexer {indexer_id!r} ({type(item_err).__name__})")
        return None


def _format_indexer_error_event(item: dict[str, Any], indexer_id: str) -> str:
    err_payload = item.get("data")
    raw_error = str(err_payload.get("error", "Unknown error")) if isinstance(err_payload, dict) else "Unknown error"
    safe_error = _format_single_line_text(raw_error) or "Upstream indexer error"
    return format_sse_event(f"{indexer_id}: {safe_error}", event="indexer_error")


def _build_timeout_events(
    valid_indexers: set[str],
    completed_indexers: set[str],
    failed_indexers: set[str],
    is_single: bool,
) -> list[str]:
    remaining_indexers = list(valid_indexers.difference(completed_indexers, failed_indexers))
    events: list[str] = []
    for idx_id in remaining_indexers:
        failed_indexers.add(idx_id)
        events.append(format_sse_event(f"{idx_id}: Timeout", event="indexer_error"))
    if is_single:
        logger.warning(f"Single indexer search timeout: {remaining_indexers[0] if remaining_indexers else 'unknown'!r}")
    else:
        logger.warning(f"Search timeout: {len(remaining_indexers)} indexers timed out")
    return events


def _build_processing_error_event(valid_indexers: set[str], is_single: bool, exc: Exception) -> str:
    if is_single:
        idx = next(iter(valid_indexers), "unknown")
        logger.error(f"Error processing results from {idx!r} ({type(exc).__name__})")
        return format_sse_event(f"{idx}: Processing error", event="indexer_error")
    logger.error(f"Unexpected error during search ({type(exc).__name__})")
    return format_sse_event(SEARCH_ERROR, event="error")


async def process_results_queue(
    result_queue: asyncio.Queue[dict[str, Any]],
    valid_indexers: set[str],
    deduplicator: ResultDeduplicator | None = None,
    is_single: bool = False,
    deadline_seconds: float | None = None,
) -> AsyncIterator[str | bytes | dict[str, Any]]:
    """
    Common queue polling loop for SSE generators with bounded total search deadline,
    get_nowait() fast path, direct bytes framing for results, and per-item error isolation.
    """
    completed_indexers: set[str] = set()
    failed_indexers: set[str] = set()
    total_indexers = len(valid_indexers)
    results_streamed = 0

    total_timeout = deadline_seconds if deadline_seconds is not None else get_settings().SEARCH_DEADLINE_SECONDS
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, total_timeout)

    while len(completed_indexers) + len(failed_indexers) < total_indexers:
        try:
            item = await _dequeue_next_item(result_queue, deadline, loop)
            item_type = item.get("type")
            indexer_id = str(item.get("indexer_id", ""))

            if item_type == "result":
                frame = _format_result_item(item, indexer_id, deduplicator)
                if frame is not None:
                    yield frame
                    results_streamed += 1
            elif item_type == "indexer_complete":
                completed_indexers.add(indexer_id)
                yield format_sse_event(_format_single_line_text(indexer_id), event="indexer_complete")
            elif item_type == "indexer_error":
                failed_indexers.add(indexer_id)
                yield _format_indexer_error_event(item, indexer_id)

        except TimeoutError:
            for event in _build_timeout_events(valid_indexers, completed_indexers, failed_indexers, is_single):
                yield event
            break
        except Exception as e:  # noqa: BLE001
            yield _build_processing_error_event(valid_indexers, is_single, e)
            break

    yield {
        "completed": completed_indexers,
        "failed": failed_indexers,
        "results_streamed": results_streamed,
    }


async def event_generator(
    query: str,
    categories: list[str] | None = None,
    force: bool = False,
    include_mirrors: bool = False,
) -> AsyncGenerator[str | bytes, None]:
    """Stream individual results from all indexers in parallel as they arrive."""
    try:
        try:
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers()
        except AuthError as e:
            yield format_sse_event(_format_single_line_text(str(e)), event="error")
            return

        deduplicator = None if include_mirrors else ResultDeduplicator()
        stats: dict[str, Any] = {}

        async with managed_indexer_tasks(
            configured_indexers,
            query,
            jackett_cookie,
            categories=categories,
            force=force,
        ) as result_queue:
            async for event in process_results_queue(result_queue, configured_indexers, deduplicator):
                if isinstance(event, dict):
                    stats = event
                    break
                yield event

        payload = SearchCompletePayload(
            completed=sorted(stats.get("completed", set())),
            failed=sorted(stats.get("failed", set())),
            results_count=int(stats.get("results_streamed", 0)),
        )
        yield _format_search_complete(payload)

    except Exception as e:  # noqa: BLE001
        logger.error(f"Critical error in event generator ({type(e).__name__})")
        yield format_sse_event(CRITICAL_ERROR, event="error")


async def multiple_indexers_event_generator(
    indexer_ids: list[str],
    query: str,
    categories: list[str] | None = None,
    force: bool = False,
    include_mirrors: bool = False,
) -> AsyncGenerator[str | bytes, None]:
    """Stream individual results from specified indexers in parallel as they arrive."""
    try:
        try:
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers()
        except AuthError as e:
            yield format_sse_event(_format_single_line_text(str(e)), event="error")
            return

        invalid_indexers = [idx for idx in indexer_ids if idx not in configured_indexers]
        valid_indexers = [idx for idx in indexer_ids if idx in configured_indexers]

        if invalid_indexers:
            for invalid_id in invalid_indexers:
                yield format_sse_event(
                    f"{_format_single_line_text(invalid_id)}: Indexer not found or not configured",
                    event="indexer_error",
                )
            logger.warning(
                f"Invalid indexers requested (count={len(invalid_indexers)}, sample={invalid_indexers[:10]!r})"
            )

        if not valid_indexers:
            payload = SearchCompletePayload(
                completed=[],
                failed=invalid_indexers,
                results_count=0,
                message="No valid indexers provided",
            )
            yield _format_search_complete(payload)
            return

        deduplicator = None if include_mirrors else ResultDeduplicator()
        stats: dict[str, Any] = {}

        async with managed_indexer_tasks(
            valid_indexers,
            query,
            jackett_cookie,
            categories=categories,
            force=force,
        ) as result_queue:
            async for event in process_results_queue(result_queue, set(valid_indexers), deduplicator):
                if isinstance(event, dict):
                    stats = event
                    break
                yield event

        failed_indexers = set(stats.get("failed", set())).union(set(invalid_indexers))
        payload = SearchCompletePayload(
            completed=sorted(stats.get("completed", set())),
            failed=sorted(failed_indexers),
            results_count=int(stats.get("results_streamed", 0)),
        )
        yield _format_search_complete(payload)

    except Exception as e:  # noqa: BLE001
        logger.error(f"Critical error in multiple indexers generator ({type(e).__name__})")
        yield format_sse_event(CRITICAL_ERROR, event="error")


async def single_indexer_event_generator(
    indexer_id: str,
    query: str,
    categories: list[str] | None = None,
    force: bool = False,
) -> AsyncGenerator[str | bytes, None]:
    """Stream results from a single indexer."""
    try:
        try:
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers()
        except AuthError as e:
            yield format_sse_event(_format_single_line_text(str(e)), event="error")
            return

        if indexer_id not in configured_indexers:
            logger.error(f"Indexer not found: {indexer_id!r}")
            yield format_sse_event(
                f"Indexer '{_format_single_line_text(indexer_id)}' not found or not configured",
                event="error",
            )
            return

        stats: dict[str, Any] = {}

        async with managed_indexer_tasks(
            [indexer_id],
            query,
            jackett_cookie,
            categories=categories,
            force=force,
        ) as result_queue:
            async for event in process_results_queue(result_queue, {indexer_id}, is_single=True):
                if isinstance(event, dict):
                    stats = event
                    break
                yield event

        payload = SearchCompletePayload(
            completed=sorted(stats.get("completed", set())),
            failed=sorted(stats.get("failed", set())),
            results_count=int(stats.get("results_streamed", 0)),
        )
        yield _format_search_complete(payload)

    except Exception as e:  # noqa: BLE001
        logger.error(f"Critical error in single indexer generator ({type(e).__name__})")
        yield format_sse_event(CRITICAL_ERROR, event="error")
