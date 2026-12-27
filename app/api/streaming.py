import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Iterable
from collections.abc import Set as AbstractSet
from contextlib import asynccontextmanager
from typing import Any

from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.api.indexers import AuthError, _format_single_line_text, ensure_jackett_auth_and_indexers
from app.config import Settings, get_settings
from app.services.cache import (
    get_all_indexer_search_capabilities_from_cache,
    peek_all_indexer_search_capabilities_from_memory,
)
from app.services.jackett_client import stream_jackett_results_for_indexer
from app.services.resilience import CircuitBreaker
from app.services.torznab import IndexerSearchCapabilities, StructuredSearchParams
from app.services.utils import ResultDeduplicator, trimmed_result
from app.services.utils import format_sse_result_bytes as format_sse_result_bytes

logger = logging.getLogger(__name__)

SEARCH_ERROR = "Unexpected error occurred during search"
CRITICAL_ERROR = "Critical error occurred"
STREAM_MEDIA_TYPE = "text/event-stream"
SSE_KEEPALIVE_FRAME = ": keepalive\n\n"
SSE_RESPONSE_HEADERS: dict[str, str] = {
    "X-Accel-Buffering": "no",
    "Cache-Control": "no-cache, no-store, no-transform",
}
DEFAULT_QUEUE_MAXSIZE = 1000
DEFAULT_SSE_BATCH_MAX_FRAMES = 50
DEFAULT_SSE_BATCH_MAX_BYTES = 65536
DEFAULT_SSE_DRAIN_SLICE_SECONDS = 0.005
_KEEPALIVE_SENTINEL: Any = object()


def create_sse_response(content: AsyncIterable[str | bytes]) -> StreamingResponse:
    """Create a StreamingResponse configured with SSE media type and anti-buffering headers."""
    return StreamingResponse(
        content,
        media_type=STREAM_MEDIA_TYPE,
        headers=dict(SSE_RESPONSE_HEADERS),
    )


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


def _format_search_start(total_indexers: int) -> str:
    encoded = json.dumps({"total_indexers": total_indexers}, separators=(",", ":"), ensure_ascii=False)
    return format_sse_event(encoded, event="search_start")


def _format_search_complete(payload: SearchCompletePayload) -> str:
    encoded = json.dumps(payload.model_dump(exclude_none=True), separators=(",", ":"), ensure_ascii=False)
    return format_sse_event(encoded, event="search_complete")


async def _load_cached_capabilities_snapshot(
    *,
    settings: Settings | None = None,
) -> dict[str, IndexerSearchCapabilities]:
    mem_caps = peek_all_indexer_search_capabilities_from_memory()
    if mem_caps is not None:
        return mem_caps
    return await asyncio.to_thread(get_all_indexer_search_capabilities_from_cache, settings=settings)


async def _build_indexer_task_kwargs(
    *,
    categories: list[str] | None,
    force: bool,
    preframe_sse: bool,
    structured: StructuredSearchParams | None,
    search_deadline: float | None,
    circuit_breaker: CircuitBreaker | None,
    settings: Settings | None,
) -> dict[str, Any]:
    extra_kwargs: dict[str, Any] = {}
    if categories:
        extra_kwargs["categories"] = categories
    if force:
        extra_kwargs["force"] = True
    if not preframe_sse:
        extra_kwargs["preframe_sse"] = False
    if structured is not None and structured.is_structured:
        extra_kwargs["structured"] = structured
        extra_kwargs["capabilities_snapshot"] = await _load_cached_capabilities_snapshot(settings=settings)
    if search_deadline is not None:
        extra_kwargs["search_deadline"] = search_deadline
    if circuit_breaker is not None:
        extra_kwargs["circuit_breaker"] = circuit_breaker
    if settings is not None:
        extra_kwargs["settings"] = settings
    return extra_kwargs


@asynccontextmanager
async def managed_indexer_tasks(
    indexer_ids: Iterable[str],
    query: str,
    jackett_cookie: str,
    max_queue_size: int = DEFAULT_QUEUE_MAXSIZE,
    categories: list[str] | None = None,
    force: bool = False,
    structured: StructuredSearchParams | None = None,
    search_deadline: float | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    settings: Settings | None = None,
    preframe_sse: bool = True,
) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
    """
    Shared async context manager owning indexer search tasks.
    Cancels and awaits all unfinished tasks in a finally block on normal exit, timeout,
    GeneratorExit, or asyncio.CancelledError so zero tasks leak.
    """
    result_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max_queue_size)
    extra_kwargs = await _build_indexer_task_kwargs(
        categories=categories,
        force=force,
        preframe_sse=preframe_sse,
        structured=structured,
        search_deadline=search_deadline,
        circuit_breaker=circuit_breaker,
        settings=settings,
    )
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


async def _dequeue_next_item_with_wait_flag(
    result_queue: asyncio.Queue[dict[str, Any]],
    deadline: float,
    loop: asyncio.AbstractEventLoop,
    *,
    has_buffered: bool = False,
    keepalive_interval: float = 0.0,
) -> tuple[Any, bool]:
    """
    Check deadline and drain buffered items via get_nowait().
    Returns (item, suspended) where suspended is True if the call awaited result_queue.get().
    When has_buffered is True and the queue is empty, return (None, False) so the caller flushes immediately.
    Otherwise await the next item up to min(remaining, keepalive_interval), returning
    (_KEEPALIVE_SENTINEL, True) on idle keepalive wake without extending the total deadline.
    """
    remaining = deadline - loop.time()
    if remaining <= 0:
        raise TimeoutError

    try:
        return result_queue.get_nowait(), False
    except asyncio.QueueEmpty:
        if has_buffered:
            return None, False
        if keepalive_interval > 0.0 and keepalive_interval < remaining:
            try:
                return await asyncio.wait_for(result_queue.get(), timeout=keepalive_interval), True
            except TimeoutError:
                return _KEEPALIVE_SENTINEL, True
        return await asyncio.wait_for(result_queue.get(), timeout=remaining), True


async def _dequeue_next_item(
    result_queue: asyncio.Queue[dict[str, Any]],
    deadline: float,
    loop: asyncio.AbstractEventLoop,
    *,
    has_buffered: bool = False,
    keepalive_interval: float = 0.0,
) -> Any:
    """
    Check deadline and drain buffered items via get_nowait().
    When has_buffered is True and the queue is empty, return None so the caller flushes immediately.
    Otherwise await the next item up to min(remaining, keepalive_interval), returning
    _KEEPALIVE_SENTINEL on idle keepalive wake without extending the total deadline.
    """
    item, _ = await _dequeue_next_item_with_wait_flag(
        result_queue,
        deadline,
        loop,
        has_buffered=has_buffered,
        keepalive_interval=keepalive_interval,
    )
    return item


def _format_raw_result(
    raw_data: Any,
    indexer_id: str,
    deduplicator: ResultDeduplicator | None,
) -> bytes | None:
    """Validate, deduplicate, trim, and frame one raw result dict as compact SSE bytes."""
    try:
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


def _format_result_item(
    item: dict[str, Any],
    indexer_id: str,
    deduplicator: ResultDeduplicator | None,
) -> bytes | None:
    """Validate, deduplicate, trim, and frame a single result item as compact SSE bytes."""
    return _format_raw_result(item.get("data"), indexer_id, deduplicator)


def _format_indexer_error_event(
    item: dict[str, Any],
    indexer_id: str,
    *,
    settings: Settings | None = None,
) -> str:
    err_payload = item.get("data")
    raw_error = str(err_payload.get("error", "Unknown error")) if isinstance(err_payload, dict) else "Unknown error"
    safe_error = _format_single_line_text(raw_error, settings=settings) or "Upstream indexer error"
    return format_sse_event(f"{indexer_id}: {safe_error}", event="indexer_error")


def _build_timeout_events(
    valid_indexers: AbstractSet[str],
    completed_indexers: set[str],
    failed_indexers: set[str],
    is_single: bool,
) -> list[str]:
    remaining_indexers = list(set(valid_indexers).difference(completed_indexers, failed_indexers))
    events: list[str] = []
    for idx_id in remaining_indexers:
        failed_indexers.add(idx_id)
        events.append(format_sse_event(f"{idx_id}: Timeout", event="indexer_error"))
    if is_single:
        logger.warning(f"Single indexer search timeout: {remaining_indexers[0] if remaining_indexers else 'unknown'!r}")
    else:
        logger.warning(f"Search timeout: {len(remaining_indexers)} indexers timed out")
    return events


def _build_processing_error_event(valid_indexers: AbstractSet[str], is_single: bool, exc: Exception) -> str:
    if is_single:
        idx = next(iter(valid_indexers), "unknown")
        logger.error(f"Error processing results from {idx!r} ({type(exc).__name__})")
        return format_sse_event(f"{idx}: Processing error", event="indexer_error")
    logger.error(f"Unexpected error during search ({type(exc).__name__})")
    return format_sse_event(SEARCH_ERROR, event="error")


def _format_control_event(
    item: dict[str, Any],
    item_type: Any,
    indexer_id: str,
    completed_indexers: set[str],
    failed_indexers: set[str],
    settings: Settings | None,
) -> str | None:
    if item_type == "indexer_complete":
        completed_indexers.add(indexer_id)
        return format_sse_event(_format_single_line_text(indexer_id, settings=settings), event="indexer_complete")
    if item_type == "indexer_error":
        failed_indexers.add(indexer_id)
        return _format_indexer_error_event(item, indexer_id, settings=settings)
    return None


class _FrameBuffer:
    """Bounded in-memory accumulator for coalescing SSE result byte frames."""

    def __init__(self, max_frames: int, max_bytes: int) -> None:
        self._frames: list[bytes] = []
        self._size = 0
        self._max_frames = max(1, max_frames)
        self._max_bytes = max(1, max_bytes)

    def __bool__(self) -> bool:
        return bool(self._frames)

    def append_and_maybe_flush(self, frame: bytes) -> bytes | None:
        self._frames.append(frame)
        self._size += len(frame)
        if len(self._frames) >= self._max_frames or self._size >= self._max_bytes:
            return self.flush()
        return None

    def flush(self) -> bytes | None:
        if not self._frames:
            return None
        chunk = b"".join(self._frames)
        self._frames.clear()
        self._size = 0
        return chunk


def _handle_result_batch(
    raw_batch: Any,
    indexer_id: str,
    buffer: _FrameBuffer,
    deduplicator: ResultDeduplicator | None,
) -> tuple[list[str | bytes], int]:
    if not isinstance(raw_batch, list):
        logger.warning(f"Skipping malformed result batch from indexer {indexer_id!r} ({type(raw_batch).__name__})")
        return [], 0
    events: list[str | bytes] = []
    streamed = 0
    for raw_entry in raw_batch:
        frame = _format_raw_result(raw_entry, indexer_id, deduplicator)
        if frame is None:
            continue
        streamed += 1
        flushed = buffer.append_and_maybe_flush(frame)
        if flushed is not None:
            events.append(flushed)
    return events, streamed


def _handle_framed_result_batch(
    framed_batch: Any,
    indexer_id: str,
    buffer: _FrameBuffer,
    deduplicator: ResultDeduplicator | None,
) -> tuple[list[str | bytes], int]:
    if not isinstance(framed_batch, list):
        logger.warning(
            f"Skipping malformed framed result batch from indexer {indexer_id!r} ({type(framed_batch).__name__})"
        )
        return [], 0
    events: list[str | bytes] = []
    streamed = 0
    for entry in framed_batch:
        if not isinstance(entry, tuple) or len(entry) != 2:
            logger.warning(f"Skipping malformed framed result from indexer {indexer_id!r} ({type(entry).__name__})")
            continue
        normalized_infohash, frame = entry
        if not isinstance(frame, bytes) or (
            normalized_infohash is not None and not isinstance(normalized_infohash, str)
        ):
            logger.warning(f"Skipping malformed framed result from indexer {indexer_id!r} (invalid frame)")
            continue
        if deduplicator is not None and deduplicator.is_duplicate_infohash(normalized_infohash):
            continue
        streamed += 1
        flushed = buffer.append_and_maybe_flush(frame)
        if flushed is not None:
            events.append(flushed)
    return events, streamed


def _handle_queue_item(
    item: dict[str, Any] | None,
    buffer: _FrameBuffer,
    deduplicator: ResultDeduplicator | None,
    completed_indexers: set[str],
    failed_indexers: set[str],
    settings: Settings | None,
) -> tuple[list[str | bytes], int]:
    """Process one dequeued queue item (or None on QueueEmpty) and return (events_to_yield, streamed_delta)."""
    if item is None:
        flushed = buffer.flush()
        return ([flushed] if flushed is not None else []), 0

    item_type = item.get("type")
    indexer_id = str(item.get("indexer_id", ""))
    if item_type == "framed_result_batch":
        return _handle_framed_result_batch(item.get("data"), indexer_id, buffer, deduplicator)
    if item_type == "result":
        frame = _format_result_item(item, indexer_id, deduplicator)
        if frame is None:
            return [], 0
        flushed = buffer.append_and_maybe_flush(frame)
        return ([flushed] if flushed is not None else []), 1
    if item_type == "result_batch":
        return _handle_result_batch(item.get("data"), indexer_id, buffer, deduplicator)

    control_event = _format_control_event(item, item_type, indexer_id, completed_indexers, failed_indexers, settings)
    if control_event is None:
        return [], 0

    events: list[str | bytes] = []
    flushed = buffer.flush()
    if flushed is not None:
        events.append(flushed)
    events.append(control_event)
    return events, 0


def _resolve_queue_timeouts(
    deadline_seconds: float | None,
    keepalive_interval_seconds: float | None,
    settings: Settings | None,
) -> tuple[float, float]:
    current_settings = settings or get_settings()
    total_timeout = deadline_seconds if deadline_seconds is not None else current_settings.SEARCH_DEADLINE_SECONDS
    keepalive_interval = (
        keepalive_interval_seconds
        if keepalive_interval_seconds is not None
        else current_settings.SSE_KEEPALIVE_INTERVAL_SECONDS
    )
    return max(0.0, total_timeout), max(0.0, keepalive_interval)


async def _maybe_yield_drain_slice(slice_started_at: float, yield_slice_seconds: float) -> float:
    """Yield control cooperatively when synchronous queue draining reaches the time-slice budget."""
    if yield_slice_seconds > 0.0 and (time.monotonic() - slice_started_at) >= yield_slice_seconds:
        await asyncio.sleep(0)
        return time.monotonic()
    return slice_started_at


def _flush_with_trailing(buffer: _FrameBuffer, trailing: list[str | bytes]) -> list[str | bytes]:
    flushed = buffer.flush()
    return [flushed, *trailing] if flushed is not None else trailing


async def process_results_queue(
    result_queue: asyncio.Queue[dict[str, Any]],
    valid_indexers: AbstractSet[str],
    deduplicator: ResultDeduplicator | None = None,
    is_single: bool = False,
    deadline_seconds: float | None = None,
    *,
    max_batch_frames: int = DEFAULT_SSE_BATCH_MAX_FRAMES,
    max_batch_bytes: int = DEFAULT_SSE_BATCH_MAX_BYTES,
    keepalive_interval_seconds: float | None = None,
    yield_slice_seconds: float = DEFAULT_SSE_DRAIN_SLICE_SECONDS,
    settings: Settings | None = None,
) -> AsyncIterator[str | bytes | dict[str, Any]]:
    """
    Common queue polling loop for SSE generators with bounded total search deadline,
    periodic SSE comment keepalives, get_nowait() fast path, bounded SSE frame coalescing,
    time-sliced cooperative yielding, and per-item error isolation.
    """
    completed_indexers: set[str] = set()
    failed_indexers: set[str] = set()
    total_indexers = len(valid_indexers)
    results_streamed = 0

    total_timeout, keepalive_interval = _resolve_queue_timeouts(deadline_seconds, keepalive_interval_seconds, settings)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + total_timeout
    buffer = _FrameBuffer(max_batch_frames, max_batch_bytes)
    slice_started_at = time.monotonic()

    while len(completed_indexers) + len(failed_indexers) < total_indexers:
        try:
            item, suspended = await _dequeue_next_item_with_wait_flag(
                result_queue,
                deadline,
                loop,
                has_buffered=bool(buffer),
                keepalive_interval=keepalive_interval,
            )
            if suspended:
                slice_started_at = time.monotonic()
            if item is _KEEPALIVE_SENTINEL:
                yield SSE_KEEPALIVE_FRAME
                continue
            events, delta = _handle_queue_item(
                item, buffer, deduplicator, completed_indexers, failed_indexers, settings
            )
            results_streamed += delta
            for ev in events:
                yield ev
            slice_started_at = await _maybe_yield_drain_slice(slice_started_at, yield_slice_seconds)
        except TimeoutError:
            timeout_events: list[str | bytes] = list(
                _build_timeout_events(valid_indexers, completed_indexers, failed_indexers, is_single)
            )
            for event in _flush_with_trailing(buffer, timeout_events):
                yield event
            break
        except Exception as e:  # noqa: BLE001
            err_event = _build_processing_error_event(valid_indexers, is_single, e)
            for event in _flush_with_trailing(buffer, [err_event]):
                yield event
            break

    for event in _flush_with_trailing(buffer, []):
        yield event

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
    *,
    structured: StructuredSearchParams | None = None,
    settings: Settings | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> AsyncGenerator[str | bytes, None]:
    """Stream individual results from all indexers in parallel as they arrive."""
    try:
        try:
            auth_kwargs: dict[str, Any] = {"settings": settings} if settings is not None else {}
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers(**auth_kwargs)
        except AuthError as e:
            yield format_sse_event(_format_single_line_text(str(e), settings=settings), event="error")
            return

        current_settings = settings or get_settings()
        search_deadline = time.monotonic() + current_settings.SEARCH_DEADLINE_SECONDS
        deduplicator = None if include_mirrors else ResultDeduplicator()
        stats: dict[str, Any] = {}

        yield _format_search_start(len(configured_indexers))

        async with managed_indexer_tasks(
            configured_indexers,
            query,
            jackett_cookie,
            categories=categories,
            force=force,
            structured=structured,
            search_deadline=search_deadline,
            circuit_breaker=circuit_breaker,
            settings=settings,
        ) as result_queue:
            async for event in process_results_queue(
                result_queue, configured_indexers, deduplicator, settings=settings
            ):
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
    *,
    structured: StructuredSearchParams | None = None,
    settings: Settings | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> AsyncGenerator[str | bytes, None]:
    """Stream individual results from specified indexers in parallel as they arrive."""
    try:
        try:
            auth_kwargs: dict[str, Any] = {"settings": settings} if settings is not None else {}
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers(**auth_kwargs)
        except AuthError as e:
            yield format_sse_event(_format_single_line_text(str(e), settings=settings), event="error")
            return

        unique_indexer_ids = list(dict.fromkeys(indexer_ids))
        invalid_indexers = [idx for idx in unique_indexer_ids if idx not in configured_indexers]
        valid_indexers = [idx for idx in unique_indexer_ids if idx in configured_indexers]

        yield _format_search_start(len(valid_indexers))

        if invalid_indexers:
            for invalid_id in invalid_indexers:
                yield format_sse_event(
                    f"{_format_single_line_text(invalid_id, settings=settings)}: Indexer not found or not configured",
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

        current_settings = settings or get_settings()
        search_deadline = time.monotonic() + current_settings.SEARCH_DEADLINE_SECONDS
        deduplicator = None if include_mirrors else ResultDeduplicator()
        stats: dict[str, Any] = {}

        async with managed_indexer_tasks(
            valid_indexers,
            query,
            jackett_cookie,
            categories=categories,
            force=force,
            structured=structured,
            search_deadline=search_deadline,
            circuit_breaker=circuit_breaker,
            settings=settings,
        ) as result_queue:
            async for event in process_results_queue(
                result_queue, set(valid_indexers), deduplicator, settings=settings
            ):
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
    *,
    structured: StructuredSearchParams | None = None,
    settings: Settings | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> AsyncGenerator[str | bytes, None]:
    """Stream results from a single indexer."""
    try:
        try:
            auth_kwargs: dict[str, Any] = {"settings": settings} if settings is not None else {}
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers(**auth_kwargs)
        except AuthError as e:
            yield format_sse_event(_format_single_line_text(str(e), settings=settings), event="error")
            return

        if indexer_id not in configured_indexers:
            logger.error(f"Indexer not found: {indexer_id!r}")
            yield format_sse_event(
                f"Indexer '{_format_single_line_text(indexer_id, settings=settings)}' not found or not configured",
                event="error",
            )
            return

        current_settings = settings or get_settings()
        search_deadline = time.monotonic() + current_settings.SEARCH_DEADLINE_SECONDS
        stats: dict[str, Any] = {}

        yield _format_search_start(1)

        async with managed_indexer_tasks(
            [indexer_id],
            query,
            jackett_cookie,
            categories=categories,
            force=force,
            structured=structured,
            search_deadline=search_deadline,
            circuit_breaker=circuit_breaker,
            settings=settings,
        ) as result_queue:
            async for event in process_results_queue(result_queue, {indexer_id}, is_single=True, settings=settings):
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
