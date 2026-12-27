import asyncio
import logging
import time
from collections.abc import AsyncIterator, Iterable
from collections.abc import Set as AbstractSet
from contextlib import asynccontextmanager
from typing import Any

from app.api.streaming.formatting import (
    SSE_KEEPALIVE_FRAME,
    FrameBuffer,
    build_processing_error_event,
    build_timeout_events,
    flush_with_trailing,
    format_control_event,
    format_raw_result,
    format_result_item,
)
from app.config import Settings, get_settings
from app.services.cache import (
    get_all_indexer_search_capabilities_from_cache,
    peek_all_indexer_search_capabilities_from_memory,
)
from app.services.jackett_client import stream_jackett_results_for_indexer
from app.services.resilience import CircuitBreaker
from app.services.torznab import IndexerSearchCapabilities, StructuredSearchParams
from app.services.utils import ResultDeduplicator

logger = logging.getLogger(__name__)

DEFAULT_QUEUE_MAXSIZE = 1000
DEFAULT_SSE_BATCH_MAX_FRAMES = 50
DEFAULT_SSE_BATCH_MAX_BYTES = 65536
DEFAULT_SSE_DRAIN_SLICE_SECONDS = 0.005
_KEEPALIVE_SENTINEL: Any = object()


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


def _handle_result_batch(
    raw_batch: Any,
    indexer_id: str,
    buffer: FrameBuffer,
    deduplicator: ResultDeduplicator | None,
) -> tuple[list[str | bytes], int]:
    if not isinstance(raw_batch, list):
        logger.warning(f"Skipping malformed result batch from indexer {indexer_id!r} ({type(raw_batch).__name__})")
        return [], 0
    events: list[str | bytes] = []
    streamed = 0
    for raw_entry in raw_batch:
        frame = format_raw_result(raw_entry, indexer_id, deduplicator)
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
    buffer: FrameBuffer,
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
    buffer: FrameBuffer,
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
        frame = format_result_item(item, indexer_id, deduplicator)
        if frame is None:
            return [], 0
        flushed = buffer.append_and_maybe_flush(frame)
        return ([flushed] if flushed is not None else []), 1
    if item_type == "result_batch":
        return _handle_result_batch(item.get("data"), indexer_id, buffer, deduplicator)

    control_event = format_control_event(item, item_type, indexer_id, completed_indexers, failed_indexers, settings)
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
    buffer = FrameBuffer(max_batch_frames, max_batch_bytes)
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
                build_timeout_events(valid_indexers, completed_indexers, failed_indexers, is_single)
            )
            for event in flush_with_trailing(buffer, timeout_events):
                yield event
            break
        except Exception as e:  # noqa: BLE001
            err_event = build_processing_error_event(valid_indexers, is_single, e)
            for event in flush_with_trailing(buffer, [err_event]):
                yield event
            break

    for event in flush_with_trailing(buffer, []):
        yield event

    yield {
        "completed": completed_indexers,
        "failed": failed_indexers,
        "results_streamed": results_streamed,
    }
