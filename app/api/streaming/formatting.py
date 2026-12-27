import json
import logging
from collections.abc import AsyncIterable
from collections.abc import Set as AbstractSet
from typing import Any

from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.api.indexers import format_single_line_text
from app.config import Settings
from app.services.utils import ResultDeduplicator, format_sse_result_bytes, trimmed_result

logger = logging.getLogger(__name__)

SEARCH_ERROR = "Unexpected error occurred during search"
CRITICAL_ERROR = "Critical error occurred"
STREAM_MEDIA_TYPE = "text/event-stream"
SSE_KEEPALIVE_FRAME = ": keepalive\n\n"
SSE_RESPONSE_HEADERS: dict[str, str] = {
    "X-Accel-Buffering": "no",
    "Cache-Control": "no-cache, no-store, no-transform",
}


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


def format_search_start(total_indexers: int) -> str:
    encoded = json.dumps({"total_indexers": total_indexers}, separators=(",", ":"), ensure_ascii=False)
    return format_sse_event(encoded, event="search_start")


def format_search_complete(payload: SearchCompletePayload) -> str:
    encoded = json.dumps(payload.model_dump(exclude_none=True), separators=(",", ":"), ensure_ascii=False)
    return format_sse_event(encoded, event="search_complete")


def format_raw_result(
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


def format_result_item(
    item: dict[str, Any],
    indexer_id: str,
    deduplicator: ResultDeduplicator | None,
) -> bytes | None:
    """Validate, deduplicate, trim, and frame a single result item as compact SSE bytes."""
    return format_raw_result(item.get("data"), indexer_id, deduplicator)


def format_indexer_error_event(
    item: dict[str, Any],
    indexer_id: str,
    *,
    settings: Settings | None = None,
) -> str:
    err_payload = item.get("data")
    raw_error = str(err_payload.get("error", "Unknown error")) if isinstance(err_payload, dict) else "Unknown error"
    safe_error = format_single_line_text(raw_error, settings=settings) or "Upstream indexer error"
    return format_sse_event(f"{indexer_id}: {safe_error}", event="indexer_error")


def build_timeout_events(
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


def build_processing_error_event(valid_indexers: AbstractSet[str], is_single: bool, exc: Exception) -> str:
    if is_single:
        idx = next(iter(valid_indexers), "unknown")
        logger.error(f"Error processing results from {idx!r} ({type(exc).__name__})")
        return format_sse_event(f"{idx}: Processing error", event="indexer_error")
    logger.error(f"Unexpected error during search ({type(exc).__name__})")
    return format_sse_event(SEARCH_ERROR, event="error")


def format_control_event(
    item: dict[str, Any],
    item_type: Any,
    indexer_id: str,
    completed_indexers: set[str],
    failed_indexers: set[str],
    settings: Settings | None,
) -> str | None:
    if item_type == "indexer_complete":
        completed_indexers.add(indexer_id)
        return format_sse_event(format_single_line_text(indexer_id, settings=settings), event="indexer_complete")
    if item_type == "indexer_error":
        failed_indexers.add(indexer_id)
        return format_indexer_error_event(item, indexer_id, settings=settings)
    return None


class FrameBuffer:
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


def flush_with_trailing(buffer: FrameBuffer, trailing: list[str | bytes]) -> list[str | bytes]:
    flushed = buffer.flush()
    return [flushed, *trailing] if flushed is not None else trailing
