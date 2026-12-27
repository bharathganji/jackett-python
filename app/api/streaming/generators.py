import logging
import time
from collections.abc import AsyncGenerator
from typing import Any

from app.api.indexers import AuthError, ensure_jackett_auth_and_indexers, format_single_line_text
from app.api.streaming.formatting import (
    CRITICAL_ERROR,
    SearchCompletePayload,
    format_search_complete,
    format_search_start,
    format_sse_event,
)
from app.api.streaming.queue import managed_indexer_tasks, process_results_queue
from app.config import Settings, get_settings
from app.services.resilience import CircuitBreaker
from app.services.torznab import StructuredSearchParams
from app.services.utils import ResultDeduplicator

logger = logging.getLogger(__name__)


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
            yield format_sse_event(format_single_line_text(str(e), settings=settings), event="error")
            return

        current_settings = settings or get_settings()
        search_deadline = time.monotonic() + current_settings.SEARCH_DEADLINE_SECONDS
        deduplicator = None if include_mirrors else ResultDeduplicator()
        stats: dict[str, Any] = {}

        yield format_search_start(len(configured_indexers))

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
        yield format_search_complete(payload)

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
            yield format_sse_event(format_single_line_text(str(e), settings=settings), event="error")
            return

        unique_indexer_ids = list(dict.fromkeys(indexer_ids))
        invalid_indexers = [idx for idx in unique_indexer_ids if idx not in configured_indexers]
        valid_indexers = [idx for idx in unique_indexer_ids if idx in configured_indexers]

        yield format_search_start(len(valid_indexers))

        if invalid_indexers:
            for invalid_id in invalid_indexers:
                yield format_sse_event(
                    f"{format_single_line_text(invalid_id, settings=settings)}: Indexer not found or not configured",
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
            yield format_search_complete(payload)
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
        yield format_search_complete(payload)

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
            yield format_sse_event(format_single_line_text(str(e), settings=settings), event="error")
            return

        if indexer_id not in configured_indexers:
            logger.error(f"Indexer not found: {indexer_id!r}")
            yield format_sse_event(
                f"Indexer '{format_single_line_text(indexer_id, settings=settings)}' not found or not configured",
                event="error",
            )
            return

        current_settings = settings or get_settings()
        search_deadline = time.monotonic() + current_settings.SEARCH_DEADLINE_SECONDS
        stats: dict[str, Any] = {}

        yield format_search_start(1)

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
        yield format_search_complete(payload)

    except Exception as e:  # noqa: BLE001
        logger.error(f"Critical error in single indexer generator ({type(e).__name__})")
        yield format_sse_event(CRITICAL_ERROR, event="error")
