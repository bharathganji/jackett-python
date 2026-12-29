import asyncio
import logging
from collections.abc import Sequence
from concurrent.futures import BrokenExecutor
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.services.auth import IndexerQueueTimeoutError, JackettAuthError
from app.services.cpu_pool import CpuPoolExecutionError
from app.services.http_client import format_pool_diagnostics, get_http_client, is_secure_url, sanitize_error_text
from app.services.jackett_client.pool import INVALID_RESPONSE_FORMAT
from app.services.jackett_client.search import (
    _fetch_results_from_jackett,
    _fetch_structured_with_fallback,
)
from app.services.resilience import CircuitBreaker
from app.services.resilience import circuit_breaker as default_circuit_breaker
from app.services.torznab import IndexerSearchCapabilities, StructuredSearchParams
from app.services.utils import FramedSearchResult

logger = logging.getLogger(__name__)

DEFAULT_RESULT_BATCH_SIZE = 32


async def _enqueue_message(
    result_queue: asyncio.Queue[dict[str, Any]],
    indexer_id: str,
    message_type: str,
    data: Any = None,
) -> None:
    """Helper function to enqueue a message for stream_jackett_results_for_indexer."""
    try:
        await result_queue.put(
            {
                "type": message_type,
                "indexer_id": indexer_id,
                "data": data,
            }
        )
    except Exception as queue_error:  # noqa: BLE001
        logger.error(f"Failed to put {message_type} in queue for {indexer_id!r}: {type(queue_error).__name__}")


def _is_framed_result(item: Any) -> bool:
    return (
        isinstance(item, tuple)
        and len(item) == 2
        and isinstance(item[1], bytes)
        and (item[0] is None or isinstance(item[0], str))
    )


async def _enqueue_result_batches(
    result_queue: asyncio.Queue[dict[str, Any]],
    indexer_id: str,
    results: Sequence[dict[str, Any] | FramedSearchResult],
) -> None:
    framed_batch: list[FramedSearchResult] = []
    raw_batch: list[dict[str, Any]] = []
    for result in results:
        if _is_framed_result(result):
            framed_batch.append(result)  # type: ignore[arg-type]
            if len(framed_batch) >= DEFAULT_RESULT_BATCH_SIZE:
                await _enqueue_message(result_queue, indexer_id, "framed_result_batch", framed_batch)
                framed_batch = []
            continue
        if not isinstance(result, dict):
            continue
        raw_batch.append(result)
        if len(raw_batch) >= DEFAULT_RESULT_BATCH_SIZE:
            await _enqueue_message(result_queue, indexer_id, "result_batch", raw_batch)
            raw_batch = []
    if framed_batch:
        await _enqueue_message(result_queue, indexer_id, "framed_result_batch", framed_batch)
    if len(raw_batch) == 1:
        await _enqueue_message(result_queue, indexer_id, "result", raw_batch[0])
    elif raw_batch:
        await _enqueue_message(result_queue, indexer_id, "result_batch", raw_batch)


def _classify_stream_error(
    exc: Exception,
    indexer_id: str,
    *,
    api_key: str,
    base_url: str,
    client: httpx.AsyncClient | None = None,
) -> tuple[bool, str]:
    """
    Classify an upstream indexer exception into (should_record_circuit_failure, safe_error_message)
    and emit the corresponding structured log entry.
    """
    if isinstance(exc, IndexerQueueTimeoutError):
        logger.warning(f"Queue timeout waiting for concurrency slot for indexer {indexer_id!r}")
        safe_msg = sanitize_error_text(str(exc), api_key=api_key, base_url=base_url)
        return False, safe_msg or "Timed out waiting for available indexer concurrency slot"
    if isinstance(exc, JackettAuthError):
        logger.warning(f"Authentication failed fetching from indexer {indexer_id!r}")
        return False, "Authentication failed with Jackett API"
    if isinstance(exc, (BrokenExecutor, CpuPoolExecutionError)):
        logger.error(f"Local parser worker failed while processing indexer {indexer_id!r} ({type(exc).__name__})")
        return False, "Internal parser error while processing indexer response"
    if isinstance(exc, httpx.HTTPStatusError):
        logger.error(f"HTTP error fetching from indexer {indexer_id!r}: status={exc.response.status_code}")
        return True, f"Upstream indexer error (HTTP {exc.response.status_code})"
    if isinstance(exc, httpx.PoolTimeout):
        pool_diag = format_pool_diagnostics(client or get_http_client())
        logger.warning(f"HTTP connection pool timeout fetching from indexer {indexer_id!r} ({pool_diag})")
        return False, "HTTP connection pool timeout while connecting to upstream indexer"
    if isinstance(exc, httpx.TimeoutException):
        logger.warning(f"Timeout fetching from indexer {indexer_id!r}")
        return True, "Timeout fetching from upstream indexer"
    if isinstance(exc, httpx.HTTPError):
        logger.error(f"Transport error fetching from indexer {indexer_id!r} ({type(exc).__name__})")
        return True, "Error connecting to upstream indexer"
    if isinstance(exc, ValueError):
        safe_msg = sanitize_error_text(str(exc), api_key=api_key, base_url=base_url) or INVALID_RESPONSE_FORMAT
        logger.error(f"Invalid response from indexer {indexer_id!r}: {safe_msg}")
        return True, safe_msg
    logger.error(f"Unexpected error fetching from indexer {indexer_id!r} ({type(exc).__name__})")
    return True, "Unexpected error fetching from upstream indexer"


async def _fetch_indexer_results(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    *,
    client: httpx.AsyncClient | None,
    categories: list[str] | None,
    force: bool,
    structured: StructuredSearchParams | None,
    capabilities_snapshot: dict[str, IndexerSearchCapabilities] | None,
    search_deadline: float | None,
    settings: Settings | None,
    preframe_sse: bool,
) -> Sequence[dict[str, Any] | FramedSearchResult]:
    extra_settings: dict[str, Any] = {"settings": settings} if settings is not None else {}
    if structured is not None and structured.is_structured:
        if preframe_sse:
            return await _fetch_structured_with_fallback(
                indexer_id,
                query,
                jackett_cookie,
                structured,
                client=client,
                categories=categories,
                capabilities_snapshot=capabilities_snapshot,
                search_deadline=search_deadline,
                force=force,
                preframe_sse=True,
                **extra_settings,
            )
        return await _fetch_structured_with_fallback(
            indexer_id,
            query,
            jackett_cookie,
            structured,
            client=client,
            categories=categories,
            capabilities_snapshot=capabilities_snapshot,
            search_deadline=search_deadline,
            force=force,
            preframe_sse=False,
            **extra_settings,
        )
    cat_kwargs: dict[str, Any] = {"categories": categories} if categories else {}
    if preframe_sse:
        return await _fetch_results_from_jackett(
            indexer_id,
            query,
            jackett_cookie,
            client=client,
            search_deadline=search_deadline,
            force=force,
            preframe_sse=True,
            **cat_kwargs,
            **extra_settings,
        )
    return await _fetch_results_from_jackett(
        indexer_id,
        query,
        jackett_cookie,
        client=client,
        search_deadline=search_deadline,
        force=force,
        preframe_sse=False,
        **cat_kwargs,
        **extra_settings,
    )


async def stream_jackett_results_for_indexer(
    indexer_id: str,
    query: str,
    result_queue: asyncio.Queue[dict[str, Any]],
    jackett_cookie: str,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    force: bool = False,
    structured: StructuredSearchParams | None = None,
    capabilities_snapshot: dict[str, IndexerSearchCapabilities] | None = None,
    search_deadline: float | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    settings: Settings | None = None,
    preframe_sse: bool = True,
) -> None:
    """
    Fetch results from a single indexer and put them in the queue as they arrive.
    Always enqueues a terminal indexer_complete or indexer_error event (except on cancellation).
    """
    current_settings = settings or get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    api_key = current_settings.API_KEY
    active_cb = circuit_breaker if circuit_breaker is not None else default_circuit_breaker

    if not is_secure_url(base_url):
        error_msg = "Insecure JACKETT_API_URL: HTTPS or localhost is required"
        logger.error(error_msg)
        await _enqueue_message(result_queue, indexer_id, "indexer_error", {"error": error_msg})
        return

    if not active_cb.allow_request(indexer_id, force=force):
        logger.warning(f"Circuit breaker open for indexer {indexer_id!r}; skipping upstream call")
        await _enqueue_message(
            result_queue,
            indexer_id,
            "indexer_error",
            {"error": "Indexer temporarily unavailable (circuit open)"},
        )
        return

    try:
        results = await _fetch_indexer_results(
            indexer_id,
            query,
            jackett_cookie,
            client=client,
            categories=categories,
            force=force,
            structured=structured,
            capabilities_snapshot=capabilities_snapshot,
            search_deadline=search_deadline,
            settings=settings,
            preframe_sse=preframe_sse,
        )

        active_cb.record_success(indexer_id)

        await _enqueue_result_batches(result_queue, indexer_id, results)

        await _enqueue_message(result_queue, indexer_id, "indexer_complete", None)

    except asyncio.CancelledError:
        active_cb.release_probe(indexer_id)
        raise
    except Exception as exc:  # noqa: BLE001
        record_failure, error_msg = _classify_stream_error(
            exc,
            indexer_id,
            api_key=api_key,
            base_url=base_url,
            client=client,
        )
        if record_failure:
            active_cb.record_failure(indexer_id)
        else:
            active_cb.release_probe(indexer_id)
        await _enqueue_message(result_queue, indexer_id, "indexer_error", {"error": error_msg})
