import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.services.auth import (
    IndexerExecutionBudget,
    IndexerQueueTimeoutError,
    _get_with_auth_retry,
)
from app.services.cpu_pool import run_in_cpu_pool_with_fallback
from app.services.http_client import get_http_client
from app.services.jackett_client.pool import (
    INVALID_RESPONSE_FORMAT,
    _describe_transient_error,
    _is_retryable_exception,
)
from app.services.resilience import compute_retry_delay
from app.services.utils import FramedSearchResult, frame_search_results

logger = logging.getLogger(__name__)


def _parse_jackett_search_json(content: bytes) -> list[dict[str, Any]]:
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        raise ValueError(INVALID_RESPONSE_FORMAT) from e

    if not isinstance(data, dict):
        raise ValueError(INVALID_RESPONSE_FORMAT)

    results = data.get("Results", [])
    if not isinstance(results, list):
        raise ValueError("Invalid results format from Jackett API")

    return results


async def _parse_jackett_search_json_offloaded(
    content: bytes,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    current = settings or get_settings()
    if current.TORZNAB_XML_PARSE_WORKERS <= 0 or len(content) < current.JACKETT_JSON_PROCESS_POOL_MIN_BYTES:
        return _parse_jackett_search_json(content)

    return await run_in_cpu_pool_with_fallback(
        _parse_jackett_search_json,
        content,
        settings=current,
    )


def _parse_and_frame_jackett_search_json(content: bytes, indexer_id: str) -> list[FramedSearchResult]:
    return frame_search_results(_parse_jackett_search_json(content), indexer_id)


async def _parse_and_frame_jackett_search_json_offloaded(
    content: bytes,
    indexer_id: str,
    settings: Settings | None = None,
) -> list[FramedSearchResult]:
    current = settings or get_settings()
    if current.TORZNAB_XML_PARSE_WORKERS <= 0 or len(content) < current.JACKETT_JSON_PROCESS_POOL_MIN_BYTES:
        return _parse_and_frame_jackett_search_json(content, indexer_id)

    return await run_in_cpu_pool_with_fallback(
        _parse_and_frame_jackett_search_json,
        content,
        indexer_id,
        settings=current,
    )


async def _fetch_results_once(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    cookie: str,
    timeout: float = 30.0,
    semaphore: asyncio.Semaphore | None = None,
    budget: IndexerExecutionBudget | None = None,
    *,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    response = await _get_with_auth_retry(
        client,
        url,
        params,
        headers,
        cookie,
        timeout=timeout,
        semaphore=semaphore,
        budget=budget,
        settings=settings,
    )
    response.raise_for_status()
    return await _parse_jackett_search_json_offloaded(response.content, settings=settings)


async def _fetch_framed_results_once(
    client: httpx.AsyncClient,
    indexer_id: str,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    cookie: str,
    timeout: float = 30.0,
    semaphore: asyncio.Semaphore | None = None,
    budget: IndexerExecutionBudget | None = None,
    *,
    settings: Settings | None = None,
) -> list[FramedSearchResult]:
    response = await _get_with_auth_retry(
        client,
        url,
        params,
        headers,
        cookie,
        timeout=timeout,
        semaphore=semaphore,
        budget=budget,
        settings=settings,
    )
    response.raise_for_status()
    return await _parse_and_frame_jackett_search_json_offloaded(response.content, indexer_id, settings=settings)


async def _run_indexer_fetch_with_retries[T](
    active_client: httpx.AsyncClient,
    indexer_id: str,
    fetch_once: Callable[[httpx.AsyncClient, float, IndexerExecutionBudget], Awaitable[T]],
    *,
    mode_label: str,
    max_retries: int,
    base_delay: float,
    request_timeout: float,
    total_timeout: float,
    search_deadline: float,
) -> T:
    budget = IndexerExecutionBudget(total_timeout=total_timeout, search_deadline=search_deadline)
    attempt = 0

    while True:
        now = time.monotonic()
        if budget.active_deadline is not None and (budget.active_deadline - now) <= 0.0:
            raise httpx.TimeoutException(f"Per-indexer timeout budget exhausted for {indexer_id!r}")
        if (budget.search_deadline - now) <= 0.0:
            if budget.active_deadline is None:
                raise IndexerQueueTimeoutError("Timed out waiting for available indexer concurrency slot")
            raise httpx.TimeoutException(f"Search deadline exhausted for {indexer_id!r}")

        try:
            return await fetch_once(active_client, request_timeout, budget)
        except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.TransportError) as e:
            if not _is_retryable_exception(e) or attempt >= max_retries:
                raise
            attempt += 1
            delay = compute_retry_delay(attempt, base_delay)
            remaining_after = budget.remaining_budget(time.monotonic())
            if remaining_after <= delay or remaining_after <= 0.0:
                logger.warning(
                    f"Skipping retry ({attempt}/{max_retries}) for indexer {indexer_id!r}: "
                    "insufficient remaining timeout budget"
                )
                raise
            suffix = f" {mode_label}" if mode_label else ""
            logger.warning(
                f"Transient {_describe_transient_error(e)} for indexer {indexer_id!r}{suffix}, "
                f"retrying ({attempt}/{max_retries})..."
            )
            await asyncio.sleep(delay)


async def _execute_indexer_fetch[T](
    indexer_id: str,
    fetch_once: Callable[[httpx.AsyncClient, float, IndexerExecutionBudget], Awaitable[T]],
    *,
    mode_label: str,
    client: httpx.AsyncClient | None = None,
    settings: Settings | None = None,
    search_deadline: float | None = None,
) -> T:
    current_settings = settings or get_settings()
    request_timeout = current_settings.INDEXER_REQUEST_TIMEOUT_SECONDS
    total_timeout = current_settings.INDEXER_TOTAL_TIMEOUT_SECONDS
    max_retries = current_settings.RETRY_MAX_ATTEMPTS
    base_delay = current_settings.RETRY_BASE_DELAY_SECONDS
    effective_search_deadline = (
        search_deadline if search_deadline is not None else time.monotonic() + current_settings.SEARCH_DEADLINE_SECONDS
    )

    shared_client = client or get_http_client()
    if shared_client is not None:
        return await _run_indexer_fetch_with_retries(
            shared_client,
            indexer_id,
            fetch_once,
            mode_label=mode_label,
            max_retries=max_retries,
            base_delay=base_delay,
            request_timeout=request_timeout,
            total_timeout=total_timeout,
            search_deadline=effective_search_deadline,
        )

    async with httpx.AsyncClient(timeout=request_timeout, follow_redirects=True, verify=True) as fallback_client:
        return await _run_indexer_fetch_with_retries(
            fallback_client,
            indexer_id,
            fetch_once,
            mode_label=mode_label,
            max_retries=max_retries,
            base_delay=base_delay,
            request_timeout=request_timeout,
            total_timeout=total_timeout,
            search_deadline=effective_search_deadline,
        )
