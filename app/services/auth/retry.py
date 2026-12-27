import asyncio
import logging
import time
from typing import Any

import httpx

from app.config import Settings
from app.services.auth.budget import (
    IndexerExecutionBudget,
    IndexerQueueTimeoutError,
    JackettAuthError,
    _is_auth_failure_response,
)
from app.services.auth.coordination import get_jackett_cookie_cached
from app.services.cache import (
    get_jackett_cookie_from_cache,
    set_jackett_cookie_in_cache,
)
from app.services.http_client import redact_url

logger = logging.getLogger(__name__)


def _resolve_post_acquire_timeout(budget: IndexerExecutionBudget | None, timeout: float) -> float:
    if budget is None:
        return timeout
    now = time.monotonic()
    budget.mark_admitted(now)
    effective_timeout = budget.compute_request_timeout(timeout, now)
    if effective_timeout <= 0.0:
        raise IndexerQueueTimeoutError("Timed out waiting for available indexer concurrency slot")
    return effective_timeout


async def _dispatch_http_request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> httpx.Response:
    if method == "POST":
        return await client.post(url, params=params, headers=headers, timeout=timeout)
    return await client.get(url, params=params, headers=headers, timeout=timeout)


async def _acquire_semaphore_with_budget(
    semaphore: asyncio.Semaphore,
    budget: IndexerExecutionBudget | None,
) -> None:
    if budget is None:
        await semaphore.acquire()
        return
    wait_timeout = budget.remaining_budget(time.monotonic())
    if wait_timeout <= 0.0:
        raise IndexerQueueTimeoutError("Timed out waiting for available indexer concurrency slot")
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=wait_timeout)
    except TimeoutError as exc:
        raise IndexerQueueTimeoutError("Timed out waiting for available indexer concurrency slot") from exc


async def _send_request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    semaphore: asyncio.Semaphore | None = None,
    budget: IndexerExecutionBudget | None = None,
) -> httpx.Response:
    """
    Execute a single HTTP request, acquiring the optional concurrency semaphore only during the HTTP call.
    When `budget` is provided, bounds semaphore acquisition with asyncio.wait_for, starts the active
    per-indexer deadline upon first slot admission, and recomputes the HTTP timeout post-acquire.
    """
    if semaphore is None:
        effective_timeout = _resolve_post_acquire_timeout(budget, timeout)
        return await _dispatch_http_request(client, method, url, params, headers, effective_timeout)

    acquired = False
    try:
        await _acquire_semaphore_with_budget(semaphore, budget)
        acquired = True
        effective_timeout = _resolve_post_acquire_timeout(budget, timeout)
        return await _dispatch_http_request(client, method, url, params, headers, effective_timeout)
    finally:
        if acquired:
            semaphore.release()


def _resolve_live_cookie(current_cookie: str, *, use_cached_cookie: bool) -> str:
    if use_cached_cookie:
        cached = get_jackett_cookie_from_cache()
        if cached and cached.strip():
            return cached.strip()
    return current_cookie.strip()


def _headers_with_cookie(headers: dict[str, str], cookie: str) -> dict[str, str]:
    updated = dict(headers)
    updated["Cookie"] = f"Jackett={cookie}"
    return updated


async def _request_with_auth_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    current_cookie: str,
    timeout: float,
    semaphore: asyncio.Semaphore | None = None,
    budget: IndexerExecutionBudget | None = None,
    *,
    settings: Settings | None = None,
    use_cached_cookie: bool = True,
) -> httpx.Response:
    """
    Perform an authenticated HTTP request with live in-memory cookie resolution and
    coalesced single-retry cookie refresh on auth failure.
    Releases any semaphore before awaiting cookie refresh / _cookie_lock, and re-acquires it only for the retry.
    Raises JackettAuthError if re-authentication fails or auth still fails after retry.
    """
    effective_budget = (
        budget
        if budget is not None
        else IndexerExecutionBudget(
            total_timeout=max(0.0, timeout), search_deadline=time.monotonic() + max(0.0, timeout)
        )
    )
    active_cookie = _resolve_live_cookie(current_cookie, use_cached_cookie=use_cached_cookie)
    attempt_headers = _headers_with_cookie(headers, active_cookie)
    response = await _send_request(
        client,
        method,
        url,
        params,
        attempt_headers,
        timeout,
        semaphore=semaphore,
        budget=effective_budget,
    )

    if _is_auth_failure_response(response):
        logger.warning(
            f"Jackett cookie invalid or expired (status={response.status_code}, path={redact_url(response.url)}). "
            "Refreshing cookie and retrying..."
        )
        if effective_budget.remaining_budget(time.monotonic()) <= 0.0:
            raise JackettAuthError("Timed out refreshing Jackett cookie")
        try:
            new_cookie = await get_jackett_cookie_cached(
                force_refresh=True,
                failed_cookie=active_cookie,
                budget=effective_budget,
                settings=settings,
            )
        except TimeoutError as exc:
            raise JackettAuthError("Timed out refreshing Jackett cookie") from exc
        if not new_cookie:
            raise JackettAuthError("Failed to re-authenticate with Jackett")

        cleaned_new_cookie = new_cookie.strip()
        if get_jackett_cookie_from_cache() != cleaned_new_cookie:
            set_jackett_cookie_in_cache(cleaned_new_cookie)

        retry_headers = _headers_with_cookie(headers, cleaned_new_cookie)
        response = await _send_request(
            client,
            method,
            url,
            params,
            retry_headers,
            timeout,
            semaphore=semaphore,
            budget=effective_budget,
        )

        if _is_auth_failure_response(response):
            logger.error(f"Authentication failed even after refreshing cookie: status={response.status_code}")
            raise JackettAuthError("Authentication failed with Jackett API after cookie refresh")

    return response


async def get_with_auth_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    current_cookie: str,
    timeout: float,
    semaphore: asyncio.Semaphore | None = None,
    budget: IndexerExecutionBudget | None = None,
    *,
    settings: Settings | None = None,
    use_cached_cookie: bool = True,
) -> httpx.Response:
    """Perform an authenticated GET request with coalesced single-retry cookie refresh on auth failure."""
    return await _request_with_auth_retry(
        client,
        "GET",
        url,
        params,
        headers,
        current_cookie,
        timeout,
        semaphore=semaphore,
        budget=budget,
        settings=settings,
        use_cached_cookie=use_cached_cookie,
    )


async def post_with_auth_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    current_cookie: str,
    timeout: float,
    semaphore: asyncio.Semaphore | None = None,
    budget: IndexerExecutionBudget | None = None,
    *,
    settings: Settings | None = None,
    use_cached_cookie: bool = True,
) -> httpx.Response:
    """Perform an authenticated POST request with coalesced single-retry cookie refresh on auth failure."""
    return await _request_with_auth_retry(
        client,
        "POST",
        url,
        params,
        headers,
        current_cookie,
        timeout,
        semaphore=semaphore,
        budget=budget,
        settings=settings,
        use_cached_cookie=use_cached_cookie,
    )
