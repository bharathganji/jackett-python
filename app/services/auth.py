import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.services.cache import (
    clear_jackett_cookie_cache,
    get_jackett_cookie_from_cache,
    set_jackett_cookie_in_cache,
)
from app.services.compat import _accepts_kwarg
from app.services.http_client import is_secure_url, redact_url

logger = logging.getLogger(__name__)

_cookie_lock = asyncio.Lock()
_last_auth_failure_time: float | None = None
_in_flight_login_task: asyncio.Task[str | None] | None = None


class JackettAuthError(Exception):
    """Raised when Jackett authentication or cookie refresh fails."""


class IndexerQueueTimeoutError(TimeoutError):
    """Raised when waiting for an indexer concurrency slot exceeds the remaining deadline."""


@dataclass
class IndexerExecutionBudget:
    """Tracks monotonic search deadline and active execution deadline started on first semaphore admission."""

    total_timeout: float
    search_deadline: float
    active_deadline: float | None = None

    def mark_admitted(self, now: float) -> None:
        if self.active_deadline is None:
            self.active_deadline = now + self.total_timeout

    def remaining_budget(self, now: float) -> float:
        remaining = self.search_deadline - now
        if self.active_deadline is not None:
            remaining = min(remaining, self.total_timeout, self.active_deadline - now)
        return remaining

    def compute_request_timeout(self, request_timeout: float, now: float) -> float:
        return min(request_timeout, self.total_timeout, self.remaining_budget(now))


def reset_auth_failure_cooldown() -> None:
    """Reset the login failure cooldown timestamp, cookie lock, and any in-flight login task (useful in tests)."""
    global _last_auth_failure_time, _cookie_lock, _in_flight_login_task
    _last_auth_failure_time = None
    _cookie_lock = asyncio.Lock()
    task = _in_flight_login_task
    _in_flight_login_task = None
    if task is not None and not task.done():
        task.cancel()


async def close_auth_tasks() -> None:
    """Cancel and await any detached in-flight Jackett login task during application shutdown."""
    global _in_flight_login_task
    task = _in_flight_login_task
    _in_flight_login_task = None
    if task is not None and not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _has_login_redirect_location(headers: Any) -> bool:
    location = str(headers.get("Location", ""))
    return "/UI/Login" in location or "login" in location.lower()


def _is_auth_failure_response(response: httpx.Response) -> bool:
    """
    Check if response indicates an authentication failure (redirect to login, 401/403, or HTML page).
    """
    if response.status_code in (401, 403):
        return True

    if response.status_code in (301, 302, 303, 307, 308) and _has_login_redirect_location(response.headers):
        return True

    if response.history and any(_has_login_redirect_location(h.headers) for h in response.history):
        return True

    url_str = str(response.url)
    if any(path in url_str for path in ("/UI/Login", "/UI/Dashboard")):
        return True

    content_type = response.headers.get("content-type", "")
    return 200 <= response.status_code < 300 and "text/html" in content_type.lower()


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


async def _send_get(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    semaphore: asyncio.Semaphore | None = None,
    budget: IndexerExecutionBudget | None = None,
) -> httpx.Response:
    """Execute a single GET request, acquiring the optional concurrency semaphore only during the HTTP call."""
    return await _send_request(
        client,
        "GET",
        url,
        params,
        headers,
        timeout,
        semaphore=semaphore,
        budget=budget,
    )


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
            refresh_kwargs: dict[str, Any] = {"force_refresh": True, "failed_cookie": active_cookie}
            if _accepts_kwarg(get_jackett_cookie_cached, "budget"):
                refresh_kwargs["budget"] = effective_budget
            if settings is not None and _accepts_kwarg(get_jackett_cookie_cached, "settings"):
                refresh_kwargs["settings"] = settings
            new_cookie = await get_jackett_cookie_cached(**refresh_kwargs)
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


async def _get_with_auth_retry(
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


async def _post_with_auth_retry(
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


def _compute_auth_deadline(
    timeout: float | None,
    budget: IndexerExecutionBudget | None,
) -> float | None:
    now = time.monotonic()
    candidates: list[float] = []
    if timeout is not None:
        candidates.append(now + max(0.0, timeout))
    if budget is not None:
        candidates.append(now + max(0.0, budget.remaining_budget(now)))
    return min(candidates) if candidates else None


@asynccontextmanager
async def _acquire_cookie_lock(deadline: float | None) -> AsyncIterator[None]:
    if deadline is None:
        async with _cookie_lock:
            yield
        return

    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError("Timed out waiting for Jackett cookie refresh lock")
    try:
        await asyncio.wait_for(_cookie_lock.acquire(), timeout=remaining)
    except TimeoutError as exc:
        raise TimeoutError("Timed out waiting for Jackett cookie refresh lock") from exc
    try:
        yield
    finally:
        _cookie_lock.release()


def _resolve_cached_cookie_locked(
    force_refresh: bool,
    failed_cookie: str | None,
    deadline: float | None,
) -> str | None:
    cached_cookie = get_jackett_cookie_from_cache()
    if failed_cookie is not None:
        if cached_cookie and cached_cookie != failed_cookie:
            logger.info("Reusing freshly refreshed Jackett cookie from another task")
            return cached_cookie
        if deadline is not None and (deadline - time.monotonic()) <= 0.0:
            raise TimeoutError("Timed out waiting for Jackett cookie refresh")
        return None
    if not force_refresh and cached_cookie:
        logger.info("Using cached Jackett cookie")
        return cached_cookie
    if deadline is not None and (deadline - time.monotonic()) <= 0.0:
        raise TimeoutError("Timed out waiting for Jackett cookie refresh")
    return None


def _on_shared_login_task_done(task: asyncio.Task[str | None]) -> None:
    global _in_flight_login_task
    if _in_flight_login_task is task:
        _in_flight_login_task = None
    if not task.cancelled():
        exc = task.exception()
        if exc is not None:
            logger.error("Shared Jackett login task failed unexpectedly (%s)", type(exc).__name__)


async def _run_shared_jackett_login(settings: Settings | None = None) -> str | None:
    global _last_auth_failure_time, _in_flight_login_task
    current_task = asyncio.current_task()
    current_settings = settings or get_settings()
    auth_timeout = current_settings.AUTH_LOGIN_TIMEOUT_SECONDS
    login_deadline = time.monotonic() + auth_timeout
    try:
        async with asyncio.timeout(auth_timeout):
            login_kwargs: dict[str, Any] = {}
            if _accepts_kwarg(get_jackett_cookie, "deadline"):
                login_kwargs["deadline"] = login_deadline
            if settings is not None and _accepts_kwarg(get_jackett_cookie, "settings"):
                login_kwargs["settings"] = settings
            cookie = await get_jackett_cookie(**login_kwargs)
    except TimeoutError:
        logger.error("Shared Jackett login task timed out")
        cookie = None
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error("Shared Jackett login task failed unexpectedly (%s)", type(exc).__name__)
        cookie = None
    finally:
        if _in_flight_login_task is current_task:
            _in_flight_login_task = None

    if cookie:
        _last_auth_failure_time = None
        set_jackett_cookie_in_cache(cookie)
    else:
        _last_auth_failure_time = time.monotonic()
    return cookie


def _start_shared_login_task(settings: Settings | None = None) -> asyncio.Task[str | None]:
    global _in_flight_login_task
    task: asyncio.Task[str | None] = asyncio.create_task(_run_shared_jackett_login(settings=settings))
    task.add_done_callback(_on_shared_login_task_done)
    _in_flight_login_task = task
    return task


def _get_or_start_login_task_locked(
    force_refresh: bool,
    failed_cookie: str | None,
    deadline: float | None,
    settings: Settings | None = None,
) -> tuple[str | None, asyncio.Task[str | None] | None]:
    reused = _resolve_cached_cookie_locked(force_refresh, failed_cookie, deadline)
    if reused is not None:
        return reused, None

    if _in_flight_login_task is not None and not _in_flight_login_task.done():
        return None, _in_flight_login_task

    current_settings = settings or get_settings()
    cooldown = current_settings.AUTH_FAILURE_COOLDOWN_SECONDS
    if _last_auth_failure_time is not None and cooldown > 0.0:
        if (time.monotonic() - _last_auth_failure_time) < cooldown:
            logger.warning("Skipping Jackett login during auth failure cooldown window")
            return None, None

    if failed_cookie is not None and get_jackett_cookie_from_cache() == failed_cookie:
        clear_jackett_cookie_cache()

    logger.info(f"Fetching new Jackett cookie (force_refresh={force_refresh})")
    return None, _start_shared_login_task(settings=settings)


async def _await_shared_login_task(
    login_task: asyncio.Task[str | None],
    deadline: float | None,
) -> str | None:
    if deadline is None:
        return await asyncio.shield(login_task)
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError("Timed out waiting for Jackett cookie refresh")
    try:
        return await asyncio.wait_for(asyncio.shield(login_task), timeout=remaining)
    except TimeoutError as exc:
        raise TimeoutError("Timed out waiting for Jackett cookie refresh") from exc


async def get_jackett_cookie_cached(
    force_refresh: bool = False,
    failed_cookie: str | None = None,
    *,
    timeout: float | None = None,
    budget: IndexerExecutionBudget | None = None,
    settings: Settings | None = None,
) -> str | None:
    """
    Retrieves the 'Jackett' cookie from in-memory cache first, and if not available or refresh is requested,
    fetches it using a singleflight shared login task under its own timeout and caches it in memory.

    When `failed_cookie` is supplied, concurrent refresh requests are coalesced: if another task already
    replaced `failed_cookie`, the newly cached cookie is returned immediately without running another login.
    Each caller bounds its wait to its own `timeout` / `budget` without cancelling the shared login task.
    """
    if not force_refresh and failed_cookie is None:
        cached_cookie = get_jackett_cookie_from_cache()
        if cached_cookie:
            logger.info("Using cached Jackett cookie")
            return cached_cookie

    deadline = _compute_auth_deadline(timeout, budget)
    async with _acquire_cookie_lock(deadline):
        reused, login_task = _get_or_start_login_task_locked(force_refresh, failed_cookie, deadline, settings=settings)
        if reused is not None:
            return reused
        if login_task is None:
            return None

    return await _await_shared_login_task(login_task, deadline)


async def _login_get(
    client: httpx.AsyncClient,
    url: str,
    *,
    cookies: dict[str, str] | None = None,
    deadline: float | None = None,
) -> httpx.Response:
    kwargs: dict[str, Any] = {}
    if cookies is not None:
        kwargs["cookies"] = cookies
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise httpx.TimeoutException("Timed out during Jackett login flow")
        kwargs["timeout"] = remaining
        async with asyncio.timeout(remaining):
            return await client.get(url, **kwargs)
    return await client.get(url, **kwargs)


async def _perform_jackett_login_flow(
    dashboard_url: str,
    login_url: str,
    *,
    deadline: float | None = None,
) -> str | None:
    """
    Executes the multi-step login flow to obtain the Jackett cookie using an isolated cookie jar.
    """
    async with httpx.AsyncClient(follow_redirects=True, verify=True) as client:
        logger.info("Step 1: Requesting Dashboard (expecting redirect to Login)")
        response = await _login_get(client, dashboard_url, deadline=deadline)
        logger.debug(f"Dashboard response status: {response.status_code}")
        response.raise_for_status()

        logger.info("Step 2: Requesting Login with TestCookie")
        response = await _login_get(client, login_url, cookies={"TestCookie": "1"}, deadline=deadline)
        logger.debug(f"Login with TestCookie response status: {response.status_code}")
        response.raise_for_status()

        logger.info("Step 3: Requesting Login with cookiesChecked")
        response = await _login_get(client, f"{login_url}?cookiesChecked=1", deadline=deadline)
        logger.debug(f"Login with cookiesChecked response status: {response.status_code}")
        response.raise_for_status()

        logger.info("Step 4: Final request to Dashboard with Jackett cookie")
        response = await _login_get(client, dashboard_url, deadline=deadline)
        logger.debug(f"Final Dashboard response status: {response.status_code}")
        response.raise_for_status()

        return client.cookies.get("Jackett")


async def get_jackett_cookie(
    *,
    timeout: float | None = None,
    deadline: float | None = None,
    settings: Settings | None = None,
) -> str | None:
    """
    Retrieves the 'Jackett' cookie by following the authentication flow.
    Returns the value of the 'Jackett' cookie, or None if the login fails.
    """
    current_settings = settings or get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    if not is_secure_url(base_url):
        logger.error("Insecure JACKETT_API_URL: HTTPS or localhost is required for authentication")
        return None

    dashboard_url = f"{base_url}/UI/Dashboard"
    login_url = f"{base_url}/UI/Login"
    effective_deadline = (
        deadline if deadline is not None else (time.monotonic() + max(0.0, timeout) if timeout is not None else None)
    )

    try:
        if effective_deadline is not None and _accepts_kwarg(_perform_jackett_login_flow, "deadline"):
            jackett_cookie = await _perform_jackett_login_flow(dashboard_url, login_url, deadline=effective_deadline)
        else:
            jackett_cookie = await _perform_jackett_login_flow(dashboard_url, login_url)

        if not jackett_cookie:
            logger.warning("Jackett cookie not found after authentication flow")
            return None

        logger.info("Successfully obtained Jackett cookie")
        return jackett_cookie
    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error during Jackett authentication: status={e.response.status_code}")
        return None
    except (httpx.TimeoutException, TimeoutError):
        logger.error("Timeout during Jackett authentication")
        return None
    except Exception as e:  # noqa: BLE001
        logger.error(f"Unexpected error during Jackett authentication ({type(e).__name__})")
        return None
