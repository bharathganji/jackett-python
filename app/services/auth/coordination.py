import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from app.config import Settings, get_settings
from app.services.auth.budget import IndexerExecutionBudget
from app.services.auth.login import get_jackett_cookie
from app.services.cache import (
    clear_jackett_cookie_cache,
    get_jackett_cookie_from_cache,
    set_jackett_cookie_in_cache,
)

logger = logging.getLogger(__name__)

_cookie_lock = asyncio.Lock()
_last_auth_failure_time: float | None = None
_in_flight_login_task: asyncio.Task[str | None] | None = None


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
            cookie = await get_jackett_cookie(deadline=login_deadline, settings=settings)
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
    if (
        _last_auth_failure_time is not None
        and cooldown > 0.0
        and (time.monotonic() - _last_auth_failure_time) < cooldown
    ):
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
