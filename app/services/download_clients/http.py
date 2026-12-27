import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Coroutine, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.services.download_clients.probe_cache import (
    _collect_and_clear_client_probe_flights,
    _reset_client_probe_cache,
)
from app.services.download_clients.schemas import (
    ClientSessionKey,
    ClientType,
    ConfiguredClient,
    DownloadClientConfigError,
    DownloadClientUpstreamError,
    DownloadItemResult,
    DownloadItemValidationError,
    QbSessionState,
    TransmissionSessionState,
    ValidatedItem,
)
from app.services.http_client import install_pool_orphan_guard

logger = logging.getLogger(__name__)

_CLIENT_TYPES: tuple[ClientType, ...] = ("qbittorrent", "transmission")
_download_http_clients: dict[ClientType, httpx.AsyncClient] = {}
_qb_sessions: dict[ClientSessionKey, QbSessionState] = {}
_transmission_sessions: dict[ClientSessionKey, TransmissionSessionState] = {}


def _create_download_http_client(timeout: float) -> httpx.AsyncClient:
    """Create an isolated AsyncClient for talking to download clients."""
    return httpx.AsyncClient(verify=True, follow_redirects=False, timeout=timeout)


def _build_pooled_client(settings: Settings | None = None) -> httpx.AsyncClient:
    current = settings or get_settings()
    limits = httpx.Limits(
        max_connections=current.HTTP_MAX_CONNECTIONS,
        max_keepalive_connections=current.HTTP_MAX_KEEPALIVE_CONNECTIONS,
    )
    return install_pool_orphan_guard(
        httpx.AsyncClient(
            verify=True,
            follow_redirects=False,
            limits=limits,
            timeout=current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS,
        )
    )


def init_download_http_client(
    client_type: ClientType | None = None,
    *,
    settings: Settings | None = None,
) -> httpx.AsyncClient:
    """Initialize isolated pooled httpx.AsyncClient instances per download client type."""
    target_types: tuple[ClientType, ...] = (client_type,) if client_type is not None else _CLIENT_TYPES
    for ctype in target_types:
        existing = _download_http_clients.get(ctype)
        if existing is None or existing.is_closed:
            _download_http_clients[ctype] = _build_pooled_client(settings=settings)
    return _download_http_clients[client_type or "qbittorrent"]


def _collect_and_clear_sync_flights(sessions: Mapping[Any, Any]) -> list[asyncio.Task[Any]]:
    tasks: list[asyncio.Task[Any]] = []
    for state in sessions.values():
        for attr in ("sync_flight", "labels_flight"):
            flight = getattr(state, attr, None)
            if flight is not None:
                setattr(state, attr, None)
                if not flight.task.done():
                    tasks.append(flight.task)
    return tasks


async def close_download_http_client() -> None:
    """Cancel active sync and probe flights, then close all pooled download httpx.AsyncClient instances and cached sessions."""
    sync_tasks = (
        _collect_and_clear_sync_flights(_qb_sessions)
        + _collect_and_clear_sync_flights(_transmission_sessions)
        + _collect_and_clear_client_probe_flights()
    )
    await cancel_and_await_tasks(sync_tasks)
    clients_to_close = list(_download_http_clients.values())
    _download_http_clients.clear()
    for client in clients_to_close:
        if not client.is_closed:
            await client.aclose()
    reset_download_client_state()


def get_download_http_client(client_type: ClientType = "qbittorrent") -> httpx.AsyncClient | None:
    """Return the active pooled download httpx.AsyncClient for client_type if initialized and open."""
    client = _download_http_clients.get(client_type)
    if client is not None and not client.is_closed:
        return client
    return None


def reset_download_client_state() -> None:
    """Clear cached qBittorrent and Transmission session state (for tests and credential resets)."""
    _qb_sessions.clear()
    _transmission_sessions.clear()
    _reset_client_probe_cache()


@asynccontextmanager
async def acquire_download_http_client(
    timeout: float,
    client_type: ClientType = "qbittorrent",
) -> AsyncIterator[httpx.AsyncClient]:
    """
    Yield the lifespan-managed isolated pooled download client for client_type when available,
    falling back lazily to an isolated client outside lifespan.
    """
    pooled = get_download_http_client(client_type)
    if pooled is not None:
        yield pooled
        return

    async with _create_download_http_client(timeout) as temp_client:
        yield temp_client


def _session_key(cfg: ConfiguredClient) -> ClientSessionKey:
    return (cfg.url, cfg.username, cfg.password)


def get_or_create_qb_session_state(cfg: ConfiguredClient) -> tuple[QbSessionState, bool]:
    key = _session_key(cfg)
    state = _qb_sessions.get(key)
    if state is None:
        switched = bool(_qb_sessions)
        if switched:
            for task in _collect_and_clear_sync_flights(_qb_sessions):
                task.cancel()
            _qb_sessions.clear()
        state = QbSessionState()
        _qb_sessions[key] = state
        return state, switched
    return state, False


def get_qb_session_state(cfg: ConfiguredClient, client: httpx.AsyncClient) -> QbSessionState:
    state, switched = get_or_create_qb_session_state(cfg)
    if switched:
        client.cookies.clear()
    return state


def get_transmission_session_state(cfg: ConfiguredClient) -> TransmissionSessionState:
    key = _session_key(cfg)
    state = _transmission_sessions.get(key)
    if state is None:
        if _transmission_sessions:
            for task in _collect_and_clear_sync_flights(_transmission_sessions):
                task.cancel()
            _transmission_sessions.clear()
        state = TransmissionSessionState()
        _transmission_sessions[key] = state
    return state


def failed_item(item: ValidatedItem, error: str) -> DownloadItemResult:
    return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="failed", error=error)


def decode_json_response(response: httpx.Response, error_message: str) -> Any:
    """Decode an HTTP JSON response or raise DownloadClientUpstreamError(502) on malformed payloads."""
    try:
        return response.json()
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise DownloadClientUpstreamError(error_message, status_code=502) from exc


@asynccontextmanager
async def _translate_download_client_errors(
    client_name: str,
    failure_log_prefix: str,
    *,
    log: logging.Logger = logger,
) -> AsyncIterator[None]:
    """Translate download client timeouts to HTTP 504 and unexpected exceptions to HTTP 502."""
    try:
        yield
    except (DownloadClientConfigError, DownloadClientUpstreamError, DownloadItemValidationError):
        raise
    except (httpx.TimeoutException, TimeoutError) as exc:
        raise DownloadClientUpstreamError(f"Timeout connecting to {client_name}", status_code=504) from exc
    except Exception as exc:
        log.warning("%s %s (%s)", failure_log_prefix, client_name, type(exc).__name__)
        raise DownloadClientUpstreamError(f"Failed to connect to {client_name}", status_code=502) from exc


_TELEMETRY_TAIL_WAIT_SECONDS = 1.5


def remaining_budget(deadline: float, cap: float) -> float | None:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        return None
    return min(cap, remaining)


def require_budget(deadline: float, cap: float, message: str = "Download client request timed out") -> float:
    remaining = remaining_budget(deadline, cap)
    if remaining is None:
        raise TimeoutError(message)
    return remaining


@asynccontextmanager
async def acquire_lock_with_deadline(lock: asyncio.Lock, deadline: float, cap: float) -> AsyncIterator[None]:
    remaining = require_budget(deadline, cap)
    async with asyncio.timeout(remaining):
        await lock.acquire()
    try:
        yield
    finally:
        lock.release()


async def cancel_and_await_tasks(tasks: list[asyncio.Task[Any]]) -> None:
    pending = [t for t in tasks if not t.done()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def run_primary_with_telemetry[TPrimary](
    primary_coro: Coroutine[Any, Any, TPrimary],
    telemetry_specs: list[tuple[Coroutine[Any, Any, Any], Any]],
    *,
    deadline: float,
    tail_wait_cap: float | None = None,
) -> tuple[TPrimary, list[Any]]:
    """
    Run a primary coroutine alongside best-effort telemetry coroutines under a shared deadline.
    Guarantees all sibling telemetry tasks are cancelled and awaited before returning or raising
    (preventing orphaned tasks after HTTP client close), and bounds wait time for optional
    telemetry once the primary coroutine finishes.
    """
    effective_tail_wait = _TELEMETRY_TAIL_WAIT_SECONDS if tail_wait_cap is None else tail_wait_cap
    primary_task: asyncio.Task[TPrimary] = asyncio.create_task(primary_coro)
    telemetry_tasks: list[asyncio.Task[Any]] = [asyncio.create_task(coro) for coro, _ in telemetry_specs]
    all_tasks: list[asyncio.Task[Any]] = [primary_task, *telemetry_tasks]

    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("Download client request timed out")
        async with asyncio.timeout(remaining):
            primary_result = await primary_task
    except BaseException:
        await cancel_and_await_tasks(all_tasks)
        raise

    pending_telemetry = [t for t in telemetry_tasks if not t.done()]
    if pending_telemetry:
        tail_budget = min(max(0.0, deadline - time.monotonic()), effective_tail_wait)
        if tail_budget > 0.0:
            await asyncio.wait(pending_telemetry, timeout=tail_budget)
        await cancel_and_await_tasks(telemetry_tasks)

    telemetry_results: list[Any] = []
    for task, (_, fallback) in zip(telemetry_tasks, telemetry_specs, strict=True):
        if task.done() and not task.cancelled() and task.exception() is None:
            telemetry_results.append(task.result())
        else:
            telemetry_results.append(fallback)
    return primary_result, telemetry_results
