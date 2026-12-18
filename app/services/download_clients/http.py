import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx

from app.config import get_settings
from app.services.download_clients.schemas import (
    ClientType,
    DownloadItemResult,
    _ClientSessionKey,
    _ConfiguredClient,
    _QbSessionState,
    _TransmissionSessionState,
    _ValidatedItem,
)

_CLIENT_TYPES: tuple[ClientType, ...] = ("qbittorrent", "transmission")
_download_http_clients: dict[ClientType, httpx.AsyncClient] = {}
_qb_sessions: dict[_ClientSessionKey, _QbSessionState] = {}
_transmission_sessions: dict[_ClientSessionKey, _TransmissionSessionState] = {}


def _create_download_http_client(timeout: float) -> httpx.AsyncClient:
    """Create an isolated AsyncClient for talking to download clients."""
    return httpx.AsyncClient(verify=True, follow_redirects=False, timeout=timeout)


_default_create_download_http_client = _create_download_http_client


def _build_pooled_client() -> httpx.AsyncClient:
    current = get_settings()
    limits = httpx.Limits(
        max_connections=current.HTTP_MAX_CONNECTIONS,
        max_keepalive_connections=current.HTTP_MAX_KEEPALIVE_CONNECTIONS,
    )
    return httpx.AsyncClient(
        verify=True,
        follow_redirects=False,
        limits=limits,
        timeout=current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS,
    )


def init_download_http_client(client_type: ClientType | None = None) -> httpx.AsyncClient:
    """Initialize isolated pooled httpx.AsyncClient instances per download client type."""
    target_types: tuple[ClientType, ...] = (client_type,) if client_type is not None else _CLIENT_TYPES
    for ctype in target_types:
        existing = _download_http_clients.get(ctype)
        if existing is None or existing.is_closed:
            _download_http_clients[ctype] = _build_pooled_client()
    return _download_http_clients[client_type or "qbittorrent"]


async def close_download_http_client() -> None:
    """Close and clear all pooled per-client download httpx.AsyncClient instances and cached sessions."""
    clients_to_close = list(_download_http_clients.values())
    _download_http_clients.clear()
    for client in clients_to_close:
        if not client.is_closed:
            await client.aclose()
    reset_download_client_state()


def get_download_http_client(client_type: ClientType = "qbittorrent") -> httpx.AsyncClient | None:
    """Return the active pooled download httpx.AsyncClient for client_type if initialized and open."""
    pkg = sys.modules.get("app.services.download_clients")
    override = getattr(pkg, "_download_http_client", None) if pkg is not None else None
    if isinstance(override, httpx.AsyncClient) and not override.is_closed:
        return override
    client = _download_http_clients.get(client_type)
    if client is not None and not client.is_closed:
        return client
    return None


def reset_download_client_state() -> None:
    """Clear cached qBittorrent and Transmission session state (for tests and credential resets)."""
    _qb_sessions.clear()
    _transmission_sessions.clear()


@asynccontextmanager
async def _acquire_download_http_client(
    timeout: float,
    client_type: ClientType = "qbittorrent",
) -> AsyncIterator[httpx.AsyncClient]:
    """
    Yield the lifespan-managed isolated pooled download client for client_type when available.
    Honors test patches on app.services.download_clients._create_download_http_client and
    _download_http_client, falling back lazily outside lifespan.
    """
    pkg = sys.modules.get("app.services.download_clients")
    factory = getattr(pkg, "_create_download_http_client", _create_download_http_client)
    if factory is not _default_create_download_http_client:
        async with factory(timeout) as mocked_client:
            yield mocked_client
        return

    pooled = get_download_http_client(client_type)
    if pooled is not None:
        yield pooled
        return

    async with _create_download_http_client(timeout) as temp_client:
        yield temp_client


def _session_key(cfg: _ConfiguredClient) -> _ClientSessionKey:
    return (cfg.url, cfg.username, cfg.password)


def _get_qb_session_state(cfg: _ConfiguredClient, client: httpx.AsyncClient) -> _QbSessionState:
    key = _session_key(cfg)
    state = _qb_sessions.get(key)
    if state is None:
        if _qb_sessions:
            _qb_sessions.clear()
            client.cookies.clear()
        state = _QbSessionState()
        _qb_sessions[key] = state
    return state


def _get_transmission_session_state(cfg: _ConfiguredClient) -> _TransmissionSessionState:
    key = _session_key(cfg)
    state = _transmission_sessions.get(key)
    if state is None:
        if _transmission_sessions:
            _transmission_sessions.clear()
        state = _TransmissionSessionState()
        _transmission_sessions[key] = state
    return state


def _failed_item(item: _ValidatedItem, error: str) -> DownloadItemResult:
    return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="failed", error=error)


def _remaining_budget(deadline: float, cap: float) -> float | None:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        return None
    return min(cap, remaining)
