import asyncio
import base64
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.services.http_client import is_secure_url
from app.services.torrent_proxy import (
    TorrentFetchError,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    fetch_jackett_torrent,
    sanitize_torrent_filename,
    validate_jackett_torrent_url,
)
from app.services.utils import sanitize_http_url, sanitize_magnet_uri

logger = logging.getLogger(__name__)

ClientType = Literal["qbittorrent", "transmission"]
ItemStatus = Literal["queued", "failed"]
_ClientSessionKey = tuple[str, str, str]
_TRANSPORT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError)


class DownloadClientConfigError(ValueError):
    """Raised when no download client or an unknown client is requested."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class DownloadItemValidationError(ValueError):
    """Raised when a batch download item fails magnet or SSRF URL validation."""


class DownloadClientInfo(BaseModel):
    id: str
    type: ClientType
    name: str
    configured: bool = True
    reachable: bool
    categories: list[str]
    default_category: str | None = None
    default_tags: list[str]
    default_paused: bool
    supports_categories: bool
    supports_tags: bool
    supports_paused: bool


class DownloadClientsResponse(BaseModel):
    clients: list[DownloadClientInfo]
    default_client_id: str | None = None


class DownloadItemRequest(BaseModel):
    id: str | None = None
    title: str | None = None
    magnet_uri: str | None = None
    download_url: str | None = None


class DownloadSendRequest(BaseModel):
    client_id: str | None = None
    category: str | None = None
    tags: list[str] | None = None
    paused: bool | None = None
    items: list[DownloadItemRequest] = Field(..., min_length=1, max_length=50)


class DownloadItemResult(BaseModel):
    index: int
    id: str | None = None
    title: str | None = None
    status: ItemStatus
    error: str | None = None


class DownloadSendResponse(BaseModel):
    client_id: str
    queued: int
    failed: int
    results: list[DownloadItemResult]


@dataclass(frozen=True)
class _ConfiguredClient:
    id: str
    type: ClientType
    name: str
    url: str
    username: str
    password: str
    default_category: str | None
    default_tags: tuple[str, ...]
    default_paused: bool
    supports_categories: bool
    supports_tags: bool
    supports_paused: bool


@dataclass(frozen=True)
class _ValidatedItem:
    index: int
    id: str | None
    title: str | None
    magnet_uri: str | None
    download_url: str | None


@dataclass
class _QbSessionState:
    authenticated: bool = False
    generation: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class _TransmissionSessionState:
    """Shared Transmission session ID state coordinated across probes and concurrent batch workers."""

    session_id: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


_download_http_client: httpx.AsyncClient | None = None
_qb_sessions: dict[_ClientSessionKey, _QbSessionState] = {}
_transmission_sessions: dict[_ClientSessionKey, _TransmissionSessionState] = {}


def _parse_tags(raw_tags: str) -> tuple[str, ...]:
    return tuple(tag.strip() for tag in raw_tags.split(",") if tag.strip())


def _create_download_http_client(timeout: float) -> httpx.AsyncClient:
    """Create an isolated AsyncClient for talking to download clients."""
    return httpx.AsyncClient(verify=True, follow_redirects=False, timeout=timeout)


_default_create_download_http_client = _create_download_http_client


def init_download_http_client() -> httpx.AsyncClient:
    """Initialize the dedicated pooled httpx.AsyncClient for download client communication."""
    global _download_http_client
    if _download_http_client is not None and not _download_http_client.is_closed:
        return _download_http_client

    current = get_settings()
    limits = httpx.Limits(
        max_connections=current.HTTP_MAX_CONNECTIONS,
        max_keepalive_connections=current.HTTP_MAX_KEEPALIVE_CONNECTIONS,
    )
    _download_http_client = httpx.AsyncClient(
        verify=True,
        follow_redirects=False,
        limits=limits,
        timeout=current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS,
    )
    return _download_http_client


async def close_download_http_client() -> None:
    """Close and clear the shared download httpx.AsyncClient and cached client sessions."""
    global _download_http_client
    if _download_http_client is not None:
        if not _download_http_client.is_closed:
            await _download_http_client.aclose()
        _download_http_client = None
    reset_download_client_state()


def get_download_http_client() -> httpx.AsyncClient | None:
    """Return the active pooled download httpx.AsyncClient if initialized and open."""
    if _download_http_client is not None and not _download_http_client.is_closed:
        return _download_http_client
    return None


def reset_download_client_state() -> None:
    """Clear cached qBittorrent and Transmission session state (for tests and credential resets)."""
    _qb_sessions.clear()
    _transmission_sessions.clear()


@asynccontextmanager
async def _acquire_download_http_client(timeout: float) -> AsyncIterator[httpx.AsyncClient]:
    """
    Yield the lifespan-managed pooled download client when available.
    Honors test patches on _create_download_http_client and falls back lazily outside lifespan.
    """
    if _create_download_http_client is not _default_create_download_http_client:
        async with _create_download_http_client(timeout) as mocked_client:
            yield mocked_client
        return

    pooled = get_download_http_client()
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


def _resolve_transmission_rpc_url(raw_url: str) -> str:
    """Ensure Transmission RPC URL includes /transmission/rpc when only a bare origin is configured."""
    stripped = raw_url.rstrip("/")
    parsed = urlparse(stripped)
    if not parsed.path or parsed.path == "/":
        return f"{stripped}/transmission/rpc"
    return stripped


def get_configured_clients(settings: Settings | None = None) -> list[_ConfiguredClient]:
    """Build configured download client records exclusively from server environment settings."""
    current = settings or get_settings()
    clients: list[_ConfiguredClient] = []

    qb_url = sanitize_http_url(current.QBITTORRENT_URL)
    if qb_url is not None:
        if not is_secure_url(qb_url):
            logger.warning(
                "Ignoring insecure QBITTORRENT_URL; use HTTPS, localhost, a private IP, or a dotless internal hostname"
            )
        else:
            clients.append(
                _ConfiguredClient(
                    id="qbittorrent",
                    type="qbittorrent",
                    name="qBittorrent",
                    url=qb_url.rstrip("/"),
                    username=current.QBITTORRENT_USERNAME,
                    password=current.QBITTORRENT_PASSWORD,
                    default_category=current.QBITTORRENT_DEFAULT_CATEGORY.strip() or None,
                    default_tags=_parse_tags(current.QBITTORRENT_DEFAULT_TAGS),
                    default_paused=current.QBITTORRENT_DEFAULT_PAUSED,
                    supports_categories=True,
                    supports_tags=True,
                    supports_paused=True,
                )
            )

    tr_url = sanitize_http_url(current.TRANSMISSION_URL)
    if tr_url is not None:
        if not is_secure_url(tr_url):
            logger.warning(
                "Ignoring insecure TRANSMISSION_URL; use HTTPS, localhost, a private IP, or a dotless internal hostname"
            )
        else:
            clients.append(
                _ConfiguredClient(
                    id="transmission",
                    type="transmission",
                    name="Transmission",
                    url=_resolve_transmission_rpc_url(tr_url),
                    username=current.TRANSMISSION_USERNAME,
                    password=current.TRANSMISSION_PASSWORD,
                    default_category=None,
                    default_tags=(),
                    default_paused=current.TRANSMISSION_DEFAULT_PAUSED,
                    supports_categories=False,
                    supports_tags=False,
                    supports_paused=True,
                )
            )

    return clients


def resolve_default_client_id(
    clients: list[_ConfiguredClient],
    settings: Settings | None = None,
) -> str | None:
    """Resolve the default client ID from DOWNLOAD_CLIENT_DEFAULT or first configured client."""
    if not clients:
        return None
    current = settings or get_settings()
    preferred = current.DOWNLOAD_CLIENT_DEFAULT.strip().lower()
    if preferred and any(c.id == preferred for c in clients):
        return preferred
    return clients[0].id


def _client_info(cfg: _ConfiguredClient, *, reachable: bool, categories: list[str]) -> DownloadClientInfo:
    return DownloadClientInfo(
        id=cfg.id,
        type=cfg.type,
        name=cfg.name,
        configured=True,
        reachable=reachable,
        categories=categories,
        default_category=cfg.default_category,
        default_tags=list(cfg.default_tags),
        default_paused=cfg.default_paused,
        supports_categories=cfg.supports_categories,
        supports_tags=cfg.supports_tags,
        supports_paused=cfg.supports_paused,
    )


async def _qb_login(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    *,
    timeout: float | None = None,
) -> bool:
    """Authenticate with qBittorrent Web API when credentials are configured."""
    if not cfg.username and not cfg.password:
        return True
    if not is_secure_url(cfg.url):
        logger.warning("Refusing to send qBittorrent credentials over an insecure URL")
        return False
    kwargs: dict[str, Any] = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    response = await client.post(
        f"{cfg.url}/api/v2/auth/login",
        data={"username": cfg.username, "password": cfg.password},
        **kwargs,
    )
    return response.status_code == 200 and response.text.strip().lower() == "ok."


async def _qb_ensure_authenticated(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
) -> bool:
    if not cfg.username and not cfg.password:
        return True
    if state.authenticated:
        return True
    async with state.lock:
        if state.authenticated:
            return True
        ok = await _qb_login(client, cfg, timeout=timeout)
        state.authenticated = ok
        if ok:
            state.generation += 1
        return ok


async def _qb_reauthenticate(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    failed_generation: int,
    timeout: float,
) -> bool:
    if not cfg.username and not cfg.password:
        return False
    async with state.lock:
        if state.authenticated and state.generation != failed_generation:
            return True
        state.authenticated = False
        ok = await _qb_login(client, cfg, timeout=timeout)
        state.authenticated = ok
        if ok:
            state.generation += 1
        return ok


async def _probe_qbittorrent(cfg: _ConfiguredClient, timeout: float) -> DownloadClientInfo:
    try:
        async with _acquire_download_http_client(timeout) as client:
            state = _get_qb_session_state(cfg, client)
            if not await _qb_ensure_authenticated(client, cfg, state, timeout):
                return _client_info(cfg, reachable=False, categories=[])

            gen = state.generation
            response = await client.get(f"{cfg.url}/api/v2/torrents/categories", timeout=timeout)
            if response.status_code in (401, 403) and await _qb_reauthenticate(client, cfg, state, gen, timeout):
                response = await client.get(f"{cfg.url}/api/v2/torrents/categories", timeout=timeout)

            if response.status_code != 200:
                return _client_info(cfg, reachable=False, categories=[])
            payload = response.json()
            categories = sorted(payload.keys()) if isinstance(payload, dict) else []
            return _client_info(cfg, reachable=True, categories=categories)
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent probe failed (%s)", type(exc).__name__)
        return _client_info(cfg, reachable=False, categories=[])


def _transmission_auth(cfg: _ConfiguredClient) -> httpx.BasicAuth | None:
    if cfg.username or cfg.password:
        return httpx.BasicAuth(cfg.username, cfg.password)
    return None


async def _transmission_post(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float | None = None,
) -> httpx.Response:
    auth = _transmission_auth(cfg)
    if auth is not None and not is_secure_url(cfg.url):
        logger.warning("Refusing to send Transmission credentials over an insecure URL")
        raise DownloadClientConfigError("Refusing to send Transmission credentials over an insecure URL")

    kwargs: dict[str, Any] = {"json": payload, "headers": headers}
    if auth is not None:
        kwargs["auth"] = auth
    if timeout is not None:
        kwargs["timeout"] = timeout
    return await client.post(cfg.url, **kwargs)


async def _transmission_rpc_call(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    payload: dict[str, Any],
    session_id: str | None,
    *,
    timeout: float | None = None,
) -> tuple[httpx.Response, str | None]:
    """Perform a Transmission RPC call, transparently handling the 409 X-Transmission-Session-Id handshake."""
    headers: dict[str, str] = {}
    if session_id:
        headers["X-Transmission-Session-Id"] = session_id

    response = await _transmission_post(client, cfg, payload, headers, timeout=timeout)
    if response.status_code == 409:
        new_session_id = response.headers.get("X-Transmission-Session-Id")
        if new_session_id:
            headers["X-Transmission-Session-Id"] = new_session_id
            response = await _transmission_post(client, cfg, payload, headers, timeout=timeout)
            return response, new_session_id
    return response, session_id


async def _transmission_rpc_call_shared(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    payload: dict[str, Any],
    state: _TransmissionSessionState,
    *,
    timeout: float | None = None,
) -> httpx.Response:
    """Execute a Transmission RPC call while coordinating cached/rotated 409 session handshakes."""
    current_session_id = state.session_id
    if current_session_id is None:
        async with state.lock:
            if state.session_id is None:
                response, new_session_id = await _transmission_rpc_call(client, cfg, payload, None, timeout=timeout)
                state.session_id = new_session_id
                return response
            current_session_id = state.session_id

    response = await _transmission_post(
        client,
        cfg,
        payload,
        {"X-Transmission-Session-Id": current_session_id},
        timeout=timeout,
    )
    if response.status_code != 409:
        return response

    async with state.lock:
        if state.session_id == current_session_id:
            refreshed = response.headers.get("X-Transmission-Session-Id")
            if refreshed:
                state.session_id = refreshed
        retry_session_id = state.session_id

    if not retry_session_id:
        return response
    return await _transmission_post(
        client,
        cfg,
        payload,
        {"X-Transmission-Session-Id": retry_session_id},
        timeout=timeout,
    )


async def _probe_transmission(cfg: _ConfiguredClient, timeout: float) -> DownloadClientInfo:
    try:
        async with _acquire_download_http_client(timeout) as client:
            state = _get_transmission_session_state(cfg)
            response = await _transmission_rpc_call_shared(
                client,
                cfg,
                {"method": "session-get"},
                state,
                timeout=timeout,
            )
            if response.status_code != 200:
                return _client_info(cfg, reachable=False, categories=[])
            data = response.json()
            reachable = isinstance(data, dict) and data.get("result") == "success"
            return _client_info(cfg, reachable=reachable, categories=[])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Transmission probe failed (%s)", type(exc).__name__)
        return _client_info(cfg, reachable=False, categories=[])


async def list_download_clients(settings: Settings | None = None) -> DownloadClientsResponse:
    """Return configured download clients with live reachability and categories."""
    current = settings or get_settings()
    configured = get_configured_clients(current)
    if not configured:
        return DownloadClientsResponse(clients=[], default_client_id=None)

    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS
    tasks = [
        _probe_qbittorrent(cfg, timeout) if cfg.type == "qbittorrent" else _probe_transmission(cfg, timeout)
        for cfg in configured
    ]
    probed = await asyncio.gather(*tasks)
    return DownloadClientsResponse(
        clients=list(probed),
        default_client_id=resolve_default_client_id(configured, current),
    )


def _validate_send_items(
    items: list[DownloadItemRequest],
    jackett_api_url: str,
) -> list[_ValidatedItem]:
    """Validate every item upfront so invalid magnet URIs or SSRF URLs return HTTP 400."""
    validated: list[_ValidatedItem] = []
    for index, item in enumerate(items):
        magnet_uri: str | None = None
        if item.magnet_uri is not None and item.magnet_uri.strip() != "":
            magnet_uri = sanitize_magnet_uri(item.magnet_uri)
            if magnet_uri is None:
                raise DownloadItemValidationError(f"Item {index}: invalid magnet_uri")

        download_url: str | None = None
        if item.download_url is not None and item.download_url.strip() != "":
            try:
                download_url = validate_jackett_torrent_url(item.download_url, jackett_api_url)
            except TorrentUrlValidationError as exc:
                raise DownloadItemValidationError(f"Item {index}: {exc}") from exc

        if magnet_uri is None and download_url is None:
            raise DownloadItemValidationError(f"Item {index}: magnet_uri or download_url is required")

        validated.append(
            _ValidatedItem(
                index=index,
                id=item.id,
                title=item.title,
                magnet_uri=magnet_uri,
                download_url=download_url,
            )
        )
    return validated


def _resolve_target_client(
    requested_client_id: str | None,
    settings: Settings,
) -> _ConfiguredClient:
    configured = get_configured_clients(settings)
    if not configured:
        raise DownloadClientConfigError("No download client is configured", status_code=503)

    target_id = (
        requested_client_id.strip().lower()
        if requested_client_id and requested_client_id.strip()
        else resolve_default_client_id(configured, settings)
    )
    for cfg in configured:
        if cfg.id == target_id:
            return cfg
    raise DownloadClientConfigError("Requested download client is not configured", status_code=400)


def _failed_item(item: _ValidatedItem, error: str) -> DownloadItemResult:
    return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="failed", error=error)


def _remaining_budget(deadline: float, cap: float) -> float | None:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        return None
    return min(cap, remaining)


async def _qb_post_add(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    data: dict[str, str],
    files: dict[str, tuple[str, bytes, str]] | None,
    timeout: float,
) -> httpx.Response:
    gen = state.generation
    response = await client.post(f"{cfg.url}/api/v2/torrents/add", data=data, files=files, timeout=timeout)
    if response.status_code in (401, 403) and await _qb_reauthenticate(client, cfg, state, gen, timeout):
        response = await client.post(f"{cfg.url}/api/v2/torrents/add", data=data, files=files, timeout=timeout)
    return response


async def _prepare_qb_payload(
    item: _ValidatedItem,
    category: str | None,
    tags: list[str],
    paused: bool,
    settings: Settings,
    fetch_timeout: float,
) -> tuple[dict[str, str], dict[str, tuple[str, bytes, str]] | None]:
    data: dict[str, str] = {"paused": "true" if paused else "false"}
    if category:
        data["category"] = category
    if tags:
        cleaned_tags = [tag.strip() for tag in tags if tag.strip()]
        if cleaned_tags:
            data["tags"] = ",".join(cleaned_tags)

    if item.magnet_uri is not None:
        data["urls"] = item.magnet_uri
        return data, None

    assert item.download_url is not None
    fetched = await fetch_jackett_torrent(
        item.download_url,
        settings=settings,
        timeout_override=fetch_timeout,
    )
    if fetched.magnet_uri is not None:
        data["urls"] = fetched.magnet_uri
        return data, None

    assert fetched.torrent_bytes is not None
    filename = sanitize_torrent_filename(item.title)
    return data, {"torrents": (filename, fetched.torrent_bytes, "application/x-bittorrent")}


async def _qb_submit_item(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    item: _ValidatedItem,
    category: str | None,
    tags: list[str],
    paused: bool,
    state: _QbSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
) -> DownloadItemResult:
    if abort_event.is_set():
        return _failed_item(item, "qBittorrent is unreachable")

    fetch_timeout = _remaining_budget(deadline, settings.TORRENT_PROXY_TIMEOUT_SECONDS)
    if fetch_timeout is None:
        return _failed_item(item, "Batch download deadline exceeded")

    try:
        data, files = await _prepare_qb_payload(item, category, tags, paused, settings, fetch_timeout)
        if abort_event.is_set():
            return _failed_item(item, "qBittorrent is unreachable")

        client_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if client_timeout is None:
            return _failed_item(item, "Batch download deadline exceeded")

        response = await _qb_post_add(client, cfg, state, data, files, client_timeout)
        if response.status_code == 200 and "fails" not in response.text.strip().lower():
            return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="queued")
        return _failed_item(item, f"qBittorrent rejected torrent (HTTP {response.status_code})")
    except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError) as exc:
        return _failed_item(item, str(exc))
    except _TRANSPORT_ERRORS as exc:
        abort_event.set()
        logger.warning("qBittorrent transport failure; aborting remaining batch items (%s)", type(exc).__name__)
        return _failed_item(item, "Failed to connect to qBittorrent")
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent item submission failed (%s)", type(exc).__name__)
        return _failed_item(item, "Failed to submit torrent to qBittorrent")


async def _send_batch_qbittorrent(
    cfg: _ConfiguredClient,
    items: list[_ValidatedItem],
    category: str | None,
    tags: list[str],
    paused: bool,
    settings: Settings,
) -> list[DownloadItemResult]:
    concurrency = max(1, settings.DOWNLOAD_BATCH_CONCURRENCY)
    semaphore = asyncio.Semaphore(concurrency)
    deadline = time.monotonic() + settings.DOWNLOAD_BATCH_DEADLINE_SECONDS
    abort_event = asyncio.Event()

    async def _submit_with_limit(
        client: httpx.AsyncClient,
        state: _QbSessionState,
        item: _ValidatedItem,
    ) -> DownloadItemResult:
        async with semaphore:
            return await _qb_submit_item(
                client, cfg, item, category, tags, paused, state, settings, deadline, abort_event
            )

    try:
        async with _acquire_download_http_client(settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS) as client:
            state = _get_qb_session_state(cfg, client)
            auth_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            if auth_timeout is None:
                return [_failed_item(item, "Batch download deadline exceeded") for item in items]
            if not await _qb_ensure_authenticated(client, cfg, state, auth_timeout):
                return [_failed_item(item, "Failed to authenticate with qBittorrent") for item in items]
            results = await asyncio.gather(*(_submit_with_limit(client, state, item) for item in items))
            return list(results)
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent batch connection failed (%s)", type(exc).__name__)
        return [_failed_item(item, "Failed to connect to qBittorrent") for item in items]


async def _prepare_transmission_arguments(
    item: _ValidatedItem,
    paused: bool,
    settings: Settings,
    fetch_timeout: float,
) -> dict[str, Any]:
    arguments: dict[str, Any] = {"paused": paused}
    if item.magnet_uri is not None:
        arguments["filename"] = item.magnet_uri
        return arguments

    assert item.download_url is not None
    fetched = await fetch_jackett_torrent(
        item.download_url,
        settings=settings,
        timeout_override=fetch_timeout,
    )
    if fetched.magnet_uri is not None:
        arguments["filename"] = fetched.magnet_uri
        return arguments

    assert fetched.torrent_bytes is not None
    arguments["metainfo"] = base64.b64encode(fetched.torrent_bytes).decode("ascii")
    return arguments


async def _transmission_submit_item(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    item: _ValidatedItem,
    paused: bool,
    state: _TransmissionSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
) -> DownloadItemResult:
    if abort_event.is_set():
        return _failed_item(item, "Transmission is unreachable")

    fetch_timeout = _remaining_budget(deadline, settings.TORRENT_PROXY_TIMEOUT_SECONDS)
    if fetch_timeout is None:
        return _failed_item(item, "Batch download deadline exceeded")

    try:
        arguments = await _prepare_transmission_arguments(item, paused, settings, fetch_timeout)
        if abort_event.is_set():
            return _failed_item(item, "Transmission is unreachable")

        client_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if client_timeout is None:
            return _failed_item(item, "Batch download deadline exceeded")

        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "torrent-add", "arguments": arguments},
            state,
            timeout=client_timeout,
        )
        if response.status_code == 200:
            body = response.json()
            if isinstance(body, dict) and body.get("result") == "success":
                return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="queued")
            rpc_err = body.get("result") if isinstance(body, dict) else None
            return _failed_item(item, str(rpc_err) if rpc_err else "Transmission rejected torrent")
        return _failed_item(item, f"Transmission RPC error (HTTP {response.status_code})")
    except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError) as exc:
        return _failed_item(item, str(exc))
    except _TRANSPORT_ERRORS as exc:
        abort_event.set()
        logger.warning("Transmission transport failure; aborting remaining batch items (%s)", type(exc).__name__)
        return _failed_item(item, "Failed to connect to Transmission")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Transmission item submission failed (%s)", type(exc).__name__)
        return _failed_item(item, "Failed to submit torrent to Transmission")


async def _send_batch_transmission(
    cfg: _ConfiguredClient,
    items: list[_ValidatedItem],
    paused: bool,
    settings: Settings,
) -> list[DownloadItemResult]:
    concurrency = max(1, settings.DOWNLOAD_BATCH_CONCURRENCY)
    semaphore = asyncio.Semaphore(concurrency)
    state = _get_transmission_session_state(cfg)
    deadline = time.monotonic() + settings.DOWNLOAD_BATCH_DEADLINE_SECONDS
    abort_event = asyncio.Event()

    async def _submit_with_limit(client: httpx.AsyncClient, item: _ValidatedItem) -> DownloadItemResult:
        async with semaphore:
            return await _transmission_submit_item(client, cfg, item, paused, state, settings, deadline, abort_event)

    async with _acquire_download_http_client(settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS) as client:
        results = await asyncio.gather(*(_submit_with_limit(client, item) for item in items))
        return list(results)


async def send_to_download_client(
    request: DownloadSendRequest,
    settings: Settings | None = None,
) -> DownloadSendResponse:
    """Validate and submit a batch of torrent items to the target download client."""
    current = settings or get_settings()
    target = _resolve_target_client(request.client_id, current)
    validated_items = _validate_send_items(request.items, current.JACKETT_API_URL)

    effective_category = request.category if request.category is not None else target.default_category
    effective_tags = request.tags if request.tags is not None else list(target.default_tags)
    effective_paused = request.paused if request.paused is not None else target.default_paused

    if target.type == "qbittorrent":
        results = await _send_batch_qbittorrent(
            target, validated_items, effective_category, effective_tags, effective_paused, current
        )
    else:
        results = await _send_batch_transmission(target, validated_items, effective_paused, current)

    queued = sum(1 for r in results if r.status == "queued")
    failed = len(results) - queued
    return DownloadSendResponse(client_id=target.id, queued=queued, failed=failed, results=results)
