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
from app.services.download_helpers import (
    extract_magnet_infohash,
    extract_torrent_bytes_infohash,
    normalize_qb_torrent,
    normalize_transmission_torrent,
    parse_allowed_save_paths,
    validate_save_path,
)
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
from app.services.utils import sanitize_http_url, sanitize_magnet_uri, validate_infohash

logger = logging.getLogger(__name__)

ClientType = Literal["qbittorrent", "transmission"]
ItemStatus = Literal["queued", "duplicate", "failed"]
TorrentAction = Literal["pause", "resume", "remove"]
_ClientSessionKey = tuple[str, str, str]
_TRANSPORT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError)
_TRANSMISSION_LABELS_MIN_RPC = 16
_TRANSMISSION_TORRENT_FIELDS = [
    "hashString",
    "name",
    "status",
    "percentDone",
    "totalSize",
    "rateDownload",
    "rateUpload",
    "eta",
    "labels",
    "downloadDir",
    "error",
]


class DownloadClientConfigError(ValueError):
    """Raised when no download client or an unknown client is requested."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class DownloadItemValidationError(ValueError):
    """Raised when a batch download item or request parameter fails validation."""


class DownloadClientUpstreamError(RuntimeError):
    """Raised when a configured download client is unreachable or returns an error."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class DownloadClientInfo(BaseModel):
    id: str
    type: ClientType
    name: str
    configured: bool = True
    reachable: bool
    categories: list[str]
    category_save_paths: dict[str, str] = Field(default_factory=dict)
    available_tags: list[str] = Field(default_factory=list)
    default_save_path: str | None = None
    default_category: str | None = None
    default_tags: list[str]
    default_paused: bool
    supports_categories: bool
    supports_tags: bool
    supports_paused: bool
    supports_save_path: bool = False


class DownloadClientsResponse(BaseModel):
    clients: list[DownloadClientInfo]
    default_client_id: str | None = None


class DownloadItemRequest(BaseModel):
    id: str | None = None
    title: str | None = None
    info_hash: str | None = None
    magnet_uri: str | None = None
    download_url: str | None = None


class DownloadSendRequest(BaseModel):
    client_id: str | None = None
    category: str | None = None
    tags: list[str] | None = None
    paused: bool | None = None
    save_path: str | None = None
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
    duplicates: int = 0
    failed: int
    results: list[DownloadItemResult]


class DownloadTorrentItem(BaseModel):
    info_hash: str
    name: str
    state: str
    raw_state: str | None = None
    progress: float
    size: int
    download_speed: int
    upload_speed: int
    eta: int | None = None
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    save_path: str | None = None


class DownloadTorrentsResponse(BaseModel):
    client_id: str
    torrents: list[DownloadTorrentItem]


class DownloadTorrentActionRequest(BaseModel):
    client_id: str | None = None
    hashes: list[str] = Field(..., min_length=1, max_length=100)
    action: TorrentAction
    delete_files: bool = False


class DownloadTorrentActionResponse(BaseModel):
    client_id: str
    action: TorrentAction
    hashes: list[str]
    success: bool = True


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
    supports_save_path: bool = False


@dataclass(frozen=True)
class _ValidatedItem:
    index: int
    id: str | None
    title: str | None
    info_hash: str | None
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
    rpc_version: int | None = None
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
    supports_save_path = bool(parse_allowed_save_paths(current.DOWNLOAD_ALLOWED_SAVE_PATHS))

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
                    supports_save_path=supports_save_path,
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
                    default_tags=_parse_tags(current.TRANSMISSION_DEFAULT_LABELS),
                    default_paused=current.TRANSMISSION_DEFAULT_PAUSED,
                    supports_categories=False,
                    supports_tags=False,
                    supports_paused=True,
                    supports_save_path=supports_save_path,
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


def _client_info(
    cfg: _ConfiguredClient,
    *,
    reachable: bool,
    categories: list[str],
    category_save_paths: dict[str, str] | None = None,
    available_tags: list[str] | None = None,
    default_save_path: str | None = None,
    supports_tags: bool | None = None,
) -> DownloadClientInfo:
    return DownloadClientInfo(
        id=cfg.id,
        type=cfg.type,
        name=cfg.name,
        configured=True,
        reachable=reachable,
        categories=categories,
        category_save_paths=category_save_paths if category_save_paths is not None else {},
        available_tags=available_tags if available_tags is not None else [],
        default_save_path=default_save_path,
        default_category=cfg.default_category,
        default_tags=list(cfg.default_tags),
        default_paused=cfg.default_paused,
        supports_categories=cfg.supports_categories,
        supports_tags=cfg.supports_tags if supports_tags is None else supports_tags,
        supports_paused=cfg.supports_paused,
        supports_save_path=cfg.supports_save_path,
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


async def _qb_get_authed(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    path: str,
    timeout: float,
) -> httpx.Response:
    gen = state.generation
    response = await client.get(f"{cfg.url}{path}", timeout=timeout)
    if response.status_code in (401, 403) and await _qb_reauthenticate(client, cfg, state, gen, timeout):
        response = await client.get(f"{cfg.url}{path}", timeout=timeout)
    return response


async def _qb_post_authed(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    path: str,
    data: dict[str, str],
    timeout: float,
    *,
    files: dict[str, tuple[str, bytes, str]] | None = None,
) -> httpx.Response:
    gen = state.generation
    response = await client.post(f"{cfg.url}{path}", data=data, files=files, timeout=timeout)
    if response.status_code in (401, 403) and await _qb_reauthenticate(client, cfg, state, gen, timeout):
        response = await client.post(f"{cfg.url}{path}", data=data, files=files, timeout=timeout)
    return response


def _extract_qb_category_save_paths(payload: Any) -> tuple[list[str], dict[str, str]]:
    if not isinstance(payload, dict):
        return [], {}
    categories = sorted(payload.keys())
    save_paths: dict[str, str] = {}
    for key in categories:
        entry = payload.get(key)
        if isinstance(entry, dict):
            raw_path = entry.get("savePath")
            if isinstance(raw_path, str) and raw_path.strip():
                save_paths[key] = raw_path.strip()
    return categories, save_paths


async def _qb_fetch_tags_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
) -> list[str]:
    try:
        response = await _qb_get_authed(client, cfg, state, "/api/v2/torrents/tags", timeout)
        if response.status_code != 200:
            return []
        raw = response.json()
        if not isinstance(raw, list):
            return []
        return sorted({t.strip() for t in raw if isinstance(t, str) and t.strip()})
    except Exception:  # noqa: BLE001
        return []


async def _qb_fetch_default_save_path_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
) -> str | None:
    try:
        response = await _qb_get_authed(client, cfg, state, "/api/v2/app/defaultSavePath", timeout)
        if response.status_code != 200:
            return None
        text = response.text.strip()
        return text or None
    except Exception:  # noqa: BLE001
        return None


async def _probe_qbittorrent(cfg: _ConfiguredClient, timeout: float) -> DownloadClientInfo:
    try:
        async with _acquire_download_http_client(timeout) as client:
            state = _get_qb_session_state(cfg, client)
            if not await _qb_ensure_authenticated(client, cfg, state, timeout):
                return _client_info(cfg, reachable=False, categories=[])

            response = await _qb_get_authed(client, cfg, state, "/api/v2/torrents/categories", timeout)
            if response.status_code != 200:
                return _client_info(cfg, reachable=False, categories=[])

            categories, category_save_paths = _extract_qb_category_save_paths(response.json())
            available_tags = await _qb_fetch_tags_best_effort(client, cfg, state, timeout)
            default_save_path = await _qb_fetch_default_save_path_best_effort(client, cfg, state, timeout)
            return _client_info(
                cfg,
                reachable=True,
                categories=categories,
                category_save_paths=category_save_paths,
                available_tags=available_tags,
                default_save_path=default_save_path,
            )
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


async def _transmission_fetch_labels_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
) -> list[str]:
    try:
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "torrent-get", "arguments": {"fields": ["labels"]}},
            state,
            timeout=timeout,
        )
        if response.status_code != 200:
            return []
        body = response.json()
        if not isinstance(body, dict) or body.get("result") != "success":
            return []
        torrents = body.get("arguments", {}).get("torrents", [])
        if not isinstance(torrents, list):
            return []
        labels: set[str] = set()
        for entry in torrents:
            if isinstance(entry, dict) and isinstance(entry.get("labels"), list):
                for lbl in entry["labels"]:
                    if isinstance(lbl, str) and lbl.strip():
                        labels.add(lbl.strip())
        return sorted(labels)
    except Exception:  # noqa: BLE001
        return []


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
            if not reachable:
                return _client_info(cfg, reachable=False, categories=[])

            raw_args = data.get("arguments")
            args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
            raw_rpc = args.get("rpc-version")
            rpc_version = raw_rpc if isinstance(raw_rpc, int) and not isinstance(raw_rpc, bool) else 0
            state.rpc_version = rpc_version
            supports_tags = rpc_version >= _TRANSMISSION_LABELS_MIN_RPC

            raw_download_dir = args.get("download-dir")
            default_save_path = (
                raw_download_dir.strip() if isinstance(raw_download_dir, str) and raw_download_dir.strip() else None
            )
            available_tags = (
                await _transmission_fetch_labels_best_effort(client, cfg, state, timeout) if supports_tags else []
            )
            return _client_info(
                cfg,
                reachable=True,
                categories=[],
                available_tags=available_tags,
                default_save_path=default_save_path,
                supports_tags=supports_tags,
            )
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

        explicit_hash = validate_infohash(item.info_hash) if item.info_hash else None
        resolved_hash = explicit_hash or extract_magnet_infohash(magnet_uri)

        validated.append(
            _ValidatedItem(
                index=index,
                id=item.id,
                title=item.title,
                info_hash=resolved_hash,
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
    return await _qb_post_authed(client, cfg, state, "/api/v2/torrents/add", data, timeout, files=files)


async def _qb_fetch_existing_hashes_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
) -> set[str]:
    try:
        response = await _qb_get_authed(client, cfg, state, "/api/v2/torrents/info", timeout)
        if response.status_code != 200:
            return set()
        payload = response.json()
        if not isinstance(payload, list):
            return set()
        return {
            str(entry.get("hash", "")).strip().lower()
            for entry in payload
            if isinstance(entry, dict) and entry.get("hash")
        }
    except Exception:  # noqa: BLE001
        return set()


async def _prepare_qb_payload(
    item: _ValidatedItem,
    category: str | None,
    tags: list[str],
    paused: bool,
    save_path: str | None,
    settings: Settings,
    fetch_timeout: float,
) -> tuple[dict[str, str], dict[str, tuple[str, bytes, str]] | None, str | None]:
    data: dict[str, str] = {"paused": "true" if paused else "false"}
    if category:
        data["category"] = category
    if tags:
        cleaned_tags = [tag.strip() for tag in tags if tag.strip()]
        if cleaned_tags:
            data["tags"] = ",".join(cleaned_tags)
    if save_path:
        data["savepath"] = save_path

    if item.magnet_uri is not None:
        data["urls"] = item.magnet_uri
        return data, None, item.info_hash

    assert item.download_url is not None
    fetched = await fetch_jackett_torrent(
        item.download_url,
        settings=settings,
        timeout_override=fetch_timeout,
    )
    if fetched.magnet_uri is not None:
        data["urls"] = fetched.magnet_uri
        return data, None, item.info_hash or extract_magnet_infohash(fetched.magnet_uri)

    assert fetched.torrent_bytes is not None
    filename = sanitize_torrent_filename(item.title)
    resolved_hash = item.info_hash or extract_torrent_bytes_infohash(fetched.torrent_bytes)
    return data, {"torrents": (filename, fetched.torrent_bytes, "application/x-bittorrent")}, resolved_hash


def _parse_qb_add_response(item: _ValidatedItem, response: httpx.Response) -> DownloadItemResult:
    if response.status_code == 200 and "fails" not in response.text.strip().lower():
        return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="queued")
    return _failed_item(item, f"qBittorrent rejected torrent (HTTP {response.status_code})")


async def _qb_submit_item(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    item: _ValidatedItem,
    category: str | None,
    tags: list[str],
    paused: bool,
    save_path: str | None,
    existing_hashes: set[str],
    state: _QbSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
) -> DownloadItemResult:
    if abort_event.is_set():
        return _failed_item(item, "qBittorrent is unreachable")

    if item.info_hash and item.info_hash in existing_hashes:
        return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="duplicate")

    fetch_timeout = _remaining_budget(deadline, settings.TORRENT_PROXY_TIMEOUT_SECONDS)
    if fetch_timeout is None:
        return _failed_item(item, "Batch download deadline exceeded")

    try:
        data, files, resolved_hash = await _prepare_qb_payload(
            item, category, tags, paused, save_path, settings, fetch_timeout
        )
        if abort_event.is_set():
            return _failed_item(item, "qBittorrent is unreachable")
        if resolved_hash and resolved_hash in existing_hashes:
            return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="duplicate")

        client_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if client_timeout is None:
            return _failed_item(item, "Batch download deadline exceeded")

        response = await _qb_post_add(client, cfg, state, data, files, client_timeout)
        return _parse_qb_add_response(item, response)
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
    save_path: str | None,
    settings: Settings,
) -> list[DownloadItemResult]:
    concurrency = max(1, settings.DOWNLOAD_BATCH_CONCURRENCY)
    semaphore = asyncio.Semaphore(concurrency)
    deadline = time.monotonic() + settings.DOWNLOAD_BATCH_DEADLINE_SECONDS
    abort_event = asyncio.Event()

    async def _submit_with_limit(
        client: httpx.AsyncClient,
        state: _QbSessionState,
        existing_hashes: set[str],
        item: _ValidatedItem,
    ) -> DownloadItemResult:
        async with semaphore:
            return await _qb_submit_item(
                client,
                cfg,
                item,
                category,
                tags,
                paused,
                save_path,
                existing_hashes,
                state,
                settings,
                deadline,
                abort_event,
            )

    try:
        async with _acquire_download_http_client(settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS) as client:
            state = _get_qb_session_state(cfg, client)
            auth_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            if auth_timeout is None:
                return [_failed_item(item, "Batch download deadline exceeded") for item in items]
            if not await _qb_ensure_authenticated(client, cfg, state, auth_timeout):
                return [_failed_item(item, "Failed to authenticate with qBittorrent") for item in items]
            info_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            existing_hashes = (
                await _qb_fetch_existing_hashes_best_effort(client, cfg, state, info_timeout)
                if info_timeout is not None
                else set()
            )
            results = await asyncio.gather(
                *(_submit_with_limit(client, state, existing_hashes, item) for item in items)
            )
            return list(results)
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent batch connection failed (%s)", type(exc).__name__)
        return [_failed_item(item, "Failed to connect to qBittorrent") for item in items]


async def _transmission_supports_labels(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
) -> bool:
    if state.rpc_version is not None:
        return state.rpc_version >= _TRANSMISSION_LABELS_MIN_RPC
    try:
        response = await _transmission_rpc_call_shared(client, cfg, {"method": "session-get"}, state, timeout=timeout)
        if response.status_code != 200:
            return False
        body = response.json()
        raw_args = body.get("arguments") if isinstance(body, dict) else None
        args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
        raw_rpc = args.get("rpc-version")
        rpc_version = raw_rpc if isinstance(raw_rpc, int) and not isinstance(raw_rpc, bool) else 0
        state.rpc_version = rpc_version
        return rpc_version >= _TRANSMISSION_LABELS_MIN_RPC
    except Exception:  # noqa: BLE001
        return False


async def _prepare_transmission_arguments(
    item: _ValidatedItem,
    paused: bool,
    labels: list[str],
    save_path: str | None,
    settings: Settings,
    fetch_timeout: float,
) -> dict[str, Any]:
    arguments: dict[str, Any] = {"paused": paused}
    if labels:
        arguments["labels"] = labels
    if save_path:
        arguments["download-dir"] = save_path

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


def _parse_transmission_add_response(item: _ValidatedItem, response: httpx.Response) -> DownloadItemResult:
    if response.status_code != 200:
        return _failed_item(item, f"Transmission RPC error (HTTP {response.status_code})")
    body = response.json()
    if isinstance(body, dict) and body.get("result") == "success":
        resp_args = body.get("arguments")
        if isinstance(resp_args, dict) and "torrent-duplicate" in resp_args:
            return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="duplicate")
        return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="queued")
    rpc_err = body.get("result") if isinstance(body, dict) else None
    return _failed_item(item, str(rpc_err) if rpc_err else "Transmission rejected torrent")


async def _transmission_submit_item(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    item: _ValidatedItem,
    paused: bool,
    labels: list[str],
    save_path: str | None,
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
        arguments = await _prepare_transmission_arguments(item, paused, labels, save_path, settings, fetch_timeout)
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
        return _parse_transmission_add_response(item, response)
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
    tags: list[str],
    paused: bool,
    save_path: str | None,
    settings: Settings,
) -> list[DownloadItemResult]:
    concurrency = max(1, settings.DOWNLOAD_BATCH_CONCURRENCY)
    semaphore = asyncio.Semaphore(concurrency)
    state = _get_transmission_session_state(cfg)
    deadline = time.monotonic() + settings.DOWNLOAD_BATCH_DEADLINE_SECONDS
    abort_event = asyncio.Event()
    cleaned_tags = [tag.strip() for tag in tags if tag.strip()]

    async def _submit_with_limit(
        client: httpx.AsyncClient,
        effective_labels: list[str],
        item: _ValidatedItem,
    ) -> DownloadItemResult:
        async with semaphore:
            return await _transmission_submit_item(
                client, cfg, item, paused, effective_labels, save_path, state, settings, deadline, abort_event
            )

    async with _acquire_download_http_client(settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS) as client:
        effective_labels: list[str] = []
        if cleaned_tags:
            probe_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            if probe_timeout is not None and await _transmission_supports_labels(client, cfg, state, probe_timeout):
                effective_labels = cleaned_tags
        results = await asyncio.gather(*(_submit_with_limit(client, effective_labels, item) for item in items))
        return list(results)


async def send_to_download_client(
    request: DownloadSendRequest,
    settings: Settings | None = None,
) -> DownloadSendResponse:
    """Validate and submit a batch of torrent items to the target download client."""
    current = settings or get_settings()
    target = _resolve_target_client(request.client_id, current)
    validated_items = _validate_send_items(request.items, current.JACKETT_API_URL)

    try:
        validated_save_path = validate_save_path(request.save_path, current.DOWNLOAD_ALLOWED_SAVE_PATHS)
    except ValueError as exc:
        raise DownloadItemValidationError(str(exc)) from exc

    effective_category = request.category if request.category is not None else target.default_category
    effective_tags = request.tags if request.tags is not None else list(target.default_tags)
    effective_paused = request.paused if request.paused is not None else target.default_paused

    if target.type == "qbittorrent":
        results = await _send_batch_qbittorrent(
            target,
            validated_items,
            effective_category,
            effective_tags,
            effective_paused,
            validated_save_path,
            current,
        )
    else:
        results = await _send_batch_transmission(
            target,
            validated_items,
            effective_tags,
            effective_paused,
            validated_save_path,
            current,
        )

    queued = sum(1 for r in results if r.status == "queued")
    duplicates = sum(1 for r in results if r.status == "duplicate")
    failed = sum(1 for r in results if r.status == "failed")
    return DownloadSendResponse(
        client_id=target.id,
        queued=queued,
        duplicates=duplicates,
        failed=failed,
        results=results,
    )


async def _list_qb_torrents(cfg: _ConfiguredClient, timeout: float) -> list[DownloadTorrentItem]:
    async with _acquire_download_http_client(timeout) as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)
        response = await _qb_get_authed(client, cfg, state, "/api/v2/torrents/info", timeout)
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"qBittorrent returned HTTP {response.status_code} while listing torrents",
                status_code=502,
            )
        payload = response.json()
        if not isinstance(payload, list):
            raise DownloadClientUpstreamError("Invalid torrent list response from qBittorrent", status_code=502)
        torrents: list[DownloadTorrentItem] = []
        for entry in payload:
            if isinstance(entry, dict):
                normalized = normalize_qb_torrent(entry)
                if normalized is not None:
                    torrents.append(DownloadTorrentItem.model_validate(normalized))
        return torrents


async def _list_transmission_torrents(cfg: _ConfiguredClient, timeout: float) -> list[DownloadTorrentItem]:
    async with _acquire_download_http_client(timeout) as client:
        state = _get_transmission_session_state(cfg)
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "torrent-get", "arguments": {"fields": _TRANSMISSION_TORRENT_FIELDS}},
            state,
            timeout=timeout,
        )
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"Transmission returned HTTP {response.status_code} while listing torrents",
                status_code=502,
            )
        body = response.json()
        if not isinstance(body, dict) or body.get("result") != "success":
            raise DownloadClientUpstreamError("Transmission rejected torrent-get request", status_code=502)
        raw_torrents = body.get("arguments", {}).get("torrents", [])
        if not isinstance(raw_torrents, list):
            raise DownloadClientUpstreamError("Invalid torrent list response from Transmission", status_code=502)
        torrents: list[DownloadTorrentItem] = []
        for entry in raw_torrents:
            if isinstance(entry, dict):
                normalized = normalize_transmission_torrent(entry)
                if normalized is not None:
                    torrents.append(DownloadTorrentItem.model_validate(normalized))
        return torrents


async def list_download_torrents(
    client_id: str | None = None,
    *,
    settings: Settings | None = None,
) -> DownloadTorrentsResponse:
    """List normalized active torrents from the selected configured download client."""
    current = settings or get_settings()
    target = _resolve_target_client(client_id, current)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS

    try:
        if target.type == "qbittorrent":
            torrents = await _list_qb_torrents(target, timeout)
        else:
            torrents = await _list_transmission_torrents(target, timeout)
        return DownloadTorrentsResponse(client_id=target.id, torrents=torrents)
    except (DownloadClientConfigError, DownloadClientUpstreamError):
        raise
    except httpx.TimeoutException as exc:
        raise DownloadClientUpstreamError(f"Timeout connecting to {target.name}", status_code=504) from exc
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to list torrents from %s (%s)", target.name, type(exc).__name__)
        raise DownloadClientUpstreamError(f"Failed to connect to {target.name}", status_code=502) from exc


def _validate_action_hashes(raw_hashes: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in raw_hashes:
        valid = validate_infohash(raw)
        if valid is None:
            raise DownloadItemValidationError("Invalid torrent info_hash in hashes list")
        if valid not in seen:
            seen.add(valid)
            normalized.append(valid)
    if not normalized:
        raise DownloadItemValidationError("At least one valid torrent info_hash is required")
    return normalized


async def _qb_perform_action(
    cfg: _ConfiguredClient,
    action: TorrentAction,
    hashes: list[str],
    delete_files: bool,
    timeout: float,
) -> None:
    hashes_param = "|".join(hashes)
    async with _acquire_download_http_client(timeout) as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        if action == "remove":
            response = await _qb_post_authed(
                client,
                cfg,
                state,
                "/api/v2/torrents/delete",
                {"hashes": hashes_param, "deleteFiles": "true" if delete_files else "false"},
                timeout,
            )
        elif action == "pause":
            response = await _qb_post_authed(
                client, cfg, state, "/api/v2/torrents/pause", {"hashes": hashes_param}, timeout
            )
            if response.status_code == 404:
                response = await _qb_post_authed(
                    client, cfg, state, "/api/v2/torrents/stop", {"hashes": hashes_param}, timeout
                )
        else:
            response = await _qb_post_authed(
                client, cfg, state, "/api/v2/torrents/resume", {"hashes": hashes_param}, timeout
            )
            if response.status_code == 404:
                response = await _qb_post_authed(
                    client, cfg, state, "/api/v2/torrents/start", {"hashes": hashes_param}, timeout
                )

        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"qBittorrent rejected {action} action (HTTP {response.status_code})",
                status_code=502,
            )


async def _transmission_perform_action(
    cfg: _ConfiguredClient,
    action: TorrentAction,
    hashes: list[str],
    delete_files: bool,
    timeout: float,
) -> None:
    if action == "pause":
        payload: dict[str, Any] = {"method": "torrent-stop", "arguments": {"ids": hashes}}
    elif action == "resume":
        payload = {"method": "torrent-start", "arguments": {"ids": hashes}}
    else:
        payload = {"method": "torrent-remove", "arguments": {"ids": hashes, "delete-local-data": delete_files}}

    async with _acquire_download_http_client(timeout) as client:
        state = _get_transmission_session_state(cfg)
        response = await _transmission_rpc_call_shared(client, cfg, payload, state, timeout=timeout)
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"Transmission returned HTTP {response.status_code} for {action} action",
                status_code=502,
            )
        body = response.json()
        if not isinstance(body, dict) or body.get("result") != "success":
            raise DownloadClientUpstreamError(f"Transmission rejected {action} action", status_code=502)


async def perform_download_torrent_action(
    request: DownloadTorrentActionRequest,
    *,
    settings: Settings | None = None,
) -> DownloadTorrentActionResponse:
    """Pause, resume, or remove one or more torrents in the target download client."""
    current = settings or get_settings()
    target = _resolve_target_client(request.client_id, current)
    validated_hashes = _validate_action_hashes(request.hashes)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS

    try:
        if target.type == "qbittorrent":
            await _qb_perform_action(target, request.action, validated_hashes, request.delete_files, timeout)
        else:
            await _transmission_perform_action(target, request.action, validated_hashes, request.delete_files, timeout)
        return DownloadTorrentActionResponse(
            client_id=target.id,
            action=request.action,
            hashes=validated_hashes,
            success=True,
        )
    except (DownloadClientConfigError, DownloadClientUpstreamError):
        raise
    except httpx.TimeoutException as exc:
        raise DownloadClientUpstreamError(f"Timeout connecting to {target.name}", status_code=504) from exc
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to perform %s action on %s (%s)", request.action, target.name, type(exc).__name__)
        raise DownloadClientUpstreamError(f"Failed to connect to {target.name}", status_code=502) from exc
