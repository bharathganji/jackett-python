import logging
from urllib.parse import urlparse

from app.config import Settings, get_settings
from app.services.download_clients.schemas import (
    DownloadClientConfigError,
    DownloadClientInfo,
    _ConfiguredClient,
)
from app.services.download_helpers import parse_allowed_save_paths
from app.services.http_client import is_secure_url
from app.services.utils import sanitize_http_url

logger = logging.getLogger(__name__)


def _parse_tags(raw_tags: str) -> tuple[str, ...]:
    return tuple(tag.strip() for tag in raw_tags.split(",") if tag.strip())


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


def _client_info(
    cfg: _ConfiguredClient,
    *,
    reachable: bool,
    categories: list[str],
    category_save_paths: dict[str, str] | None = None,
    available_tags: list[str] | None = None,
    default_save_path: str | None = None,
    free_space_bytes: int | None = None,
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
        free_space_bytes=free_space_bytes,
        default_category=cfg.default_category,
        default_tags=list(cfg.default_tags),
        default_paused=cfg.default_paused,
        supports_categories=cfg.supports_categories,
        supports_tags=cfg.supports_tags if supports_tags is None else supports_tags,
        supports_paused=cfg.supports_paused,
        supports_save_path=cfg.supports_save_path,
    )
