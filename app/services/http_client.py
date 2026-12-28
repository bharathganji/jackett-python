import http.cookiejar
import ipaddress
import logging
import re
import urllib.request
from urllib.parse import urlparse

import httpx

from app.config import Settings, get_settings
from app.services.http_pool_guard import (
    format_pool_diagnostics as format_pool_diagnostics,
)
from app.services.http_pool_guard import (
    install_pool_orphan_guard as install_pool_orphan_guard,
)

logger = logging.getLogger(__name__)

_SECRET_PARAM_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])((?:jackett_apikey|torrent_pass|passkey|authkey|rsskey|apikey|secret|token|auth|key)=)([^&#\s'\"]+)"
)
_URL_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/?#\s'\"]+)@")
_POOL_HEADROOM_CONNECTIONS = 5
_http_client: httpx.AsyncClient | None = None
_torrent_proxy_client: httpx.AsyncClient | None = None


class _NoOpCookiePolicy(http.cookiejar.DefaultCookiePolicy):
    """Cookie policy that never stores Set-Cookie headers or attaches jar cookies."""

    def set_ok(self, cookie: http.cookiejar.Cookie, request: urllib.request.Request) -> bool:
        return False

    def return_ok(self, cookie: http.cookiejar.Cookie, request: urllib.request.Request) -> bool:
        return False


def create_cookieless_jar() -> http.cookiejar.CookieJar:
    """Return a CookieJar that refuses to persist or send automatic cookies."""
    return http.cookiejar.CookieJar(policy=_NoOpCookiePolicy())


def redact_url(url: str | httpx.URL) -> str:
    """Return only the URL path, stripping scheme, host, port, and query parameters (including apikey)."""
    parsed = urlparse(str(url))
    return parsed.path or "/"


def _collect_scrub_targets(
    api_key: str,
    base_url: str,
    settings: Settings | None,
) -> tuple[list[str], list[str]]:
    secrets_to_scrub: list[str] = [api_key] if api_key else []
    urls_to_scrub: list[str] = [base_url.rstrip("/")] if base_url else []
    if settings is None:
        return secrets_to_scrub, urls_to_scrub

    for secret in (
        settings.API_KEY,
        settings.APP_AUTH_TOKEN,
        settings.QBITTORRENT_PASSWORD,
        settings.TRANSMISSION_PASSWORD,
    ):
        stripped = secret.strip()
        if stripped:
            secrets_to_scrub.append(stripped)
    for raw_url in (
        settings.JACKETT_API_URL,
        settings.QBITTORRENT_URL,
        settings.TRANSMISSION_URL,
    ):
        stripped_url = raw_url.strip().rstrip("/")
        if stripped_url:
            urls_to_scrub.append(stripped_url)
    return secrets_to_scrub, urls_to_scrub


def sanitize_error_text(
    text: str,
    api_key: str = "",
    base_url: str = "",
    *,
    settings: Settings | None = None,
) -> str:
    """Scrub API keys, secret query/fragment params, URL userinfo, service secrets, internal URLs, and line breaks."""
    sanitized = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", text)
    sanitized = _SECRET_PARAM_RE.sub(r"\1[REDACTED]", sanitized)
    secrets_to_scrub, urls_to_scrub = _collect_scrub_targets(api_key, base_url, settings)

    for secret in sorted(set(secrets_to_scrub), key=len, reverse=True):
        sanitized = sanitized.replace(secret, "[REDACTED]")
    for internal_url in sorted(set(urls_to_scrub), key=len, reverse=True):
        sanitized = re.sub(re.escape(internal_url), "[REDACTED_URL]", sanitized, flags=re.IGNORECASE)

    sanitized = sanitized.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return sanitized.strip()


def is_secure_url(url: str) -> bool:
    """Return True if url uses HTTPS, localhost, a private IP, or a dotless internal hostname."""
    parsed = urlparse(url)
    if parsed.scheme == "https":
        return True

    hostname = parsed.hostname
    if not hostname:
        return False

    if hostname in ("localhost", "127.0.0.1", "::1"):
        return True

    try:
        ip = ipaddress.ip_address(hostname)
        if ip.is_private:
            return True
    except ValueError:
        pass

    return "." not in hostname


def _resolve_effective_max_connections(current_settings: Settings) -> int:
    min_required = current_settings.MAX_CONCURRENT_INDEXERS + _POOL_HEADROOM_CONNECTIONS
    if current_settings.HTTP_MAX_CONNECTIONS < current_settings.MAX_CONCURRENT_INDEXERS:
        logger.warning(
            "HTTP_MAX_CONNECTIONS (%d) is below MAX_CONCURRENT_INDEXERS (%d); raising effective pool limit to %d",
            current_settings.HTTP_MAX_CONNECTIONS,
            current_settings.MAX_CONCURRENT_INDEXERS,
            min_required,
        )
    return max(current_settings.HTTP_MAX_CONNECTIONS, min_required)


def init_http_client(settings: Settings | None = None) -> httpx.AsyncClient:
    """Initialize the shared pooled httpx.AsyncClient and isolated torrent proxy client."""
    global _http_client, _torrent_proxy_client

    current_settings = settings or get_settings()
    effective_max_connections = _resolve_effective_max_connections(current_settings)
    limits = httpx.Limits(
        max_connections=effective_max_connections,
        max_keepalive_connections=current_settings.HTTP_MAX_KEEPALIVE_CONNECTIONS,
    )

    if _torrent_proxy_client is None or _torrent_proxy_client.is_closed:
        _torrent_proxy_client = install_pool_orphan_guard(
            httpx.AsyncClient(
                verify=True,
                follow_redirects=False,
                limits=limits,
                cookies=create_cookieless_jar(),
            )
        )

    if _http_client is not None and not _http_client.is_closed:
        return _http_client

    _http_client = install_pool_orphan_guard(
        httpx.AsyncClient(
            verify=True,
            follow_redirects=True,
            limits=limits,
            cookies=create_cookieless_jar(),
        )
    )
    return _http_client


async def close_http_client() -> None:
    """Close and clear the shared httpx.AsyncClient and isolated torrent proxy client."""
    global _http_client, _torrent_proxy_client
    if _http_client is not None:
        if not _http_client.is_closed:
            await _http_client.aclose()
        _http_client = None
    if _torrent_proxy_client is not None:
        if not _torrent_proxy_client.is_closed:
            await _torrent_proxy_client.aclose()
        _torrent_proxy_client = None


def get_http_client() -> httpx.AsyncClient | None:
    """Return the active shared httpx.AsyncClient if initialized and open."""
    if _http_client is not None and not _http_client.is_closed:
        return _http_client
    return None


def get_torrent_proxy_client() -> httpx.AsyncClient | None:
    """Return the active isolated cookieless httpx.AsyncClient for torrent proxy requests."""
    if _torrent_proxy_client is not None and not _torrent_proxy_client.is_closed:
        return _torrent_proxy_client
    return None
