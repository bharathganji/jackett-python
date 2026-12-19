import http.cookiejar
import ipaddress
import re
import urllib.request
from urllib.parse import urlparse

import httpx

from app.config import Settings, get_settings

_APIKEY_PARAM_RE = re.compile(r"(?i)(apikey=)([^&\s'\"]+)")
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


def sanitize_error_text(text: str, api_key: str = "", base_url: str = "") -> str:
    """Scrub API keys, apikey query parameters, internal base URLs, and line breaks from error text."""
    sanitized = _APIKEY_PARAM_RE.sub(r"\1[REDACTED]", text)
    if api_key:
        sanitized = sanitized.replace(api_key, "[REDACTED]")
    if base_url:
        sanitized = sanitized.replace(base_url, "[REDACTED_URL]")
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


def init_http_client(settings: Settings | None = None) -> httpx.AsyncClient:
    """Initialize the shared pooled httpx.AsyncClient and isolated torrent proxy client."""
    global _http_client, _torrent_proxy_client

    current_settings = settings or get_settings()
    limits = httpx.Limits(
        max_connections=current_settings.HTTP_MAX_CONNECTIONS,
        max_keepalive_connections=current_settings.HTTP_MAX_KEEPALIVE_CONNECTIONS,
    )

    if _torrent_proxy_client is None or _torrent_proxy_client.is_closed:
        _torrent_proxy_client = httpx.AsyncClient(
            verify=True,
            follow_redirects=False,
            limits=limits,
            cookies=create_cookieless_jar(),
        )

    if _http_client is not None and not _http_client.is_closed:
        return _http_client

    _http_client = httpx.AsyncClient(
        verify=True,
        follow_redirects=True,
        limits=limits,
        cookies=create_cookieless_jar(),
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
