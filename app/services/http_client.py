import ipaddress
import re
from urllib.parse import urlparse

import httpx

from app.config import get_settings

_APIKEY_PARAM_RE = re.compile(r"(?i)(apikey=)([^&\s'\"]+)")
_http_client: httpx.AsyncClient | None = None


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


def init_http_client() -> httpx.AsyncClient:
    """Initialize the shared pooled httpx.AsyncClient for the FastAPI lifespan."""
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        return _http_client

    current_settings = get_settings()
    limits = httpx.Limits(
        max_connections=current_settings.HTTP_MAX_CONNECTIONS,
        max_keepalive_connections=current_settings.HTTP_MAX_KEEPALIVE_CONNECTIONS,
    )
    _http_client = httpx.AsyncClient(
        verify=True,
        follow_redirects=True,
        limits=limits,
    )
    return _http_client


async def close_http_client() -> None:
    """Close and clear the shared httpx.AsyncClient."""
    global _http_client
    if _http_client is not None:
        if not _http_client.is_closed:
            await _http_client.aclose()
        _http_client = None


def get_http_client() -> httpx.AsyncClient | None:
    """Return the active shared httpx.AsyncClient if initialized and open."""
    if _http_client is not None and not _http_client.is_closed:
        return _http_client
    return None
