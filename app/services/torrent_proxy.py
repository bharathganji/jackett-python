import logging
import re
from urllib.parse import urljoin, urlparse

import httpx

from app.config import Settings, get_settings
from app.services.http_client import get_http_client, redact_url
from app.services.utils import sanitize_http_url

logger = logging.getLogger(__name__)

MAX_REDIRECT_HOPS = 3
MAX_FILENAME_LENGTH = 180
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


class TorrentUrlValidationError(ValueError):
    """Raised when a torrent URL fails syntax or Jackett origin SSRF validation."""


class TorrentTooLargeError(ValueError):
    """Raised when a fetched .torrent payload exceeds the configured size limit."""


class TorrentTimeoutError(TimeoutError):
    """Raised when fetching a .torrent file from Jackett times out."""


class TorrentFetchError(RuntimeError):
    """Raised when fetching a .torrent file from Jackett fails upstream."""


def _extract_origin(raw_url: str) -> tuple[str, str, int]:
    """Return normalized (scheme, hostname, effective_port) or raise TorrentUrlValidationError."""
    sanitized = sanitize_http_url(raw_url)
    if sanitized is None:
        raise TorrentUrlValidationError("URL must be a valid http or https URL")

    parsed = urlparse(sanitized)
    if parsed.username is not None or parsed.password is not None:
        raise TorrentUrlValidationError("URL must not contain embedded credentials")

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise TorrentUrlValidationError("URL must include a valid hostname")

    scheme = parsed.scheme.lower()
    try:
        port = parsed.port
    except ValueError as exc:
        raise TorrentUrlValidationError("URL contains an invalid port") from exc

    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    return scheme, hostname, effective_port


def validate_jackett_torrent_url(url: str, jackett_api_url: str) -> str:
    """
    Validate that url is an HTTP(S) URL matching the configured JACKETT_API_URL
    scheme, hostname, and effective port to prevent SSRF.
    """
    if not jackett_api_url or not jackett_api_url.strip():
        raise TorrentUrlValidationError("Jackett API URL is not configured")

    expected_origin = _extract_origin(jackett_api_url)
    candidate_origin = _extract_origin(url)
    if candidate_origin != expected_origin:
        raise TorrentUrlValidationError("Torrent URL does not match configured Jackett origin")

    sanitized = sanitize_http_url(url)
    assert sanitized is not None
    return sanitized


def sanitize_torrent_filename(filename: str | None) -> str:
    """Return a safe ASCII attachment filename guaranteed to end with .torrent."""
    if not filename:
        return "download.torrent"

    cleaned = _CONTROL_CHARS_RE.sub("", filename).strip()
    cleaned = cleaned.replace("/", " ").replace("\\", " ")
    cleaned = _SAFE_FILENAME_RE.sub("_", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" ._-")

    if cleaned.lower().endswith(".torrent"):
        cleaned = cleaned[:-8].strip(" ._-")

    if not cleaned:
        cleaned = "download"

    max_stem = MAX_FILENAME_LENGTH - len(".torrent")
    return f"{cleaned[:max_stem].rstrip(' ._-') or 'download'}.torrent"


async def _read_bounded_response(response: httpx.Response, max_bytes: int) -> bytes:
    """Read response body up to max_bytes, raising TorrentTooLargeError if exceeded."""
    content_length = response.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                raise TorrentTooLargeError(f"Torrent file exceeds maximum allowed size of {max_bytes} bytes")
        except ValueError:
            pass

    buffer = bytearray()
    async for chunk in response.aiter_bytes():
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise TorrentTooLargeError(f"Torrent file exceeds maximum allowed size of {max_bytes} bytes")
    return bytes(buffer)


async def _fetch_with_client(
    client: httpx.AsyncClient,
    validated_url: str,
    jackett_api_url: str,
    timeout: float,
    max_bytes: int,
) -> bytes:
    """Stream .torrent bytes without following cross-origin redirects."""
    current_url = validated_url
    for _ in range(MAX_REDIRECT_HOPS + 1):
        try:
            async with client.stream(
                "GET",
                current_url,
                timeout=timeout,
                follow_redirects=False,
            ) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise TorrentUrlValidationError("Upstream redirect missing Location header")
                    next_url = urljoin(current_url, location)
                    current_url = validate_jackett_torrent_url(next_url, jackett_api_url)
                    continue

                if response.status_code < 200 or response.status_code >= 300:
                    logger.warning(
                        "Upstream Jackett torrent fetch returned status %s for %s",
                        response.status_code,
                        redact_url(current_url),
                    )
                    raise TorrentFetchError(f"Upstream Jackett returned HTTP {response.status_code}")

                return await _read_bounded_response(response, max_bytes)
        except (TorrentUrlValidationError, TorrentTooLargeError, TorrentFetchError):
            raise
        except httpx.TimeoutException as exc:
            logger.warning("Upstream Jackett torrent fetch timed out for %s", redact_url(current_url))
            raise TorrentTimeoutError("Timed out fetching torrent file from Jackett") from exc
        except httpx.HTTPError as exc:
            logger.warning(
                "Upstream Jackett torrent fetch failed for %s (%s)",
                redact_url(current_url),
                type(exc).__name__,
            )
            raise TorrentFetchError("Failed to fetch torrent file from Jackett") from exc

    raise TorrentUrlValidationError("Too many upstream redirects")


async def fetch_jackett_torrent(
    url: str,
    *,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> bytes:
    """
    Validate url against JACKETT_API_URL and fetch the .torrent binary server-side
    with bounded timeout, bounded size, and strict same-origin redirect enforcement.
    """
    current_settings = settings or get_settings()
    validated_url = validate_jackett_torrent_url(url, current_settings.JACKETT_API_URL)
    timeout = current_settings.TORRENT_PROXY_TIMEOUT_SECONDS
    max_bytes = current_settings.TORRENT_PROXY_MAX_BYTES

    active_client = http_client or get_http_client()
    if active_client is not None:
        return await _fetch_with_client(
            active_client,
            validated_url,
            current_settings.JACKETT_API_URL,
            timeout,
            max_bytes,
        )

    async with httpx.AsyncClient(verify=True, follow_redirects=False) as temp_client:
        return await _fetch_with_client(
            temp_client,
            validated_url,
            current_settings.JACKETT_API_URL,
            timeout,
            max_bytes,
        )
