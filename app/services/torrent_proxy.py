import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from urllib.parse import unquote, urljoin, urlparse

import httpx

from app.config import Settings, get_settings
from app.services.http_client import create_cookieless_jar, get_torrent_proxy_client, redact_url
from app.services.utils import sanitize_http_url, sanitize_magnet_uri

logger = logging.getLogger(__name__)

MAX_REDIRECT_HOPS = 3
MAX_FILENAME_LENGTH = 180
MAX_BENCODE_DEPTH = 64
STREAM_CHUNK_SIZE = 65536
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_ENCODED_TRAVERSAL_RE = re.compile(r"%(?:2e|2f|5c|00)", re.IGNORECASE)
_REJECTED_MEDIA_TYPES = frozenset(
    {
        "application/json",
        "application/xml",
        "application/xhtml+xml",
        "application/javascript",
        "application/problem+json",
        "application/problem+xml",
    }
)


@dataclass(frozen=True)
class TorrentFetchResult:
    """Typed result for buffered Jackett torrent fetches: either .torrent bytes or a resolved magnet URI."""

    torrent_bytes: bytes | None = None
    magnet_uri: str | None = None


@dataclass(frozen=True)
class TorrentStreamResult:
    """Typed result for streamed Jackett torrent fetches: either a byte stream or a resolved magnet URI."""

    stream: AsyncIterator[bytes] | None = None
    magnet_uri: str | None = None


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


def _build_required_dl_prefix(jackett_api_url: str) -> str:
    """Return the normalized '<jackett_base_path>/dl/' prefix derived from JACKETT_API_URL."""
    sanitized_base = sanitize_http_url(jackett_api_url)
    if sanitized_base is None:
        raise TorrentUrlValidationError("Jackett API URL is not valid")
    base_path = urlparse(sanitized_base).path.rstrip("/")
    return f"{base_path}/dl/"


def _validate_torrent_path(raw_path: str, required_prefix: str) -> None:
    """Reject traversal, encoded separators, backslashes, control chars, and non-/dl/ paths."""
    if "\\" in raw_path or _CONTROL_CHARS_RE.search(raw_path) or _ENCODED_TRAVERSAL_RE.search(raw_path):
        raise TorrentUrlValidationError("Torrent URL path contains disallowed characters or encoding")

    if ".." in raw_path.split("/"):
        raise TorrentUrlValidationError("Torrent URL path must not contain dot-segment traversal")

    decoded_path = unquote(raw_path)
    if "\\" in decoded_path or _CONTROL_CHARS_RE.search(decoded_path) or ".." in decoded_path.split("/"):
        raise TorrentUrlValidationError("Torrent URL path contains disallowed traversal or control characters")

    if not raw_path.startswith(required_prefix):
        raise TorrentUrlValidationError("Torrent URL path must be under the configured Jackett /dl/ endpoint")


def validate_jackett_torrent_url(url: str, jackett_api_url: str) -> str:
    """
    Validate that url is an HTTP(S) URL matching the configured JACKETT_API_URL
    scheme, hostname, effective port, and normalized '<base_path>/dl/' path prefix to prevent SSRF.
    """
    if not jackett_api_url or not jackett_api_url.strip():
        raise TorrentUrlValidationError("Jackett API URL is not configured")

    expected_origin = _extract_origin(jackett_api_url)
    candidate_origin = _extract_origin(url)
    if candidate_origin != expected_origin:
        raise TorrentUrlValidationError("Torrent URL does not match configured Jackett origin")

    sanitized = sanitize_http_url(url)
    assert sanitized is not None

    required_prefix = _build_required_dl_prefix(jackett_api_url)
    _validate_torrent_path(urlparse(sanitized).path, required_prefix)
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


def _validate_torrent_content_type(response: httpx.Response) -> None:
    """Reject obviously non-torrent Content-Type headers while allowing binary or omitted types."""
    raw_content_type = response.headers.get("content-type", "")
    media_type = raw_content_type.split(";", 1)[0].strip().lower()
    if not media_type:
        return

    if (
        media_type.startswith("text/")
        or media_type in _REJECTED_MEDIA_TYPES
        or media_type.endswith("+json")
        or media_type.endswith("+xml")
    ):
        raise TorrentFetchError(f"Upstream Jackett returned non-torrent content type: {media_type}")


def _parse_bencode_int(data: bytes, pos: int) -> int:
    end = data.find(b"e", pos + 1)
    if end == -1:
        raise ValueError("Unterminated bencode integer")
    num_bytes = data[pos + 1 : end]
    if not num_bytes or num_bytes == b"-" or num_bytes == b"-0":
        raise ValueError("Invalid bencode integer")
    digits = num_bytes[1:] if num_bytes.startswith(b"-") else num_bytes
    if not digits.isdigit() or (len(digits) > 1 and digits.startswith(b"0")):
        raise ValueError("Malformed bencode integer")
    return end + 1


def _parse_bencode_bytes_span(data: bytes, pos: int) -> tuple[int, int, int]:
    colon = data.find(b":", pos)
    if colon == -1:
        raise ValueError("Missing bencode string length delimiter")
    length_bytes = data[pos:colon]
    if not length_bytes or not length_bytes.isdigit() or (len(length_bytes) > 1 and length_bytes.startswith(b"0")):
        raise ValueError("Invalid bencode string length")
    length = int(length_bytes)
    start = colon + 1
    end = start + length
    if end > len(data):
        raise ValueError("Truncated bencode byte string")
    return start, end, end


def _parse_bencode_list(data: bytes, pos: int, depth: int) -> int:
    if depth >= MAX_BENCODE_DEPTH:
        raise ValueError("Bencode nesting depth exceeded")
    pos += 1
    while pos < len(data) and data[pos] != 0x65:  # 'e'
        pos = _parse_bencode_value(data, pos, depth + 1)
    if pos >= len(data):
        raise ValueError("Unterminated bencode list")
    return pos + 1


def _parse_bencode_dict(data: bytes, pos: int, depth: int) -> int:
    if depth >= MAX_BENCODE_DEPTH:
        raise ValueError("Bencode nesting depth exceeded")
    pos += 1
    while pos < len(data) and data[pos] != 0x65:  # 'e'
        _, _, pos = _parse_bencode_bytes_span(data, pos)
        pos = _parse_bencode_value(data, pos, depth + 1)
    if pos >= len(data):
        raise ValueError("Unterminated bencode dict")
    return pos + 1


def _parse_bencode_value(data: bytes, pos: int, depth: int) -> int:
    if pos >= len(data):
        raise ValueError("Unexpected end of bencode payload")
    token = data[pos]
    if token == 0x69:  # 'i'
        return _parse_bencode_int(data, pos)
    if token == 0x6C:  # 'l'
        return _parse_bencode_list(data, pos, depth)
    if token == 0x64:  # 'd'
        return _parse_bencode_dict(data, pos, depth)
    if 0x30 <= token <= 0x39:  # '0'-'9'
        _, _, next_pos = _parse_bencode_bytes_span(data, pos)
        return next_pos
    raise ValueError("Invalid bencode token")


def validate_bencoded_torrent(payload: bytes) -> None:
    """Validate that payload is a complete bencoded dictionary containing a top-level 'info' dictionary."""
    if not payload or payload[0] != 0x64:  # 'd'
        raise TorrentFetchError("Upstream Jackett response is not a valid .torrent file")

    has_info_dict = False
    try:
        pos = 1
        while pos < len(payload) and payload[pos] != 0x65:  # 'e'
            key_start, key_end, val_pos = _parse_bencode_bytes_span(payload, pos)
            if val_pos >= len(payload):
                raise ValueError("Missing value for bencode dict key")
            if payload[key_start:key_end] == b"info" and payload[val_pos] == 0x64:  # 'd'
                has_info_dict = True
            pos = _parse_bencode_value(payload, val_pos, depth=1)

        if pos != len(payload) - 1 or payload[pos] != 0x65:
            raise ValueError("Unterminated or trailing data in bencode torrent")
    except ValueError as exc:
        raise TorrentFetchError("Upstream Jackett response is not a valid .torrent file") from exc

    if not has_info_dict:
        raise TorrentFetchError("Upstream Jackett response is missing a valid torrent info dictionary")


def _check_content_length(response: httpx.Response, max_bytes: int) -> None:
    """Reject responses whose declared Content-Length exceeds max_bytes."""
    content_length = response.headers.get("content-length")
    if content_length is None:
        return
    try:
        if int(content_length) > max_bytes:
            raise TorrentTooLargeError(f"Torrent file exceeds maximum allowed size of {max_bytes} bytes")
    except ValueError:
        pass


async def _read_bounded_response(response: httpx.Response, max_bytes: int, deadline: float) -> bytes:
    """Read response body up to max_bytes within deadline, raising TorrentTooLargeError or TorrentTimeoutError."""
    _check_content_length(response, max_bytes)

    buffer = bytearray()
    async for chunk in response.aiter_bytes():
        if time.monotonic() > deadline:
            raise TorrentTimeoutError("Timed out fetching torrent file from Jackett")
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise TorrentTooLargeError(f"Torrent file exceeds maximum allowed size of {max_bytes} bytes")
    return bytes(buffer)


def _resolve_redirect_target(
    current_url: str,
    response: httpx.Response,
    jackett_api_url: str,
) -> tuple[str | None, str | None]:
    """
    Resolve a redirect Location header.
    Returns (None, magnet_uri) for validated magnet: redirects, or (next_http_url, None)
    for strictly validated same-origin /dl/ redirects.
    """
    location = response.headers.get("location")
    if not location:
        raise TorrentUrlValidationError("Upstream redirect missing Location header")
    if _CONTROL_CHARS_RE.search(location):
        raise TorrentUrlValidationError("Upstream redirect Location contains control characters")

    if location.strip().lower().startswith("magnet:"):
        magnet_uri = sanitize_magnet_uri(location)
        if magnet_uri is None:
            raise TorrentUrlValidationError("Upstream redirect contains an invalid magnet URI")
        return None, magnet_uri

    next_url = urljoin(current_url, location)
    return validate_jackett_torrent_url(next_url, jackett_api_url), None


async def _send_single_hop(
    client: httpx.AsyncClient,
    current_url: str,
    jackett_api_url: str,
    remaining: float,
) -> tuple[httpx.Response | None, str | None, str | None]:
    """
    Execute a single streaming GET hop within remaining timeout.
    Returns (open_response, next_http_url, resolved_magnet_uri).
    """
    response: httpx.Response | None = None
    try:
        async with asyncio.timeout(remaining):
            request = client.build_request("GET", current_url, timeout=remaining)
            response = await client.send(request, stream=True, follow_redirects=False)
            if response.is_redirect:
                next_url, magnet_uri = _resolve_redirect_target(current_url, response, jackett_api_url)
                await response.aclose()
                response = None
                return None, next_url, magnet_uri

            if response.status_code < 200 or response.status_code >= 300:
                status_code = response.status_code
                await response.aclose()
                response = None
                logger.warning(
                    "Upstream Jackett torrent fetch returned status %s for %s",
                    status_code,
                    redact_url(current_url),
                )
                raise TorrentFetchError(f"Upstream Jackett returned HTTP {status_code}")

            _validate_torrent_content_type(response)
            return response, None, None
    except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError):
        if response is not None:
            await response.aclose()
        raise
    except (httpx.TimeoutException, TimeoutError) as exc:
        if response is not None:
            await response.aclose()
        logger.warning("Upstream Jackett torrent fetch timed out for %s", redact_url(current_url))
        raise TorrentTimeoutError("Timed out fetching torrent file from Jackett") from exc
    except httpx.HTTPError as exc:
        if response is not None:
            await response.aclose()
        logger.warning(
            "Upstream Jackett torrent fetch failed for %s (%s)",
            redact_url(current_url),
            type(exc).__name__,
        )
        raise TorrentFetchError("Failed to fetch torrent file from Jackett") from exc


async def _send_with_redirects(
    client: httpx.AsyncClient,
    validated_url: str,
    jackett_api_url: str,
    deadline: float,
) -> tuple[httpx.Response | None, str | None]:
    """
    Send a streaming GET request following up to MAX_REDIRECT_HOPS same-origin /dl/ redirects.
    Returns (open_response, None) on HTTP 2xx with valid Content-Type, or (None, magnet_uri)
    when Jackett redirects to a validated magnet: URI.
    """
    current_url = validated_url
    for _ in range(MAX_REDIRECT_HOPS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger.warning("Upstream Jackett torrent fetch timed out for %s", redact_url(current_url))
            raise TorrentTimeoutError("Timed out fetching torrent file from Jackett")

        response, next_url, magnet_uri = await _send_single_hop(client, current_url, jackett_api_url, remaining)
        if response is not None:
            return response, None
        if magnet_uri is not None:
            return None, magnet_uri
        assert next_url is not None
        current_url = next_url

    raise TorrentUrlValidationError("Too many upstream redirects")


async def _fetch_with_client(
    client: httpx.AsyncClient,
    validated_url: str,
    jackett_api_url: str,
    timeout: float,
    max_bytes: int,
) -> TorrentFetchResult:
    """Fetch validated .torrent bytes or magnet redirect under a single monotonic deadline."""
    deadline = time.monotonic() + timeout
    response, magnet_uri = await _send_with_redirects(client, validated_url, jackett_api_url, deadline)
    if magnet_uri is not None:
        return TorrentFetchResult(magnet_uri=magnet_uri)

    assert response is not None
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TorrentTimeoutError("Timed out fetching torrent file from Jackett")
        async with asyncio.timeout(remaining):
            payload = await _read_bounded_response(response, max_bytes, deadline)
        validate_bencoded_torrent(payload)
        return TorrentFetchResult(torrent_bytes=payload)
    except (TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError):
        raise
    except (httpx.TimeoutException, TimeoutError) as exc:
        logger.warning("Upstream Jackett torrent body read timed out for %s", redact_url(validated_url))
        raise TorrentTimeoutError("Timed out fetching torrent file from Jackett") from exc
    except httpx.HTTPError as exc:
        logger.warning(
            "Upstream Jackett torrent body read failed for %s (%s)",
            redact_url(validated_url),
            type(exc).__name__,
        )
        raise TorrentFetchError("Failed to fetch torrent file from Jackett") from exc
    finally:
        await response.aclose()


async def fetch_jackett_torrent(
    url: str,
    *,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
    timeout_override: float | None = None,
) -> TorrentFetchResult:
    """
    Validate url against JACKETT_API_URL and fetch the .torrent binary (or resolved magnet: redirect)
    server-side using a cookieless HTTP client with bounded monotonic timeout, bounded size,
    strict same-origin /dl/ redirect enforcement, and bencode validation.
    """
    current_settings = settings or get_settings()
    validated_url = validate_jackett_torrent_url(url, current_settings.JACKETT_API_URL)
    timeout = timeout_override if timeout_override is not None else current_settings.TORRENT_PROXY_TIMEOUT_SECONDS
    max_bytes = current_settings.TORRENT_PROXY_MAX_BYTES

    active_client = http_client or get_torrent_proxy_client()
    if active_client is not None:
        return await _fetch_with_client(
            active_client,
            validated_url,
            current_settings.JACKETT_API_URL,
            timeout,
            max_bytes,
        )

    async with httpx.AsyncClient(
        verify=True,
        follow_redirects=False,
        cookies=create_cookieless_jar(),
    ) as temp_client:
        return await _fetch_with_client(
            temp_client,
            validated_url,
            current_settings.JACKETT_API_URL,
            timeout,
            max_bytes,
        )


async def _pre_read_first_chunk(
    byte_iter: AsyncIterator[bytes],
    max_bytes: int,
    chunk_size: int,
    deadline: float,
) -> tuple[bytes, bool]:
    """
    Pre-read up to min(chunk_size, max_bytes + 1) bytes before sending StreamingResponse headers.
    Returns (initial_bytes, stream_exhausted).
    """
    target_bytes = min(chunk_size, max_bytes + 1)
    initial = bytearray()
    exhausted = False

    while len(initial) < target_bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TorrentTimeoutError("Timed out fetching torrent file from Jackett")
        try:
            async with asyncio.timeout(remaining):
                chunk = await anext(byte_iter)
        except StopAsyncIteration:
            exhausted = True
            break
        if not chunk:
            continue
        initial.extend(chunk)
        if len(initial) > max_bytes:
            raise TorrentTooLargeError(f"Torrent file exceeds maximum allowed size of {max_bytes} bytes")

    if not initial or initial[0] != 0x64:  # 'd'
        raise TorrentFetchError("Upstream Jackett response is not a valid .torrent file")

    initial_bytes = bytes(initial)
    if exhausted:
        validate_bencoded_torrent(initial_bytes)
    return initial_bytes, exhausted


async def _single_chunk_stream(payload: bytes) -> AsyncIterator[bytes]:
    yield payload


async def _close_stream_resources(
    response: httpx.Response | None,
    owned_client: httpx.AsyncClient | None,
) -> None:
    if response is not None:
        await response.aclose()
    if owned_client is not None:
        await owned_client.aclose()


async def _stream_remaining_chunks(
    first_chunk: bytes,
    byte_iter: AsyncIterator[bytes],
    response: httpx.Response,
    owned_client: httpx.AsyncClient | None,
    max_bytes: int,
    deadline: float,
    redacted_url: str,
) -> AsyncIterator[bytes]:
    """Yield pre-read first chunk followed by remaining upstream chunks with size/deadline enforcement."""
    total_bytes = len(first_chunk)
    try:
        yield first_chunk
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning("Upstream Jackett torrent stream timed out for %s", redacted_url)
                raise TorrentTimeoutError("Timed out fetching torrent file from Jackett")
            try:
                async with asyncio.timeout(remaining):
                    chunk = await anext(byte_iter)
            except StopAsyncIteration:
                break
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                logger.warning(
                    "Upstream Jackett torrent stream exceeded max size (%s bytes) for %s",
                    max_bytes,
                    redacted_url,
                )
                raise TorrentTooLargeError(f"Torrent file exceeds maximum allowed size of {max_bytes} bytes")
            yield chunk
    finally:
        await _close_stream_resources(response, owned_client)


async def open_jackett_torrent_stream(
    url: str,
    *,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
    chunk_size: int = STREAM_CHUNK_SIZE,
) -> TorrentStreamResult:
    """
    Validate url against JACKETT_API_URL and open a streaming 64 KiB .torrent response
    (or return a validated magnet_uri on magnet: redirect) with bounded size and monotonic timeout.
    """
    current_settings = settings or get_settings()
    validated_url = validate_jackett_torrent_url(url, current_settings.JACKETT_API_URL)
    timeout = current_settings.TORRENT_PROXY_TIMEOUT_SECONDS
    max_bytes = current_settings.TORRENT_PROXY_MAX_BYTES
    deadline = time.monotonic() + timeout

    active_client = http_client or get_torrent_proxy_client()
    owned_client: httpx.AsyncClient | None = None
    if active_client is None:
        owned_client = httpx.AsyncClient(
            verify=True,
            follow_redirects=False,
            cookies=create_cookieless_jar(),
        )
        active_client = owned_client

    response: httpx.Response | None = None
    try:
        response, magnet_uri = await _send_with_redirects(
            active_client,
            validated_url,
            current_settings.JACKETT_API_URL,
            deadline,
        )
        if magnet_uri is not None:
            await _close_stream_resources(None, owned_client)
            return TorrentStreamResult(magnet_uri=magnet_uri)

        assert response is not None
        _check_content_length(response, max_bytes)
        byte_iter = response.aiter_bytes(chunk_size=chunk_size)
        first_chunk, exhausted = await _pre_read_first_chunk(byte_iter, max_bytes, chunk_size, deadline)
        if exhausted:
            await _close_stream_resources(response, owned_client)
            return TorrentStreamResult(stream=_single_chunk_stream(first_chunk))

        stream = _stream_remaining_chunks(
            first_chunk,
            byte_iter,
            response,
            owned_client,
            max_bytes,
            deadline,
            redact_url(validated_url),
        )
        return TorrentStreamResult(stream=stream)
    except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError):
        await _close_stream_resources(response, owned_client)
        raise
    except (httpx.TimeoutException, TimeoutError) as exc:
        await _close_stream_resources(response, owned_client)
        logger.warning("Upstream Jackett torrent stream timed out for %s", redact_url(validated_url))
        raise TorrentTimeoutError("Timed out fetching torrent file from Jackett") from exc
    except httpx.HTTPError as exc:
        await _close_stream_resources(response, owned_client)
        logger.warning(
            "Upstream Jackett torrent stream failed for %s (%s)",
            redact_url(validated_url),
            type(exc).__name__,
        )
        raise TorrentFetchError("Failed to fetch torrent file from Jackett") from exc
