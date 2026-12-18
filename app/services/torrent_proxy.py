import asyncio
import hashlib
import logging
import posixpath
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Self
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

import httpx

from app.config import Settings, get_settings
from app.services.bencode import (
    TorrentInspectFileEntry,
    find_bencoded_info_span,
    parse_torrent_for_inspection,
)
from app.services.cpu_pool import run_in_cpu_pool_with_fallback
from app.services.download_helpers import extract_magnet_infohash
from app.services.http_client import create_cookieless_jar, get_torrent_proxy_client, redact_url
from app.services.utils import sanitize_http_url, sanitize_magnet_uri

logger = logging.getLogger(__name__)

MAX_REDIRECT_HOPS = 3
MAX_FILENAME_LENGTH = 180
MAX_INSPECT_FILES = 500
STREAM_CHUNK_SIZE = 65536
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_ENCODED_TRAVERSAL_RE = re.compile(r"%(?:2e|2f|5c|3b|00)", re.IGNORECASE)
SUSPICIOUS_EXTENSIONS = frozenset(
    {
        ".exe",
        ".bat",
        ".scr",
        ".lnk",
        ".msi",
        ".vbs",
        ".ps1",
        ".cmd",
        ".com",
        ".pif",
        ".jar",
        ".sh",
    }
)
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
    info_span: tuple[int, int] | None = None
    info_hash: str | None = None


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

    parsed = urlsplit(sanitized)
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
    base_path = urlsplit(sanitized_base).path.rstrip("/")
    return f"{base_path}/dl/"


def _validate_torrent_path(raw_path: str, required_prefix: str) -> None:
    """Reject traversal, semicolons, encoded separators, backslashes, control chars, and non-/dl/ paths."""
    if (
        "\\" in raw_path
        or ";" in raw_path
        or _CONTROL_CHARS_RE.search(raw_path)
        or _ENCODED_TRAVERSAL_RE.search(raw_path)
    ):
        raise TorrentUrlValidationError("Torrent URL path contains disallowed characters or encoding")

    if ".." in raw_path.split("/"):
        raise TorrentUrlValidationError("Torrent URL path must not contain dot-segment traversal")

    decoded_path = unquote(raw_path)
    if (
        "\\" in decoded_path
        or ";" in decoded_path
        or _CONTROL_CHARS_RE.search(decoded_path)
        or ".." in decoded_path.split("/")
    ):
        raise TorrentUrlValidationError("Torrent URL path contains disallowed traversal or control characters")

    if not raw_path.startswith(required_prefix):
        raise TorrentUrlValidationError("Torrent URL path must be under the configured Jackett /dl/ endpoint")


def _extract_httpx_origin(parsed_url: httpx.URL) -> tuple[str, str, int]:
    """Extract normalized (scheme, host, effective_port) from httpx.URL and reject embedded credentials."""
    if parsed_url.username or parsed_url.password:
        raise TorrentUrlValidationError("URL must not contain embedded credentials")
    scheme = parsed_url.scheme.lower()
    host = (parsed_url.host or "").lower()
    if scheme not in ("http", "https") or not host:
        raise TorrentUrlValidationError("URL must be a valid http or https URL")
    port = parsed_url.port
    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    return scheme, host, effective_port


def validate_jackett_torrent_url(url: str, jackett_api_url: str) -> str:
    """
    Validate that url is an HTTP(S) URL matching the configured JACKETT_API_URL
    scheme, hostname, effective port, and normalized '<base_path>/dl/' path prefix to prevent SSRF.
    Uses both urlsplit and httpx.URL so the exact RFC 3986 path sent by httpx is validated and returned.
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
    _validate_torrent_path(urlsplit(sanitized).path, required_prefix)

    try:
        parsed_httpx = httpx.URL(sanitized)
    except httpx.InvalidURL as exc:
        raise TorrentUrlValidationError("URL is not a valid HTTP URL") from exc

    if _extract_httpx_origin(parsed_httpx) != expected_origin:
        raise TorrentUrlValidationError("Torrent URL does not match configured Jackett origin")

    try:
        raw_httpx_path = parsed_httpx.raw_path.decode("ascii").split("?", 1)[0]
    except UnicodeDecodeError as exc:
        raise TorrentUrlValidationError("Torrent URL path contains invalid non-ASCII bytes") from exc

    _validate_torrent_path(raw_httpx_path, required_prefix)
    _validate_torrent_path(parsed_httpx.path, required_prefix)
    return str(parsed_httpx)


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


def validate_bencoded_torrent(payload: bytes) -> tuple[int, int]:
    """
    Validate that payload is a complete bencoded dictionary containing a top-level 'info' dictionary
    and return its validated (start, end) byte span.
    """
    try:
        info_span = find_bencoded_info_span(payload)
    except ValueError as exc:
        raise TorrentFetchError("Upstream Jackett response is not a valid .torrent file") from exc

    if info_span is None:
        raise TorrentFetchError("Upstream Jackett response is missing a valid torrent info dictionary")
    return info_span


def _validate_torrent_payload_worker(
    payload: bytes,
    compute_infohash: bool = False,
) -> tuple[tuple[int, int], str | None]:
    """Top-level picklable worker validating a .torrent payload and optionally computing SHA-1 infohash."""
    info_span = validate_bencoded_torrent(payload)
    info_hash: str | None = None
    if compute_infohash:
        start, end = info_span
        info_hash = hashlib.sha1(memoryview(payload)[start:end], usedforsecurity=False).hexdigest().lower()
    return info_span, info_hash


async def _validate_torrent_payload_offloaded(
    payload: bytes,
    *,
    compute_infohash: bool = False,
    settings: Settings | None = None,
) -> tuple[tuple[int, int], str | None]:
    current = settings or get_settings()
    if current.TORZNAB_XML_PARSE_WORKERS > 0 and len(payload) >= current.TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES:
        return await run_in_cpu_pool_with_fallback(
            _validate_torrent_payload_worker,
            payload,
            compute_infohash,
            settings=current,
        )
    return _validate_torrent_payload_worker(payload, compute_infohash)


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
            result_response = response
            response = None
            return result_response, None, None
    except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError):
        raise
    except (httpx.TimeoutException, TimeoutError) as exc:
        logger.warning("Upstream Jackett torrent fetch timed out for %s", redact_url(current_url))
        raise TorrentTimeoutError("Timed out fetching torrent file from Jackett") from exc
    except httpx.HTTPError as exc:
        logger.warning(
            "Upstream Jackett torrent fetch failed for %s (%s)",
            redact_url(current_url),
            type(exc).__name__,
        )
        raise TorrentFetchError("Failed to fetch torrent file from Jackett") from exc
    finally:
        if response is not None:
            await response.aclose()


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
    *,
    settings: Settings | None = None,
    validate_bencode: bool = True,
    compute_infohash: bool = False,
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
        info_span: tuple[int, int] | None = None
        info_hash: str | None = None
        if validate_bencode:
            info_span, info_hash = await _validate_torrent_payload_offloaded(
                payload,
                compute_infohash=compute_infohash,
                settings=settings,
            )
        return TorrentFetchResult(
            torrent_bytes=payload,
            info_span=info_span,
            info_hash=info_hash,
        )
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
    validate_bencode: bool = True,
    compute_infohash: bool = False,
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
            settings=current_settings,
            validate_bencode=validate_bencode,
            compute_infohash=compute_infohash,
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
            settings=current_settings,
            validate_bencode=validate_bencode,
            compute_infohash=compute_infohash,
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


async def _single_chunk_stream(payload: bytes) -> AsyncGenerator[bytes, None]:
    yield payload


async def _close_stream_resources(
    response: httpx.Response | None,
    owned_client: httpx.AsyncClient | None,
) -> None:
    try:
        if response is not None:
            await response.aclose()
    finally:
        if owned_client is not None:
            await owned_client.aclose()


class ManagedTorrentStream(AsyncIterator[bytes]):
    """Closeable async byte stream that guarantees idempotent cleanup even if never iterated."""

    def __init__(
        self,
        generator: AsyncGenerator[bytes, None],
        response: httpx.Response | None = None,
        owned_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._generator = generator
        self._response = response
        self._owned_client = owned_client
        self._closed = False

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> bytes:
        try:
            return await anext(self._generator)
        except StopAsyncIteration:
            await self.aclose()
            raise
        except BaseException:
            await self.aclose()
            raise

    async def _close_resources(self) -> None:
        response = self._response
        owned_client = self._owned_client
        self._response = None
        self._owned_client = None
        if response is not None or owned_client is not None:
            await _close_stream_resources(response, owned_client)

    async def aclose(self) -> None:
        """Idempotently close the underlying generator, upstream response, and temporary HTTP client."""
        if self._closed:
            return
        self._closed = True
        try:
            await self._generator.aclose()
        finally:
            await self._close_resources()


async def _stream_remaining_chunks(
    first_chunk: bytes,
    byte_iter: AsyncIterator[bytes],
    max_bytes: int,
    deadline: float,
    redacted_url: str,
    on_close: Callable[[], Awaitable[None]],
) -> AsyncGenerator[bytes, None]:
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
            except (httpx.TimeoutException, TimeoutError) as exc:
                logger.warning("Upstream Jackett torrent stream timed out for %s", redacted_url)
                raise TorrentTimeoutError("Timed out fetching torrent file from Jackett") from exc
            except httpx.HTTPError as exc:
                logger.warning(
                    "Upstream Jackett torrent stream failed for %s (%s)",
                    redacted_url,
                    type(exc).__name__,
                )
                raise TorrentFetchError("Failed to fetch torrent file from Jackett") from exc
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
        await on_close()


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
    handed_off = False
    try:
        response, magnet_uri = await _send_with_redirects(
            active_client,
            validated_url,
            current_settings.JACKETT_API_URL,
            deadline,
        )
        if magnet_uri is not None:
            return TorrentStreamResult(magnet_uri=magnet_uri)

        assert response is not None
        _check_content_length(response, max_bytes)
        byte_iter = response.aiter_bytes(chunk_size=chunk_size)
        first_chunk, exhausted = await _pre_read_first_chunk(byte_iter, max_bytes, chunk_size, deadline)
        if exhausted:
            return TorrentStreamResult(stream=ManagedTorrentStream(_single_chunk_stream(first_chunk)))

        stream_ref: list[ManagedTorrentStream] = []

        async def _close_callback() -> None:
            if stream_ref:
                await stream_ref[0]._close_resources()

        generator = _stream_remaining_chunks(
            first_chunk,
            byte_iter,
            max_bytes,
            deadline,
            redact_url(validated_url),
            _close_callback,
        )
        managed_stream = ManagedTorrentStream(generator, response=response, owned_client=owned_client)
        stream_ref.append(managed_stream)
        handed_off = True
        return TorrentStreamResult(stream=managed_stream)
    except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError):
        raise
    except (httpx.TimeoutException, TimeoutError) as exc:
        logger.warning("Upstream Jackett torrent stream timed out for %s", redact_url(validated_url))
        raise TorrentTimeoutError("Timed out fetching torrent file from Jackett") from exc
    except httpx.HTTPError as exc:
        logger.warning(
            "Upstream Jackett torrent stream failed for %s (%s)",
            redact_url(validated_url),
            type(exc).__name__,
        )
        raise TorrentFetchError("Failed to fetch torrent file from Jackett") from exc
    finally:
        if not handed_off:
            await _close_stream_resources(response, owned_client)


def _decode_bencode_text(raw: object) -> str | None:
    if not isinstance(raw, bytes):
        return None
    text = _CONTROL_CHARS_RE.sub("", raw.decode("utf-8", errors="replace")).strip()
    return text or None


def _redact_tracker_url(raw: object) -> str | None:
    text = _decode_bencode_text(raw)
    if not text:
        return None
    try:
        parsed = urlsplit(text)
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not scheme or not host:
        return None
    return f"{scheme}://{host}"


def _extract_redacted_trackers_from_fields(
    announce: bytes | None,
    announce_list: list[object] | None,
) -> list[str]:
    trackers: set[str] = set()
    primary = _redact_tracker_url(announce)
    if primary:
        trackers.add(primary)

    if isinstance(announce_list, list):
        for tier in announce_list:
            if isinstance(tier, list):
                for entry in tier:
                    redacted = _redact_tracker_url(entry)
                    if redacted:
                        trackers.add(redacted)
            else:
                redacted = _redact_tracker_url(tier)
                if redacted:
                    trackers.add(redacted)
    return sorted(trackers)


def _extract_file_extension(path: str) -> str:
    basename = path.rsplit("/", 1)[-1]
    _, ext = posixpath.splitext(basename)
    return ext.lower() if ext else "(none)"


def _clean_segment_span(payload: bytes, start: int, end: int) -> str:
    text = _CONTROL_CHARS_RE.sub("", payload[start:end].decode("utf-8", errors="replace")).strip()
    if not text:
        return ""
    return text.replace("\\", "/").strip("/")


def _last_non_empty_segment(payload: bytes, spans: tuple[tuple[int, int], ...]) -> str | None:
    for start, end in reversed(spans):
        cleaned = _clean_segment_span(payload, start, end)
        if cleaned:
            return cleaned
    return None


def _join_normalized_path(payload: bytes, spans: tuple[tuple[int, int], ...]) -> str:
    parts: list[str] = []
    for start, end in spans:
        cleaned = _clean_segment_span(payload, start, end)
        if cleaned:
            parts.append(cleaned)
    return "/".join(parts)


def _format_extensions_summary(ext_stats: dict[str, list[int]]) -> list[dict[str, Any]]:
    return [
        {"extension": ext, "count": stats[0], "size": stats[1]}
        for ext, stats in sorted(ext_stats.items(), key=lambda kv: (-kv[1][1], -kv[1][0], kv[0]))
    ]


def _summarize_multifile_spans(
    payload: bytes,
    entries: list[TorrentInspectFileEntry],
) -> tuple[int, int, bool, list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    total_files = 0
    total_size = 0
    ext_stats: dict[str, list[int]] = {}
    suspicious_files: list[str] = []
    bounded_files: list[dict[str, Any]] = []

    for entry in entries:
        last_seg = _last_non_empty_segment(payload, entry.path_spans)
        if last_seg is None:
            continue
        total_files += 1
        size = entry.size
        total_size += size
        ext = _extract_file_extension(last_seg)
        bucket = ext_stats.get(ext)
        if bucket is None:
            ext_stats[ext] = [1, size]
        else:
            bucket[0] += 1
            bucket[1] += size

        need_bounded = total_files <= MAX_INSPECT_FILES
        need_suspicious = ext in SUSPICIOUS_EXTENSIONS and len(suspicious_files) < MAX_INSPECT_FILES
        if need_bounded or need_suspicious:
            full_path = _join_normalized_path(payload, entry.path_spans)
            if need_bounded:
                bounded_files.append({"path": full_path, "size": size})
            if need_suspicious:
                suspicious_files.append(full_path)

    return (
        total_size,
        total_files,
        total_files > MAX_INSPECT_FILES,
        bounded_files,
        _format_extensions_summary(ext_stats),
        suspicious_files,
    )


def _summarize_single_file(
    name: str,
    size: int,
) -> tuple[int, int, bool, list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    ext = _extract_file_extension(name)
    suspicious_files = [name] if ext in SUSPICIOUS_EXTENSIONS else []
    return (
        size,
        1,
        False,
        [{"path": name, "size": size}],
        [{"extension": ext, "count": 1, "size": size}],
        suspicious_files,
    )


def inspect_torrent_bytes(payload: bytes) -> dict[str, Any]:
    """Decode validated .torrent bytes in a single selective pass into bounded file-tree and metadata output."""
    try:
        parsed = parse_torrent_for_inspection(payload)
    except ValueError as exc:
        raise TorrentFetchError("Upstream Jackett response is not a valid .torrent file") from exc

    if parsed is None:
        raise TorrentFetchError("Upstream Jackett response is missing a valid torrent info dictionary")

    start, end = parsed.info_span
    info_hash = hashlib.sha1(memoryview(payload)[start:end], usedforsecurity=False).hexdigest().lower()
    name = _decode_bencode_text(parsed.name_utf8 or parsed.name) or "Unknown"

    if parsed.files is not None:
        total_size, total_files, truncated, files, extensions, suspicious_files = _summarize_multifile_spans(
            payload, parsed.files
        )
    else:
        single_size = parsed.length if parsed.length is not None and parsed.length >= 0 else 0
        total_size, total_files, truncated, files, extensions, suspicious_files = _summarize_single_file(
            name, single_size
        )

    piece_length = parsed.piece_length if parsed.piece_length is not None and parsed.piece_length > 0 else None
    piece_count = (
        parsed.pieces_byte_length // 20
        if parsed.pieces_byte_length is not None and parsed.pieces_byte_length >= 20
        else None
    )
    creation_date = parsed.creation_date if parsed.creation_date is not None and parsed.creation_date > 0 else None
    is_private = parsed.private == 1

    return {
        "source": "torrent",
        "name": name,
        "total_size": total_size,
        "total_files": total_files,
        "truncated": truncated,
        "files": files,
        "extensions": extensions,
        "suspicious_files": suspicious_files,
        "is_private": is_private,
        "comment": _decode_bencode_text(parsed.comment),
        "creation_date": creation_date,
        "piece_length": piece_length,
        "piece_count": piece_count,
        "trackers": _extract_redacted_trackers_from_fields(parsed.announce, parsed.announce_list),
        "info_hash": info_hash,
    }


def inspect_magnet_uri(magnet_uri: str) -> dict[str, Any]:
    """Return structured inspection metadata for a URL that resolved to a magnet: redirect."""
    parsed = urlsplit(magnet_uri)
    params = parse_qs(parsed.query)
    raw_dn = params.get("dn", [None])[0]
    name = _CONTROL_CHARS_RE.sub("", raw_dn).strip() if isinstance(raw_dn, str) and raw_dn.strip() else None

    return {
        "source": "magnet",
        "name": name,
        "total_size": 0,
        "total_files": 0,
        "truncated": False,
        "files": [],
        "extensions": [],
        "suspicious_files": [],
        "is_private": False,
        "comment": None,
        "creation_date": None,
        "piece_length": None,
        "piece_count": None,
        "trackers": [],
        "info_hash": extract_magnet_infohash(magnet_uri),
    }


async def inspect_jackett_torrent(
    url: str,
    *,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Fetch a Jackett .torrent (or magnet redirect) and validate/inspect it in a single pass."""
    current = settings or get_settings()
    fetched = await fetch_jackett_torrent(
        url,
        settings=current,
        http_client=http_client,
        validate_bencode=False,
    )
    if fetched.magnet_uri is not None:
        return inspect_magnet_uri(fetched.magnet_uri)
    assert fetched.torrent_bytes is not None
    payload = fetched.torrent_bytes
    if current.TORZNAB_XML_PARSE_WORKERS > 0 and len(payload) >= current.TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES:
        return await run_in_cpu_pool_with_fallback(inspect_torrent_bytes, payload, settings=current)
    return inspect_torrent_bytes(payload)
