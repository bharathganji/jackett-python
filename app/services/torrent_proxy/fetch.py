import asyncio
import logging
import time
from urllib.parse import urljoin

import httpx

from app.config import Settings, get_settings
from app.services.http_client import create_cookieless_jar, get_torrent_proxy_client, redact_url
from app.services.torrent_proxy.validation import (
    _CONTROL_CHARS_RE,
    MAX_REDIRECT_HOPS,
    TorrentFetchError,
    TorrentFetchResult,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    _validate_torrent_content_type,
    _validate_torrent_payload_offloaded,
    validate_jackett_torrent_url,
)
from app.services.utils import sanitize_magnet_uri

logger = logging.getLogger(__name__)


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
