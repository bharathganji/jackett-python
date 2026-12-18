import asyncio
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import Self

import httpx

from app.config import Settings, get_settings
from app.services.http_client import create_cookieless_jar, get_torrent_proxy_client, redact_url
from app.services.torrent_proxy.fetch import _check_content_length, _send_with_redirects
from app.services.torrent_proxy.validation import (
    STREAM_CHUNK_SIZE,
    TorrentFetchError,
    TorrentStreamResult,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    validate_bencoded_torrent,
    validate_jackett_torrent_url,
)

logger = logging.getLogger(__name__)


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
