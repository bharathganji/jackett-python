import asyncio
import gzip
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
)

_GZIP_OFFLOAD_MIN_BYTES = 65536
_BYPASS_MEDIA_TYPES = frozenset({"text/event-stream", "application/x-bittorrent"})


def _parse_qvalue(params: list[str]) -> float:
    for param in params:
        key, sep, val = param.strip().partition("=")
        if sep and key.strip().lower() == "q":
            try:
                return max(0.0, min(1.0, float(val.strip())))
            except ValueError:
                return 0.0
    return 1.0


def _accepts_gzip(scope_headers: list[tuple[bytes, bytes]]) -> bool:
    explicit_q: float | None = None
    wildcard_q: float | None = None
    for name, raw_value in scope_headers:
        if name.lower() != b"accept-encoding":
            continue
        decoded = raw_value.decode("latin-1")
        for part in decoded.split(","):
            tokens = [segment.strip() for segment in part.split(";") if segment.strip()]
            if not tokens:
                continue
            encoding = tokens[0].lower()
            q = _parse_qvalue(tokens[1:])
            if encoding == "gzip":
                explicit_q = q
            elif encoding == "*":
                wildcard_q = q
    if explicit_q is not None:
        return explicit_q > 0.0
    if wildcard_q is not None:
        return wildcard_q > 0.0
    return False


def _is_compressible_content_type(content_type: str | None) -> bool:
    if not content_type:
        return False
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type in _BYPASS_MEDIA_TYPES:
        return False
    return media_type == "application/json" or media_type.endswith("+json") or media_type.startswith("text/")


def _has_no_transform(cache_control: str | None) -> bool:
    if not cache_control:
        return False
    for directive in cache_control.split(","):
        token = directive.strip().split("=", 1)[0].strip().lower()
        if token == "no-transform":
            return True
    return False


def _append_vary_accept_encoding(headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    vary_tokens: list[str] = []
    seen_lower: set[str] = set()
    updated: list[tuple[bytes, bytes]] = []
    for name, value in headers:
        if name.lower() == b"vary":
            for token in value.decode("latin-1").split(","):
                cleaned = token.strip()
                if cleaned and cleaned.lower() not in seen_lower:
                    seen_lower.add(cleaned.lower())
                    vary_tokens.append(cleaned)
        else:
            updated.append((name, value))
    if "accept-encoding" not in seen_lower:
        vary_tokens.append("Accept-Encoding")
    updated.append((b"vary", ", ".join(vary_tokens).encode("latin-1")))
    return updated


def _extract_response_meta(headers: list[tuple[bytes, bytes]]) -> tuple[str | None, str | None, bool]:
    content_type: str | None = None
    cache_control: str | None = None
    has_encoding = False
    for name, value in headers:
        lower = name.lower()
        if lower == b"content-type":
            content_type = value.decode("latin-1")
        elif lower == b"cache-control":
            cache_control = value.decode("latin-1")
        elif lower == b"content-encoding":
            has_encoding = True
    return content_type, cache_control, has_encoding


def _replace_content_length_and_add_gzip(
    headers: list[tuple[bytes, bytes]],
    compressed_length: int,
) -> list[tuple[bytes, bytes]]:
    updated = [(name, value) for name, value in headers if name.lower() != b"content-length"]
    updated.append((b"content-encoding", b"gzip"))
    updated.append((b"content-length", str(compressed_length).encode("ascii")))
    return updated


class SelectiveGZipMiddleware:
    """
    Pure ASGI gzip compression middleware for JSON/text responses.
    Bypasses streaming routes (SSE, .torrent), already-encoded responses, and Cache-Control: no-transform.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        enabled: bool = True,
        minimum_size: int = 500,
        compresslevel: int = 5,
        offload_min_bytes: int = _GZIP_OFFLOAD_MIN_BYTES,
    ) -> None:
        self.app = app
        self.enabled = enabled
        self.minimum_size = minimum_size
        self.compresslevel = compresslevel
        self.offload_min_bytes = offload_min_bytes

    def _is_eligible_response(self, scope: Scope, message: Message) -> bool:
        if scope.get("method", "").upper() == "HEAD":
            return False
        status = int(message.get("status", 200))
        if status < 200 or status in (204, 304):
            return False
        headers: list[tuple[bytes, bytes]] = list(message.get("headers", []))
        content_type, cache_control, has_encoding = _extract_response_meta(headers)
        if has_encoding or _has_no_transform(cache_control):
            return False
        return _is_compressible_content_type(content_type)

    async def _compress_body(self, raw_body: bytes) -> bytes:
        if len(raw_body) >= self.offload_min_bytes:
            return await asyncio.to_thread(gzip.compress, raw_body, compresslevel=self.compresslevel)
        return gzip.compress(raw_body, compresslevel=self.compresslevel)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        client_accepts_gzip = _accepts_gzip(list(scope.get("headers", [])))
        buffering = False
        initial_message: Message | None = None
        body_chunks: list[bytes] = []

        async def send_wrapper(message: Message) -> None:
            nonlocal buffering, initial_message
            msg_type = message["type"]
            if msg_type == "http.response.start":
                if not self._is_eligible_response(scope, message):
                    await send(message)
                    return
                headers_with_vary = _append_vary_accept_encoding(list(message.get("headers", [])))
                updated_start = {**message, "headers": headers_with_vary}
                if not (self.enabled and client_accepts_gzip):
                    await send(updated_start)
                    return
                buffering = True
                initial_message = updated_start
                return

            if not buffering:
                await send(message)
                return

            if msg_type == "http.response.body":
                chunk = bytes(message.get("body", b""))
                if chunk:
                    body_chunks.append(chunk)
                if message.get("more_body", False):
                    return
                await self._flush_buffered(send, initial_message, b"".join(body_chunks))
                buffering = False
                return

            await send(message)

        await self.app(scope, receive, send_wrapper)

    async def _flush_buffered(self, send: Send, start_message: Message | None, raw_body: bytes) -> None:
        assert start_message is not None
        if len(raw_body) >= self.minimum_size:
            compressed = await self._compress_body(raw_body)
            headers = _replace_content_length_and_add_gzip(list(start_message.get("headers", [])), len(compressed))
            await send({**start_message, "headers": headers})
            await send({"type": "http.response.body", "body": compressed, "more_body": False})
            return
        await send(start_message)
        await send({"type": "http.response.body", "body": raw_body, "more_body": False})


class SecurityHeadersMiddleware:
    """
    Pure ASGI middleware that attaches baseline security headers to all HTTP responses
    without buffering StreamingResponse / SSE streams.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {name.lower() for name, _ in headers}
                for header_name, header_value in SECURITY_HEADERS:
                    if header_name not in existing:
                        headers.append((header_name, header_value))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_security_headers)


def build_cors_config(allowed_origins_raw: str, allow_credentials: bool = False) -> dict[str, Any]:
    """
    Build safe CORSMiddleware configuration from environment settings.
    Rejects combining wildcard '*' with allow_credentials=True.
    """
    origins = [origin.strip() for origin in allowed_origins_raw.split(",") if origin.strip()]
    has_wildcard = "*" in origins

    if has_wildcard and allow_credentials:
        raise ValueError("CORS_ALLOW_CREDENTIALS cannot be True when CORS_ALLOWED_ORIGINS contains '*'")

    effective_credentials = False if (not origins or has_wildcard) else allow_credentials

    return {
        "allow_origins": origins,
        "allow_credentials": effective_credentials,
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Authorization", "Content-Type", "Accept", "Cache-Control", "If-None-Match"],
        "expose_headers": ["ETag"],
    }
