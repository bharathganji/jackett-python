import asyncio
import gzip
import ipaddress
import json
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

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
        "allow_methods": ["GET", "POST", "DELETE", "OPTIONS"],
        "allow_headers": [
            "Authorization",
            "Content-Type",
            "Accept",
            "Cache-Control",
            "If-None-Match",
            "Mcp-Session-Id",
            "MCP-Protocol-Version",
            "Last-Event-ID",
        ],
        "expose_headers": ["ETag", "Mcp-Session-Id"],
    }


def _is_mcp_path(path: str) -> bool:
    return path == "/mcp" or path.startswith("/mcp/")


def _get_header_value(headers: list[tuple[bytes, bytes]], target_name: bytes) -> str | None:
    for name, value in headers:
        if name.lower() == target_name:
            return value.decode("latin-1").strip()
    return None


async def _send_json_error(
    send: Send,
    status_code: int,
    detail: str,
    *,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps({"detail": detail}, separators=(",", ":")).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


def _extract_host_without_port(host_value: str) -> str:
    lowered = host_value.strip().lower()
    if not lowered:
        return ""
    if lowered.startswith("["):
        end_bracket = lowered.find("]")
        return lowered[: end_bracket + 1] if end_bracket != -1 else lowered
    return lowered.split(":", 1)[0]


def _host_matches_pattern(host_value: str, pattern: str) -> bool:
    cleaned_pattern = pattern.strip().lower()
    if not cleaned_pattern:
        return False
    if cleaned_pattern == "*":
        return bool(host_value.strip())
    lowered_host = host_value.strip().lower()
    if cleaned_pattern.endswith(":*"):
        expected_host = cleaned_pattern[:-2]
        return _extract_host_without_port(lowered_host) == expected_host
    if ":" in cleaned_pattern and not (cleaned_pattern.startswith("[") and cleaned_pattern.endswith("]")):
        return lowered_host == cleaned_pattern
    return lowered_host == cleaned_pattern or _extract_host_without_port(lowered_host) == cleaned_pattern


def _origin_matches_pattern(origin_value: str, pattern: str) -> bool:
    cleaned_pattern = pattern.strip().lower().rstrip("/")
    cleaned_origin = origin_value.strip().lower().rstrip("/")
    if not cleaned_pattern or not cleaned_origin:
        return False
    if cleaned_pattern == "*":
        return True
    if cleaned_pattern.endswith(":*"):
        prefix = cleaned_pattern[:-2]
        parsed_pat = urlsplit(prefix)
        parsed_org = urlsplit(cleaned_origin)
        if not parsed_pat.scheme or not parsed_pat.hostname:
            return False
        return (
            parsed_org.scheme == parsed_pat.scheme
            and parsed_org.hostname == parsed_pat.hostname
            and parsed_org.path == ""
            and parsed_org.query == ""
            and parsed_org.fragment == ""
        )
    return cleaned_origin == cleaned_pattern


def _parse_csv_list(raw: str) -> tuple[str, ...]:
    return tuple(entry.strip() for entry in raw.split(",") if entry.strip())


class McpHostOriginMiddleware:
    """
    Pure ASGI middleware validating Host and optional Origin headers on /mcp paths
    to protect against DNS rebinding and unauthorized cross-origin browser requests.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        allowed_hosts: str = "localhost,127.0.0.1,[::1]",
        allowed_origins: str = "http://localhost,http://localhost:*,http://127.0.0.1,http://127.0.0.1:*",
    ) -> None:
        self.app = app
        self._allowed_hosts = _parse_csv_list(allowed_hosts)
        self._allowed_origins = _parse_csv_list(allowed_origins)

    def _is_host_allowed(self, host_value: str | None) -> bool:
        if not host_value:
            return False
        return any(_host_matches_pattern(host_value, pat) for pat in self._allowed_hosts)

    def _is_origin_allowed(self, origin_value: str | None) -> bool:
        if not origin_value:
            return True
        return any(_origin_matches_pattern(origin_value, pat) for pat in self._allowed_origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        if not _is_mcp_path(path):
            await self.app(scope, receive, send)
            return

        headers = list(scope.get("headers", []))
        host_value = _get_header_value(headers, b"host")
        if not self._is_host_allowed(host_value):
            await _send_json_error(send, 403, "Forbidden: disallowed Host header")
            return

        origin_value = _get_header_value(headers, b"origin")
        if not self._is_origin_allowed(origin_value):
            await _send_json_error(send, 403, "Forbidden: disallowed Origin header")
            return

        if path == "/mcp":
            updated_scope = dict(scope)
            updated_scope["path"] = "/mcp/"
            if isinstance(scope.get("raw_path"), bytes) and scope["raw_path"] == b"/mcp":
                updated_scope["raw_path"] = b"/mcp/"
            await self.app(updated_scope, receive, send)
            return

        await self.app(scope, receive, send)


class _RequestBodyTooLargeError(Exception):
    """Internal sentinel raised when a streamed request body exceeds the configured byte limit."""


_IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


def _parse_trusted_proxy_networks(raw: str) -> tuple[_IPNetwork, ...]:
    networks: list[_IPNetwork] = []
    for token in _parse_csv_list(raw):
        try:
            networks.append(ipaddress.ip_network(token, strict=False))
        except ValueError:
            continue
    return tuple(networks)


def _ip_in_networks(ip_str: str, networks: tuple[_IPNetwork, ...]) -> bool:
    if not networks:
        return False
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return any(addr in net for net in networks)


def _extract_client_ip(scope: Scope, trusted_proxies: tuple[_IPNetwork, ...]) -> str:
    client = scope.get("client")
    peer_ip = str(client[0]).strip() if isinstance(client, (tuple, list)) and client else "unknown"
    if not trusted_proxies or not _ip_in_networks(peer_ip, trusted_proxies):
        return peer_ip

    xff = _get_header_value(list(scope.get("headers", [])), b"x-forwarded-for")
    if not xff:
        return peer_ip

    candidates = [part.strip() for part in xff.split(",") if part.strip()]
    for candidate in reversed(candidates):
        if not _ip_in_networks(candidate, trusted_proxies):
            return candidate
    return candidates[0] if candidates else peer_ip


class McpAbuseProtectionMiddleware:
    """
    Pure ASGI middleware scoped to /mcp enforcing:
    1. Streaming request body size cap (HTTP 413 for Content-Length and chunked bodies)
    2. Per-IP LRU-bounded token-bucket rate limiting (HTTP 429 with Retry-After)
    3. Per-IP LRU-bounded concurrency limiting (HTTP 503 with Retry-After)
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        rate_limit_rps: float = 2.0,
        rate_limit_burst: int = 10,
        max_concurrent_per_ip: int = 4,
        ip_tracker_max_entries: int = 4096,
        max_request_body_bytes: int = 65536,
        trusted_proxy_ips: str = "",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.app = app
        self._rps = rate_limit_rps
        self._burst = float(rate_limit_burst)
        self._max_concurrent = max_concurrent_per_ip
        self._max_ip_entries = ip_tracker_max_entries
        self._max_body_bytes = max_request_body_bytes
        self._trusted_proxies = _parse_trusted_proxy_networks(trusted_proxy_ips)
        self._clock = clock
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._inflight: OrderedDict[str, int] = OrderedDict()

    def _check_content_length(self, headers: list[tuple[bytes, bytes]]) -> bool:
        raw_cl = _get_header_value(headers, b"content-length")
        if raw_cl is None:
            return True
        try:
            declared = int(raw_cl)
        except ValueError:
            return True
        return declared <= self._max_body_bytes

    def _consume_rate_token(self, client_ip: str) -> int | None:
        """Consume one token for client_ip. Returns None if allowed, else Retry-After seconds."""
        now = self._clock()
        entry = self._buckets.get(client_ip)
        if entry is None:
            tokens = self._burst
        else:
            prev_tokens, prev_ts = entry
            elapsed = max(0.0, now - prev_ts)
            tokens = min(self._burst, prev_tokens + elapsed * self._rps)

        if tokens < 1.0:
            self._buckets[client_ip] = (tokens, now)
            self._buckets.move_to_end(client_ip)
            self._evict_overflow_buckets()
            return max(1, math.ceil((1.0 - tokens) / self._rps))

        self._buckets[client_ip] = (tokens - 1.0, now)
        self._buckets.move_to_end(client_ip)
        self._evict_overflow_buckets()
        return None

    def _evict_overflow_buckets(self) -> None:
        while len(self._buckets) > self._max_ip_entries:
            self._buckets.popitem(last=False)

    def _acquire_concurrency(self, client_ip: str) -> bool:
        current = self._inflight.get(client_ip, 0)
        if current >= self._max_concurrent:
            return False
        self._inflight[client_ip] = current + 1
        self._inflight.move_to_end(client_ip)
        while len(self._inflight) > self._max_ip_entries:
            self._inflight.popitem(last=False)
        return True

    def _release_concurrency(self, client_ip: str) -> None:
        current = self._inflight.get(client_ip, 0)
        if current <= 1:
            self._inflight.pop(client_ip, None)
        else:
            self._inflight[client_ip] = current - 1

    async def _forward_with_body_cap(self, scope: Scope, receive: Receive, send: Send) -> None:
        bytes_received = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal bytes_received
            message = await receive()
            if message["type"] == "http.request":
                bytes_received += len(bytes(message.get("body", b"")))
                if bytes_received > self._max_body_bytes:
                    raise _RequestBodyTooLargeError
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _RequestBodyTooLargeError:
            if not response_started:
                await _send_json_error(send, 413, "Request body too large")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _is_mcp_path(str(scope.get("path", ""))):
            await self.app(scope, receive, send)
            return

        if not self._check_content_length(list(scope.get("headers", []))):
            await _send_json_error(send, 413, "Request body too large")
            return

        client_ip = _extract_client_ip(scope, self._trusted_proxies)
        retry_after = self._consume_rate_token(client_ip)
        if retry_after is not None:
            await _send_json_error(
                send,
                429,
                "Rate limit exceeded for /mcp",
                extra_headers=[(b"retry-after", str(retry_after).encode("ascii"))],
            )
            return

        if not self._acquire_concurrency(client_ip):
            await _send_json_error(
                send,
                503,
                "Too many concurrent requests for /mcp",
                extra_headers=[(b"retry-after", b"1")],
            )
            return

        try:
            await self._forward_with_body_cap(scope, receive, send)
        finally:
            self._release_concurrency(client_ip)
