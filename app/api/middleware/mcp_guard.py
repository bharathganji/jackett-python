"""Pure ASGI Host/Origin DNS-rebinding and abuse-protection middlewares for /mcp."""

import math
import time
from collections import OrderedDict
from collections.abc import Callable

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.middleware.mcp_guard_helpers import (
    extract_client_ip,
    get_header_values,
    host_matches_pattern,
    is_mcp_path,
    origin_matches_pattern,
    parse_csv_list,
    parse_trusted_proxy_networks,
    send_json_error,
)

_BODYLESS_METHODS: frozenset[str] = frozenset({"GET", "HEAD", "OPTIONS"})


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
        self._allowed_hosts = parse_csv_list(allowed_hosts)
        self._allowed_origins = parse_csv_list(allowed_origins)

    def _is_host_allowed(self, host_value: str | None) -> bool:
        if not host_value:
            return False
        return any(host_matches_pattern(host_value, pat) for pat in self._allowed_hosts)

    def _is_origin_allowed(self, origin_value: str | None) -> bool:
        if not origin_value:
            return True
        return any(origin_matches_pattern(origin_value, pat) for pat in self._allowed_origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        if not is_mcp_path(path):
            await self.app(scope, receive, send)
            return

        headers = list(scope.get("headers", []))
        host_values = get_header_values(headers, b"host")
        if len(host_values) != 1 or not self._is_host_allowed(host_values[0]):
            await send_json_error(send, 403, "Forbidden: disallowed Host header")
            return

        origin_values = get_header_values(headers, b"origin")
        if len(origin_values) > 1 or (len(origin_values) == 1 and not self._is_origin_allowed(origin_values[0])):
            await send_json_error(send, 403, "Forbidden: disallowed Origin header")
            return

        if path == "/mcp":
            updated_scope = dict(scope)
            updated_scope["path"] = "/mcp/"
            if isinstance(scope.get("raw_path"), bytes) and scope["raw_path"] == b"/mcp":
                updated_scope["raw_path"] = b"/mcp/"
            await self.app(updated_scope, receive, send)
            return

        await self.app(scope, receive, send)


class McpAbuseProtectionMiddleware:
    """
    Pure ASGI middleware scoped to /mcp enforcing:
    1. Bounded request body pre-buffering (HTTP 400 on conflicting Content-Length, HTTP 413 on oversized bodies)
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
        self._trusted_proxies = parse_trusted_proxy_networks(trusted_proxy_ips)
        self._clock = clock
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._inflight: OrderedDict[str, int] = OrderedDict()

    def _check_content_length(self, headers: list[tuple[bytes, bytes]]) -> tuple[int, str] | None:
        raw_values = get_header_values(headers, b"content-length")
        if not raw_values:
            return None
        parsed_lengths: list[int] = []
        for raw_val in raw_values:
            for token in raw_val.split(","):
                stripped = token.strip()
                if not stripped:
                    return 400, "Invalid Content-Length header"
                try:
                    length = int(stripped)
                except ValueError:
                    return 400, "Invalid Content-Length header"
                if length < 0:
                    return 400, "Invalid Content-Length header"
                parsed_lengths.append(length)
        if len(set(parsed_lengths)) > 1:
            return 400, "Conflicting Content-Length headers"
        if parsed_lengths[0] > self._max_body_bytes:
            return 413, "Request body too large"
        return None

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
        current = self._inflight.get(client_ip)
        if current is None:
            if len(self._inflight) >= self._max_ip_entries:
                return False
            self._inflight[client_ip] = 1
            return True
        if current >= self._max_concurrent:
            return False
        self._inflight[client_ip] = current + 1
        self._inflight.move_to_end(client_ip)
        return True

    def _release_concurrency(self, client_ip: str) -> None:
        current = self._inflight.get(client_ip, 0)
        if current <= 1:
            self._inflight.pop(client_ip, None)
        else:
            self._inflight[client_ip] = current - 1

    async def _buffer_request_body(self, receive: Receive) -> tuple[bytes | None, bool]:
        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            message = await receive()
            msg_type = message["type"]
            if msg_type == "http.disconnect":
                return None, True
            if msg_type != "http.request":
                continue
            chunk = bytes(message.get("body", b""))
            total_bytes += len(chunk)
            if total_bytes > self._max_body_bytes:
                return None, False
            if chunk:
                chunks.append(chunk)
            if not message.get("more_body", False):
                return b"".join(chunks), False

    async def _forward_with_body_cap(self, scope: Scope, receive: Receive, send: Send) -> None:
        method = str(scope.get("method", "GET")).upper()
        if method in _BODYLESS_METHODS:
            await self.app(scope, receive, send)
            return

        buffered_body, disconnected = await self._buffer_request_body(receive)
        if disconnected:
            return
        if buffered_body is None:
            await send_json_error(send, 413, "Request body too large")
            return

        body_replayed = False

        async def replay_receive() -> Message:
            nonlocal body_replayed
            if not body_replayed:
                body_replayed = True
                return {"type": "http.request", "body": buffered_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not is_mcp_path(str(scope.get("path", ""))):
            await self.app(scope, receive, send)
            return

        cl_error = self._check_content_length(list(scope.get("headers", [])))
        if cl_error is not None:
            status_code, detail = cl_error
            await send_json_error(send, status_code, detail)
            return

        client_ip = extract_client_ip(scope, self._trusted_proxies)
        retry_after = self._consume_rate_token(client_ip)
        if retry_after is not None:
            await send_json_error(
                send,
                429,
                "Rate limit exceeded for /mcp",
                extra_headers=[(b"retry-after", str(retry_after).encode("ascii"))],
            )
            return

        if not self._acquire_concurrency(client_ip):
            await send_json_error(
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
