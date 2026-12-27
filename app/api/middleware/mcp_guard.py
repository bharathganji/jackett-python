import ipaddress
import json
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Message, Receive, Scope, Send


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
