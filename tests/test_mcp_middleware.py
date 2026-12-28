"""Unit and integration tests for MCP CORS, Host/Origin DNS-rebinding, and ASGI abuse-protection middleware."""

import asyncio
from typing import Any

import httpx
import pytest
from starlette.types import Message, Receive, Scope, Send

from app.api import create_app
from app.api.middleware import (
    McpAbuseProtectionMiddleware,
    McpHostOriginMiddleware,
    SelectiveGZipMiddleware,
    build_cors_config,
    build_mcp_cors_config,
)
from app.api.middleware.mcp_guard_helpers import (
    extract_client_ip,
    extract_host_without_port,
    host_matches_pattern,
    ip_in_networks,
    origin_matches_pattern,
    parse_trusted_proxy_networks,
    parse_valid_ip,
)
from app.config import Settings
from app.services.resilience import CircuitBreaker
from tests.conftest import TEST_API_KEY, TEST_APP_AUTH_TOKEN, TEST_JACKETT_URL, AsyncBarrier


def test_build_cors_config_includes_mcp_streamable_http_headers_and_delete() -> None:
    cfg = build_cors_config("https://ui.example.com", allow_credentials=True)
    assert "DELETE" in cfg["allow_methods"]
    for header in ("Mcp-Session-Id", "MCP-Protocol-Version", "Last-Event-ID"):
        assert header in cfg["allow_headers"]
    assert "Mcp-Session-Id" in cfg["expose_headers"]
    assert cfg["allow_credentials"] is True

    with pytest.raises(ValueError, match="CORS_ALLOW_CREDENTIALS"):
        build_cors_config("*", allow_credentials=True)


async def _echo_ok_app(scope: Scope, receive: Receive, send: Send) -> None:
    body = b""
    while True:
        msg = await receive()
        if msg["type"] == "http.request":
            body += bytes(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
    resp = f"ok:{scope['path']}:{len(body)}".encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/plain"), (b"content-length", str(len(resp)).encode("ascii"))],
        }
    )
    await send({"type": "http.response.body", "body": resp, "more_body": False})


async def test_mcp_host_origin_middleware_dns_rebinding_checks() -> None:
    wrapped = McpHostOriginMiddleware(
        _echo_ok_app,
        allowed_hosts="localhost,127.0.0.1,[::1],mcp.example.com:443",
        allowed_origins="http://localhost:*,https://ui.example.com",
    )
    transport = httpx.ASGITransport(app=wrapped)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        # Allowed Host with missing Origin (non-browser MCP client) succeeds and normalizes /mcp -> /mcp/
        r_ok = await client.post("/mcp", headers={"Host": "localhost:9889"}, content=b"{}")
        assert r_ok.status_code == 200
        assert r_ok.text == "ok:/mcp/:2"

        # Allowed Host + allowed wildcard-port Origin succeeds
        r_org_ok = await client.post(
            "/mcp",
            headers={"Host": "127.0.0.1:9889", "Origin": "http://localhost:6274"},
            content=b"{}",
        )
        assert r_org_ok.status_code == 200

        # Allowed explicit host:port + exact Origin succeeds
        r_exact = await client.post(
            "/mcp",
            headers={"Host": "mcp.example.com:443", "Origin": "https://ui.example.com"},
            content=b"{}",
        )
        assert r_exact.status_code == 200

        # Disallowed Host returns 403
        r_bad_host = await client.post("/mcp", headers={"Host": "evil.rebind.example"}, content=b"{}")
        assert r_bad_host.status_code == 403

        # Disallowed Origin returns 403
        r_bad_origin = await client.post(
            "/mcp",
            headers={"Host": "localhost", "Origin": "https://evil.example"},
            content=b"{}",
        )
        assert r_bad_origin.status_code == 403

        # Non-/mcp paths are not blocked by MCP Host/Origin checks
        r_health = await client.get("/health", headers={"Host": "anything.example", "Origin": "https://evil.example"})
        assert r_health.status_code == 200


async def test_mcp_abuse_middleware_rate_limit_deterministic_clock_and_lru() -> None:
    now = 1000.0

    def fake_clock() -> float:
        return now

    wrapped = McpAbuseProtectionMiddleware(
        _echo_ok_app,
        rate_limit_rps=1.0,
        rate_limit_burst=2,
        max_concurrent_per_ip=4,
        ip_tracker_max_entries=2,
        max_request_body_bytes=1024,
        clock=fake_clock,
    )
    transport = httpx.ASGITransport(app=wrapped, client=("198.51.100.10", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        assert (await client.post("/mcp", content=b"1")).status_code == 200
        assert (await client.post("/mcp", content=b"2")).status_code == 200

        # 3rd request immediately exceeds burst=2 -> HTTP 429 with Retry-After
        r_429 = await client.post("/mcp", content=b"3")
        assert r_429.status_code == 429
        assert int(r_429.headers["retry-after"]) >= 1

        # Spoofing X-Forwarded-For without trusted proxy does NOT bypass rate limit
        r_spoof = await client.post("/mcp", headers={"X-Forwarded-For": "203.0.113.99"}, content=b"4")
        assert r_spoof.status_code == 429

        # Advancing deterministic monotonic clock refills 1 token
        now += 1.0
        assert (await client.post("/mcp", content=b"5")).status_code == 200


async def test_mcp_abuse_middleware_trusted_proxy_xff() -> None:
    wrapped = McpAbuseProtectionMiddleware(
        _echo_ok_app,
        rate_limit_rps=1.0,
        rate_limit_burst=1,
        trusted_proxy_ips="10.0.0.0/8",
        clock=lambda: 100.0,
    )
    transport = httpx.ASGITransport(app=wrapped, client=("10.1.2.3", 443))
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        assert (
            await client.post("/mcp", headers={"X-Forwarded-For": "203.0.113.1, 10.0.0.5"}, content=b"a")
        ).status_code == 200
        # Same client IP is rate limited
        assert (
            await client.post("/mcp", headers={"X-Forwarded-For": "203.0.113.1, 10.0.0.5"}, content=b"b")
        ).status_code == 429
        # Different client IP behind trusted proxy succeeds
        assert (
            await client.post("/mcp", headers={"X-Forwarded-For": "203.0.113.2, 10.0.0.5"}, content=b"c")
        ).status_code == 200


async def test_mcp_abuse_middleware_concurrency_limit() -> None:
    started = AsyncBarrier(2)
    release = asyncio.Event()

    async def slow_app(scope: Scope, receive: Receive, send: Send) -> None:
        await started.wait()
        await release.wait()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    wrapped = McpAbuseProtectionMiddleware(
        slow_app,
        rate_limit_rps=100.0,
        rate_limit_burst=100,
        max_concurrent_per_ip=1,
        clock=lambda: 100.0,
    )
    transport = httpx.ASGITransport(app=wrapped, client=("198.51.100.20", 1234))
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        first_task = asyncio.create_task(client.post("/mcp", content=b"a"))
        await started.wait()

        # While first request is in flight, second from same IP gets HTTP 503
        second_resp = await client.post("/mcp", content=b"b")
        assert second_resp.status_code == 503
        assert second_resp.headers["retry-after"] == "1"

        release.set()
        first_resp = await first_task
        assert first_resp.status_code == 200


async def test_mcp_abuse_middleware_body_size_cap_declared_and_chunked() -> None:
    wrapped = McpAbuseProtectionMiddleware(
        _echo_ok_app,
        rate_limit_rps=100.0,
        rate_limit_burst=100,
        max_request_body_bytes=16,
        clock=lambda: 100.0,
    )

    # 1. Declared Content-Length > 16 -> HTTP 413
    transport = httpx.ASGITransport(app=wrapped, client=("198.51.100.30", 1234))
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        r_declared = await client.post("/mcp", content=b"x" * 17)
        assert r_declared.status_code == 413

    # 2. Chunked body without Content-Length exceeding 16 bytes -> HTTP 413
    chunks = [
        {"type": "http.request", "body": b"0123456789", "more_body": True},
        {"type": "http.request", "body": b"abcdefg", "more_body": False},
    ]
    chunk_iter = iter(chunks)
    sent_messages: list[Message] = []

    async def fake_receive() -> Message:
        return next(chunk_iter)

    async def fake_send(message: Message) -> None:
        sent_messages.append(message)

    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [(b"transfer-encoding", b"chunked")],
        "client": ("198.51.100.31", 5555),
    }
    await wrapped(scope, fake_receive, fake_send)
    assert sent_messages[0]["type"] == "http.response.start"
    assert sent_messages[0]["status"] == 413


async def test_selective_gzip_bypasses_sse_on_mcp() -> None:
    chunks_sent: list[dict[str, Any]] = []

    async def sse_app(scope: Scope, receive: Receive, send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        await send({"type": "http.response.body", "body": b"data: hello\n\n", "more_body": False})

    wrapped = SelectiveGZipMiddleware(sse_app, enabled=True, minimum_size=1)

    async def dummy_receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def capture_send(msg: Message) -> None:
        chunks_sent.append(dict(msg))

    scope: Scope = {
        "type": "http",
        "method": "GET",
        "path": "/mcp",
        "headers": [(b"accept-encoding", b"gzip")],
    }
    await wrapped(scope, dummy_receive, capture_send)
    start_headers = dict(chunks_sent[0]["headers"])
    assert b"content-encoding" not in start_headers
    assert chunks_sent[1]["body"] == b"data: hello\n\n"


async def test_mcp_abuse_middleware_multi_tuple_xff_malformed_ips_and_cf_connecting_ip() -> None:
    wrapped = McpAbuseProtectionMiddleware(
        _echo_ok_app,
        rate_limit_rps=1.0,
        rate_limit_burst=1,
        trusted_proxy_ips="10.0.0.0/8",
        clock=lambda: 100.0,
    )

    async def send_raw(headers: list[tuple[bytes, bytes]]) -> int:
        sent: list[Message] = []

        async def recv() -> Message:
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def capture(msg: Message) -> None:
            sent.append(msg)

        scope: Scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": headers,
            "client": ("10.1.2.3", 443),
        }
        await wrapped(scope, recv, capture)
        return int(sent[0]["status"])

    # Two X-Forwarded-For tuples: spoofed leading tuple + proxy-appended real IP
    assert await send_raw([(b"x-forwarded-for", b"198.51.100.99"), (b"x-forwarded-for", b"203.0.113.5")]) == 200
    assert await send_raw([(b"x-forwarded-for", b"198.51.100.88"), (b"x-forwarded-for", b"203.0.113.5")]) == 429
    assert "203.0.113.5" in wrapped._buckets
    assert "198.51.100.99" not in wrapped._buckets

    # Malformed X-Forwarded-For tokens are ignored and never stored as bucket keys
    assert await send_raw([(b"x-forwarded-for", b"not-an-ip, 203.0.113.6, bad-token")]) == 200
    assert "not-an-ip" not in wrapped._buckets
    assert "bad-token" not in wrapped._buckets
    assert "203.0.113.6" in wrapped._buckets

    # Single-valued valid CF-Connecting-IP works when peer is in trusted_proxies
    assert await send_raw([(b"cf-connecting-ip", b"203.0.113.7")]) == 200
    assert await send_raw([(b"cf-connecting-ip", b"203.0.113.7")]) == 429
    assert "203.0.113.7" in wrapped._buckets


async def test_mcp_host_origin_rejects_duplicate_host_and_origin_headers() -> None:
    wrapped = McpHostOriginMiddleware(
        _echo_ok_app,
        allowed_hosts="localhost",
        allowed_origins="http://localhost:*",
    )

    async def send_headers(headers: list[tuple[bytes, bytes]]) -> int:
        sent: list[Message] = []

        async def recv() -> Message:
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def capture(msg: Message) -> None:
            sent.append(msg)

        scope: Scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": headers,
            "client": ("127.0.0.1", 1234),
        }
        await wrapped(scope, recv, capture)
        return int(sent[0]["status"])

    # Duplicate Host headers -> 403
    assert await send_headers([(b"host", b"localhost"), (b"host", b"evil.example")]) == 403
    # Duplicate Origin headers -> 403
    assert (
        await send_headers(
            [
                (b"host", b"localhost"),
                (b"origin", b"http://localhost:6274"),
                (b"origin", b"https://evil.example"),
            ]
        )
        == 403
    )


async def test_mcp_abuse_middleware_rejects_conflicting_content_length() -> None:
    wrapped = McpAbuseProtectionMiddleware(_echo_ok_app, max_request_body_bytes=1024, clock=lambda: 100.0)
    sent: list[Message] = []

    async def recv() -> Message:
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def capture(msg: Message) -> None:
        sent.append(msg)

    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [(b"content-length", b"2"), (b"content-length", b"10")],
        "client": ("198.51.100.40", 1234),
    }
    await wrapped(scope, recv, capture)
    assert sent[0]["status"] == 400


async def test_create_app_chunked_oversized_post_returns_413_and_normal_mcp_requests_succeed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        APP_AUTH_TOKEN=TEST_APP_AUTH_TOKEN,
        MCP_MAX_REQUEST_BODY_BYTES=64,
    )
    app = create_app(settings=settings, circuit_breaker_instance=CircuitBreaker(settings=settings))

    async with app.router.lifespan_context(app):
        # 1. Chunked POST /mcp exceeding 64 bytes returns HTTP 413 JSON directly with zero tracebacks
        chunks = [
            {"type": "http.request", "body": b'{"jsonrpc":"2.0","method":"initialize",', "more_body": True},
            {"type": "http.request", "body": b'"params":{"padding":"' + b"a" * 80 + b'"}}', "more_body": False},
        ]
        chunk_iter = iter(chunks)
        sent: list[Message] = []

        async def chunked_receive() -> Message:
            return next(chunk_iter)

        async def capture_send(msg: Message) -> None:
            sent.append(msg)

        scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/mcp",
            "raw_path": b"/mcp",
            "query_string": b"",
            "headers": [
                (b"host", b"localhost:9889"),
                (b"content-type", b"application/json"),
                (b"accept", b"application/json, text/event-stream"),
                (b"transfer-encoding", b"chunked"),
            ],
            "client": ("127.0.0.1", 5555),
        }
        caplog.clear()
        with caplog.at_level("ERROR"):
            await app(scope, chunked_receive, capture_send)

        assert sent[0]["status"] == 413
        assert b'{"detail":"Request body too large"}' in sent[1]["body"]
        assert not caplog.records

        # 2. Normal POST /mcp JSON-RPC and GET /mcp SSE passthrough work against create_app()
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 5556))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost:9889") as client:
            ok_resp = await client.post(
                "/mcp",
                headers={
                    "Host": "localhost:9889",
                    "Accept": "application/json, text/event-stream",
                    "Content-Type": "application/json",
                },
                content=b'{"jsonrpc":"2.0","id":1,"method":"ping"}',
            )
            assert ok_resp.status_code == 200
            assert ok_resp.json()["result"] == {}

            # GET /mcp passes through without body pre-buffering (stateless mode returns 405 Method Not Allowed)
            get_resp = await client.get(
                "/mcp",
                headers={"Host": "localhost:9889", "Accept": "text/event-stream"},
            )
            assert get_resp.status_code in (200, 405)


async def test_path_scoped_mcp_cors_allows_mcp_origins_without_weakening_rest_cors() -> None:
    cfg = build_mcp_cors_config("http://localhost,http://localhost:*,http://127.0.0.1:*,http://[::1]:*")
    assert cfg["allow_credentials"] is False
    assert cfg["allow_origin_regex"] is not None

    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        APP_AUTH_TOKEN=TEST_APP_AUTH_TOKEN,
        CORS_ALLOWED_ORIGINS="",
    )
    app = create_app(settings=settings, circuit_breaker_instance=CircuitBreaker(settings=settings))

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 5557))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost:9889") as client:
            # 1. Default MCP_ALLOWED_ORIGINS allows MCP Inspector preflight on /mcp
            mcp_preflight = await client.options(
                "/mcp",
                headers={
                    "Host": "localhost:9889",
                    "Origin": "http://localhost:6274",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type,mcp-protocol-version",
                },
            )
            assert mcp_preflight.status_code == 200
            assert mcp_preflight.headers.get("access-control-allow-origin") == "http://localhost:6274"
            assert "mcp-protocol-version" in mcp_preflight.headers.get("access-control-allow-headers", "").lower()

            # 2. Disallowed origin on /mcp still returns HTTP 403
            mcp_denied = await client.options(
                "/mcp",
                headers={
                    "Host": "localhost:9889",
                    "Origin": "https://evil.example",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert mcp_denied.status_code == 403

            # 3. REST route /health still rejects cross-origin preflight when CORS_ALLOWED_ORIGINS is empty
            rest_preflight = await client.options(
                "/health",
                headers={
                    "Host": "localhost:9889",
                    "Origin": "http://localhost:6274",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert rest_preflight.status_code == 400
            assert "access-control-allow-origin" not in rest_preflight.headers


def test_mcp_guard_helpers_host_and_origin_edge_cases() -> None:
    assert extract_host_without_port("") == ""
    assert extract_host_without_port("[::1]:8000") == "[::1]"
    assert extract_host_without_port("[::1") == "[::1"

    assert host_matches_pattern("example.com", "   ") is False
    assert host_matches_pattern("example.com", "*") is True
    assert host_matches_pattern("   ", "*") is False
    assert host_matches_pattern("localhost:8000", "localhost:*") is True
    assert host_matches_pattern("other:8000", "localhost:*") is False

    assert origin_matches_pattern("", "http://localhost") is False
    assert origin_matches_pattern("http://localhost", "") is False
    assert origin_matches_pattern("https://any.example", "*") is True
    assert origin_matches_pattern("https://a.example", "not-a-url:*") is False


def test_mcp_guard_helpers_ip_and_proxy_edge_cases() -> None:
    networks = parse_trusted_proxy_networks("10.0.0.0/8,not-a-cidr,127.0.0.1/32")
    assert len(networks) == 2

    assert ip_in_networks("127.0.0.1", ()) is False
    assert ip_in_networks("not-an-ip", networks) is False

    # All XFF hops are trusted proxies and no CF-Connecting-IP -> fall back to valid XFF IP
    all_trusted_scope: Scope = {
        "type": "http",
        "client": ("127.0.0.1", 1234),
        "headers": [(b"x-forwarded-for", b"10.0.0.2, 10.0.0.1")],
    }
    assert extract_client_ip(all_trusted_scope, networks) == "10.0.0.2"

    # Duplicate CF-Connecting-IP headers are ignored and malformed XFF falls back to peer_ip
    dup_cf_scope: Scope = {
        "type": "http",
        "client": ("127.0.0.1", 1234),
        "headers": [
            (b"x-forwarded-for", b"not-an-ip"),
            (b"cf-connecting-ip", b"198.51.100.1"),
            (b"cf-connecting-ip", b"198.51.100.2"),
        ],
    }
    assert extract_client_ip(dup_cf_scope, networks) == "127.0.0.1"


@pytest.mark.parametrize(
    ("host_value", "pattern"),
    [
        ("localhost:evil.com", "localhost"),
        ("localhost:evil.com", "localhost:*"),
        ("[::1]evil.com", "[::1]"),
        ("[::1]evil.com", "[::1]:*"),
        ("localhost:0", "localhost:*"),
        ("localhost:70000", "localhost:*"),
        ("localhost:", "localhost:*"),
        ("evil@localhost:8000", "localhost:*"),
        ("localhost 8000", "localhost:*"),
        ("[::1]:0", "[::1]:*"),
        ("[::1]:70000", "[::1]:*"),
        ("[]", "*"),
        ("bad]host", "*"),
        ("localhost:8000:9000", "localhost:*"),
    ],
)
def test_host_matches_pattern_rejects_malformed_ports_and_userinfo(host_value: str, pattern: str) -> None:
    assert host_matches_pattern(host_value, pattern) is False


@pytest.mark.parametrize(
    ("origin_value", "pattern"),
    [
        ("http://evil@localhost:6274", "http://localhost:*"),
        ("http://@localhost:6274", "http://localhost:*"),
        ("http://localhost:notaport", "http://localhost:*"),
        ("http://localhost:", "http://localhost:*"),
        ("http://localhost:0", "http://localhost:*"),
        ("http://localhost:70000", "http://localhost:*"),
        ("http://[::1]evil:6274", "http://[::1]:*"),
    ],
)
def test_origin_matches_pattern_rejects_userinfo_and_invalid_ports(origin_value: str, pattern: str) -> None:
    assert origin_matches_pattern(origin_value, pattern) is False


def test_host_and_origin_matches_pattern_accepts_valid_inputs() -> None:
    assert host_matches_pattern("localhost", "localhost") is True
    assert host_matches_pattern("localhost:9889", "localhost") is True
    assert host_matches_pattern("127.0.0.1:9889", "127.0.0.1") is True
    assert host_matches_pattern("[::1]", "[::1]") is True
    assert host_matches_pattern("[::1]:8000", "[::1]") is True
    assert host_matches_pattern("mcp.example.com:443", "mcp.example.com:443") is True
    assert host_matches_pattern("mcp.example.com:8443", "mcp.example.com:443") is False
    assert origin_matches_pattern("http://localhost:6274", "http://localhost:*") is True
    assert origin_matches_pattern("http://localhost", "http://localhost:*") is True
    assert origin_matches_pattern("http://[::1]:6274", "http://[::1]:*") is True


async def test_mcp_abuse_middleware_fails_closed_when_inflight_table_is_full() -> None:
    ip1_started = AsyncBarrier(2)
    ip2_started = AsyncBarrier(2)
    ip1_second_started = AsyncBarrier(2)
    release = asyncio.Event()

    async def slow_app(scope: Scope, receive: Receive, send: Send) -> None:
        path = str(scope.get("path", ""))
        if path == "/mcp/ip1-first":
            await ip1_started.wait()
        elif path == "/mcp/ip2":
            await ip2_started.wait()
        elif path == "/mcp/ip1-second":
            await ip1_second_started.wait()
        await release.wait()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    wrapped = McpAbuseProtectionMiddleware(
        slow_app,
        rate_limit_rps=100.0,
        rate_limit_burst=100,
        max_concurrent_per_ip=2,
        ip_tracker_max_entries=2,
        clock=lambda: 100.0,
    )

    async def make_request(ip: str, path: str) -> httpx.Response:
        transport = httpx.ASGITransport(app=wrapped, client=(ip, 1234))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            return await client.post(path, content=b"x")

    task_ip1 = asyncio.create_task(make_request("198.51.100.1", "/mcp/ip1-first"))
    await ip1_started.wait()
    task_ip2 = asyncio.create_task(make_request("198.51.100.2", "/mcp/ip2"))
    await ip2_started.wait()

    # Table is full (2/2): untracked IP3 must fail closed with HTTP 503 + Retry-After: 1
    resp_ip3 = await make_request("198.51.100.3", "/mcp/ip3")
    assert resp_ip3.status_code == 503
    assert resp_ip3.headers["retry-after"] == "1"
    # Active tracked IP counts must remain intact (not evicted)
    assert wrapped._inflight["198.51.100.1"] == 1
    assert wrapped._inflight["198.51.100.2"] == 1

    # Already-tracked IP1 with current < max_concurrent_per_ip (1 < 2) must still succeed
    task_ip1_second = asyncio.create_task(make_request("198.51.100.1", "/mcp/ip1-second"))
    await ip1_second_started.wait()
    assert wrapped._inflight["198.51.100.1"] == 2

    # 3rd concurrent request from IP1 exceeds max_concurrent_per_ip=2 -> 503
    resp_ip1_third = await make_request("198.51.100.1", "/mcp/ip1-third")
    assert resp_ip1_third.status_code == 503

    release.set()
    assert (await task_ip1).status_code == 200
    assert (await task_ip2).status_code == 200
    assert (await task_ip1_second).status_code == 200
    assert not wrapped._inflight


def test_mcp_guard_helpers_unwrap_ipv4_mapped_ipv6_addresses() -> None:
    assert parse_valid_ip("::ffff:127.0.0.1") == "127.0.0.1"
    assert parse_valid_ip("::ffff:203.0.113.42") == "203.0.113.42"
    assert parse_valid_ip("2001:db8::1") == "2001:db8::1"
    assert parse_valid_ip("not-an-ip") is None

    v4_networks = parse_trusted_proxy_networks("127.0.0.1/32,10.0.0.0/8")
    mapped_v6_networks = parse_trusted_proxy_networks("::ffff:127.0.0.1/128")
    assert ip_in_networks("::ffff:127.0.0.1", v4_networks) is True
    assert ip_in_networks("::ffff:10.1.2.3", v4_networks) is True
    assert ip_in_networks("::ffff:127.0.0.1", mapped_v6_networks) is True
    assert ip_in_networks("::ffff:198.51.100.1", v4_networks) is False

    # Dual-stack proxy peer matches IPv4 CIDR and unwraps ::ffff: XFF hops
    scope_xff: Scope = {
        "type": "http",
        "client": ("::ffff:127.0.0.1", 54321),
        "headers": [(b"x-forwarded-for", b"::ffff:203.0.113.10, ::ffff:10.0.0.5")],
    }
    assert extract_client_ip(scope_xff, v4_networks) == "203.0.113.10"

    # Untrusted dual-stack peer is normalized to canonical IPv4 so IPv4 and dual-stack share one key
    untrusted_dual_stack: Scope = {"type": "http", "client": ("::ffff:198.51.100.77", 1234), "headers": []}
    assert extract_client_ip(untrusted_dual_stack, v4_networks) == "198.51.100.77"

    # Missing/empty client preserves "unknown" and malformed peer fails closed
    assert extract_client_ip({"type": "http", "headers": []}, v4_networks) == "unknown"
    assert extract_client_ip({"type": "http", "client": ("", 0), "headers": []}, v4_networks) == "unknown"
    malformed_scope: Scope = {
        "type": "http",
        "client": ("not-an-ip", 0),
        "headers": [(b"x-forwarded-for", b"203.0.113.99")],
    }
    assert extract_client_ip(malformed_scope, v4_networks) == "not-an-ip"


async def test_mcp_abuse_middleware_dual_stack_ipv4_mapped_proxy_isolates_clients() -> None:
    wrapped = McpAbuseProtectionMiddleware(
        _echo_ok_app,
        rate_limit_rps=1.0,
        rate_limit_burst=1,
        trusted_proxy_ips="127.0.0.1/32",
        clock=lambda: 100.0,
    )
    dual_stack_transport = httpx.ASGITransport(app=wrapped, client=("::ffff:127.0.0.1", 443))
    async with httpx.AsyncClient(transport=dual_stack_transport, base_url="http://localhost") as client:
        assert (
            await client.post("/mcp", headers={"X-Forwarded-For": "::ffff:203.0.113.10"}, content=b"a")
        ).status_code == 200
        # Same client via native IPv4 XFF shares the canonical bucket -> 429
        assert (await client.post("/mcp", headers={"X-Forwarded-For": "203.0.113.10"}, content=b"b")).status_code == 429
        # Distinct client behind dual-stack proxy gets its own bucket -> 200
        assert (await client.post("/mcp", headers={"X-Forwarded-For": "203.0.113.11"}, content=b"c")).status_code == 200
        assert "203.0.113.10" in wrapped._buckets
        assert "203.0.113.11" in wrapped._buckets
        assert "::ffff:127.0.0.1" not in wrapped._buckets
