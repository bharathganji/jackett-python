"""Unit and integration tests for MCP CORS, Host/Origin DNS-rebinding, and ASGI abuse-protection middleware."""

import asyncio
from typing import Any

import httpx
import pytest
from starlette.types import Message, Receive, Scope, Send

from app.api.middleware import (
    McpAbuseProtectionMiddleware,
    McpHostOriginMiddleware,
    SelectiveGZipMiddleware,
    build_cors_config,
)
from tests.conftest import AsyncBarrier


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
