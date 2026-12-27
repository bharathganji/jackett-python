import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from app.config import Settings
from app.services.download_clients.http import close_download_http_client, init_download_http_client
from app.services.http_client import (
    close_http_client,
    init_http_client,
    install_pool_orphan_guard,
)
from app.services.jackett_client.pool import _is_retryable_exception
from app.services.jackett_client.retry import _run_indexer_fetch_with_retries
from app.services.jackett_client.stream import _classify_stream_error, stream_jackett_results_for_indexer
from app.services.resilience import CircuitBreaker


@pytest.mark.asyncio
async def test_orphan_guard_prevents_connecting_connection_leak_on_cancellation() -> None:
    """
    Reproduces the httpcore 1.0.x zombie CONNECTING connection leak when tasks are cancelled
    while expired keepalive connections are being closed, and verifies install_pool_orphan_guard
    prevents permanent PoolTimeout exhaustion across repeated cancellations.
    """

    async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.read(4096)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok")
            await writer.drain()
            await asyncio.sleep(1.0)
        except Exception:  # noqa: BLE001
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(_handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    url = f"http://127.0.0.1:{port}/test"

    try:
        limits = httpx.Limits(max_connections=3, max_keepalive_connections=2, keepalive_expiry=0.01)
        async with install_pool_orphan_guard(httpx.AsyncClient(limits=limits)) as client:
            pool: Any = getattr(getattr(client, "_transport", None), "_pool", None)
            assert pool is not None

            for _ in range(6):
                # Populate idle keepalive connections and let them expire so closing_connections is non-empty.
                await asyncio.gather(client.get(url), client.get(url))
                await asyncio.sleep(0.03)

                # Cancel a burst of requests immediately on the next tick (during _close_connections).
                tasks = [asyncio.create_task(client.get(url)) for _ in range(3)]
                await asyncio.sleep(0)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

                leaked = [c for c in pool._connections if c.info() == "CONNECTING"]
                assert leaked == [], f"Expected zero leaked CONNECTING connections, found: {leaked!r}"

            # Pool must remain completely healthy with all 3 connection slots usable (no PoolTimeout).
            responses = await asyncio.gather(*[client.get(url, timeout=1.0) for _ in range(3)])
            assert [resp.status_code for resp in responses] == [200, 200, 200]
    finally:
        server.close()


@pytest.mark.asyncio
async def test_init_http_client_enforces_pool_headroom_and_installs_guard() -> None:
    await close_http_client()
    try:
        # Misconfigured HTTP_MAX_CONNECTIONS smaller than MAX_CONCURRENT_INDEXERS
        low_pool_settings = Settings(
            MAX_CONCURRENT_INDEXERS=25,
            HTTP_MAX_CONNECTIONS=10,
            HTTP_MAX_KEEPALIVE_CONNECTIONS=5,
        )
        client = init_http_client(settings=low_pool_settings)
        pool: Any = getattr(getattr(client, "_transport", None), "_pool", None)
        assert pool is not None
        assert pool._max_connections == 30  # 25 + 5 headroom
        assert getattr(pool._assign_requests_to_connections, "_orphan_guard_installed", False) is True
    finally:
        await close_http_client()

    try:
        # Default settings where HTTP_MAX_CONNECTIONS (100) already exceeds MAX_CONCURRENT_INDEXERS + 5 (30)
        default_settings = Settings(
            MAX_CONCURRENT_INDEXERS=25,
            HTTP_MAX_CONNECTIONS=100,
            HTTP_MAX_KEEPALIVE_CONNECTIONS=30,
        )
        client = init_http_client(settings=default_settings)
        pool = getattr(getattr(client, "_transport", None), "_pool", None)
        assert pool is not None
        assert pool._max_connections == 100
        assert getattr(pool._assign_requests_to_connections, "_orphan_guard_installed", False) is True
    finally:
        await close_http_client()


@pytest.mark.asyncio
async def test_download_pooled_client_installs_orphan_guard() -> None:
    await close_download_http_client()
    try:
        client = init_download_http_client("qbittorrent")
        pool: Any = getattr(getattr(client, "_transport", None), "_pool", None)
        assert pool is not None
        assert getattr(pool._assign_requests_to_connections, "_orphan_guard_installed", False) is True
    finally:
        await close_download_http_client()


def test_pool_timeout_is_not_retryable_while_other_timeouts_remain_retryable() -> None:
    assert _is_retryable_exception(httpx.PoolTimeout("pool exhausted")) is False
    assert _is_retryable_exception(httpx.ReadTimeout("read timeout")) is True
    assert _is_retryable_exception(httpx.ConnectTimeout("connect timeout")) is True


@pytest.mark.asyncio
async def test_run_indexer_fetch_fails_fast_on_pool_timeout_without_retry_storm() -> None:
    attempts = 0

    async def _always_pool_timeout(
        _client: httpx.AsyncClient,
        _timeout: float,
        _budget: Any,
    ) -> list[dict[str, Any]]:
        nonlocal attempts
        attempts += 1
        raise httpx.PoolTimeout("pool saturated")

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    with pytest.raises(httpx.PoolTimeout):
        await _run_indexer_fetch_with_retries(
            mock_client,
            "knaben",
            _always_pool_timeout,
            mode_label="",
            max_retries=2,
            base_delay=0.0,
            request_timeout=30.0,
            total_timeout=60.0,
            search_deadline=time.monotonic() + 120.0,
        )

    assert attempts == 1


@pytest.mark.asyncio
async def test_pool_timeout_does_not_trip_circuit_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    should_record, msg = _classify_stream_error(
        httpx.PoolTimeout("pool exhausted"),
        "knaben",
        api_key="secret",
        base_url="http://localhost:9117",
    )
    assert should_record is False
    assert "pool" in msg.lower()

    cb = CircuitBreaker(settings=Settings(CIRCUIT_BREAKER_FAILURE_THRESHOLD=1))
    result_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    settings = Settings(JACKETT_API_URL="http://localhost:9117", API_KEY="secret")

    async def _raise_pool_timeout(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise httpx.PoolTimeout("pool exhausted")

    monkeypatch.setattr("app.services.jackett_client.stream._fetch_results_from_jackett", _raise_pool_timeout)

    await stream_jackett_results_for_indexer(
        "knaben",
        "Magical Explorer dual",
        result_queue,
        "cookie-val",
        circuit_breaker=cb,
        settings=settings,
    )

    assert cb.get_state("knaben") == "closed"
    assert cb.get_status("knaben")["consecutive_failures"] == 0
    event = await result_queue.get()
    assert event["type"] == "indexer_error"
    assert "pool" in event["data"]["error"].lower()


@pytest.mark.asyncio
async def test_indexer_probe_pool_timeout_exempt_from_circuit_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from app.api import create_app
    from app.api import routes as routes_mod
    from app.services.jackett_client.probe import IndexerProbeResult, test_jackett_indexer

    settings = Settings(
        JACKETT_API_URL="http://localhost:9117",
        API_KEY="secret-api-key",
        APP_AUTH_TOKEN="test-auth-token",
        CIRCUIT_BREAKER_FAILURE_THRESHOLD=2,
        CIRCUIT_BREAKER_COOLDOWN_SECONDS=60.0,
    )

    class _PoolTimeoutTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.PoolTimeout("connection pool exhausted for secret-api-key")

    async with httpx.AsyncClient(transport=_PoolTimeoutTransport()) as pool_client:
        probe_res = await test_jackett_indexer("knaben", "cookie-val", client=pool_client, settings=settings)

    assert isinstance(probe_res, IndexerProbeResult)
    ok, latency_ms, err = probe_res
    assert ok is False
    assert latency_ms >= 0
    assert err is not None
    assert "pool" in err.lower()
    assert "secret-api-key" not in err
    assert probe_res.should_record_circuit_failure is False

    # Verify POST /indexers/{indexer_id}/test leaves closed AND half_open circuits untouched on PoolTimeout,
    # while ReadTimeout still records a failure.
    from app.config import reset_settings_cache

    monkeypatch.setenv("APP_AUTH_TOKEN", "test-auth-token")
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "60.0")
    reset_settings_cache()

    cb = CircuitBreaker(settings=settings)
    test_app = create_app()

    async def _mock_auth_and_indexers(*_a: Any, **_kw: Any) -> tuple[str, set[str]]:
        return "cookie-val", {"knaben", "other"}

    monkeypatch.setattr(routes_mod, "ensure_jackett_auth_and_indexers", _mock_auth_and_indexers)

    async def _mock_pool_timeout(*_a: Any, **_kw: Any) -> IndexerProbeResult:
        return IndexerProbeResult(
            False,
            5,
            "Local HTTP connection pool exhausted while testing upstream indexer",
            should_record_circuit_failure=False,
        )

    async def _mock_read_timeout(*_a: Any, **_kw: Any) -> IndexerProbeResult:
        return IndexerProbeResult(
            False,
            12,
            "Timeout testing upstream indexer",
            should_record_circuit_failure=True,
        )

    auth_headers = {"Authorization": "Bearer test-auth-token"}
    with TestClient(test_app) as client:
        test_app.state.app_state.circuit_breaker = cb
        monkeypatch.setattr(routes_mod, "test_jackett_indexer", _mock_pool_timeout)
        for _ in range(3):
            resp = client.post("/indexers/knaben/test", headers=auth_headers)
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "error"
            assert "pool" in body["error"].lower()
            assert body["circuit_state"] == "closed"
            assert cb.get_status("knaben")["consecutive_failures"] == 0

        # Force circuit into half_open and confirm PoolTimeout does NOT reopen it.
        cb.record_failure("knaben")
        cb.record_failure("knaben")
        assert cb.get_state("knaben") == "open"
        opened_at = cb._states["knaben"].opened_at
        assert opened_at is not None
        cb._states["knaben"].opened_at = opened_at - 120.0
        assert cb.get_state("knaben") == "half_open"

        resp_ho = client.post("/indexers/knaben/test", headers=auth_headers)
        assert resp_ho.status_code == 200
        assert resp_ho.json()["status"] == "error"
        assert cb.get_state("knaben") == "half_open"

        # Now ReadTimeout DOES record a failure and reopens the half_open circuit.
        monkeypatch.setattr(routes_mod, "test_jackett_indexer", _mock_read_timeout)
        resp_rt = client.post("/indexers/knaben/test", headers=auth_headers)
        assert resp_rt.status_code == 200
        assert resp_rt.json()["status"] == "error"
        assert cb.get_state("knaben") == "open"

        # Plain 3-tuple mock still records failure by default (backwards compatibility).
        async def _mock_plain_tuple(*_a: Any, **_kw: Any) -> tuple[bool, int, str]:
            return (False, 7, "Upstream 500")

        monkeypatch.setattr(routes_mod, "test_jackett_indexer", _mock_plain_tuple)
        resp_plain = client.post("/indexers/other/test", headers=auth_headers)
        assert resp_plain.status_code == 200
        assert cb.get_status("other")["consecutive_failures"] == 1


def test_orphan_guard_logs_warning_when_transport_or_pool_attributes_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from types import SimpleNamespace

    from app.services.http_client import _prune_orphaned_connecting_connections

    with caplog.at_level("WARNING", logger="app.services.http_client"):
        # 1. Client with MockTransport (no _pool attribute)
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _req: httpx.Response(200)))
        install_pool_orphan_guard(mock_client)
        assert any("no transport '_pool' found" in rec.message and "httpx=" in rec.message for rec in caplog.records)

        # 2. Client with pool missing expected internal attributes
        caplog.clear()
        fake_pool = SimpleNamespace()
        fake_transport = SimpleNamespace(_pool=fake_pool)
        fake_client: Any = SimpleNamespace(_transport=fake_transport, _mounts={})
        install_pool_orphan_guard(fake_client)
        assert any(
            "missing/incompatible attribute(s)" in rec.message
            and "_assign_requests_to_connections" in rec.message
            and "_connections" in rec.message
            and "_requests" in rec.message
            and "httpcore=" in rec.message
            for rec in caplog.records
        )

        # 3. Direct call to _prune_orphaned_connecting_connections with incompatible pool
        caplog.clear()
        assert _prune_orphaned_connecting_connections(SimpleNamespace()) == 0
        assert any("Unable to prune orphaned httpcore connections" in rec.message for rec in caplog.records)
