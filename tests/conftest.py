import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import app, reset_refresh_cooldown
from app.api.indexers_http import reset_indexers_http_cache
from app.config import Settings, reset_settings_cache
from app.services import cache as cache_module
from app.services.cache import state as cache_state
from app.services.cpu_pool import close_cpu_pool
from app.services.download_clients import reset_download_client_state
from app.services.download_clients.schemas import ConfiguredClient
from app.services.jackett_client import (
    circuit_breaker,
    reset_auth_failure_cooldown,
    reset_indexer_semaphore,
    reset_indexer_test_locks,
)
from app.services.mcp_search.inspect import reset_mcp_inspect_state
from app.services.mcp_search.search import reset_in_flight_searches
from app.services.mcp_serializer import reset_inspect_token_store
from app.services.torrent_proxy import reset_torrent_inspect_state

TEST_APP_AUTH_TOKEN = "test-app-auth-token"
TEST_API_KEY = "test-jackett-api-key"
TEST_JACKETT_URL = "https://jackett.test"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}
DEFAULT_SYNC_TIMEOUT = 5.0


def make_settings(**overrides: Any) -> Settings:
    """Build a standard Settings instance for hermetic unit tests."""
    defaults: dict[str, Any] = {
        "JACKETT_API_URL": TEST_JACKETT_URL,
        "API_KEY": TEST_API_KEY,
        "APP_AUTH_TOKEN": TEST_APP_AUTH_TOKEN,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def parse_sse_response_text(body: str) -> list[tuple[str | None, str]]:
    """Parse raw SSE response text into a list of (event_name, data_payload) tuples."""
    events: list[tuple[str | None, str]] = []
    for raw_block in body.split("\n\n"):
        block = raw_block.strip()
        if not block or block.startswith(":"):
            continue
        event_name: str | None = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append((event_name, "\n".join(data_lines)))
    return events


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Context-managed TestClient so FastAPI lifespan startup and shutdown hooks execute."""
    from app.services.download_clients import http as dc_http

    with TestClient(app) as test_client:
        dc_http._download_http_clients.clear()
        yield test_client


def mock_async_client(handler: Any) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient backed by a MockTransport handler."""
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def make_qb_cfg(
    url: str = "http://qbittorrent:8080",
    *,
    username: str = "admin",
    password: str = "secret",
) -> ConfiguredClient:
    """Build a standard qBittorrent ConfiguredClient test fixture."""
    return ConfiguredClient(
        id="qbittorrent",
        type="qbittorrent",
        name="qBittorrent",
        url=url,
        username=username,
        password=password,
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=True,
        supports_tags=True,
        supports_paused=True,
        supports_save_path=True,
    )


def make_tr_cfg(
    url: str = "http://transmission:9091/transmission/rpc",
    *,
    username: str = "",
    password: str = "",
) -> ConfiguredClient:
    """Build a standard Transmission ConfiguredClient test fixture."""
    return ConfiguredClient(
        id="transmission",
        type="transmission",
        name="Transmission",
        url=url,
        username=username,
        password=password,
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=False,
        supports_tags=True,
        supports_paused=True,
        supports_save_path=True,
    )


def bencode(value: object) -> bytes:
    """Encode Python primitives (int, bytes, str, list, dict) into bencoded bytes."""
    if isinstance(value, int):
        return f"i{value}e".encode("ascii")
    if isinstance(value, bytes):
        return f"{len(value)}:".encode("ascii") + value
    if isinstance(value, str):
        encoded = value.encode("utf-8")
        return f"{len(encoded)}:".encode("ascii") + encoded
    if isinstance(value, list):
        return b"l" + b"".join(bencode(item) for item in value) + b"e"
    if isinstance(value, dict):
        items = sorted(
            ((k.encode("utf-8") if isinstance(k, str) else k, v) for k, v in value.items()),
            key=lambda kv: kv[0],
        )
        return b"d" + b"".join(bencode(k) + bencode(v) for k, v in items) + b"e"
    raise TypeError(f"Unsupported bencode type: {type(value)}")


async def wait_event(event: asyncio.Event, *, timeout: float = DEFAULT_SYNC_TIMEOUT) -> None:
    """Wait for an asyncio.Event with a generous safety guard to prevent indefinite test hangs."""
    await asyncio.wait_for(event.wait(), timeout=timeout)


class AsyncBarrier:
    """Deterministic async rendezvous barrier for proving genuine concurrency without wall-clock sleeps."""

    def __init__(self, parties: int) -> None:
        if parties < 1:
            raise ValueError("parties must be >= 1")
        self._parties = parties
        self._arrived = 0
        self._event: asyncio.Event | None = None

    async def wait(self, *, timeout: float = DEFAULT_SYNC_TIMEOUT) -> None:
        if self._event is None:
            self._event = asyncio.Event()
        self._arrived += 1
        if self._arrived >= self._parties:
            self._event.set()
        await asyncio.wait_for(self._event.wait(), timeout=timeout)


@pytest.fixture(autouse=True)
def hermetic_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """
    Provide safe default environment variables, isolate diskcache in tmp_path,
    and reset settings cache, in-memory caches, circuit breakers, and cooldown state between tests.
    """
    monkeypatch.setenv("JACKETT_API_URL", TEST_JACKETT_URL)
    monkeypatch.setenv("API_KEY", TEST_API_KEY)
    monkeypatch.setenv("APP_AUTH_TOKEN", TEST_APP_AUTH_TOKEN)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "")
    monkeypatch.setenv("CORS_ALLOW_CREDENTIALS", "false")
    monkeypatch.setenv("CACHE_DIR", "")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.0")
    monkeypatch.setenv("QBITTORRENT_URL", "")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_CATEGORY", "")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_TAGS", "")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_PAUSED", "false")
    monkeypatch.setenv("TRANSMISSION_URL", "")
    monkeypatch.setenv("TRANSMISSION_USERNAME", "")
    monkeypatch.setenv("TRANSMISSION_PASSWORD", "")
    monkeypatch.setenv("TRANSMISSION_DEFAULT_LABELS", "")
    monkeypatch.setenv("TRANSMISSION_DEFAULT_PAUSED", "false")
    monkeypatch.setenv("DOWNLOAD_CLIENT_DEFAULT", "")
    monkeypatch.setenv("DOWNLOAD_ALLOWED_SAVE_PATHS", "")
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "0")
    reset_settings_cache()

    monkeypatch.setattr(cache_state, "CACHE_DIR", str(tmp_path / "cache_dir"))
    cache_module.reset_cache_state(reset_disk_cache=True)
    circuit_breaker.reset()
    reset_indexer_semaphore()
    reset_indexer_test_locks()
    reset_auth_failure_cooldown()
    reset_refresh_cooldown()
    reset_indexers_http_cache()
    reset_download_client_state()
    reset_inspect_token_store()
    reset_mcp_inspect_state()
    reset_torrent_inspect_state()
    reset_in_flight_searches()
    close_cpu_pool()

    yield

    reset_settings_cache()
    cache_module.reset_cache_state(reset_disk_cache=True)
    circuit_breaker.reset()
    reset_indexer_semaphore()
    reset_indexer_test_locks()
    reset_auth_failure_cooldown()
    reset_refresh_cooldown()
    reset_indexers_http_cache()
    reset_download_client_state()
    reset_inspect_token_store()
    reset_mcp_inspect_state()
    reset_torrent_inspect_state()
    reset_in_flight_searches()
    close_cpu_pool()
