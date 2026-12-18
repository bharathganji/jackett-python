from collections.abc import Iterator
from pathlib import Path

import pytest

from app.api import reset_refresh_cooldown
from app.config import reset_settings_cache
from app.services import cache as cache_module
from app.services.cpu_pool import close_cpu_pool
from app.services.download_clients import reset_download_client_state
from app.services.jackett_client import (
    circuit_breaker,
    reset_auth_failure_cooldown,
    reset_indexer_semaphore,
    reset_indexer_test_locks,
)

TEST_APP_AUTH_TOKEN = "test-app-auth-token"
TEST_API_KEY = "test-jackett-api-key"
TEST_JACKETT_URL = "https://jackett.test"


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
    reset_settings_cache()

    monkeypatch.setattr(cache_module, "CACHE_DIR", str(tmp_path / "cache_dir"))
    cache_module.reset_cache_state(reset_disk_cache=True)
    circuit_breaker.reset()
    reset_indexer_semaphore()
    reset_indexer_test_locks()
    reset_auth_failure_cooldown()
    reset_refresh_cooldown()
    reset_download_client_state()
    close_cpu_pool()

    yield

    reset_settings_cache()
    cache_module.reset_cache_state(reset_disk_cache=True)
    circuit_breaker.reset()
    reset_indexer_semaphore()
    reset_indexer_test_locks()
    reset_auth_failure_cooldown()
    reset_refresh_cooldown()
    reset_download_client_state()
    close_cpu_pool()
