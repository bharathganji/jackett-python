from pathlib import Path

import pytest

from app.api import reset_refresh_cooldown
from app.services import cache as cache_module
from app.services.jackett_client import (
    circuit_breaker,
    reset_auth_failure_cooldown,
    reset_indexer_semaphore,
)

TEST_APP_AUTH_TOKEN = "test-app-auth-token"
TEST_API_KEY = "test-jackett-api-key"
TEST_JACKETT_URL = "https://jackett.test"


@pytest.fixture(autouse=True)
def hermetic_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """
    Provide safe default environment variables, isolate diskcache in tmp_path,
    and reset in-memory caches, circuit breakers, and cooldown state between tests.
    """
    monkeypatch.setenv("JACKETT_API_URL", TEST_JACKETT_URL)
    monkeypatch.setenv("API_KEY", TEST_API_KEY)
    monkeypatch.setenv("APP_AUTH_TOKEN", TEST_APP_AUTH_TOKEN)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "")
    monkeypatch.setenv("CORS_ALLOW_CREDENTIALS", "false")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.0")

    monkeypatch.setattr(cache_module, "CACHE_DIR", str(tmp_path / "cache_dir"))
    cache_module.reset_cache_state(reset_disk_cache=True)
    circuit_breaker.reset()
    reset_indexer_semaphore()
    reset_auth_failure_cooldown()
    reset_refresh_cooldown()

    yield

    cache_module.reset_cache_state(reset_disk_cache=True)
    circuit_breaker.reset()
    reset_indexer_semaphore()
    reset_auth_failure_cooldown()
    reset_refresh_cooldown()
