from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.services.cache import (
    is_browse_backend_unsupported_in_cache,
    is_torznab_query_unsupported_in_cache,
    record_browse_backend_unsupported_in_cache,
    record_torznab_unsupported_in_cache,
)
from app.services.jackett_client.indexers import _fetch_indexers_with_retries, fetch_indexers_data
from app.services.resilience import CircuitBreaker, get_indexer_semaphore


def _forbid_global_get_settings(*_args: Any, **_kwargs: Any) -> Settings:
    raise AssertionError("Global get_settings() must not be called when Settings is injected")


def test_create_app_with_custom_settings_never_reads_global_get_settings(tmp_path: Any) -> None:
    custom = Settings(
        JACKETT_API_URL="https://custom-jackett.example.com",
        API_KEY="custom-api-key",
        APP_AUTH_TOKEN="custom-bearer-token",
        CACHE_DIR=str(tmp_path / "cache"),
        MAX_CONCURRENT_INDEXERS=3,
        CIRCUIT_BREAKER_FAILURE_THRESHOLD=2,
        CIRCUIT_BREAKER_COOLDOWN_SECONDS=12.0,
        HTTP_MAX_CONNECTIONS=12,
        HTTP_MAX_KEEPALIVE_CONNECTIONS=4,
        DOWNLOAD_CLIENT_TIMEOUT_SECONDS=7.5,
        INDEXER_REQUEST_TIMEOUT_SECONDS=11.0,
        TORZNAB_XML_PARSE_WORKERS=0,
    )
    fetched_indexers = [
        {"id": "custom_idx", "name": "Custom", "configured": True, "link": "https://custom.example.com", "caps": []}
    ]

    with (
        patch("app.config.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.api.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.api.indexers.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.api.streaming.queue.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.api.streaming.generators.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.auth.coordination.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.auth.login.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.cache.disk.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.cache.negative.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.cache.search.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.http_client.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.download_clients.http.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.resilience.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.jackett_client.indexers.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.jackett_client.stream.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.jackett_client.search.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.jackett_client.torznab_search.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.api.indexers.get_jackett_cookie_cached", new=AsyncMock(return_value="custom-cookie")),
        patch("app.services.jackett_client.indexers.fetch_indexers_data", new=AsyncMock(return_value=fetched_indexers)),
    ):
        custom_app = create_app(settings=custom)
        with TestClient(custom_app) as custom_client:
            # Verify lifespan configured app-scoped circuit breaker and semaphore with custom settings.
            cb: CircuitBreaker = custom_app.state.app_state.circuit_breaker
            cb.record_failure("idx_trip")
            assert cb.allow_request("idx_trip") is True
            cb.record_failure("idx_trip")
            assert cb.allow_request("idx_trip") is False
            assert cb.get_status("idx_trip")["circuit_state"] == "open"

            resp = custom_client.get("/indexers", headers={"Authorization": "Bearer custom-bearer-token"})
            assert resp.status_code == 200
            body = resp.json()
            assert body["total"] == 1
            assert body["indexers"][0]["id"] == "custom_idx"


@pytest.mark.asyncio
async def test_fetch_indexers_data_uses_injected_indexer_request_timeout() -> None:
    custom = Settings(
        JACKETT_API_URL="https://custom-jackett.example.com",
        API_KEY="custom-key",
        INDEXER_REQUEST_TIMEOUT_SECONDS=12.5,
        RETRY_MAX_ATTEMPTS=0,
        RETRY_BASE_DELAY_SECONDS=0.0,
        TORZNAB_XML_PARSE_WORKERS=0,
    )
    captured_timeouts: list[float] = []

    async def _fake_get_with_auth_retry(*_args: Any, **kwargs: Any) -> httpx.Response:
        captured_timeouts.append(kwargs["timeout"])
        return httpx.Response(
            200,
            json=[{"id": "idx1", "configured": True}],
            request=httpx.Request("GET", "https://custom-jackett.example.com/api/v2.0/indexers"),
        )

    with (
        patch("app.services.jackett_client.indexers.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.jackett_client.indexers.get_with_auth_retry", side_effect=_fake_get_with_auth_retry),
    ):
        async with httpx.AsyncClient() as client:
            data = await fetch_indexers_data("cookie=1", client=client, settings=custom)
            assert data == [{"id": "idx1", "configured": True}]
            assert captured_timeouts == [12.5]

            # Also verify _fetch_indexers_with_retries directly honors explicit timeout argument.
            captured_timeouts.clear()
            await _fetch_indexers_with_retries(
                client,
                "https://custom-jackett.example.com/api/v2.0/indexers",
                {"apikey": "custom-key", "configured": "true"},
                {"Cookie": "Jackett=cookie=1"},
                "cookie=1",
                0,
                0.0,
                timeout=7.25,
                settings=custom,
            )
            assert captured_timeouts == [7.25]


def test_resilience_and_negative_cache_honor_injected_settings() -> None:
    custom = Settings(
        MAX_CONCURRENT_INDEXERS=4,
        CIRCUIT_BREAKER_FAILURE_THRESHOLD=2,
        CIRCUIT_BREAKER_COOLDOWN_SECONDS=10.0,
        TORZNAB_UNSUPPORTED_CACHE_TTL_SECONDS=60.0,
        NEGATIVE_CACHE_MAX_ENTRIES=2,
    )
    with (
        patch("app.services.resilience.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.cache.disk.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.cache.negative.get_settings", side_effect=_forbid_global_get_settings),
        patch("app.services.cache.search.get_settings", side_effect=_forbid_global_get_settings),
    ):
        sem = get_indexer_semaphore(settings=custom)
        assert sem._value == 4

        cb = CircuitBreaker(settings=custom)
        cb.record_failure("idx_x")
        cb.record_failure("idx_x")
        assert cb.get_state("idx_x") == "open"

        record_torznab_unsupported_in_cache("idx_s", "movie", ("imdbid",), settings=custom)
        assert is_torznab_query_unsupported_in_cache("idx_s", "movie", ("imdbid",)) is True

        record_browse_backend_unsupported_in_cache("idx_s", "json", ("2000",), settings=custom)
        assert is_browse_backend_unsupported_in_cache("idx_s", "json", ("2000",)) is True
