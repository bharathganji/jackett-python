import asyncio
import json
import logging
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.config import get_settings, reset_settings_cache
from app.services.auth.budget import _is_auth_failure_response
from app.services.cache import (
    clear_jackett_cookie_cache,
    get_jackett_cookie_from_cache,
    set_jackett_cookie_in_cache,
)
from app.services.jackett_client import (
    INVALID_RESPONSE_FORMAT,
    JackettAuthError,
    circuit_breaker,
    close_http_client,
    fetch_indexers_data,
    get_detailed_configured_indexers,
    get_jackett_cookie,
    get_jackett_cookie_cached,
    init_http_client,
    reset_auth_failure_cooldown,
    stream_jackett_results_for_indexer,
)
from app.services.jackett_client import test_jackett_indexer as probe_jackett_indexer
from app.services.jackett_client.indexers import _parse_indexer_categories
from app.services.jackett_client.retry import _fetch_results_once
from app.services.jackett_client.search import _fetch_results_from_jackett
from app.services.resilience import get_indexer_semaphore, reset_indexer_semaphore


def test_get_settings_is_cached_immutable_and_defaults_port_9889(monkeypatch: pytest.MonkeyPatch) -> None:
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
    assert s1.PORT == 9889
    assert s1.INDEXER_REQUEST_TIMEOUT_SECONDS == 30.0
    assert s1.INDEXER_TOTAL_TIMEOUT_SECONDS == 60.0

    # Frozen model rejects attribute mutation
    with pytest.raises(ValidationError):
        s1.PORT = 1234

    # Env override takes effect only after reset_settings_cache()
    monkeypatch.setenv("MAX_CONCURRENT_INDEXERS", "42")
    assert get_settings() is s1
    reset_settings_cache()
    s3 = get_settings()
    assert s3 is not s1
    assert s3.MAX_CONCURRENT_INDEXERS == 42


@pytest.mark.asyncio
async def test_http_client_verify_true() -> None:
    with patch("app.services.auth.login.httpx.AsyncClient") as mock_client:
        mock_instance = MagicMock()
        mock_response = MagicMock(status_code=200, is_redirect=False)
        mock_instance.cookies.get.return_value = "dummy_cookie"

        async def mock_get(*args: Any, **kwargs: Any) -> Any:
            return mock_response

        mock_instance.get = mock_get
        mock_client.return_value.__aenter__.return_value = mock_instance

        await get_jackett_cookie()

        mock_client.assert_called_with(follow_redirects=True, verify=True)


@pytest.mark.asyncio
async def test_async_http_client_verify_true() -> None:
    with patch("app.services.jackett_client.indexers.httpx.AsyncClient") as mock_client:
        mock_instance = MagicMock()
        mock_response = MagicMock(status_code=200, is_redirect=False, is_error=False, history=[])
        mock_response.url = httpx.URL("https://search.pikpak-plus.com/api/v2.0/indexers")
        mock_response.headers = {"content-type": "application/json"}
        mock_response.content = json.dumps([{"id": "1", "configured": True}]).encode("utf-8")

        async def mock_get(*args: Any, **kwargs: Any) -> Any:
            return mock_response

        mock_instance.get = mock_get
        mock_client.return_value.__aenter__.return_value = mock_instance

        await fetch_indexers_data("dummy_cookie")

        mock_client.assert_called_with(timeout=30.0, follow_redirects=True, verify=True)


@pytest.mark.asyncio
async def test_fetch_indexers_data_expired_cookie_reauth_and_retry() -> None:
    """
    Test that when an expired/invalid cookie causes Jackett to redirect to /UI/Dashboard (HTML),
    fetch_indexers_data detects auth failure, refreshes the cookie with failed_cookie,
    and retries successfully.
    """
    history_resp = MagicMock(status_code=302)
    history_resp.url = httpx.URL("https://search.pikpak-plus.com/UI/Login?ReturnUrl=%2Fapi%2Fv2.0%2Findexers")
    history_resp.headers = {"location": "https://search.pikpak-plus.com/UI/Login"}

    stale_response = MagicMock(status_code=200, is_redirect=False, is_error=False)
    stale_response.url = httpx.URL("https://search.pikpak-plus.com/UI/Dashboard")
    stale_response.headers = {"content-type": "text/html"}
    stale_response.history = [history_resp]
    stale_response.content = b"<!DOCTYPE html><html>Dashboard</html>"

    fresh_response = MagicMock(status_code=200, is_redirect=False, is_error=False)
    fresh_response.url = httpx.URL("https://search.pikpak-plus.com/api/v2.0/indexers")
    fresh_response.headers = {"content-type": "application/json"}
    fresh_response.history = []
    fresh_response.content = json.dumps([{"id": "0magnet", "configured": True}]).encode("utf-8")

    call_count = 0

    async def mock_get(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return stale_response
        return fresh_response

    mock_instance = MagicMock()
    mock_instance.get = mock_get

    with (
        patch("app.services.jackett_client.indexers.httpx.AsyncClient") as mock_client,
        patch("app.services.auth.retry.get_jackett_cookie_cached", new_callable=AsyncMock) as mock_get_cookie,
    ):
        mock_client.return_value.__aenter__.return_value = mock_instance
        mock_get_cookie.return_value = "new_fresh_cookie"

        result = await fetch_indexers_data("stale_cookie")

        assert result == [{"id": "0magnet", "configured": True}]
        assert call_count == 2
        mock_get_cookie.assert_called_once()
        call_kwargs = mock_get_cookie.call_args.kwargs
        assert call_kwargs["force_refresh"] is True
        assert call_kwargs["failed_cookie"] == "stale_cookie"
        assert call_kwargs.get("budget") is not None


@pytest.mark.asyncio
async def test_fetch_indexers_data_html_decode_error_after_retry() -> None:
    bad_response = MagicMock(status_code=200, is_redirect=False, is_error=False, history=[])
    bad_response.url = httpx.URL("https://search.pikpak-plus.com/api/v2.0/indexers")
    bad_response.headers = {"content-type": "text/plain"}
    bad_response.content = b"bad_response"

    mock_instance = MagicMock()
    mock_instance.get = AsyncMock(return_value=bad_response)

    with patch("app.services.jackett_client.indexers.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value = mock_instance

        with pytest.raises(HTTPException) as exc_info:
            await fetch_indexers_data("dummy_cookie")

        assert exc_info.value.status_code == 500
        assert "Invalid response format" in exc_info.value.detail


@pytest.mark.asyncio
async def test_json_decode_errors_for_malformed_and_non_utf8_bytes() -> None:
    req = httpx.Request("GET", "https://jackett.test/api/v2.0/indexers/idx1/results")
    for raw_bytes in (b"", b'{"Results": [', b"\xff\xfe\xfd"):
        bad_resp = httpx.Response(200, headers={"content-type": "application/json"}, content=raw_bytes, request=req)
        mock_client = MagicMock(spec=httpx.AsyncClient)
        mock_client.get = AsyncMock(return_value=bad_resp)

        with pytest.raises(HTTPException) as exc_idx:
            await fetch_indexers_data("cookie", client=mock_client)
        assert exc_idx.value.status_code == 500
        assert exc_idx.value.detail == INVALID_RESPONSE_FORMAT

        with pytest.raises(ValueError, match=INVALID_RESPONSE_FORMAT):
            await _fetch_results_once(mock_client, str(req.url), {}, {}, "cookie")


@pytest.mark.asyncio
async def test_clear_jackett_cookie_cache() -> None:
    set_jackett_cookie_in_cache("sample_cookie_val")
    assert get_jackett_cookie_from_cache() == "sample_cookie_val"

    clear_jackett_cookie_cache()
    assert get_jackett_cookie_from_cache() is None


@pytest.mark.asyncio
async def test_get_jackett_cookie_cached_force_refresh() -> None:
    set_jackett_cookie_in_cache("existing_cookie")

    with patch("app.services.auth.coordination.get_jackett_cookie", new_callable=AsyncMock) as mock_login:
        mock_login.return_value = "refreshed_cookie"

        cached = await get_jackett_cookie_cached(force_refresh=False)
        assert cached == "existing_cookie"
        mock_login.assert_not_called()

        refreshed = await get_jackett_cookie_cached(force_refresh=True)
        assert refreshed == "refreshed_cookie"
        mock_login.assert_called_once()
        assert get_jackett_cookie_from_cache() == "refreshed_cookie"


@pytest.mark.asyncio
async def test_fetch_results_from_jackett_expired_cookie_retry() -> None:
    auth_redirect = MagicMock(status_code=302, is_redirect=True, history=[])
    auth_redirect.url = httpx.URL("https://search.pikpak-plus.com/UI/Login")
    auth_redirect.headers = {"location": "https://search.pikpak-plus.com/UI/Login"}

    success_resp = MagicMock(status_code=200, is_redirect=False, is_error=False, history=[])
    success_resp.url = httpx.URL("https://search.pikpak-plus.com/api/v2.0/indexers/0magnet/results")
    success_resp.headers = {"content-type": "application/json"}
    success_resp.content = json.dumps({"Results": [{"Title": "Test Torrent"}]}).encode("utf-8")

    call_count = 0

    async def mock_get(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return auth_redirect
        return success_resp

    mock_instance = MagicMock()
    mock_instance.get = mock_get

    with (
        patch("app.services.jackett_client.retry.httpx.AsyncClient") as mock_client,
        patch("app.services.auth.retry.get_jackett_cookie_cached", new_callable=AsyncMock) as mock_get_cookie,
    ):
        mock_client.return_value.__aenter__.return_value = mock_instance
        mock_get_cookie.return_value = "brand_new_cookie"

        results = await _fetch_results_from_jackett("0magnet", "test query", "old_cookie")

        assert len(results) == 1
        assert results[0]["Title"] == "Test Torrent"
        assert call_count == 2


def test_parse_indexer_categories_normalizes_sorts_and_deduplicates() -> None:
    caps = [
        {"ID": "5070", "Name": "Anime"},
        {"ID": 2040, "Name": "Movies/HD"},
        {"ID": "2000", "Name": "Movies"},
        {"ID": "2000", "Name": "Duplicate Movies"},
        {"ID": "100001", "Name": "Custom - 1080p"},
        {"ID": "500", "Name": "Low Range"},
        {"ID": "9500", "Name": "High Range"},
        {"ID": "abc", "Name": "Non Numeric"},
        {"id": "3010", "name": "Audio/MP3"},
        {"ID": True, "Name": "Bool ID"},
        {"ID": "", "Name": "Empty ID"},
        {"ID": "4000", "Name": "   "},
        "invalid-item",
    ]

    result = _parse_indexer_categories(caps)

    assert result == ["Audio", "Movies", "TV", "Other"]


def test_parse_indexer_categories_handles_invalid_caps() -> None:
    assert _parse_indexer_categories(None) == []
    assert _parse_indexer_categories("not-a-list") == []
    assert _parse_indexer_categories([]) == []


@pytest.mark.asyncio
async def test_get_detailed_configured_indexers_includes_categories() -> None:
    sample_indexers = [
        {
            "id": "1337x",
            "name": "1337x",
            "type": "public",
            "last_error": "",
            "configured": True,
            "site_link": "https://1337x.to/",
            "caps": [
                {"ID": "2000", "Name": "Movies"},
                {"ID": "5000", "Name": "TV"},
            ],
        },
        {
            "id": "unconfigured_site",
            "configured": False,
            "site_link": "https://example.com/",
            "caps": [{"ID": "2000", "Name": "Movies"}],
        },
    ]

    with patch("app.services.jackett_client.indexers.fetch_indexers_data", return_value=sample_indexers):
        result = await get_detailed_configured_indexers("dummy_cookie")

    assert result == [
        {
            "id": "1337x",
            "name": "1337x",
            "type": "public",
            "last_error": "",
            "site_link": "https://1337x.to/",
            "categories": ["Movies", "TV"],
            "subcategories": [
                {"id": 2000, "name": "Movies", "group": "Movies"},
                {"id": 5000, "name": "TV", "group": "TV"},
            ],
            "tags": [],
            "language": None,
            "description": None,
            "search_capabilities": {
                "search": ["q"],
                "movie_search": ["imdbid", "q", "tmdbid", "year"],
                "tv_search": ["ep", "imdbid", "q", "season", "tmdbid", "tvdbid"],
            },
        }
    ]


@pytest.mark.asyncio
async def test_get_detailed_configured_indexers_sanitizes_site_link_and_preserves_metadata() -> None:
    sample_indexers = [
        {
            "id": "private_idx",
            "name": "Private Tracker",
            "type": "private",
            "last_error": "Connection timed out",
            "configured": True,
            "site_link": "javascript:inert-site-link-marker",
            "caps": [{"ID": "2040", "Name": "Movies/HD"}],
        },
    ]

    with patch("app.services.jackett_client.indexers.fetch_indexers_data", return_value=sample_indexers):
        result = await get_detailed_configured_indexers("dummy_cookie")

    assert result == [
        {
            "id": "private_idx",
            "name": "Private Tracker",
            "type": "private",
            "last_error": "Connection timed out",
            "site_link": "",
            "categories": ["Movies"],
            "subcategories": [{"id": 2040, "name": "Movies/HD", "group": "Movies"}],
            "tags": [],
            "language": None,
            "description": None,
            "search_capabilities": {
                "search": ["q"],
                "movie_search": ["imdbid", "q", "tmdbid", "year"],
                "tv_search": [],
            },
        }
    ]


@pytest.mark.asyncio
async def test_errors_redact_api_key_and_internal_url(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    canary_key = "CANARY_SECRET_KEY_12345"
    canary_url = "https://internal-jackett.local:9117"
    monkeypatch.setenv("API_KEY", canary_key)
    monkeypatch.setenv("JACKETT_API_URL", canary_url)
    reset_settings_cache()

    req = httpx.Request("GET", f"{canary_url}/api/v2.0/indexers/mockidx/results?apikey={canary_key}&Query=test")
    resp = httpx.Response(500, request=req)
    status_err = httpx.HTTPStatusError(
        f"Server error '500' for url '{req.url}'",
        request=req,
        response=resp,
    )

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    with (
        caplog.at_level(logging.INFO),
        patch(
            "app.services.jackett_client.stream._fetch_results_from_jackett",
            new_callable=AsyncMock,
            side_effect=status_err,
        ),
    ):
        await stream_jackett_results_for_indexer("mockidx", "test", queue, "cookie")

    event = await queue.get()
    assert event["type"] == "indexer_error"
    assert event["data"]["error"] == "Upstream indexer error (HTTP 500)"
    assert canary_key not in event["data"]["error"]
    assert canary_url not in event["data"]["error"]
    assert canary_key not in caplog.text
    assert "apikey=" not in caplog.text
    assert canary_url not in caplog.text

    # Also test fetch_indexers_data on ConnectError containing secret URL
    connect_err = httpx.ConnectError(f"Failed to connect to {canary_url}/api/v2.0/indexers?apikey={canary_key}")
    mock_instance = MagicMock()
    mock_instance.get = AsyncMock(side_effect=connect_err)

    caplog.clear()
    with (
        caplog.at_level(logging.INFO),
        patch("app.services.jackett_client.indexers.httpx.AsyncClient") as mock_client,
    ):
        mock_client.return_value.__aenter__.return_value = mock_instance
        with pytest.raises(HTTPException) as exc_info:
            await fetch_indexers_data("cookie")

    assert exc_info.value.status_code == 500
    assert canary_key not in exc_info.value.detail
    assert canary_url not in exc_info.value.detail
    assert canary_key not in caplog.text
    assert canary_url not in caplog.text


@pytest.mark.asyncio
async def test_cookie_refresh_coalescing_under_10_concurrent_auth_failures() -> None:
    set_jackett_cookie_in_cache("expired_cookie")
    login_calls = 0

    async def slow_login(**_kwargs: Any) -> str:
        nonlocal login_calls
        login_calls += 1
        await asyncio.sleep(0.05)
        return "fresh_coalesced_cookie"

    async def mock_get(url: str, *, params: Any = None, headers: Any = None, timeout: Any = None) -> Any:
        cookie_hdr = (headers or {}).get("Cookie", "")
        if "expired_cookie" in cookie_hdr:
            resp = MagicMock(status_code=401, is_redirect=False, history=[])
            resp.url = httpx.URL("https://jackett.test/UI/Login")
            resp.headers = {"content-type": "text/html"}
            return resp
        resp = MagicMock(status_code=200, is_redirect=False, history=[])
        resp.url = httpx.URL(url)
        resp.headers = {"content-type": "application/json"}
        resp.content = json.dumps({"Results": [{"Title": "Coalesced Result"}]}).encode("utf-8")
        return resp

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = mock_get

    with patch("app.services.auth.coordination.get_jackett_cookie", side_effect=slow_login):
        tasks = [
            _fetch_results_from_jackett(f"idx{i}", "ubuntu", "expired_cookie", client=mock_client) for i in range(10)
        ]
        all_results = await asyncio.gather(*tasks)

    assert login_calls == 1
    assert len(all_results) == 10
    assert all(res[0]["Title"] == "Coalesced Result" for res in all_results)
    assert get_jackett_cookie_from_cache() == "fresh_coalesced_cookie"

    # A late-arriving task failing with the old expired cookie must NOT clear the newly cached cookie
    late_cookie = await get_jackett_cookie_cached(force_refresh=True, failed_cookie="expired_cookie")
    assert late_cookie == "fresh_coalesced_cookie"
    assert get_jackett_cookie_from_cache() == "fresh_coalesced_cookie"


@pytest.mark.asyncio
async def test_fetch_results_raises_auth_error_on_none_cookie_and_post_retry_auth_failure() -> None:
    auth_fail = MagicMock(status_code=200, is_redirect=False, history=[])
    auth_fail.url = httpx.URL("https://jackett.test/UI/Login")
    auth_fail.headers = {"content-type": "text/html"}

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(return_value=auth_fail)

    # Case 1: cookie refresh returns None
    with (
        patch("app.services.auth.retry.get_jackett_cookie_cached", new_callable=AsyncMock, return_value=None),
        pytest.raises(JackettAuthError),
    ):
        await _fetch_results_from_jackett("idx1", "ubuntu", "old_cookie", client=mock_client)

    # Case 2: retry still returns HTML login page
    with patch(
        "app.services.auth.retry.get_jackett_cookie_cached",
        new_callable=AsyncMock,
        return_value="still_bad_cookie",
    ):
        with pytest.raises(JackettAuthError):
            await _fetch_results_from_jackett("idx1", "ubuntu", "old_cookie", client=mock_client)

        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        await stream_jackett_results_for_indexer("idx1", "ubuntu", queue, "old_cookie", client=mock_client)
        event = await queue.get()
        assert event["type"] == "indexer_error"
        assert "Authentication failed" in event["data"]["error"]


@pytest.mark.asyncio
async def test_stream_insecure_url_emits_terminal_indexer_error_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JACKETT_API_URL", "http://public.example.com")
    reset_settings_cache()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    await stream_jackett_results_for_indexer("idx1", "ubuntu", queue, "cookie")

    event = queue.get_nowait()
    assert event["type"] == "indexer_error"
    assert event["indexer_id"] == "idx1"
    assert "Insecure JACKETT_API_URL" in event["data"]["error"]


@pytest.mark.asyncio
async def test_shared_http_client_pooling_reuses_client() -> None:
    shared = init_http_client()
    try:
        success_resp = MagicMock(status_code=200, is_redirect=False, history=[])
        success_resp.url = httpx.URL("https://jackett.test/api/v2.0/indexers")
        success_resp.headers = {"content-type": "application/json"}
        success_resp.content = json.dumps([{"id": "idx1", "configured": True}]).encode("utf-8")

        with (
            patch.object(shared, "get", new_callable=AsyncMock, return_value=success_resp) as mock_get,
            patch("app.services.jackett_client.indexers.httpx.AsyncClient") as mock_ctor,
        ):
            data = await fetch_indexers_data("cookie")
            assert data == [{"id": "idx1", "configured": True}]
            mock_get.assert_awaited_once()
            mock_ctor.assert_not_called()
    finally:
        await close_http_client()


@pytest.mark.asyncio
async def test_semaphore_caps_concurrent_indexer_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_CONCURRENT_INDEXERS", "2")
    reset_settings_cache()
    active = 0
    max_active = 0

    async def tracked_get(url: str, *, params: Any = None, headers: Any = None, timeout: Any = None) -> httpx.Response:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0.03)
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                content=json.dumps({"Results": []}).encode("utf-8"),
                request=httpx.Request("GET", url),
            )
        finally:
            active -= 1

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = tracked_get

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    await asyncio.gather(
        *[stream_jackett_results_for_indexer(f"idx{i}", "q", queue, "cookie", client=mock_client) for i in range(6)]
    )

    assert max_active == 2


@pytest.mark.asyncio
async def test_semaphore_released_during_retry_backoff_so_healthy_indexer_finishes_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_CONCURRENT_INDEXERS", "1")
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "1")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.15")
    reset_settings_cache()

    completion_order: list[str] = []
    failing_attempts = 0
    backoff_started = asyncio.Event()

    async def mock_get(url: str, *, params: Any = None, headers: Any = None, timeout: Any = None) -> httpx.Response:
        nonlocal failing_attempts
        req = httpx.Request("GET", url)
        if "/failing/" in url:
            failing_attempts += 1
            if failing_attempts == 1:
                backoff_started.set()
                return httpx.Response(503, request=req)
            completion_order.append("failing")
            return httpx.Response(200, content=json.dumps({"Results": []}).encode("utf-8"), request=req)

        completion_order.append("healthy")
        return httpx.Response(200, content=json.dumps({"Results": [{"Title": "Fast"}]}).encode("utf-8"), request=req)

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = mock_get

    async def run_healthy_after_backoff() -> list[dict[str, Any]]:
        await backoff_started.wait()
        await asyncio.sleep(0.02)
        return await _fetch_results_from_jackett("healthy", "ubuntu", "cookie", client=mock_client)

    failing_task = asyncio.create_task(_fetch_results_from_jackett("failing", "ubuntu", "cookie", client=mock_client))
    healthy_task = asyncio.create_task(run_healthy_after_backoff())

    failing_res, healthy_res = await asyncio.gather(failing_task, healthy_task)
    assert failing_res == []
    assert healthy_res == [{"Title": "Fast"}]
    # Healthy indexer acquired the single semaphore slot while failing indexer was in backoff sleep
    assert completion_order == ["healthy", "failing"]


@pytest.mark.asyncio
async def test_semaphore_released_during_cookie_lock_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_CONCURRENT_INDEXERS", "1")
    reset_settings_cache()

    login_entered = asyncio.Event()
    release_login = asyncio.Event()
    healthy_finished = False

    async def slow_cookie_refresh(*args: Any, **kwargs: Any) -> str:
        login_entered.set()
        await release_login.wait()
        return "new_cookie"

    async def mock_get(url: str, *, params: Any = None, headers: Any = None, timeout: Any = None) -> httpx.Response:
        req = httpx.Request("GET", url)
        cookie_hdr = (headers or {}).get("Cookie", "")
        if "/reauth/" in url and "expired" in cookie_hdr:
            return httpx.Response(401, request=req)
        return httpx.Response(200, content=json.dumps({"Results": [{"Title": "OK"}]}).encode("utf-8"), request=req)

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = mock_get

    with patch("app.services.auth.retry.get_jackett_cookie_cached", side_effect=slow_cookie_refresh):
        reauth_task = asyncio.create_task(
            _fetch_results_from_jackett("reauth", "ubuntu", "expired", client=mock_client)
        )
        await login_entered.wait()

        # While reauth_task is blocked awaiting cookie refresh, healthy_task must NOT be blocked on semaphore
        healthy_res = await asyncio.wait_for(
            _fetch_results_from_jackett("healthy", "ubuntu", "good", client=mock_client),
            timeout=0.5,
        )
        healthy_finished = True
        release_login.set()
        reauth_res = await reauth_task

    assert healthy_finished is True
    assert healthy_res == [{"Title": "OK"}]
    assert reauth_res == [{"Title": "OK"}]


@pytest.mark.asyncio
async def test_per_indexer_total_timeout_budget_clamps_and_skips_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INDEXER_REQUEST_TIMEOUT_SECONDS", "0.08")
    monkeypatch.setenv("INDEXER_TOTAL_TIMEOUT_SECONDS", "0.08")
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.2")
    reset_settings_cache()

    recorded_timeouts: list[float] = []

    async def mock_get(url: str, *, params: Any = None, headers: Any = None, timeout: Any = None) -> httpx.Response:
        recorded_timeouts.append(float(timeout))
        raise httpx.TimeoutException("timed out")

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = mock_get

    with pytest.raises(httpx.TimeoutException):
        await _fetch_results_from_jackett("slow", "ubuntu", "cookie", client=mock_client)

    # Attempt timeout was clamped to total budget (<= 0.08s) and retry was skipped because delay > remaining budget
    assert len(recorded_timeouts) == 1
    assert recorded_timeouts[0] <= 0.08


def test_indexer_execution_budget_clamps_monotonic_float64_rounding() -> None:
    from app.services.auth import IndexerExecutionBudget

    # Pick a monotonic clock value where (now + 0.08) - now rounds up above 0.08 in IEEE-754 float64
    now = 128.0
    total_timeout = 0.08
    assert (now + total_timeout) - now > total_timeout

    budget = IndexerExecutionBudget(total_timeout=total_timeout, search_deadline=now + 30.0)
    # Before admission, queue wait budget still respects search_deadline (> total_timeout)
    assert budget.remaining_budget(now) == pytest.approx(30.0)

    budget.mark_admitted(now)
    assert budget.remaining_budget(now) <= total_timeout
    assert budget.compute_request_timeout(30.0, now) <= total_timeout


@pytest.mark.asyncio
async def test_circuit_breaker_opens_skips_and_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "0.05")
    reset_settings_cache()

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    with patch(
        "app.services.jackett_client.stream._fetch_results_from_jackett",
        new_callable=AsyncMock,
        side_effect=httpx.TimeoutException("timeout"),
    ) as mock_fetch:
        await stream_jackett_results_for_indexer("flaky", "q", queue, "cookie")
        await stream_jackett_results_for_indexer("flaky", "q", queue, "cookie")
        assert circuit_breaker.get_state("flaky") == "open"
        assert mock_fetch.await_count == 2

        # Third call during cooldown is skipped
        await stream_jackett_results_for_indexer("flaky", "q", queue, "cookie")
        assert mock_fetch.await_count == 2

    # Drain 3 error events; the third should indicate circuit open
    events = [await queue.get() for _ in range(3)]
    assert "circuit open" in events[2]["data"]["error"]

    # After cooldown, half-open probe succeeds and closes circuit
    await asyncio.sleep(0.06)
    with patch(
        "app.services.jackett_client.stream._fetch_results_from_jackett", new_callable=AsyncMock, return_value=[]
    ):
        await stream_jackett_results_for_indexer("flaky", "q", queue, "cookie")
    assert circuit_breaker.get_state("flaky") == "closed"


@pytest.mark.asyncio
async def test_transient_retry_retries_503_and_does_not_retry_404(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.0")
    reset_settings_cache()

    req = httpx.Request("GET", "https://jackett.test/api/v2.0/indexers/idx1/results")
    resp_503 = httpx.Response(503, request=req)
    resp_200 = MagicMock(status_code=200, is_redirect=False, history=[])
    resp_200.url = httpx.URL("https://jackett.test/api/v2.0/indexers/idx1/results")
    resp_200.headers = {"content-type": "application/json"}
    resp_200.content = json.dumps({"Results": [{"Title": "Recovered"}]}).encode("utf-8")

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=[resp_503, resp_200])

    results = await _fetch_results_from_jackett("idx1", "ubuntu", "cookie", client=mock_client)
    assert results == [{"Title": "Recovered"}]
    assert mock_client.get.await_count == 2

    # 404 must fail immediately without retry
    resp_404 = httpx.Response(404, request=req)
    mock_client_404 = MagicMock(spec=httpx.AsyncClient)
    mock_client_404.get = AsyncMock(return_value=resp_404)

    with pytest.raises(httpx.HTTPStatusError):
        await _fetch_results_from_jackett("idx1", "ubuntu", "cookie", client=mock_client_404)
    assert mock_client_404.get.await_count == 1


@pytest.mark.asyncio
async def test_html_error_responses_bypass_auth_refresh_and_retry_503(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.0")
    reset_settings_cache()
    set_jackett_cookie_in_cache("good_cookie")

    req = httpx.Request("GET", "https://jackett.test/api/v2.0/indexers/idx1/results")
    for status in (502, 503, 504, 500, 404):
        html_err = httpx.Response(
            status, headers={"content-type": "text/html; charset=utf-8"}, text="<html>err</html>", request=req
        )
        assert _is_auth_failure_response(html_err) is False

    # Genuine auth failures still return True
    assert (
        _is_auth_failure_response(
            httpx.Response(200, headers={"content-type": "text/html"}, text="<html>Login</html>", request=req)
        )
        is True
    )
    assert _is_auth_failure_response(httpx.Response(401, request=req)) is True
    assert _is_auth_failure_response(httpx.Response(403, request=req)) is True
    assert _is_auth_failure_response(httpx.Response(302, headers={"Location": "/UI/Login"}, request=req)) is True

    # 503 text/html preserves cached cookie and retries via _run_results_with_retries
    resp_503_html = httpx.Response(503, headers={"content-type": "text/html"}, text="<html>503</html>", request=req)
    resp_200 = httpx.Response(
        200, headers={"content-type": "application/json"}, json={"Results": [{"Title": "OK"}]}, request=req
    )
    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=[resp_503_html, resp_200])

    with patch("app.services.auth.retry.get_jackett_cookie_cached", new_callable=AsyncMock) as mock_refresh:
        results = await _fetch_results_from_jackett("idx1", "ubuntu", "good_cookie", client=mock_client)

    assert results == [{"Title": "OK"}]
    assert mock_client.get.await_count == 2
    mock_refresh.assert_not_awaited()
    assert get_jackett_cookie_from_cache() == "good_cookie"

    # 404 text/html raises HTTPStatusError immediately without refreshing cookie
    resp_404_html = httpx.Response(404, headers={"content-type": "text/html"}, text="<html>404</html>", request=req)
    mock_client_404 = MagicMock(spec=httpx.AsyncClient)
    mock_client_404.get = AsyncMock(return_value=resp_404_html)
    with (
        patch("app.services.auth.retry.get_jackett_cookie_cached", new_callable=AsyncMock) as mock_refresh_404,
        pytest.raises(httpx.HTTPStatusError),
    ):
        await _fetch_results_from_jackett("idx1", "ubuntu", "good_cookie", client=mock_client_404)
    mock_refresh_404.assert_not_awaited()
    assert mock_client_404.get.await_count == 1


@pytest.mark.asyncio
async def test_login_flow_fails_fast_on_non_2xx_and_applies_failure_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    # Step 1 returns 502 -> aborts after 1 GET and get_jackett_cookie returns None
    req = httpx.Request("GET", "https://jackett.test/UI/Dashboard")
    resp_502 = httpx.Response(502, request=req)
    mock_instance = MagicMock()
    mock_instance.get = AsyncMock(return_value=resp_502)

    with patch("app.services.auth.login.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value = mock_instance
        cookie = await get_jackett_cookie()

    assert cookie is None
    assert mock_instance.get.await_count == 1

    # 5 concurrent callers during outage run only 1 login attempt within cooldown
    monkeypatch.setenv("AUTH_FAILURE_COOLDOWN_SECONDS", "0.1")
    reset_settings_cache()
    reset_auth_failure_cooldown()
    login_attempts = 0

    async def failing_login(**_kwargs: Any) -> str | None:
        nonlocal login_attempts
        login_attempts += 1
        await asyncio.sleep(0.01)
        return None

    with patch("app.services.auth.coordination.get_jackett_cookie", side_effect=failing_login):
        results = await asyncio.gather(*[get_jackett_cookie_cached(force_refresh=True) for _ in range(5)])

    assert results == [None] * 5
    assert login_attempts == 1

    # After cooldown elapses, next caller runs fresh login and clears cooldown on success
    await asyncio.sleep(0.12)
    with patch(
        "app.services.auth.coordination.get_jackett_cookie", new_callable=AsyncMock, return_value="recovered"
    ) as mock_ok:
        recovered = await get_jackett_cookie_cached(force_refresh=True)

    assert recovered == "recovered"
    mock_ok.assert_awaited_once()
    assert get_jackett_cookie_from_cache() == "recovered"


@pytest.mark.asyncio
async def test_circuit_breaker_single_half_open_probe_cancellation_and_auth_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "0.05")
    reset_settings_cache()

    # Trip breaker to open
    circuit_breaker.record_failure("idx1")
    circuit_breaker.record_failure("idx1")
    assert circuit_breaker.get_state("idx1") == "open"

    # Wait for cooldown -> only 1 of 5 concurrent allow_request calls admitted
    await asyncio.sleep(0.06)
    admissions = [circuit_breaker.allow_request("idx1") for _ in range(5)]
    assert admissions == [True, False, False, False, False]

    # Release probe frees the slot
    circuit_breaker.release_probe("idx1")
    assert circuit_breaker.allow_request("idx1") is True
    assert circuit_breaker.allow_request("idx1") is False

    # Cancellation during half-open probe releases the probe slot
    circuit_breaker.release_probe("idx1")
    started = asyncio.Event()

    async def slow_fetch(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        started.set()
        await asyncio.sleep(10)
        return []

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    with patch("app.services.jackett_client.stream._fetch_results_from_jackett", side_effect=slow_fetch):
        task = asyncio.create_task(stream_jackett_results_for_indexer("idx1", "q", queue, "cookie"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    # Slot is released after cancellation
    assert circuit_breaker.allow_request("idx1") is True
    circuit_breaker.release_probe("idx1")

    # JackettAuthError leaves closed breakers closed and releases half-open probes
    with patch(
        "app.services.jackett_client.stream._fetch_results_from_jackett",
        new_callable=AsyncMock,
        side_effect=JackettAuthError("auth failed"),
    ):
        # Closed breaker stays closed after multiple auth errors
        await stream_jackett_results_for_indexer("healthy", "q", queue, "cookie")
        await stream_jackett_results_for_indexer("healthy", "q", queue, "cookie")
        await stream_jackett_results_for_indexer("healthy", "q", queue, "cookie")
        assert circuit_breaker.get_state("healthy") == "closed"
        assert circuit_breaker.get_status("healthy")["consecutive_failures"] == 0

        # Half-open probe releases slot without reopening
        await stream_jackett_results_for_indexer("idx1", "q", queue, "cookie")
        assert circuit_breaker.get_state("idx1") == "half_open"
        assert circuit_breaker.allow_request("idx1") is True


@pytest.mark.asyncio
async def test_force_probe_recovers_open_circuit_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "60.0")
    reset_settings_cache()

    circuit_breaker.record_failure("idx_open")
    assert circuit_breaker.get_state("idx_open") == "open"
    assert circuit_breaker.get_status("idx_open")["cooldown_remaining_s"] > 0.0

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    # Without force, request is skipped
    with patch("app.services.jackett_client.stream._fetch_results_from_jackett", new_callable=AsyncMock) as mock_fetch:
        await stream_jackett_results_for_indexer("idx_open", "ubuntu", queue, "cookie")
        mock_fetch.assert_not_awaited()

    err_event = await queue.get()
    assert err_event["type"] == "indexer_error"
    assert "circuit open" in err_event["data"]["error"]

    # With force=True, probes upstream and closes breaker on success
    with patch(
        "app.services.jackett_client.stream._fetch_results_from_jackett",
        new_callable=AsyncMock,
        return_value=[{"Title": "Recovered Torrent"}],
    ) as mock_fetch_ok:
        await stream_jackett_results_for_indexer("idx_open", "ubuntu", queue, "cookie", force=True)
        mock_fetch_ok.assert_awaited_once()

    assert circuit_breaker.get_state("idx_open") == "closed"
    assert circuit_breaker.get_status("idx_open")["consecutive_failures"] == 0
    res_event = await queue.get()
    assert res_event["type"] == "result"
    assert res_event["data"]["Title"] == "Recovered Torrent"


@pytest.mark.asyncio
async def test_fetch_indexers_data_transient_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.0")
    reset_settings_cache()

    req = httpx.Request("GET", "https://jackett.test/api/v2.0/indexers")
    resp_503 = httpx.Response(503, headers={"content-type": "text/html"}, text="<html>503</html>", request=req)
    resp_200 = httpx.Response(
        200,
        headers={"content-type": "application/json"},
        json=[{"id": "idx1", "configured": True}],
        request=req,
    )

    # Retries 503 and TimeoutException and succeeds
    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=[resp_503, httpx.TimeoutException("timeout"), resp_200])
    result = await fetch_indexers_data("cookie", client=mock_client)
    assert result == [{"id": "idx1", "configured": True}]
    assert mock_client.get.await_count == 3

    # Does NOT retry 404
    resp_404 = httpx.Response(404, request=req)
    mock_client_404 = MagicMock(spec=httpx.AsyncClient)
    mock_client_404.get = AsyncMock(return_value=resp_404)
    with pytest.raises(HTTPException) as exc_404:
        await fetch_indexers_data("cookie", client=mock_client_404)
    assert exc_404.value.status_code == 404
    assert mock_client_404.get.await_count == 1

    # Does NOT retry invalid JSON
    resp_bad_json = httpx.Response(200, headers={"content-type": "application/json"}, text="not-json", request=req)
    mock_client_bad = MagicMock(spec=httpx.AsyncClient)
    mock_client_bad.get = AsyncMock(return_value=resp_bad_json)
    with pytest.raises(HTTPException) as exc_bad:
        await fetch_indexers_data("cookie", client=mock_client_bad)
    assert exc_bad.value.status_code == 500
    assert mock_client_bad.get.await_count == 1


@pytest.mark.asyncio
async def test_fetch_results_forwards_category_query_params() -> None:
    req = httpx.Request("GET", "https://jackett.test/api/v2.0/indexers/idx1/results")
    resp_200 = httpx.Response(
        200,
        headers={"content-type": "application/json"},
        json={"Results": [{"Title": "Movie"}]},
        request=req,
    )
    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(return_value=resp_200)

    results = await _fetch_results_from_jackett(
        "idx1",
        "ubuntu",
        "cookie",
        client=mock_client,
        categories=["2000", "4000"],
    )
    assert results == [{"Title": "Movie"}]
    _, kwargs = mock_client.get.call_args
    assert kwargs["params"]["Category[]"] == ["2000", "4000"]


@pytest.mark.asyncio
async def test_managed_indexer_tasks_loads_capabilities_snapshot_once_via_to_thread() -> None:
    from app.api.streaming import managed_indexer_tasks
    from app.services.torznab import IndexerSearchCapabilities, StructuredSearchParams

    snapshot: dict[str, IndexerSearchCapabilities] = {
        "idx1": {"search": ["q"], "movie_search": ["imdbid", "q"], "tv_search": []},
        "idx2": {"search": ["q"], "movie_search": ["imdbid", "q"], "tv_search": []},
    }
    captured_snapshots: list[dict[str, IndexerSearchCapabilities] | None] = []

    async def fake_stream(
        indexer_id: str,
        query: str,
        queue: asyncio.Queue[dict[str, Any]],
        cookie: str,
        *,
        client: Any = None,
        categories: Any = None,
        structured: Any = None,
        capabilities_snapshot: dict[str, IndexerSearchCapabilities] | None = None,
    ) -> None:
        captured_snapshots.append(capabilities_snapshot)
        await queue.put({"type": "indexer_done", "indexer_id": indexer_id})

    with (
        patch(
            "app.api.streaming.queue.get_all_indexer_search_capabilities_from_cache",
            return_value=snapshot,
        ) as mock_get_all,
        patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=fake_stream),
    ):
        structured = StructuredSearchParams(search_type="movie", imdb_id="tt0468569")
        async with managed_indexer_tasks(["idx1", "idx2"], "", "cookie", 100, structured=structured) as results_queue:
            await results_queue.get()
            await results_queue.get()

    mock_get_all.assert_called_once()
    assert captured_snapshots == [snapshot, snapshot]


@pytest.mark.asyncio
async def test_fetch_structured_with_fallback_offloads_single_capability_lookup_for_direct_callers() -> None:
    from app.services.jackett_client.search import _fetch_structured_with_fallback
    from app.services.torznab import StructuredSearchParams

    req = httpx.Request("GET", "https://jackett.test/api/v2.0/indexers/idx1/results/torznab/api")
    xml_body = (
        b'<?xml version="1.0"?><rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">'
        b"<channel><item><title>Direct Hit</title></item></channel></rss>"
    )
    resp = httpx.Response(200, headers={"content-type": "application/rss+xml"}, content=xml_body, request=req)
    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(return_value=resp)

    to_thread_calls: list[Any] = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        to_thread_calls.append((func, args))
        return await real_to_thread(func, *args, **kwargs)

    with (
        patch("app.services.jackett_client.search.asyncio.to_thread", side_effect=spy_to_thread),
        patch(
            "app.services.jackett_client.search.get_indexer_search_capabilities_from_cache",
            return_value={"search": ["q"], "movie_search": ["imdbid", "q"], "tv_search": []},
        ),
    ):
        results = await _fetch_structured_with_fallback(
            "idx1",
            "",
            "cookie",
            StructuredSearchParams(search_type="movie", imdb_id="tt0468569"),
            client=mock_client,
        )

    assert len(results) == 1
    assert results[0]["Title"] == "Direct Hit"
    assert len(to_thread_calls) == 1


@pytest.mark.process_pool
@pytest.mark.asyncio
async def test_torznab_xml_process_pool_dispatches_large_payloads_and_preserves_custom_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pickle

    from app.services.jackett_client import (
        close_torznab_xml_pool,
        get_torznab_xml_pool,
        init_torznab_xml_pool,
    )
    from app.services.jackett_client.torznab_search import _fetch_torznab_once
    from app.services.torznab import TorznabParseError, TorznabUnsupportedError

    # Verify custom exceptions round-trip through pickle for ProcessPoolExecutor workers
    err = TorznabUnsupportedError("Function not supported", code="203", http_status=None)
    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, TorznabUnsupportedError)
    assert restored.code == "203"
    assert restored.is_function_level is True

    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "1")
    monkeypatch.setenv("TORZNAB_XML_PROCESS_POOL_MIN_BYTES", "16")
    reset_settings_cache()

    xml_ok = (
        b'<?xml version="1.0"?><rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">'
        b"<channel><item><title>Pool Parsed</title></item></channel></rss>"
    )
    xml_bad_dtd = (
        b'<?xml version="1.0"?><!DOCTYPE rss [<!ENTITY x "1">]>'
        b"<rss version='2.0'><channel><item><title>&x;</title></item></channel></rss>"
    )

    pool = init_torznab_xml_pool()
    assert pool is not None
    assert get_torznab_xml_pool() is pool
    try:
        req = httpx.Request("GET", "https://jackett.test/api/v2.0/indexers/idx1/results/torznab/api")
        mock_client = MagicMock(spec=httpx.AsyncClient)
        mock_client.get = AsyncMock(
            return_value=httpx.Response(200, headers={"content-type": "application/xml"}, content=xml_ok, request=req)
        )
        items = await _fetch_torznab_once(mock_client, str(req.url), "idx1", {"t": "movie"}, {}, "cookie")
        assert len(items) == 1
        assert items[0]["Title"] == "Pool Parsed"

        mock_client.get = AsyncMock(
            return_value=httpx.Response(
                200, headers={"content-type": "application/xml"}, content=xml_bad_dtd, request=req
            )
        )
        with pytest.raises(TorznabParseError, match="Unsafe XML declaration"):
            await _fetch_torznab_once(mock_client, str(req.url), "idx1", {"t": "movie"}, {}, "cookie")
    finally:
        close_torznab_xml_pool()
        assert get_torznab_xml_pool() is None


# ---------------------------------------------------------------------------
# Wave 9: Post-acquire indexer timeout, subcategory/tag parsing & browse mode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_queued_healthy_indexer_gets_full_retry_budget_after_slot_acquisition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_CONCURRENT_INDEXERS", "1")
    monkeypatch.setenv("INDEXER_TOTAL_TIMEOUT_SECONDS", "0.25")
    monkeypatch.setenv("INDEXER_REQUEST_TIMEOUT_SECONDS", "0.20")
    monkeypatch.setenv("SEARCH_DEADLINE_SECONDS", "3.0")
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.02")
    reset_settings_cache()
    reset_indexer_semaphore()

    slow_acquired = asyncio.Event()
    healthy_attempts = 0
    observed_timeouts: list[float] = []

    async def fake_get(url: str, **kwargs: Any) -> httpx.Response:
        nonlocal healthy_attempts
        req = httpx.Request("GET", url)
        if "/slow/" in url:
            slow_acquired.set()
            await asyncio.sleep(0.30)  # Longer than healthy's 0.25s active timeout!
            return httpx.Response(200, json={"Results": [{"Title": "Slow Hit"}]}, request=req)
        healthy_attempts += 1
        observed_timeouts.append(float(kwargs["timeout"]))
        if healthy_attempts == 1:
            return httpx.Response(503, text="Service Unavailable", request=req)
        return httpx.Response(200, json={"Results": [{"Title": "Healthy Retry Hit"}]}, request=req)

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=fake_get)
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    search_deadline = time.monotonic() + 3.0

    slow_task = asyncio.create_task(
        stream_jackett_results_for_indexer(
            "slow", "ubuntu", queue, "cookie", client=mock_client, search_deadline=search_deadline
        )
    )
    await slow_acquired.wait()
    healthy_task = asyncio.create_task(
        stream_jackett_results_for_indexer(
            "healthy", "ubuntu", queue, "cookie", client=mock_client, search_deadline=search_deadline
        )
    )
    await asyncio.gather(slow_task, healthy_task)

    assert healthy_attempts == 2
    assert circuit_breaker.get_status("healthy")["consecutive_failures"] == 0
    assert all(0.0 < t <= 0.20 for t in observed_timeouts)


@pytest.mark.asyncio
async def test_expired_queue_wait_makes_zero_http_calls_and_keeps_circuit_breaker_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_CONCURRENT_INDEXERS", "1")
    monkeypatch.setenv("INDEXER_TOTAL_TIMEOUT_SECONDS", "5.0")
    monkeypatch.setenv("INDEXER_REQUEST_TIMEOUT_SECONDS", "5.0")
    reset_settings_cache()
    reset_indexer_semaphore()

    sem = get_indexer_semaphore()
    await sem.acquire()
    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=AssertionError("client.get must not be called on queue timeout"))
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    try:
        short_deadline = time.monotonic() + 0.05
        await stream_jackett_results_for_indexer(
            "queued_idx",
            "ubuntu",
            queue,
            "cookie",
            client=mock_client,
            search_deadline=short_deadline,
        )
    finally:
        sem.release()

    mock_client.get.assert_not_awaited()
    assert circuit_breaker.get_status("queued_idx")["consecutive_failures"] == 0
    assert circuit_breaker.get_status("queued_idx")["circuit_state"] == "closed"
    event = await queue.get()
    assert event["type"] == "indexer_error"
    assert "slot" in str(event["data"]["error"]).lower()


@pytest.mark.asyncio
async def test_torznab_clamps_timeout_post_acquire_to_remaining_search_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.jackett_client.torznab_search import _fetch_torznab_results_from_jackett
    from app.services.torznab import StructuredSearchParams

    monkeypatch.setenv("MAX_CONCURRENT_INDEXERS", "1")
    monkeypatch.setenv("INDEXER_REQUEST_TIMEOUT_SECONDS", "30.0")
    monkeypatch.setenv("INDEXER_TOTAL_TIMEOUT_SECONDS", "60.0")
    reset_settings_cache()
    reset_indexer_semaphore()

    recorded_timeouts: list[float] = []
    xml_body = b'<?xml version="1.0"?><rss version="2.0"><channel><item><title>Movie Hit</title></item></channel></rss>'

    async def fake_get(url: str, **kwargs: Any) -> httpx.Response:
        recorded_timeouts.append(float(kwargs["timeout"]))
        return httpx.Response(
            200, content=xml_body, headers={"content-type": "application/xml"}, request=httpx.Request("GET", url)
        )

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=fake_get)

    sem = get_indexer_semaphore()
    await sem.acquire()

    async def release_soon() -> None:
        await asyncio.sleep(0.08)
        sem.release()

    releaser = asyncio.create_task(release_soon())
    try:
        tight_deadline = time.monotonic() + 0.30
        items = await _fetch_torznab_results_from_jackett(
            "idx1",
            "matrix",
            "cookie",
            StructuredSearchParams(search_type="movie", imdb_id="tt0133093"),
            client=mock_client,
            search_deadline=tight_deadline,
        )
    finally:
        await releaser

    assert len(items) == 1
    assert len(recorded_timeouts) == 1
    # Timeout was recomputed AFTER the 0.08s semaphore wait, so it must be well below 0.25s (not 30.0s)
    assert 0.0 < recorded_timeouts[0] < 0.25


def test_parse_subcategories_and_tags_and_queryless_browse_fallback() -> None:
    from app.services.jackett_client.indexers import _parse_indexer_subcategories, _parse_indexer_tags

    subs = _parse_indexer_subcategories(
        [
            {"ID": "100042", "Name": "Custom 4K Remux"},
            {"ID": "2045", "Name": "Movies/UHD"},
            {"ID": "2045", "Name": "Duplicate Ignored"},
            {"ID": "bad", "Name": "Invalid ID"},
        ]
    )
    assert subs == [
        {"id": 2045, "name": "Movies/UHD", "group": "Movies"},
        {"id": 100042, "name": "Custom 4K Remux", "group": "Other"},
    ]
    assert _parse_indexer_tags(["private", "4k", "private", "  "]) == ["4k", "private"]
    assert _parse_indexer_tags("anime, 4K, anime") == ["4K", "anime"]


@pytest.mark.asyncio
async def test_queryless_fetch_omits_query_param_and_falls_back_to_torznab_on_400() -> None:
    captured_params: list[dict[str, Any]] = []
    xml_body = (
        b'<?xml version="1.0"?><rss version="2.0"><channel><item><title>Latest Release</title></item></channel></rss>'
    )

    async def fake_get(url: str, **kwargs: Any) -> httpx.Response:
        params = dict(kwargs.get("params") or {})
        captured_params.append(params)
        req = httpx.Request("GET", url)
        if "/torznab/api" in url:
            return httpx.Response(200, content=xml_body, headers={"content-type": "application/xml"}, request=req)
        return httpx.Response(400, text="Query required", request=req)

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=fake_get)

    results = await _fetch_results_from_jackett("idx1", "", "cookie", client=mock_client, categories=["2000"])
    assert len(results) == 1
    assert results[0]["Title"] == "Latest Release"
    assert "Query" not in captured_params[0]
    assert captured_params[0]["Category[]"] == ["2000"]
    assert captured_params[1]["t"] == "search"
    assert "q" not in captured_params[1]
    assert captured_params[1]["cat"] == "2000"


@pytest.mark.asyncio
async def test_test_jackett_indexer_handles_ok_http_error_and_timeout() -> None:
    req = httpx.Request("POST", "https://jackett.test/api/v2.0/indexers/idx1/test")
    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=httpx.Response(200, json={"result": "ok"}, request=req))

    ok, latency_ms, err = await probe_jackett_indexer("idx1", "cookie", client=mock_client)
    assert ok is True
    assert latency_ms >= 0.0
    assert err is None

    mock_client.post = AsyncMock(
        return_value=httpx.Response(500, json={"error": "Failed at https://jackett.test?apikey=secret"}, request=req)
    )
    ok_fail, _, err_fail = await probe_jackett_indexer("idx1", "cookie", client=mock_client)
    assert ok_fail is False
    assert err_fail is not None

    mock_client.post = AsyncMock(side_effect=httpx.ReadTimeout("timed out"))
    ok_timeout, _, err_timeout = await probe_jackett_indexer("idx1", "cookie", client=mock_client)
    assert ok_timeout is False
    assert err_timeout == "Timeout testing upstream indexer"


# ---------------------------------------------------------------------------
# Wave 12: Decoupled shared Jackett login task with bounded caller wait
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tight_budget_caller_timeout_does_not_poison_cooldown_or_cancel_shared_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.auth import IndexerExecutionBudget
    from app.services.auth import coordination as auth_module
    from app.services.auth.retry import _request_with_auth_retry

    monkeypatch.setenv("AUTH_FAILURE_COOLDOWN_SECONDS", "5.0")
    monkeypatch.setenv("AUTH_LOGIN_TIMEOUT_SECONDS", "5.0")
    reset_settings_cache()
    reset_auth_failure_cooldown()
    set_jackett_cookie_in_cache("stale_cookie")

    login_calls = 0
    login_started = asyncio.Event()
    release_login = asyncio.Event()

    async def healthy_slow_login(*, deadline: float | None = None, **_kwargs: Any) -> str:
        nonlocal login_calls
        login_calls += 1
        assert deadline is not None
        # Shared login deadline must use AUTH_LOGIN_TIMEOUT_SECONDS, not Caller A's short budget.
        assert (deadline - time.monotonic()) > 1.0
        login_started.set()
        await asyncio.wait_for(release_login.wait(), timeout=5.0)
        return "fresh_shared_cookie"

    async def auth_challenge_handler(request: httpx.Request) -> httpx.Response:
        if "fresh_shared_cookie" in request.headers.get("Cookie", ""):
            return httpx.Response(200, json={"Results": [{"Title": "OK"}]}, request=request)
        return httpx.Response(401, text="Unauthorized", request=request)

    with patch("app.services.auth.coordination.get_jackett_cookie", side_effect=healthy_slow_login):
        # Caller A hits 401 with a short budget while shared login is gated on release_login.
        budget_a = IndexerExecutionBudget(total_timeout=0.05, search_deadline=time.monotonic() + 0.05)
        async with httpx.AsyncClient(transport=httpx.MockTransport(auth_challenge_handler)) as mock_client:
            with pytest.raises(JackettAuthError, match="Timed out refreshing Jackett cookie"):
                await asyncio.wait_for(
                    _request_with_auth_retry(
                        mock_client,
                        "GET",
                        "https://jackett.test/api/v2.0/indexers/slow/results",
                        {},
                        {"Cookie": "Jackett=stale_cookie"},
                        "stale_cookie",
                        timeout=5.0,
                        budget=budget_a,
                    ),
                    timeout=5.0,
                )

        assert login_started.is_set()
        # Caller A's timeout must NOT poison global cooldown.
        assert auth_module._last_auth_failure_time is None

        # Healthy Caller B joins the still-running shared login task and receives the fresh cookie.
        budget_b = IndexerExecutionBudget(total_timeout=5.0, search_deadline=time.monotonic() + 5.0)
        task_b = asyncio.create_task(
            get_jackett_cookie_cached(force_refresh=True, failed_cookie="stale_cookie", budget=budget_b)
        )
        await asyncio.sleep(0)
        release_login.set()
        cookie_b = await asyncio.wait_for(task_b, timeout=5.0)
        assert cookie_b == "fresh_shared_cookie"

    assert login_calls == 1
    assert auth_module._last_auth_failure_time is None
    assert get_jackett_cookie_from_cache() == "fresh_shared_cookie"

    # A subsequent caller passing the old failed_cookie gets the newer cached cookie immediately.
    with patch("app.services.auth.coordination.get_jackett_cookie", new_callable=AsyncMock) as mock_no_login:
        reused = await get_jackett_cookie_cached(force_refresh=True, failed_cookie="stale_cookie")
    assert reused == "fresh_shared_cookie"
    mock_no_login.assert_not_awaited()


@pytest.mark.asyncio
async def test_shared_login_task_own_timeout_triggers_cooldown_and_cleans_unobserved_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.auth import coordination as auth_module

    monkeypatch.setenv("AUTH_FAILURE_COOLDOWN_SECONDS", "5.0")
    monkeypatch.setenv("AUTH_LOGIN_TIMEOUT_SECONDS", "0.08")
    reset_settings_cache()
    reset_auth_failure_cooldown()

    login_calls = 0

    async def hung_login(*, deadline: float | None = None, **_kwargs: Any) -> str | None:
        nonlocal login_calls
        login_calls += 1
        await asyncio.sleep(1.0)
        return "too_late"

    with patch("app.services.auth.coordination.get_jackett_cookie", side_effect=hung_login):
        # Caller times out at 0.03s while shared login task times out at 0.08s.
        with pytest.raises(TimeoutError):
            await get_jackett_cookie_cached(force_refresh=True, timeout=0.03)
        assert auth_module._last_auth_failure_time is None

        # Wait for the shared login task to hit its own AUTH_LOGIN_TIMEOUT_SECONDS.
        await asyncio.sleep(0.10)
        assert auth_module._last_auth_failure_time is not None

        # Subsequent caller during cooldown skips duplicate login and returns None.
        during_cooldown = await get_jackett_cookie_cached(force_refresh=True, timeout=1.0)
        assert during_cooldown is None

    assert login_calls == 1

    # Verify reset_auth_failure_cooldown cancels any in-flight login task cleanly.
    reset_auth_failure_cooldown()
    monkeypatch.setenv("AUTH_LOGIN_TIMEOUT_SECONDS", "5.0")
    reset_settings_cache()

    started = asyncio.Event()
    cancelled = False

    async def cancellable_login(**_kwargs: Any) -> str | None:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.sleep(5.0)
            return "never"
        except asyncio.CancelledError:
            cancelled = True
            raise

    with patch("app.services.auth.coordination.get_jackett_cookie", side_effect=cancellable_login):
        with pytest.raises(TimeoutError):
            await get_jackett_cookie_cached(force_refresh=True, timeout=0.02)
        await started.wait()
        task_ref = auth_module._in_flight_login_task
        assert task_ref is not None
        reset_auth_failure_cooldown()
        assert auth_module._in_flight_login_task is None
        with pytest.raises(asyncio.CancelledError):
            await task_ref

    assert cancelled is True
    assert auth_module._last_auth_failure_time is None
