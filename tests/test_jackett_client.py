import asyncio
import json
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

from app.services.cache import (
    clear_jackett_cookie_cache,
    get_jackett_cookie_from_cache,
    set_jackett_cookie_in_cache,
)
from app.services.jackett_client import (
    JackettAuthError,
    _fetch_results_from_jackett,
    _is_auth_failure_response,
    _parse_indexer_categories,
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


@pytest.mark.asyncio
async def test_http_client_verify_true():
    with patch("app.services.jackett_client.httpx.AsyncClient") as mock_client:
        mock_instance = MagicMock()
        mock_response = MagicMock(status_code=200, is_redirect=False)
        mock_instance.cookies.get.return_value = "dummy_cookie"

        async def mock_get(*args, **kwargs):
            return mock_response

        mock_instance.get = mock_get
        mock_client.return_value.__aenter__.return_value = mock_instance

        await get_jackett_cookie()

        mock_client.assert_called_with(follow_redirects=True, verify=True)


@pytest.mark.asyncio
async def test_async_http_client_verify_true():
    with patch("app.services.jackett_client.httpx.AsyncClient") as mock_client:
        mock_instance = MagicMock()
        mock_response = MagicMock(status_code=200, is_redirect=False, is_error=False, history=[])
        mock_response.url = httpx.URL("https://search.pikpak-plus.com/api/v2.0/indexers")
        mock_response.headers = {"content-type": "application/json"}
        mock_response.json.return_value = [{"id": "1", "configured": True}]

        async def mock_get(*args, **kwargs):
            return mock_response

        mock_instance.get = mock_get
        mock_client.return_value.__aenter__.return_value = mock_instance

        await fetch_indexers_data("dummy_cookie")

        mock_client.assert_called_with(timeout=30.0, follow_redirects=True, verify=True)


@pytest.mark.asyncio
async def test_fetch_indexers_data_expired_cookie_reauth_and_retry():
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
    stale_response.text = "<!DOCTYPE html><html>Dashboard</html>"
    stale_response.json.side_effect = json.JSONDecodeError("Expecting value", "<!DOCTYPE html>", 0)

    fresh_response = MagicMock(status_code=200, is_redirect=False, is_error=False)
    fresh_response.url = httpx.URL("https://search.pikpak-plus.com/api/v2.0/indexers")
    fresh_response.headers = {"content-type": "application/json"}
    fresh_response.history = []
    fresh_response.json.return_value = [{"id": "0magnet", "configured": True}]

    call_count = 0

    async def mock_get(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return stale_response
        return fresh_response

    mock_instance = MagicMock()
    mock_instance.get = mock_get

    with (
        patch("app.services.jackett_client.httpx.AsyncClient") as mock_client,
        patch("app.services.jackett_client.get_jackett_cookie_cached", new_callable=AsyncMock) as mock_get_cookie,
    ):
        mock_client.return_value.__aenter__.return_value = mock_instance
        mock_get_cookie.return_value = "new_fresh_cookie"

        result = await fetch_indexers_data("stale_cookie")

        assert result == [{"id": "0magnet", "configured": True}]
        assert call_count == 2
        mock_get_cookie.assert_called_with(force_refresh=True, failed_cookie="stale_cookie")


@pytest.mark.asyncio
async def test_fetch_indexers_data_html_decode_error_after_retry():
    bad_response = MagicMock(status_code=200, is_redirect=False, is_error=False, history=[])
    bad_response.url = httpx.URL("https://search.pikpak-plus.com/api/v2.0/indexers")
    bad_response.headers = {"content-type": "text/plain"}
    bad_response.json.side_effect = json.JSONDecodeError("Expecting value", "bad_response", 0)

    mock_instance = MagicMock()
    mock_instance.get = AsyncMock(return_value=bad_response)

    with patch("app.services.jackett_client.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value = mock_instance

        with pytest.raises(HTTPException) as exc_info:
            await fetch_indexers_data("dummy_cookie")

        assert exc_info.value.status_code == 500
        assert "Invalid response format" in exc_info.value.detail


@pytest.mark.asyncio
async def test_clear_jackett_cookie_cache():
    set_jackett_cookie_in_cache("sample_cookie_val")
    assert get_jackett_cookie_from_cache() == "sample_cookie_val"

    clear_jackett_cookie_cache()
    assert get_jackett_cookie_from_cache() is None


@pytest.mark.asyncio
async def test_get_jackett_cookie_cached_force_refresh():
    set_jackett_cookie_in_cache("existing_cookie")

    with patch("app.services.jackett_client.get_jackett_cookie", new_callable=AsyncMock) as mock_login:
        mock_login.return_value = "refreshed_cookie"

        cached = await get_jackett_cookie_cached(force_refresh=False)
        assert cached == "existing_cookie"
        mock_login.assert_not_called()

        refreshed = await get_jackett_cookie_cached(force_refresh=True)
        assert refreshed == "refreshed_cookie"
        mock_login.assert_called_once()
        assert get_jackett_cookie_from_cache() == "refreshed_cookie"


@pytest.mark.asyncio
async def test_fetch_results_from_jackett_expired_cookie_retry():
    auth_redirect = MagicMock(status_code=302, is_redirect=True, history=[])
    auth_redirect.url = httpx.URL("https://search.pikpak-plus.com/UI/Login")
    auth_redirect.headers = {"location": "https://search.pikpak-plus.com/UI/Login"}

    success_resp = MagicMock(status_code=200, is_redirect=False, is_error=False, history=[])
    success_resp.url = httpx.URL("https://search.pikpak-plus.com/api/v2.0/indexers/0magnet/results")
    success_resp.headers = {"content-type": "application/json"}
    success_resp.json.return_value = {"Results": [{"Title": "Test Torrent"}]}

    call_count = 0

    async def mock_get(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return auth_redirect
        return success_resp

    mock_instance = MagicMock()
    mock_instance.get = mock_get

    with (
        patch("app.services.jackett_client.httpx.AsyncClient") as mock_client,
        patch("app.services.jackett_client.get_jackett_cookie_cached", new_callable=AsyncMock) as mock_get_cookie,
    ):
        mock_client.return_value.__aenter__.return_value = mock_instance
        mock_get_cookie.return_value = "brand_new_cookie"

        results = await _fetch_results_from_jackett("0magnet", "test query", "old_cookie")

        assert len(results) == 1
        assert results[0]["Title"] == "Test Torrent"
        assert call_count == 2


def test_parse_indexer_categories_normalizes_sorts_and_deduplicates():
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


def test_parse_indexer_categories_handles_invalid_caps():
    assert _parse_indexer_categories(None) == []
    assert _parse_indexer_categories("not-a-list") == []
    assert _parse_indexer_categories([]) == []


@pytest.mark.asyncio
async def test_get_detailed_configured_indexers_includes_categories():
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

    with patch("app.services.jackett_client.fetch_indexers_data", return_value=sample_indexers):
        result = await get_detailed_configured_indexers("dummy_cookie")

    assert result == [
        {
            "id": "1337x",
            "name": "1337x",
            "type": "public",
            "last_error": "",
            "site_link": "https://1337x.to/",
            "categories": ["Movies", "TV"],
        }
    ]


@pytest.mark.asyncio
async def test_get_detailed_configured_indexers_sanitizes_site_link_and_preserves_metadata():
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

    with patch("app.services.jackett_client.fetch_indexers_data", return_value=sample_indexers):
        result = await get_detailed_configured_indexers("dummy_cookie")

    assert result == [
        {
            "id": "private_idx",
            "name": "Private Tracker",
            "type": "private",
            "last_error": "Connection timed out",
            "site_link": "",
            "categories": ["Movies"],
        }
    ]


@pytest.mark.asyncio
async def test_errors_redact_api_key_and_internal_url(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    canary_key = "CANARY_SECRET_KEY_12345"
    canary_url = "https://internal-jackett.local:9117"
    monkeypatch.setenv("API_KEY", canary_key)
    monkeypatch.setenv("JACKETT_API_URL", canary_url)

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
        patch("app.services.jackett_client._fetch_results_from_jackett", new_callable=AsyncMock, side_effect=status_err),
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
        patch("app.services.jackett_client.httpx.AsyncClient") as mock_client,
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
async def test_cookie_refresh_coalescing_under_10_concurrent_auth_failures():
    set_jackett_cookie_in_cache("expired_cookie")
    login_calls = 0

    async def slow_login() -> str:
        nonlocal login_calls
        login_calls += 1
        await asyncio.sleep(0.05)
        return "fresh_coalesced_cookie"

    async def mock_get(url: str, *, params=None, headers=None, timeout=None):
        cookie_hdr = (headers or {}).get("Cookie", "")
        if "expired_cookie" in cookie_hdr:
            resp = MagicMock(status_code=401, is_redirect=False, history=[])
            resp.url = httpx.URL("https://jackett.test/UI/Login")
            resp.headers = {"content-type": "text/html"}
            return resp
        resp = MagicMock(status_code=200, is_redirect=False, history=[])
        resp.url = httpx.URL(url)
        resp.headers = {"content-type": "application/json"}
        resp.json.return_value = {"Results": [{"Title": "Coalesced Result"}]}
        return resp

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = mock_get

    with patch("app.services.jackett_client.get_jackett_cookie", side_effect=slow_login):
        tasks = [
            _fetch_results_from_jackett(f"idx{i}", "ubuntu", "expired_cookie", client=mock_client)
            for i in range(10)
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
async def test_fetch_results_raises_auth_error_on_none_cookie_and_post_retry_auth_failure():
    auth_fail = MagicMock(status_code=200, is_redirect=False, history=[])
    auth_fail.url = httpx.URL("https://jackett.test/UI/Login")
    auth_fail.headers = {"content-type": "text/html"}

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(return_value=auth_fail)

    # Case 1: cookie refresh returns None
    with patch("app.services.jackett_client.get_jackett_cookie_cached", new_callable=AsyncMock, return_value=None):
        with pytest.raises(JackettAuthError):
            await _fetch_results_from_jackett("idx1", "ubuntu", "old_cookie", client=mock_client)

    # Case 2: retry still returns HTML login page
    with patch(
        "app.services.jackett_client.get_jackett_cookie_cached",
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
async def test_stream_insecure_url_emits_terminal_indexer_error_immediately(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JACKETT_API_URL", "http://public.example.com")
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    await stream_jackett_results_for_indexer("idx1", "ubuntu", queue, "cookie")

    event = queue.get_nowait()
    assert event["type"] == "indexer_error"
    assert event["indexer_id"] == "idx1"
    assert "Insecure JACKETT_API_URL" in event["data"]["error"]


@pytest.mark.asyncio
async def test_shared_http_client_pooling_reuses_client():
    shared = init_http_client()
    try:
        success_resp = MagicMock(status_code=200, is_redirect=False, history=[])
        success_resp.url = httpx.URL("https://jackett.test/api/v2.0/indexers")
        success_resp.headers = {"content-type": "application/json"}
        success_resp.json.return_value = [{"id": "idx1", "configured": True}]

        with (
            patch.object(shared, "get", new_callable=AsyncMock, return_value=success_resp) as mock_get,
            patch("app.services.jackett_client.httpx.AsyncClient") as mock_ctor,
        ):
            data = await fetch_indexers_data("cookie")
            assert data == [{"id": "idx1", "configured": True}]
            mock_get.assert_awaited_once()
            mock_ctor.assert_not_called()
    finally:
        await close_http_client()


@pytest.mark.asyncio
async def test_semaphore_caps_concurrent_indexer_requests(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MAX_CONCURRENT_INDEXERS", "2")
    active = 0
    max_active = 0

    async def tracked_fetch(indexer_id: str, query: str, cookie: str, client=None):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.03)
        active -= 1
        return []

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    with patch("app.services.jackett_client._fetch_results_from_jackett", side_effect=tracked_fetch):
        await asyncio.gather(
            *[stream_jackett_results_for_indexer(f"idx{i}", "q", queue, "cookie") for i in range(6)]
        )

    assert max_active <= 2


@pytest.mark.asyncio
async def test_circuit_breaker_opens_skips_and_recovers(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "0.05")

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    with patch(
        "app.services.jackett_client._fetch_results_from_jackett",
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
    with patch("app.services.jackett_client._fetch_results_from_jackett", new_callable=AsyncMock, return_value=[]):
        await stream_jackett_results_for_indexer("flaky", "q", queue, "cookie")
    assert circuit_breaker.get_state("flaky") == "closed"


@pytest.mark.asyncio
async def test_transient_retry_retries_503_and_does_not_retry_404(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.0")

    req = httpx.Request("GET", "https://jackett.test/api/v2.0/indexers/idx1/results")
    resp_503 = httpx.Response(503, request=req)
    resp_200 = MagicMock(status_code=200, is_redirect=False, history=[])
    resp_200.url = httpx.URL("https://jackett.test/api/v2.0/indexers/idx1/results")
    resp_200.headers = {"content-type": "application/json"}
    resp_200.json.return_value = {"Results": [{"Title": "Recovered"}]}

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
async def test_html_error_responses_bypass_auth_refresh_and_retry_503(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.0")
    set_jackett_cookie_in_cache("good_cookie")

    req = httpx.Request("GET", "https://jackett.test/api/v2.0/indexers/idx1/results")
    for status in (502, 503, 504, 500, 404):
        html_err = httpx.Response(status, headers={"content-type": "text/html; charset=utf-8"}, text="<html>err</html>", request=req)
        assert _is_auth_failure_response(html_err) is False

    # Genuine auth failures still return True
    assert _is_auth_failure_response(httpx.Response(200, headers={"content-type": "text/html"}, text="<html>Login</html>", request=req)) is True
    assert _is_auth_failure_response(httpx.Response(401, request=req)) is True
    assert _is_auth_failure_response(httpx.Response(403, request=req)) is True
    assert _is_auth_failure_response(httpx.Response(302, headers={"Location": "/UI/Login"}, request=req)) is True

    # 503 text/html preserves cached cookie and retries via _run_with_retries
    resp_503_html = httpx.Response(503, headers={"content-type": "text/html"}, text="<html>503</html>", request=req)
    resp_200 = httpx.Response(200, headers={"content-type": "application/json"}, json={"Results": [{"Title": "OK"}]}, request=req)
    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=[resp_503_html, resp_200])

    with patch("app.services.jackett_client.get_jackett_cookie_cached", new_callable=AsyncMock) as mock_refresh:
        results = await _fetch_results_from_jackett("idx1", "ubuntu", "good_cookie", client=mock_client)

    assert results == [{"Title": "OK"}]
    assert mock_client.get.await_count == 2
    mock_refresh.assert_not_awaited()
    assert get_jackett_cookie_from_cache() == "good_cookie"

    # 404 text/html raises HTTPStatusError immediately without refreshing cookie
    resp_404_html = httpx.Response(404, headers={"content-type": "text/html"}, text="<html>404</html>", request=req)
    mock_client_404 = MagicMock(spec=httpx.AsyncClient)
    mock_client_404.get = AsyncMock(return_value=resp_404_html)
    with patch("app.services.jackett_client.get_jackett_cookie_cached", new_callable=AsyncMock) as mock_refresh_404:
        with pytest.raises(httpx.HTTPStatusError):
            await _fetch_results_from_jackett("idx1", "ubuntu", "good_cookie", client=mock_client_404)
    mock_refresh_404.assert_not_awaited()
    assert mock_client_404.get.await_count == 1


@pytest.mark.asyncio
async def test_login_flow_fails_fast_on_non_2xx_and_applies_failure_cooldown(monkeypatch: pytest.MonkeyPatch):
    # Step 1 returns 502 -> aborts after 1 GET and get_jackett_cookie returns None
    req = httpx.Request("GET", "https://jackett.test/UI/Dashboard")
    resp_502 = httpx.Response(502, request=req)
    mock_instance = MagicMock()
    mock_instance.get = AsyncMock(return_value=resp_502)

    with patch("app.services.jackett_client.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value = mock_instance
        cookie = await get_jackett_cookie()

    assert cookie is None
    assert mock_instance.get.await_count == 1

    # 5 concurrent callers during outage run only 1 login attempt within cooldown
    monkeypatch.setenv("AUTH_FAILURE_COOLDOWN_SECONDS", "0.1")
    reset_auth_failure_cooldown()
    login_attempts = 0

    async def failing_login() -> str | None:
        nonlocal login_attempts
        login_attempts += 1
        await asyncio.sleep(0.01)
        return None

    with patch("app.services.jackett_client.get_jackett_cookie", side_effect=failing_login):
        results = await asyncio.gather(*[get_jackett_cookie_cached(force_refresh=True) for _ in range(5)])

    assert results == [None] * 5
    assert login_attempts == 1

    # After cooldown elapses, next caller runs fresh login and clears cooldown on success
    await asyncio.sleep(0.12)
    with patch("app.services.jackett_client.get_jackett_cookie", new_callable=AsyncMock, return_value="recovered") as mock_ok:
        recovered = await get_jackett_cookie_cached(force_refresh=True)

    assert recovered == "recovered"
    mock_ok.assert_awaited_once()
    assert get_jackett_cookie_from_cache() == "recovered"


@pytest.mark.asyncio
async def test_circuit_breaker_single_half_open_probe_cancellation_and_auth_isolation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "0.05")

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
    with patch("app.services.jackett_client._fetch_results_from_jackett", side_effect=slow_fetch):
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
        "app.services.jackett_client._fetch_results_from_jackett",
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
async def test_force_probe_recovers_open_circuit_breaker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "60.0")

    circuit_breaker.record_failure("idx_open")
    assert circuit_breaker.get_state("idx_open") == "open"
    assert circuit_breaker.get_status("idx_open")["cooldown_remaining_s"] > 0.0

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    # Without force, request is skipped
    with patch("app.services.jackett_client._fetch_results_from_jackett", new_callable=AsyncMock) as mock_fetch:
        await stream_jackett_results_for_indexer("idx_open", "ubuntu", queue, "cookie")
        mock_fetch.assert_not_awaited()

    err_event = await queue.get()
    assert err_event["type"] == "indexer_error"
    assert "circuit open" in err_event["data"]["error"]

    # With force=True, probes upstream and closes breaker on success
    with patch(
        "app.services.jackett_client._fetch_results_from_jackett",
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
async def test_fetch_indexers_data_transient_retries(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.0")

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
async def test_fetch_results_forwards_category_query_params():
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
