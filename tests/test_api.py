import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api import (
    app,
    build_cors_config,
    create_app,
    ensure_jackett_auth_and_indexers,
    event_generator,
    format_sse_event,
    load_detailed_indexers,
    multiple_indexers_event_generator,
    process_results_queue,
    single_indexer_event_generator,
)
from app.services import cache as cache_module
from tests.conftest import TEST_APP_AUTH_TOKEN

client = TestClient(app)
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}


def _parse_sse_events(raw_events: list[str]) -> list[tuple[str | None, str]]:
    parsed: list[tuple[str | None, str]] = []
    for frame in raw_events:
        event_name: str | None = None
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: ") :])
        parsed.append((event_name, "\n".join(data_lines)))
    return parsed


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["version"] == "2.1.0"
    assert "/search" in data["endpoints"]
    assert "/indexers" in data["endpoints"]
    assert "/health" in data["endpoints"]


def test_health_endpoint_unauthenticated():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_get_indexers_from_cache():
    cached_indexers = [
        {"id": "indexer1", "site_link": "https://indexer1.com", "categories": ["Movies"]},
        {"id": "indexer2", "site_link": "https://indexer2.com", "categories": ["TV"]},
    ]
    with patch(
        "app.api.get_detailed_configured_indexers_from_cache",
        return_value=cached_indexers,
    ):
        response = client.get("/indexers", headers=AUTH_HEADERS)
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert data["indexers"] == cached_indexers


def test_get_indexers_fetch_when_cache_empty():
    fetched_indexers = [{"id": "fresh_indexer", "site_link": "https://fresh.com", "categories": []}]
    with (
        patch("app.api.get_detailed_configured_indexers_from_cache", return_value=None),
        patch("app.api.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="valid_cookie"),
        patch("app.api.get_detailed_configured_indexers", new_callable=AsyncMock, return_value=fetched_indexers),
        patch("app.api.set_detailed_configured_indexers_in_cache") as mock_set_detailed,
        patch("app.api.set_configured_indexers_in_cache") as mock_set_simple,
    ):
        response = client.get("/indexers", headers=AUTH_HEADERS)
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["indexers"] == fetched_indexers
        mock_set_detailed.assert_called_once_with(fetched_indexers)
        mock_set_simple.assert_called_once_with(["fresh_indexer"])


def test_search_requires_query():
    response = client.get("/search?query=", headers=AUTH_HEADERS)
    assert response.status_code == 400
    assert "Query parameter is required" in response.json()["detail"]


def test_search_single_indexer_validation():
    response = client.get("/search/%20?query=ubuntu", headers=AUTH_HEADERS)
    assert response.status_code == 400
    assert "Indexer ID is required" in response.json()["detail"]

    response2 = client.get("/search/indexer1?query=%20", headers=AUTH_HEADERS)
    assert response2.status_code == 400
    assert "Query parameter is required" in response2.json()["detail"]


def test_search_multiple_validation():
    response = client.post("/search/multiple?query=ubuntu", json={"indexer_ids": []}, headers=AUTH_HEADERS)
    assert response.status_code == 422

    response2 = client.post("/search/multiple?query=%20", json={"indexer_ids": ["idx1"]}, headers=AUTH_HEADERS)
    assert response2.status_code == 400
    assert "Query parameter is required" in response2.json()["detail"]

    response3 = client.post("/search/multiple?query=ubuntu", json={"indexer_ids": ["  ", ""]}, headers=AUTH_HEADERS)
    assert response3.status_code == 400
    assert "At least one valid indexer ID is required" in response3.json()["detail"]


def test_get_indexers_returns_cached_categories():
    cached = [
        {
            "id": "1337x",
            "site_link": "https://1337x.to/",
            "categories": ["Movies"],
        }
    ]

    with patch("app.api.get_detailed_configured_indexers_from_cache", return_value=cached):
        response = client.get("/indexers", headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert response.json() == {"indexers": cached, "total": 1}


def test_get_indexers_refresh_bypasses_cache():
    fresh = [
        {
            "id": "yts",
            "site_link": "https://yts.mx/",
            "categories": ["Movies"],
        }
    ]

    with (
        patch("app.api.get_detailed_configured_indexers_from_cache") as mock_get_cache,
        patch("app.api.get_jackett_cookie_cached", new=AsyncMock(return_value="cookie")),
        patch("app.api.get_detailed_configured_indexers", new=AsyncMock(return_value=fresh)),
        patch("app.api.set_detailed_configured_indexers_in_cache") as mock_set_cache,
        patch("app.api.set_configured_indexers_in_cache") as mock_set_simple,
    ):
        response = client.get("/indexers?refresh=true", headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert response.json() == {"indexers": fresh, "total": 1}
    mock_get_cache.assert_not_called()
    mock_set_cache.assert_called_once_with(fresh)
    mock_set_simple.assert_called_once_with(["yts"])


def test_root_documents_categories():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "categories" in data["endpoints"]["/indexers"]
    assert "categories" in data["enhancements"]["indexers_endpoint"]


def test_auth_rejects_unauthenticated_and_invalid_tokens():
    endpoints = [
        ("GET", "/indexers", None),
        ("GET", "/indexers?refresh=true", None),
        ("GET", "/search?query=canary", None),
        ("GET", "/search/idx1?query=canary", None),
        ("POST", "/search/multiple?query=canary", {"indexer_ids": ["idx1"]}),
    ]

    with patch("app.api.get_jackett_cookie_cached", new_callable=AsyncMock) as mock_cookie:
        for method, path, body in endpoints:
            resp_no_auth = client.request(method, path, json=body)
            assert resp_no_auth.status_code == 401

            resp_bad_auth = client.request(
                method,
                path,
                json=body,
                headers={"Authorization": "Bearer wrong-token"},
            )
            assert resp_bad_auth.status_code == 401

        mock_cookie.assert_not_awaited()


def test_auth_fails_closed_when_token_unset(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APP_AUTH_TOKEN", "")
    resp = client.get("/indexers", headers=AUTH_HEADERS)
    assert resp.status_code == 503


def test_cors_blocks_untrusted_origin_and_allows_explicit_origin(monkeypatch: pytest.MonkeyPatch):
    # Default (unset): untrusted origin is not reflected
    untrusted_origin = "https://canary-origin.example"
    default_client = TestClient(create_app())
    resp = default_client.get("/health", headers={"Origin": untrusted_origin})
    assert resp.headers.get("access-control-allow-origin") != untrusted_origin
    assert resp.headers.get("access-control-allow-credentials") != "true"

    # Explicit allowlist
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "http://localhost:5173, https://search.example.com")
    monkeypatch.setenv("CORS_ALLOW_CREDENTIALS", "false")
    configured_client = TestClient(create_app())

    allowed = configured_client.options(
        "/search/multiple",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert allowed.headers.get("access-control-allow-credentials") != "true"

    blocked = configured_client.get("/health", headers={"Origin": untrusted_origin})
    assert blocked.headers.get("access-control-allow-origin") is None

    # Wildcard + credentials fails fast
    with pytest.raises(ValueError, match="CORS_ALLOW_CREDENTIALS"):
        build_cors_config("*", allow_credentials=True)


def test_format_sse_event_prevents_frame_injection():
    frame = format_sse_event("line1\r\nevent: injected\ndata: evil\rline3", event="indexer_error")
    assert frame == (
        "event: indexer_error\n"
        "data: line1\n"
        "data: event: injected\n"
        "data: data: evil\n"
        "data: line3\n\n"
    )
    with pytest.raises(ValueError):
        format_sse_event("payload", event="bad\nevent")


def test_strict_indexer_id_and_fanout_validation():
    # Newline / invalid chars in single indexer path
    resp = client.get("/search/idx1%0Aevent:evil?query=ubuntu", headers=AUTH_HEADERS)
    assert resp.status_code == 400

    # Invalid chars in multiple indexer body
    resp2 = client.post(
        "/search/multiple?query=ubuntu",
        json={"indexer_ids": ["idx1\nevent:evil"]},
        headers=AUTH_HEADERS,
    )
    assert resp2.status_code == 400

    # Oversized indexer_ids list (> 100) rejected with 422
    resp3 = client.post(
        "/search/multiple?query=ubuntu",
        json={"indexer_ids": [f"idx-{i}" for i in range(150)]},
        headers=AUTH_HEADERS,
    )
    assert resp3.status_code == 422

    # Oversized query rejected with 400
    resp4 = client.get(f"/search?query={'a' * 600}", headers=AUTH_HEADERS)
    assert resp4.status_code == 400


@pytest.mark.asyncio
async def test_sse_generators_cancel_all_tasks_on_aclose():
    started = 0
    cancelled = 0

    async def hanging_stream(indexer_id: str, query: str, queue: asyncio.Queue[dict[str, Any]], cookie: str):
        nonlocal started, cancelled
        started += 1
        await queue.put({"type": "result", "indexer_id": indexer_id, "data": {"Title": f"T-{indexer_id}"}})
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled += 1
            raise

    with (
        patch(
            "app.api.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"idx1", "idx2", "idx3"}),
        ),
        patch("app.api.stream_jackett_results_for_indexer", side_effect=hanging_stream),
    ):
        # 1. event_generator
        gen1 = event_generator("ubuntu")
        first = await anext(gen1)
        assert first.startswith("data: ")
        await gen1.aclose()
        assert cancelled == started

        # 2. multiple_indexers_event_generator
        started = cancelled = 0
        gen2 = multiple_indexers_event_generator(["idx1", "idx2"], "ubuntu")
        first2 = await anext(gen2)
        assert first2.startswith("data: ")
        await gen2.aclose()
        assert cancelled == started

        # 3. single_indexer_event_generator
        started = cancelled = 0
        gen3 = single_indexer_event_generator("idx1", "ubuntu")
        first3 = await anext(gen3)
        assert first3.startswith("data: ")
        await gen3.aclose()
        assert cancelled == started


@pytest.mark.asyncio
async def test_process_results_queue_enforces_total_deadline_and_isolates_malformed_items():
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    # Malformed non-dict item + integer InfoHash item + valid item + completion
    await queue.put({"type": "result", "indexer_id": "idx1", "data": "not-a-dict"})
    await queue.put(
        {
            "type": "result",
            "indexer_id": "idx1",
            "data": {"Title": "Int Hash", "InfoHash": 12345, "Link": "https://a.test/1.torrent", "Year": 2024},
        }
    )
    await queue.put(
        {
            "type": "result",
            "indexer_id": "idx1",
            "data": {"Title": "Healthy", "InfoHash": "abc", "Link": "https://a.test/2.torrent", "Year": 2025},
        }
    )
    await queue.put({"type": "indexer_complete", "indexer_id": "idx1", "data": None})

    emitted: list[str] = []
    stats: dict[str, Any] = {}
    async for ev in process_results_queue(queue, {"idx1"}):
        if isinstance(ev, dict):
            stats = ev
        else:
            emitted.append(ev)

    assert stats["results_streamed"] == 2
    assert stats["completed"] == {"idx1"}

    # Test bounded total deadline with trickling items
    trickle_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def trickle_producer() -> None:
        for i in range(20):
            await asyncio.sleep(0.03)
            await trickle_queue.put({"type": "result", "indexer_id": "slow", "data": {"Title": f"Item {i}"}})

    producer = asyncio.create_task(trickle_producer())
    try:
        deadline_stats: dict[str, Any] = {}
        async for ev in process_results_queue(trickle_queue, {"slow"}, deadline_seconds=0.1):
            if isinstance(ev, dict):
                deadline_stats = ev
        assert "slow" in deadline_stats["failed"]
    finally:
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)


@pytest.mark.asyncio
async def test_unified_search_complete_payload_and_multiple_deduplication():
    async def fake_stream(indexer_id: str, query: str, queue: asyncio.Queue[dict[str, Any]], cookie: str):
        await queue.put(
            {
                "type": "result",
                "indexer_id": indexer_id,
                "data": {"Title": f"Torrent from {indexer_id}", "InfoHash": "SAMEHASH" if indexer_id == "idx1" else "samehash", "Year": 2024},
            }
        )
        await queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    with (
        patch(
            "app.api.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"idx1", "idx2"}),
        ),
        patch("app.api.stream_jackett_results_for_indexer", side_effect=fake_stream),
    ):
        # 1. All-indexer /search
        ev_all = _parse_sse_events([e async for e in event_generator("ubuntu")])
        complete_all = json.loads([d for name, d in ev_all if name == "search_complete"][0])
        assert set(complete_all.keys()) == {"completed", "failed", "results_count"}
        assert complete_all["results_count"] == 1  # deduplicated

        # 2. Multi-indexer /search/multiple (also deduplicates case-insensitively!)
        ev_multi = _parse_sse_events([e async for e in multiple_indexers_event_generator(["idx1", "idx2", "missing"], "ubuntu")])
        complete_multi = json.loads([d for name, d in ev_multi if name == "search_complete"][0])
        assert set(complete_multi.keys()) == {"completed", "failed", "results_count"}
        assert complete_multi["results_count"] == 1
        assert complete_multi["failed"] == ["missing"]

        # 3. Single-indexer /search/{indexer_id}
        ev_single = _parse_sse_events([e async for e in single_indexer_event_generator("idx1", "ubuntu")])
        complete_single = json.loads([d for name, d in ev_single if name == "search_complete"][0])
        assert set(complete_single.keys()) == {"completed", "failed", "results_count"}
        assert complete_single["completed"] == ["idx1"]
        assert complete_single["failed"] == []
        assert complete_single["results_count"] == 1


@pytest.mark.asyncio
async def test_unified_indexer_cache_singleflight_and_stale_fallback():
    fetch_calls = 0
    sample = [{"id": "idx1", "site_link": "https://idx1.test", "categories": ["Movies"]}]

    async def slow_fetch(cookie: str):
        nonlocal fetch_calls
        fetch_calls += 1
        await asyncio.sleep(0.05)
        return sample

    with (
        patch("app.api.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch("app.api.get_detailed_configured_indexers", side_effect=slow_fetch),
    ):
        # 5 concurrent cold calls coalesce into 1 upstream fetch
        results = await asyncio.gather(*[ensure_jackett_auth_and_indexers() for _ in range(5)])
        assert fetch_calls == 1
        assert all(ids == {"idx1"} for _, ids in results)

        # Subsequent /indexers call reuses the same unified cache with 0 extra fetches
        loaded = await load_detailed_indexers(refresh=False)
        assert loaded == sample
        assert fetch_calls == 1

    # Simulate cache expiry + upstream failure -> returns stale cached indexers
    cache_module._indexer_memory_cache.clear()
    with (
        patch("app.api.get_detailed_configured_indexers_from_cache", return_value=None),
        patch("app.api.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch(
            "app.api.get_detailed_configured_indexers",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Jackett down"),
        ),
    ):
        stale_loaded = await load_detailed_indexers(refresh=False)
        assert stale_loaded == sample
