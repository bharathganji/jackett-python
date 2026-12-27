import asyncio
import json
import time
from collections.abc import Sequence
from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api import (
    AppState,
    app,
    build_cors_config,
    create_app,
    ensure_jackett_auth_and_indexers,
    event_generator,
    format_sse_event,
    format_sse_result_bytes,
    load_detailed_indexers,
    multiple_indexers_event_generator,
    process_results_queue,
    single_indexer_event_generator,
)
from app.config import Settings, reset_settings_cache
from app.services import cache as cache_module
from app.services.cache import DetailedIndexer
from app.services.cache import state as cache_state
from app.services.jackett_client import circuit_breaker
from tests.conftest import TEST_APP_AUTH_TOKEN

AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}
DEFAULT_CIRCUIT_STATUS = {
    "circuit_state": "closed",
    "cooldown_remaining_s": 0.0,
    "consecutive_failures": 0,
}


def _parse_sse_events(raw_events: Sequence[str | bytes]) -> list[tuple[str | None, str]]:
    parsed: list[tuple[str | None, str]] = []
    for raw_frame in raw_events:
        frame = raw_frame.decode("utf-8") if isinstance(raw_frame, bytes) else raw_frame
        event_name: str | None = None
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: ") :])
        parsed.append((event_name, "\n".join(data_lines)))
    return parsed


def _parse_sse_response_text(text: str) -> list[tuple[str | None, str]]:
    frames = [f for f in text.split("\n\n") if f.strip()]
    return _parse_sse_events(frames)


def test_root_endpoint(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["version"] == "2.1.0"
    assert "/search" in data["endpoints"]
    assert "/indexers" in data["endpoints"]
    assert "/health" in data["endpoints"]


def test_health_endpoint_unauthenticated(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_get_indexers_from_cache(client: TestClient) -> None:
    cached_indexers = [
        {"id": "indexer1", "site_link": "https://indexer1.com", "categories": ["Movies"]},
        {"id": "indexer2", "site_link": "https://indexer2.com", "categories": ["TV"]},
    ]
    with patch(
        "app.api.indexers.get_detailed_configured_indexers_from_cache",
        return_value=cached_indexers,
    ):
        response = client.get("/indexers", headers=AUTH_HEADERS)
        assert response.status_code == 200
        assert "application/json" in response.headers.get("content-type", "")
        data = json.loads(response.content)
        assert data["total"] == 2
        assert data["indexers"] == [{**idx, **DEFAULT_CIRCUIT_STATUS} for idx in cached_indexers]


def test_get_indexers_fetch_when_cache_empty(client: TestClient) -> None:
    fetched_indexers = [{"id": "fresh_indexer", "site_link": "https://fresh.com", "categories": []}]
    with (
        patch("app.api.indexers.get_detailed_configured_indexers_from_cache", return_value=None),
        patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="valid_cookie"),
        patch(
            "app.api.indexers.get_detailed_configured_indexers",
            new_callable=AsyncMock,
            return_value=fetched_indexers,
        ),
        patch("app.api.indexers.set_detailed_configured_indexers_in_cache") as mock_set_detailed,
        patch("app.api.indexers.set_configured_indexers_in_cache") as mock_set_simple,
    ):
        response = client.get("/indexers", headers=AUTH_HEADERS)
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["indexers"] == [{**fetched_indexers[0], **DEFAULT_CIRCUIT_STATUS}]
        mock_set_detailed.assert_called_once_with(fetched_indexers, settings=ANY)
        mock_set_simple.assert_called_once_with(["fresh_indexer"], settings=ANY)


def test_search_requires_query(client: TestClient) -> None:
    response = client.get("/search?query=", headers=AUTH_HEADERS)
    assert response.status_code == 400
    assert "Query parameter is required" in response.json()["detail"]


def test_search_single_indexer_validation(client: TestClient) -> None:
    response = client.get("/search/%20?query=ubuntu", headers=AUTH_HEADERS)
    assert response.status_code == 400
    assert "Indexer ID is required" in response.json()["detail"]

    response2 = client.get("/search/indexer1?query=%20", headers=AUTH_HEADERS)
    assert response2.status_code == 400
    assert "Query parameter is required" in response2.json()["detail"]


def test_search_multiple_validation(client: TestClient) -> None:
    response = client.post("/search/multiple?query=ubuntu", json={"indexer_ids": []}, headers=AUTH_HEADERS)
    assert response.status_code == 422

    response2 = client.post("/search/multiple?query=%20", json={"indexer_ids": ["idx1"]}, headers=AUTH_HEADERS)
    assert response2.status_code == 400
    assert "Query parameter is required" in response2.json()["detail"]

    response3 = client.post("/search/multiple?query=ubuntu", json={"indexer_ids": ["  ", ""]}, headers=AUTH_HEADERS)
    assert response3.status_code == 400
    assert "At least one valid indexer ID is required" in response3.json()["detail"]


def test_get_indexers_returns_cached_categories(client: TestClient) -> None:
    cached = [
        {
            "id": "1337x",
            "site_link": "https://1337x.to/",
            "categories": ["Movies"],
        }
    ]

    with patch("app.api.indexers.get_detailed_configured_indexers_from_cache", return_value=cached):
        response = client.get("/indexers", headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert response.json() == {"indexers": [{**cached[0], **DEFAULT_CIRCUIT_STATUS}], "total": 1}


def test_get_indexers_refresh_bypasses_cache(client: TestClient) -> None:
    fresh = [
        {
            "id": "yts",
            "site_link": "https://yts.mx/",
            "categories": ["Movies"],
        }
    ]

    with (
        patch("app.api.indexers.get_detailed_configured_indexers_from_cache") as mock_get_cache,
        patch("app.api.indexers.get_jackett_cookie_cached", new=AsyncMock(return_value="cookie")),
        patch("app.api.indexers.get_detailed_configured_indexers", new=AsyncMock(return_value=fresh)),
        patch("app.api.indexers.set_detailed_configured_indexers_in_cache") as mock_set_cache,
        patch("app.api.indexers.set_configured_indexers_in_cache") as mock_set_simple,
    ):
        response = client.get("/indexers?refresh=true", headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert response.json() == {"indexers": [{**fresh[0], **DEFAULT_CIRCUIT_STATUS}], "total": 1}
    mock_get_cache.assert_not_called()
    mock_set_cache.assert_called_once_with(fresh, settings=ANY)
    mock_set_simple.assert_called_once_with(["yts"], settings=ANY)


def test_root_documents_categories(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "categories" in data["endpoints"]["/indexers"]
    assert "categories" in data["enhancements"]["indexers_endpoint"]


def test_auth_rejects_unauthenticated_and_invalid_tokens(client: TestClient) -> None:
    endpoints = [
        ("GET", "/indexers", None),
        ("GET", "/indexers?refresh=true", None),
        ("GET", "/search?query=canary", None),
        ("GET", "/search/idx1?query=canary", None),
        ("POST", "/search/multiple?query=canary", {"indexer_ids": ["idx1"]}),
    ]

    with patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock) as mock_cookie:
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


def test_auth_fails_closed_when_token_unset(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_AUTH_TOKEN", "")
    reset_settings_cache()
    resp = client.get("/indexers", headers=AUTH_HEADERS)
    assert resp.status_code == 503


def test_cors_blocks_untrusted_origin_and_allows_explicit_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    # Default (unset): untrusted origin is not reflected
    untrusted_origin = "https://canary-origin.example"
    with TestClient(create_app()) as default_client:
        resp = default_client.get("/health", headers={"Origin": untrusted_origin})
        assert resp.headers.get("access-control-allow-origin") != untrusted_origin
        assert resp.headers.get("access-control-allow-credentials") != "true"

    # Explicit allowlist
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "http://localhost:5173, https://search.example.com")
    monkeypatch.setenv("CORS_ALLOW_CREDENTIALS", "false")
    reset_settings_cache()
    with TestClient(create_app()) as configured_client:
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


def test_format_sse_event_prevents_frame_injection() -> None:
    frame = format_sse_event("line1\r\nevent: injected\ndata: evil\rline3", event="indexer_error")
    assert frame == ("event: indexer_error\ndata: line1\ndata: event: injected\ndata: data: evil\ndata: line3\n\n")
    with pytest.raises(ValueError, match="line breaks"):
        format_sse_event("payload", event="bad\nevent")


def test_format_sse_result_bytes_wire_equivalence_with_unicode_and_crlf() -> None:
    payload = {
        "Title": "日本語 Movie\r\nevent: injected\ndata: evil\r2026",
        "IndexerId": "idx1",
        "Seeders": 42,
    }
    direct_bytes = format_sse_result_bytes(payload)
    legacy_str = format_sse_event(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))

    assert isinstance(direct_bytes, bytes)
    assert direct_bytes == legacy_str.encode("utf-8")
    # Zero raw CR or LF inside the JSON body portion
    body = direct_bytes[len(b"data: ") : -len(b"\n\n")]
    assert b"\r" not in body
    assert b"\n" not in body
    assert json.loads(body) == payload


def test_strict_indexer_id_and_fanout_validation(client: TestClient) -> None:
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

    # Oversized indexer_ids list (> MAX_INDEXER_IDS) rejected with 400
    resp3 = client.post(
        "/search/multiple?query=ubuntu",
        json={"indexer_ids": [f"idx-{i}" for i in range(150)]},
        headers=AUTH_HEADERS,
    )
    assert resp3.status_code == 400
    assert "Too many indexer IDs" in resp3.json()["detail"]

    # Oversized query rejected with 400
    resp4 = client.get(f"/search?query={'a' * 600}", headers=AUTH_HEADERS)
    assert resp4.status_code == 400


@pytest.mark.asyncio
async def test_sse_generators_cancel_all_tasks_on_aclose() -> None:
    started = 0
    cancelled = 0

    async def hanging_stream(
        indexer_id: str,
        query: str,
        queue: asyncio.Queue[dict[str, Any]],
        cookie: str,
        **_kwargs: Any,
    ) -> None:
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
            "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"idx1", "idx2", "idx3"}),
        ),
        patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=hanging_stream),
    ):
        # 1. event_generator
        gen1 = event_generator("ubuntu")
        start1 = await anext(gen1)
        assert isinstance(start1, str)
        assert start1.startswith("event: search_start\n")
        first = await anext(gen1)
        assert isinstance(first, bytes)
        assert first.startswith(b"data: ")
        await gen1.aclose()
        assert cancelled == started

        # 2. multiple_indexers_event_generator
        started = cancelled = 0
        gen2 = multiple_indexers_event_generator(["idx1", "idx2"], "ubuntu")
        start2 = await anext(gen2)
        assert isinstance(start2, str)
        assert start2.startswith("event: search_start\n")
        first2 = await anext(gen2)
        assert isinstance(first2, bytes)
        assert first2.startswith(b"data: ")
        await gen2.aclose()
        assert cancelled == started

        # 3. single_indexer_event_generator
        started = cancelled = 0
        gen3 = single_indexer_event_generator("idx1", "ubuntu")
        start3 = await anext(gen3)
        assert isinstance(start3, str)
        assert start3.startswith("event: search_start\n")
        first3 = await anext(gen3)
        assert isinstance(first3, bytes)
        assert first3.startswith(b"data: ")
        await gen3.aclose()
        assert cancelled == started


@pytest.mark.asyncio
async def test_process_results_queue_enforces_total_deadline_and_isolates_malformed_items() -> None:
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

    emitted: list[str | bytes] = []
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
async def test_process_results_queue_uses_get_nowait_fast_path_for_buffered_items() -> None:
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for i in range(5):
        await queue.put({"type": "result", "indexer_id": "idx1", "data": {"Title": f"Buffered {i}"}})
    await queue.put({"type": "indexer_complete", "indexer_id": "idx1", "data": None})

    with patch("app.api.streaming.queue.asyncio.wait_for", side_effect=AssertionError("wait_for should not be called")):
        emitted: list[str | bytes] = []
        stats: dict[str, Any] = {}
        async for ev in process_results_queue(queue, {"idx1"}, deadline_seconds=5.0):
            if isinstance(ev, dict):
                stats = ev
            else:
                emitted.append(ev)

    assert stats["results_streamed"] == 5
    assert stats["completed"] == {"idx1"}
    byte_chunks = [e for e in emitted if isinstance(e, bytes)]
    assert len(byte_chunks) == 1
    parsed = _parse_sse_response_text(b"".join(byte_chunks).decode("utf-8"))
    assert len(parsed) == 5


@pytest.mark.asyncio
async def test_unified_search_complete_payload_and_multiple_deduplication() -> None:
    async def fake_stream(
        indexer_id: str,
        query: str,
        queue: asyncio.Queue[dict[str, Any]],
        cookie: str,
        **_kwargs: Any,
    ) -> None:
        await queue.put(
            {
                "type": "result",
                "indexer_id": indexer_id,
                "data": {
                    "Title": f"Torrent from {indexer_id}",
                    "InfoHash": "SAMEHASH" if indexer_id == "idx1" else "samehash",
                    "Year": 2024,
                },
            }
        )
        await queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    with (
        patch(
            "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"idx1", "idx2"}),
        ),
        patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=fake_stream),
    ):
        # 1. All-indexer /search
        ev_all = _parse_sse_events([e async for e in event_generator("ubuntu")])
        assert ev_all[0][0] == "search_start"
        assert json.loads(ev_all[0][1]) == {"total_indexers": 2}
        complete_all = json.loads(next(d for name, d in ev_all if name == "search_complete"))
        assert set(complete_all.keys()) == {"completed", "failed", "results_count"}
        assert complete_all["results_count"] == 1  # deduplicated

        # 2. Multi-indexer /search/multiple (also deduplicates IDs and results case-insensitively!)
        ev_multi = _parse_sse_events(
            [
                e
                async for e in multiple_indexers_event_generator(
                    ["idx1", "idx1", "idx2", "missing", "missing"], "ubuntu"
                )
            ]
        )
        assert ev_multi[0][0] == "search_start"
        assert json.loads(ev_multi[0][1]) == {"total_indexers": 2}
        complete_multi = json.loads(next(d for name, d in ev_multi if name == "search_complete"))
        assert set(complete_multi.keys()) == {"completed", "failed", "results_count"}
        assert complete_multi["results_count"] == 1
        assert complete_multi["failed"] == ["missing"]

        # 3. Single-indexer /search/{indexer_id}
        ev_single = _parse_sse_events([e async for e in single_indexer_event_generator("idx1", "ubuntu")])
        assert ev_single[0][0] == "search_start"
        assert json.loads(ev_single[0][1]) == {"total_indexers": 1}
        complete_single = json.loads(next(d for name, d in ev_single if name == "search_complete"))
        assert set(complete_single.keys()) == {"completed", "failed", "results_count"}
        assert complete_single["completed"] == ["idx1"]
        assert complete_single["failed"] == []
        assert complete_single["results_count"] == 1


def test_http_sse_streaming_all_three_search_endpoints(client: TestClient) -> None:
    seen_indexers: list[str] = []

    async def fake_stream(
        indexer_id: str,
        query: str,
        queue: asyncio.Queue[dict[str, Any]],
        cookie: str,
        **_kwargs: Any,
    ) -> None:
        seen_indexers.append(indexer_id)
        await queue.put(
            {
                "type": "result",
                "indexer_id": indexer_id,
                "data": {
                    "Title": f"{query}-{indexer_id}",
                    "InfoHash": "ABCDEF0123456789ABCDEF0123456789ABCDEF01",
                },
            }
        )
        await queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    with (
        patch(
            "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"idx1", "idx2"}),
        ),
        patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=fake_stream),
    ):
        # 1. GET /search
        r_all = client.get("/search?query=ubuntu", headers=AUTH_HEADERS)
        assert r_all.status_code == 200
        assert "text/event-stream" in r_all.headers.get("content-type", "")
        ev_all = _parse_sse_response_text(r_all.text)
        complete_all = json.loads(next(d for name, d in ev_all if name == "search_complete"))
        assert complete_all == {"completed": ["idx1", "idx2"], "failed": [], "results_count": 1}

        # 2. GET /search/{indexer_id}
        r_single = client.get("/search/idx1?query=ubuntu", headers=AUTH_HEADERS)
        assert r_single.status_code == 200
        assert "text/event-stream" in r_single.headers.get("content-type", "")
        ev_single = _parse_sse_response_text(r_single.text)
        complete_single = json.loads(next(d for name, d in ev_single if name == "search_complete"))
        assert complete_single == {"completed": ["idx1"], "failed": [], "results_count": 1}

        # 2b. GET /search/{unknown} emits SSE error event
        r_unknown = client.get("/search/unknown_idx?query=ubuntu", headers=AUTH_HEADERS)
        assert r_unknown.status_code == 200
        ev_unknown = _parse_sse_response_text(r_unknown.text)
        assert any(name == "error" and "not found" in data for name, data in ev_unknown)

        # 3. POST /search/multiple deduplicates duplicate indexer IDs in request body
        seen_indexers.clear()
        r_multi = client.post(
            "/search/multiple?query=ubuntu",
            json={"indexer_ids": ["idx1", "idx1", "idx2", "missing"]},
            headers=AUTH_HEADERS,
        )
        assert r_multi.status_code == 200
        assert "text/event-stream" in r_multi.headers.get("content-type", "")
        assert sorted(seen_indexers) == ["idx1", "idx2"]
        ev_multi = _parse_sse_response_text(r_multi.text)
        assert any(name == "indexer_error" and "missing" in data for name, data in ev_multi)
        complete_multi = json.loads(next(d for name, d in ev_multi if name == "search_complete"))
        assert complete_multi == {"completed": ["idx1", "idx2"], "failed": ["missing"], "results_count": 1}


@pytest.mark.asyncio
async def test_unified_indexer_cache_singleflight_and_stale_fallback() -> None:
    fetch_calls = 0
    sample = [{"id": "idx1", "site_link": "https://idx1.test", "categories": ["Movies"]}]

    async def slow_fetch(cookie: str, **_kwargs: Any) -> list[dict[str, Any]]:
        nonlocal fetch_calls
        fetch_calls += 1
        await asyncio.sleep(0.05)
        return sample

    with (
        patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch("app.api.indexers.get_detailed_configured_indexers", side_effect=slow_fetch),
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
    cache_state.indexer_memory_cache.clear()
    with (
        patch("app.api.indexers.get_detailed_configured_indexers_from_cache", return_value=None),
        patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch(
            "app.api.indexers.get_detailed_configured_indexers",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Jackett down"),
        ),
    ):
        stale_loaded = await load_detailed_indexers(refresh=False)
        assert stale_loaded == sample


@pytest.mark.asyncio
async def test_cold_load_does_not_suppress_immediate_explicit_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REFRESH_COOLDOWN_SECONDS", "60.0")
    reset_settings_cache()

    fetch_calls = 0

    async def fake_fetch(cookie: str, **_kwargs: Any) -> list[dict[str, Any]]:
        nonlocal fetch_calls
        fetch_calls += 1
        return [{"id": f"idx{fetch_calls}", "site_link": "https://idx.test", "categories": ["Movies"]}]

    with (
        patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch("app.api.indexers.get_detailed_configured_indexers", side_effect=fake_fetch),
    ):
        # 1. Cold load (refresh=False) fetches upstream without activating refresh cooldown
        cold = await load_detailed_indexers(refresh=False)
        assert cold[0]["id"] == "idx1"
        assert fetch_calls == 1

        # 2. Immediate explicit refresh=True MUST execute a fresh upstream fetch
        refreshed = await load_detailed_indexers(refresh=True)
        assert refreshed[0]["id"] == "idx2"
        assert fetch_calls == 2

        # 3. Second explicit refresh=True within cooldown window returns cached result without extra fetch
        throttled = await load_detailed_indexers(refresh=True)
        assert throttled[0]["id"] == "idx2"
        assert fetch_calls == 2


@pytest.mark.asyncio
async def test_empty_indexer_list_cache_hit_avoids_redundant_upstream_fetch() -> None:
    cache_module.set_detailed_configured_indexers_in_cache([])
    cache_module.set_configured_indexers_in_cache([])

    with (
        patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch("app.api.indexers.get_detailed_configured_indexers", new_callable=AsyncMock) as mock_fetch,
    ):
        assert await load_detailed_indexers(refresh=False) == []
        cookie, ids = await ensure_jackett_auth_and_indexers()
        assert cookie == "cookie"
        assert ids == set()
        mock_fetch.assert_not_awaited()


def _assert_security_headers(headers: Any, *, is_sse: bool = False) -> None:
    assert headers.get("x-content-type-options") == "nosniff"
    assert headers.get("x-frame-options") == "DENY"
    assert headers.get("referrer-policy") == "no-referrer"
    if is_sse:
        assert headers.get("cache-control") == "no-cache, no-store, no-transform"
        assert headers.get("x-accel-buffering") == "no"
    else:
        assert headers.get("cache-control") == "no-store"


def test_security_headers_present_on_all_endpoints_and_preserve_cors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "http://localhost:5173")
    monkeypatch.setenv("CORS_ALLOW_CREDENTIALS", "false")
    reset_settings_cache()

    with TestClient(create_app()) as test_client:
        # 1. GET /health (200)
        resp_health = test_client.get("/health")
        assert resp_health.status_code == 200
        _assert_security_headers(resp_health.headers)

        # 2. GET / (200)
        resp_root = test_client.get("/")
        assert resp_root.status_code == 200
        _assert_security_headers(resp_root.headers)

        # 3. Unauthenticated GET /indexers (401)
        resp_401 = test_client.get("/indexers")
        assert resp_401.status_code == 401
        _assert_security_headers(resp_401.headers)

        # 4. Authenticated SSE GET /search?query=test (200)
        async def empty_stream(
            indexer_id: str,
            query: str,
            queue: asyncio.Queue[dict[str, Any]],
            cookie: str,
            **kwargs: Any,
        ) -> None:
            await queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

        with (
            patch(
                "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
                new_callable=AsyncMock,
                return_value=("cookie", {"idx1"}),
            ),
            patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=empty_stream),
        ):
            resp_sse = test_client.get("/search?query=test", headers=AUTH_HEADERS)
            assert resp_sse.status_code == 200
            assert "text/event-stream" in resp_sse.headers.get("content-type", "")
            _assert_security_headers(resp_sse.headers, is_sse=True)

        # 5. CORS preflight OPTIONS preserves Access-Control-* and attaches security headers
        resp_opt = test_client.options(
            "/search/multiple",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
        assert resp_opt.headers.get("access-control-allow-origin") == "http://localhost:5173"
        _assert_security_headers(resp_opt.headers)


def test_lifespan_attaches_app_state_and_closes_diskcache_on_shutdown() -> None:
    fastapi_app = create_app()
    with patch("app.api.close_cache") as mock_close_cache:
        with TestClient(fastapi_app) as tc:
            assert tc.get("/health").status_code == 200
            assert isinstance(fastapi_app.state.app_state, AppState)
            assert not fastapi_app.state.app_state.http_client.is_closed
        mock_close_cache.assert_called_once()


def test_get_indexers_merges_live_circuit_breaker_status_without_mutating_cache(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "60.0")
    reset_settings_cache()

    cached = [
        {
            "id": "idx_degraded",
            "name": "Degraded",
            "type": "public",
            "last_error": "timeout",
            "site_link": "https://d.test",
            "categories": ["Movies"],
        }
    ]
    circuit_breaker.record_failure("idx_degraded")
    circuit_breaker.record_failure("idx_degraded")

    with patch("app.api.indexers.get_detailed_configured_indexers_from_cache", return_value=cached):
        resp = client.get("/indexers", headers=AUTH_HEADERS)

    assert resp.status_code == 200
    item = resp.json()["indexers"][0]
    assert item["circuit_state"] == "open"
    assert item["cooldown_remaining_s"] > 0.0
    assert item["consecutive_failures"] == 2
    # Cached dictionary itself was not mutated
    assert "circuit_state" not in cached[0]


def test_search_endpoints_validate_and_forward_categories_and_force(client: TestClient) -> None:
    recorded_calls: list[dict[str, Any]] = []

    async def capture_stream(
        indexer_id: str,
        query: str,
        queue: asyncio.Queue[dict[str, Any]],
        cookie: str,
        categories: list[str] | None = None,
        force: bool = False,
        **_kwargs: Any,
    ) -> None:
        recorded_calls.append({"indexer_id": indexer_id, "categories": categories, "force": force})
        await queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    with (
        patch(
            "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"idx1", "idx2"}),
        ),
        patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=capture_stream),
    ):
        # Comma-separated categories + force=true on /search
        r1 = client.get("/search?query=ubuntu&categories=2000,4000&force=true", headers=AUTH_HEADERS)
        assert r1.status_code == 200
        assert all(c["categories"] == ["2000", "4000"] and c["force"] is True for c in recorded_calls)

        # Repeated categories on /search/{indexer_id}
        recorded_calls.clear()
        r2 = client.get("/search/idx1?query=ubuntu&categories=5000&categories=5070&force=true", headers=AUTH_HEADERS)
        assert r2.status_code == 200
        assert recorded_calls == [{"indexer_id": "idx1", "categories": ["5000", "5070"], "force": True}]

        # Categories + force on POST /search/multiple
        recorded_calls.clear()
        r3 = client.post(
            "/search/multiple?query=ubuntu&categories=4000&force=true",
            json={"indexer_ids": ["idx1"]},
            headers=AUTH_HEADERS,
        )
        assert r3.status_code == 200
        assert recorded_calls == [{"indexer_id": "idx1", "categories": ["4000"], "force": True}]

    # Invalid categories rejected with 400
    r_bad = client.get("/search?query=ubuntu&categories=notanumber", headers=AUTH_HEADERS)
    assert r_bad.status_code == 400
    r_zero = client.get("/search/idx1?query=ubuntu&categories=0", headers=AUTH_HEADERS)
    assert r_zero.status_code == 400


def test_api_sanitizes_unsafe_urls_and_infohash_injection_end_to_end(client: TestClient) -> None:
    async def mock_stream(
        indexer_id: str,
        query: str,
        queue: asyncio.Queue[dict[str, Any]],
        cookie: str,
        **_kwargs: Any,
    ) -> None:
        await queue.put(
            {
                "type": "result",
                "indexer_id": indexer_id,
                "data": {
                    "Title": "Malicious 1",
                    "MagnetUri": "javascript:inert-magnet-marker",
                    "Details": "javascript:inert-details-marker",
                    "Link": "javascript:inert-link-marker",
                },
            }
        )
        await queue.put(
            {
                "type": "result",
                "indexer_id": indexer_id,
                "data": {
                    "Title": "Malicious 2",
                    "Link": "https://example.test/file.torrent",
                    "InfoHash": "deadbeef&tr=http://inert-tracker.test/announce",
                    "Peers": 12,
                    "Category": [2000],
                    "CategoryDesc": "Movies",
                },
            }
        )
        await queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    with (
        patch(
            "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"testidx"}),
        ),
        patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=mock_stream),
    ):
        resp = client.get("/search/testidx?query=ubuntu", headers=AUTH_HEADERS)
        assert resp.status_code == 200

    events = _parse_sse_response_text(resp.text)
    result_payloads = [json.loads(data) for name, data in events if name is None]
    assert len(result_payloads) == 2

    assert "Link" not in result_payloads[0]
    assert "Details" not in result_payloads[0]
    assert "MagnetUri" not in result_payloads[0]
    assert "DownloadLink" not in result_payloads[0]

    assert result_payloads[1]["Link"] == "https://example.test/file.torrent"
    assert result_payloads[1]["DownloadLink"] == "https://example.test/file.torrent"
    assert "&tr=http://inert-tracker.test/announce" not in (result_payloads[1]["Link"] or "")
    assert result_payloads[1]["Leechers"] == 12
    assert result_payloads[1]["Category"] == [2000]
    assert result_payloads[1]["CategoryDesc"] == "Movies"


def test_search_include_mirrors_streams_duplicate_infohash_offers(client: TestClient) -> None:
    shared_hash = "abcdef0123456789abcdef0123456789abcdef01"

    async def mock_stream(
        indexer_id: str,
        query: str,
        queue: asyncio.Queue[dict[str, Any]],
        cookie: str,
        **kwargs: Any,
    ) -> None:
        await queue.put(
            {
                "type": "result",
                "indexer_id": indexer_id,
                "data": {
                    "Title": "Shared Release 2160p",
                    "InfoHash": shared_hash,
                    "Seeders": 100 if indexer_id == "idx_fast" else 250,
                    "DownloadVolumeFactor": 1.0 if indexer_id == "idx_fast" else 0.0,
                    "Link": f"https://jackett.test/dl/{indexer_id}/1",
                },
            }
        )
        await queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    with (
        patch(
            "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"idx_fast", "idx_private"}),
        ),
        patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=mock_stream),
    ):
        # Default (include_mirrors omitted / False) deduplicates by InfoHash
        resp_dedup = client.get("/search?query=shared", headers=AUTH_HEADERS)
        assert resp_dedup.status_code == 200
        dedup_events = _parse_sse_response_text(resp_dedup.text)
        dedup_results = [json.loads(data) for name, data in dedup_events if name is None]
        assert len(dedup_results) == 1

        # Opt-in include_mirrors=true streams both tracker offers
        resp_mirrors = client.get("/search?query=shared&include_mirrors=true", headers=AUTH_HEADERS)
        assert resp_mirrors.status_code == 200
        mirror_events = _parse_sse_response_text(resp_mirrors.text)
        mirror_results = [json.loads(data) for name, data in mirror_events if name is None]
        assert len(mirror_results) == 2
        assert {r["IndexerId"] for r in mirror_results} == {"idx_fast", "idx_private"}


def test_search_multiple_include_mirrors_streams_duplicate_infohash_offers(client: TestClient) -> None:
    shared_hash = "0123456789abcdef0123456789abcdef01234567"

    async def mock_stream(
        indexer_id: str,
        query: str,
        queue: asyncio.Queue[dict[str, Any]],
        cookie: str,
        **kwargs: Any,
    ) -> None:
        await queue.put(
            {
                "type": "result",
                "indexer_id": indexer_id,
                "data": {
                    "Title": "Multi Shared Release",
                    "InfoHash": shared_hash,
                    "Seeders": 42,
                    "Link": f"https://jackett.test/dl/{indexer_id}/2",
                },
            }
        )
        await queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    with (
        patch(
            "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"idx1", "idx2"}),
        ),
        patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=mock_stream),
    ):
        resp_default = client.post(
            "/search/multiple?query=shared",
            headers=AUTH_HEADERS,
            json={"indexer_ids": ["idx1", "idx2"]},
        )
        assert resp_default.status_code == 200
        default_results = [
            json.loads(data) for name, data in _parse_sse_response_text(resp_default.text) if name is None
        ]
        assert len(default_results) == 1

        resp_mirrors = client.post(
            "/search/multiple?query=shared&include_mirrors=true",
            headers=AUTH_HEADERS,
            json={"indexer_ids": ["idx1", "idx2"]},
        )
        assert resp_mirrors.status_code == 200
        mirror_results = [
            json.loads(data) for name, data in _parse_sse_response_text(resp_mirrors.text) if name is None
        ]
        assert len(mirror_results) == 2
        assert {r["IndexerId"] for r in mirror_results} == {"idx1", "idx2"}


@pytest.mark.asyncio
async def test_process_results_queue_coalesces_100_buffered_results_and_flushes_before_control_events() -> None:
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for i in range(100):
        await queue.put({"type": "result", "indexer_id": "idx1", "data": {"Title": f"Item {i}"}})
    await queue.put({"type": "indexer_complete", "indexer_id": "idx1", "data": None})

    emitted: list[str | bytes] = []
    stats: dict[str, Any] = {}
    async for ev in process_results_queue(queue, {"idx1"}, deadline_seconds=5.0):
        if isinstance(ev, dict):
            stats = ev
        else:
            emitted.append(ev)

    byte_chunks = [e for e in emitted if isinstance(e, bytes)]
    assert stats["results_streamed"] == 100
    assert stats["completed"] == {"idx1"}
    # 100 frames coalesced into <= 10 chunks (default max 50 frames / 64 KiB)
    assert len(byte_chunks) <= 10
    parsed = _parse_sse_response_text(b"".join(byte_chunks).decode("utf-8"))
    assert len(parsed) == 100
    assert [json.loads(data)["Title"] for _, data in parsed] == [f"Item {i}" for i in range(100)]


@pytest.mark.asyncio
async def test_process_results_queue_flushes_immediately_on_queue_empty() -> None:
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    await queue.put({"type": "result", "indexer_id": "idx1", "data": {"Title": "Burst 1A"}})
    await queue.put({"type": "result", "indexer_id": "idx1", "data": {"Title": "Burst 1B"}})

    first_chunk_received = asyncio.Event()

    async def delayed_producer() -> None:
        await first_chunk_received.wait()
        await queue.put({"type": "result", "indexer_id": "idx1", "data": {"Title": "Burst 2"}})
        await queue.put({"type": "indexer_complete", "indexer_id": "idx1", "data": None})

    producer = asyncio.create_task(delayed_producer())
    emitted: list[str | bytes] = []
    try:
        async for ev in process_results_queue(queue, {"idx1"}, deadline_seconds=5.0):
            if isinstance(ev, bytes):
                emitted.append(ev)
                if len(emitted) == 1:
                    first_chunk_received.set()
    finally:
        await producer

    assert len(emitted) == 2
    parsed = _parse_sse_response_text(b"".join(e for e in emitted if isinstance(e, bytes)).decode("utf-8"))
    assert [json.loads(data)["Title"] for _, data in parsed] == ["Burst 1A", "Burst 1B", "Burst 2"]


@pytest.mark.asyncio
async def test_stale_indexer_fallback_skips_diskcache_and_recovers_after_retry_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STALE_FALLBACK_RETRY_SECONDS", "0.05")
    monkeypatch.setenv("REFRESH_COOLDOWN_SECONDS", "60.0")
    reset_settings_cache()

    stale_sample: list[DetailedIndexer] = [
        {"id": "stale_idx", "site_link": "https://stale.test", "categories": ["Movies"]}
    ]
    fresh_sample: list[DetailedIndexer] = [{"id": "fresh_idx", "site_link": "https://fresh.test", "categories": ["TV"]}]

    # Seed stale fallback snapshot, then clear fresh caches so next load misses
    cache_module.set_detailed_configured_indexers_in_cache(stale_sample)
    cache_state.indexer_memory_cache.clear()

    mock_disk_cache = MagicMock()
    mock_disk_cache.get.return_value = (None, None)

    with (
        patch.object(cache_state, "cache", mock_disk_cache),
        patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch(
            "app.api.indexers.get_detailed_configured_indexers",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Jackett unreachable"),
        ),
    ):
        # 1. Cold load fails -> serves stale fallback without writing 24h diskcache
        loaded_stale = await load_detailed_indexers(refresh=False)
        assert loaded_stale == stale_sample
        mock_disk_cache.set.assert_not_called()

        # 2. Failed refresh=True also serves stale fallback and does NOT arm refresh cooldown
        loaded_refresh_fail = await load_detailed_indexers(refresh=True)
        assert loaded_refresh_fail == stale_sample
        mock_disk_cache.set.assert_not_called()

    # 3. Jackett recovers -> immediate refresh=True succeeds because cooldown was not armed
    with (
        patch.object(cache_state, "cache", mock_disk_cache),
        patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch("app.api.indexers.get_detailed_configured_indexers", new_callable=AsyncMock, return_value=fresh_sample),
    ):
        recovered = await load_detailed_indexers(refresh=True)
        assert recovered == fresh_sample
        assert mock_disk_cache.set.call_count >= 1

    # 4. Also verify non-refresh automatic recovery once STALE_FALLBACK_RETRY_SECONDS expires
    cache_state.indexer_memory_cache.clear()
    mock_disk_cache.reset_mock()
    with (
        patch.object(cache_state, "cache", mock_disk_cache),
        patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch(
            "app.api.indexers.get_detailed_configured_indexers",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Jackett blip"),
        ),
    ):
        assert await load_detailed_indexers(refresh=False) == fresh_sample

    # Expire the short memory-only fallback entry
    cache_state.indexer_memory_cache[cache_module.CACHE_KEY_DETAILED] = (fresh_sample, time.monotonic() - 1.0)
    recovered_sample: list[DetailedIndexer] = [
        {"id": "recovered_idx", "site_link": "https://rec.test", "categories": ["Movies"]}
    ]
    with (
        patch.object(cache_state, "cache", mock_disk_cache),
        patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch(
            "app.api.indexers.get_detailed_configured_indexers",
            new_callable=AsyncMock,
            return_value=recovered_sample,
        ),
    ):
        assert await load_detailed_indexers(refresh=False) == recovered_sample


def test_create_app_with_explicit_settings_uses_app_scoped_di_without_env_mutation() -> None:
    custom_settings = Settings(
        JACKETT_API_URL="https://custom.jackett.test",
        API_KEY="custom-api-key",
        APP_AUTH_TOKEN="custom-di-token",
        MAX_QUERY_LENGTH=5,
    )
    custom_app = create_app(settings=custom_settings)

    with TestClient(custom_app) as tc:
        # Global env token is rejected; injected app token is accepted
        assert tc.get("/indexers", headers=AUTH_HEADERS).status_code == 401
        with patch("app.api.indexers.get_detailed_configured_indexers_from_cache", return_value=[]):
            ok_resp = tc.get("/indexers", headers={"Authorization": "Bearer custom-di-token"})
            assert ok_resp.status_code == 200

        # Injected MAX_QUERY_LENGTH=5 is enforced on /search
        too_long = tc.get("/search?query=123456", headers={"Authorization": "Bearer custom-di-token"})
        assert too_long.status_code == 400


def test_indexers_openapi_schema_exposes_typed_indexers_response() -> None:
    schema = app.openapi()
    indexers_get = schema["paths"]["/indexers"]["get"]
    resp_schema = indexers_get["responses"]["200"]["content"]["application/json"]["schema"]
    assert resp_schema == {"$ref": "#/components/schemas/IndexersResponse"}

    components = schema["components"]["schemas"]
    assert "IndexersResponse" in components
    assert "IndexerStatusItem" in components
    item_schema = components["IndexerStatusItem"]
    assert set(item_schema["required"]) == {
        "id",
        "site_link",
        "categories",
        "circuit_state",
        "cooldown_remaining_s",
        "consecutive_failures",
    }
    for optional_field in ("name", "type", "last_error", "subcategories", "tags", "language", "description"):
        assert optional_field in item_schema["properties"]
        assert optional_field not in item_schema["required"]


# ---------------------------------------------------------------------------
# Wave 9: SSE keepalives, indexer metadata & live test, and queryless browse
# ---------------------------------------------------------------------------


def test_sse_keepalive_setting_validation() -> None:
    from pydantic import ValidationError

    default_settings = Settings()
    assert default_settings.SSE_KEEPALIVE_INTERVAL_SECONDS == 15.0
    disabled = Settings(SSE_KEEPALIVE_INTERVAL_SECONDS=0.0)
    assert disabled.SSE_KEEPALIVE_INTERVAL_SECONDS == 0.0
    with pytest.raises(ValidationError):
        Settings(SSE_KEEPALIVE_INTERVAL_SECONDS=-1.0)


@pytest.mark.asyncio
async def test_process_results_queue_emits_keepalives_without_extending_deadline() -> None:
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def delayed_producer() -> None:
        await asyncio.sleep(0.08)
        await queue.put({"type": "result", "indexer_id": "idx1", "data": {"Title": "Late Hit"}})
        await queue.put({"type": "indexer_complete", "indexer_id": "idx1", "data": None})

    producer = asyncio.create_task(delayed_producer())
    try:
        emitted: list[str | bytes] = []
        async for ev in process_results_queue(
            queue,
            {"idx1"},
            deadline_seconds=1.0,
            keepalive_interval_seconds=0.025,
        ):
            if not isinstance(ev, dict):
                emitted.append(ev)
        assert emitted.count(": keepalive\n\n") >= 1
        assert any(isinstance(ev, bytes) and b"Late Hit" in ev for ev in emitted)
    finally:
        await producer

    # Keepalive=0 disables keepalive emission while still enforcing deadline
    silent_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    emitted_disabled: list[str | bytes] = []
    stats_disabled: dict[str, Any] = {}
    async for ev in process_results_queue(
        silent_queue,
        {"slow"},
        deadline_seconds=0.06,
        keepalive_interval_seconds=0.0,
    ):
        if isinstance(ev, dict):
            stats_disabled = ev
        else:
            emitted_disabled.append(ev)
    assert ": keepalive\n\n" not in emitted_disabled
    assert "slow" in stats_disabled["failed"]


def test_sse_headers_present_on_all_three_streaming_routes(client: TestClient) -> None:
    async def empty_stream(
        indexer_id: str,
        query: str,
        queue: asyncio.Queue[dict[str, Any]],
        cookie: str,
        **kwargs: Any,
    ) -> None:
        await queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    with (
        patch(
            "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"idx1", "idx2"}),
        ),
        patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=empty_stream),
    ):
        r1 = client.get("/search?query=ubuntu", headers=AUTH_HEADERS)
        r2 = client.get("/search/idx1?query=ubuntu", headers=AUTH_HEADERS)
        r3 = client.post("/search/multiple?query=ubuntu", json={"indexer_ids": ["idx1", "idx2"]}, headers=AUTH_HEADERS)

    for resp in (r1, r2, r3):
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        _assert_security_headers(resp.headers, is_sse=True)


def test_get_indexers_exposes_subcategories_tags_language_description(client: TestClient) -> None:
    cached = [
        {
            "id": "priv1",
            "name": "Private Tracker",
            "type": "private",
            "site_link": "https://priv.test/",
            "categories": ["Movies", "Other"],
            "subcategories": [
                {"id": 2045, "name": "Movies/UHD", "group": "Movies"},
                {"id": 100001, "name": "Custom 4K", "group": "Other"},
            ],
            "tags": ["4k", "private"],
            "language": "en-US",
            "description": "High-definition tracker",
        }
    ]
    with patch("app.api.indexers.get_detailed_configured_indexers_from_cache", return_value=cached):
        resp = client.get("/indexers", headers=AUTH_HEADERS)

    assert resp.status_code == 200
    items = resp.json()["indexers"]
    assert len(items) == 1
    assert items[0]["subcategories"] == cached[0]["subcategories"]
    assert items[0]["tags"] == ["4k", "private"]
    assert items[0]["language"] == "en-US"
    assert items[0]["description"] == "High-definition tracker"


def test_post_indexer_test_endpoint_updates_circuit_breaker_and_validates_id(client: TestClient) -> None:
    # Unauthenticated -> 401
    assert client.post("/indexers/idx1/test").status_code == 401

    # Invalid indexer ID -> 400
    assert client.post("/indexers/bad!id/test", headers=AUTH_HEADERS).status_code == 400

    with patch(
        "app.api.routes.ensure_jackett_auth_and_indexers",
        new_callable=AsyncMock,
        return_value=("cookie", {"idx1"}),
    ):
        # Unknown/unconfigured indexer -> 404
        not_found = client.post("/indexers/unknown_idx/test", headers=AUTH_HEADERS)
        assert not_found.status_code == 404

        # Failure records failure & sanitizes error
        with patch(
            "app.api.routes.test_jackett_indexer",
            new_callable=AsyncMock,
            return_value=(False, 42.5, "Tracker timed out"),
        ):
            fail_resp = client.post("/indexers/idx1/test", headers=AUTH_HEADERS)
        assert fail_resp.status_code == 200
        fail_body = fail_resp.json()
        assert fail_body["id"] == "idx1"
        assert fail_body["status"] == "error"
        assert fail_body["latency_ms"] == 42.5
        assert fail_body["error"] == "Tracker timed out"
        assert fail_body["consecutive_failures"] == 1

        # Success resets circuit breaker to closed with 0 failures
        with patch(
            "app.api.routes.test_jackett_indexer",
            new_callable=AsyncMock,
            return_value=(True, 18.2, None),
        ):
            ok_resp = client.post("/indexers/idx1/test", headers=AUTH_HEADERS)
        assert ok_resp.status_code == 200
        ok_body = ok_resp.json()
        assert ok_body["status"] == "ok"
        assert ok_body["error"] is None
        assert ok_body["circuit_state"] == "closed"
        assert ok_body["consecutive_failures"] == 0


def test_queryless_browse_mode_allowed_and_bare_search_still_rejected(client: TestClient) -> None:
    # Bare GET /search with no query, no categories, no media ID, no mode=browse -> 400
    assert client.get("/search", headers=AUTH_HEADERS).status_code == 400
    assert client.get("/search?mode=search", headers=AUTH_HEADERS).status_code == 400

    received_queries: list[str] = []

    async def capture_browse_stream(
        indexer_id: str,
        query: str,
        queue: asyncio.Queue[dict[str, Any]],
        cookie: str,
        **kwargs: Any,
    ) -> None:
        received_queries.append(query)
        await queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    with (
        patch(
            "app.api.streaming.generators.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"idx1", "idx2"}),
        ),
        patch("app.api.streaming.queue.stream_jackett_results_for_indexer", side_effect=capture_browse_stream),
    ):
        r_browse = client.get("/search?mode=browse", headers=AUTH_HEADERS)
        r_cat = client.get("/search?categories=2000", headers=AUTH_HEADERS)
        r_single = client.get("/search/idx1?mode=browse", headers=AUTH_HEADERS)
        r_multi = client.post("/search/multiple?mode=browse", json={"indexer_ids": ["idx1"]}, headers=AUTH_HEADERS)

    for resp in (r_browse, r_cat, r_single, r_multi):
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
    assert received_queries
    assert all(q == "" for q in received_queries)
