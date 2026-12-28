"""End-to-end integration tests for the public read-only MCP Streamable HTTP server at /mcp."""

import asyncio
import json
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.services.cache import DetailedIndexer, set_detailed_configured_indexers_in_cache
from app.services.mcp_search import inspect as mcp_inspect_module
from app.services.mcp_search import search as mcp_search_module
from app.services.resilience import CircuitBreaker
from tests.conftest import TEST_API_KEY, TEST_APP_AUTH_TOKEN, TEST_JACKETT_URL, bencode

MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
    "Host": "localhost",
}


def _rpc(method: str, params: dict[str, Any] | None = None, req_id: int = 1) -> dict[str, Any]:
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    return payload


def _make_sample_indexers() -> list[DetailedIndexer]:
    return [
        {
            "id": "alpha",
            "name": "Alpha Tracker",
            "site_link": "https://alpha.example/",
            "categories": ["Movies", "TV"],
            "subcategories": [{"id": 2000, "name": "Movies", "group": "Movies"}],
            "tags": ["public"],
            "language": "en-US",
            "description": "Alpha public tracker",
            "type": "public",
            "search_capabilities": {"search": ["q"], "movie_search": ["q", "imdbid"]},
        },
        {
            "id": "beta",
            "name": "Beta Tracker",
            "site_link": "https://beta.example/",
            "categories": ["Movies"],
            "type": "public",
            "search_capabilities": {"search": ["q"]},
        },
    ]


def _make_multifile_torrent_bytes(file_count: int) -> bytes:
    files = [{"length": 1024 + idx, "path": [f"file_{idx:03d}.mkv"]} for idx in range(file_count)]
    return bencode(
        {
            "announce": "https://tracker.example/announce?passkey=supersecret",
            "info": {
                "name": "Sample.Release",
                "piece length": 262144,
                "pieces": b"\x00" * 20,
                "files": files,
            },
        }
    )


def test_mcp_initialize_and_tools_list_without_auth_even_when_token_unset() -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        APP_AUTH_TOKEN="",
    )
    mcp_app = create_app(settings=settings, circuit_breaker_instance=CircuitBreaker(settings=settings))

    with TestClient(mcp_app, follow_redirects=False) as client:
        # Existing REST routes fail closed (503) when APP_AUTH_TOKEN is unset
        rest_resp = client.get("/indexers")
        assert rest_resp.status_code == 503

        # POST /mcp succeeds directly (no 307 redirect) without Bearer credentials
        init_resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc(
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-mcp", "version": "1.0"},
                },
            ),
        )
        assert init_resp.status_code == 200
        init_body = init_resp.json()
        assert init_body["result"]["serverInfo"]["name"] == "jackett-python"

        list_resp = client.post("/mcp", headers=MCP_HEADERS, json=_rpc("tools/list", {}, req_id=2))
        assert list_resp.status_code == 200
        tools = list_resp.json()["result"]["tools"]
        tool_names = {tool["name"] for tool in tools}
        assert tool_names == {"list_indexers", "search_torrents", "inspect_torrent"}

        for tool in tools:
            assert tool["inputSchema"]["type"] == "object"
            annotations = tool.get("annotations", {})
            assert annotations.get("readOnlyHint") is True
            assert annotations.get("destructiveHint") is False
            assert annotations.get("idempotentHint") is True


def test_mcp_list_indexers_tool_returns_cached_metadata_and_circuit_status() -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        APP_AUTH_TOKEN=TEST_APP_AUTH_TOKEN,
    )
    cb = CircuitBreaker(settings=settings)
    cb.record_failure("beta")
    set_detailed_configured_indexers_in_cache(_make_sample_indexers(), settings=settings)

    mcp_app = create_app(settings=settings, circuit_breaker_instance=cb)
    with TestClient(mcp_app, follow_redirects=False) as client:
        # REST route still requires auth (401 without token)
        assert client.get("/indexers").status_code == 401
        assert client.get("/downloads/clients").status_code == 401

        call_resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc("tools/call", {"name": "list_indexers", "arguments": {}}, req_id=3),
        )
        assert call_resp.status_code == 200
        result = call_resp.json()["result"]
        assert result.get("isError") is not True
        structured = result["structuredContent"]
        assert structured["total"] == 2
        by_id = {item["id"]: item for item in structured["indexers"]}
        assert by_id["alpha"]["categories"] == ["Movies", "TV"]
        assert by_id["alpha"]["search_capabilities"] == {"search": ["q"], "movie_search": ["q", "imdbid"]}
        assert by_id["beta"]["consecutive_failures"] == 1


def test_mcp_search_torrents_and_inspect_token_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        APP_AUTH_TOKEN=TEST_APP_AUTH_TOKEN,
        MCP_INSPECT_MAX_FILES=3,
    )
    set_detailed_configured_indexers_in_cache(_make_sample_indexers(), settings=settings)

    fanout_calls: list[tuple[str, str, bool]] = []

    async def fake_ensure_auth(*, settings: Settings | None = None) -> tuple[str, frozenset[str]]:
        return "cookie-123", frozenset({"alpha", "beta"})

    async def fake_stream(
        indexer_id: str,
        query: str,
        result_queue: asyncio.Queue[dict[str, Any]],
        jackett_cookie: str,
        **kwargs: Any,
    ) -> None:
        fanout_calls.append((indexer_id, query, bool(kwargs.get("force", False))))
        if indexer_id == "alpha":
            await result_queue.put(
                {
                    "type": "result_batch",
                    "indexer_id": "alpha",
                    "data": [
                        {
                            "Title": "Ubuntu 24.04 LTS",
                            "Size": 5_000_000_000,
                            "Seeders": 250,
                            "Leechers": 12,
                            "InfoHash": "a" * 40,
                            "Link": f"{TEST_JACKETT_URL}/dl/alpha/?jackett_apikey={TEST_API_KEY}&path=abc",
                            "Details": "https://alpha.example/torrent/1",
                            "Poster": f"{TEST_JACKETT_URL}/poster/secret.jpg",
                            "Description": f"Fetched from {TEST_JACKETT_URL} with {TEST_API_KEY}",
                        }
                    ],
                }
            )
            await result_queue.put({"type": "indexer_complete", "indexer_id": "alpha", "data": None})
        else:
            await result_queue.put(
                {
                    "type": "indexer_error",
                    "indexer_id": "beta",
                    "data": {
                        "error": f"Failed contacting {TEST_JACKETT_URL}/api?jackett_apikey={TEST_API_KEY}&token={TEST_APP_AUTH_TOKEN}"
                    },
                }
            )

    monkeypatch.setattr(mcp_search_module, "ensure_jackett_auth_and_indexers", fake_ensure_auth)
    monkeypatch.setattr("app.api.streaming.queue.stream_jackett_results_for_indexer", fake_stream)

    torrent_bytes = _make_multifile_torrent_bytes(5)
    fetched_urls: list[str] = []

    async def fake_inspect_jackett(
        url: str,
        *,
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        fetched_urls.append(url)
        from app.services.torrent_proxy.inspect import inspect_torrent_bytes

        return inspect_torrent_bytes(torrent_bytes)

    monkeypatch.setattr(mcp_inspect_module, "inspect_jackett_torrent", fake_inspect_jackett)

    mcp_app = create_app(settings=settings, circuit_breaker_instance=CircuitBreaker(settings=settings))
    with TestClient(mcp_app, follow_redirects=False) as client:
        # 1. Search torrents
        search_resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc(
                "tools/call",
                {"name": "search_torrents", "arguments": {"query": "  Ubuntu   24.04 ", "limit": 5}},
                req_id=10,
            ),
        )
        assert search_resp.status_code == 200
        raw_text = search_resp.text
        assert TEST_API_KEY not in raw_text
        assert TEST_APP_AUTH_TOKEN not in raw_text
        assert TEST_JACKETT_URL not in raw_text
        assert f"jackett_apikey={TEST_API_KEY}" not in raw_text
        assert "DownloadLink" not in raw_text

        structured = search_resp.json()["result"]["structuredContent"]
        assert structured["cached"] is False
        assert structured["completed_indexers"] == ["alpha"]
        assert structured["failed_indexers"] == ["beta"]
        assert len(structured["results"]) == 1
        item = structured["results"][0]
        assert item["Title"] == "Ubuntu 24.04 LTS"
        assert item["MagnetUri"] == f"magnet:?xt=urn:btih:{'a' * 40}"
        assert item["Details"] == "https://alpha.example/torrent/1"
        assert item.get("Poster") is None
        inspect_token = item["inspect_token"]
        assert isinstance(inspect_token, str)
        assert inspect_token.startswith("itok_")
        assert all(force is False for _, _, force in fanout_calls)

        # 2. Repeated normalized query hits cache without second Jackett fanout
        call_count_before = len(fanout_calls)
        cached_resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc(
                "tools/call",
                {"name": "search_torrents", "arguments": {"query": "ubuntu 24.04", "limit": 5}},
                req_id=11,
            ),
        )
        assert cached_resp.status_code == 200
        assert cached_resp.json()["result"]["structuredContent"]["cached"] is True
        assert len(fanout_calls) == call_count_before

        # 3. Inspect torrent using opaque inspect_token -> truncates files to MCP_INSPECT_MAX_FILES=3
        inspect_resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc(
                "tools/call",
                {"name": "inspect_torrent", "arguments": {"inspect_token": inspect_token}},
                req_id=12,
            ),
        )
        assert inspect_resp.status_code == 200
        inspect_data = inspect_resp.json()["result"]["structuredContent"]
        assert inspect_data["source"] == "torrent"
        assert inspect_data["total_files"] == 5
        assert len(inspect_data["files"]) == 3
        assert inspect_data["truncated"] is True
        assert inspect_data["extensions_truncated"] is False
        assert inspect_data["cached"] is False
        assert inspect_data["trackers"] == ["https://tracker.example"]
        assert len(fetched_urls) == 1

        # 3b. Repeated inspect_token call hits TTL cache with zero second upstream fetch
        inspect_cached_resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc(
                "tools/call",
                {"name": "inspect_torrent", "arguments": {"inspect_token": inspect_token}},
                req_id=120,
            ),
        )
        assert inspect_cached_resp.status_code == 200
        inspect_cached_data = inspect_cached_resp.json()["result"]["structuredContent"]
        assert inspect_cached_data["cached"] is True
        assert inspect_cached_data["extensions_truncated"] is False
        assert len(fetched_urls) == 1

        # 4. Inspect torrent using magnet_uri
        magnet_resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc(
                "tools/call",
                {
                    "name": "inspect_torrent",
                    "arguments": {
                        "magnet_uri": f"magnet:?xt=urn:btih:{'b' * 40}&dn=Linux+ISO&tr=udp%3A%2F%2Ftracker.opentrackr.org%3A1337%2Fannounce"
                    },
                },
                req_id=13,
            ),
        )
        assert magnet_resp.status_code == 200
        magnet_data = magnet_resp.json()["result"]["structuredContent"]
        assert magnet_data["source"] == "magnet"
        assert magnet_data["name"] == "Linux ISO"
        assert magnet_data["info_hash"] == "b" * 40
        assert magnet_data["trackers"] == ["udp://tracker.opentrackr.org"]

        # 5. Reject raw HTTP URL and forged token with zero outbound HTTP requests
        for bad_args in (
            {"inspect_token": f"{TEST_JACKETT_URL}/dl/alpha/?jackett_apikey={TEST_API_KEY}"},
            {"inspect_token": "itok_forged_invalid_token"},
            {"magnet_uri": "https://evil.example/file.torrent"},
        ):
            bad_resp = client.post(
                "/mcp",
                headers=MCP_HEADERS,
                json=_rpc("tools/call", {"name": "inspect_torrent", "arguments": bad_args}, req_id=14),
            )
            assert bad_resp.status_code == 200
            bad_result = bad_resp.json()["result"]
            assert bad_result["isError"] is True
            assert TEST_API_KEY not in json.dumps(bad_result)
            assert TEST_JACKETT_URL not in json.dumps(bad_result)
        assert len(fetched_urls) == 1


def test_mcp_search_torrents_schema_and_music_book_metadata_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        APP_AUTH_TOKEN=TEST_APP_AUTH_TOKEN,
    )
    set_detailed_configured_indexers_in_cache(_make_sample_indexers(), settings=settings)

    captured_structured: list[Any] = []

    async def fake_ensure_auth(*, settings: Settings | None = None) -> tuple[str, frozenset[str]]:
        return "cookie-123", frozenset({"alpha"})

    async def fake_stream(
        indexer_id: str,
        query: str,
        result_queue: asyncio.Queue[dict[str, Any]],
        jackett_cookie: str,
        **kwargs: Any,
    ) -> None:
        captured_structured.append(kwargs.get("structured"))
        await result_queue.put(
            {
                "type": "result_batch",
                "indexer_id": "alpha",
                "data": [
                    {
                        "Title": "Pink Floyd - Dark Side of the Moon FLAC",
                        "Size": 450_000_000,
                        "Seeders": 90,
                        "InfoHash": "d" * 40,
                        "Genres": ["Progressive Rock", "Rock", "rock"],
                        "Tags": ["flac", "24bit"],
                        "Comments": "https://alpha.example/torrent/42#comments",
                    },
                    {
                        "Title": "Internal Comment Release",
                        "Size": 100_000_000,
                        "Seeders": 10,
                        "InfoHash": "e" * 40,
                        "Comments": f"{TEST_JACKETT_URL}/comments/1?apikey={TEST_API_KEY}",
                    },
                ],
            }
        )
        await result_queue.put({"type": "indexer_complete", "indexer_id": "alpha", "data": None})

    monkeypatch.setattr(mcp_search_module, "ensure_jackett_auth_and_indexers", fake_ensure_auth)
    monkeypatch.setattr("app.api.streaming.queue.stream_jackett_results_for_indexer", fake_stream)

    mcp_app = create_app(settings=settings, circuit_breaker_instance=CircuitBreaker(settings=settings))
    with TestClient(mcp_app, follow_redirects=False) as client:
        # 1. tools/list exposes music, book, all 8 structured filters, and limit bounds
        list_resp = client.post("/mcp", headers=MCP_HEADERS, json=_rpc("tools/list", {}, req_id=20))
        assert list_resp.status_code == 200
        tools = {tool["name"]: tool for tool in list_resp.json()["result"]["tools"]}
        search_schema = tools["search_torrents"]["inputSchema"]["properties"]

        for field_name in ("artist", "album", "track", "label", "genre", "author", "title", "publisher"):
            assert field_name in search_schema, f"Missing {field_name} in search_torrents inputSchema"

        search_type_schema = json.dumps(search_schema["search_type"])
        for mode in ("search", "movie", "tvsearch", "music", "book"):
            assert mode in search_type_schema

        limit_schema = json.dumps(search_schema["limit"])
        assert '"maximum": 50' in limit_schema or '"maximum":50' in limit_schema
        assert '"minimum": 1' in limit_schema or '"minimum":1' in limit_schema

        # 2. Queryless music search using artist/album works and returns Genres, Tags, and public Comments
        search_resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc(
                "tools/call",
                {
                    "name": "search_torrents",
                    "arguments": {
                        "search_type": "music",
                        "artist": "Pink Floyd",
                        "album": "Dark Side of the Moon",
                        "limit": 10,
                    },
                },
                req_id=21,
            ),
        )
        assert search_resp.status_code == 200
        result = search_resp.json()["result"]
        assert result.get("isError") is not True
        structured = result["structuredContent"]
        assert len(structured["results"]) == 2

        first = structured["results"][0]
        assert first["Genres"] == ["Progressive Rock", "Rock"]
        assert first["Tags"] == ["flac", "24bit"]
        assert first["Comments"] == "https://alpha.example/torrent/42#comments"

        second = structured["results"][1]
        assert second.get("Comments") is None

        assert captured_structured[0] is not None
        assert captured_structured[0].search_type == "music"
        assert captured_structured[0].artist == "Pink Floyd"
        assert captured_structured[0].album == "Dark Side of the Moon"


def test_mcp_inspect_torrent_caps_extensions_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.mcp_serializer import issue_inspect_token
    from app.services.torrent_proxy.inspect import inspect_torrent_bytes

    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        APP_AUTH_TOKEN=TEST_APP_AUTH_TOKEN,
        MCP_INSPECT_MAX_EXTENSIONS=2,
    )
    multi_ext_torrent = bencode(
        {
            "announce": "https://tracker.example/announce",
            "info": {
                "name": "MultiExt.Release",
                "piece length": 262144,
                "pieces": b"\x00" * 20,
                "files": [
                    {"length": 5000, "path": ["video.mkv"]},
                    {"length": 3000, "path": ["audio.flac"]},
                    {"length": 1000, "path": ["subs.srt"]},
                    {"length": 200, "path": ["info.nfo"]},
                ],
            },
        }
    )

    async def fake_inspect_jackett(
        url: str,
        *,
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        return inspect_torrent_bytes(multi_ext_torrent)

    monkeypatch.setattr(mcp_inspect_module, "inspect_jackett_torrent", fake_inspect_jackett)

    mcp_app = create_app(settings=settings, circuit_breaker_instance=CircuitBreaker(settings=settings))
    with TestClient(mcp_app, follow_redirects=False) as client:
        token = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/alpha/?id=multi-ext", settings=settings)
        assert token is not None
        resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc("tools/call", {"name": "inspect_torrent", "arguments": {"inspect_token": token}}, req_id=30),
        )
        assert resp.status_code == 200
        data = resp.json()["result"]["structuredContent"]
        assert data["extensions_truncated"] is True
        assert len(data["extensions"]) == 2
        assert [ext["extension"] for ext in data["extensions"]] == [".mkv", ".flac"]
        assert data["cached"] is False


def test_mcp_search_torrents_binds_custom_limit_schema_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        APP_AUTH_TOKEN=TEST_APP_AUTH_TOKEN,
        MCP_SEARCH_DEFAULT_LIMIT=25,
        MCP_SEARCH_MAX_LIMIT=100,
    )
    set_detailed_configured_indexers_in_cache(_make_sample_indexers(), settings=settings)

    async def fake_ensure_auth(*, settings: Settings | None = None) -> tuple[str, frozenset[str]]:
        return "cookie-123", frozenset({"alpha"})

    async def fake_stream(
        indexer_id: str,
        query: str,
        result_queue: asyncio.Queue[dict[str, Any]],
        jackett_cookie: str,
        **kwargs: Any,
    ) -> None:
        batch = [{"Title": f"Item {i}", "Seeders": 200 - i, "InfoHash": f"{i:040x}"} for i in range(80)]
        await result_queue.put({"type": "result_batch", "indexer_id": indexer_id, "data": batch})
        await result_queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    monkeypatch.setattr(mcp_search_module, "ensure_jackett_auth_and_indexers", fake_ensure_auth)
    monkeypatch.setattr("app.api.streaming.queue.stream_jackett_results_for_indexer", fake_stream)

    mcp_app = create_app(settings=settings, circuit_breaker_instance=CircuitBreaker(settings=settings))
    with TestClient(mcp_app, follow_redirects=False) as client:
        list_resp = client.post("/mcp", headers=MCP_HEADERS, json=_rpc("tools/list", {}, req_id=40))
        assert list_resp.status_code == 200
        tools = {tool["name"]: tool for tool in list_resp.json()["result"]["tools"]}
        limit_prop = tools["search_torrents"]["inputSchema"]["properties"]["limit"]
        limit_json = json.dumps(limit_prop)
        assert '"maximum": 100' in limit_json or '"maximum":100' in limit_json
        assert "default 25, max 100" in limit_prop["description"]

        # limit=75 (> default 50, <= custom max 100) is accepted
        ok_resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc(
                "tools/call", {"name": "search_torrents", "arguments": {"query": "ubuntu", "limit": 75}}, req_id=41
            ),
        )
        assert ok_resp.status_code == 200
        ok_result = ok_resp.json()["result"]
        assert ok_result.get("isError") is not True
        assert ok_result["structuredContent"]["total_returned"] == 75

        # limit=101 (> custom max 100) is rejected by schema validation
        bad_resp = client.post(
            "/mcp",
            headers=MCP_HEADERS,
            json=_rpc(
                "tools/call", {"name": "search_torrents", "arguments": {"query": "ubuntu", "limit": 101}}, req_id=42
            ),
        )
        assert bad_resp.status_code == 200
        bad_body = bad_resp.json()
        assert "error" in bad_body or bad_body.get("result", {}).get("isError") is True
