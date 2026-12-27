"""Unit tests for MCP public serializer, opaque inspect tokens, error redaction, search cache, and caps."""

import asyncio
from typing import Any

import pytest

from app.config import Settings
from app.services.cache import (
    build_search_cache_key,
    get_search_results_from_cache,
    reset_cache_state,
    set_search_results_in_cache,
)
from app.services.http_client import sanitize_error_text
from app.services.mcp_search import mcp_inspect_torrent, mcp_search_torrents
from app.services.mcp_search import search as mcp_search_module
from app.services.mcp_serializer import (
    issue_inspect_token,
    reset_inspect_token_store,
    resolve_inspect_token,
    serialize_mcp_result,
)
from app.services.resilience import CircuitBreaker
from app.services.torznab import StructuredSearchParams
from app.services.utils import trimmed_result
from tests.conftest import TEST_API_KEY, TEST_APP_AUTH_TOKEN, TEST_JACKETT_URL


def test_public_mcp_serializer_omits_download_link_and_internal_urls_while_preserving_trimmed_result() -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        APP_AUTH_TOKEN=TEST_APP_AUTH_TOKEN,
    )
    raw = {
        "Title": "Debian ISO",
        "Size": 700_000_000,
        "Seeders": 50,
        "Peers": 5,
        "InfoHash": "C" * 40,
        "Link": f"{TEST_JACKETT_URL}/dl/debian/?jackett_apikey={TEST_API_KEY}&file=1",
        "Details": f"{TEST_JACKETT_URL}/details/internal",
        "Poster": "https://cdn.example/poster.jpg",
        "Description": f"Secret {TEST_APP_AUTH_TOKEN} and {TEST_JACKETT_URL}/dl/x?jackett_apikey={TEST_API_KEY}",
    }

    # Existing REST/SSE trimmed_result keeps DownloadLink intact
    rest_item = trimmed_result(raw)
    assert rest_item["DownloadLink"].startswith(f"{TEST_JACKETT_URL}/dl/")

    # Public MCP serializer omits DownloadLink, strips internal Details, preserves external Poster + magnet + token
    public_item = serialize_mcp_result(raw, indexer_id="debian", settings=settings, now=100.0)
    assert "DownloadLink" not in public_item
    assert "Details" not in public_item
    assert public_item["Poster"] == "https://cdn.example/poster.jpg"
    assert public_item["MagnetUri"] == f"magnet:?xt=urn:btih:{'c' * 40}"
    assert public_item["Link"] == public_item["MagnetUri"]
    assert TEST_API_KEY not in public_item["Description"]
    assert TEST_APP_AUTH_TOKEN not in public_item["Description"]
    assert TEST_JACKETT_URL not in public_item["Description"]
    assert "inspect_token" in public_item
    assert resolve_inspect_token(public_item["inspect_token"], now=150.0) == raw["Link"]


def test_public_mcp_serializer_drops_internal_link_when_no_magnet_or_infohash() -> None:
    settings = Settings(JACKETT_API_URL=TEST_JACKETT_URL, API_KEY=TEST_API_KEY)
    raw = {
        "Title": "Private Tracker Release",
        "Link": f"{TEST_JACKETT_URL}/dl/priv/?jackett_apikey={TEST_API_KEY}&id=99",
    }
    public_item = serialize_mcp_result(raw, indexer_id="priv", settings=settings, now=10.0)
    assert "Link" not in public_item
    assert "DownloadLink" not in public_item
    assert "inspect_token" in public_item


def test_inspect_token_store_ttl_expiry_and_lru_eviction() -> None:
    reset_inspect_token_store()
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        MCP_INSPECT_TOKEN_TTL_SECONDS=60.0,
        MCP_INSPECT_TOKEN_MAX_ENTRIES=2,
    )

    # Non-Jackett or non-/dl/ URLs are rejected
    assert issue_inspect_token("https://evil.example/dl/a", settings=settings, now=10.0) is None
    assert issue_inspect_token(f"{TEST_JACKETT_URL}/api/v2.0/indexers", settings=settings, now=10.0) is None

    tok1 = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=1", settings=settings, now=10.0)
    tok2 = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=2", settings=settings, now=20.0)
    assert tok1 is not None
    assert tok2 is not None

    # Touch tok1 so tok2 becomes LRU
    assert resolve_inspect_token(tok1, now=25.0) == f"{TEST_JACKETT_URL}/dl/idx/?id=1"

    # Issuing tok3 evicts tok2 (LRU)
    tok3 = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=3", settings=settings, now=30.0)
    assert tok3 is not None
    assert resolve_inspect_token(tok2, now=31.0) is None
    assert resolve_inspect_token(tok1, now=31.0) is not None

    # Expiry at now >= issued_at + ttl
    assert resolve_inspect_token(tok1, now=70.0) is None
    assert resolve_inspect_token(tok3, now=89.9) is not None
    assert resolve_inspect_token(tok3, now=90.0) is None


def test_sanitize_error_text_redacts_jackett_apikey_and_all_service_secrets() -> None:
    settings = Settings(
        JACKETT_API_URL="https://internal-jackett.local:9117",
        API_KEY="super-jackett-key",
        APP_AUTH_TOKEN="super-app-token",
        QBITTORRENT_URL="http://qb.internal:8080",
        QBITTORRENT_PASSWORD="qb-secret-password",
        TRANSMISSION_URL="http://tr.internal:9091/transmission/rpc",
        TRANSMISSION_PASSWORD="tr-secret-password",
    )
    raw = (
        "Error calling https://internal-jackett.local:9117/dl/x?jackett_apikey=abc123&apikey=xyz789 "
        "key=super-jackett-key auth=super-app-token "
        "qb=http://qb.internal:8080 pass=qb-secret-password "
        "tr=http://tr.internal:9091/transmission/rpc trpass=tr-secret-password\nnextline"
    )
    cleaned = sanitize_error_text(raw, settings=settings)
    for forbidden in (
        "abc123",
        "xyz789",
        "super-jackett-key",
        "super-app-token",
        "qb-secret-password",
        "tr-secret-password",
        "internal-jackett.local",
        "qb.internal",
        "tr.internal",
        "\n",
    ):
        assert forbidden not in cleaned
    assert "jackett_apikey=[REDACTED]" in cleaned
    assert "apikey=[REDACTED]" in cleaned


def test_normalized_search_cache_key_ttl_lru_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:

    from app.services.cache import state as cache_state

    monkeypatch.setattr(cache_state, "cache", None)

    key_a = build_search_cache_key(
        query="  Dune   Part  Two ",
        categories=["5000", "2000"],
        indexer_ids=["Beta", "alpha"],
        structured=StructuredSearchParams(search_type="movie", imdb_id="tt15239678", year=2024),
        include_mirrors=False,
    )
    key_b = build_search_cache_key(
        query="dune part two",
        categories=["2000", "5000", "2000"],
        indexer_ids=["alpha", "beta"],
        structured=StructuredSearchParams(search_type="movie", imdb_id="tt15239678", year=2024),
        include_mirrors=False,
    )
    key_mirrors = build_search_cache_key(
        query="dune part two",
        categories=["2000", "5000"],
        indexer_ids=["alpha", "beta"],
        structured=StructuredSearchParams(search_type="movie", imdb_id="tt15239678", year=2024),
        include_mirrors=True,
    )
    assert key_a == key_b
    assert key_a != key_mirrors

    settings = Settings(MCP_SEARCH_CACHE_TTL_SECONDS=30.0, MCP_SEARCH_CACHE_MAX_ENTRIES=2)
    set_search_results_in_cache("k1", {"results": [1]}, settings=settings, now=100.0)
    set_search_results_in_cache("k2", {"results": [2]}, settings=settings, now=105.0)
    assert get_search_results_from_cache("k1", settings=settings, now=110.0) == {"results": [1]}

    # Adding k3 evicts k2 (LRU) from memory
    set_search_results_in_cache("k3", {"results": [3]}, settings=settings, now=112.0)
    assert get_search_results_from_cache("k1", settings=settings, now=120.0) == {"results": [1]}
    assert get_search_results_from_cache("k1", settings=settings, now=131.0) is None

    reset_cache_state(reset_disk_cache=True)
    assert get_search_results_from_cache("k3", settings=settings, now=115.0) is None


async def test_mcp_search_enforces_indexer_cap_limit_cap_and_circuit_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_MAX_INDEXER_IDS=2,
        MCP_SEARCH_DEFAULT_LIMIT=2,
        MCP_SEARCH_MAX_LIMIT=3,
        MCP_SEARCH_CACHE_TTL_SECONDS=0.0,
        CIRCUIT_BREAKER_FAILURE_THRESHOLD=1,
        CIRCUIT_BREAKER_COOLDOWN_SECONDS=300.0,
    )
    cb = CircuitBreaker(settings=settings)
    cb.record_failure("idx1")  # Open circuit for idx1

    queried: list[str] = []

    async def fake_ensure_auth(*, settings: Settings | None = None) -> tuple[str, frozenset[str]]:
        return "cookie", frozenset({"idx1", "idx2", "idx3", "idx4"})

    async def fake_stream(
        indexer_id: str,
        query: str,
        result_queue: asyncio.Queue[dict[str, Any]],
        jackett_cookie: str,
        **kwargs: Any,
    ) -> None:
        queried.append(indexer_id)
        if not cb.allow_request(indexer_id, force=bool(kwargs.get("force", False))):
            await result_queue.put(
                {"type": "indexer_error", "indexer_id": indexer_id, "data": {"error": "circuit open"}}
            )
            return
        await result_queue.put(
            {
                "type": "result_batch",
                "indexer_id": indexer_id,
                "data": [{"Title": f"Item {i}", "Seeders": 100 - i, "InfoHash": f"{i:040x}"} for i in range(4)],
            }
        )
        await result_queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    monkeypatch.setattr(mcp_search_module, "ensure_jackett_auth_and_indexers", fake_ensure_auth)
    monkeypatch.setattr("app.api.streaming.queue.stream_jackett_results_for_indexer", fake_stream)

    # Exceeding MCP_SEARCH_MAX_LIMIT is rejected
    with pytest.raises(ValueError, match="limit must be between"):
        await mcp_search_torrents(query="linux", limit=4, settings=settings, circuit_breaker=cb)

    # Exceeding MCP_MAX_INDEXER_IDS is rejected
    with pytest.raises(ValueError, match="Too many indexer IDs"):
        await mcp_search_torrents(
            query="linux",
            indexer_ids=["idx1", "idx2", "idx3"],
            settings=settings,
            circuit_breaker=cb,
        )

    # Unscoped search caps fanout to MCP_MAX_INDEXER_IDS=2, respects open circuit (force=False),
    # and caps default returned items to MCP_SEARCH_DEFAULT_LIMIT=2 with truncated=True.
    output = await mcp_search_torrents(query="linux", settings=settings, circuit_breaker=cb)
    assert len(queried) == 2
    assert output.completed_indexers == ["idx2"]
    assert output.failed_indexers == ["idx1"]
    assert output.total_found == 4
    assert output.total_returned == 2
    assert output.truncated is True


async def test_mcp_inspect_torrent_rejects_missing_or_both_inputs() -> None:
    with pytest.raises(ValueError, match="Provide exactly one"):
        await mcp_inspect_torrent()
    with pytest.raises(ValueError, match="Provide exactly one"):
        await mcp_inspect_torrent(magnet_uri="magnet:?xt=urn:btih:" + "a" * 40, inspect_token="itok_abc")
