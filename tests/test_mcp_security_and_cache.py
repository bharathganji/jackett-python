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
from app.services.mcp_search import inspect as mcp_inspect_module
from app.services.mcp_search import mcp_inspect_torrent, mcp_search_torrents
from app.services.mcp_search import search as mcp_search_module
from app.services.mcp_serializer import (
    _inspect_token_store,
    is_internal_or_secret_url,
    issue_inspect_token,
    reset_inspect_token_store,
    resolve_inspect_token,
    serialize_mcp_result,
)
from app.services.resilience import CircuitBreaker
from app.services.torznab import StructuredSearchParams
from app.services.utils import trimmed_result
from tests.conftest import TEST_API_KEY, TEST_APP_AUTH_TOKEN, TEST_JACKETT_URL, wait_event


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


@pytest.mark.parametrize(
    "secret_param",
    [
        "passkey",
        "authkey",
        "torrent_pass",
        "rsskey",
        "token",
        "auth",
        "key",
        "secret",
        "apikey",
        "jackett_apikey",
    ],
)
def test_is_internal_or_secret_url_blocks_all_secret_query_params_and_fails_closed(secret_param: str) -> None:
    assert is_internal_or_secret_url(f"https://tracker.example/dl?{secret_param}=abc123", "") is True
    assert is_internal_or_secret_url(f"https://tracker.example/dl?{secret_param.upper()}=abc123", "") is True
    # Fail closed on embedded credentials and invalid ports even when JACKETT_API_URL is blank
    assert is_internal_or_secret_url("https://user:pass@public.example/torrent", "") is True
    assert is_internal_or_secret_url("https://public.example:99999/torrent", "") is True
    assert is_internal_or_secret_url("https://public.example/torrent?id=42", "") is False


def test_public_mcp_serializer_scrubs_magnet_trackers_and_falls_back_to_infohash() -> None:
    settings = Settings(JACKETT_API_URL=TEST_JACKETT_URL, API_KEY=TEST_API_KEY)
    infohash = "a" * 40
    # MagnetUri with tr, xs, as (mixed case) -> stripped while xt and dn remain intact
    raw_magnet = {
        "Title": "Private Magnet",
        "MagnetUri": (
            f"magnet:?xt=urn:btih:{infohash}&dn=Ubuntu+ISO"
            "&tr=https%3A%2F%2Fpriv.tracker%2Fannounce%3Fpasskey%3Dsupersecret"
            "&TR=udp%3A%2F%2Fbackup.tracker%3A80"
            "&xs=https%3A%2F%2Fpriv.tracker%2Ft.torrent%3Fpasskey%3D123"
            "&as=https%3A%2F%2Fpriv.tracker%2Falt.torrent%3Fauthkey%3D456"
        ),
    }
    item = serialize_mcp_result(raw_magnet, indexer_id="priv", settings=settings, include_inspect_token=False)
    assert item["MagnetUri"] == f"magnet:?xt=urn:btih:{infohash}&dn=Ubuntu+ISO"
    assert item["Link"] == item["MagnetUri"]
    for forbidden in ("passkey", "authkey", "priv.tracker", "backup.tracker", "tr=", "xs=", "as="):
        assert forbidden not in item["MagnetUri"].lower()

    # Magnet inside Link field is also scrubbed
    raw_magnet_link = {
        "Title": "Magnet In Link",
        "Link": f"magnet:?xt=urn:btih:{infohash}&tr=https%3A%2F%2Fpriv.tracker%2Fannounce%3Fpasskey%3Dxyz",
    }
    item_link = serialize_mcp_result(raw_magnet_link, indexer_id="priv", settings=settings, include_inspect_token=False)
    assert item_link["MagnetUri"] == f"magnet:?xt=urn:btih:{infohash}"
    assert item_link["Link"] == f"magnet:?xt=urn:btih:{infohash}"

    # Magnet without xt falls back to InfoHash when available
    raw_no_xt = {
        "Title": "Missing XT Fallback",
        "MagnetUri": "magnet:?dn=NoHash&tr=https%3A%2F%2Fpriv.tracker%2Fannounce%3Fpasskey%3Dxyz",
        "InfoHash": "B" * 40,
    }
    item_fallback = serialize_mcp_result(raw_no_xt, indexer_id="priv", settings=settings, include_inspect_token=False)
    assert item_fallback["MagnetUri"] == f"magnet:?xt=urn:btih:{'b' * 40}"


def test_sanitize_indexer_item_scrubs_secret_and_credentialed_site_links() -> None:
    settings = Settings(JACKETT_API_URL="", API_KEY=TEST_API_KEY)
    for bad_link in (
        "https://user:pass@tracker.example/",
        "https://tracker.example/?passkey=abc",
        "https://tracker.example/?torrent_pass=xyz",
    ):
        cleaned = mcp_inspect_module._sanitize_indexer_item({"id": "priv", "site_link": bad_link}, settings)
        assert cleaned["site_link"] == ""

    safe = mcp_inspect_module._sanitize_indexer_item({"id": "pub", "site_link": "https://public.example/"}, settings)
    assert safe["site_link"] == "https://public.example/"


def test_public_mcp_serializer_sanitizes_genres_tags_and_comments() -> None:
    settings = Settings(JACKETT_API_URL=TEST_JACKETT_URL, API_KEY=TEST_API_KEY)
    raw = {
        "Title": "Album Release",
        "Genres": ["Electronic", " electronic ", "", "Ambient\x00Bad", "Ambient"],
        "Tags": ["flac", "FLAC", "24bit"],
        "Comments": "https://public.example/comments/123",
    }
    serialized = serialize_mcp_result(raw, indexer_id="pub", settings=settings, include_inspect_token=False)
    assert serialized["Genres"] == ["Electronic", "Ambient"]
    assert serialized["Tags"] == ["flac", "24bit"]
    assert serialized["Comments"] == "https://public.example/comments/123"

    raw_secret_comments = {
        "Title": "Secret Comments",
        "Comments": "https://tracker.example/comments?passkey=secret",
    }
    serialized_secret = serialize_mcp_result(
        raw_secret_comments, indexer_id="priv", settings=settings, include_inspect_token=False
    )
    assert "Comments" not in serialized_secret


async def test_mcp_search_single_flight_coalescing_and_waiter_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_SEARCH_CACHE_TTL_SECONDS=60.0,
    )
    started = asyncio.Event()
    release = asyncio.Event()
    fanout_count = 0

    async def fake_ensure_auth(*, settings: Settings | None = None) -> tuple[str, frozenset[str]]:
        return "cookie", frozenset({"alpha"})

    async def fake_stream(
        indexer_id: str,
        query: str,
        result_queue: asyncio.Queue[dict[str, Any]],
        jackett_cookie: str,
        **kwargs: Any,
    ) -> None:
        nonlocal fanout_count
        fanout_count += 1
        started.set()
        await wait_event(release)
        await result_queue.put(
            {
                "type": "result_batch",
                "indexer_id": indexer_id,
                "data": [{"Title": "Coalesced Result", "Seeders": 42, "InfoHash": "1" * 40}],
            }
        )
        await result_queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    monkeypatch.setattr(mcp_search_module, "ensure_jackett_auth_and_indexers", fake_ensure_auth)
    monkeypatch.setattr("app.api.streaming.queue.stream_jackett_results_for_indexer", fake_stream)

    task1 = asyncio.create_task(mcp_search_torrents(query="coalesce me", settings=settings))
    await wait_event(started)
    task2 = asyncio.create_task(mcp_search_torrents(query="  COALESCE   ME ", settings=settings))
    await asyncio.sleep(0)

    # Cancelling the first waiter must not cancel the shared upstream search for task2
    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task1

    release.set()
    result2 = await task2
    assert fanout_count == 1
    assert result2.total_returned == 1
    assert result2.results[0].Title == "Coalesced Result"
    assert not mcp_search_module._in_flight_searches


async def test_mcp_search_defers_inspect_token_minting_to_top_max_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_inspect_token_store()
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_SEARCH_MAX_LIMIT=50,
        MCP_SEARCH_DEFAULT_LIMIT=20,
        MCP_INSPECT_TOKEN_MAX_ENTRIES=100,
    )
    earlier_token = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/other/?id=earlier", settings=settings)
    assert earlier_token is not None

    async def fake_ensure_auth(*, settings: Settings | None = None) -> tuple[str, frozenset[str]]:
        return "cookie", frozenset({"alpha"})

    async def fake_stream(
        indexer_id: str,
        query: str,
        result_queue: asyncio.Queue[dict[str, Any]],
        jackett_cookie: str,
        **kwargs: Any,
    ) -> None:
        batch = [
            {
                "Title": f"Torrent {i:03d}",
                "Seeders": i,
                "InfoHash": f"{i:040x}",
                "Link": f"{TEST_JACKETT_URL}/dl/alpha/?id={i}",
            }
            for i in range(500)
        ]
        await result_queue.put({"type": "result_batch", "indexer_id": indexer_id, "data": batch})
        await result_queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    monkeypatch.setattr(mcp_search_module, "ensure_jackett_auth_and_indexers", fake_ensure_auth)
    monkeypatch.setattr("app.api.streaming.queue.stream_jackett_results_for_indexer", fake_stream)

    output = await mcp_search_torrents(query="broad", settings=settings)
    assert output.total_found == 500
    assert output.total_returned == 20
    # Only top 50 tokens minted (+ 1 earlier token = 51 <= 100), earlier unrelated token preserved
    assert len(_inspect_token_store) == 51
    assert resolve_inspect_token(earlier_token) == f"{TEST_JACKETT_URL}/dl/other/?id=earlier"


async def test_mcp_search_skips_cache_on_total_failure_and_filters_malformed_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_SEARCH_CACHE_TTL_SECONDS=60.0,
    )
    attempts = 0

    async def fake_ensure_auth(*, settings: Settings | None = None) -> tuple[str, frozenset[str]]:
        return "cookie", frozenset({"alpha"})

    async def fake_stream(
        indexer_id: str,
        query: str,
        result_queue: asyncio.Queue[dict[str, Any]],
        jackett_cookie: str,
        **kwargs: Any,
    ) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await result_queue.put({"type": "indexer_error", "indexer_id": indexer_id, "data": {"error": "down"}})
            return
        await result_queue.put(
            {
                "type": "result_batch",
                "indexer_id": indexer_id,
                "data": [
                    {"Title": "Bad Item", "Seeders": "not-an-int", "InfoHash": "2" * 40},
                    {"Title": "Good Item", "Seeders": 25, "InfoHash": "3" * 40},
                ],
            }
        )
        await result_queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    monkeypatch.setattr(mcp_search_module, "ensure_jackett_auth_and_indexers", fake_ensure_auth)
    monkeypatch.setattr("app.api.streaming.queue.stream_jackett_results_for_indexer", fake_stream)

    # First attempt fails completely -> must NOT be cached
    failed_out = await mcp_search_torrents(query="transient", settings=settings)
    assert failed_out.completed_indexers == []
    assert failed_out.failed_indexers == ["alpha"]
    assert attempts == 1

    # Immediate retry hits Jackett again, skips malformed item, and returns valid item
    ok_out = await mcp_search_torrents(query="transient", settings=settings)
    assert attempts == 2
    assert ok_out.cached is False
    assert ok_out.total_returned == 1
    assert ok_out.results[0].Title == "Good Item"


async def test_mcp_search_diskcache_and_memory_eviction_token_hygiene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.cache import state as cache_state

    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_SEARCH_CACHE_TTL_SECONDS=60.0,
    )

    async def fake_ensure_auth(*, settings: Settings | None = None) -> tuple[str, frozenset[str]]:
        return "cookie", frozenset({"alpha"})

    async def fake_stream(
        indexer_id: str,
        query: str,
        result_queue: asyncio.Queue[dict[str, Any]],
        jackett_cookie: str,
        **kwargs: Any,
    ) -> None:
        await result_queue.put(
            {
                "type": "result_batch",
                "indexer_id": indexer_id,
                "data": [
                    {
                        "Title": "Disk Hygiene Release",
                        "Seeders": 50,
                        "InfoHash": "4" * 40,
                        "Link": f"{TEST_JACKETT_URL}/dl/alpha/?id=42",
                    }
                ],
            }
        )
        await result_queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    monkeypatch.setattr(mcp_search_module, "ensure_jackett_auth_and_indexers", fake_ensure_auth)
    monkeypatch.setattr("app.api.streaming.queue.stream_jackett_results_for_indexer", fake_stream)

    first = await mcp_search_torrents(query="hygiene", settings=settings)
    assert first.results[0].inspect_token is not None

    # 1. Evicting tokens in memory while memory search cache is still warm strips dead token on hit
    reset_inspect_token_store()
    mem_hit = await mcp_search_torrents(query="hygiene", settings=settings)
    assert mem_hit.cached is True
    assert mem_hit.results[0].inspect_token is None

    # 2. Clearing memory search cache so it reloads from diskcache never yields a dead inspect_token
    with cache_state.cache_lock:
        cache_state.search_result_cache.clear()
    disk_hit = await mcp_search_torrents(query="hygiene", settings=settings)
    assert disk_hit.cached is True
    assert disk_hit.results[0].inspect_token is None


async def test_mcp_search_allows_empty_query_for_music_and_book_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(JACKETT_API_URL=TEST_JACKETT_URL, API_KEY=TEST_API_KEY, MCP_SEARCH_CACHE_TTL_SECONDS=0.0)

    async def fake_ensure_auth(*, settings: Settings | None = None) -> tuple[str, frozenset[str]]:
        return "cookie", frozenset({"alpha"})

    async def fake_stream(
        indexer_id: str,
        query: str,
        result_queue: asyncio.Queue[dict[str, Any]],
        jackett_cookie: str,
        **kwargs: Any,
    ) -> None:
        await result_queue.put({"type": "indexer_complete", "indexer_id": indexer_id, "data": None})

    monkeypatch.setattr(mcp_search_module, "ensure_jackett_auth_and_indexers", fake_ensure_auth)
    monkeypatch.setattr("app.api.streaming.queue.stream_jackett_results_for_indexer", fake_stream)

    music_out = await mcp_search_torrents(search_type="music", artist="Daft Punk", settings=settings)
    assert music_out.completed_indexers == ["alpha"]

    book_out = await mcp_search_torrents(search_type="book", author="Frank Herbert", settings=settings)
    assert book_out.completed_indexers == ["alpha"]


def test_public_mcp_serializer_magnet_strict_allowlist_strips_non_allowlisted_params() -> None:
    settings = Settings(JACKETT_API_URL=TEST_JACKETT_URL, API_KEY=TEST_API_KEY)
    infohash = "f" * 40
    raw = {
        "Title": "Allowlist Magnet",
        "MagnetUri": (
            f"magnet:?xt=urn:btih:{infohash}&dn=Fedora+ISO&xl=2048000"
            "&ws=https%3A%2F%2Fpriv.tracker%2Fseed%3Fpasskey%3Dleak1"
            "&mt=https%3A%2F%2Fpriv.tracker%2Fmanifest.json"
            "&x.pe=192.168.1.50:6881"
            "&tr.0=https%3A%2F%2Fpriv.tracker%2Fannounce%3Fpasskey%3Dleak2"
            "&xs.0=https%3A%2F%2Fpriv.tracker%2Ft.torrent"
            "&as.0=https%3A%2F%2Fpriv.tracker%2Falt.torrent"
            "&ws.0=https%3A%2F%2Fpriv.tracker%2Fwebseed"
            "&kt=secret+keywords"
        ),
    }
    item = serialize_mcp_result(raw, indexer_id="priv", settings=settings, include_inspect_token=False)
    assert item["MagnetUri"] == f"magnet:?xt=urn:btih:{infohash}&dn=Fedora+ISO&xl=2048000"
    assert item["Link"] == item["MagnetUri"]
    for forbidden in ("ws=", "mt=", "x.pe=", "tr.0=", "xs.0=", "as.0=", "ws.0=", "kt=", "leak1", "leak2"):
        assert forbidden not in item["MagnetUri"].lower()

    # Blank xt is rejected
    raw_blank_xt = {"Title": "Blank XT", "MagnetUri": "magnet:?xt=%20%20&dn=NoHash&xl=123"}
    blank_item = serialize_mcp_result(raw_blank_xt, indexer_id="priv", settings=settings, include_inspect_token=False)
    assert "MagnetUri" not in blank_item
    assert "Link" not in blank_item


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1:9117/dl/test",
        "http://10.0.0.5:8080/api",
        "http://172.16.0.10/torrent",
        "http://192.168.1.25/details",
        "http://169.254.169.254/latest/meta-data",
        "http://100.64.0.1/internal",
        "http://[::1]:9117/dl",
        "http://[fc00::1]/dl",
        "http://[fe80::1]/dl",
        "http://[::ffff:127.0.0.1]/dl",
        "http://[::ffff:192.168.1.10]/dl",
        "http://localhost/details",
        "http://localhost./details",
        "http://sub.localhost/details",
        "http://nas.local/details",
        "http://jackett.internal/details",
        "http://tracker.lan/details",
        "http://box.home.arpa/details",
        "http://jackett:9117/details",
        "https://tracker.example/dl/0123456789abcdef0123456789abcdef/file.torrent",
        "https://tracker.example/dl/%30123456789abcdef0123456789abcdef/file.torrent",
        "https://tracker.example/passkey/mysecret/torrent",
        "https://tracker.example/dl/authkey/12345",
        "https://tracker.example/dl/torrent_pass=abc/file",
    ],
)
def test_is_internal_or_secret_url_blocks_non_public_hosts_and_secret_paths(blocked_url: str) -> None:
    assert is_internal_or_secret_url(blocked_url, "") is True


def test_is_internal_or_secret_url_allows_public_cdn_hex_posters_and_blocks_download_clients() -> None:
    # Public CDN poster with 32-hex filename + extension must NOT trigger false positive
    poster_url = "https://cdn.example/posters/0123456789abcdef0123456789abcdef.jpg"
    assert is_internal_or_secret_url(poster_url, TEST_JACKETT_URL) is False
    assert is_internal_or_secret_url("https://8.8.8.8/info", TEST_JACKETT_URL) is False

    # Configured QBITTORRENT_URL and TRANSMISSION_URL origins are blocked, malformed ones safely ignored
    qb_url = "https://qb.public-domain.example:8443"
    tr_url = "https://tr.public-domain.example/transmission/rpc"
    assert (
        is_internal_or_secret_url(
            "https://qb.public-domain.example:8443/api/v2/torrents",
            TEST_JACKETT_URL,
            extra_internal_urls=(qb_url, tr_url, "not-a-valid-url", ""),
        )
        is True
    )
    assert (
        is_internal_or_secret_url(
            "https://tr.public-domain.example/other",
            TEST_JACKETT_URL,
            extra_internal_urls=(qb_url, tr_url, "not-a-valid-url", ""),
        )
        is True
    )

    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        QBITTORRENT_URL=qb_url,
        TRANSMISSION_URL=tr_url,
    )
    raw = {
        "Title": "Client Leak Test",
        "Link": f"{qb_url}/torrents/1",
        "Details": f"{tr_url}?id=1",
        "Poster": poster_url,
        "Comments": "http://192.168.1.5/comments",
    }
    serialized = serialize_mcp_result(raw, indexer_id="pub", settings=settings, include_inspect_token=False)
    assert "Link" not in serialized
    assert "Details" not in serialized
    assert "Comments" not in serialized
    assert serialized["Poster"] == poster_url

    cleaned_indexer = mcp_inspect_module._sanitize_indexer_item(
        {"id": "pub", "site_link": f"{qb_url}/"},
        settings,
    )
    assert cleaned_indexer["site_link"] == ""


async def test_mcp_inspect_cache_hit_ttl_lru_and_skip_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.torrent_proxy.validation import TorrentFetchError

    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_INSPECT_CACHE_TTL_SECONDS=60.0,
        MCP_INSPECT_CACHE_MAX_ENTRIES=2,
        MCP_INSPECT_MAX_EXTENSIONS=2,
    )
    tok1 = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=1", settings=settings)
    tok2 = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=2", settings=settings)
    tok3 = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=3", settings=settings)
    tok_err = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=err", settings=settings)
    assert tok1 is not None
    assert tok2 is not None
    assert tok3 is not None
    assert tok_err is not None

    calls: list[str] = []
    fail_once = True

    async def fake_inspect_jackett(
        url: str, *, settings: Settings | None = None, http_client: Any = None
    ) -> dict[str, Any]:
        nonlocal fail_once
        calls.append(url)
        if "id=err" in url and fail_once:
            fail_once = False
            raise TorrentFetchError("upstream transient failure")
        return {
            "source": "torrent",
            "name": f"Torrent {url.rsplit('=', 1)[-1]}",
            "total_size": 300,
            "total_files": 3,
            "truncated": False,
            "files": [
                {"index": 0, "path": "a.mkv", "size": 150},
                {"index": 1, "path": "b.srt", "size": 100},
                {"index": 2, "path": "c.nfo", "size": 50},
            ],
            "extensions": [
                {"extension": ".mkv", "count": 1, "size": 150},
                {"extension": ".srt", "count": 1, "size": 100},
                {"extension": ".nfo", "count": 1, "size": 50},
            ],
            "suspicious_files": [],
            "is_private": False,
            "trackers": [],
            "info_hash": "a" * 40,
        }

    monkeypatch.setattr(mcp_inspect_module, "inspect_jackett_torrent", fake_inspect_jackett)

    # 1. Cold fetch populates cache and caps extensions to 2
    first = await mcp_inspect_torrent(inspect_token=tok1, settings=settings)
    assert first.cached is False
    assert first.extensions_truncated is True
    assert [ext.extension for ext in first.extensions] == [".mkv", ".srt"]
    assert len(calls) == 1

    # 2. Repeated call hits cache without upstream fetch
    second = await mcp_inspect_torrent(inspect_token=tok1, settings=settings)
    assert second.cached is True
    assert second.extensions_truncated is True
    assert len(calls) == 1

    # 3. Skip caching on error -> retry succeeds on second attempt
    with pytest.raises(RuntimeError, match="upstream transient failure"):
        await mcp_inspect_torrent(inspect_token=tok_err, settings=settings)
    assert len(calls) == 2
    recovered = await mcp_inspect_torrent(inspect_token=tok_err, settings=settings)
    assert recovered.cached is False
    assert len(calls) == 3

    # 4. LRU eviction with max_entries=2 (cache currently holds tok1, tok_err; touch tok1 then insert tok2)
    assert (await mcp_inspect_torrent(inspect_token=tok1, settings=settings)).cached is True
    await mcp_inspect_torrent(inspect_token=tok2, settings=settings)
    # tok_err was evicted as LRU; tok1 still cached
    assert (await mcp_inspect_torrent(inspect_token=tok1, settings=settings)).cached is True
    assert len(calls) == 4
    await mcp_inspect_torrent(inspect_token=tok3, settings=settings)
    # tok2 was evicted as LRU
    assert (await mcp_inspect_torrent(inspect_token=tok2, settings=settings)).cached is False
    assert len(calls) == 6

    # 5. TTL expiry via helper
    now = 500.0
    mcp_inspect_module._set_cached_inspect_result("itok_ttl", first, settings=settings, now=now)
    assert mcp_inspect_module._get_cached_inspect_result("itok_ttl", settings=settings, now=now + 59.9) is not None
    assert mcp_inspect_module._get_cached_inspect_result("itok_ttl", settings=settings, now=now + 60.0) is None

    # 6. Cache disabled when TTL=0 or max_entries=0
    disabled_settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_INSPECT_CACHE_TTL_SECONDS=0.0,
    )
    assert mcp_inspect_module._get_cached_inspect_result(tok1, settings=disabled_settings) is None


async def test_mcp_inspect_single_flight_coalescing_and_global_semaphore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_INSPECT_CACHE_TTL_SECONDS=60.0,
        MCP_INSPECT_MAX_CONCURRENT_FETCHES=2,
    )
    tok_shared = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=shared", settings=settings)
    tok_a = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=a", settings=settings)
    tok_b = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=b", settings=settings)
    tok_c = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=c", settings=settings)
    assert tok_shared is not None
    assert tok_a is not None
    assert tok_b is not None
    assert tok_c is not None

    started = asyncio.Event()
    release = asyncio.Event()
    shared_calls = 0

    async def fake_shared_inspect(
        url: str, *, settings: Settings | None = None, http_client: Any = None
    ) -> dict[str, Any]:
        nonlocal shared_calls
        shared_calls += 1
        started.set()
        await wait_event(release)
        return {
            "source": "torrent",
            "name": "Coalesced Torrent",
            "total_size": 100,
            "total_files": 1,
            "truncated": False,
            "files": [{"index": 0, "path": "a.txt", "size": 100}],
            "extensions": [{"extension": ".txt", "count": 1, "size": 100}],
            "suspicious_files": [],
            "is_private": False,
            "trackers": [],
            "info_hash": "b" * 40,
        }

    monkeypatch.setattr(mcp_inspect_module, "inspect_jackett_torrent", fake_shared_inspect)

    # 1. Single-flight coalescing + waiter cancellation leaves other waiter intact
    t1 = asyncio.create_task(mcp_inspect_torrent(inspect_token=tok_shared, settings=settings))
    await wait_event(started)
    t2 = asyncio.create_task(mcp_inspect_torrent(inspect_token=tok_shared, settings=settings))
    await asyncio.sleep(0)

    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1

    release.set()
    res2 = await t2
    assert shared_calls == 1
    assert res2.name == "Coalesced Torrent"
    assert res2.cached is False
    assert not mcp_inspect_module._in_flight_inspects

    # 2. Global semaphore caps concurrent upstream fetches across distinct tokens to 2
    mcp_inspect_module.reset_mcp_inspect_state()
    active = 0
    max_active = 0
    two_running = asyncio.Event()
    sem_release = asyncio.Event()

    async def fake_sem_inspect(
        url: str, *, settings: Settings | None = None, http_client: Any = None
    ) -> dict[str, Any]:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        if active == 2:
            two_running.set()
        await wait_event(sem_release)
        active -= 1
        return {
            "source": "torrent",
            "name": "Sem Torrent",
            "total_size": 10,
            "total_files": 1,
            "truncated": False,
            "files": [{"index": 0, "path": "x.bin", "size": 10}],
            "extensions": [{"extension": ".bin", "count": 1, "size": 10}],
            "suspicious_files": [],
            "is_private": False,
            "trackers": [],
            "info_hash": "c" * 40,
        }

    monkeypatch.setattr(mcp_inspect_module, "inspect_jackett_torrent", fake_sem_inspect)

    tasks = [
        asyncio.create_task(mcp_inspect_torrent(inspect_token=tok, settings=settings)) for tok in (tok_a, tok_b, tok_c)
    ]
    await wait_event(two_running)
    await asyncio.sleep(0.01)
    assert active == 2
    assert max_active == 2

    # magnet_uri inspection must NOT block on the upstream fetch semaphore and must remain uncached
    magnet_res = await mcp_inspect_torrent(
        magnet_uri=f"magnet:?xt=urn:btih:{'d' * 40}&dn=QuickMagnet",
        settings=settings,
    )
    assert magnet_res.source == "magnet"
    assert magnet_res.cached is False
    assert magnet_res.extensions_truncated is False

    sem_release.set()
    results = await asyncio.gather(*tasks)
    assert len(results) == 3
    assert max_active == 2


async def test_lifespan_shutdown_cancels_in_flight_mcp_searches_and_inspects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import create_app

    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        APP_AUTH_TOKEN=TEST_APP_AUTH_TOKEN,
        MCP_SEARCH_CACHE_TTL_SECONDS=0.0,
    )
    search_started = asyncio.Event()
    search_cancelled = asyncio.Event()
    inspect_started = asyncio.Event()
    inspect_cancelled = asyncio.Event()

    async def fake_ensure_auth(*, settings: Settings | None = None) -> tuple[str, frozenset[str]]:
        search_started.set()
        try:
            await asyncio.sleep(60.0)
        except asyncio.CancelledError:
            search_cancelled.set()
            raise
        return "cookie", frozenset({"alpha"})

    async def fake_slow_inspect(
        url: str, *, settings: Settings | None = None, http_client: Any = None
    ) -> dict[str, Any]:
        inspect_started.set()
        try:
            await asyncio.sleep(60.0)
        except asyncio.CancelledError:
            inspect_cancelled.set()
            raise
        return {}

    monkeypatch.setattr(mcp_search_module, "ensure_jackett_auth_and_indexers", fake_ensure_auth)
    monkeypatch.setattr(mcp_inspect_module, "inspect_jackett_torrent", fake_slow_inspect)

    app = create_app(settings=settings, circuit_breaker_instance=CircuitBreaker(settings=settings))
    tok = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=shutdown", settings=settings)
    assert tok is not None

    async with app.router.lifespan_context(app):
        search_waiter = asyncio.create_task(mcp_search_torrents(query="shutdown test", settings=settings))
        inspect_waiter = asyncio.create_task(mcp_inspect_torrent(inspect_token=tok, settings=settings))
        await wait_event(search_started)
        await wait_event(inspect_started)
        # Cancel outer waiters so detached shielded tasks remain in-flight
        search_waiter.cancel()
        inspect_waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await search_waiter
        with pytest.raises(asyncio.CancelledError):
            await inspect_waiter
        assert mcp_search_module._in_flight_searches
        assert mcp_inspect_module._in_flight_inspects

    # Exiting lifespan must have cancelled and awaited both detached tasks
    assert search_cancelled.is_set()
    assert inspect_cancelled.is_set()
    assert not mcp_search_module._in_flight_searches
    assert not mcp_inspect_module._in_flight_inspects


@pytest.mark.asyncio
async def test_mcp_deferred_serialization_runs_at_most_max_limit_and_preserves_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.mcp_search import collect as collect_module
    from app.services.mcp_serializer import (
        extract_candidate_dl_url as real_extract_dl,
    )
    from app.services.mcp_serializer import (
        serialize_mcp_result as real_serialize,
    )

    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_SEARCH_DEFAULT_LIMIT=5,
        MCP_SEARCH_MAX_LIMIT=5,
    )

    serialize_calls = 0
    extract_calls = 0

    def spy_serialize(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal serialize_calls
        serialize_calls += 1
        return real_serialize(*args, **kwargs)

    def spy_extract(raw: dict[str, Any]) -> str | None:
        nonlocal extract_calls
        extract_calls += 1
        return real_extract_dl(raw)

    monkeypatch.setattr(collect_module, "serialize_mcp_result", spy_serialize)
    monkeypatch.setattr(collect_module, "extract_candidate_dl_url", spy_extract)

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    batch: list[dict[str, Any]] = [
        # Tie on Seeders=50, Size=1000, Title="Same" -> arrival order must be preserved
        {"Title": "Same", "Seeders": 50, "Size": 1000, "Description": f"first {TEST_API_KEY}"},
        {"Title": "Same", "Seeders": 50, "Size": 1000, "Description": "second"},
        # Malformed top-K entry (Title non-string triggers ValidationError)
        {"Title": ["bad"], "Seeders": 999, "Size": 1000, "DownloadLink": f"{TEST_JACKETT_URL}/dl/idx/?id=bad"},
    ]
    for i in range(25):
        batch.append(
            {
                "Title": f"Item {i:02d}",
                "Seeders": i,
                "Size": 500 + i,
                "DownloadLink": f"{TEST_JACKETT_URL}/dl/idx/?id={i}",
            }
        )
    await queue.put({"type": "result_batch", "indexer_id": "alpha", "data": batch})
    await queue.put({"type": "indexer_complete", "indexer_id": "alpha"})

    collected, completed, failed, errors = await collect_module.collect_queue_results(
        queue,
        ["alpha"],
        deduplicator=None,
        deadline_seconds=5.0,
        settings=settings,
    )
    assert serialize_calls == 0
    assert extract_calls == 0
    assert completed == {"alpha"}
    assert not failed
    assert not errors

    items, total_found = collect_module.finalize_top_results(collected, settings)
    assert serialize_calls == settings.MCP_SEARCH_MAX_LIMIT
    assert extract_calls == len(items)
    assert len(items) == 4  # 1 malformed skipped out of top 5
    assert total_found == len(collected) - 1
    assert items[0]["Title"] == "Same"
    assert TEST_API_KEY not in str(items[0].get("Description", ""))
    assert items[1]["Title"] == "Same"
    assert items[1].get("Description") == "second"
    assert items[2]["Title"] == "Item 24"
    assert "inspect_token" in items[2]
    assert "DownloadLink" not in items[2]


@pytest.mark.asyncio
async def test_mcp_collect_queue_results_yields_cooperatively_on_time_slice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.mcp_search import collect as collect_module

    fake_now = 10.0

    def fake_monotonic() -> float:
        nonlocal fake_now
        fake_now += 0.006
        return fake_now

    sleep_zero_calls = 0
    real_sleep = asyncio.sleep

    async def spy_sleep(delay: float, *args: Any, **kwargs: Any) -> Any:
        nonlocal sleep_zero_calls
        if delay == 0:
            sleep_zero_calls += 1
        return await real_sleep(delay, *args, **kwargs)

    monkeypatch.setattr("app.services.mcp_search.collect.time.monotonic", fake_monotonic)
    monkeypatch.setattr("app.services.mcp_search.collect.asyncio.sleep", spy_sleep)

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for i in range(4):
        await queue.put({"type": "result", "indexer_id": "alpha", "data": {"Title": f"T{i}", "Seeders": i}})
    await queue.put({"type": "indexer_complete", "indexer_id": "alpha"})

    settings = Settings(JACKETT_API_URL=TEST_JACKETT_URL, API_KEY=TEST_API_KEY)
    collected, _, _, _ = await collect_module.collect_queue_results(
        queue,
        ["alpha"],
        deduplicator=None,
        deadline_seconds=5.0,
        settings=settings,
        yield_slice_seconds=0.005,
    )
    assert len(collected) == 4
    assert sleep_zero_calls >= 3


@pytest.mark.asyncio
async def test_mcp_list_indexers_generation_cache_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.routes import IndexerStatusItem
    from app.services.cache import indexers as cache_indexers
    from app.services.mcp_search import indexers_cache as mcp_indexers_cache
    from app.services.mcp_search.inspect import mcp_list_indexers

    settings = Settings(JACKETT_API_URL=TEST_JACKETT_URL, API_KEY=TEST_API_KEY)
    cb = CircuitBreaker(settings=settings)
    sample_indexers: list[Any] = [
        {"id": "alpha", "site_link": "https://alpha.example/", "categories": ["Movies"], "description": "ok"},
        {"id": "beta", "site_link": f"{TEST_JACKETT_URL}/secret", "categories": ["TV"], "description": TEST_API_KEY},
    ]
    cache_indexers.set_detailed_configured_indexers_in_cache(sample_indexers, settings=settings)

    sanitize_calls = 0
    validate_calls = 0
    real_sanitize = mcp_inspect_module._sanitize_indexer_item
    real_validate = IndexerStatusItem.model_validate

    def spy_sanitize(raw: Any, cur: Settings) -> dict[str, Any]:
        nonlocal sanitize_calls
        sanitize_calls += 1
        return real_sanitize(raw, cur)

    def spy_validate(obj: Any, *args: Any, **kwargs: Any) -> IndexerStatusItem:
        nonlocal validate_calls
        validate_calls += 1
        return real_validate(obj, *args, **kwargs)

    monkeypatch.setattr(mcp_inspect_module, "_sanitize_indexer_item", spy_sanitize)
    monkeypatch.setattr("app.services.mcp_search.indexers_cache.IndexerStatusItem.model_validate", spy_validate)

    # 1. Warm cache: repeated calls reuse snapshot (sanitize/validate run once per indexer)
    out1 = await mcp_list_indexers(settings=settings, circuit_breaker=cb)
    out2 = await mcp_list_indexers(settings=settings, circuit_breaker=cb)
    assert out1.total == 2
    assert out2 == out1
    assert out1.indexers is not out2.indexers
    assert sanitize_calls == 2
    assert validate_calls == 2

    # 2. Circuit breaker generation change invalidates snapshot but reuses base items
    cb.record_failure("alpha")
    out3 = await mcp_list_indexers(settings=settings, circuit_breaker=cb)
    assert out3.indexers[0].consecutive_failures == 1
    assert sanitize_calls == 2
    assert validate_calls == 2

    # 3. Open circuit breaker bypasses snapshot for live cooldown_remaining_s while reusing base items
    fake_now = 200.0
    monkeypatch.setattr("app.services.resilience.time.monotonic", lambda: fake_now)
    for _ in range(settings.CIRCUIT_BREAKER_FAILURE_THRESHOLD):
        cb.record_failure("alpha")
    open1 = await mcp_list_indexers(settings=settings, circuit_breaker=cb)
    fake_now += 10.0
    open2 = await mcp_list_indexers(settings=settings, circuit_breaker=cb)
    assert open1.indexers[0].circuit_state == "open"
    assert open2.indexers[0].cooldown_remaining_s < open1.indexers[0].cooldown_remaining_s
    assert sanitize_calls == 2

    # 4. Settings redaction change invalidates base & snapshot cache
    alt_settings = Settings(JACKETT_API_URL=TEST_JACKETT_URL, API_KEY="rotated-key")
    await mcp_list_indexers(settings=alt_settings, circuit_breaker=cb)
    assert sanitize_calls == 4

    # 5. Catalog cache refresh (cache_generation bump) invalidates base & snapshot cache
    cache_indexers.set_detailed_configured_indexers_in_cache(sample_indexers, settings=settings)
    await mcp_list_indexers(settings=settings, circuit_breaker=cb)
    assert sanitize_calls == 6

    # 6. Monkeypatched loader bypasses derived cache safely
    async def patched_loader(*, refresh: bool = False, settings: Settings | None = None) -> list[Any]:
        return [{"id": "patched", "site_link": "https://patched.example/", "categories": ["Movies"]}]

    monkeypatch.setattr(mcp_inspect_module, "load_detailed_indexers", patched_loader)
    patched_out = await mcp_list_indexers(settings=settings, circuit_breaker=cb)
    assert [i.id for i in patched_out.indexers] == ["patched"]
    assert sanitize_calls == 7

    # 7. reset_mcp_inspect_state clears derived caches
    mcp_inspect_module.reset_mcp_inspect_state()
    assert mcp_indexers_cache._cached_mcp_base_indexers is None
    assert mcp_indexers_cache._cached_mcp_indexers_snapshot is None


def test_min_heap_cache_pruning_lru_touches_overwrites_variable_ttls_and_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import mcp_serializer as serializer_module
    from app.services.cache import negative as negative_cache_module
    from app.services.cache import search as search_cache_module
    from app.services.cache import state as cache_state_module
    from app.services.mcp_search.schemas import McpInspectOutput

    # 1. Inspect token store: LRU touch + expiry + high-churn tombstone compaction
    tok_settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_INSPECT_TOKEN_TTL_SECONDS=10.0,
        MCP_INSPECT_TOKEN_MAX_ENTRIES=4,
    )
    t_old = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=old", settings=tok_settings, now=100.0)
    t_new = issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=new", settings=tok_settings, now=105.0)
    assert t_old is not None
    assert t_new is not None
    # Touch t_old via resolve (moves t_old behind t_new in OrderedDict)
    assert serializer_module.resolve_inspect_token(t_old, now=106.0) is not None
    # At t=111.0, t_old is expired even though it is at the back of the OrderedDict
    issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=trigger", settings=tok_settings, now=111.0)
    assert t_old not in serializer_module._inspect_token_store
    assert t_new in serializer_module._inspect_token_store

    # High churn triggers tombstone compaction (heap bounded <= max_entries)
    for i in range(80):
        issue_inspect_token(f"{TEST_JACKETT_URL}/dl/idx/?id=churn{i}", settings=tok_settings, now=112.0 + i * 0.01)
    assert len(serializer_module._inspect_token_store) == 4
    assert len(serializer_module._inspect_token_expiry_heap) <= 64

    # 2. Search cache: overwritten key with longer TTL is NOT evicted by stale heap entry + direct .clear() safety
    search_settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY=TEST_API_KEY,
        MCP_SEARCH_CACHE_TTL_SECONDS=60.0,
        MCP_SEARCH_CACHE_MAX_ENTRIES=4,
    )
    search_cache_module.set_search_results_in_cache(
        "k1", {"v": 1}, ttl_seconds=5.0, settings=search_settings, now=200.0
    )
    search_cache_module.set_search_results_in_cache(
        "k1", {"v": 2}, ttl_seconds=50.0, settings=search_settings, now=201.0
    )
    search_cache_module.set_search_results_in_cache(
        "k2", {"v": 3}, ttl_seconds=50.0, settings=search_settings, now=206.0
    )
    assert search_cache_module.get_search_results_from_cache("k1", settings=search_settings, now=206.0) == {"v": 2}
    cache_state_module.search_result_cache.clear()
    search_cache_module.set_search_results_in_cache(
        "k3", {"v": 4}, ttl_seconds=50.0, settings=search_settings, now=207.0
    )
    assert search_cache_module.get_search_results_from_cache("k3", settings=search_settings, now=207.0) == {"v": 4}

    # 3. MCP inspect result cache: overwritten key + min-heap expiry
    sample_out = McpInspectOutput(
        source="magnet",
        total_size=0,
        total_files=0,
        files=[],
        extensions=[],
        suspicious_files=[],
        trackers=[],
    )
    mcp_inspect_module._set_cached_inspect_result(
        "m1", sample_out, settings=Settings(MCP_INSPECT_CACHE_TTL_SECONDS=5.0), now=300.0
    )
    mcp_inspect_module._set_cached_inspect_result(
        "m1", sample_out, settings=Settings(MCP_INSPECT_CACHE_TTL_SECONDS=50.0), now=301.0
    )
    mcp_inspect_module._set_cached_inspect_result(
        "m2", sample_out, settings=Settings(MCP_INSPECT_CACHE_TTL_SECONDS=50.0), now=306.0
    )
    assert (
        mcp_inspect_module._get_cached_inspect_result(
            "m1", settings=Settings(MCP_INSPECT_CACHE_TTL_SECONDS=50.0), now=306.0
        )
        is not None
    )

    # 4. Negative caches: variable TTLs, overwrite, and compaction
    neg_now = 400.0
    monkeypatch.setattr("app.services.cache.negative.time.monotonic", lambda: neg_now)
    neg_settings = Settings(NEGATIVE_CACHE_MAX_ENTRIES=4, TORZNAB_UNSUPPORTED_CACHE_TTL_SECONDS=30.0)
    negative_cache_module.record_torznab_unsupported_in_cache(
        "idx", "movie", (), ttl_seconds=5.0, settings=neg_settings
    )
    negative_cache_module.record_torznab_unsupported_in_cache(
        "idx", "movie", (), ttl_seconds=50.0, settings=neg_settings
    )
    neg_now = 406.0
    negative_cache_module.record_torznab_unsupported_in_cache(
        "idx2", "movie", (), ttl_seconds=50.0, settings=neg_settings
    )
    assert negative_cache_module.is_torznab_query_unsupported_in_cache("idx", "movie", ()) is True
    for i in range(70):
        negative_cache_module.record_browse_backend_unsupported_in_cache(
            f"b{i}", "api", (), ttl_seconds=50.0, settings=neg_settings
        )
    assert len(cache_state_module.browse_negative_cache) == 4
    assert len(cache_state_module.browse_negative_expiry_heap) <= 64


def test_sanitize_error_text_scrubs_tracker_secret_params_userinfo_and_uppercase_internal_urls() -> None:
    settings = Settings(
        JACKETT_API_URL="http://jackett:9117",
        QBITTORRENT_URL="http://qb.internal:8080",
        TRANSMISSION_URL="https://tr.internal:9091/transmission/rpc",
    )
    raw = (
        "Tracker failed https://alice:s3cr3t@tracker.example/announce?"
        "passkey=pk1&authkey=ak2&torrent_pass=tp3&rsskey=rk4&token=tk5&auth=au6&key=ky7&secret=sc8 "
        "frag=https://tracker.example/page#token=fragtok&monkey=1&author=tolkien "
        "upstream=HTTP://JACKETT:9117/dl/x?apikey=ap9 "
        "qb=HTTP://QB.INTERNAL:8080/api tr=HTTPS://TR.INTERNAL:9091/TRANSMISSION/RPC"
    )
    cleaned = sanitize_error_text(raw, settings=settings)
    for forbidden in (
        "alice:s3cr3t",
        "pk1",
        "ak2",
        "tp3",
        "rk4",
        "tk5",
        "au6",
        "ky7",
        "sc8",
        "fragtok",
        "ap9",
        "JACKETT:9117",
        "QB.INTERNAL:8080",
        "TR.INTERNAL:9091",
    ):
        assert forbidden not in cleaned
    assert "https://[REDACTED]@tracker.example/announce?" in cleaned
    assert "monkey=1" in cleaned
    assert "author=tolkien" in cleaned
    assert "[REDACTED_URL]" in cleaned


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.1/dl/test",
        "http://0177.0.0.1/dl/test",
        "http://0x7f.0.0.1/dl/test",
        "http://10.1/dl/test",
        "http://2130706433/dl/test",
        "http://[64:ff9b::7f00:1]/dl/test",
        "http://[64:ff9b::c0a8:101]/dl/test",
        "http://[2002:7f00:1::1]/dl/test",
        "https://tracker.example/torrent#passkey=abc123",
        "https://tracker.example/torrent#/dl?token=xyz789",
        "https://tracker.example/torrent#foo=1&torrent_pass=secret",
    ],
)
def test_is_internal_or_secret_url_blocks_nonstandard_ipv4_nat64_6to4_and_fragment_secrets(
    blocked_url: str,
) -> None:
    assert is_internal_or_secret_url(blocked_url, "") is True


def test_is_public_tracker_url_validates_schemes_hosts_credentials_and_internal_services() -> None:
    from app.services.mcp_url_policy import is_public_tracker_url

    jackett_url = "https://jackett.public.example:9117"
    qb_url = "https://qb.public.example:8443"
    tr_url = "https://tr.public.example/transmission/rpc"
    extra = (qb_url, tr_url, "not-a-url", "")

    for allowed in (
        "https://tracker.opentrackr.org",
        "http://tracker.opentrackr.org:1337/announce",
        "udp://tracker.opentrackr.org:1337",
        "ws://tracker.openwebtorrent.com",
        "wss://tracker.openwebtorrent.com",
        "http://[2606:4700:4700::1111]",
        "http://[64:ff9b::8.8.8.8]",
    ):
        assert is_public_tracker_url(allowed, jackett_url, extra_internal_urls=extra) is True

    for rejected in (
        "",
        "   ",
        "ftp://tracker.example/announce",
        "https://tracker.example/announce\n",
        "https://tracker.example:99999/announce",
        "https://user:pass@tracker.example/announce",
        "https://tracker.example/announce?passkey=abc",
        "https://tracker.example/announce#token=abc",
        "https://tracker.example/0123456789abcdef0123456789abcdef/announce",
        "http://127.0.0.1/announce",
        "http://127.1/announce",
        "http://[64:ff9b::7f00:1]/announce",
        "http://[2001:db8::1]/announce",
        "udp://jackett.public.example",
        "https://qb.public.example",
        "https://tr.public.example",
    ):
        assert is_public_tracker_url(rejected, jackett_url, extra_internal_urls=extra) is False


def test_redact_tracker_text_preserves_ipv6_brackets_and_mcp_inspect_filters_and_caps_trackers() -> None:
    from app.services.torrent_proxy.inspect import _redact_tracker_text

    assert _redact_tracker_text("http://[2001:db8::1]:8080/announce?passkey=secret") == "http://[2001:db8::1]"
    assert _redact_tracker_text("udp://[2606:4700:4700::1111]:6969/announce") == "udp://[2606:4700:4700::1111]"
    assert _redact_tracker_text("https://tracker.example:443/announce?passkey=abc") == "https://tracker.example"

    settings = Settings(
        JACKETT_API_URL="https://jackett.public.example:9117",
        QBITTORRENT_URL="https://qb.public.example:8443",
        TRANSMISSION_URL="https://tr.public.example/transmission/rpc",
        MCP_INSPECT_MAX_TRACKERS=3,
    )
    raw_meta: dict[str, Any] = {
        "source": "torrent",
        "name": "TrackerFilterTest",
        "total_size": 100,
        "total_files": 1,
        "files": [],
        "extensions": [],
        "suspicious_files": [],
        "trackers": [
            "http://127.0.0.1",
            "http://127.1",
            "http://[64:ff9b::7f00:1]",
            "https://jackett.public.example",
            "https://qb.public.example",
            "https://tr.public.example",
            "https://user:pass@tracker.example",
            "udp://public1.example",
            "https://public2.example",
            "http://[2606:4700:4700::1111]",
            "wss://public4.example",
        ],
    }
    output = mcp_inspect_module._apply_mcp_inspect_caps(raw_meta, settings)
    assert output.trackers == [
        "udp://public1.example",
        "https://public2.example",
        "http://[2606:4700:4700::1111]",
    ]
