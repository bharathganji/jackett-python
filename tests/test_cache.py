import os
import stat
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from diskcache import Cache

from app.config import reset_settings_cache
from app.services import cache as cache_module
from app.services.cache import DetailedIndexer
from app.services.cache import disk as cache_disk
from app.services.cache import state as cache_state


def test_cache_key_detailed_is_versioned() -> None:
    assert cache_module.CACHE_KEY_DETAILED == "configured_indexers_detailed_v6"


def test_set_detailed_configured_indexers_validates_categories() -> None:
    mock_cache = MagicMock()
    payload: list[DetailedIndexer] = [
        {
            "id": "1337x",
            "site_link": "https://1337x.to/",
            "categories": ["Movies"],
        }
    ]

    with patch.object(cache_state, "cache", mock_cache):
        assert cache_module.set_detailed_configured_indexers_in_cache(payload) is True
        mock_cache.set.assert_called_once_with(
            "configured_indexers_detailed_v6",
            payload,
            expire=cache_module.CACHE_DURATION,
        )
        # No redundant cache.get verification read
        mock_cache.get.assert_not_called()


def test_set_detailed_configured_indexers_rejects_missing_or_invalid_categories() -> None:
    mock_cache = MagicMock()
    invalid_missing = [{"id": "1337x", "site_link": "https://1337x.to/"}]
    invalid_items = [{"id": "1337x", "site_link": "https://1337x.to/", "categories": [{"id": "2000"}]}]

    with patch.object(cache_state, "cache", mock_cache):
        assert cache_module.set_detailed_configured_indexers_in_cache(invalid_missing) is False  # type: ignore[arg-type]
        assert cache_module.set_detailed_configured_indexers_in_cache(invalid_items) is False  # type: ignore[arg-type]
        mock_cache.set.assert_not_called()


def test_in_memory_indexer_cache_hit_avoids_diskcache_get_and_falls_back_on_expiry() -> None:
    mock_cache = MagicMock()
    payload: list[DetailedIndexer] = [{"id": "1337x", "site_link": "https://1337x.to/", "categories": ["Movies"]}]
    mock_cache.get.return_value = (payload, time.time() + 120.0)

    with patch.object(cache_state, "cache", mock_cache):
        assert cache_module.set_detailed_configured_indexers_in_cache(payload) is True
        # Warm hit served from memory without touching diskcache.get
        assert cache_module.get_detailed_configured_indexers_from_cache() == payload
        mock_cache.get.assert_not_called()

        # Simulate expiry of in-memory entry -> falls back to diskcache.get(key, expire_time=True)
        cache_state.indexer_memory_cache[cache_module.CACHE_KEY_DETAILED] = (payload, time.monotonic() - 1)
        assert cache_module.get_detailed_configured_indexers_from_cache() == payload
        mock_cache.get.assert_called_once_with(cache_module.CACHE_KEY_DETAILED, expire_time=True)

        # In-memory TTL was populated with remaining ~120s instead of resetting to 86400s
        _, expires_at = cache_state.indexer_memory_cache[cache_module.CACHE_KEY_DETAILED]
        remaining = expires_at - time.monotonic()
        assert 0.0 < remaining <= 125.0


def test_empty_diskcache_instance_is_not_treated_as_falsy(tmp_path: Path) -> None:
    real_cache = Cache(str(tmp_path / "empty_diskcache"))
    try:
        assert not real_cache
        payload: list[DetailedIndexer] = [{"id": "yts", "site_link": "https://yts.mx/", "categories": ["Movies"]}]
        with patch.object(cache_state, "cache", real_cache):
            assert cache_module.set_detailed_configured_indexers_in_cache(payload) is True
            assert cache_module.set_configured_indexers_in_cache(["yts"]) is True
            cache_state.indexer_memory_cache.clear()
            assert cache_module.get_detailed_configured_indexers_from_cache() == payload
            assert cache_module.get_configured_indexers_from_cache() == ["yts"]
    finally:
        real_cache.close()


def test_empty_list_is_valid_cache_hit_in_memory_and_disk(tmp_path: Path) -> None:
    real_cache = Cache(str(tmp_path / "empty_list_cache"))
    try:
        with patch.object(cache_state, "cache", real_cache):
            assert cache_module.set_configured_indexers_in_cache([]) is True
            assert cache_module.get_configured_indexers_from_cache() == []

            assert cache_module.set_detailed_configured_indexers_in_cache([]) is True
            assert cache_module.get_detailed_configured_indexers_from_cache() == []

            # Clear in-memory cache -> diskcache read still returns [] as a valid hit
            cache_state.indexer_memory_cache.clear()
            assert cache_module.get_configured_indexers_from_cache() == []
            assert cache_module.get_detailed_configured_indexers_from_cache() == []
    finally:
        real_cache.close()


def test_diskcache_read_preserves_remaining_ttl_with_real_diskcache(tmp_path: Path) -> None:
    real_cache = Cache(str(tmp_path / "ttl_cache"))
    try:
        payload: list[DetailedIndexer] = [{"id": "yts", "site_link": "https://yts.mx/", "categories": ["Movies"]}]
        real_cache.set(cache_module.CACHE_KEY, ["yts"], expire=60)
        real_cache.set(cache_module.CACHE_KEY_DETAILED, payload, expire=90)

        with patch.object(cache_state, "cache", real_cache):
            assert cache_module.get_configured_indexers_from_cache() == ["yts"]
            assert cache_module.get_detailed_configured_indexers_from_cache() == payload

            _, simple_exp = cache_state.indexer_memory_cache[cache_module.CACHE_KEY]
            _, detailed_exp = cache_state.indexer_memory_cache[cache_module.CACHE_KEY_DETAILED]
            assert 0.0 < (simple_exp - time.monotonic()) <= 65.0
            assert 0.0 < (detailed_exp - time.monotonic()) <= 95.0
    finally:
        real_cache.close()


def test_cache_dir_resolved_lazily_from_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_dir = tmp_path / "custom_env_cache"
    monkeypatch.setenv("CACHE_DIR", str(custom_dir))
    reset_settings_cache()

    disk_cache = cache_disk.get_disk_cache()
    assert disk_cache is not None
    assert custom_dir.exists()


def test_cookie_stays_in_memory_only_and_cache_permissions_are_restricted(tmp_path: Path) -> None:
    cache_dir = Path(cache_state.CACHE_DIR)
    # Lazy init: directory does not exist yet
    assert not cache_dir.exists()

    canary_cookie = "CANARY_JACKETT_SESSION_COOKIE_SECRET"
    assert cache_module.set_jackett_cookie_in_cache(canary_cookie) is True
    assert cache_module.get_jackett_cookie_from_cache() == canary_cookie
    # Setting cookie alone does not even touch diskcache
    assert not cache_dir.exists()

    # Trigger diskcache initialization via indexer write
    payload: list[DetailedIndexer] = [{"id": "idx1", "site_link": "https://idx1.example", "categories": ["Movies"]}]
    assert cache_module.set_detailed_configured_indexers_in_cache(payload) is True
    assert cache_dir.exists()

    dir_mode = stat.S_IMODE(os.stat(cache_dir).st_mode)
    assert (dir_mode & 0o077) == 0, f"cache_dir too permissive: {oct(dir_mode)}"

    for fname in os.listdir(cache_dir):
        fpath = cache_dir / fname
        if fpath.is_file():
            file_mode = stat.S_IMODE(os.stat(fpath).st_mode)
            assert (file_mode & 0o077) == 0, f"{fname} too permissive: {oct(file_mode)}"
            assert canary_cookie.encode() not in fpath.read_bytes()


def test_cookie_expires_in_memory_after_ttl() -> None:
    assert cache_module.set_jackett_cookie_in_cache("expiring_cookie") is True
    assert cache_module.get_jackett_cookie_from_cache() == "expiring_cookie"

    # Simulate expiry
    cache_state.memory_cache[cache_module.CACHE_KEY_COOKIE] = ("expiring_cookie", time.monotonic() - 1)
    assert cache_module.get_jackett_cookie_from_cache() is None


def test_legacy_diskcache_cookie_is_purged_on_startup(tmp_path: Path) -> None:
    cache_dir = Path(cache_state.CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    legacy = Cache(str(cache_dir))
    legacy.set(cache_module.CACHE_KEY_COOKIE, "LEGACY_PLAINTEXT_COOKIE", expire=3600)
    legacy.close()

    disk_cache = cache_disk.get_disk_cache()
    assert disk_cache is not None
    assert disk_cache.get(cache_module.CACHE_KEY_COOKIE) is None


def test_memory_cache_and_stale_fallback_work_when_diskcache_unavailable() -> None:
    payload: list[DetailedIndexer] = [{"id": "1337x", "site_link": "https://1337x.to/", "categories": ["Movies"]}]
    with patch.object(cache_state, "cache", None):
        assert cache_module.set_configured_indexers_in_cache(["1337x"]) is True
        assert cache_module.get_configured_indexers_from_cache() == ["1337x"]

        assert cache_module.set_detailed_configured_indexers_in_cache(payload) is True
        assert cache_module.get_detailed_configured_indexers_from_cache() == payload
        assert cache_module.get_stale_detailed_indexers_from_cache() == payload

        # Writing an empty list preserves prior stale fallback
        assert cache_module.set_detailed_configured_indexers_in_cache([]) is True
        assert cache_module.get_stale_detailed_indexers_from_cache() == payload


def test_memory_cache_succeeds_when_diskcache_set_raises() -> None:
    mock_cache = MagicMock()
    mock_cache.set.side_effect = OSError("disk full")
    payload: list[DetailedIndexer] = [{"id": "yts", "site_link": "https://yts.mx/", "categories": ["Movies"]}]

    with patch.object(cache_state, "cache", mock_cache):
        assert cache_module.set_configured_indexers_in_cache(["yts"]) is True
        assert cache_module.get_configured_indexers_from_cache() == ["yts"]

        assert cache_module.set_detailed_configured_indexers_in_cache(payload) is True
        assert cache_module.get_detailed_configured_indexers_from_cache() == payload
        assert cache_module.get_stale_detailed_indexers_from_cache() == payload


def test_close_cache_closes_handle_and_is_idempotent() -> None:
    mock_cache = MagicMock()
    with patch.object(cache_state, "cache", mock_cache):
        cache_module.close_cache()
        mock_cache.close.assert_called_once()
        assert cache_state.cache is cache_state.UNSET
        # Second call is a safe no-op
        cache_module.close_cache()
        mock_cache.close.assert_called_once()

    # Safe when cache is None or close raises
    failing_cache = MagicMock()
    failing_cache.close.side_effect = RuntimeError("already closed")
    with patch.object(cache_state, "cache", failing_cache):
        cache_module.close_cache()
        assert cache_state.cache is cache_state.UNSET


def test_set_stale_fallback_indexers_in_memory_skips_diskcache_and_uses_short_ttl() -> None:
    mock_cache = MagicMock()
    payload: list[DetailedIndexer] = [{"id": "1337x", "site_link": "https://1337x.to/", "categories": ["Movies"]}]

    with patch.object(cache_state, "cache", mock_cache):
        cache_module.set_stale_fallback_indexers_in_memory(payload, ttl_seconds=15.0)
        mock_cache.set.assert_not_called()

        assert cache_module.get_detailed_configured_indexers_from_cache() == payload
        assert cache_module.get_configured_indexers_from_cache() == ["1337x"]

        _, detailed_exp = cache_state.indexer_memory_cache[cache_module.CACHE_KEY_DETAILED]
        _, simple_exp = cache_state.indexer_memory_cache[cache_module.CACHE_KEY]
        assert 0.0 < (detailed_exp - time.monotonic()) <= 16.0
        assert 0.0 < (simple_exp - time.monotonic()) <= 16.0

        # ttl_seconds == 0 does not cache in memory at all
        cache_state.indexer_memory_cache.clear()
        cache_module.set_stale_fallback_indexers_in_memory(payload, ttl_seconds=0.0)
        assert cache_module.CACHE_KEY_DETAILED not in cache_state.indexer_memory_cache
        assert cache_module.CACHE_KEY not in cache_state.indexer_memory_cache


def test_capabilities_map_stays_synchronized_across_write_disk_load_stale_expiry_and_reset(tmp_path: Path) -> None:
    from app.services.torznab import IndexerSearchCapabilities

    caps_a: IndexerSearchCapabilities = {"search": ["q"], "movie_search": ["imdbid", "q"], "tv_search": []}
    caps_b: IndexerSearchCapabilities = {
        "search": ["q"],
        "movie_search": [],
        "tv_search": ["tvdbid", "season", "ep"],
    }
    payload: list[DetailedIndexer] = [
        {"id": "idx_a", "site_link": "https://a.test/", "categories": ["Movies"], "search_capabilities": caps_a},
        {"id": "idx_b", "site_link": "https://b.test/", "categories": ["TV"], "search_capabilities": caps_b},
    ]

    disk = Cache(str(tmp_path / "caps_cache"))
    try:
        with patch.object(cache_state, "cache", disk):
            assert cache_module.set_detailed_configured_indexers_in_cache(payload) is True
            assert cache_module.get_indexer_search_capabilities_from_cache("idx_a") == caps_a
            assert cache_module.get_all_indexer_search_capabilities_from_cache() == {
                "idx_a": caps_a,
                "idx_b": caps_b,
            }

            # Clear in-memory state to force diskcache load
            cache_state.indexer_memory_cache.clear()
            cache_state.indexer_capabilities_map.clear()
            assert cache_module.get_indexer_search_capabilities_from_cache("idx_b") == caps_b
            assert cache_state.indexer_capabilities_map["idx_a"] == caps_a

            # Force memory expiry -> clears map until reloaded
            cache_state.indexer_memory_cache[cache_module.CACHE_KEY_DETAILED] = (payload, time.monotonic() - 1.0)
            disk.clear()
            assert cache_module.get_indexer_search_capabilities_from_cache("idx_a") is None
            assert cache_state.indexer_capabilities_map == {}

            # Stale fallback populates map
            cache_module.set_stale_fallback_indexers_in_memory(payload, ttl_seconds=30.0)
            assert cache_module.get_all_indexer_search_capabilities_from_cache() == {
                "idx_a": caps_a,
                "idx_b": caps_b,
            }

            # Reset clears map
            cache_module.reset_cache_state()
            assert cache_state.indexer_capabilities_map == {}
    finally:
        disk.close()


def test_negative_torznab_cache_scoping_ttl_and_clear() -> None:
    # Parameter-scoped entry only matches that scope
    cache_module.record_torznab_unsupported_in_cache("idx1", "movie", ("imdbid",), ttl_seconds=60.0)
    assert cache_module.is_torznab_query_unsupported_in_cache("idx1", "movie", ("imdbid",)) is True
    assert cache_module.is_torznab_query_unsupported_in_cache("idx1", "movie", ("tmdbid",)) is False

    # Function-scoped entry matches any parameter scope for that function
    cache_module.record_torznab_unsupported_in_cache("idx1", "tvsearch", (), ttl_seconds=60.0)
    assert cache_module.is_torznab_query_unsupported_in_cache("idx1", "tvsearch", ("tvdbid",)) is True
    assert cache_module.is_torznab_query_unsupported_in_cache("idx1", "tvsearch", ()) is True

    # TTL <= 0 disables recording
    cache_module.record_torznab_unsupported_in_cache("idx2", "movie", ("imdbid",), ttl_seconds=0.0)
    assert cache_module.is_torznab_query_unsupported_in_cache("idx2", "movie", ("imdbid",)) is False

    # Expired entry is evicted on read
    cache_state.torznab_negative_cache[("idx3", "movie", ("imdbid",))] = time.monotonic() - 1.0
    assert cache_module.is_torznab_query_unsupported_in_cache("idx3", "movie", ("imdbid",)) is False
    assert ("idx3", "movie", ("imdbid",)) not in cache_state.torznab_negative_cache

    # Explicit clear removes all entries
    cache_module.clear_torznab_negative_cache()
    assert cache_module.is_torznab_query_unsupported_in_cache("idx1", "movie", ("imdbid",)) is False
    assert cache_module.is_torznab_query_unsupported_in_cache("idx1", "tvsearch", ("tvdbid",)) is False


def test_negative_torznab_cache_lru_eviction_sweep_and_zero_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import Settings

    now = 3000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    bounded = Settings(NEGATIVE_CACHE_MAX_ENTRIES=2)
    cache_module.record_torznab_unsupported_in_cache("idx1", "movie", ("imdbid",), ttl_seconds=60.0, settings=bounded)
    cache_module.record_torznab_unsupported_in_cache("idx2", "movie", ("tmdbid",), ttl_seconds=60.0, settings=bounded)

    # Reading idx1 moves it to MRU; idx2 becomes LRU.
    assert cache_module.is_torznab_query_unsupported_in_cache("idx1", "movie", ("imdbid",)) is True

    # Updating idx1 refreshes TTL without increasing size.
    cache_module.record_torznab_unsupported_in_cache("idx1", "movie", ("imdbid",), ttl_seconds=120.0, settings=bounded)
    assert len(cache_state.torznab_negative_cache) == 2

    # Inserting idx3 evicts idx2.
    cache_module.record_torznab_unsupported_in_cache(
        "idx3", "tvsearch", ("tvdbid",), ttl_seconds=60.0, settings=bounded
    )
    assert len(cache_state.torznab_negative_cache) == 2
    assert ("idx2", "movie", ("tmdbid",)) not in cache_state.torznab_negative_cache
    assert cache_module.is_torznab_query_unsupported_in_cache("idx1", "movie", ("imdbid",)) is True
    assert cache_module.is_torznab_query_unsupported_in_cache("idx3", "tvsearch", ("tvdbid",)) is True

    # Sweep expired idx3 before cap enforcement so active idx1 is retained.
    now = 3070.0
    cache_module.record_torznab_unsupported_in_cache("idx4", "book", ("author",), ttl_seconds=60.0, settings=bounded)
    assert len(cache_state.torznab_negative_cache) == 2
    assert ("idx3", "tvsearch", ("tvdbid",)) not in cache_state.torznab_negative_cache
    assert cache_module.is_torznab_query_unsupported_in_cache("idx1", "movie", ("imdbid",)) is True
    assert cache_module.is_torznab_query_unsupported_in_cache("idx4", "book", ("author",)) is True

    # NEGATIVE_CACHE_MAX_ENTRIES=0 disables recording cleanly.
    cache_module.clear_torznab_negative_cache()
    disabled = Settings(NEGATIVE_CACHE_MAX_ENTRIES=0)
    cache_module.record_torznab_unsupported_in_cache("idx5", "movie", ("imdbid",), ttl_seconds=60.0, settings=disabled)
    assert len(cache_state.torznab_negative_cache) == 0
