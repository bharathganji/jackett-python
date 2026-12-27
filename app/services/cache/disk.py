import logging
import os
import time
from typing import Any

from diskcache import Cache

from app.config import Settings, get_settings
from app.services.cache import state

logger = logging.getLogger(__name__)


def resolve_cache_dir(settings: Settings | None = None) -> str:
    """Resolve diskcache directory lazily from Settings.CACHE_DIR with fallback to module CACHE_DIR."""
    current = settings or get_settings()
    configured = current.CACHE_DIR.strip()
    return configured if configured else state.CACHE_DIR


def remaining_ttl_seconds(expire_time: Any) -> float | None:
    """
    Convert a diskcache wall-clock expiry timestamp into remaining monotonic seconds,
    capped at CACHE_DURATION. Returns None if already expired.
    """
    if expire_time is None:
        return float(state.CACHE_DURATION)
    if isinstance(expire_time, (int, float)):
        remaining = float(expire_time) - time.time()
        if remaining <= 0.0:
            return None
        return min(float(state.CACHE_DURATION), remaining)
    return float(state.CACHE_DURATION)


def read_disk_entry(disk_cache: Any, key: str) -> tuple[Any, float | None]:
    """Read an entry and its remaining TTL from diskcache using expire_time=True."""
    raw = disk_cache.get(key, expire_time=True)
    if isinstance(raw, tuple) and len(raw) == 2:
        value, expire_ts = raw
    else:
        value, expire_ts = raw, None
    return value, remaining_ttl_seconds(expire_ts)


def _tighten_path_permissions(path: str, mode: int) -> None:
    """Restrict filesystem permissions where supported by the OS."""
    try:
        os.chmod(path, mode)
    except OSError as e:
        logger.warning(f"Could not set permissions {oct(mode)} on {path}: {type(e).__name__}")


def _tighten_cache_files_permissions(cache_dir: str) -> None:
    """Restrict SQLite cache files inside cache_dir to owner-only (0o600)."""
    try:
        for entry in os.listdir(cache_dir):
            full_path = os.path.join(cache_dir, entry)
            if os.path.isfile(full_path):
                _tighten_path_permissions(full_path, 0o600)
    except OSError as e:
        logger.warning(f"Could not inspect cache directory permissions: {type(e).__name__}")


def get_disk_cache(settings: Settings | None = None) -> Any | None:
    """
    Lazily initialize diskcache.Cache on first use with owner-only permissions.
    Respects explicit test overrides (including None) on the state.cache attribute.
    """
    if state.cache is not state.UNSET:
        return state.cache

    with state.cache_lock:
        if state.cache is not state.UNSET:
            return state.cache

        cache_dir = resolve_cache_dir(settings=settings)
        try:
            os.makedirs(cache_dir, mode=0o700, exist_ok=True)
            _tighten_path_permissions(cache_dir, 0o700)
            disk_cache = Cache(cache_dir)
            # Remove any legacy plaintext cookie persisted by older versions
            disk_cache.delete(state.CACHE_KEY_COOKIE)
            # Smoke-test the cache
            disk_cache.set("test_key", "test_value", expire=10)
            test_result = disk_cache.get("test_key")
            disk_cache.delete("test_key")
            _tighten_cache_files_permissions(cache_dir)
            if test_result == "test_value":
                logger.info(f"Cache initialized and tested successfully at {cache_dir}")
                state.cache = disk_cache
            else:
                logger.warning(f"Cache initialized but test failed at {cache_dir}")
                disk_cache.close()
                state.cache = None
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to initialize cache: {type(e).__name__}")
            state.cache = None

        return state.cache
