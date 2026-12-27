import logging
import time

from app.services.cache import state
from app.services.cache.state import CACHE_COOKIE_DURATION, CACHE_KEY_COOKIE

logger = logging.getLogger(__name__)


def get_jackett_cookie_from_cache() -> str | None:
    """
    Loads Jackett cookie from in-memory TTL cache only (never persisted to disk).
    Returns None if not found or expired.
    """
    now = time.monotonic()
    with state.cache_lock:
        entry = state.memory_cache.get(CACHE_KEY_COOKIE)
        if entry is not None:
            cookie, expires_at = entry
            if now < expires_at and isinstance(cookie, str):
                logger.debug("Retrieved Jackett cookie from in-memory cache")
                return cookie
            state.memory_cache.pop(CACHE_KEY_COOKIE, None)
            logger.debug("Cached Jackett cookie expired and was evicted")

    logger.debug("No cached cookie found in memory")
    return None


def set_jackett_cookie_in_cache(cookie: str) -> bool:
    """
    Saves Jackett cookie to in-memory TTL cache only (never persisted to disk).
    Returns True if successful, False otherwise.
    """
    if not isinstance(cookie, str) or not cookie.strip():
        logger.error("Invalid cookie data type for cache")
        return False

    with state.cache_lock:
        state.memory_cache[CACHE_KEY_COOKIE] = (cookie, time.monotonic() + CACHE_COOKIE_DURATION)

    logger.info("Successfully cached Jackett cookie in memory")
    return True


def clear_jackett_cookie_cache() -> None:
    """
    Clears Jackett cookie from in-memory cache.
    """
    with state.cache_lock:
        state.memory_cache.pop(CACHE_KEY_COOKIE, None)
    logger.info("Cleared Jackett cookie from in-memory cache")
