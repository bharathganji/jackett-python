import asyncio
from concurrent.futures import ProcessPoolExecutor

import httpx

from app.config import Settings
from app.services.cpu_pool import (
    close_cpu_pool,
    get_active_cpu_pool,
    init_cpu_pool,
)
from app.services.resilience import TRANSIENT_HTTP_STATUSES

_torznab_xml_pool: ProcessPoolExecutor | None = None
_indexer_test_locks: dict[str, asyncio.Lock] = {}

INVALID_RESPONSE_FORMAT = "Invalid response format from Jackett API"
NO_CONFIGURED_INDEXERS = "No configured indexers found"

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36"
)

TORZNAB_PARENT_GROUPS: dict[int, str] = {
    1000: "Console",
    2000: "Movies",
    3000: "Audio",
    4000: "PC",
    5000: "TV",
    6000: "XXX",
    7000: "Books",
    8000: "Other",
}


def reset_indexer_test_locks() -> None:
    """Clear per-indexer live test locks (useful in tests across event loops)."""
    _indexer_test_locks.clear()


def _get_indexer_test_lock(indexer_id: str) -> asyncio.Lock:
    lock = _indexer_test_locks.get(indexer_id)
    if lock is None:
        lock = asyncio.Lock()
        _indexer_test_locks[indexer_id] = lock
    return lock


def init_torznab_xml_pool(settings: Settings | None = None) -> ProcessPoolExecutor | None:
    """Initialize a bounded, fork-safe ProcessPoolExecutor for CPU-bound Torznab XML and bencode parsing."""
    global _torznab_xml_pool
    pool = init_cpu_pool(settings)
    _torznab_xml_pool = pool
    return pool


def get_torznab_xml_pool() -> ProcessPoolExecutor | None:
    """Return the active Torznab XML ProcessPoolExecutor if initialized."""
    active = get_active_cpu_pool()
    if active is not None:
        return active
    return _torznab_xml_pool


def close_torznab_xml_pool() -> None:
    """Shut down and clear the Torznab XML ProcessPoolExecutor cleanly."""
    global _torznab_xml_pool
    _torznab_xml_pool = None
    close_cpu_pool()


def _build_jackett_headers(cookie: str) -> dict[str, str]:
    return {
        "Cookie": f"Jackett={cookie}",
        "User-Agent": _USER_AGENT,
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
    }


def _is_retryable_exception(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in TRANSIENT_HTTP_STATUSES
    return isinstance(exc, (httpx.TimeoutException, httpx.TransportError))


def _describe_transient_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__
