import asyncio
import json
import logging
import time
from collections.abc import Set as AbstractSet
from typing import Any

from fastapi import HTTPException

from app.config import Settings, get_settings
from app.services.cache import (
    DetailedIndexer,
    clear_browse_negative_cache,
    clear_torznab_negative_cache,
    get_configured_indexers_from_cache,
    get_detailed_configured_indexers_from_cache,
    get_stale_detailed_indexers_from_cache,
    peek_detailed_configured_indexers_from_memory,
    peek_indexer_ids_from_memory,
    set_configured_indexers_in_cache,
    set_detailed_configured_indexers_in_cache,
    set_stale_fallback_indexers_in_memory,
)
from app.services.compat import _accepts_kwarg
from app.services.http_client import sanitize_error_text
from app.services.jackett_client import (
    get_detailed_configured_indexers,
    get_jackett_cookie_cached,
)

logger = logging.getLogger(__name__)

AUTHENTICATION_ERROR = "Failed to authenticate with Jackett"
INDEXER_FETCH_ERROR = "Unexpected error occurred while fetching indexers"

_indexers_lock = asyncio.Lock()
_last_refresh_time: float = 0.0
_default_get_detailed_configured_indexers_from_cache = get_detailed_configured_indexers_from_cache
_default_get_configured_indexers_from_cache = get_configured_indexers_from_cache
_default_set_detailed_configured_indexers_in_cache = set_detailed_configured_indexers_in_cache
_default_set_configured_indexers_in_cache = set_configured_indexers_in_cache


class AuthError(Exception):
    """Custom exception for authentication/indexer errors in generators."""


def reset_refresh_cooldown() -> None:
    """Reset the indexer refresh cooldown timestamp and lock (for tests)."""
    global _last_refresh_time, _indexers_lock
    _last_refresh_time = 0.0
    _indexers_lock = asyncio.Lock()


def _format_single_line_text(text: str, *, settings: Settings | None = None) -> str:
    current_settings = settings or get_settings()
    return sanitize_error_text(
        text,
        api_key=current_settings.API_KEY,
        base_url=current_settings.JACKETT_API_URL.rstrip("/"),
    )


def get_indexer_ids_from_cache(*, settings: Settings | None = None) -> AbstractSet[str] | None:
    """
    Get indexer IDs from cache using detailed format, with fallback to simple format.
    Treats empty lists `[]` as valid cache hits. Returns None if not found.
    """
    if (
        get_detailed_configured_indexers_from_cache is _default_get_detailed_configured_indexers_from_cache
        and get_configured_indexers_from_cache is _default_get_configured_indexers_from_cache
    ):
        mem_ids = peek_indexer_ids_from_memory()
        if mem_ids is not None:
            return mem_ids

    detailed_kwargs: dict[str, Any] = (
        {"settings": settings}
        if settings is not None and _accepts_kwarg(get_detailed_configured_indexers_from_cache, "settings")
        else {}
    )
    detailed_indexers = get_detailed_configured_indexers_from_cache(**detailed_kwargs)
    if detailed_indexers is not None:
        return frozenset(indexer["id"] for indexer in detailed_indexers if "id" in indexer)

    simple_kwargs: dict[str, Any] = (
        {"settings": settings}
        if settings is not None and _accepts_kwarg(get_configured_indexers_from_cache, "settings")
        else {}
    )
    simple_indexers = get_configured_indexers_from_cache(**simple_kwargs)
    if simple_indexers is not None:
        return frozenset(simple_indexers)

    return None


_default_get_indexer_ids_from_cache = get_indexer_ids_from_cache


def _within_refresh_cooldown(cooldown: float) -> bool:
    return _last_refresh_time > 0.0 and (time.monotonic() - _last_refresh_time) < cooldown


async def _read_cached_detailed_indexers(*, settings: Settings | None = None) -> list[DetailedIndexer] | None:
    if get_detailed_configured_indexers_from_cache is _default_get_detailed_configured_indexers_from_cache:
        mem_cached = peek_detailed_configured_indexers_from_memory()
        if mem_cached is not None:
            return mem_cached
    if settings is not None and _accepts_kwarg(get_detailed_configured_indexers_from_cache, "settings"):
        return await asyncio.to_thread(get_detailed_configured_indexers_from_cache, settings=settings)
    return await asyncio.to_thread(get_detailed_configured_indexers_from_cache)


async def _try_cached_detailed_indexers(
    refresh: bool,
    cooldown: float,
    *,
    coalesced: bool = False,
    settings: Settings | None = None,
) -> list[DetailedIndexer] | None:
    """Return cached detailed indexers if refresh is False or refresh cooldown is active."""
    if not refresh:
        return await _read_cached_detailed_indexers(settings=settings)

    if _within_refresh_cooldown(cooldown):
        cached = await _read_cached_detailed_indexers(settings=settings)
        if cached is not None:
            msg = (
                "Returning cached indexers after coalesced refresh"
                if coalesced
                else "Returning cached indexers during refresh cooldown window"
            )
            logger.info(msg)
            return cached

    return None


async def _fetch_upstream_detailed_indexers_with_stale_fallback(
    *,
    settings: Settings | None = None,
) -> tuple[list[DetailedIndexer], bool]:
    """
    Authenticate and fetch detailed indexers from Jackett, serving stale cache on failure.
    Returns (indexers, is_stale).
    """
    current_settings = settings or get_settings()
    cookie_kwargs: dict[str, Any] = {}
    if settings is not None and _accepts_kwarg(get_jackett_cookie_cached, "settings"):
        cookie_kwargs["settings"] = settings
    if _accepts_kwarg(get_jackett_cookie_cached, "timeout"):
        cookie_kwargs["timeout"] = current_settings.INDEXER_TOTAL_TIMEOUT_SECONDS
    try:
        jackett_cookie = await get_jackett_cookie_cached(**cookie_kwargs)
    except TimeoutError as exc:
        stale = await asyncio.to_thread(get_stale_detailed_indexers_from_cache)
        if stale is not None:
            logger.warning("Timed out retrieving Jackett cookie; serving stale cached indexers")
            return stale, True
        raise HTTPException(status_code=504, detail="Timeout connecting to Jackett API") from exc
    if not jackett_cookie:
        stale = await asyncio.to_thread(get_stale_detailed_indexers_from_cache)
        if stale is not None:
            logger.warning("Failed to retrieve Jackett cookie; serving stale cached indexers")
            return stale, True
        raise HTTPException(status_code=500, detail="Failed to retrieve Jackett cookie")

    try:
        indexer_kwargs: dict[str, Any] = (
            {"settings": settings}
            if settings is not None and _accepts_kwarg(get_detailed_configured_indexers, "settings")
            else {}
        )
        fresh = await get_detailed_configured_indexers(jackett_cookie, **indexer_kwargs)
        return fresh, False
    except (HTTPException, Exception) as exc:  # noqa: BLE001
        stale = await asyncio.to_thread(get_stale_detailed_indexers_from_cache)
        if stale is not None:
            logger.warning(f"Upstream indexer refresh failed ({type(exc).__name__}); serving stale cached indexers")
            return stale, True
        raise


async def load_detailed_indexers(
    refresh: bool = False,
    *,
    settings: Settings | None = None,
) -> list[DetailedIndexer]:
    """
    Unified singleflight loader for detailed configured indexers with refresh cooldown and stale fallback.
    Offloads synchronous diskcache I/O via asyncio.to_thread.
    Writes 24h caches and updates _last_refresh_time ONLY on fresh upstream fetches;
    stale fallbacks are held in memory only for STALE_FALLBACK_RETRY_SECONDS without locking cooldown.
    """
    global _last_refresh_time

    current_settings = settings or get_settings()
    cooldown = current_settings.REFRESH_COOLDOWN_SECONDS
    cached = await _try_cached_detailed_indexers(refresh, cooldown, coalesced=False, settings=settings)
    if cached is not None:
        return cached

    async with _indexers_lock:
        cached = await _try_cached_detailed_indexers(refresh, cooldown, coalesced=True, settings=settings)
        if cached is not None:
            return cached

        detailed_indexers, is_stale = await _fetch_upstream_detailed_indexers_with_stale_fallback(settings=settings)

        if is_stale:
            retry_ttl = current_settings.STALE_FALLBACK_RETRY_SECONDS
            logger.warning(
                "Serving stale indexer fallback in memory only for %.1fs without overwriting 24h cache or cooldown",
                retry_ttl,
            )
            await asyncio.to_thread(set_stale_fallback_indexers_in_memory, detailed_indexers, retry_ttl)
            return detailed_indexers

        if (
            settings is not None
            and set_detailed_configured_indexers_in_cache is _default_set_detailed_configured_indexers_in_cache
        ):
            await asyncio.to_thread(set_detailed_configured_indexers_in_cache, detailed_indexers, settings=settings)
        else:
            await asyncio.to_thread(set_detailed_configured_indexers_in_cache, detailed_indexers)
        simple_indexers = [indexer["id"] for indexer in detailed_indexers if "id" in indexer]
        if settings is not None and set_configured_indexers_in_cache is _default_set_configured_indexers_in_cache:
            await asyncio.to_thread(set_configured_indexers_in_cache, simple_indexers, settings=settings)
        else:
            await asyncio.to_thread(set_configured_indexers_in_cache, simple_indexers)
        clear_torznab_negative_cache()
        clear_browse_negative_cache()
        if refresh:
            _last_refresh_time = time.monotonic()

        return detailed_indexers


async def ensure_jackett_auth_and_indexers(
    *,
    settings: Settings | None = None,
) -> tuple[str, AbstractSet[str]]:
    """
    Common helper for authentication and unified indexer fetching/caching.
    Returns (jackett_cookie, configured_indexers) or raises AuthError with a sanitized error message.
    """
    cookie_kwargs: dict[str, Any] = (
        {"settings": settings} if settings is not None and _accepts_kwarg(get_jackett_cookie_cached, "settings") else {}
    )
    jackett_cookie = await get_jackett_cookie_cached(**cookie_kwargs)
    if not jackett_cookie:
        raise AuthError(AUTHENTICATION_ERROR)

    configured_indexers: AbstractSet[str] | None = None
    if (
        get_indexer_ids_from_cache is _default_get_indexer_ids_from_cache
        and get_detailed_configured_indexers_from_cache is _default_get_detailed_configured_indexers_from_cache
        and get_configured_indexers_from_cache is _default_get_configured_indexers_from_cache
    ):
        configured_indexers = peek_indexer_ids_from_memory()

    if configured_indexers is None:
        if settings is not None and _accepts_kwarg(get_indexer_ids_from_cache, "settings"):
            configured_indexers = await asyncio.to_thread(get_indexer_ids_from_cache, settings=settings)
        else:
            configured_indexers = await asyncio.to_thread(get_indexer_ids_from_cache)

    if configured_indexers is None:
        try:
            detailed_indexers = await load_detailed_indexers(refresh=False, settings=settings)
            configured_indexers = frozenset(indexer["id"] for indexer in detailed_indexers if "id" in indexer)
        except HTTPException as e:
            raw_detail = (
                e.detail
                if isinstance(e.detail, str)
                else json.dumps(e.detail, separators=(",", ":"), ensure_ascii=False)
            )
            safe_detail = _format_single_line_text(raw_detail, settings=settings) or INDEXER_FETCH_ERROR
            logger.error(f"Failed to fetch indexers: {safe_detail}")
            raise AuthError(safe_detail) from e
        except Exception as e:  # noqa: BLE001
            logger.error(f"Unexpected error fetching indexers ({type(e).__name__})")
            raise AuthError(INDEXER_FETCH_ERROR) from e

    return jackett_cookie, configured_indexers
