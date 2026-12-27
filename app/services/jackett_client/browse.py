import logging
from typing import Any

import httpx

from app.config import Settings
from app.services.cache import (
    clear_browse_backend_unsupported_in_cache,
    is_browse_backend_unsupported_in_cache,
    record_browse_backend_unsupported_in_cache,
)
from app.services.jackett_client.torznab_search import _fetch_torznab_results_from_jackett
from app.services.torznab import StructuredSearchParams, TorznabUnsupportedError
from app.services.utils import FramedSearchResult

logger = logging.getLogger(__name__)


def _normalize_browse_category_scope(categories: list[str] | None) -> tuple[str, ...]:
    if not categories:
        return ()
    return tuple(sorted({c.strip() for c in categories if c and c.strip()}))


async def _fetch_browse_torznab_fallback(
    indexer_id: str,
    jackett_cookie: str,
    category_scope: tuple[str, ...],
    *,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    search_deadline: float | None = None,
    force: bool = False,
    settings: Settings | None = None,
    preframe_sse: bool = False,
) -> list[dict[str, Any]] | list[FramedSearchResult]:
    try:
        results: list[dict[str, Any]] | list[FramedSearchResult]
        if preframe_sse:
            results = await _fetch_torznab_results_from_jackett(
                indexer_id,
                "",
                jackett_cookie,
                StructuredSearchParams(),
                client=client,
                categories=categories,
                search_deadline=search_deadline,
                settings=settings,
                preframe_sse=True,
            )
        else:
            results = await _fetch_torznab_results_from_jackett(
                indexer_id,
                "",
                jackett_cookie,
                StructuredSearchParams(),
                client=client,
                categories=categories,
                search_deadline=search_deadline,
                settings=settings,
            )
        if force:
            clear_browse_backend_unsupported_in_cache(indexer_id, "torznab", category_scope)
        return results
    except TorznabUnsupportedError as exc:
        cache_scope = () if exc.is_function_level else category_scope
        record_browse_backend_unsupported_in_cache(indexer_id, "torznab", cache_scope, settings=settings)
        return []


def _check_browse_negative_cache(
    indexer_id: str,
    cleaned_query: str,
    category_scope: tuple[str, ...],
    *,
    force: bool,
) -> str | None:
    """Return 'empty' if both backends are negatively cached, 'torznab' if only JSON is cached, else None."""
    if cleaned_query or force:
        return None
    json_neg = is_browse_backend_unsupported_in_cache(indexer_id, "json", category_scope)
    if not json_neg:
        return None
    if is_browse_backend_unsupported_in_cache(indexer_id, "torznab", category_scope):
        return "empty"
    return "torznab"


async def _handle_browse_json_status_error(
    exc: httpx.HTTPStatusError,
    indexer_id: str,
    jackett_cookie: str,
    category_scope: tuple[str, ...],
    *,
    client: httpx.AsyncClient | None,
    categories: list[str] | None,
    search_deadline: float | None,
    force: bool,
    settings: Settings | None = None,
    preframe_sse: bool = False,
) -> list[dict[str, Any]] | list[FramedSearchResult]:
    json_scope = () if exc.response.status_code == 501 else category_scope
    record_browse_backend_unsupported_in_cache(indexer_id, "json", json_scope, settings=settings)
    if not force and is_browse_backend_unsupported_in_cache(indexer_id, "torznab", category_scope):
        return []
    logger.info(
        "JSON queryless browse rejected by indexer %r (HTTP %s); falling back to Torznab XML browse",
        indexer_id,
        exc.response.status_code,
    )
    return await _fetch_browse_torznab_fallback(
        indexer_id,
        jackett_cookie,
        category_scope,
        client=client,
        categories=categories,
        search_deadline=search_deadline,
        force=force,
        settings=settings,
        preframe_sse=preframe_sse,
    )
