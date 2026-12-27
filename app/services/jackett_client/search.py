import asyncio
import logging
from typing import Any, Literal, overload

import httpx

from app.config import Settings, get_settings
from app.services.auth import IndexerExecutionBudget
from app.services.cache import (
    clear_browse_backend_unsupported_in_cache,
    clear_torznab_unsupported_in_cache,
    get_indexer_search_capabilities_from_cache,
    is_torznab_query_unsupported_in_cache,
    record_torznab_unsupported_in_cache,
)
from app.services.jackett_client.browse import (
    _check_browse_negative_cache,
    _fetch_browse_torznab_fallback,
    _handle_browse_json_status_error,
    _normalize_browse_category_scope,
)
from app.services.jackett_client.pool import _build_jackett_headers
from app.services.jackett_client.retry import (
    _execute_indexer_fetch,
    _fetch_framed_results_once,
    _fetch_results_once,
)
from app.services.jackett_client.torznab_search import (
    _dispatch_torznab_structured_fetch,
)
from app.services.resilience import get_indexer_semaphore
from app.services.torznab import (
    IndexerSearchCapabilities,
    StructuredSearchParams,
    TorznabUnsupportedError,
    get_torznab_param_scope,
    indexer_supports_structured_search,
    resolve_torznab_function,
    synthesize_fallback_text_query,
)
from app.services.utils import FramedSearchResult

logger = logging.getLogger(__name__)


def _build_jackett_search_params(
    api_key: str,
    cleaned_query: str,
    categories: list[str] | None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"apikey": api_key}
    if cleaned_query:
        params["Query"] = cleaned_query
    if categories:
        params["Category[]"] = list(categories)
    return params


@overload
async def _fetch_results_from_jackett(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    *,
    search_deadline: float | None = None,
    force: bool = False,
    settings: Settings | None = None,
    preframe_sse: Literal[False] = False,
) -> list[dict[str, Any]]: ...


@overload
async def _fetch_results_from_jackett(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    *,
    search_deadline: float | None = None,
    force: bool = False,
    settings: Settings | None = None,
    preframe_sse: Literal[True],
) -> list[FramedSearchResult]: ...


async def _fetch_results_from_jackett(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    *,
    search_deadline: float | None = None,
    force: bool = False,
    settings: Settings | None = None,
    preframe_sse: bool = False,
) -> list[dict[str, Any]] | list[FramedSearchResult]:
    """
    Fetch results from the Jackett API for a single indexer with bounded retries,
    per-attempt concurrency semaphore acquisition, and a post-acquire per-indexer timeout budget.
    Supports queryless browse mode by omitting `Query` when empty, with graceful Torznab fallback
    and in-memory negative caching.
    """
    if not indexer_id or not indexer_id.strip():
        raise ValueError("Invalid indexer_id provided")
    if not jackett_cookie or not jackett_cookie.strip():
        raise ValueError("Invalid jackett_cookie provided")

    cleaned_query = query.strip() if isinstance(query, str) else ""
    category_scope = _normalize_browse_category_scope(categories) if not cleaned_query else ()

    cached_action = _check_browse_negative_cache(indexer_id, cleaned_query, category_scope, force=force)
    if cached_action == "empty":
        return []
    if cached_action == "torznab":
        return await _fetch_browse_torznab_fallback(
            indexer_id,
            jackett_cookie,
            category_scope,
            client=client,
            categories=categories,
            search_deadline=search_deadline,
            settings=settings,
            preframe_sse=preframe_sse,
        )

    current_settings = settings or get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    cookie = jackett_cookie.strip()
    url = f"{base_url}/api/v2.0/indexers/{indexer_id.strip()}/results"
    params = _build_jackett_search_params(current_settings.API_KEY, cleaned_query, categories)
    headers = _build_jackett_headers(cookie)
    semaphore = get_indexer_semaphore(settings=current_settings)

    async def _attempt(
        active_client: httpx.AsyncClient,
        attempt_timeout: float,
        budget: IndexerExecutionBudget,
    ) -> list[dict[str, Any]] | list[FramedSearchResult]:
        if preframe_sse:
            return await _fetch_framed_results_once(
                active_client,
                indexer_id,
                url,
                params,
                headers,
                cookie,
                timeout=attempt_timeout,
                semaphore=semaphore,
                budget=budget,
                settings=current_settings,
            )
        return await _fetch_results_once(
            active_client,
            url,
            params,
            headers,
            cookie,
            timeout=attempt_timeout,
            semaphore=semaphore,
            budget=budget,
            settings=current_settings,
        )

    try:
        results = await _execute_indexer_fetch(
            indexer_id,
            _attempt,
            mode_label="",
            client=client,
            settings=current_settings,
            search_deadline=search_deadline,
        )
        if force and not cleaned_query:
            clear_browse_backend_unsupported_in_cache(indexer_id, "json", category_scope)
        return results
    except httpx.HTTPStatusError as exc:
        if not cleaned_query and exc.response.status_code in (400, 501):
            return await _handle_browse_json_status_error(
                exc,
                indexer_id,
                jackett_cookie,
                category_scope,
                client=client,
                categories=categories,
                search_deadline=search_deadline,
                force=force,
                settings=current_settings,
                preframe_sse=preframe_sse,
            )
        raise


async def _resolve_indexer_capabilities(
    indexer_id: str,
    capabilities_snapshot: dict[str, IndexerSearchCapabilities] | None,
    settings: Settings | None,
) -> IndexerSearchCapabilities | None:
    if capabilities_snapshot is not None:
        return capabilities_snapshot.get(indexer_id)
    return await asyncio.to_thread(get_indexer_search_capabilities_from_cache, indexer_id, settings=settings)


@overload
async def _fetch_structured_with_fallback(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    structured: StructuredSearchParams,
    *,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    capabilities_snapshot: dict[str, IndexerSearchCapabilities] | None = None,
    search_deadline: float | None = None,
    force: bool = False,
    settings: Settings | None = None,
    preframe_sse: Literal[False] = False,
) -> list[dict[str, Any]]: ...


@overload
async def _fetch_structured_with_fallback(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    structured: StructuredSearchParams,
    *,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    capabilities_snapshot: dict[str, IndexerSearchCapabilities] | None = None,
    search_deadline: float | None = None,
    force: bool = False,
    settings: Settings | None = None,
    preframe_sse: Literal[True],
) -> list[FramedSearchResult]: ...


async def _fetch_structured_with_fallback(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    structured: StructuredSearchParams,
    *,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    capabilities_snapshot: dict[str, IndexerSearchCapabilities] | None = None,
    search_deadline: float | None = None,
    force: bool = False,
    settings: Settings | None = None,
    preframe_sse: bool = False,
) -> list[dict[str, Any]] | list[FramedSearchResult]:
    """
    Dispatch a structured search to Torznab XML when supported, falling back gracefully to
    Jackett's JSON manual search with a synthesized text query when unsupported.
    """
    caps = await _resolve_indexer_capabilities(indexer_id, capabilities_snapshot, settings)
    torznab_func = resolve_torznab_function(structured)
    param_scope = get_torznab_param_scope(structured, query)

    if not force and is_torznab_query_unsupported_in_cache(indexer_id, torznab_func, param_scope):
        logger.debug(
            "Negative Torznab cache hit for indexer %r (func=%s, scope=%s); using JSON fallback",
            indexer_id,
            torznab_func,
            param_scope,
        )
    elif indexer_supports_structured_search(caps, structured, query):
        try:
            results = await _dispatch_torznab_structured_fetch(
                indexer_id,
                query,
                jackett_cookie,
                structured,
                client=client,
                categories=categories,
                search_deadline=search_deadline,
                settings=settings,
                preframe_sse=preframe_sse,
            )
            if force:
                clear_torznab_unsupported_in_cache(indexer_id, torznab_func, param_scope)
            return results
        except TorznabUnsupportedError as exc:
            cache_scope = () if exc.is_function_level else param_scope
            record_torznab_unsupported_in_cache(indexer_id, torznab_func, cache_scope, settings=settings)
            logger.info(
                "Torznab structured query unsupported by indexer %r; falling back to JSON text search",
                indexer_id,
            )
    else:
        logger.debug(
            "Cached capabilities for indexer %r do not advertise structured search; using JSON fallback",
            indexer_id,
        )

    fallback_query = synthesize_fallback_text_query(query, structured)
    if not fallback_query:
        return []
    if preframe_sse:
        return await _fetch_results_from_jackett(
            indexer_id,
            fallback_query,
            jackett_cookie,
            client=client,
            categories=categories or None,
            search_deadline=search_deadline,
            force=force,
            settings=settings,
            preframe_sse=True,
        )
    return await _fetch_results_from_jackett(
        indexer_id,
        fallback_query,
        jackett_cookie,
        client=client,
        categories=categories or None,
        search_deadline=search_deadline,
        force=force,
        settings=settings,
    )
