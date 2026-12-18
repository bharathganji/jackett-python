import asyncio
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.services.auth import (
    IndexerExecutionBudget,
    JackettAuthError,
    _get_with_auth_retry,
)
from app.services.cpu_pool import get_active_cpu_pool, run_in_cpu_pool_with_fallback
from app.services.jackett_client import pool as pool_module
from app.services.jackett_client.pool import _build_jackett_headers
from app.services.jackett_client.retry import _execute_indexer_fetch
from app.services.resilience import get_indexer_semaphore
from app.services.torznab import (
    StructuredSearchParams,
    TorznabAuthError,
    TorznabUnsupportedError,
    build_torznab_query_params,
    parse_torznab_xml,
)


async def _parse_torznab_xml_offloaded(
    content: bytes,
    indexer_id: str,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    current = settings or get_settings()
    if current.TORZNAB_XML_PARSE_WORKERS <= 0 or len(content) < current.TORZNAB_XML_PROCESS_POOL_MIN_BYTES:
        return parse_torznab_xml(content, indexer_id)

    pool_override = (
        pool_module._torznab_xml_pool if pool_module._torznab_xml_pool is not get_active_cpu_pool() else None
    )
    return await run_in_cpu_pool_with_fallback(
        parse_torznab_xml,
        content,
        indexer_id,
        settings=current,
        pool_override=pool_override,
    )


async def _fetch_torznab_once(
    client: httpx.AsyncClient,
    indexer_id: str,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    cookie: str,
    timeout: float = 30.0,
    semaphore: asyncio.Semaphore | None = None,
    budget: IndexerExecutionBudget | None = None,
) -> list[dict[str, Any]]:
    response = await _get_with_auth_retry(
        client,
        url,
        params,
        headers,
        cookie,
        timeout=timeout,
        semaphore=semaphore,
        budget=budget,
    )
    if response.status_code in (400, 501):
        raise TorznabUnsupportedError(
            f"Torznab endpoint rejected query (HTTP {response.status_code})",
            http_status=response.status_code,
        )
    response.raise_for_status()
    try:
        return await _parse_torznab_xml_offloaded(response.content, indexer_id)
    except TorznabAuthError as exc:
        raise JackettAuthError(str(exc)) from exc


async def _fetch_torznab_results_from_jackett(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    structured: StructuredSearchParams,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    *,
    search_deadline: float | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch structured movie/TV or browse results via Jackett's Torznab XML endpoint using the same
    timeout budgets, concurrency semaphore, and retry policy as JSON manual search.
    """
    if not indexer_id or not indexer_id.strip():
        raise ValueError("Invalid indexer_id provided")
    if not jackett_cookie or not jackett_cookie.strip():
        raise ValueError("Invalid jackett_cookie provided")

    current_settings = get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    cookie = jackett_cookie.strip()
    url = f"{base_url}/api/v2.0/indexers/{indexer_id.strip()}/results/torznab/api"
    params = build_torznab_query_params(
        api_key=current_settings.API_KEY,
        query=query,
        params=structured,
        categories=categories,
    )
    headers = {
        **_build_jackett_headers(cookie),
        "Accept": "application/rss+xml, application/xml, text/xml, */*",
    }
    semaphore = get_indexer_semaphore()

    async def _attempt(
        active_client: httpx.AsyncClient,
        attempt_timeout: float,
        budget: IndexerExecutionBudget,
    ) -> list[dict[str, Any]]:
        return await _fetch_torznab_once(
            active_client,
            indexer_id,
            url,
            params,
            headers,
            cookie,
            timeout=attempt_timeout,
            semaphore=semaphore,
            budget=budget,
        )

    return await _execute_indexer_fetch(
        indexer_id,
        _attempt,
        mode_label="Torznab search",
        client=client,
        settings=current_settings,
        search_deadline=search_deadline,
    )
