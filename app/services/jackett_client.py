import asyncio
import json
import logging
import multiprocessing
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import httpx
from fastapi import HTTPException

from app.config import Settings, get_settings, reset_settings_cache
from app.services.auth import (
    JackettAuthError,
    _get_with_auth_retry,
    _is_auth_failure_response,
    _perform_jackett_login_flow,
    get_jackett_cookie,
    get_jackett_cookie_cached,
    reset_auth_failure_cooldown,
)
from app.services.cache import (
    DetailedIndexer,
    get_indexer_search_capabilities_from_cache,
    is_torznab_query_unsupported_in_cache,
    record_torznab_unsupported_in_cache,
)
from app.services.http_client import (
    close_http_client,
    get_http_client,
    init_http_client,
    is_secure_url,
    redact_url,
    sanitize_error_text,
)
from app.services.resilience import (
    TRANSIENT_HTTP_STATUSES,
    CircuitBreaker,
    circuit_breaker,
    compute_retry_delay,
    get_indexer_semaphore,
    reset_indexer_semaphore,
)
from app.services.torznab import (
    IndexerSearchCapabilities,
    StructuredSearchParams,
    TorznabAuthError,
    TorznabUnsupportedError,
    build_torznab_query_params,
    get_torznab_param_scope,
    indexer_supports_structured_search,
    parse_indexer_search_capabilities,
    parse_torznab_xml,
    resolve_torznab_function,
    synthesize_fallback_text_query,
)
from app.services.utils import sanitize_http_url

logger = logging.getLogger(__name__)

_torznab_xml_pool: ProcessPoolExecutor | None = None


def init_torznab_xml_pool(settings: Settings | None = None) -> ProcessPoolExecutor | None:
    """Initialize a bounded, fork-safe ProcessPoolExecutor for CPU-bound Torznab XML parsing."""
    global _torznab_xml_pool
    current = settings or get_settings()
    workers = current.TORZNAB_XML_PARSE_WORKERS
    if workers <= 0:
        return None
    if _torznab_xml_pool is not None:
        return _torznab_xml_pool
    mp_context = multiprocessing.get_context("spawn")
    _torznab_xml_pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context)
    return _torznab_xml_pool


def get_torznab_xml_pool() -> ProcessPoolExecutor | None:
    """Return the active Torznab XML ProcessPoolExecutor if initialized."""
    return _torznab_xml_pool


def close_torznab_xml_pool() -> None:
    """Shut down and clear the Torznab XML ProcessPoolExecutor cleanly."""
    global _torznab_xml_pool
    pool = _torznab_xml_pool
    _torznab_xml_pool = None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


# Constants for error messages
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

__all__ = [
    "CircuitBreaker",
    "INVALID_RESPONSE_FORMAT",
    "JackettAuthError",
    "NO_CONFIGURED_INDEXERS",
    "Settings",
    "TORZNAB_PARENT_GROUPS",
    "TRANSIENT_HTTP_STATUSES",
    "_fetch_results_from_jackett",
    "_fetch_results_once",
    "_get_with_auth_retry",
    "_is_auth_failure_response",
    "_parse_indexer_categories",
    "_perform_jackett_login_flow",
    "circuit_breaker",
    "close_http_client",
    "fetch_indexers_data",
    "get_detailed_configured_indexers",
    "get_http_client",
    "get_indexer_semaphore",
    "get_jackett_cookie",
    "get_jackett_cookie_cached",
    "get_settings",
    "init_http_client",
    "is_secure_url",
    "redact_url",
    "reset_auth_failure_cooldown",
    "reset_indexer_semaphore",
    "reset_settings_cache",
    "sanitize_error_text",
    "stream_jackett_results_for_indexer",
]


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


async def _fetch_indexers_with_retries(
    active_client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    cookie: str,
    max_retries: int,
    base_delay: float,
) -> httpx.Response:
    attempt = 0
    while True:
        try:
            resp = await _get_with_auth_retry(
                active_client,
                url,
                params,
                headers,
                cookie,
                timeout=30.0,
                semaphore=None,
            )
            resp.raise_for_status()
            return resp
        except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.TransportError) as e:
            if not _is_retryable_exception(e) or attempt >= max_retries:
                raise
            attempt += 1
            delay = compute_retry_delay(attempt, base_delay)
            logger.warning(
                f"Transient {_describe_transient_error(e)} fetching indexers, retrying ({attempt}/{max_retries})..."
            )
            await asyncio.sleep(delay)


def _parse_indexers_response(response: httpx.Response) -> list[dict[str, Any]]:
    try:
        indexers_data = json.loads(response.content)
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        logger.error(f"Failed to parse indexers JSON response ({type(e).__name__})")
        raise HTTPException(status_code=500, detail=INVALID_RESPONSE_FORMAT) from e

    if not isinstance(indexers_data, list):
        raise HTTPException(status_code=500, detail=INVALID_RESPONSE_FORMAT)

    return indexers_data


def _raise_indexers_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, JackettAuthError):
        return HTTPException(status_code=401, detail=str(exc))
    if isinstance(exc, httpx.HTTPStatusError):
        error_message = f"Jackett API HTTP error: {exc.response.status_code}"
        logger.error(error_message)
        return HTTPException(status_code=exc.response.status_code, detail=error_message)
    if isinstance(exc, httpx.TimeoutException):
        error_message = "Timeout connecting to Jackett API"
        logger.error(error_message)
        return HTTPException(status_code=504, detail=error_message)
    if isinstance(exc, httpx.HTTPError):
        logger.error(f"Error connecting to Jackett API ({type(exc).__name__})")
        return HTTPException(status_code=500, detail="Error connecting to Jackett API")
    logger.error(f"Unexpected error fetching indexers ({type(exc).__name__})")
    return HTTPException(status_code=500, detail="Unexpected error fetching indexers")


async def fetch_indexers_data(
    jackett_cookie: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch raw indexer data from Jackett API.
    Used by get_detailed_configured_indexers.
    If the provided or cached cookie is expired/invalid, automatically refreshes the cookie and retries once.
    """
    current_settings = get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    if not is_secure_url(base_url):
        raise HTTPException(
            status_code=400,
            detail="Insecure JACKETT_API_URL: HTTPS or localhost is required to transmit credentials securely",
        )

    resolved_cookie: str | None = jackett_cookie.strip() if jackett_cookie else None
    if not resolved_cookie:
        resolved_cookie = await get_jackett_cookie_cached()
    if not resolved_cookie:
        raise HTTPException(status_code=400, detail="Jackett cookie is required")

    cookie = resolved_cookie.strip()
    params = {"apikey": current_settings.API_KEY, "configured": "true"}
    headers = _build_jackett_headers(cookie)
    url = f"{base_url}/api/v2.0/indexers"
    max_retries = max(0, current_settings.RETRY_MAX_ATTEMPTS)
    base_delay = max(0.0, current_settings.RETRY_BASE_DELAY_SECONDS)

    try:
        active_client = client or get_http_client()
        if active_client is not None:
            response = await _fetch_indexers_with_retries(
                active_client, url, params, headers, cookie, max_retries, base_delay
            )
        else:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True, verify=True) as fallback_client:
                response = await _fetch_indexers_with_retries(
                    fallback_client, url, params, headers, cookie, max_retries, base_delay
                )
        return _parse_indexers_response(response)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _raise_indexers_http_error(exc) from exc


def _parse_indexer_categories(caps: Any) -> list[str]:
    """Normalize Jackett indexer `caps` entries into unique, sorted top-level category groups."""
    if not isinstance(caps, list):
        return []

    groups: set[str] = set()
    for item in caps:
        if not isinstance(item, dict):
            continue

        raw_id = item.get("ID", item.get("id"))
        raw_name = item.get("Name", item.get("name"))
        if not isinstance(raw_id, (int, str)) or isinstance(raw_id, bool) or not isinstance(raw_name, str):
            continue

        id_str = str(raw_id).strip()
        if not id_str or not raw_name.strip():
            continue

        group = "Other"
        try:
            num_id: int | None = int(id_str)
        except ValueError:
            num_id = None

        if num_id is not None and 1000 <= num_id <= 8999:
            group = TORZNAB_PARENT_GROUPS.get((num_id // 1000) * 1000, "Other")

        groups.add(group)

    return sorted(groups, key=lambda g: (g == "Other", g))


async def get_detailed_configured_indexers(
    jackett_cookie: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[DetailedIndexer]:
    """
    Get detailed information about configured indexers including id, name, type, last_error,
    site_link, and categories.
    """
    current_settings = get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    api_key = current_settings.API_KEY

    indexers_data = await fetch_indexers_data(jackett_cookie, client=client)
    detailed_indexers: list[DetailedIndexer] = []
    for indexer in indexers_data:
        if isinstance(indexer, dict) and indexer.get("configured", False) and indexer.get("id"):
            indexer_id = str(indexer["id"])
            raw_name = indexer.get("name")
            raw_type = indexer.get("type")
            raw_last_error = indexer.get("last_error")
            safe_last_error = (
                sanitize_error_text(raw_last_error, api_key=api_key, base_url=base_url)
                if isinstance(raw_last_error, str) and raw_last_error.strip()
                else ""
            )
            categories = _parse_indexer_categories(indexer.get("caps"))
            detailed_indexers.append(
                {
                    "id": indexer_id,
                    "name": raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else indexer_id,
                    "type": raw_type.strip() if isinstance(raw_type, str) else "",
                    "last_error": safe_last_error,
                    "site_link": sanitize_http_url(indexer.get("site_link")) or "",
                    "categories": categories,
                    "search_capabilities": parse_indexer_search_capabilities(indexer, categories),
                }
            )
    if not detailed_indexers:
        logger.warning(NO_CONFIGURED_INDEXERS)
    return detailed_indexers


async def _fetch_results_once(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    cookie: str,
    timeout: float = 30.0,
    semaphore: asyncio.Semaphore | None = None,
) -> list[dict[str, Any]]:
    response = await _get_with_auth_retry(
        client,
        url,
        params,
        headers,
        cookie,
        timeout=timeout,
        semaphore=semaphore,
    )
    response.raise_for_status()

    try:
        data = json.loads(response.content)
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        raise ValueError(INVALID_RESPONSE_FORMAT) from e

    if not isinstance(data, dict):
        raise ValueError(INVALID_RESPONSE_FORMAT)

    results = data.get("Results", [])
    if not isinstance(results, list):
        raise ValueError("Invalid results format from Jackett API")

    return results


async def _run_indexer_fetch_with_retries(
    active_client: httpx.AsyncClient,
    indexer_id: str,
    fetch_once: Callable[[httpx.AsyncClient, float], Awaitable[list[dict[str, Any]]]],
    *,
    mode_label: str,
    max_retries: int,
    base_delay: float,
    request_timeout: float,
    total_timeout: float,
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + total_timeout
    attempt = 0

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise httpx.TimeoutException(f"Per-indexer timeout budget exhausted for {indexer_id!r}")

        attempt_timeout = min(request_timeout, remaining)
        try:
            return await fetch_once(active_client, attempt_timeout)
        except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.TransportError) as e:
            if not _is_retryable_exception(e) or attempt >= max_retries:
                raise
            attempt += 1
            delay = compute_retry_delay(attempt, base_delay)
            remaining_after = deadline - time.monotonic()
            if remaining_after <= delay or remaining_after <= 0.0:
                logger.warning(
                    f"Skipping retry ({attempt}/{max_retries}) for indexer {indexer_id!r}: "
                    "insufficient remaining timeout budget"
                )
                raise
            suffix = f" {mode_label}" if mode_label else ""
            logger.warning(
                f"Transient {_describe_transient_error(e)} for indexer {indexer_id!r}{suffix}, "
                f"retrying ({attempt}/{max_retries})..."
            )
            await asyncio.sleep(delay)


async def _execute_indexer_fetch(
    indexer_id: str,
    fetch_once: Callable[[httpx.AsyncClient, float], Awaitable[list[dict[str, Any]]]],
    *,
    mode_label: str,
    client: httpx.AsyncClient | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    current_settings = settings or get_settings()
    request_timeout = max(0.001, current_settings.INDEXER_REQUEST_TIMEOUT_SECONDS)
    total_timeout = max(0.001, current_settings.INDEXER_TOTAL_TIMEOUT_SECONDS)
    max_retries = max(0, current_settings.RETRY_MAX_ATTEMPTS)
    base_delay = max(0.0, current_settings.RETRY_BASE_DELAY_SECONDS)

    shared_client = client or get_http_client()
    if shared_client is not None:
        return await _run_indexer_fetch_with_retries(
            shared_client,
            indexer_id,
            fetch_once,
            mode_label=mode_label,
            max_retries=max_retries,
            base_delay=base_delay,
            request_timeout=request_timeout,
            total_timeout=total_timeout,
        )

    async with httpx.AsyncClient(timeout=request_timeout, follow_redirects=True, verify=True) as fallback_client:
        return await _run_indexer_fetch_with_retries(
            fallback_client,
            indexer_id,
            fetch_once,
            mode_label=mode_label,
            max_retries=max_retries,
            base_delay=base_delay,
            request_timeout=request_timeout,
            total_timeout=total_timeout,
        )


async def _fetch_results_from_jackett(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch results from the Jackett API for a single indexer with bounded retries,
    per-attempt concurrency semaphore acquisition, and a bounded per-indexer timeout budget.
    Raises ValueError, JackettAuthError, or httpx exceptions on failure.
    """
    if not indexer_id or not indexer_id.strip():
        raise ValueError("Invalid indexer_id provided")
    if not query or not query.strip():
        raise ValueError("Invalid query provided")
    if not jackett_cookie or not jackett_cookie.strip():
        raise ValueError("Invalid jackett_cookie provided")

    current_settings = get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    cookie = jackett_cookie.strip()
    url = f"{base_url}/api/v2.0/indexers/{indexer_id.strip()}/results"
    params: dict[str, Any] = {"apikey": current_settings.API_KEY, "Query": query.strip()}
    if categories:
        params["Category[]"] = list(categories)
    headers = _build_jackett_headers(cookie)
    semaphore = get_indexer_semaphore()

    async def _attempt(active_client: httpx.AsyncClient, attempt_timeout: float) -> list[dict[str, Any]]:
        return await _fetch_results_once(
            active_client,
            url,
            params,
            headers,
            cookie,
            timeout=attempt_timeout,
            semaphore=semaphore,
        )

    return await _execute_indexer_fetch(
        indexer_id,
        _attempt,
        mode_label="",
        client=client,
        settings=current_settings,
    )


async def _parse_torznab_xml_offloaded(
    content: bytes,
    indexer_id: str,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    current = settings or get_settings()
    pool = get_torznab_xml_pool()
    if (
        pool is not None
        and current.TORZNAB_XML_PARSE_WORKERS > 0
        and len(content) >= current.TORZNAB_XML_PROCESS_POOL_MIN_BYTES
    ):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(pool, parse_torznab_xml, content, indexer_id)
    return parse_torznab_xml(content, indexer_id)


async def _fetch_torznab_once(
    client: httpx.AsyncClient,
    indexer_id: str,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    cookie: str,
    timeout: float = 30.0,
    semaphore: asyncio.Semaphore | None = None,
) -> list[dict[str, Any]]:
    response = await _get_with_auth_retry(
        client,
        url,
        params,
        headers,
        cookie,
        timeout=timeout,
        semaphore=semaphore,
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
) -> list[dict[str, Any]]:
    """
    Fetch structured movie/TV results via Jackett's Torznab XML endpoint using the same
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

    async def _attempt(active_client: httpx.AsyncClient, attempt_timeout: float) -> list[dict[str, Any]]:
        return await _fetch_torznab_once(
            active_client,
            indexer_id,
            url,
            params,
            headers,
            cookie,
            timeout=attempt_timeout,
            semaphore=semaphore,
        )

    return await _execute_indexer_fetch(
        indexer_id,
        _attempt,
        mode_label="Torznab search",
        client=client,
        settings=current_settings,
    )


async def _fetch_structured_with_fallback(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    structured: StructuredSearchParams,
    *,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    capabilities_snapshot: dict[str, IndexerSearchCapabilities] | None = None,
) -> list[dict[str, Any]]:
    """
    Dispatch a structured search to Torznab XML when supported, falling back gracefully to
    Jackett's JSON manual search with a synthesized text query when unsupported.
    """
    if capabilities_snapshot is not None:
        caps = capabilities_snapshot.get(indexer_id)
    else:
        caps = await asyncio.to_thread(get_indexer_search_capabilities_from_cache, indexer_id)

    torznab_func = resolve_torznab_function(structured)
    param_scope = get_torznab_param_scope(structured, query)

    if is_torznab_query_unsupported_in_cache(indexer_id, torznab_func, param_scope):
        logger.debug(
            "Negative Torznab cache hit for indexer %r (func=%s, scope=%s); using JSON fallback",
            indexer_id,
            torznab_func,
            param_scope,
        )
    elif indexer_supports_structured_search(caps, structured, query):
        try:
            return await _fetch_torznab_results_from_jackett(
                indexer_id,
                query,
                jackett_cookie,
                structured,
                client=client,
                categories=categories,
            )
        except TorznabUnsupportedError as exc:
            cache_scope = () if exc.is_function_level else param_scope
            record_torznab_unsupported_in_cache(indexer_id, torznab_func, cache_scope)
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
    if categories:
        return await _fetch_results_from_jackett(
            indexer_id,
            fallback_query,
            jackett_cookie,
            client=client,
            categories=categories,
        )
    return await _fetch_results_from_jackett(indexer_id, fallback_query, jackett_cookie, client=client)


async def _enqueue_message(
    result_queue: asyncio.Queue[dict[str, Any]],
    indexer_id: str,
    message_type: str,
    data: Any = None,
) -> None:
    """Helper function to enqueue a message for stream_jackett_results_for_indexer."""
    try:
        await result_queue.put(
            {
                "type": message_type,
                "indexer_id": indexer_id,
                "data": data,
            }
        )
    except Exception as queue_error:  # noqa: BLE001
        logger.error(f"Failed to put {message_type} in queue for {indexer_id!r}: {type(queue_error).__name__}")


def _classify_stream_error(
    exc: Exception,
    indexer_id: str,
    *,
    api_key: str,
    base_url: str,
) -> tuple[bool, str]:
    """
    Classify an upstream indexer exception into (should_record_circuit_failure, safe_error_message)
    and emit the corresponding structured log entry.
    """
    if isinstance(exc, JackettAuthError):
        logger.warning(f"Authentication failed fetching from indexer {indexer_id!r}")
        return False, "Authentication failed with Jackett API"
    if isinstance(exc, httpx.HTTPStatusError):
        logger.error(f"HTTP error fetching from indexer {indexer_id!r}: status={exc.response.status_code}")
        return True, f"Upstream indexer error (HTTP {exc.response.status_code})"
    if isinstance(exc, httpx.TimeoutException):
        logger.warning(f"Timeout fetching from indexer {indexer_id!r}")
        return True, "Timeout fetching from upstream indexer"
    if isinstance(exc, httpx.HTTPError):
        logger.error(f"Transport error fetching from indexer {indexer_id!r} ({type(exc).__name__})")
        return True, "Error connecting to upstream indexer"
    if isinstance(exc, ValueError):
        safe_msg = sanitize_error_text(str(exc), api_key=api_key, base_url=base_url) or INVALID_RESPONSE_FORMAT
        logger.error(f"Invalid response from indexer {indexer_id!r}: {safe_msg}")
        return True, safe_msg
    logger.error(f"Unexpected error fetching from indexer {indexer_id!r} ({type(exc).__name__})")
    return True, "Unexpected error fetching from upstream indexer"


async def stream_jackett_results_for_indexer(
    indexer_id: str,
    query: str,
    result_queue: asyncio.Queue[dict[str, Any]],
    jackett_cookie: str,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    force: bool = False,
    structured: StructuredSearchParams | None = None,
    capabilities_snapshot: dict[str, IndexerSearchCapabilities] | None = None,
) -> None:
    """
    Fetch results from a single indexer and put them in the queue as they arrive.
    Always enqueues a terminal indexer_complete or indexer_error event (except on cancellation).
    """
    current_settings = get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    api_key = current_settings.API_KEY

    if not is_secure_url(base_url):
        error_msg = "Insecure JACKETT_API_URL: HTTPS or localhost is required"
        logger.error(error_msg)
        await _enqueue_message(result_queue, indexer_id, "indexer_error", {"error": error_msg})
        return

    if not circuit_breaker.allow_request(indexer_id, force=force):
        logger.warning(f"Circuit breaker open for indexer {indexer_id!r}; skipping upstream call")
        await _enqueue_message(
            result_queue,
            indexer_id,
            "indexer_error",
            {"error": "Indexer temporarily unavailable (circuit open)"},
        )
        return

    try:
        if structured is not None and structured.is_structured:
            results = await _fetch_structured_with_fallback(
                indexer_id,
                query,
                jackett_cookie,
                structured,
                client=client,
                categories=categories,
                capabilities_snapshot=capabilities_snapshot,
            )
        elif categories:
            results = await _fetch_results_from_jackett(
                indexer_id,
                query,
                jackett_cookie,
                client=client,
                categories=categories,
            )
        else:
            results = await _fetch_results_from_jackett(indexer_id, query, jackett_cookie, client=client)

        circuit_breaker.record_success(indexer_id)

        for result in results:
            if isinstance(result, dict):
                await _enqueue_message(result_queue, indexer_id, "result", result)

        await _enqueue_message(result_queue, indexer_id, "indexer_complete", None)

    except asyncio.CancelledError:
        circuit_breaker.release_probe(indexer_id)
        raise
    except Exception as exc:  # noqa: BLE001
        record_failure, error_msg = _classify_stream_error(
            exc,
            indexer_id,
            api_key=api_key,
            base_url=base_url,
        )
        if record_failure:
            circuit_breaker.record_failure(indexer_id)
        else:
            circuit_breaker.release_probe(indexer_id)
        await _enqueue_message(result_queue, indexer_id, "indexer_error", {"error": error_msg})
