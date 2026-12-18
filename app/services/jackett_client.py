import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from typing import Any

import httpx
from fastapi import HTTPException

from app.config import Settings, get_settings, reset_settings_cache
from app.services.auth import (
    IndexerExecutionBudget,
    IndexerQueueTimeoutError,
    JackettAuthError,
    _get_with_auth_retry,
    _is_auth_failure_response,
    _perform_jackett_login_flow,
    _post_with_auth_retry,
    get_jackett_cookie,
    get_jackett_cookie_cached,
    reset_auth_failure_cooldown,
)
from app.services.cache import (
    DetailedIndexer,
    IndexerSubcategory,
    get_indexer_search_capabilities_from_cache,
    is_browse_backend_unsupported_in_cache,
    is_torznab_query_unsupported_in_cache,
    record_browse_backend_unsupported_in_cache,
    record_torznab_unsupported_in_cache,
)
from app.services.cpu_pool import (
    close_cpu_pool,
    get_active_cpu_pool,
    init_cpu_pool,
    run_in_cpu_pool_with_fallback,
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
_indexer_test_locks: dict[str, asyncio.Lock] = {}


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
    "IndexerExecutionBudget",
    "IndexerQueueTimeoutError",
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
    "_parse_indexer_subcategories",
    "_parse_indexer_tags",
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
    "reset_indexer_test_locks",
    "reset_settings_cache",
    "sanitize_error_text",
    "stream_jackett_results_for_indexer",
    "test_jackett_indexer",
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


def _resolve_torznab_parent_group(num_id: int | None) -> str:
    if num_id is not None and 1000 <= num_id <= 8999:
        return TORZNAB_PARENT_GROUPS.get((num_id // 1000) * 1000, "Other")
    return "Other"


def _parse_indexer_subcategories(caps: Any) -> list[IndexerSubcategory]:
    """Extract exact numeric subcategory IDs, labels, and parent groups from Jackett `caps`."""
    if not isinstance(caps, list):
        return []

    by_id: dict[int, IndexerSubcategory] = {}
    for item in caps:
        if not isinstance(item, dict):
            continue

        raw_id = item.get("ID", item.get("id"))
        raw_name = item.get("Name", item.get("name"))
        if not isinstance(raw_id, (int, str)) or isinstance(raw_id, bool) or not isinstance(raw_name, str):
            continue

        id_str = str(raw_id).strip()
        name = raw_name.strip()
        if not id_str or not name:
            continue

        try:
            num_id = int(id_str)
        except ValueError:
            continue
        if num_id <= 0 or num_id in by_id:
            continue

        by_id[num_id] = {
            "id": num_id,
            "name": name,
            "group": _resolve_torznab_parent_group(num_id),
        }

    return [by_id[sub_id] for sub_id in sorted(by_id)]


def _parse_indexer_tags(raw_tags: Any) -> list[str]:
    """Normalize Jackett indexer `tags` into unique, sorted non-empty strings."""
    if isinstance(raw_tags, str):
        tokens = [token.strip() for token in raw_tags.split(",") if token.strip()]
    elif isinstance(raw_tags, list):
        tokens = [item.strip() for item in raw_tags if isinstance(item, str) and item.strip()]
    else:
        return []
    return sorted(set(tokens), key=str.lower)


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

        try:
            num_id: int | None = int(id_str)
        except ValueError:
            num_id = None

        groups.add(_resolve_torznab_parent_group(num_id))

    return sorted(groups, key=lambda g: (g == "Other", g))


async def get_detailed_configured_indexers(
    jackett_cookie: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[DetailedIndexer]:
    """
    Get detailed information about configured indexers including id, name, type, last_error,
    site_link, categories, subcategories, tags, language, and description.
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
            raw_language = indexer.get("language")
            raw_description = indexer.get("description")
            safe_last_error = (
                sanitize_error_text(raw_last_error, api_key=api_key, base_url=base_url)
                if isinstance(raw_last_error, str) and raw_last_error.strip()
                else ""
            )
            safe_description = (
                sanitize_error_text(raw_description, api_key=api_key, base_url=base_url) or None
                if isinstance(raw_description, str) and raw_description.strip()
                else None
            )
            language = raw_language.strip() if isinstance(raw_language, str) and raw_language.strip() else None
            caps = indexer.get("caps")
            categories = _parse_indexer_categories(caps)
            subcategories = _parse_indexer_subcategories(caps)
            tags = _parse_indexer_tags(indexer.get("tags"))
            detailed_indexers.append(
                {
                    "id": indexer_id,
                    "name": raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else indexer_id,
                    "type": raw_type.strip() if isinstance(raw_type, str) else "",
                    "last_error": safe_last_error,
                    "site_link": sanitize_http_url(indexer.get("site_link")) or "",
                    "categories": categories,
                    "subcategories": subcategories,
                    "tags": tags,
                    "language": language,
                    "description": safe_description,
                    "search_capabilities": parse_indexer_search_capabilities(indexer, categories),
                }
            )
    if not detailed_indexers:
        logger.warning(NO_CONFIGURED_INDEXERS)
    return detailed_indexers


async def test_jackett_indexer(
    indexer_id: str,
    jackett_cookie: str,
    *,
    client: httpx.AsyncClient | None = None,
    settings: Settings | None = None,
) -> tuple[bool, float, str | None]:
    """
    Probe a single configured Jackett indexer via `/api/v2.0/indexers/{indexer_id}/test`
    with bounded timeout and per-indexer concurrency guard.
    Returns (ok, latency_ms, sanitized_error).
    """
    current_settings = settings or get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    api_key = current_settings.API_KEY
    if not is_secure_url(base_url):
        raise HTTPException(
            status_code=400,
            detail="Insecure JACKETT_API_URL: HTTPS or localhost is required",
        )

    cookie = jackett_cookie.strip()
    url = f"{base_url}/api/v2.0/indexers/{indexer_id.strip()}/test"
    params = {"apikey": api_key}
    headers = _build_jackett_headers(cookie)
    timeout = max(0.001, current_settings.INDEXER_REQUEST_TIMEOUT_SECONDS)

    lock = _get_indexer_test_lock(indexer_id)
    async with lock:
        started = time.monotonic()
        try:
            active_client = client or get_http_client()
            if active_client is not None:
                response = await _post_with_auth_retry(
                    active_client,
                    url,
                    params,
                    headers,
                    cookie,
                    timeout=timeout,
                    semaphore=None,
                )
            else:
                async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, verify=True) as fallback_client:
                    response = await _post_with_auth_retry(
                        fallback_client,
                        url,
                        params,
                        headers,
                        cookie,
                        timeout=timeout,
                        semaphore=None,
                    )
            latency_ms = round((time.monotonic() - started) * 1000.0, 1)
            if 200 <= response.status_code < 300:
                return True, latency_ms, None

            raw_detail = ""
            try:
                body = json.loads(response.content)
                if isinstance(body, dict):
                    raw_detail = str(body.get("error") or body.get("result") or body.get("message") or "")
            except (json.JSONDecodeError, ValueError, TypeError):
                raw_detail = response.text[:300]
            safe_detail = sanitize_error_text(raw_detail, api_key=api_key, base_url=base_url)
            error_msg = safe_detail or f"Upstream indexer test failed (HTTP {response.status_code})"
            return False, latency_ms, error_msg
        except (HTTPException, JackettAuthError):
            raise
        except httpx.TimeoutException:
            latency_ms = round((time.monotonic() - started) * 1000.0, 1)
            return False, latency_ms, "Timeout testing upstream indexer"
        except httpx.HTTPError:
            latency_ms = round((time.monotonic() - started) * 1000.0, 1)
            return False, latency_ms, "Error connecting to upstream indexer"
        except Exception as exc:  # noqa: BLE001
            latency_ms = round((time.monotonic() - started) * 1000.0, 1)
            safe_msg = sanitize_error_text(str(exc), api_key=api_key, base_url=base_url)
            return False, latency_ms, safe_msg or "Unexpected error testing upstream indexer"


async def _fetch_results_once(
    client: httpx.AsyncClient,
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
    fetch_once: Callable[[httpx.AsyncClient, float, IndexerExecutionBudget], Awaitable[list[dict[str, Any]]]],
    *,
    mode_label: str,
    max_retries: int,
    base_delay: float,
    request_timeout: float,
    total_timeout: float,
    search_deadline: float,
) -> list[dict[str, Any]]:
    budget = IndexerExecutionBudget(total_timeout=total_timeout, search_deadline=search_deadline)
    attempt = 0

    while True:
        now = time.monotonic()
        if budget.active_deadline is not None and (budget.active_deadline - now) <= 0.0:
            raise httpx.TimeoutException(f"Per-indexer timeout budget exhausted for {indexer_id!r}")
        if (budget.search_deadline - now) <= 0.0:
            if budget.active_deadline is None:
                raise IndexerQueueTimeoutError("Timed out waiting for available indexer concurrency slot")
            raise httpx.TimeoutException(f"Search deadline exhausted for {indexer_id!r}")

        try:
            return await fetch_once(active_client, request_timeout, budget)
        except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.TransportError) as e:
            if not _is_retryable_exception(e) or attempt >= max_retries:
                raise
            attempt += 1
            delay = compute_retry_delay(attempt, base_delay)
            remaining_after = budget.remaining_budget(time.monotonic())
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
    fetch_once: Callable[[httpx.AsyncClient, float, IndexerExecutionBudget], Awaitable[list[dict[str, Any]]]],
    *,
    mode_label: str,
    client: httpx.AsyncClient | None = None,
    settings: Settings | None = None,
    search_deadline: float | None = None,
) -> list[dict[str, Any]]:
    current_settings = settings or get_settings()
    request_timeout = max(0.001, current_settings.INDEXER_REQUEST_TIMEOUT_SECONDS)
    total_timeout = max(0.001, current_settings.INDEXER_TOTAL_TIMEOUT_SECONDS)
    max_retries = max(0, current_settings.RETRY_MAX_ATTEMPTS)
    base_delay = max(0.0, current_settings.RETRY_BASE_DELAY_SECONDS)
    effective_search_deadline = (
        search_deadline
        if search_deadline is not None
        else time.monotonic() + max(0.001, current_settings.SEARCH_DEADLINE_SECONDS)
    )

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
            search_deadline=effective_search_deadline,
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
            search_deadline=effective_search_deadline,
        )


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
) -> list[dict[str, Any]]:
    try:
        return await _fetch_torznab_results_from_jackett(
            indexer_id,
            "",
            jackett_cookie,
            StructuredSearchParams(),
            client=client,
            categories=categories,
            search_deadline=search_deadline,
        )
    except TorznabUnsupportedError as exc:
        cache_scope = () if exc.is_function_level else category_scope
        record_browse_backend_unsupported_in_cache(indexer_id, "torznab", cache_scope)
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
) -> list[dict[str, Any]]:
    json_scope = () if exc.response.status_code == 501 else category_scope
    record_browse_backend_unsupported_in_cache(indexer_id, "json", json_scope)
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
    )


async def _fetch_results_from_jackett(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    *,
    search_deadline: float | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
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
        )

    current_settings = get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    cookie = jackett_cookie.strip()
    url = f"{base_url}/api/v2.0/indexers/{indexer_id.strip()}/results"
    params: dict[str, Any] = {"apikey": current_settings.API_KEY}
    if cleaned_query:
        params["Query"] = cleaned_query
    if categories:
        params["Category[]"] = list(categories)
    headers = _build_jackett_headers(cookie)
    semaphore = get_indexer_semaphore()

    async def _attempt(
        active_client: httpx.AsyncClient,
        attempt_timeout: float,
        budget: IndexerExecutionBudget,
    ) -> list[dict[str, Any]]:
        return await _fetch_results_once(
            active_client,
            url,
            params,
            headers,
            cookie,
            timeout=attempt_timeout,
            semaphore=semaphore,
            budget=budget,
        )

    try:
        return await _execute_indexer_fetch(
            indexer_id,
            _attempt,
            mode_label="",
            client=client,
            settings=current_settings,
            search_deadline=search_deadline,
        )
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
            )
        raise


async def _parse_torznab_xml_offloaded(
    content: bytes,
    indexer_id: str,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    current = settings or get_settings()
    if current.TORZNAB_XML_PARSE_WORKERS <= 0 or len(content) < current.TORZNAB_XML_PROCESS_POOL_MIN_BYTES:
        return parse_torznab_xml(content, indexer_id)

    pool_override = _torznab_xml_pool if _torznab_xml_pool is not get_active_cpu_pool() else None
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
                search_deadline=search_deadline,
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
            search_deadline=search_deadline,
        )
    return await _fetch_results_from_jackett(
        indexer_id,
        fallback_query,
        jackett_cookie,
        client=client,
        search_deadline=search_deadline,
    )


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
    if isinstance(exc, IndexerQueueTimeoutError):
        logger.warning(f"Queue timeout waiting for concurrency slot for indexer {indexer_id!r}")
        safe_msg = sanitize_error_text(str(exc), api_key=api_key, base_url=base_url)
        return False, safe_msg or "Timed out waiting for available indexer concurrency slot"
    if isinstance(exc, JackettAuthError):
        logger.warning(f"Authentication failed fetching from indexer {indexer_id!r}")
        return False, "Authentication failed with Jackett API"
    if isinstance(exc, BrokenExecutor):
        logger.error(f"Local parser worker failed while processing indexer {indexer_id!r} ({type(exc).__name__})")
        return False, "Internal parser error while processing indexer response"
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
    search_deadline: float | None = None,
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
                search_deadline=search_deadline,
            )
        elif categories:
            results = await _fetch_results_from_jackett(
                indexer_id,
                query,
                jackett_cookie,
                client=client,
                categories=categories,
                search_deadline=search_deadline,
                force=force,
            )
        else:
            results = await _fetch_results_from_jackett(
                indexer_id,
                query,
                jackett_cookie,
                client=client,
                search_deadline=search_deadline,
                force=force,
            )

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
