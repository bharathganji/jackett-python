import asyncio
import json
import logging
import time
from typing import Any

import httpx
from fastapi import HTTPException

from app.config import Settings, get_settings
from app.services.auth import (
    IndexerExecutionBudget,
    IndexerQueueTimeoutError,
    JackettAuthError,
    _get_with_auth_retry,
    get_jackett_cookie_cached,
)
from app.services.cache import DetailedIndexer, IndexerSubcategory
from app.services.compat import _accepts_kwarg
from app.services.cpu_pool import run_in_cpu_pool_with_fallback
from app.services.http_client import get_http_client, is_secure_url, sanitize_error_text
from app.services.jackett_client.pool import (
    INVALID_RESPONSE_FORMAT,
    NO_CONFIGURED_INDEXERS,
    TORZNAB_PARENT_GROUPS,
    _build_jackett_headers,
    _describe_transient_error,
    _is_retryable_exception,
)
from app.services.resilience import compute_retry_delay
from app.services.torznab import parse_indexer_search_capabilities
from app.services.utils import sanitize_http_url

logger = logging.getLogger(__name__)


async def _fetch_indexers_with_retries(
    active_client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    cookie: str,
    max_retries: int,
    base_delay: float,
    *,
    timeout: float = 30.0,
    total_timeout: float | None = None,
    settings: Settings | None = None,
) -> httpx.Response:
    current_settings = settings or get_settings()
    effective_total_timeout = (
        total_timeout if total_timeout is not None else current_settings.INDEXER_TOTAL_TIMEOUT_SECONDS
    )
    deadline = time.monotonic() + max(0.0, effective_total_timeout)
    budget = IndexerExecutionBudget(total_timeout=max(0.0, effective_total_timeout), search_deadline=deadline)
    attempt = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise httpx.TimeoutException("Timed out fetching indexers")
        attempt_timeout = min(timeout, remaining)
        try:
            retry_kwargs: dict[str, Any] = {"timeout": attempt_timeout, "semaphore": None}
            if _accepts_kwarg(_get_with_auth_retry, "budget"):
                retry_kwargs["budget"] = budget
            if settings is not None and _accepts_kwarg(_get_with_auth_retry, "settings"):
                retry_kwargs["settings"] = settings
            resp = await _get_with_auth_retry(active_client, url, params, headers, cookie, **retry_kwargs)
            resp.raise_for_status()
            return resp
        except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.TransportError) as e:
            if not _is_retryable_exception(e) or attempt >= max_retries:
                raise
            attempt += 1
            delay = compute_retry_delay(attempt, base_delay)
            remaining_after = deadline - time.monotonic()
            if remaining_after <= delay or remaining_after <= 0.0:
                logger.warning(
                    f"Skipping retry ({attempt}/{max_retries}) fetching indexers: insufficient remaining timeout budget"
                )
                raise
            logger.warning(
                f"Transient {_describe_transient_error(e)} fetching indexers, retrying ({attempt}/{max_retries})..."
            )
            await asyncio.sleep(delay)


def _parse_indexers_json(content: bytes) -> list[dict[str, Any]]:
    try:
        indexers_data = json.loads(content)
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        raise ValueError(INVALID_RESPONSE_FORMAT) from e

    if not isinstance(indexers_data, list):
        raise ValueError(INVALID_RESPONSE_FORMAT)

    return indexers_data


def _parse_indexers_response(response: httpx.Response) -> list[dict[str, Any]]:
    try:
        return _parse_indexers_json(response.content)
    except ValueError as e:
        cause = e.__cause__ if e.__cause__ is not None else e
        logger.error(f"Failed to parse indexers JSON response ({type(cause).__name__})")
        raise HTTPException(status_code=500, detail=INVALID_RESPONSE_FORMAT) from e


async def _parse_indexers_response_offloaded(
    response: httpx.Response,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    current = settings or get_settings()
    content = response.content
    try:
        if current.TORZNAB_XML_PARSE_WORKERS <= 0 or len(content) < current.JACKETT_JSON_PROCESS_POOL_MIN_BYTES:
            return _parse_indexers_json(content)
        return await run_in_cpu_pool_with_fallback(
            _parse_indexers_json,
            content,
            settings=current,
        )
    except ValueError as e:
        cause = e.__cause__ if e.__cause__ is not None else e
        logger.error(f"Failed to parse indexers JSON response ({type(cause).__name__})")
        raise HTTPException(status_code=500, detail=INVALID_RESPONSE_FORMAT) from e


def _raise_indexers_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, JackettAuthError):
        return HTTPException(status_code=401, detail=str(exc))
    if isinstance(exc, httpx.HTTPStatusError):
        error_message = f"Jackett API HTTP error: {exc.response.status_code}"
        logger.error(error_message)
        return HTTPException(status_code=exc.response.status_code, detail=error_message)
    if isinstance(exc, (httpx.TimeoutException, IndexerQueueTimeoutError, TimeoutError)):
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
    *,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch raw indexer data from Jackett API.
    Used by get_detailed_configured_indexers.
    If the provided or cached cookie is expired/invalid, automatically refreshes the cookie and retries once.
    """
    current_settings = settings or get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    if not is_secure_url(base_url):
        raise HTTPException(
            status_code=400,
            detail="Insecure JACKETT_API_URL: HTTPS or localhost is required to transmit credentials securely",
        )

    resolved_cookie: str | None = jackett_cookie.strip() if jackett_cookie else None
    if not resolved_cookie:
        cookie_kwargs: dict[str, Any] = {}
        if settings is not None and _accepts_kwarg(get_jackett_cookie_cached, "settings"):
            cookie_kwargs["settings"] = current_settings
        if _accepts_kwarg(get_jackett_cookie_cached, "timeout"):
            cookie_kwargs["timeout"] = current_settings.INDEXER_TOTAL_TIMEOUT_SECONDS
        try:
            resolved_cookie = await get_jackett_cookie_cached(**cookie_kwargs)
        except Exception as exc:  # noqa: BLE001
            raise _raise_indexers_http_error(exc) from exc
    if not resolved_cookie:
        raise HTTPException(status_code=400, detail="Jackett cookie is required")

    cookie = resolved_cookie.strip()
    params = {"apikey": current_settings.API_KEY, "configured": "true"}
    headers = _build_jackett_headers(cookie)
    url = f"{base_url}/api/v2.0/indexers"
    max_retries = current_settings.RETRY_MAX_ATTEMPTS
    base_delay = current_settings.RETRY_BASE_DELAY_SECONDS
    request_timeout = current_settings.INDEXER_REQUEST_TIMEOUT_SECONDS
    total_timeout = current_settings.INDEXER_TOTAL_TIMEOUT_SECONDS

    fetch_args = (url, params, headers, cookie, max_retries, base_delay)
    fetch_kwargs: dict[str, Any] = {"timeout": request_timeout, "total_timeout": total_timeout, "settings": settings}
    try:
        active_client = client or get_http_client()
        if active_client is not None:
            response = await _fetch_indexers_with_retries(active_client, *fetch_args, **fetch_kwargs)
        else:
            async with httpx.AsyncClient(
                timeout=request_timeout, follow_redirects=True, verify=True
            ) as fallback_client:
                response = await _fetch_indexers_with_retries(fallback_client, *fetch_args, **fetch_kwargs)
        return await _parse_indexers_response_offloaded(response, settings=current_settings)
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

        by_id[num_id] = {"id": num_id, "name": name, "group": _resolve_torznab_parent_group(num_id)}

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
    *,
    settings: Settings | None = None,
) -> list[DetailedIndexer]:
    """
    Get detailed information about configured indexers including id, name, type, last_error,
    site_link, categories, subcategories, tags, language, and description.
    """
    current_settings = settings or get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    api_key = current_settings.API_KEY

    fetch_kwargs: dict[str, Any] = {"client": client}
    if settings is not None and _accepts_kwarg(fetch_indexers_data, "settings"):
        fetch_kwargs["settings"] = settings
    indexers_data = await fetch_indexers_data(jackett_cookie, **fetch_kwargs)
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
