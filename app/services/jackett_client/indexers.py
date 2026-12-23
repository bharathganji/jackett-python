import asyncio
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
from app.services.cache import DetailedIndexer
from app.services.cpu_pool import run_in_cpu_pool_with_fallback
from app.services.http_client import get_http_client, is_secure_url
from app.services.jackett_client.normalize import (
    _decode_and_normalize_configured_indexers as _decode_and_normalize_configured_indexers,
)
from app.services.jackett_client.normalize import (
    _normalize_configured_indexers as _normalize_configured_indexers,
)
from app.services.jackett_client.normalize import (
    _parse_indexer_caps as _parse_indexer_caps,
)
from app.services.jackett_client.normalize import (
    _parse_indexer_categories as _parse_indexer_categories,
)
from app.services.jackett_client.normalize import (
    _parse_indexer_subcategories as _parse_indexer_subcategories,
)
from app.services.jackett_client.normalize import (
    _parse_indexer_tags as _parse_indexer_tags,
)
from app.services.jackett_client.normalize import (
    _parse_indexers_json as _parse_indexers_json,
)
from app.services.jackett_client.normalize import (
    _resolve_torznab_parent_group as _resolve_torznab_parent_group,
)
from app.services.jackett_client.pool import (
    INVALID_RESPONSE_FORMAT,
    NO_CONFIGURED_INDEXERS,
    _build_jackett_headers,
    _describe_transient_error,
    _is_retryable_exception,
)
from app.services.resilience import compute_retry_delay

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
            resp = await _get_with_auth_retry(
                active_client,
                url,
                params,
                headers,
                cookie,
                timeout=attempt_timeout,
                semaphore=None,
                budget=budget,
                settings=settings,
            )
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


async def _parse_detailed_indexers_response_offloaded(
    response: httpx.Response,
    *,
    api_key: str,
    base_url: str,
    settings: Settings | None = None,
) -> list[DetailedIndexer]:
    current = settings or get_settings()
    content = response.content
    try:
        if current.TORZNAB_XML_PARSE_WORKERS <= 0 or len(content) < current.JACKETT_JSON_PROCESS_POOL_MIN_BYTES:
            return _decode_and_normalize_configured_indexers(content, api_key, base_url)
        return await run_in_cpu_pool_with_fallback(
            _decode_and_normalize_configured_indexers,
            content,
            api_key,
            base_url,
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


async def _fetch_indexers_raw_response(
    jackett_cookie: str | None = None,
    client: httpx.AsyncClient | None = None,
    *,
    settings: Settings | None = None,
) -> tuple[httpx.Response, Settings]:
    current_settings = settings or get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    if not is_secure_url(base_url):
        raise HTTPException(
            status_code=400,
            detail="Insecure JACKETT_API_URL: HTTPS or localhost is required to transmit credentials securely",
        )

    resolved_cookie: str | None = jackett_cookie.strip() if jackett_cookie else None
    if not resolved_cookie:
        try:
            resolved_cookie = await get_jackett_cookie_cached(
                timeout=current_settings.INDEXER_TOTAL_TIMEOUT_SECONDS,
                settings=settings,
            )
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
        return response, current_settings
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _raise_indexers_http_error(exc) from exc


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
    response, current_settings = await _fetch_indexers_raw_response(jackett_cookie, client=client, settings=settings)
    try:
        return await _parse_indexers_response_offloaded(response, settings=current_settings)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _raise_indexers_http_error(exc) from exc


def _is_unpatched_fetch_indexers_data() -> bool:
    return (
        getattr(fetch_indexers_data, "__module__", None) == __name__
        and getattr(fetch_indexers_data, "__qualname__", None) == "fetch_indexers_data"
    )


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

    if _is_unpatched_fetch_indexers_data():
        response, resolved_settings = await _fetch_indexers_raw_response(
            jackett_cookie, client=client, settings=settings
        )
        try:
            detailed_indexers = await _parse_detailed_indexers_response_offloaded(
                response,
                api_key=api_key,
                base_url=base_url,
                settings=resolved_settings,
            )
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise _raise_indexers_http_error(exc) from exc
    else:
        indexers_data = await fetch_indexers_data(jackett_cookie, client=client, settings=settings)
        detailed_indexers = _normalize_configured_indexers(indexers_data, api_key=api_key, base_url=base_url)

    if not detailed_indexers:
        logger.warning(NO_CONFIGURED_INDEXERS)
    return detailed_indexers
