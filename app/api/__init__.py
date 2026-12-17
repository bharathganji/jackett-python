import asyncio
import hmac
import logging
import re
import time
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Any

import orjson
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.services.cache import (
    DetailedIndexer,
    close_cache,
    get_configured_indexers_from_cache,
    get_detailed_configured_indexers_from_cache,
    get_stale_detailed_indexers_from_cache,
    set_configured_indexers_in_cache,
    set_detailed_configured_indexers_in_cache,
)
from app.services.jackett_client import (
    circuit_breaker,
    close_http_client,
    get_detailed_configured_indexers,
    get_jackett_cookie_cached,
    get_settings,
    init_http_client,
    sanitize_error_text,
    stream_jackett_results_for_indexer,
)
from app.services.utils import ResultDeduplicator, trimmed_result

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants for error messages and media types
AUTHENTICATION_ERROR = "Failed to authenticate with Jackett"
INDEXER_FETCH_ERROR = "Unexpected error occurred while fetching indexers"
SEARCH_ERROR = "Unexpected error occurred during search"
CRITICAL_ERROR = "Critical error occurred"
QUERY_REQUIRED_ERROR = "Query parameter is required and cannot be empty"
STREAM_MEDIA_TYPE = "text/event-stream"

INDEXER_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
CATEGORY_ID_PATTERN = re.compile(r"^[0-9]{1,10}$")
MAX_CATEGORY_IDS = 50
DEFAULT_QUEUE_MAXSIZE = 1000

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
)


class SecurityHeadersMiddleware:
    """
    Pure ASGI middleware that attaches baseline security headers to all HTTP responses
    without buffering StreamingResponse / SSE streams.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {name.lower() for name, _ in headers}
                for header_name, header_value in SECURITY_HEADERS:
                    if header_name not in existing:
                        headers.append((header_name, header_value))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_security_headers)

_indexers_lock = asyncio.Lock()
_last_refresh_time: float = 0.0
_bearer_scheme = HTTPBearer(auto_error=False)


class AuthError(Exception):
    """Custom exception for authentication/indexer errors in generators."""


class MultipleIndexerSearchRequest(BaseModel):
    indexer_ids: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of configured indexer IDs to search",
    )


class SearchCompletePayload(BaseModel):
    completed: list[str]
    failed: list[str]
    results_count: int = 0
    message: str | None = None


def format_sse_event(data: str, event: str | None = None) -> str:
    """
    Format a Server-Sent Events frame safely, preventing CR/LF frame injection.
    """
    if event is not None and ("\r" in event or "\n" in event):
        raise ValueError("SSE event name cannot contain line breaks")

    lines = data.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    parts: list[str] = []
    if event is not None:
        parts.append(f"event: {event}\n")
    for line in lines:
        parts.append(f"data: {line}\n")
    parts.append("\n")
    return "".join(parts)


def _format_single_line_text(text: str) -> str:
    current_settings = get_settings()
    return sanitize_error_text(
        text,
        api_key=current_settings.API_KEY,
        base_url=current_settings.JACKETT_API_URL.rstrip("/"),
    )


def _format_search_complete(payload: SearchCompletePayload) -> str:
    encoded = orjson.dumps(payload.model_dump(exclude_none=True)).decode()
    return format_sse_event(encoded, event="search_complete")


def build_cors_config(allowed_origins_raw: str, allow_credentials: bool = False) -> dict[str, Any]:
    """
    Build safe CORSMiddleware configuration from environment settings.
    Rejects combining wildcard '*' with allow_credentials=True.
    """
    origins = [origin.strip() for origin in allowed_origins_raw.split(",") if origin.strip()]
    has_wildcard = "*" in origins

    if has_wildcard and allow_credentials:
        raise ValueError("CORS_ALLOW_CREDENTIALS cannot be True when CORS_ALLOWED_ORIGINS contains '*'")

    effective_credentials = False if (not origins or has_wildcard) else allow_credentials

    return {
        "allow_origins": origins,
        "allow_credentials": effective_credentials,
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Authorization", "Content-Type", "Accept", "Cache-Control"],
    }


def _validate_indexer_id(indexer_id: str) -> str:
    stripped = indexer_id.strip()
    if not stripped:
        raise HTTPException(status_code=400, detail="Indexer ID is required and cannot be empty")
    if not INDEXER_ID_PATTERN.fullmatch(stripped):
        raise HTTPException(status_code=400, detail="Invalid indexer ID format")
    return stripped


def _validate_query(query: str) -> str:
    stripped = query.strip()
    if not stripped:
        raise HTTPException(status_code=400, detail=QUERY_REQUIRED_ERROR)
    max_len = get_settings().MAX_QUERY_LENGTH
    if len(stripped) > max_len:
        raise HTTPException(status_code=400, detail=f"Query exceeds maximum length of {max_len} characters")
    return stripped


def _validate_categories(raw_categories: list[str] | None) -> list[str] | None:
    """
    Parse and validate optional Torznab numeric category IDs from comma-separated or repeated query params.
    Returns a deduplicated list of numeric strings, or None when empty/omitted.
    """
    if not raw_categories:
        return None

    validated: list[str] = []
    seen: set[str] = set()

    for entry in raw_categories:
        for token in entry.split(","):
            stripped = token.strip()
            if not stripped:
                continue
            if not CATEGORY_ID_PATTERN.fullmatch(stripped) or int(stripped) <= 0:
                raise HTTPException(status_code=400, detail="Invalid category ID format")
            if stripped not in seen:
                seen.add(stripped)
                validated.append(stripped)
                if len(validated) > MAX_CATEGORY_IDS:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Too many category IDs requested (maximum {MAX_CATEGORY_IDS})",
                    )

    return validated or None


async def require_api_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> None:
    """
    Enforce Bearer token authentication against APP_AUTH_TOKEN using constant-time comparison.
    Fails closed with HTTP 503 when APP_AUTH_TOKEN is unset or empty.
    """
    expected_token = get_settings().APP_AUTH_TOKEN.strip()
    if not expected_token:
        raise HTTPException(status_code=503, detail="Server authentication is not configured")

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not hmac.compare_digest(credentials.credentials, expected_token)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def reset_refresh_cooldown() -> None:
    """Reset the indexer refresh cooldown timestamp (for tests)."""
    global _last_refresh_time
    _last_refresh_time = 0.0


def get_indexer_ids_from_cache() -> set[str] | None:
    """
    Helper function to get indexer IDs from cache using detailed format, with fallback to simple format.
    Returns a set of indexer IDs or None if not found.
    """
    detailed_indexers = get_detailed_configured_indexers_from_cache()
    if detailed_indexers:
        return {indexer["id"] for indexer in detailed_indexers if "id" in indexer}

    simple_indexers = get_configured_indexers_from_cache()
    if simple_indexers:
        return set(simple_indexers)

    return None


async def load_detailed_indexers(refresh: bool = False) -> list[DetailedIndexer]:
    """
    Unified singleflight loader for detailed configured indexers with refresh cooldown and stale fallback.
    Offloads synchronous diskcache I/O via asyncio.to_thread.
    """
    global _last_refresh_time

    cooldown = get_settings().REFRESH_COOLDOWN_SECONDS

    if not refresh:
        cached = await asyncio.to_thread(get_detailed_configured_indexers_from_cache)
        if cached:
            return cached
    elif _last_refresh_time > 0.0 and (time.monotonic() - _last_refresh_time) < cooldown:
        cached = await asyncio.to_thread(get_detailed_configured_indexers_from_cache)
        if cached:
            logger.info("Returning cached indexers during refresh cooldown window")
            return cached

    async with _indexers_lock:
        if not refresh:
            cached = await asyncio.to_thread(get_detailed_configured_indexers_from_cache)
            if cached:
                return cached
        elif _last_refresh_time > 0.0 and (time.monotonic() - _last_refresh_time) < cooldown:
            cached = await asyncio.to_thread(get_detailed_configured_indexers_from_cache)
            if cached:
                logger.info("Returning cached indexers after coalesced refresh")
                return cached

        jackett_cookie = await get_jackett_cookie_cached()
        if not jackett_cookie:
            stale = await asyncio.to_thread(get_stale_detailed_indexers_from_cache)
            if stale:
                logger.warning("Failed to retrieve Jackett cookie; serving stale cached indexers")
                return stale
            raise HTTPException(status_code=500, detail="Failed to retrieve Jackett cookie")

        try:
            detailed_indexers = await get_detailed_configured_indexers(jackett_cookie)
        except (HTTPException, Exception) as exc:  # noqa: BLE001
            stale = await asyncio.to_thread(get_stale_detailed_indexers_from_cache)
            if stale:
                logger.warning(f"Upstream indexer refresh failed ({type(exc).__name__}); serving stale cached indexers")
                return stale
            raise

        await asyncio.to_thread(set_detailed_configured_indexers_in_cache, detailed_indexers)
        simple_indexers = [indexer["id"] for indexer in detailed_indexers if "id" in indexer]
        await asyncio.to_thread(set_configured_indexers_in_cache, simple_indexers)
        _last_refresh_time = time.monotonic()

        return detailed_indexers


async def ensure_jackett_auth_and_indexers() -> tuple[str, set[str]]:
    """
    Common helper for authentication and unified indexer fetching/caching.
    Returns (jackett_cookie, configured_indexers) or raises AuthError with a sanitized error message.
    """
    jackett_cookie = await get_jackett_cookie_cached()
    if not jackett_cookie:
        raise AuthError(AUTHENTICATION_ERROR)

    configured_indexers = await asyncio.to_thread(get_indexer_ids_from_cache)

    if not configured_indexers:
        try:
            detailed_indexers = await load_detailed_indexers(refresh=False)
            configured_indexers = {indexer["id"] for indexer in detailed_indexers if "id" in indexer}
        except HTTPException as e:
            raw_detail = e.detail if isinstance(e.detail, str) else orjson.dumps(e.detail).decode()
            safe_detail = _format_single_line_text(raw_detail) or INDEXER_FETCH_ERROR
            logger.error(f"Failed to fetch indexers: {safe_detail}")
            raise AuthError(safe_detail) from e
        except Exception as e:  # noqa: BLE001
            logger.error(f"Unexpected error fetching indexers ({type(e).__name__})")
            raise AuthError(INDEXER_FETCH_ERROR) from e

    return jackett_cookie, configured_indexers


@asynccontextmanager
async def managed_indexer_tasks(
    indexer_ids: Iterable[str],
    query: str,
    jackett_cookie: str,
    max_queue_size: int = DEFAULT_QUEUE_MAXSIZE,
    categories: list[str] | None = None,
    force: bool = False,
) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
    """
    Shared async context manager owning indexer search tasks.
    Cancels and awaits all unfinished tasks in a finally block on normal exit, timeout,
    GeneratorExit, or asyncio.CancelledError so zero tasks leak.
    """
    result_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max_queue_size)
    extra_kwargs: dict[str, Any] = {}
    if categories:
        extra_kwargs["categories"] = categories
    if force:
        extra_kwargs["force"] = True
    tasks: list[asyncio.Task[None]] = [
        asyncio.create_task(
            stream_jackett_results_for_indexer(indexer_id, query, result_queue, jackett_cookie, **extra_kwargs)
        )
        for indexer_id in indexer_ids
    ]
    try:
        yield result_queue
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


async def process_results_queue(
    result_queue: asyncio.Queue[dict[str, Any]],
    valid_indexers: set[str],
    deduplicator: ResultDeduplicator | None = None,
    is_single: bool = False,
    deadline_seconds: float | None = None,
) -> AsyncIterator[str | dict[str, Any]]:
    """
    Common queue polling loop for SSE generators with bounded total search deadline
    and per-item error isolation for malformed upstream results.
    """
    completed_indexers: set[str] = set()
    failed_indexers: set[str] = set()
    total_indexers = len(valid_indexers)
    results_streamed = 0

    total_timeout = deadline_seconds if deadline_seconds is not None else get_settings().SEARCH_DEADLINE_SECONDS
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, total_timeout)

    while len(completed_indexers) + len(failed_indexers) < total_indexers:
        try:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError

            item = await asyncio.wait_for(result_queue.get(), timeout=remaining)

            item_type = item.get("type")
            indexer_id = str(item.get("indexer_id", ""))

            if item_type == "result":
                try:
                    raw_data = item.get("data")
                    if not isinstance(raw_data, dict):
                        raise TypeError(f"Expected dict result item, got {type(raw_data).__name__}")

                    if deduplicator is None or not deduplicator.is_duplicate(raw_data):
                        result_data = trimmed_result(raw_data)
                        result_data["IndexerId"] = indexer_id
                        yield format_sse_event(orjson.dumps(result_data).decode())
                        results_streamed += 1
                except Exception as item_err:  # noqa: BLE001
                    logger.warning(
                        f"Skipping malformed result from indexer {indexer_id!r} ({type(item_err).__name__})"
                    )
                    continue

            elif item_type == "indexer_complete":
                completed_indexers.add(indexer_id)
                yield format_sse_event(_format_single_line_text(indexer_id), event="indexer_complete")

            elif item_type == "indexer_error":
                failed_indexers.add(indexer_id)
                err_payload = item.get("data")
                raw_error = (
                    str(err_payload.get("error", "Unknown error"))
                    if isinstance(err_payload, dict)
                    else "Unknown error"
                )
                safe_error = _format_single_line_text(raw_error) or "Upstream indexer error"
                yield format_sse_event(f"{indexer_id}: {safe_error}", event="indexer_error")

        except TimeoutError:
            remaining_indexers = list(valid_indexers.difference(completed_indexers, failed_indexers))
            for indexer_id in remaining_indexers:
                failed_indexers.add(indexer_id)
                yield format_sse_event(f"{indexer_id}: Timeout", event="indexer_error")
            if is_single:
                logger.warning(
                    f"Single indexer search timeout: {remaining_indexers[0] if remaining_indexers else 'unknown'!r}"
                )
            else:
                logger.warning(f"Search timeout: {len(remaining_indexers)} indexers timed out")
            break
        except Exception as e:  # noqa: BLE001
            if is_single:
                idx = next(iter(valid_indexers), "unknown")
                logger.error(f"Error processing results from {idx!r} ({type(e).__name__})")
                yield format_sse_event(f"{idx}: Processing error", event="indexer_error")
            else:
                logger.error(f"Unexpected error during search ({type(e).__name__})")
                yield format_sse_event(SEARCH_ERROR, event="error")
            break

    yield {
        "completed": completed_indexers,
        "failed": failed_indexers,
        "results_streamed": results_streamed,
    }


async def event_generator(
    query: str,
    categories: list[str] | None = None,
    force: bool = False,
) -> AsyncIterator[str]:
    """Stream individual results from all indexers in parallel as they arrive."""
    try:
        try:
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers()
        except AuthError as e:
            yield format_sse_event(_format_single_line_text(str(e)), event="error")
            return

        deduplicator = ResultDeduplicator()
        stats: dict[str, Any] = {}

        async with managed_indexer_tasks(
            configured_indexers,
            query,
            jackett_cookie,
            categories=categories,
            force=force,
        ) as result_queue:
            async for event in process_results_queue(result_queue, configured_indexers, deduplicator):
                if isinstance(event, dict):
                    stats = event
                    break
                yield event

        payload = SearchCompletePayload(
            completed=sorted(stats.get("completed", set())),
            failed=sorted(stats.get("failed", set())),
            results_count=int(stats.get("results_streamed", 0)),
        )
        yield _format_search_complete(payload)

    except Exception as e:  # noqa: BLE001
        logger.error(f"Critical error in event generator ({type(e).__name__})")
        yield format_sse_event(CRITICAL_ERROR, event="error")


async def multiple_indexers_event_generator(
    indexer_ids: list[str],
    query: str,
    categories: list[str] | None = None,
    force: bool = False,
) -> AsyncIterator[str]:
    """Stream individual results from specified indexers in parallel as they arrive."""
    try:
        try:
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers()
        except AuthError as e:
            yield format_sse_event(_format_single_line_text(str(e)), event="error")
            return

        invalid_indexers: list[str] = []
        valid_indexers: list[str] = []

        for indexer_id in indexer_ids:
            if indexer_id in configured_indexers:
                valid_indexers.append(indexer_id)
            else:
                invalid_indexers.append(indexer_id)

        if invalid_indexers:
            for invalid_id in invalid_indexers:
                yield format_sse_event(
                    f"{_format_single_line_text(invalid_id)}: Indexer not found or not configured",
                    event="indexer_error",
                )
            preview = invalid_indexers[:10]
            logger.warning(
                f"Invalid indexers requested (count={len(invalid_indexers)}, sample={preview!r})"
            )

        if not valid_indexers:
            payload = SearchCompletePayload(
                completed=[],
                failed=invalid_indexers,
                results_count=0,
                message="No valid indexers provided",
            )
            yield _format_search_complete(payload)
            return

        deduplicator = ResultDeduplicator()
        stats: dict[str, Any] = {}

        async with managed_indexer_tasks(
            valid_indexers,
            query,
            jackett_cookie,
            categories=categories,
            force=force,
        ) as result_queue:
            async for event in process_results_queue(result_queue, set(valid_indexers), deduplicator):
                if isinstance(event, dict):
                    stats = event
                    break
                yield event

        failed_indexers = set(stats.get("failed", set())).union(set(invalid_indexers))
        payload = SearchCompletePayload(
            completed=sorted(stats.get("completed", set())),
            failed=sorted(failed_indexers),
            results_count=int(stats.get("results_streamed", 0)),
        )
        yield _format_search_complete(payload)

    except Exception as e:  # noqa: BLE001
        logger.error(f"Critical error in multiple indexers generator ({type(e).__name__})")
        yield format_sse_event(CRITICAL_ERROR, event="error")


async def single_indexer_event_generator(
    indexer_id: str,
    query: str,
    categories: list[str] | None = None,
    force: bool = False,
) -> AsyncIterator[str]:
    """Stream results from a single indexer."""
    try:
        try:
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers()
        except AuthError as e:
            yield format_sse_event(_format_single_line_text(str(e)), event="error")
            return

        if indexer_id not in configured_indexers:
            logger.error(f"Indexer not found: {indexer_id!r}")
            yield format_sse_event(
                f"Indexer '{_format_single_line_text(indexer_id)}' not found or not configured",
                event="error",
            )
            return

        stats: dict[str, Any] = {}

        async with managed_indexer_tasks(
            [indexer_id],
            query,
            jackett_cookie,
            categories=categories,
            force=force,
        ) as result_queue:
            async for event in process_results_queue(result_queue, {indexer_id}, is_single=True):
                if isinstance(event, dict):
                    stats = event
                    break
                yield event

        payload = SearchCompletePayload(
            completed=sorted(stats.get("completed", set())),
            failed=sorted(stats.get("failed", set())),
            results_count=int(stats.get("results_streamed", 0)),
        )
        yield _format_search_complete(payload)

    except Exception as e:  # noqa: BLE001
        logger.error(f"Critical error in single indexer generator ({type(e).__name__})")
        yield format_sse_event(CRITICAL_ERROR, event="error")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage shared resources (pooled httpx.AsyncClient and diskcache) across FastAPI app lifecycle."""
    init_http_client()
    try:
        yield
    finally:
        await close_http_client()
        await asyncio.to_thread(close_cache)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    current_settings = get_settings()
    cors_config = build_cors_config(
        current_settings.CORS_ALLOWED_ORIGINS,
        allow_credentials=current_settings.CORS_ALLOW_CREDENTIALS,
    )

    fastapi_app = FastAPI(
        title="Jackett Python API",
        version="2.1.0",
        description="FastAPI streaming wrapper for Jackett API",
        lifespan=lifespan,
    )
    fastapi_app.add_middleware(CORSMiddleware, **cors_config)
    fastapi_app.add_middleware(SecurityHeadersMiddleware)

    @fastapi_app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @fastapi_app.get("/search", dependencies=[Depends(require_api_auth)])
    async def search(
        query: str,
        categories: list[str] | None = Query(default=None),
        force: bool = False,
    ) -> StreamingResponse:
        validated_query = _validate_query(query)
        validated_categories = _validate_categories(categories)
        try:
            return StreamingResponse(
                event_generator(validated_query, categories=validated_categories, force=force),
                media_type=STREAM_MEDIA_TYPE,
            )
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error in search endpoint ({type(e).__name__})")
            raise HTTPException(status_code=500, detail="Internal server error occurred during search") from e

    @fastapi_app.get("/indexers", dependencies=[Depends(require_api_auth)])
    async def get_indexers(refresh: bool = False) -> JSONResponse:
        """
        Get configured indexers with detailed information including id, site_link, categories,
        and live circuit breaker status.
        """
        try:
            detailed_indexers = await load_detailed_indexers(refresh=refresh)
            enriched_indexers = [
                {
                    **indexer,
                    **circuit_breaker.get_status(indexer["id"]),
                }
                for indexer in detailed_indexers
            ]
            return JSONResponse(
                content={
                    "indexers": enriched_indexers,
                    "total": len(enriched_indexers),
                }
            )
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error in indexers endpoint ({type(e).__name__})")
            raise HTTPException(status_code=500, detail="Internal server error occurred while fetching indexers") from e

    @fastapi_app.get("/search/{indexer_id}", dependencies=[Depends(require_api_auth)])
    async def search_single_indexer(
        indexer_id: str,
        query: str,
        categories: list[str] | None = Query(default=None),
        force: bool = False,
    ) -> StreamingResponse:
        """Search a specific indexer."""
        validated_indexer_id = _validate_indexer_id(indexer_id)
        validated_query = _validate_query(query)
        validated_categories = _validate_categories(categories)

        try:
            return StreamingResponse(
                single_indexer_event_generator(
                    validated_indexer_id,
                    validated_query,
                    categories=validated_categories,
                    force=force,
                ),
                media_type=STREAM_MEDIA_TYPE,
            )
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error in single indexer search endpoint ({type(e).__name__})")
            raise HTTPException(
                status_code=500,
                detail="Internal server error occurred during single indexer search",
            ) from e

    @fastapi_app.post("/search/multiple", dependencies=[Depends(require_api_auth)])
    async def search_multiple_indexers(
        query: str,
        request: MultipleIndexerSearchRequest,
        categories: list[str] | None = Query(default=None),
        force: bool = False,
    ) -> StreamingResponse:
        """Search multiple specific indexers."""
        if not request.indexer_ids:
            raise HTTPException(status_code=400, detail="At least one indexer ID is required")

        max_ids = get_settings().MAX_INDEXER_IDS
        if len(request.indexer_ids) > max_ids:
            raise HTTPException(
                status_code=400,
                detail=f"Too many indexer IDs requested (maximum {max_ids})",
            )

        validated_query = _validate_query(query)
        validated_categories = _validate_categories(categories)

        stripped_ids = [idx.strip() for idx in request.indexer_ids if idx and idx.strip()]
        if not stripped_ids:
            raise HTTPException(status_code=400, detail="At least one valid indexer ID is required")

        unique_indexer_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in stripped_ids:
            validated_id = _validate_indexer_id(raw_id)
            if validated_id not in seen:
                seen.add(validated_id)
                unique_indexer_ids.append(validated_id)

        try:
            return StreamingResponse(
                multiple_indexers_event_generator(
                    unique_indexer_ids,
                    validated_query,
                    categories=validated_categories,
                    force=force,
                ),
                media_type=STREAM_MEDIA_TYPE,
            )
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error in multiple indexer search endpoint ({type(e).__name__})")
            raise HTTPException(
                status_code=500,
                detail="Internal server error occurred during multiple indexer search",
            ) from e

    @fastapi_app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "message": "Jackett Python API - Enhanced",
            "version": "2.1.0",
            "endpoints": {
                "/health": "Unauthenticated liveness healthcheck",
                "/search": "Search all configured indexers",
                "/search/{indexer_id}": "Search a specific indexer",
                "/search/multiple": "Search multiple specific indexers (POST with JSON body)",
                "/indexers": "Get detailed list of configured indexers with site links and supported categories",
            },
            "enhancements": {
                "multiple_indexer_search": "POST endpoint at /search/multiple accepts array of indexer IDs",
                "indexers_endpoint": "Returns [{'id': 'indexer_id', 'site_link': 'https://...', 'categories': ['Movies', ...]}] instead of just IDs",
                "backward_compatibility": "All existing search functions remain unchanged",
                "caching": "Enhanced caching with detailed indexer information",
            },
            "usage_examples": {
                "multiple_search": {
                    "method": "POST",
                    "url": "/search/multiple?query=your+search+query",
                    "body": {
                        "indexer_ids": ["indexer1", "indexer2", "indexer3"],
                    },
                    "description": "Search only the specified indexers with query in URL parameter",
                },
            },
        }

    return fastapi_app


app = create_app()
