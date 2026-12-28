import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.indexers import (
    AUTHENTICATION_ERROR,
    INDEXER_FETCH_ERROR,
    AuthError,
    ensure_jackett_auth_and_indexers,
    get_indexer_ids_from_cache,
    load_detailed_indexers,
    reset_refresh_cooldown,
)
from app.api.mcp_server import McpMountProxy, create_mcp_server
from app.api.middleware import (
    SECURITY_HEADERS,
    McpAbuseProtectionMiddleware,
    McpHostOriginMiddleware,
    PathScopedCORSMiddleware,
    SecurityHeadersMiddleware,
    SelectiveGZipMiddleware,
    build_cors_config,
    build_mcp_cors_config,
)
from app.api.routes import build_router
from app.api.security import (
    CATEGORY_ID_PATTERN,
    INDEXER_ID_PATTERN,
    MAX_CATEGORY_IDS,
    QUERY_REQUIRED_ERROR,
    MultipleIndexerSearchRequest,
    get_request_settings,
    require_api_auth,
)
from app.api.streaming import (
    CRITICAL_ERROR,
    DEFAULT_QUEUE_MAXSIZE,
    SEARCH_ERROR,
    STREAM_MEDIA_TYPE,
    SearchCompletePayload,
    event_generator,
    format_sse_event,
    format_sse_result_bytes,
    managed_indexer_tasks,
    multiple_indexers_event_generator,
    process_results_queue,
    single_indexer_event_generator,
)
from app.config import Settings, get_settings
from app.services.auth import close_auth_tasks
from app.services.cache import close_cache
from app.services.download_clients import (
    DownloadClientConfigError,
    DownloadClientUpstreamError,
    DownloadItemValidationError,
    close_download_http_client,
    init_download_http_client,
)
from app.services.http_client import close_http_client, init_http_client
from app.services.jackett_client import (
    close_torznab_xml_pool,
    init_torznab_xml_pool,
    reset_indexer_test_locks,
)
from app.services.mcp_search import (
    close_in_flight_inspects,
    close_in_flight_searches,
    reset_mcp_inspect_state,
)
from app.services.mcp_serializer import reset_inspect_token_store
from app.services.resilience import CircuitBreaker, circuit_breaker, get_indexer_semaphore
from app.services.torrent_proxy import close_in_flight_torrent_inspects, reset_torrent_inspect_state

__all__ = [
    "AUTHENTICATION_ERROR",
    "CATEGORY_ID_PATTERN",
    "CRITICAL_ERROR",
    "DEFAULT_QUEUE_MAXSIZE",
    "INDEXER_FETCH_ERROR",
    "INDEXER_ID_PATTERN",
    "MAX_CATEGORY_IDS",
    "QUERY_REQUIRED_ERROR",
    "SEARCH_ERROR",
    "SECURITY_HEADERS",
    "STREAM_MEDIA_TYPE",
    "AppState",
    "AuthError",
    "McpAbuseProtectionMiddleware",
    "McpHostOriginMiddleware",
    "MultipleIndexerSearchRequest",
    "PathScopedCORSMiddleware",
    "SearchCompletePayload",
    "SecurityHeadersMiddleware",
    "SelectiveGZipMiddleware",
    "app",
    "build_cors_config",
    "build_mcp_cors_config",
    "create_app",
    "ensure_jackett_auth_and_indexers",
    "event_generator",
    "format_sse_event",
    "format_sse_result_bytes",
    "get_indexer_ids_from_cache",
    "get_request_settings",
    "lifespan",
    "load_detailed_indexers",
    "managed_indexer_tasks",
    "multiple_indexers_event_generator",
    "process_results_queue",
    "require_api_auth",
    "reset_refresh_cooldown",
    "single_indexer_event_generator",
]


@dataclass
class AppState:
    """Lifespan-scoped runtime state attached to FastAPI app.state."""

    settings: Settings
    http_client: httpx.AsyncClient
    circuit_breaker: CircuitBreaker
    indexer_semaphore: asyncio.Semaphore


async def _handle_download_client_status_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, (DownloadClientConfigError, DownloadClientUpstreamError))
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


async def _handle_download_item_validation_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, DownloadItemValidationError)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    """Manage shared resources (pooled httpx.AsyncClients and diskcache) across FastAPI app lifecycle."""
    current_settings: Settings = getattr(fastapi_app.state, "settings", None) or get_settings()
    app_cb: CircuitBreaker = getattr(fastapi_app.state, "circuit_breaker", None) or CircuitBreaker(
        settings=current_settings
    )
    http_client = init_http_client(settings=current_settings)
    init_download_http_client(settings=current_settings)
    fastapi_app.state.app_state = AppState(
        settings=current_settings,
        http_client=http_client,
        circuit_breaker=app_cb,
        indexer_semaphore=get_indexer_semaphore(settings=current_settings),
    )
    try:
        init_torznab_xml_pool(current_settings)
        mcp_server = getattr(fastapi_app.state, "mcp_server", None)
        if mcp_server is not None:
            if getattr(fastapi_app.state, "mcp_lifespan_used", False):
                mcp_server, mcp_asgi_app = create_mcp_server(fastapi_app)
                fastapi_app.state.mcp_server = mcp_server
                fastapi_app.state.mcp_asgi_app = mcp_asgi_app
            fastapi_app.state.mcp_lifespan_used = True
            async with mcp_server.session_manager.run():
                yield
        else:
            yield
    finally:
        await close_in_flight_searches()
        await close_in_flight_inspects()
        await close_in_flight_torrent_inspects()
        await close_auth_tasks()
        await asyncio.to_thread(close_torznab_xml_pool)
        await close_download_http_client()
        await close_http_client()
        await asyncio.to_thread(close_cache)
        reset_inspect_token_store()
        reset_mcp_inspect_state()
        reset_torrent_inspect_state()
        reset_indexer_test_locks()


def create_app(
    settings: Settings | None = None,
    *,
    circuit_breaker_instance: CircuitBreaker | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    current_settings = settings or get_settings()
    cors_config = build_cors_config(
        current_settings.CORS_ALLOWED_ORIGINS,
        allow_credentials=current_settings.CORS_ALLOW_CREDENTIALS,
    )
    mcp_cors_config = build_mcp_cors_config(current_settings.MCP_ALLOWED_ORIGINS)

    fastapi_app = FastAPI(
        title="Jackett Python API",
        version="2.1.0",
        description="FastAPI streaming wrapper for Jackett API",
        lifespan=lifespan,
    )
    fastapi_app.state.settings = settings
    fastapi_app.state.circuit_breaker = circuit_breaker_instance
    mcp_server, mcp_asgi_app = create_mcp_server(fastapi_app)
    fastapi_app.state.mcp_server = mcp_server
    fastapi_app.state.mcp_asgi_app = mcp_asgi_app
    fastapi_app.state.mcp_lifespan_used = False

    fastapi_app.add_middleware(
        SelectiveGZipMiddleware,
        enabled=current_settings.GZIP_ENABLED,
        minimum_size=current_settings.GZIP_MIN_BYTES,
        compresslevel=current_settings.GZIP_COMPRESS_LEVEL,
    )
    fastapi_app.add_middleware(
        McpAbuseProtectionMiddleware,
        rate_limit_rps=current_settings.MCP_RATE_LIMIT_RPS,
        rate_limit_burst=current_settings.MCP_RATE_LIMIT_BURST,
        max_concurrent_per_ip=current_settings.MCP_MAX_CONCURRENT_REQUESTS_PER_IP,
        ip_tracker_max_entries=current_settings.MCP_IP_TRACKER_MAX_ENTRIES,
        max_request_body_bytes=current_settings.MCP_MAX_REQUEST_BODY_BYTES,
        trusted_proxy_ips=current_settings.MCP_TRUSTED_PROXY_IPS,
    )
    fastapi_app.add_middleware(
        PathScopedCORSMiddleware,
        rest_cors_config=cors_config,
        mcp_cors_config=mcp_cors_config,
    )
    fastapi_app.add_middleware(
        McpHostOriginMiddleware,
        allowed_hosts=current_settings.MCP_ALLOWED_HOSTS,
        allowed_origins=current_settings.MCP_ALLOWED_ORIGINS,
    )
    fastapi_app.add_middleware(SecurityHeadersMiddleware)
    fastapi_app.add_exception_handler(DownloadClientConfigError, _handle_download_client_status_error)
    fastapi_app.add_exception_handler(DownloadClientUpstreamError, _handle_download_client_status_error)
    fastapi_app.add_exception_handler(DownloadItemValidationError, _handle_download_item_validation_error)
    fastapi_app.include_router(build_router())
    fastapi_app.mount("/mcp", McpMountProxy(fastapi_app))
    return fastapi_app


app = create_app(circuit_breaker_instance=circuit_breaker)
