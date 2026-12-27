import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from app.api.downloads import build_downloads_router
from app.api.indexers import (
    AuthError,
    ensure_jackett_auth_and_indexers,
    format_single_line_text,
    load_detailed_indexers,
)
from app.api.indexers_http import build_indexers_http_response
from app.api.routes_search import build_search_router
from app.api.security import (
    _validate_indexer_id,
    get_request_settings,
    require_api_auth,
)
from app.config import Settings
from app.services.cache import DetailedIndexer
from app.services.jackett_client import JackettAuthError, test_jackett_indexer
from app.services.resilience import CircuitBreaker, circuit_breaker

logger = logging.getLogger(__name__)


class IndexerSubcategoryItem(BaseModel):
    id: int
    name: str
    group: str


class IndexerStatusItem(BaseModel):
    id: str
    site_link: str
    categories: list[str]
    subcategories: list[IndexerSubcategoryItem] | None = None
    tags: list[str] | None = None
    language: str | None = None
    description: str | None = None
    name: str | None = None
    type: str | None = None
    last_error: str | None = None
    search_capabilities: dict[str, list[str]] | None = None
    circuit_state: str
    cooldown_remaining_s: float
    consecutive_failures: int


class IndexersResponse(BaseModel):
    indexers: list[IndexerStatusItem]
    total: int


class IndexerTestResponse(BaseModel):
    id: str
    status: Literal["ok", "error"]
    latency_ms: float
    error: str | None = None
    circuit_state: str
    cooldown_remaining_s: float
    consecutive_failures: int


_DEFAULT_CIRCUIT_STATUS: dict[str, Any] = {
    "circuit_state": "closed",
    "cooldown_remaining_s": 0.0,
    "consecutive_failures": 0,
}


def _build_validated_base_indexers_payload(
    detailed_indexers: list[DetailedIndexer],
) -> list[dict[str, Any]]:
    return [
        IndexerStatusItem.model_validate(
            {
                **indexer,
                **_DEFAULT_CIRCUIT_STATUS,
            }
        ).model_dump(mode="json", exclude_none=True)
        for indexer in detailed_indexers
    ]


def _serialize_indexers_response_json(
    detailed_indexers: list[Any],
    active_cb: CircuitBreaker,
) -> bytes:
    enriched_indexers = [
        IndexerStatusItem.model_validate(
            {
                **indexer,
                **active_cb.get_status(indexer["id"]),
            }
        )
        for indexer in detailed_indexers
    ]
    payload = IndexersResponse(
        indexers=enriched_indexers,
        total=len(enriched_indexers),
    )
    return payload.model_dump_json(exclude_none=True).encode("utf-8")


def _resolve_circuit_breaker(request: Request) -> CircuitBreaker:
    app_state = getattr(request.app.state, "app_state", None)
    cb: CircuitBreaker | None = getattr(app_state, "circuit_breaker", None)
    return cb if cb is not None else circuit_breaker


async def _handle_test_indexer(
    indexer_id: str,
    request: Request,
    settings: Settings,
) -> IndexerTestResponse:
    validated_indexer_id = _validate_indexer_id(indexer_id)
    try:
        jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers(settings=settings)
    except AuthError as exc:
        raise HTTPException(
            status_code=502,
            detail=format_single_line_text(str(exc), settings=settings) or "Failed to authenticate with Jackett",
        ) from exc

    if validated_indexer_id not in configured_indexers:
        raise HTTPException(
            status_code=404,
            detail=f"Indexer '{validated_indexer_id}' not found or not configured",
        )

    try:
        probe_result = await test_jackett_indexer(
            validated_indexer_id,
            jackett_cookie,
            settings=settings,
        )
    except JackettAuthError as exc:
        raise HTTPException(
            status_code=502,
            detail="Authentication failed with Jackett API",
        ) from exc
    ok, latency_ms, error_msg = probe_result
    should_record_failure = bool(getattr(probe_result, "should_record_circuit_failure", not ok))
    active_cb = _resolve_circuit_breaker(request)
    if ok:
        active_cb.record_success(validated_indexer_id)
    elif should_record_failure:
        active_cb.record_failure(validated_indexer_id)

    safe_error = format_single_line_text(error_msg, settings=settings) if error_msg else None
    status_snapshot = active_cb.get_status(validated_indexer_id)
    return IndexerTestResponse(
        id=validated_indexer_id,
        status="ok" if ok else "error",
        latency_ms=latency_ms,
        error=safe_error,
        circuit_state=str(status_snapshot["circuit_state"]),
        cooldown_remaining_s=float(status_snapshot["cooldown_remaining_s"]),
        consecutive_failures=int(status_snapshot["consecutive_failures"]),
    )


def build_router() -> APIRouter:
    """Create and configure the API router with all HTTP and SSE endpoints."""
    router = APIRouter()

    @router.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get(
        "/indexers",
        response_model=IndexersResponse,
        response_model_exclude_none=True,
        dependencies=[Depends(require_api_auth)],
    )
    async def get_indexers(
        request: Request,
        refresh: bool = False,
        settings: Settings = Depends(get_request_settings),
    ) -> Response:
        """
        Get configured indexers with detailed information including id, site_link, categories,
        subcategories, tags, language, description, and live circuit breaker status.
        """
        try:
            detailed_indexers = await load_detailed_indexers(refresh=refresh, settings=settings)
            active_cb = _resolve_circuit_breaker(request)
            return await build_indexers_http_response(
                detailed_indexers,
                active_cb,
                request,
                settings,
                serialize_fn=_serialize_indexers_response_json,
                build_base_items_fn=_build_validated_base_indexers_payload,
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in indexers endpoint ({type(e).__name__})")
            raise HTTPException(status_code=500, detail="Internal server error occurred while fetching indexers") from e

    @router.post(
        "/indexers/{indexer_id}/test",
        response_model=IndexerTestResponse,
        dependencies=[Depends(require_api_auth)],
    )
    async def test_indexer(
        indexer_id: str,
        request: Request,
        settings: Settings = Depends(get_request_settings),
    ) -> IndexerTestResponse:
        """Probe a single configured Jackett indexer and update its circuit breaker status."""
        return await _handle_test_indexer(indexer_id, request, settings)

    @router.get("/")
    async def root() -> dict[str, Any]:
        return {
            "message": "Jackett Python API - Enhanced",
            "version": "2.1.0",
            "endpoints": {
                "/health": "Unauthenticated liveness healthcheck",
                "/search": "Search all configured indexers",
                "/search/{indexer_id}": "Search a specific indexer",
                "/search/multiple": "Search multiple specific indexers (POST with JSON body)",
                "/indexers": "Get detailed list of configured indexers with site links, subcategories, tags, and supported categories",
                "/indexers/{indexer_id}/test": "Probe a single configured indexer and update its circuit breaker status",
                "/downloads/clients": "List configured download clients, reachability, and categories",
                "/downloads/torrents": "List normalized active torrents and telemetry from a configured download client",
                "/downloads/torrents/action": "Pause, resume, recheck, or remove torrents in a configured download client",
                "/downloads/speed-limit": "Toggle or set alternate speed limits on a configured download client",
                "/downloads/torrent": "Proxy a validated Jackett .torrent file download",
                "/downloads/torrent/inspect": "Inspect a validated Jackett .torrent file tree and metadata",
                "/downloads/send": "Send single or batch torrents to a configured download client",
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

    router.include_router(build_search_router())
    router.include_router(build_downloads_router())
    return router
