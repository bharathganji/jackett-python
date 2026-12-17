import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.api.downloads import build_downloads_router
from app.api.indexers import load_detailed_indexers
from app.api.security import (
    MultipleIndexerSearchRequest,
    _validate_and_deduplicate_indexer_ids,
    _validate_categories,
    _validate_indexer_id,
    _validate_query,
    _validate_structured_search_params,
    get_request_settings,
    require_api_auth,
)
from app.api.streaming import (
    STREAM_MEDIA_TYPE,
    event_generator,
    multiple_indexers_event_generator,
    single_indexer_event_generator,
)
from app.config import Settings
from app.services.resilience import CircuitBreaker, circuit_breaker

logger = logging.getLogger(__name__)


class IndexerStatusItem(BaseModel):
    id: str
    site_link: str
    categories: list[str]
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


def _resolve_circuit_breaker(request: Request) -> CircuitBreaker:
    app_state = getattr(request.app.state, "app_state", None)
    cb: CircuitBreaker | None = getattr(app_state, "circuit_breaker", None)
    return cb if cb is not None else circuit_breaker


def build_router() -> APIRouter:
    """Create and configure the API router with all HTTP and SSE endpoints."""
    router = APIRouter()

    @router.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get("/search", dependencies=[Depends(require_api_auth)])
    async def search(
        query: str = "",
        categories: list[str] | None = Query(default=None),
        force: bool = False,
        include_mirrors: bool = False,
        search_type: str | None = None,
        imdb_id: str | None = None,
        tmdb_id: str | None = None,
        tvdb_id: str | None = None,
        season: str | None = None,
        ep: str | None = None,
        episode: str | None = None,
        year: str | None = None,
        settings: Settings = Depends(get_request_settings),
    ) -> StreamingResponse:
        structured = _validate_structured_search_params(
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
            ep=ep,
            episode=episode,
            year=year,
        )
        validated_query = _validate_query(
            query,
            max_length=settings.MAX_QUERY_LENGTH,
            allow_empty=structured.has_media_id,
        )
        validated_categories = _validate_categories(categories)
        return StreamingResponse(
            event_generator(
                validated_query,
                categories=validated_categories,
                force=force,
                include_mirrors=include_mirrors,
                structured=structured if structured.is_structured else None,
                settings=settings,
            ),
            media_type=STREAM_MEDIA_TYPE,
        )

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
    ) -> IndexersResponse:
        """
        Get configured indexers with detailed information including id, site_link, categories,
        and live circuit breaker status.
        """
        try:
            detailed_indexers = await load_detailed_indexers(refresh=refresh, settings=settings)
            active_cb = _resolve_circuit_breaker(request)
            enriched_indexers = [
                IndexerStatusItem.model_validate(
                    {
                        **indexer,
                        **active_cb.get_status(indexer["id"]),
                    }
                )
                for indexer in detailed_indexers
            ]
            return IndexersResponse(
                indexers=enriched_indexers,
                total=len(enriched_indexers),
            )
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error in indexers endpoint ({type(e).__name__})")
            raise HTTPException(status_code=500, detail="Internal server error occurred while fetching indexers") from e

    @router.get("/search/{indexer_id}", dependencies=[Depends(require_api_auth)])
    async def search_single_indexer(
        indexer_id: str,
        query: str = "",
        categories: list[str] | None = Query(default=None),
        force: bool = False,
        search_type: str | None = None,
        imdb_id: str | None = None,
        tmdb_id: str | None = None,
        tvdb_id: str | None = None,
        season: str | None = None,
        ep: str | None = None,
        episode: str | None = None,
        year: str | None = None,
        settings: Settings = Depends(get_request_settings),
    ) -> StreamingResponse:
        """Search a specific indexer."""
        validated_indexer_id = _validate_indexer_id(indexer_id)
        structured = _validate_structured_search_params(
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
            ep=ep,
            episode=episode,
            year=year,
        )
        validated_query = _validate_query(
            query,
            max_length=settings.MAX_QUERY_LENGTH,
            allow_empty=structured.has_media_id,
        )
        validated_categories = _validate_categories(categories)
        return StreamingResponse(
            single_indexer_event_generator(
                validated_indexer_id,
                validated_query,
                categories=validated_categories,
                force=force,
                structured=structured if structured.is_structured else None,
                settings=settings,
            ),
            media_type=STREAM_MEDIA_TYPE,
        )

    @router.post("/search/multiple", dependencies=[Depends(require_api_auth)])
    async def search_multiple_indexers(
        request: MultipleIndexerSearchRequest,
        query: str = "",
        categories: list[str] | None = Query(default=None),
        force: bool = False,
        include_mirrors: bool = False,
        search_type: str | None = None,
        imdb_id: str | None = None,
        tmdb_id: str | None = None,
        tvdb_id: str | None = None,
        season: str | None = None,
        ep: str | None = None,
        episode: str | None = None,
        year: str | None = None,
        settings: Settings = Depends(get_request_settings),
    ) -> StreamingResponse:
        """Search multiple specific indexers."""
        unique_indexer_ids = _validate_and_deduplicate_indexer_ids(
            request.indexer_ids,
            max_ids=settings.MAX_INDEXER_IDS,
        )
        structured = _validate_structured_search_params(
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
            ep=ep,
            episode=episode,
            year=year,
        )
        validated_query = _validate_query(
            query,
            max_length=settings.MAX_QUERY_LENGTH,
            allow_empty=structured.has_media_id,
        )
        validated_categories = _validate_categories(categories)
        return StreamingResponse(
            multiple_indexers_event_generator(
                unique_indexer_ids,
                validated_query,
                categories=validated_categories,
                force=force,
                include_mirrors=include_mirrors,
                structured=structured if structured.is_structured else None,
                settings=settings,
            ),
            media_type=STREAM_MEDIA_TYPE,
        )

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
                "/indexers": "Get detailed list of configured indexers with site links and supported categories",
                "/downloads/clients": "List configured download clients, reachability, and categories",
                "/downloads/torrents": "List normalized active torrents from a configured download client",
                "/downloads/torrents/action": "Pause, resume, or remove torrents in a configured download client",
                "/downloads/torrent": "Proxy a validated Jackett .torrent file download",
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

    router.include_router(build_downloads_router())
    return router
