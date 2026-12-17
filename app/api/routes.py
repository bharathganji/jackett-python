import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import ORJSONResponse, StreamingResponse

from app.api.downloads import build_downloads_router
from app.api.indexers import load_detailed_indexers
from app.api.security import (
    MultipleIndexerSearchRequest,
    _validate_and_deduplicate_indexer_ids,
    _validate_categories,
    _validate_indexer_id,
    _validate_query,
    require_api_auth,
)
from app.api.streaming import (
    STREAM_MEDIA_TYPE,
    event_generator,
    multiple_indexers_event_generator,
    single_indexer_event_generator,
)
from app.services.resilience import circuit_breaker

logger = logging.getLogger(__name__)


def build_router() -> APIRouter:
    """Create and configure the API router with all HTTP and SSE endpoints."""
    router = APIRouter()

    @router.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get("/search", dependencies=[Depends(require_api_auth)])
    async def search(
        query: str,
        categories: list[str] | None = Query(default=None),
        force: bool = False,
        include_mirrors: bool = False,
    ) -> StreamingResponse:
        validated_query = _validate_query(query)
        validated_categories = _validate_categories(categories)
        return StreamingResponse(
            event_generator(
                validated_query,
                categories=validated_categories,
                force=force,
                include_mirrors=include_mirrors,
            ),
            media_type=STREAM_MEDIA_TYPE,
        )

    @router.get("/indexers", dependencies=[Depends(require_api_auth)])
    async def get_indexers(refresh: bool = False) -> ORJSONResponse:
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
            return ORJSONResponse(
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

    @router.get("/search/{indexer_id}", dependencies=[Depends(require_api_auth)])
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
        return StreamingResponse(
            single_indexer_event_generator(
                validated_indexer_id,
                validated_query,
                categories=validated_categories,
                force=force,
            ),
            media_type=STREAM_MEDIA_TYPE,
        )

    @router.post("/search/multiple", dependencies=[Depends(require_api_auth)])
    async def search_multiple_indexers(
        query: str,
        request: MultipleIndexerSearchRequest,
        categories: list[str] | None = Query(default=None),
        force: bool = False,
        include_mirrors: bool = False,
    ) -> StreamingResponse:
        """Search multiple specific indexers."""
        unique_indexer_ids = _validate_and_deduplicate_indexer_ids(request.indexer_ids)
        validated_query = _validate_query(query)
        validated_categories = _validate_categories(categories)
        return StreamingResponse(
            multiple_indexers_event_generator(
                unique_indexer_ids,
                validated_query,
                categories=validated_categories,
                force=force,
                include_mirrors=include_mirrors,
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
