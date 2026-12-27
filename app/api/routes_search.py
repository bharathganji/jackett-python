from typing import Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from app.api.security import (
    MultipleIndexerSearchRequest,
    _validate_indexer_id,
    get_request_settings,
    require_api_auth,
    validate_and_deduplicate_indexer_ids,
    validate_categories,
    validate_query,
    validate_structured_search_params,
)
from app.api.streaming import (
    create_sse_response,
    event_generator,
    multiple_indexers_event_generator,
    single_indexer_event_generator,
)
from app.config import Settings
from app.services.resilience import CircuitBreaker, circuit_breaker


def _resolve_circuit_breaker(request: Request) -> CircuitBreaker:
    app_state = getattr(request.app.state, "app_state", None)
    cb: CircuitBreaker | None = getattr(app_state, "circuit_breaker", None)
    return cb if cb is not None else circuit_breaker


def build_search_router() -> APIRouter:
    """Create the sub-router for SSE search endpoints."""
    router = APIRouter()

    @router.get("/search", dependencies=[Depends(require_api_auth)])
    async def search(
        http_request: Request,
        query: str = "",
        categories: list[str] | None = Query(default=None),
        mode: Literal["search", "browse"] | None = None,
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
        artist: str | None = None,
        album: str | None = None,
        track: str | None = None,
        label: str | None = None,
        genre: str | None = None,
        author: str | None = None,
        title: str | None = None,
        publisher: str | None = None,
        settings: Settings = Depends(get_request_settings),
    ) -> StreamingResponse:
        structured = validate_structured_search_params(
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
            ep=ep,
            episode=episode,
            year=year,
            artist=artist,
            album=album,
            track=track,
            label=label,
            genre=genre,
            author=author,
            title=title,
            publisher=publisher,
        )
        validated_categories = validate_categories(categories)
        validated_query = validate_query(
            query,
            max_length=settings.MAX_QUERY_LENGTH,
            allow_empty=structured.allows_empty_query or bool(validated_categories) or mode == "browse",
        )
        return create_sse_response(
            event_generator(
                validated_query,
                categories=validated_categories,
                force=force,
                include_mirrors=include_mirrors,
                structured=structured if structured.is_structured else None,
                settings=settings,
                circuit_breaker=_resolve_circuit_breaker(http_request),
            )
        )

    @router.get("/search/{indexer_id}", dependencies=[Depends(require_api_auth)])
    async def search_single_indexer(
        indexer_id: str,
        http_request: Request,
        query: str = "",
        categories: list[str] | None = Query(default=None),
        mode: Literal["search", "browse"] | None = None,
        force: bool = False,
        search_type: str | None = None,
        imdb_id: str | None = None,
        tmdb_id: str | None = None,
        tvdb_id: str | None = None,
        season: str | None = None,
        ep: str | None = None,
        episode: str | None = None,
        year: str | None = None,
        artist: str | None = None,
        album: str | None = None,
        track: str | None = None,
        label: str | None = None,
        genre: str | None = None,
        author: str | None = None,
        title: str | None = None,
        publisher: str | None = None,
        settings: Settings = Depends(get_request_settings),
    ) -> StreamingResponse:
        """Search a specific indexer."""
        validated_indexer_id = _validate_indexer_id(indexer_id)
        structured = validate_structured_search_params(
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
            ep=ep,
            episode=episode,
            year=year,
            artist=artist,
            album=album,
            track=track,
            label=label,
            genre=genre,
            author=author,
            title=title,
            publisher=publisher,
        )
        validated_categories = validate_categories(categories)
        validated_query = validate_query(
            query,
            max_length=settings.MAX_QUERY_LENGTH,
            allow_empty=structured.allows_empty_query or bool(validated_categories) or mode == "browse",
        )
        return create_sse_response(
            single_indexer_event_generator(
                validated_indexer_id,
                validated_query,
                categories=validated_categories,
                force=force,
                structured=structured if structured.is_structured else None,
                settings=settings,
                circuit_breaker=_resolve_circuit_breaker(http_request),
            )
        )

    @router.post("/search/multiple", dependencies=[Depends(require_api_auth)])
    async def search_multiple_indexers(
        request: MultipleIndexerSearchRequest,
        http_request: Request,
        query: str = "",
        categories: list[str] | None = Query(default=None),
        mode: Literal["search", "browse"] | None = None,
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
        artist: str | None = None,
        album: str | None = None,
        track: str | None = None,
        label: str | None = None,
        genre: str | None = None,
        author: str | None = None,
        title: str | None = None,
        publisher: str | None = None,
        settings: Settings = Depends(get_request_settings),
    ) -> StreamingResponse:
        """Search multiple specific indexers."""
        unique_indexer_ids = validate_and_deduplicate_indexer_ids(
            request.indexer_ids,
            max_ids=settings.MAX_INDEXER_IDS,
        )
        structured = validate_structured_search_params(
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
            ep=ep,
            episode=episode,
            year=year,
            artist=artist,
            album=album,
            track=track,
            label=label,
            genre=genre,
            author=author,
            title=title,
            publisher=publisher,
        )
        validated_categories = validate_categories(categories)
        validated_query = validate_query(
            query,
            max_length=settings.MAX_QUERY_LENGTH,
            allow_empty=structured.allows_empty_query or bool(validated_categories) or mode == "browse",
        )
        return create_sse_response(
            multiple_indexers_event_generator(
                unique_indexer_ids,
                validated_query,
                categories=validated_categories,
                force=force,
                include_mirrors=include_mirrors,
                structured=structured if structured.is_structured else None,
                settings=settings,
                circuit_breaker=_resolve_circuit_breaker(http_request),
            )
        )

    return router
