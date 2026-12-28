"""Official Python MCP SDK (MCPServer) read-only server factory for /mcp."""

from typing import Literal

from fastapi import FastAPI
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.applications import Starlette
from starlette.types import Receive, Scope, Send

from app.config import Settings, get_settings
from app.services.mcp_search import (
    McpIndexerListOutput,
    McpInspectOutput,
    McpSearchOutput,
    mcp_inspect_torrent,
    mcp_list_indexers,
    mcp_search_torrents,
)
from app.services.resilience import CircuitBreaker
from app.services.resilience import circuit_breaker as default_circuit_breaker

_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=True,
)


def _resolve_runtime_deps(fastapi_app: FastAPI) -> tuple[Settings, CircuitBreaker]:
    app_state = getattr(fastapi_app.state, "app_state", None)
    if app_state is not None:
        return app_state.settings, app_state.circuit_breaker
    app_settings: Settings | None = getattr(fastapi_app.state, "settings", None)
    app_cb: CircuitBreaker | None = getattr(fastapi_app.state, "circuit_breaker", None)
    return (
        app_settings if app_settings is not None else get_settings(),
        app_cb if app_cb is not None else default_circuit_breaker,
    )


def create_mcp_server(fastapi_app: FastAPI) -> tuple[MCPServer, Starlette]:
    """
    Create the stateless Streamable HTTP MCPServer exposing exactly three read-only tools:
    list_indexers, search_torrents, and inspect_torrent.
    """
    current_settings, _ = _resolve_runtime_deps(fastapi_app)
    mcp = MCPServer(
        name="jackett-python",
        version="2.1.0",
        instructions=(
            "Read-only Jackett torrent indexer search server. "
            "Use list_indexers to discover indexers and categories, search_torrents to search, "
            "and inspect_torrent with a magnet_uri or opaque inspect_token to inspect file trees."
        ),
    )

    @mcp.tool(
        name="list_indexers",
        description=(
            "List configured Jackett indexers with their categories, subcategories, tags, "
            "Torznab search capabilities, and live circuit breaker health."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    async def list_indexers() -> McpIndexerListOutput:
        settings, active_cb = _resolve_runtime_deps(fastapi_app)
        return await mcp_list_indexers(settings=settings, circuit_breaker=active_cb)

    @mcp.tool(
        name="search_torrents",
        description=(
            "Search configured Jackett torrent indexers by query, optional indexer IDs, "
            "Torznab categories, or structured media filters (IMDb/TMDb/TVDB, season/episode, year, "
            "music artist/album/track/label/genre, and book author/title/publisher). "
            "Returns bounded, deduplicated, secret-scrubbed results sorted by seeders."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    async def search_torrents(
        query: str = Field(
            default="",
            description="Free-text search query (optional if categories, media IDs, or music/book filters are set)",
        ),
        indexer_ids: list[str] | None = Field(default=None, description="Optional list of specific indexer IDs"),
        categories: list[str] | None = Field(default=None, description="Optional Torznab numeric category IDs"),
        search_type: Literal["search", "movie", "tvsearch", "music", "book"] | None = Field(
            default=None, description="Optional Torznab search mode: search, movie, tvsearch, music, or book"
        ),
        imdb_id: str | None = Field(default=None, description="Optional IMDb ID (e.g. tt0468569)"),
        tmdb_id: str | None = Field(default=None, description="Optional positive integer TMDb ID"),
        tvdb_id: str | None = Field(default=None, description="Optional positive integer TVDB ID"),
        season: int | None = Field(default=None, ge=0, description="Optional TV season number"),
        episode: int | None = Field(default=None, ge=0, description="Optional TV episode number"),
        year: int | None = Field(default=None, ge=1870, le=2100, description="Optional release year"),
        artist: str | None = Field(default=None, description="Optional music artist filter"),
        album: str | None = Field(default=None, description="Optional music album filter"),
        track: str | None = Field(default=None, description="Optional music track filter"),
        label: str | None = Field(default=None, description="Optional music record label filter"),
        genre: str | None = Field(default=None, description="Optional genre filter"),
        author: str | None = Field(default=None, description="Optional book author filter"),
        title: str | None = Field(default=None, description="Optional book title filter"),
        publisher: str | None = Field(default=None, description="Optional book publisher filter"),
        include_mirrors: bool = Field(default=False, description="Include duplicate InfoHash mirrors across indexers"),
        limit: int | None = Field(
            default=None,
            ge=1,
            le=current_settings.MCP_SEARCH_MAX_LIMIT,
            description=(
                f"Maximum number of results to return "
                f"(default {current_settings.MCP_SEARCH_DEFAULT_LIMIT}, max {current_settings.MCP_SEARCH_MAX_LIMIT})"
            ),
        ),
    ) -> McpSearchOutput:
        settings, active_cb = _resolve_runtime_deps(fastapi_app)
        return await mcp_search_torrents(
            query=query,
            indexer_ids=indexer_ids,
            categories=categories,
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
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
            include_mirrors=include_mirrors,
            limit=limit,
            settings=settings,
            circuit_breaker=active_cb,
        )

    @mcp.tool(
        name="inspect_torrent",
        description=(
            "Inspect torrent metadata and file tree safely using either a magnet: URI or "
            "a short-lived opaque inspect_token returned by search_torrents. Raw HTTP(S) URLs are rejected."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    async def inspect_torrent(
        magnet_uri: str | None = Field(default=None, description="A magnet: URI to inspect"),
        inspect_token: str | None = Field(
            default=None,
            description="An opaque inspect_token returned by search_torrents",
        ),
    ) -> McpInspectOutput:
        settings, _ = _resolve_runtime_deps(fastapi_app)
        return await mcp_inspect_torrent(
            magnet_uri=magnet_uri,
            inspect_token=inspect_token,
            settings=settings,
        )

    # Host/Origin DNS-rebinding protection and body-size caps are enforced by our dedicated
    # pure ASGI middlewares (McpHostOriginMiddleware and McpAbuseProtectionMiddleware).
    mcp_asgi_app = mcp.streamable_http_app(
        streamable_http_path="/",
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    return mcp, mcp_asgi_app


class McpMountProxy:
    """Thin ASGI proxy delegating /mcp traffic to the active lifespan's MCP Starlette app."""

    def __init__(self, fastapi_app: FastAPI) -> None:
        self._fastapi_app = fastapi_app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        active_app: Starlette = self._fastapi_app.state.mcp_asgi_app
        await active_app(scope, receive, send)
