"""Pydantic schemas and shared error formatting for MCP search, indexer listing, and torrent inspection."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.api.indexers import format_single_line_text
from app.api.routes import IndexerStatusItem
from app.config import Settings
from app.services.http_client import sanitize_error_text


class McpIndexerListOutput(BaseModel):
    """Structured read-only response for the list_indexers MCP tool."""

    model_config = ConfigDict(extra="forbid")

    indexers: list[IndexerStatusItem]
    total: int = Field(ge=0)


class McpSearchResultItem(BaseModel):
    """Public, secret-scrubbed torrent search result returned by search_torrents."""

    model_config = ConfigDict(extra="forbid")

    Title: str | None = None
    Size: int | None = None
    Seeders: int | None = None
    Leechers: int | None = None
    InfoHash: str | None = None
    IndexerId: str | None = None
    Year: int | None = None
    PublishDate: str | None = None
    Category: list[int] | None = None
    CategoryDesc: str | None = None
    Grabs: int | None = None
    DownloadVolumeFactor: float | None = None
    UploadVolumeFactor: float | None = None
    Imdb: str | None = None
    TMDb: int | None = None
    TVDBId: int | None = None
    Files: int | None = None
    MinimumRatio: float | None = None
    MinimumSeedTime: int | None = None
    TrackerType: str | None = None
    Link: str | None = None
    MagnetUri: str | None = None
    Details: str | None = None
    Poster: str | None = None
    Comments: str | None = None
    Genres: list[str] | None = None
    Tags: list[str] | None = None
    Description: str | None = None
    inspect_token: str | None = None


class McpSearchOutput(BaseModel):
    """Structured response for the search_torrents MCP tool."""

    model_config = ConfigDict(extra="forbid")

    results: list[McpSearchResultItem]
    total_returned: int = Field(ge=0)
    total_found: int = Field(ge=0)
    truncated: bool = False
    cached: bool = False
    completed_indexers: list[str]
    failed_indexers: list[str]
    indexer_errors: dict[str, str] = Field(default_factory=dict)


class McpInspectFileItem(BaseModel):
    """Single file entry inside an inspected torrent."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    path: str
    size: int = Field(ge=0)


class McpInspectExtensionItem(BaseModel):
    """Aggregated extension statistics inside an inspected torrent."""

    model_config = ConfigDict(extra="forbid")

    extension: str
    count: int = Field(ge=0)
    size: int = Field(ge=0)


class McpInspectOutput(BaseModel):
    """Structured response for the inspect_torrent MCP tool."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["torrent", "magnet"]
    name: str | None = None
    total_size: int = Field(ge=0)
    total_files: int = Field(ge=0)
    truncated: bool = False
    extensions_truncated: bool = False
    cached: bool = False
    files: list[McpInspectFileItem]
    extensions: list[McpInspectExtensionItem]
    suspicious_files: list[str]
    is_private: bool = False
    comment: str | None = None
    creation_date: int | None = None
    piece_length: int | None = None
    piece_count: int | None = None
    trackers: list[str]
    info_hash: str | None = None


def _safe_error(message: str, settings: Settings) -> str:
    return (
        sanitize_error_text(
            format_single_line_text(message, settings=settings),
            api_key=settings.API_KEY,
            base_url=settings.JACKETT_API_URL.rstrip("/"),
            settings=settings,
        )
        or "Request failed"
    )
