import asyncio
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

ClientType = Literal["qbittorrent", "transmission"]
ItemStatus = Literal["queued", "duplicate", "failed"]
TorrentAction = Literal["pause", "resume", "recheck", "remove"]
_ClientSessionKey = tuple[str, str, str]
_TRANSPORT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError)
_TRANSMISSION_LABELS_MIN_RPC = 16
_TRANSMISSION_TORRENT_FIELDS = [
    "hashString",
    "name",
    "status",
    "percentDone",
    "totalSize",
    "rateDownload",
    "rateUpload",
    "eta",
    "labels",
    "downloadDir",
    "error",
    "uploadRatio",
    "secondsSeeding",
    "peersSendingToUs",
    "peersGettingFromUs",
    "addedDate",
    "errorString",
]


class DownloadClientConfigError(ValueError):
    """Raised when no download client or an unknown client is requested."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class DownloadItemValidationError(ValueError):
    """Raised when a batch download item or request parameter fails validation."""


class DownloadClientUpstreamError(RuntimeError):
    """Raised when a configured download client is unreachable or returns an error."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class DownloadClientInfo(BaseModel):
    id: str
    type: ClientType
    name: str
    configured: bool = True
    reachable: bool
    categories: list[str]
    category_save_paths: dict[str, str] = Field(default_factory=dict)
    available_tags: list[str] = Field(default_factory=list)
    default_save_path: str | None = None
    default_category: str | None = None
    default_tags: list[str]
    default_paused: bool
    supports_categories: bool
    supports_tags: bool
    supports_paused: bool
    supports_save_path: bool = False


class DownloadClientsResponse(BaseModel):
    clients: list[DownloadClientInfo]
    default_client_id: str | None = None


class DownloadItemRequest(BaseModel):
    id: str | None = None
    title: str | None = None
    info_hash: str | None = None
    magnet_uri: str | None = None
    download_url: str | None = None
    category: str | None = None
    tags: list[str] | None = None
    paused: bool | None = None
    save_path: str | None = None


class DownloadSendRequest(BaseModel):
    client_id: str | None = None
    category: str | None = None
    tags: list[str] | None = None
    paused: bool | None = None
    save_path: str | None = None
    items: list[DownloadItemRequest] = Field(..., min_length=1, max_length=50)


class DownloadItemResult(BaseModel):
    index: int
    id: str | None = None
    title: str | None = None
    status: ItemStatus
    error: str | None = None


class DownloadSendResponse(BaseModel):
    client_id: str
    queued: int
    duplicates: int = 0
    failed: int
    results: list[DownloadItemResult]


class DownloadTorrentItem(BaseModel):
    info_hash: str
    name: str
    state: str
    raw_state: str | None = None
    progress: float
    size: int
    download_speed: int
    upload_speed: int
    eta: int | None = None
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    save_path: str | None = None
    ratio: float | None = None
    seeding_time: int | None = None
    num_seeds: int | None = None
    num_leechs: int | None = None
    added_on: int | None = None
    error_message: str | None = None


class DownloadTorrentsResponse(BaseModel):
    client_id: str
    torrents: list[DownloadTorrentItem]
    free_space_bytes: int | None = None
    download_speed: int | None = None
    upload_speed: int | None = None
    alt_speed_enabled: bool | None = None


class DownloadSpeedLimitRequest(BaseModel):
    client_id: str | None = None
    alt_speed_enabled: bool | None = None


class DownloadSpeedLimitResponse(BaseModel):
    client_id: str
    alt_speed_enabled: bool


class DownloadTorrentActionRequest(BaseModel):
    client_id: str | None = None
    hashes: list[str] = Field(..., min_length=1, max_length=100)
    action: TorrentAction
    delete_files: bool = False


class DownloadTorrentActionResponse(BaseModel):
    client_id: str
    action: TorrentAction
    hashes: list[str]
    success: bool = True


@dataclass(frozen=True)
class _ConfiguredClient:
    id: str
    type: ClientType
    name: str
    url: str
    username: str
    password: str
    default_category: str | None
    default_tags: tuple[str, ...]
    default_paused: bool
    supports_categories: bool
    supports_tags: bool
    supports_paused: bool
    supports_save_path: bool = False


@dataclass(frozen=True)
class _ValidatedItem:
    index: int
    id: str | None
    title: str | None
    info_hash: str | None
    magnet_uri: str | None
    download_url: str | None
    category: str | None = None
    tags: tuple[str, ...] | None = None
    paused: bool | None = None
    save_path: str | None = None


@dataclass
class _QbSyncFlight:
    task: asyncio.Task[tuple[list[dict[str, Any]], dict[str, Any], bytes | None]]
    waiters: int = 0


@dataclass
class _QbSessionState:
    authenticated: bool = False
    generation: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    speed_limit_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    use_v5_action_endpoints: bool = False
    sync_rid: int = 0
    sync_auth_generation: int = 0
    sync_initialized: bool = False
    sync_raw_torrents: dict[str, dict[str, Any]] = field(default_factory=dict)
    sync_normalized_torrents: dict[str, dict[str, Any]] = field(default_factory=dict)
    sync_server_state: dict[str, Any] = field(default_factory=dict)
    sync_telemetry: dict[str, Any] = field(default_factory=dict)
    sync_cached_client_id: str | None = None
    sync_cached_json: bytes | None = None
    sync_flight: _QbSyncFlight | None = None

    def reset_sync_cache(self) -> None:
        self.sync_rid = 0
        self.sync_initialized = False
        self.sync_raw_torrents.clear()
        self.sync_normalized_torrents.clear()
        self.sync_server_state.clear()
        self.sync_telemetry.clear()
        self.sync_cached_client_id = None
        self.sync_cached_json = None


@dataclass
class _TransmissionSessionState:
    """Shared Transmission session ID state coordinated across probes and concurrent batch workers."""

    session_id: str | None = None
    rpc_version: int | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    speed_limit_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cached_labels: list[str] = field(default_factory=list)
    labels_cached_until: float = 0.0
