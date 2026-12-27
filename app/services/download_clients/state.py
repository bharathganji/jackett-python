import asyncio
import math
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field


class DownloadClientConfigError(ValueError):
    """Raised when no download client or an unknown client is requested."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class DownloadItemValidationError(ValueError):
    """Raised when a batch download item or request parameter fails validation."""


class DownloadClientUpstreamError(RuntimeError):
    """Raised when a download client request fails or returns an invalid response."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class DownloadTorrentTrackerItem(BaseModel):
    url: str
    tier: int | None = None
    status: str
    message: str | None = None
    num_seeds: int | None = None
    num_leeches: int | None = None
    num_peers: int | None = None
    num_downloaded: int | None = None
    next_announce: int | None = None


class DownloadTorrentDiagnosticsResponse(BaseModel):
    client_id: str
    info_hash: str
    trackers: list[DownloadTorrentTrackerItem] = Field(default_factory=list)
    peers_connected: int | None = None
    peers_sending_to_us: int | None = None
    peers_getting_from_us: int | None = None
    num_seeds: int | None = None
    num_leeches: int | None = None
    seeding_time: int | None = None


ClientType = Literal["qbittorrent", "transmission"]
_ClientSessionKey = tuple[str, str, str]
_TRANSPORT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError)
_TRANSMISSION_LABELS_MIN_RPC = 16


def _validate_ratio_limit(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("ratio_limit must be a number")
    num = float(value)
    if not math.isfinite(num) or num < -2.0:
        raise ValueError("ratio_limit must be >= -2 (-2 for global default, -1 or 0 for unlimited)")
    return num


def _validate_seeding_time_limit(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("seeding_time_limit must be an integer")
    if value < -2:
        raise ValueError("seeding_time_limit must be >= -2 (-2 for global default, -1 or 0 for unlimited)")
    return value


def _validate_speed_limit(value: object, field_name: str) -> object:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    if value < -1:
        raise ValueError(f"{field_name} must be >= -1 (-1 or 0 for unlimited)")
    return value


def _validate_non_negative_unique_indices(value: object) -> object:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("File indices must be a list of non-negative integers")
    seen: set[int] = set()
    for entry in value:
        if isinstance(entry, bool) or not isinstance(entry, int) or entry < 0:
            raise ValueError("File indices must be non-negative integers")
        if entry in seen:
            raise ValueError(f"Duplicate file index: {entry}")
        seen.add(entry)
    return value


_TRANSMISSION_TORRENT_FIELDS = [
    "id",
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
    "uploadRatio",
    "secondsSeeding",
    "peersSendingToUs",
    "peersGettingFromUs",
    "addedDate",
    "error",
    "errorString",
    "seedRatioLimit",
    "seedRatioMode",
    "seedIdleLimit",
    "seedIdleMode",
    "downloadLimit",
    "downloadLimited",
    "uploadLimit",
    "uploadLimited",
]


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
    unwanted_file_indices: tuple[int, ...] | None = None
    sequential_download: bool | None = None
    first_last_piece_prio: bool | None = None
    ratio_limit: float | None = None
    seeding_time_limit: int | None = None
    download_limit: int | None = None
    upload_limit: int | None = None


@dataclass
class _SyncFlight:
    task: asyncio.Task[tuple[list[dict[str, Any]], dict[str, Any], bytes | None]]
    waiters: int = 0


@dataclass
class _LabelsFlight:
    task: asyncio.Task[list[str]]
    waiters: int = 0


_QbSyncFlight = _SyncFlight
_TransmissionSyncFlight = _SyncFlight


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
    sync_updated_at: float = 0.0
    sync_raw_torrents: dict[str, dict[str, Any]] = field(default_factory=dict)
    sync_normalized_torrents: dict[str, dict[str, Any]] = field(default_factory=dict)
    sync_torrent_json_fragments: dict[str, bytes] = field(default_factory=dict)
    sync_server_state: dict[str, Any] = field(default_factory=dict)
    sync_telemetry: dict[str, Any] = field(default_factory=dict)
    sync_cached_client_id: str | None = None
    sync_cached_json: bytes | None = None
    sync_cached_etag: str | None = None
    sync_cached_gzip: bytes | None = None
    sync_cached_gzip_level: int | None = None
    sync_flight: _SyncFlight | None = None
    last_free_space_bytes: int | None = None

    def invalidate_sync_response_cache(self) -> None:
        self.sync_cached_client_id = None
        self.sync_cached_json = None
        self.sync_cached_etag = None
        self.sync_cached_gzip = None
        self.sync_cached_gzip_level = None

    def reset_sync_cache(self) -> None:
        self.sync_rid = 0
        self.sync_initialized = False
        self.sync_updated_at = 0.0
        self.sync_raw_torrents.clear()
        self.sync_normalized_torrents.clear()
        self.sync_torrent_json_fragments.clear()
        self.sync_server_state.clear()
        self.sync_telemetry.clear()
        self.invalidate_sync_response_cache()


@dataclass
class _TransmissionSessionState:
    """Shared Transmission session ID state coordinated across probes and concurrent batch workers."""

    session_id: str | None = None
    rpc_version: int | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    speed_limit_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cached_labels: list[str] = field(default_factory=list)
    labels_cached_until: float = 0.0
    labels_flight: _LabelsFlight | None = None
    sync_generation: int = 0
    sync_initialized: bool = False
    sync_session_id: str | None = None
    sync_last_updated_at: float = 0.0
    sync_last_full_at: float = 0.0
    sync_id_to_hash: dict[int, str] = field(default_factory=dict)
    sync_normalized_torrents: dict[str, dict[str, Any]] = field(default_factory=dict)
    sync_torrent_json_fragments: dict[str, bytes] = field(default_factory=dict)
    sync_label_counts: dict[str, int] = field(default_factory=dict)
    sync_telemetry: dict[str, Any] = field(default_factory=dict)
    sync_cached_client_id: str | None = None
    sync_cached_json: bytes | None = None
    sync_cached_etag: str | None = None
    sync_cached_gzip: bytes | None = None
    sync_cached_gzip_level: int | None = None
    sync_flight: _SyncFlight | None = None
    session_telemetry_alt_speed: bool | None = None
    session_telemetry_free_space: int | None = None
    session_telemetry_cached_until: float = 0.0

    def invalidate_sync_response_cache(self) -> None:
        self.sync_cached_client_id = None
        self.sync_cached_json = None
        self.sync_cached_etag = None
        self.sync_cached_gzip = None
        self.sync_cached_gzip_level = None

    def reset_sync_cache(self) -> None:
        self.sync_generation += 1
        self.sync_initialized = False
        self.sync_session_id = None
        self.sync_last_updated_at = 0.0
        self.sync_last_full_at = 0.0
        self.sync_id_to_hash.clear()
        self.sync_normalized_torrents.clear()
        self.sync_torrent_json_fragments.clear()
        self.sync_label_counts.clear()
        self.sync_telemetry.clear()
        self.invalidate_sync_response_cache()

    def invalidate_session_telemetry(self) -> None:
        self.session_telemetry_cached_until = 0.0
        self.invalidate_sync_response_cache()
