from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.services.download_clients.state import (
    _TRANSMISSION_LABELS_MIN_RPC,
    _TRANSMISSION_TORRENT_FIELDS,
    _TRANSPORT_ERRORS,
    ClientType,
    DownloadClientConfigError,
    DownloadClientUpstreamError,
    DownloadItemValidationError,
    DownloadTorrentDiagnosticsResponse,
    DownloadTorrentTrackerItem,
    _ClientSessionKey,
    _ConfiguredClient,
    _LabelsFlight,
    _QbSessionState,
    _QbSyncFlight,
    _SyncFlight,
    _TransmissionSessionState,
    _TransmissionSyncFlight,
    _validate_non_negative_unique_indices,
    _validate_ratio_limit,
    _validate_seeding_time_limit,
    _validate_speed_limit,
    _ValidatedItem,
)

ItemStatus = Literal["queued", "duplicate", "failed"]
TorrentAction = Literal[
    "pause",
    "resume",
    "recheck",
    "remove",
    "reannounce",
    "top_prio",
    "toggle_sequential",
    "toggle_first_last_prio",
]
TorrentFilePriority = Literal[0, 1, 6, 7]

__all__ = [
    "_ClientSessionKey",
    "_ConfiguredClient",
    "_LabelsFlight",
    "_QbSessionState",
    "_QbSyncFlight",
    "_SyncFlight",
    "_TRANSMISSION_LABELS_MIN_RPC",
    "_TRANSMISSION_TORRENT_FIELDS",
    "_TRANSPORT_ERRORS",
    "_TransmissionSessionState",
    "_TransmissionSyncFlight",
    "_ValidatedItem",
    "ClientType",
    "DownloadClientConfigError",
    "DownloadClientInfo",
    "DownloadClientsResponse",
    "DownloadClientUpstreamError",
    "DownloadItemRequest",
    "DownloadItemResult",
    "DownloadItemValidationError",
    "DownloadSendRequest",
    "DownloadSendResponse",
    "DownloadSpeedLimitRequest",
    "DownloadSpeedLimitResponse",
    "DownloadTorrentActionRequest",
    "DownloadTorrentActionResponse",
    "DownloadTorrentDiagnosticsResponse",
    "DownloadTorrentFileItem",
    "DownloadTorrentFilesResponse",
    "DownloadTorrentFilesUpdateRequest",
    "DownloadTorrentFilesUpdateResponse",
    "DownloadTorrentItem",
    "DownloadTorrentMetadataRequest",
    "DownloadTorrentMetadataResponse",
    "DownloadTorrentsResponse",
    "DownloadTorrentTrackerItem",
    "ItemStatus",
    "TorrentAction",
    "TorrentFilePriority",
]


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
    free_space_bytes: int | None = None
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
    unwanted_file_indices: list[int] | None = None
    sequential_download: bool | None = None
    first_last_piece_prio: bool | None = None
    ratio_limit: float | None = None
    seeding_time_limit: int | None = None
    download_limit: int | None = None
    upload_limit: int | None = None

    @field_validator("unwanted_file_indices", mode="before")
    @classmethod
    def _check_unwanted_file_indices(cls, value: object) -> object:
        return _validate_non_negative_unique_indices(value)

    @field_validator("ratio_limit", mode="before")
    @classmethod
    def _check_ratio_limit(cls, value: object) -> object:
        return _validate_ratio_limit(value)

    @field_validator("seeding_time_limit", mode="before")
    @classmethod
    def _check_seeding_time_limit(cls, value: object) -> object:
        return _validate_seeding_time_limit(value)

    @field_validator("download_limit", mode="before")
    @classmethod
    def _check_download_limit(cls, value: object) -> object:
        return _validate_speed_limit(value, "download_limit")

    @field_validator("upload_limit", mode="before")
    @classmethod
    def _check_upload_limit(cls, value: object) -> object:
        return _validate_speed_limit(value, "upload_limit")


class DownloadSendRequest(BaseModel):
    client_id: str | None = None
    category: str | None = None
    tags: list[str] | None = None
    paused: bool | None = None
    save_path: str | None = None
    sequential_download: bool | None = None
    first_last_piece_prio: bool | None = None
    ratio_limit: float | None = None
    seeding_time_limit: int | None = None
    download_limit: int | None = None
    upload_limit: int | None = None
    items: list[DownloadItemRequest] = Field(..., min_length=1, max_length=50)

    @field_validator("ratio_limit", mode="before")
    @classmethod
    def _check_ratio_limit(cls, value: object) -> object:
        return _validate_ratio_limit(value)

    @field_validator("seeding_time_limit", mode="before")
    @classmethod
    def _check_seeding_time_limit(cls, value: object) -> object:
        return _validate_seeding_time_limit(value)

    @field_validator("download_limit", mode="before")
    @classmethod
    def _check_download_limit(cls, value: object) -> object:
        return _validate_speed_limit(value, "download_limit")

    @field_validator("upload_limit", mode="before")
    @classmethod
    def _check_upload_limit(cls, value: object) -> object:
        return _validate_speed_limit(value, "upload_limit")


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
    sequential_download: bool | None = None
    first_last_piece_prio: bool | None = None
    ratio_limit: float | None = None
    seeding_time_limit: int | None = None
    download_limit: int | None = None
    upload_limit: int | None = None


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


class DownloadTorrentFileItem(BaseModel):
    index: int
    path: str
    size: int
    progress: float
    priority: int


class DownloadTorrentFilesResponse(BaseModel):
    client_id: str
    info_hash: str
    files: list[DownloadTorrentFileItem]


class DownloadTorrentFilesUpdateRequest(BaseModel):
    client_id: str | None = None
    hash: str
    file_indices: list[int] = Field(..., min_length=1, max_length=10000)
    priority: TorrentFilePriority

    @field_validator("file_indices", mode="before")
    @classmethod
    def _check_file_indices(cls, value: object) -> object:
        return _validate_non_negative_unique_indices(value)


class DownloadTorrentFilesUpdateResponse(BaseModel):
    client_id: str
    info_hash: str
    file_indices: list[int]
    priority: TorrentFilePriority
    success: bool = True


class DownloadTorrentMetadataRequest(BaseModel):
    client_id: str | None = None
    hashes: list[str] = Field(..., min_length=1, max_length=100)
    category: str | None = None
    add_tags: list[str] | None = None
    remove_tags: list[str] | None = None
    save_path: str | None = None
    ratio_limit: float | None = None
    seeding_time_limit: int | None = None
    download_limit: int | None = None
    upload_limit: int | None = None

    @field_validator("ratio_limit", mode="before")
    @classmethod
    def _check_ratio_limit(cls, value: object) -> object:
        return _validate_ratio_limit(value)

    @field_validator("seeding_time_limit", mode="before")
    @classmethod
    def _check_seeding_time_limit(cls, value: object) -> object:
        return _validate_seeding_time_limit(value)

    @field_validator("download_limit", mode="before")
    @classmethod
    def _check_download_limit(cls, value: object) -> object:
        return _validate_speed_limit(value, "download_limit")

    @field_validator("upload_limit", mode="before")
    @classmethod
    def _check_upload_limit(cls, value: object) -> object:
        return _validate_speed_limit(value, "upload_limit")


class DownloadTorrentMetadataResponse(BaseModel):
    client_id: str
    hashes: list[str]
    success: bool = True
