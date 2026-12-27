import logging
from typing import Any

from app.config import Settings, get_settings
from app.services.download_clients.config import (
    _resolve_target_client,
    get_configured_clients,
    resolve_default_client_id,
)
from app.services.download_clients.http import _translate_download_client_errors
from app.services.download_clients.mutations import _validate_action_hashes as _validate_action_hashes
from app.services.download_clients.probe_cache import _probe_download_clients_cached
from app.services.download_clients.qbittorrent import (
    _list_qb_torrents_json,
    _list_qb_torrents_payload,
    _list_qb_torrents_with_telemetry,
    _probe_qbittorrent,
    _qb_perform_action,
    _qb_set_speed_limit,
    _send_batch_qbittorrent,
)
from app.services.download_clients.schemas import (
    DownloadClientsResponse,
    DownloadItemRequest,
    DownloadItemValidationError,
    DownloadSendRequest,
    DownloadSendResponse,
    DownloadSpeedLimitRequest,
    DownloadSpeedLimitResponse,
    DownloadTorrentActionRequest,
    DownloadTorrentActionResponse,
    _ValidatedItem,
)
from app.services.download_clients.state import _validate_non_negative_unique_indices
from app.services.download_clients.sync_common import CachedTorrentsPayload
from app.services.download_clients.transmission import (
    _list_transmission_torrents_json,
    _list_transmission_torrents_payload,
    _list_transmission_torrents_with_telemetry,
    _probe_transmission,
    _send_batch_transmission,
    _transmission_perform_action,
    _transmission_set_speed_limit,
)
from app.services.download_helpers import extract_magnet_infohash, validate_save_path
from app.services.torrent_proxy import TorrentUrlValidationError, validate_jackett_torrent_url
from app.services.utils import sanitize_magnet_uri, validate_infohash

logger = logging.getLogger(__name__)


async def list_download_clients(settings: Settings | None = None) -> DownloadClientsResponse:
    """Return configured download clients with live reachability and categories."""
    current = settings or get_settings()
    configured = get_configured_clients(current)
    if not configured:
        return DownloadClientsResponse(clients=[], default_client_id=None)

    default_client_id = resolve_default_client_id(configured, current)
    return await _probe_download_clients_cached(
        configured,
        default_client_id,
        probe_client=lambda cfg, t: (
            _probe_qbittorrent(cfg, t) if cfg.type == "qbittorrent" else _probe_transmission(cfg, t)
        ),
        timeout=current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS,
        ttl=current.DOWNLOAD_CLIENTS_CACHE_TTL_SECONDS,
    )


def _resolve_item_save_path(
    raw_item_save_path: str | None,
    default_save_path: str | None,
    allowed_save_paths: str,
    index: int,
) -> str | None:
    if raw_item_save_path is None:
        return default_save_path
    try:
        validated = validate_save_path(raw_item_save_path, allowed_save_paths)
    except ValueError as exc:
        raise DownloadItemValidationError(f"Item {index}: {exc}") from exc
    return validated if validated is not None else default_save_path


def _validate_send_items(
    items: list[DownloadItemRequest],
    jackett_api_url: str,
    *,
    allowed_save_paths: str = "",
    default_category: str | None = None,
    default_tags: list[str] | None = None,
    default_paused: bool | None = None,
    default_save_path: str | None = None,
    default_sequential_download: bool | None = None,
    default_first_last_piece_prio: bool | None = None,
    default_ratio_limit: float | None = None,
    default_seeding_time_limit: int | None = None,
    default_download_limit: int | None = None,
    default_upload_limit: int | None = None,
) -> list[_ValidatedItem]:
    """Validate every item upfront so invalid magnet URIs, SSRF URLs, or save_paths return HTTP 400."""
    validated: list[_ValidatedItem] = []
    for index, item in enumerate(items):
        magnet_uri: str | None = None
        if item.magnet_uri is not None and item.magnet_uri.strip() != "":
            magnet_uri = sanitize_magnet_uri(item.magnet_uri)
            if magnet_uri is None:
                raise DownloadItemValidationError(f"Item {index}: invalid magnet_uri")

        download_url: str | None = None
        if item.download_url is not None and item.download_url.strip() != "":
            try:
                download_url = validate_jackett_torrent_url(item.download_url, jackett_api_url)
            except TorrentUrlValidationError as exc:
                raise DownloadItemValidationError(f"Item {index}: {exc}") from exc

        if magnet_uri is None and download_url is None:
            raise DownloadItemValidationError(f"Item {index}: magnet_uri or download_url is required")

        resolved_save_path = _resolve_item_save_path(
            item.save_path,
            default_save_path,
            allowed_save_paths,
            index,
        )
        resolved_category = item.category if item.category is not None else default_category
        resolved_tags = (
            tuple(item.tags) if item.tags is not None else (tuple(default_tags) if default_tags is not None else None)
        )
        resolved_paused = item.paused if item.paused is not None else default_paused

        explicit_hash = validate_infohash(item.info_hash) if item.info_hash else None
        resolved_hash = explicit_hash or extract_magnet_infohash(magnet_uri)
        unwanted_indices = _validate_item_unwanted_indices(item.unwanted_file_indices, index)

        validated.append(
            _ValidatedItem(
                index=index,
                id=item.id,
                title=item.title,
                info_hash=resolved_hash,
                magnet_uri=magnet_uri,
                download_url=download_url,
                category=resolved_category,
                tags=resolved_tags,
                paused=resolved_paused,
                save_path=resolved_save_path,
                unwanted_file_indices=unwanted_indices,
                sequential_download=(
                    item.sequential_download if item.sequential_download is not None else default_sequential_download
                ),
                first_last_piece_prio=(
                    item.first_last_piece_prio
                    if item.first_last_piece_prio is not None
                    else default_first_last_piece_prio
                ),
                ratio_limit=item.ratio_limit if item.ratio_limit is not None else default_ratio_limit,
                seeding_time_limit=(
                    item.seeding_time_limit if item.seeding_time_limit is not None else default_seeding_time_limit
                ),
                download_limit=item.download_limit if item.download_limit is not None else default_download_limit,
                upload_limit=item.upload_limit if item.upload_limit is not None else default_upload_limit,
            )
        )
    return validated


def _validate_item_unwanted_indices(raw_indices: list[int] | None, item_index: int) -> tuple[int, ...] | None:
    if not raw_indices:
        return None
    try:
        validated = _validate_non_negative_unique_indices(raw_indices)
    except ValueError as exc:
        raise DownloadItemValidationError(f"Item {item_index}: {exc}") from exc
    return tuple(validated) if isinstance(validated, list) else None


async def send_to_download_client(
    request: DownloadSendRequest,
    settings: Settings | None = None,
) -> DownloadSendResponse:
    """Validate and submit a batch of torrent items to the target download client."""
    current = settings or get_settings()
    target = _resolve_target_client(request.client_id, current)

    try:
        validated_save_path = validate_save_path(request.save_path, current.DOWNLOAD_ALLOWED_SAVE_PATHS)
    except ValueError as exc:
        raise DownloadItemValidationError(str(exc)) from exc

    effective_category = request.category if request.category is not None else target.default_category
    effective_tags = request.tags if request.tags is not None else list(target.default_tags)
    effective_paused = request.paused if request.paused is not None else target.default_paused

    validated_items = _validate_send_items(
        request.items,
        current.JACKETT_API_URL,
        allowed_save_paths=current.DOWNLOAD_ALLOWED_SAVE_PATHS,
        default_category=effective_category if target.supports_categories else None,
        default_tags=effective_tags,
        default_paused=effective_paused,
        default_save_path=validated_save_path,
        default_sequential_download=request.sequential_download,
        default_first_last_piece_prio=request.first_last_piece_prio,
        default_ratio_limit=request.ratio_limit,
        default_seeding_time_limit=request.seeding_time_limit,
        default_download_limit=request.download_limit,
        default_upload_limit=request.upload_limit,
    )

    if target.type == "qbittorrent":
        results = await _send_batch_qbittorrent(
            target,
            validated_items,
            effective_category,
            effective_tags,
            effective_paused,
            validated_save_path,
            current,
        )
    else:
        results = await _send_batch_transmission(
            target,
            validated_items,
            effective_tags,
            effective_paused,
            validated_save_path,
            current,
        )

    queued = sum(1 for r in results if r.status == "queued")
    duplicates = sum(1 for r in results if r.status == "duplicate")
    failed = sum(1 for r in results if r.status == "failed")
    return DownloadSendResponse(
        client_id=target.id,
        queued=queued,
        duplicates=duplicates,
        failed=failed,
        results=results,
    )


async def list_download_torrents(
    client_id: str | None = None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """List normalized active torrents and best-effort transfer telemetry from the selected download client."""
    current = settings or get_settings()
    target = _resolve_target_client(client_id, current)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS

    async with _translate_download_client_errors(target.name, "Failed to list torrents from", log=logger):
        if target.type == "qbittorrent":
            torrents, telemetry = await _list_qb_torrents_with_telemetry(target, timeout)
        else:
            torrents, telemetry = await _list_transmission_torrents_with_telemetry(target, timeout)
        return {"client_id": target.id, "torrents": torrents, **telemetry}


async def list_download_torrents_json(
    client_id: str | None = None,
    *,
    settings: Settings | None = None,
) -> bytes:
    """List normalized active torrents as UTF-8 JSON bytes, reusing cached sync bytes when unchanged."""
    current = settings or get_settings()
    target = _resolve_target_client(client_id, current)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS

    async with _translate_download_client_errors(target.name, "Failed to list torrents from", log=logger):
        if target.type == "qbittorrent":
            return await _list_qb_torrents_json(target, timeout)
        return await _list_transmission_torrents_json(target, timeout)


async def list_download_torrents_payload(
    client_id: str | None = None,
    *,
    if_none_match: str | None = None,
    accept_gzip: bool = False,
    settings: Settings | None = None,
) -> CachedTorrentsPayload:
    """List normalized active torrents with strong ETag and optional cached gzip bytes."""
    current = settings or get_settings()
    target = _resolve_target_client(client_id, current)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS
    payload_kwargs: dict[str, Any] = {
        "if_none_match": if_none_match,
        "accept_gzip": accept_gzip,
        "gzip_enabled": current.GZIP_ENABLED,
        "gzip_min_bytes": current.GZIP_MIN_BYTES,
        "gzip_compress_level": current.GZIP_COMPRESS_LEVEL,
    }

    async with _translate_download_client_errors(target.name, "Failed to list torrents from", log=logger):
        if target.type == "qbittorrent":
            return await _list_qb_torrents_payload(target, timeout, **payload_kwargs)
        return await _list_transmission_torrents_payload(target, timeout, **payload_kwargs)


async def set_download_speed_limit(
    request: DownloadSpeedLimitRequest,
    *,
    settings: Settings | None = None,
) -> DownloadSpeedLimitResponse:
    """Toggle or explicitly set alternate speed limits on the selected download client."""
    current = settings or get_settings()
    target = _resolve_target_client(request.client_id, current)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS

    async with _translate_download_client_errors(target.name, "Failed to update speed limit on", log=logger):
        if target.type == "qbittorrent":
            enabled = await _qb_set_speed_limit(target, request.alt_speed_enabled, timeout)
        else:
            enabled = await _transmission_set_speed_limit(target, request.alt_speed_enabled, timeout)
        return DownloadSpeedLimitResponse(client_id=target.id, alt_speed_enabled=enabled)


async def perform_download_torrent_action(
    request: DownloadTorrentActionRequest,
    *,
    settings: Settings | None = None,
) -> DownloadTorrentActionResponse:
    """Pause, resume, recheck, remove, reannounce, reprioritize, or toggle sequential mode on queued torrents."""
    current = settings or get_settings()
    target = _resolve_target_client(request.client_id, current)
    validated_hashes = _validate_action_hashes(request.hashes)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS

    async with _translate_download_client_errors(
        target.name, f"Failed to perform {request.action} action on", log=logger
    ):
        if target.type == "qbittorrent":
            await _qb_perform_action(target, request.action, validated_hashes, request.delete_files, timeout)
        else:
            await _transmission_perform_action(target, request.action, validated_hashes, request.delete_files, timeout)
        return DownloadTorrentActionResponse(
            client_id=target.id,
            action=request.action,
            hashes=validated_hashes,
            success=True,
        )
