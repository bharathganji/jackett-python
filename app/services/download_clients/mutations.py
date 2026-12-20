import json
import logging

from app.config import Settings, get_settings
from app.services.download_clients.config import _resolve_target_client
from app.services.download_clients.http import _translate_download_client_errors
from app.services.download_clients.qbittorrent import (
    _qb_get_torrent_diagnostics,
    _qb_list_torrent_files,
    _qb_list_torrent_files_json,
    _qb_set_torrent_file_priorities,
    _qb_update_metadata,
)
from app.services.download_clients.schemas import (
    DownloadItemValidationError,
    DownloadTorrentDiagnosticsResponse,
    DownloadTorrentFilesResponse,
    DownloadTorrentFilesUpdateRequest,
    DownloadTorrentFilesUpdateResponse,
    DownloadTorrentMetadataRequest,
    DownloadTorrentMetadataResponse,
)
from app.services.download_clients.transmission import (
    _transmission_get_torrent_diagnostics,
    _transmission_list_torrent_files,
    _transmission_list_torrent_files_json,
    _transmission_set_torrent_file_priorities,
    _transmission_update_metadata,
)
from app.services.download_helpers import validate_save_path
from app.services.utils import validate_infohash

logger = logging.getLogger(__name__)
_default_qb_list_torrent_files = _qb_list_torrent_files
_default_transmission_list_torrent_files = _transmission_list_torrent_files


def _validate_single_torrent_hash(raw_hash: str) -> str:
    valid = validate_infohash(raw_hash)
    if valid is None:
        raise DownloadItemValidationError("Invalid torrent info_hash")
    return valid


def _validate_action_hashes(raw_hashes: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in raw_hashes:
        valid = validate_infohash(raw)
        if valid is None:
            raise DownloadItemValidationError("Invalid torrent info_hash in hashes list")
        if valid not in seen:
            seen.add(valid)
            normalized.append(valid)
    if not normalized:
        raise DownloadItemValidationError("At least one valid torrent info_hash is required")
    return normalized


async def list_download_torrent_files(
    torrent_hash: str,
    client_id: str | None = None,
    *,
    settings: Settings | None = None,
) -> DownloadTorrentFilesResponse:
    """List normalized files and priorities for a queued torrent."""
    current = settings or get_settings()
    target = _resolve_target_client(client_id, current)
    validated_hash = _validate_single_torrent_hash(torrent_hash)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS

    async with _translate_download_client_errors(target.name, "Failed to list torrent files from", log=logger):
        if target.type == "qbittorrent":
            files = await _qb_list_torrent_files(target, validated_hash, timeout)
        else:
            files = await _transmission_list_torrent_files(target, validated_hash, timeout)
        return DownloadTorrentFilesResponse(client_id=target.id, info_hash=validated_hash, files=files)


async def list_download_torrent_files_json(
    torrent_hash: str,
    client_id: str | None = None,
    *,
    settings: Settings | None = None,
) -> bytes:
    """List normalized files and priorities as pre-encoded UTF-8 JSON bytes."""
    current = settings or get_settings()
    target = _resolve_target_client(client_id, current)
    validated_hash = _validate_single_torrent_hash(torrent_hash)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS

    async with _translate_download_client_errors(target.name, "Failed to list torrent files from", log=logger):
        if target.type == "qbittorrent":
            if _qb_list_torrent_files is _default_qb_list_torrent_files:
                return await _qb_list_torrent_files_json(target, validated_hash, timeout)
            files = await _qb_list_torrent_files(target, validated_hash, timeout)
        else:
            if _transmission_list_torrent_files is _default_transmission_list_torrent_files:
                return await _transmission_list_torrent_files_json(target, validated_hash, timeout)
            files = await _transmission_list_torrent_files(target, validated_hash, timeout)
        payload = DownloadTorrentFilesResponse(client_id=target.id, info_hash=validated_hash, files=files).model_dump()
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


async def get_download_torrent_diagnostics(
    torrent_hash: str,
    client_id: str | None = None,
    *,
    settings: Settings | None = None,
) -> DownloadTorrentDiagnosticsResponse:
    """Fetch on-demand normalized tracker status and swarm totals for a queued torrent."""
    current = settings or get_settings()
    target = _resolve_target_client(client_id, current)
    validated_hash = _validate_single_torrent_hash(torrent_hash)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS

    async with _translate_download_client_errors(target.name, "Failed to fetch torrent diagnostics from", log=logger):
        if target.type == "qbittorrent":
            return await _qb_get_torrent_diagnostics(target, validated_hash, timeout)
        return await _transmission_get_torrent_diagnostics(target, validated_hash, timeout)


async def update_download_torrent_files(
    request: DownloadTorrentFilesUpdateRequest,
    *,
    settings: Settings | None = None,
) -> DownloadTorrentFilesUpdateResponse:
    """Update download priority for one or more files in a queued torrent."""
    current = settings or get_settings()
    target = _resolve_target_client(request.client_id, current)
    validated_hash = _validate_single_torrent_hash(request.hash)
    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS

    async with _translate_download_client_errors(
        target.name, "Failed to update torrent file priorities on", log=logger
    ):
        if target.type == "qbittorrent":
            await _qb_set_torrent_file_priorities(
                target, validated_hash, request.file_indices, request.priority, timeout
            )
        else:
            await _transmission_set_torrent_file_priorities(
                target, validated_hash, request.file_indices, request.priority, timeout
            )
        return DownloadTorrentFilesUpdateResponse(
            client_id=target.id,
            info_hash=validated_hash,
            file_indices=list(request.file_indices),
            priority=request.priority,
            success=True,
        )


def _clean_tag_list(raw_tags: list[str] | None) -> list[str] | None:
    if raw_tags is None:
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in raw_tags:
        tag = raw.strip()
        if tag and tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
    return cleaned or None


def _validate_metadata_save_path(raw_save_path: str | None, allowed_save_paths: str) -> str | None:
    if raw_save_path is None:
        return None
    if raw_save_path.strip() == "":
        raise DownloadItemValidationError("save_path cannot be empty")
    try:
        return validate_save_path(raw_save_path, allowed_save_paths)
    except ValueError as exc:
        raise DownloadItemValidationError(str(exc)) from exc


async def update_download_torrent_metadata(
    request: DownloadTorrentMetadataRequest,
    *,
    settings: Settings | None = None,
) -> DownloadTorrentMetadataResponse:
    """Update category, tags/labels, allowlisted save_path, or per-torrent limits for one or more queued torrents."""
    current = settings or get_settings()
    target = _resolve_target_client(request.client_id, current)
    validated_hashes = _validate_action_hashes(request.hashes)
    category = request.category.strip() if request.category is not None else None
    add_tags = _clean_tag_list(request.add_tags)
    remove_tags = _clean_tag_list(request.remove_tags)
    validated_save_path = _validate_metadata_save_path(request.save_path, current.DOWNLOAD_ALLOWED_SAVE_PATHS)

    has_limits = any(
        val is not None
        for val in (request.ratio_limit, request.seeding_time_limit, request.download_limit, request.upload_limit)
    )
    if category is None and not add_tags and not remove_tags and validated_save_path is None and not has_limits:
        raise DownloadItemValidationError(
            "At least one metadata field (category, add_tags, remove_tags, save_path, or limits) is required"
        )
    if target.type == "transmission" and category is not None:
        raise DownloadItemValidationError("Category updates are not supported by Transmission")

    timeout = current.DOWNLOAD_CLIENT_TIMEOUT_SECONDS
    async with _translate_download_client_errors(target.name, "Failed to update torrent metadata on", log=logger):
        if target.type == "qbittorrent":
            await _qb_update_metadata(
                target,
                validated_hashes,
                category=category,
                add_tags=add_tags,
                remove_tags=remove_tags,
                save_path=validated_save_path,
                ratio_limit=request.ratio_limit,
                seeding_time_limit=request.seeding_time_limit,
                download_limit=request.download_limit,
                upload_limit=request.upload_limit,
                timeout=timeout,
            )
        else:
            await _transmission_update_metadata(
                target,
                validated_hashes,
                add_tags=add_tags,
                remove_tags=remove_tags,
                save_path=validated_save_path,
                ratio_limit=request.ratio_limit,
                seeding_time_limit=request.seeding_time_limit,
                download_limit=request.download_limit,
                upload_limit=request.upload_limit,
                timeout=timeout,
                concurrency=current.DOWNLOAD_BATCH_CONCURRENCY,
            )
        return DownloadTorrentMetadataResponse(client_id=target.id, hashes=validated_hashes, success=True)
