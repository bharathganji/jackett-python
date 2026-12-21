import asyncio
import json
import time
from typing import Any

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _get_qb_session_state,
)
from app.services.download_clients.qbittorrent.auth import (
    _qb_ensure_authenticated,
    _qb_get_authed,
    _qb_post_authed,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    DownloadItemValidationError,
    DownloadTorrentFileItem,
    TorrentFilePriority,
    _ConfiguredClient,
)

_QB_FILES_JSON_OFFLOAD_MIN_BYTES = 65536


def _coerce_int(value: object, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _coerce_progress(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _normalize_qb_torrent_files_dicts(raw_files: object) -> list[dict[str, Any]]:
    if not isinstance(raw_files, list):
        raise DownloadClientUpstreamError("Invalid torrent files response from qBittorrent", status_code=502)

    normalized: list[dict[str, Any]] = []
    for fallback_index, entry in enumerate(raw_files):
        if not isinstance(entry, dict):
            continue
        file_index = _coerce_int(entry.get("index"), fallback_index)
        raw_name = entry.get("name")
        path = raw_name if isinstance(raw_name, str) else ""
        size = max(0, _coerce_int(entry.get("size"), 0))
        progress = _coerce_progress(entry.get("progress"))
        priority = _coerce_int(entry.get("priority"), 1)
        normalized.append(
            {
                "index": file_index,
                "path": path,
                "size": size,
                "progress": progress,
                "priority": priority,
            }
        )
    normalized.sort(key=lambda item: int(item["index"]))
    return normalized


def _normalize_qb_torrent_files(raw_files: object) -> list[DownloadTorrentFileItem]:
    return [DownloadTorrentFileItem(**entry) for entry in _normalize_qb_torrent_files_dicts(raw_files)]


def _decode_and_normalize_qb_files_dicts(raw_bytes: bytes) -> list[dict[str, Any]]:
    try:
        payload = json.loads(raw_bytes)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise DownloadClientUpstreamError("Invalid torrent files response from qBittorrent", status_code=502) from exc
    return _normalize_qb_torrent_files_dicts(payload)


def _decode_normalize_encode_qb_files(raw_bytes: bytes, client_id: str, info_hash: str) -> bytes:
    files = _decode_and_normalize_qb_files_dicts(raw_bytes)
    payload = {"client_id": client_id, "info_hash": info_hash, "files": files}
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


async def _qb_fetch_torrent_files_bytes(
    cfg: _ConfiguredClient,
    info_hash: str,
    timeout: float,
) -> bytes:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        response = await _qb_get_authed(
            client,
            cfg,
            state,
            "/api/v2/torrents/files",
            timeout,
            params={"hash": info_hash},
            deadline=deadline,
        )
        if response.status_code == 404:
            raise DownloadClientUpstreamError("Torrent not found in qBittorrent", status_code=404)
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"qBittorrent returned HTTP {response.status_code} while listing torrent files",
                status_code=502,
            )
        return response.content


async def _qb_list_torrent_files(
    cfg: _ConfiguredClient,
    info_hash: str,
    timeout: float,
) -> list[DownloadTorrentFileItem]:
    raw_bytes = await _qb_fetch_torrent_files_bytes(cfg, info_hash, timeout)
    if len(raw_bytes) >= _QB_FILES_JSON_OFFLOAD_MIN_BYTES:
        dicts = await asyncio.to_thread(_decode_and_normalize_qb_files_dicts, raw_bytes)
    else:
        dicts = _decode_and_normalize_qb_files_dicts(raw_bytes)
    return [DownloadTorrentFileItem(**entry) for entry in dicts]


async def _qb_list_torrent_files_json(
    cfg: _ConfiguredClient,
    info_hash: str,
    timeout: float,
) -> bytes:
    raw_bytes = await _qb_fetch_torrent_files_bytes(cfg, info_hash, timeout)
    if len(raw_bytes) >= _QB_FILES_JSON_OFFLOAD_MIN_BYTES:
        return await asyncio.to_thread(_decode_normalize_encode_qb_files, raw_bytes, cfg.id, info_hash)
    return _decode_normalize_encode_qb_files(raw_bytes, cfg.id, info_hash)


async def _qb_set_torrent_file_priorities(
    cfg: _ConfiguredClient,
    info_hash: str,
    file_indices: list[int],
    priority: TorrentFilePriority,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    id_param = "|".join(str(idx) for idx in file_indices)
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        response = await _qb_post_authed(
            client,
            cfg,
            state,
            "/api/v2/torrents/filePrio",
            {"hash": info_hash, "id": id_param, "priority": str(priority)},
            timeout,
            deadline=deadline,
        )
        if response.status_code == 404:
            raise DownloadClientUpstreamError("Torrent not found in qBittorrent", status_code=404)
        if response.status_code == 400:
            raise DownloadItemValidationError("qBittorrent rejected torrent file priority request")
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"qBittorrent rejected file priority update (HTTP {response.status_code})",
                status_code=502,
            )
