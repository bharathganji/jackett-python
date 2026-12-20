import time

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _decode_json_response,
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


def _coerce_int(value: object, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _coerce_progress(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _normalize_qb_torrent_files(raw_files: object) -> list[DownloadTorrentFileItem]:
    if not isinstance(raw_files, list):
        raise DownloadClientUpstreamError("Invalid torrent files response from qBittorrent", status_code=502)

    normalized: list[DownloadTorrentFileItem] = []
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
            DownloadTorrentFileItem(
                index=file_index,
                path=path,
                size=size,
                progress=progress,
                priority=priority,
            )
        )
    normalized.sort(key=lambda item: item.index)
    return normalized


async def _qb_list_torrent_files(
    cfg: _ConfiguredClient,
    info_hash: str,
    timeout: float,
) -> list[DownloadTorrentFileItem]:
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
        payload = _decode_json_response(response, "Invalid torrent files response from qBittorrent")
        return _normalize_qb_torrent_files(payload)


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
