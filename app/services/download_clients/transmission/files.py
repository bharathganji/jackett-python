import time
from typing import Any

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _decode_json_response,
    _get_transmission_session_state,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    DownloadTorrentFileItem,
    TorrentFilePriority,
    _ConfiguredClient,
)
from app.services.download_clients.transmission.rpc import _transmission_rpc_call_shared


def _coerce_non_neg_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _map_transmission_file_priority(stat: object) -> int:
    if not isinstance(stat, dict):
        return 1
    if stat.get("wanted") is False:
        return 0
    raw_prio = stat.get("priority")
    if isinstance(raw_prio, int) and not isinstance(raw_prio, bool) and raw_prio > 0:
        return 6
    return 1


def _normalize_transmission_torrent_files(torrent: dict[str, Any]) -> list[DownloadTorrentFileItem]:
    raw_files = torrent.get("files")
    if not isinstance(raw_files, list):
        return []
    raw_stats = torrent.get("fileStats")
    stats_list = raw_stats if isinstance(raw_stats, list) else []

    normalized: list[DownloadTorrentFileItem] = []
    for idx, raw_file in enumerate(raw_files):
        if not isinstance(raw_file, dict):
            continue
        raw_name = raw_file.get("name")
        path = raw_name if isinstance(raw_name, str) else ""
        size = _coerce_non_neg_int(raw_file.get("length"))
        completed = _coerce_non_neg_int(raw_file.get("bytesCompleted"))
        progress = min(1.0, max(0.0, completed / size)) if size > 0 else 1.0
        stat = stats_list[idx] if idx < len(stats_list) else None
        priority = _map_transmission_file_priority(stat)
        normalized.append(
            DownloadTorrentFileItem(
                index=idx,
                path=path,
                size=size,
                progress=progress,
                priority=priority,
            )
        )
    return normalized


async def _transmission_list_torrent_files(
    cfg: _ConfiguredClient,
    info_hash: str,
    timeout: float,
) -> list[DownloadTorrentFileItem]:
    deadline = time.monotonic() + timeout
    payload: dict[str, Any] = {
        "method": "torrent-get",
        "arguments": {"ids": [info_hash], "fields": ["hashString", "files", "fileStats"]},
    }
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        response = await _transmission_rpc_call_shared(client, cfg, payload, state, timeout=timeout, deadline=deadline)
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"Transmission returned HTTP {response.status_code} while listing torrent files",
                status_code=502,
            )
        body = _decode_json_response(response, "Invalid torrent files response from Transmission")
        if not isinstance(body, dict) or body.get("result") != "success":
            raise DownloadClientUpstreamError("Transmission rejected torrent-get files request", status_code=502)
        torrents = body.get("arguments", {}).get("torrents")
        if not isinstance(torrents, list) or not torrents or not isinstance(torrents[0], dict):
            raise DownloadClientUpstreamError("Torrent not found in Transmission", status_code=404)
        return _normalize_transmission_torrent_files(torrents[0])


async def _transmission_set_torrent_file_priorities(
    cfg: _ConfiguredClient,
    info_hash: str,
    file_indices: list[int],
    priority: TorrentFilePriority,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    arguments: dict[str, Any] = {"ids": [info_hash]}
    if priority == 0:
        arguments["files-unwanted"] = list(file_indices)
    else:
        arguments["files-wanted"] = list(file_indices)
        if priority >= 6:
            arguments["priority-high"] = list(file_indices)
        else:
            arguments["priority-normal"] = list(file_indices)

    payload: dict[str, Any] = {"method": "torrent-set", "arguments": arguments}
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        response = await _transmission_rpc_call_shared(client, cfg, payload, state, timeout=timeout, deadline=deadline)
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"Transmission returned HTTP {response.status_code} while updating file priorities",
                status_code=502,
            )
        body = _decode_json_response(response, "Invalid file priority response from Transmission")
        if not isinstance(body, dict) or body.get("result") != "success":
            raise DownloadClientUpstreamError("Transmission rejected torrent-set file priority update", status_code=502)
