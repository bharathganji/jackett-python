from app.services.download_clients.qbittorrent.actions import (
    _qb_perform_action,
    _qb_set_speed_limit,
    _qb_update_metadata,
)
from app.services.download_clients.qbittorrent.batch import _send_batch_qbittorrent
from app.services.download_clients.qbittorrent.diagnostics import _qb_get_torrent_diagnostics
from app.services.download_clients.qbittorrent.files import (
    _qb_list_torrent_files,
    _qb_list_torrent_files_json,
    _qb_set_torrent_file_priorities,
)
from app.services.download_clients.qbittorrent.payload import _prepare_qb_payload
from app.services.download_clients.qbittorrent.probe import _probe_qbittorrent
from app.services.download_clients.qbittorrent.telemetry import (
    _list_qb_torrents_json,
    _list_qb_torrents_payload,
    _list_qb_torrents_with_telemetry,
)

__all__ = [
    "_list_qb_torrents_json",
    "_list_qb_torrents_payload",
    "_list_qb_torrents_with_telemetry",
    "_prepare_qb_payload",
    "_probe_qbittorrent",
    "_qb_get_torrent_diagnostics",
    "_qb_list_torrent_files",
    "_qb_list_torrent_files_json",
    "_qb_perform_action",
    "_qb_set_speed_limit",
    "_qb_set_torrent_file_priorities",
    "_qb_update_metadata",
    "_send_batch_qbittorrent",
]
