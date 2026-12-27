from app.services.download_clients.qbittorrent.actions import (
    qb_perform_action,
    qb_set_speed_limit,
    qb_update_metadata,
)
from app.services.download_clients.qbittorrent.batch import send_batch_qbittorrent
from app.services.download_clients.qbittorrent.diagnostics import qb_get_torrent_diagnostics
from app.services.download_clients.qbittorrent.files import (
    qb_list_torrent_files,
    qb_list_torrent_files_json,
    qb_set_torrent_file_priorities,
)
from app.services.download_clients.qbittorrent.payload import prepare_qb_payload
from app.services.download_clients.qbittorrent.probe import probe_qbittorrent
from app.services.download_clients.qbittorrent.telemetry import (
    list_qb_torrents_json,
    list_qb_torrents_payload,
    list_qb_torrents_with_telemetry,
)

__all__ = [
    "list_qb_torrents_json",
    "list_qb_torrents_payload",
    "list_qb_torrents_with_telemetry",
    "prepare_qb_payload",
    "probe_qbittorrent",
    "qb_get_torrent_diagnostics",
    "qb_list_torrent_files",
    "qb_list_torrent_files_json",
    "qb_perform_action",
    "qb_set_speed_limit",
    "qb_set_torrent_file_priorities",
    "qb_update_metadata",
    "send_batch_qbittorrent",
]
