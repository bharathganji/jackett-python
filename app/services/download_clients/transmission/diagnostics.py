import time
from typing import Any

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _decode_json_response,
    _get_transmission_session_state,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    DownloadTorrentDiagnosticsResponse,
    DownloadTorrentTrackerItem,
    _ConfiguredClient,
)
from app.services.download_clients.transmission.rpc import _transmission_rpc_call_shared
from app.services.download_helpers import (
    _safe_optional_str,
    safe_non_negative_int,
    sanitize_tracker_url,
)

_TR_DIAGNOSTICS_FIELDS = [
    "hashString",
    "trackerStats",
    "peersConnected",
    "peersSendingToUs",
    "peersGettingFromUs",
    "secondsSeeding",
]


def _resolve_tr_tracker_status(entry: dict[str, Any]) -> str:
    if entry.get("lastAnnounceSucceeded") is False:
        return "error"
    announce_state = entry.get("announceState")
    if isinstance(announce_state, int) and not isinstance(announce_state, bool):
        if announce_state == 0:
            return "not_contacted"
        if announce_state in (2, 3):
            return "updating"
    if entry.get("lastAnnounceSucceeded") is True:
        return "working"
    return "unknown"


def _normalize_tr_tracker_stats(raw_stats: object) -> list[DownloadTorrentTrackerItem]:
    if not isinstance(raw_stats, list):
        return []
    trackers: list[DownloadTorrentTrackerItem] = []
    for entry in raw_stats:
        if not isinstance(entry, dict):
            continue
        raw_url = entry.get("announce") or entry.get("host") or ""
        url = sanitize_tracker_url(raw_url)
        if not url:
            continue
        trackers.append(
            DownloadTorrentTrackerItem(
                url=url,
                tier=safe_non_negative_int(entry.get("tier")),
                status=_resolve_tr_tracker_status(entry),
                message=_safe_optional_str(entry.get("lastAnnounceResult")),
                num_seeds=safe_non_negative_int(entry.get("seederCount")),
                num_leeches=safe_non_negative_int(entry.get("leecherCount")),
                num_peers=safe_non_negative_int(entry.get("lastAnnouncePeerCount")),
                num_downloaded=safe_non_negative_int(entry.get("downloadCount")),
                next_announce=safe_non_negative_int(entry.get("nextAnnounceTime")),
            )
        )
    return trackers


async def _transmission_get_torrent_diagnostics(
    cfg: _ConfiguredClient,
    info_hash: str,
    timeout: float,
) -> DownloadTorrentDiagnosticsResponse:
    deadline = time.monotonic() + timeout
    payload: dict[str, Any] = {
        "method": "torrent-get",
        "arguments": {"ids": [info_hash], "fields": _TR_DIAGNOSTICS_FIELDS},
    }
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        response = await _transmission_rpc_call_shared(client, cfg, payload, state, timeout=timeout, deadline=deadline)
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"Transmission returned HTTP {response.status_code} while fetching torrent diagnostics",
                status_code=502,
            )
        body = _decode_json_response(response, "Invalid torrent diagnostics response from Transmission")
        if not isinstance(body, dict) or body.get("result") != "success":
            raise DownloadClientUpstreamError("Transmission rejected torrent-get diagnostics request", status_code=502)
        torrents = body.get("arguments", {}).get("torrents")
        if not isinstance(torrents, list) or not torrents or not isinstance(torrents[0], dict):
            raise DownloadClientUpstreamError("Torrent not found in Transmission", status_code=404)

        torrent = torrents[0]
        trackers = _normalize_tr_tracker_stats(torrent.get("trackerStats"))
        peers_connected = safe_non_negative_int(torrent.get("peersConnected"))
        peers_sending = safe_non_negative_int(torrent.get("peersSendingToUs"))
        peers_getting = safe_non_negative_int(torrent.get("peersGettingFromUs"))
        seeding_time = safe_non_negative_int(torrent.get("secondsSeeding"))

        return DownloadTorrentDiagnosticsResponse(
            client_id=cfg.id,
            info_hash=info_hash,
            trackers=trackers,
            peers_connected=peers_connected,
            peers_sending_to_us=peers_sending,
            peers_getting_from_us=peers_getting,
            num_seeds=peers_sending,
            num_leeches=peers_getting,
            seeding_time=seeding_time,
        )
