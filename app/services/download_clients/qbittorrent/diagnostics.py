import json
import time
from typing import Any

import httpx

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _decode_json_response,
    _get_qb_session_state,
    _run_primary_with_telemetry,
)
from app.services.download_clients.qbittorrent.auth import (
    _qb_ensure_authenticated,
    _qb_get_authed,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    DownloadTorrentDiagnosticsResponse,
    DownloadTorrentTrackerItem,
    _ConfiguredClient,
    _QbSessionState,
)
from app.services.download_helpers import (
    _safe_optional_str,
    safe_non_negative_int,
    sanitize_tracker_url,
)

_QB_TRACKER_STATUS_MAP: dict[int, str] = {
    0: "disabled",
    1: "not_contacted",
    2: "working",
    3: "updating",
    4: "error",
}


def _normalize_qb_trackers(raw_trackers: object) -> list[DownloadTorrentTrackerItem]:
    if not isinstance(raw_trackers, list):
        raise DownloadClientUpstreamError("Invalid tracker list response from qBittorrent", status_code=502)
    trackers: list[DownloadTorrentTrackerItem] = []
    for entry in raw_trackers:
        if not isinstance(entry, dict):
            continue
        url = sanitize_tracker_url(entry.get("url"))
        if not url:
            continue
        raw_status = entry.get("status")
        status_code = raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else -1
        raw_tier = entry.get("tier")
        tier = raw_tier if isinstance(raw_tier, int) and not isinstance(raw_tier, bool) and raw_tier >= 0 else None
        trackers.append(
            DownloadTorrentTrackerItem(
                url=url,
                tier=tier,
                status=_QB_TRACKER_STATUS_MAP.get(status_code, "unknown"),
                message=_safe_optional_str(entry.get("msg")),
                num_seeds=safe_non_negative_int(entry.get("num_seeds")),
                num_leeches=safe_non_negative_int(entry.get("num_leeches")),
                num_peers=safe_non_negative_int(entry.get("num_peers")),
                num_downloaded=safe_non_negative_int(entry.get("num_downloaded")),
            )
        )
    return trackers


async def _qb_fetch_torrent_info_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    info_hash: str,
    timeout: float,
    *,
    deadline: float | None = None,
) -> dict[str, Any] | None:
    try:
        response = await _qb_get_authed(
            client,
            cfg,
            state,
            "/api/v2/torrents/info",
            timeout,
            params={"hashes": info_hash},
            deadline=deadline,
        )
        if response.status_code != 200:
            return None
        payload = json.loads(response.content)
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            return payload[0]
        return None
    except Exception:  # noqa: BLE001
        return None


def _summarize_qb_swarm(
    trackers: list[DownloadTorrentTrackerItem],
    info: dict[str, Any] | None,
) -> tuple[int | None, int | None, int | None, int | None, int | None, int | None]:
    if info is not None:
        num_seeds = safe_non_negative_int(info.get("num_seeds"))
        num_leeches = safe_non_negative_int(info.get("num_leechs"))
        seeding_time = safe_non_negative_int(info.get("seeding_time"))
        peers_connected = (num_seeds + num_leeches) if num_seeds is not None and num_leeches is not None else None
        return peers_connected, num_seeds, num_leeches, num_seeds, num_leeches, seeding_time

    seed_counts = [t.num_seeds for t in trackers if t.num_seeds is not None]
    leech_counts = [t.num_leeches for t in trackers if t.num_leeches is not None]
    peer_counts = [t.num_peers for t in trackers if t.num_peers is not None]
    num_seeds = max(seed_counts) if seed_counts else None
    num_leeches = max(leech_counts) if leech_counts else None
    peers_connected = max(peer_counts) if peer_counts else None
    return peers_connected, None, None, num_seeds, num_leeches, None


async def _qb_get_torrent_diagnostics(
    cfg: _ConfiguredClient,
    info_hash: str,
    timeout: float,
) -> DownloadTorrentDiagnosticsResponse:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        response, (info_entry,) = await _run_primary_with_telemetry(
            _qb_get_authed(
                client,
                cfg,
                state,
                "/api/v2/torrents/trackers",
                timeout,
                params={"hash": info_hash},
                deadline=deadline,
            ),
            [(_qb_fetch_torrent_info_best_effort(client, cfg, state, info_hash, timeout, deadline=deadline), None)],
            deadline=deadline,
        )
        if response.status_code == 404:
            raise DownloadClientUpstreamError("Torrent not found in qBittorrent", status_code=404)
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"qBittorrent returned HTTP {response.status_code} while fetching torrent trackers",
                status_code=502,
            )
        raw_trackers = _decode_json_response(response, "Invalid tracker list response from qBittorrent")
        trackers = _normalize_qb_trackers(raw_trackers)
        peers_connected, peers_sending, peers_getting, num_seeds, num_leeches, seeding_time = _summarize_qb_swarm(
            trackers, info_entry
        )
        return DownloadTorrentDiagnosticsResponse(
            client_id=cfg.id,
            info_hash=info_hash,
            trackers=trackers,
            peers_connected=peers_connected,
            peers_sending_to_us=peers_sending,
            peers_getting_from_us=peers_getting,
            num_seeds=num_seeds,
            num_leeches=num_leeches,
            seeding_time=seeding_time,
        )
