import json
import time
from typing import Any

import httpx

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _get_qb_session_state,
    _run_primary_with_telemetry,
)
from app.services.download_clients.qbittorrent.auth import (
    _qb_ensure_authenticated,
    _qb_get_authed,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    _ConfiguredClient,
    _QbSessionState,
)
from app.services.download_helpers import (
    build_download_telemetry,
    normalize_qb_torrent,
    safe_non_negative_int,
)


async def _qb_fetch_transfer_info_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> tuple[int | None, int | None]:
    try:
        response = await _qb_get_authed(client, cfg, state, "/api/v2/transfer/info", timeout, deadline=deadline)
        if response.status_code != 200:
            return None, None
        payload = json.loads(response.content)
        if not isinstance(payload, dict):
            return None, None
        return (
            safe_non_negative_int(payload.get("dl_info_speed")),
            safe_non_negative_int(payload.get("up_info_speed")),
        )
    except Exception:  # noqa: BLE001
        return None, None


async def _qb_fetch_speed_limit_mode_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> bool | None:
    try:
        response = await _qb_get_authed(
            client, cfg, state, "/api/v2/transfer/speedLimitsMode", timeout, deadline=deadline
        )
        if response.status_code != 200:
            return None
        text = response.text.strip()
        if text == "1":
            return True
        if text == "0":
            return False
        return None
    except Exception:  # noqa: BLE001
        return None


def _parse_qb_sync_maindata_snapshot(response: httpx.Response) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    if response.status_code != 200:
        return None
    try:
        payload = json.loads(response.content)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_torrents = payload.get("torrents")
    if not isinstance(raw_torrents, dict):
        return None

    torrents: list[dict[str, Any]] = []
    for torrent_hash, entry in raw_torrents.items():
        if not isinstance(entry, dict):
            continue
        item_dict = entry if entry.get("hash") else {**entry, "hash": torrent_hash}
        normalized = normalize_qb_torrent(item_dict)
        if normalized is not None:
            torrents.append(normalized)

    server_state = payload.get("server_state")
    if isinstance(server_state, dict):
        free_space_bytes = safe_non_negative_int(server_state.get("free_space_on_disk"))
        dl_speed = safe_non_negative_int(server_state.get("dl_info_speed"))
        up_speed = safe_non_negative_int(server_state.get("up_info_speed"))
        raw_alt = server_state.get("use_alt_speed_limits")
        alt_speed_enabled = raw_alt if isinstance(raw_alt, bool) else None
    else:
        free_space_bytes = dl_speed = up_speed = None
        alt_speed_enabled = None

    telemetry = build_download_telemetry(free_space_bytes, dl_speed, up_speed, alt_speed_enabled)
    return torrents, telemetry


async def _list_qb_torrents_fallback(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    deadline: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    response, telemetry_vals = await _run_primary_with_telemetry(
        _qb_get_authed(client, cfg, state, "/api/v2/torrents/info", timeout, deadline=deadline),
        [
            (_qb_fetch_transfer_info_best_effort(client, cfg, state, timeout, deadline=deadline), (None, None)),
            (_qb_fetch_speed_limit_mode_best_effort(client, cfg, state, timeout, deadline=deadline), None),
        ],
        deadline=deadline,
    )
    if response.status_code != 200:
        raise DownloadClientUpstreamError(
            f"qBittorrent returned HTTP {response.status_code} while listing torrents",
            status_code=502,
        )
    try:
        payload = json.loads(response.content)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise DownloadClientUpstreamError("Invalid torrent list response from qBittorrent", status_code=502) from exc
    if not isinstance(payload, list):
        raise DownloadClientUpstreamError("Invalid torrent list response from qBittorrent", status_code=502)
    torrents: list[dict[str, Any]] = []
    for entry in payload:
        if isinstance(entry, dict):
            normalized = normalize_qb_torrent(entry)
            if normalized is not None:
                torrents.append(normalized)

    dl_speed, up_speed = telemetry_vals[0]
    alt_speed_enabled = telemetry_vals[1]
    telemetry = build_download_telemetry(None, dl_speed, up_speed, alt_speed_enabled)
    return torrents, telemetry


async def _list_qb_torrents_with_telemetry(
    cfg: _ConfiguredClient,
    timeout: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        sync_response = await _qb_get_authed(
            client, cfg, state, "/api/v2/sync/maindata", timeout, params={"rid": "0"}, deadline=deadline
        )
        snapshot = _parse_qb_sync_maindata_snapshot(sync_response)
        if snapshot is not None:
            return snapshot

        return await _list_qb_torrents_fallback(client, cfg, state, timeout, deadline)


async def _list_qb_torrents(cfg: _ConfiguredClient, timeout: float) -> list[dict[str, Any]]:
    torrents, _ = await _list_qb_torrents_with_telemetry(cfg, timeout)
    return torrents
