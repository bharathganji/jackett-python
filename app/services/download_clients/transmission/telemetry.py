import json
import time
from typing import Any

import httpx

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _get_transmission_session_state,
    _run_primary_with_telemetry,
)
from app.services.download_clients.schemas import (
    _TRANSMISSION_TORRENT_FIELDS,
    DownloadClientUpstreamError,
    _ConfiguredClient,
    _TransmissionSessionState,
)
from app.services.download_clients.transmission.rpc import _transmission_rpc_call_shared
from app.services.download_helpers import (
    build_download_telemetry,
    normalize_transmission_torrent,
    safe_non_negative_int,
)


async def _transmission_fetch_stats_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> tuple[int | None, int | None]:
    try:
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "session-stats"},
            state,
            timeout=timeout,
            deadline=deadline,
        )
        if response.status_code != 200:
            return None, None
        body = json.loads(response.content)
        if not isinstance(body, dict) or body.get("result") != "success":
            return None, None
        args = body.get("arguments")
        if not isinstance(args, dict):
            return None, None
        return (
            safe_non_negative_int(args.get("downloadSpeed")),
            safe_non_negative_int(args.get("uploadSpeed")),
        )
    except Exception:  # noqa: BLE001
        return None, None


async def _transmission_fetch_session_telemetry_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> tuple[bool | None, int | None]:
    try:
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "session-get", "arguments": {"fields": ["alt-speed-enabled", "download-dir-free-space"]}},
            state,
            timeout=timeout,
            deadline=deadline,
        )
        if response.status_code != 200:
            return None, None
        body = json.loads(response.content)
        if not isinstance(body, dict) or body.get("result") != "success":
            return None, None
        args = body.get("arguments")
        if not isinstance(args, dict):
            return None, None
        raw_alt = args.get("alt-speed-enabled")
        alt_speed = raw_alt if isinstance(raw_alt, bool) else None
        free_space = safe_non_negative_int(args.get("download-dir-free-space"))
        return alt_speed, free_space
    except Exception:  # noqa: BLE001
        return None, None


async def _list_transmission_torrents_with_telemetry(
    cfg: _ConfiguredClient,
    timeout: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        response, telemetry_vals = await _run_primary_with_telemetry(
            _transmission_rpc_call_shared(
                client,
                cfg,
                {"method": "torrent-get", "arguments": {"fields": _TRANSMISSION_TORRENT_FIELDS}},
                state,
                timeout=timeout,
                deadline=deadline,
            ),
            [
                (_transmission_fetch_stats_best_effort(client, cfg, state, timeout, deadline=deadline), (None, None)),
                (
                    _transmission_fetch_session_telemetry_best_effort(client, cfg, state, timeout, deadline=deadline),
                    (None, None),
                ),
            ],
            deadline=deadline,
        )
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"Transmission returned HTTP {response.status_code} while listing torrents",
                status_code=502,
            )
        try:
            body = json.loads(response.content)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise DownloadClientUpstreamError(
                "Invalid torrent list response from Transmission", status_code=502
            ) from exc
        if not isinstance(body, dict) or body.get("result") != "success":
            raise DownloadClientUpstreamError("Transmission rejected torrent-get request", status_code=502)
        raw_torrents = body.get("arguments", {}).get("torrents", [])
        if not isinstance(raw_torrents, list):
            raise DownloadClientUpstreamError("Invalid torrent list response from Transmission", status_code=502)
        torrents: list[dict[str, Any]] = []
        for entry in raw_torrents:
            if isinstance(entry, dict):
                normalized = normalize_transmission_torrent(entry)
                if normalized is not None:
                    torrents.append(normalized)

        dl_speed, up_speed = telemetry_vals[0]
        alt_speed_enabled, free_space_bytes = telemetry_vals[1]
        telemetry = build_download_telemetry(free_space_bytes, dl_speed, up_speed, alt_speed_enabled)
        return torrents, telemetry


async def _list_transmission_torrents(cfg: _ConfiguredClient, timeout: float) -> list[dict[str, Any]]:
    torrents, _ = await _list_transmission_torrents_with_telemetry(cfg, timeout)
    return torrents
