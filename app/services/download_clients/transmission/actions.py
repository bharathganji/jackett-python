import time
from typing import Any

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _acquire_lock_with_deadline,
    _get_transmission_session_state,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    TorrentAction,
    _ConfiguredClient,
)
from app.services.download_clients.transmission.rpc import _transmission_rpc_call_shared


async def _transmission_set_speed_limit(
    cfg: _ConfiguredClient,
    alt_speed_enabled: bool | None,
    timeout: float,
) -> bool:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        async with _acquire_lock_with_deadline(state.speed_limit_lock, deadline, timeout):
            target_enabled = alt_speed_enabled
            if target_enabled is None:
                get_resp = await _transmission_rpc_call_shared(
                    client,
                    cfg,
                    {"method": "session-get", "arguments": {"fields": ["alt-speed-enabled"]}},
                    state,
                    timeout=timeout,
                    deadline=deadline,
                )
                if get_resp.status_code != 200:
                    raise DownloadClientUpstreamError(
                        f"Transmission returned HTTP {get_resp.status_code} while reading speed limit",
                        status_code=502,
                    )
                get_body = get_resp.json()
                if not isinstance(get_body, dict) or get_body.get("result") != "success":
                    raise DownloadClientUpstreamError("Transmission rejected session-get request", status_code=502)
                raw_current = get_body.get("arguments", {}).get("alt-speed-enabled")
                if not isinstance(raw_current, bool):
                    raise DownloadClientUpstreamError(
                        "Invalid alt-speed-enabled value from Transmission", status_code=502
                    )
                target_enabled = not raw_current

            set_resp = await _transmission_rpc_call_shared(
                client,
                cfg,
                {"method": "session-set", "arguments": {"alt-speed-enabled": target_enabled}},
                state,
                timeout=timeout,
                deadline=deadline,
            )
            if set_resp.status_code != 200:
                raise DownloadClientUpstreamError(
                    f"Transmission returned HTTP {set_resp.status_code} while setting speed limit",
                    status_code=502,
                )
            set_body = set_resp.json()
            if not isinstance(set_body, dict) or set_body.get("result") != "success":
                raise DownloadClientUpstreamError("Transmission rejected session-set request", status_code=502)
            return target_enabled


async def _transmission_perform_action(
    cfg: _ConfiguredClient,
    action: TorrentAction,
    hashes: list[str],
    delete_files: bool,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    if action == "pause":
        payload: dict[str, Any] = {"method": "torrent-stop", "arguments": {"ids": hashes}}
    elif action == "resume":
        payload = {"method": "torrent-start", "arguments": {"ids": hashes}}
    elif action == "recheck":
        payload = {"method": "torrent-verify", "arguments": {"ids": hashes}}
    else:
        payload = {"method": "torrent-remove", "arguments": {"ids": hashes, "delete-local-data": delete_files}}

    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        response = await _transmission_rpc_call_shared(client, cfg, payload, state, timeout=timeout, deadline=deadline)
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"Transmission returned HTTP {response.status_code} for {action} action",
                status_code=502,
            )
        body = response.json()
        if not isinstance(body, dict) or body.get("result") != "success":
            raise DownloadClientUpstreamError(f"Transmission rejected {action} action", status_code=502)
