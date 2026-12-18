import time

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _acquire_lock_with_deadline,
    _get_qb_session_state,
)
from app.services.download_clients.qbittorrent.auth import (
    _qb_ensure_authenticated,
    _qb_get_authed,
    _qb_post_authed,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    TorrentAction,
    _ConfiguredClient,
)


async def _qb_set_speed_limit(
    cfg: _ConfiguredClient,
    alt_speed_enabled: bool | None,
    timeout: float,
) -> bool:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        async with _acquire_lock_with_deadline(state.speed_limit_lock, deadline, timeout):
            mode_resp = await _qb_get_authed(
                client, cfg, state, "/api/v2/transfer/speedLimitsMode", timeout, deadline=deadline
            )
            if mode_resp.status_code != 200 or mode_resp.text.strip() not in ("0", "1"):
                raise DownloadClientUpstreamError("Failed to query qBittorrent speed limit mode", status_code=502)
            current_enabled = mode_resp.text.strip() == "1"

            target_enabled = (not current_enabled) if alt_speed_enabled is None else alt_speed_enabled
            if target_enabled != current_enabled:
                toggle_resp = await _qb_post_authed(
                    client,
                    cfg,
                    state,
                    "/api/v2/transfer/toggleSpeedLimitsMode",
                    {},
                    timeout,
                    deadline=deadline,
                )
                if toggle_resp.status_code != 200:
                    raise DownloadClientUpstreamError(
                        f"qBittorrent rejected speed-limit toggle (HTTP {toggle_resp.status_code})",
                        status_code=502,
                    )
            return target_enabled


async def _qb_perform_action(
    cfg: _ConfiguredClient,
    action: TorrentAction,
    hashes: list[str],
    delete_files: bool,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    hashes_param = "|".join(hashes)
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        if action == "remove":
            response = await _qb_post_authed(
                client,
                cfg,
                state,
                "/api/v2/torrents/delete",
                {"hashes": hashes_param, "deleteFiles": "true" if delete_files else "false"},
                timeout,
                deadline=deadline,
            )
        elif action == "pause":
            response = await _qb_post_authed(
                client, cfg, state, "/api/v2/torrents/pause", {"hashes": hashes_param}, timeout, deadline=deadline
            )
            if response.status_code == 404:
                response = await _qb_post_authed(
                    client, cfg, state, "/api/v2/torrents/stop", {"hashes": hashes_param}, timeout, deadline=deadline
                )
        elif action == "recheck":
            response = await _qb_post_authed(
                client, cfg, state, "/api/v2/torrents/recheck", {"hashes": hashes_param}, timeout, deadline=deadline
            )
        else:
            response = await _qb_post_authed(
                client, cfg, state, "/api/v2/torrents/resume", {"hashes": hashes_param}, timeout, deadline=deadline
            )
            if response.status_code == 404:
                response = await _qb_post_authed(
                    client, cfg, state, "/api/v2/torrents/start", {"hashes": hashes_param}, timeout, deadline=deadline
                )

        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"qBittorrent rejected {action} action (HTTP {response.status_code})",
                status_code=502,
            )
