import asyncio
import time
from collections.abc import Coroutine
from typing import Any, Literal

import httpx

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _acquire_lock_with_deadline,
    _decode_json_response,
    _get_qb_session_state,
)
from app.services.download_clients.qbittorrent.auth import (
    _qb_ensure_authenticated,
    _qb_get_authed,
    _qb_post_authed,
)
from app.services.download_clients.qbittorrent.payload import (
    _build_qb_limit_coroutines,
    _group_qb_partial_share_limits,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    TorrentAction,
    _ConfiguredClient,
    _QbSessionState,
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


async def _qb_post_pause_or_resume(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    action: Literal["pause", "resume"],
    hashes_param: str,
    timeout: float,
    deadline: float,
) -> httpx.Response:
    if action == "pause":
        v4_path, v5_path = "/api/v2/torrents/pause", "/api/v2/torrents/stop"
    else:
        v4_path, v5_path = "/api/v2/torrents/resume", "/api/v2/torrents/start"

    if state.use_v5_action_endpoints:
        primary_path, fallback_path, fallback_is_v5 = v5_path, v4_path, False
    else:
        primary_path, fallback_path, fallback_is_v5 = v4_path, v5_path, True

    response = await _qb_post_authed(
        client, cfg, state, primary_path, {"hashes": hashes_param}, timeout, deadline=deadline
    )
    if response.status_code == 404:
        response = await _qb_post_authed(
            client, cfg, state, fallback_path, {"hashes": hashes_param}, timeout, deadline=deadline
        )
        if response.status_code == 200:
            state.use_v5_action_endpoints = fallback_is_v5
    return response


_QB_SIMPLE_ACTION_PATHS: dict[str, str] = {
    "recheck": "/api/v2/torrents/recheck",
    "reannounce": "/api/v2/torrents/reannounce",
    "top_prio": "/api/v2/torrents/topPrio",
    "toggle_sequential": "/api/v2/torrents/toggleSequentialDownload",
    "toggle_first_last_prio": "/api/v2/torrents/toggleFirstLastPiecePrio",
}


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
        elif action in _QB_SIMPLE_ACTION_PATHS:
            response = await _qb_post_authed(
                client,
                cfg,
                state,
                _QB_SIMPLE_ACTION_PATHS[action],
                {"hashes": hashes_param},
                timeout,
                deadline=deadline,
            )
        elif action in ("pause", "resume"):
            response = await _qb_post_pause_or_resume(client, cfg, state, action, hashes_param, timeout, deadline)
        else:
            raise DownloadClientUpstreamError(f"Unsupported qBittorrent action: {action}", status_code=400)

        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"qBittorrent rejected {action} action (HTTP {response.status_code})",
                status_code=502,
            )


async def _qb_post_metadata_step(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    path: str,
    data: dict[str, str],
    step_name: str,
    timeout: float,
    deadline: float,
) -> None:
    response = await _qb_post_authed(client, cfg, state, path, data, timeout, deadline=deadline)
    if response.status_code != 200:
        raise DownloadClientUpstreamError(
            f"qBittorrent rejected {step_name} update (HTTP {response.status_code})",
            status_code=502,
        )


async def _run_chained_steps(steps: list[Coroutine[Any, Any, None]]) -> None:
    for step in steps:
        await step


async def _resolve_qb_partial_share_limit_groups(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    hashes: list[str],
    hashes_param: str,
    *,
    ratio_limit: float | None,
    seeding_time_limit: int | None,
    timeout: float,
    deadline: float,
) -> list[tuple[str, float, int]]:
    response = await _qb_get_authed(
        client,
        cfg,
        state,
        "/api/v2/torrents/info",
        timeout,
        params={"hashes": hashes_param},
        deadline=deadline,
    )
    if response.status_code != 200:
        raise DownloadClientUpstreamError(
            f"qBittorrent returned HTTP {response.status_code} while reading share limits",
            status_code=502,
        )
    raw_torrents = _decode_json_response(response, "Invalid torrent info response from qBittorrent")
    return _group_qb_partial_share_limits(
        hashes, raw_torrents, ratio_limit=ratio_limit, seeding_time_limit=seeding_time_limit
    )


def _build_qb_metadata_coroutines(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    hashes_param: str,
    *,
    category: str | None,
    add_tags: list[str] | None,
    remove_tags: list[str] | None,
    save_path: str | None,
    ratio_limit: float | None,
    seeding_time_limit: int | None,
    download_limit: int | None,
    upload_limit: int | None,
    timeout: float,
    deadline: float,
    share_limit_groups: list[tuple[str, float, int]] | None = None,
) -> list[Coroutine[Any, Any, None]]:
    coros: list[Coroutine[Any, Any, None]] = []

    def _step(path: str, data: dict[str, str], name: str) -> Coroutine[Any, Any, None]:
        return _qb_post_metadata_step(client, cfg, state, path, data, name, timeout, deadline)

    cat_loc_steps: list[Coroutine[Any, Any, None]] = []
    if category is not None:
        cat_loc_steps.append(
            _step("/api/v2/torrents/setCategory", {"hashes": hashes_param, "category": category}, "category")
        )
    if save_path is not None:
        cat_loc_steps.append(
            _step("/api/v2/torrents/setLocation", {"hashes": hashes_param, "location": save_path}, "save_path")
        )
    if len(cat_loc_steps) == 1:
        coros.append(cat_loc_steps[0])
    elif len(cat_loc_steps) > 1:
        coros.append(_run_chained_steps(cat_loc_steps))

    if add_tags and remove_tags and (set(add_tags) & set(remove_tags)):
        coros.append(
            _run_chained_steps(
                [
                    _step("/api/v2/torrents/addTags", {"hashes": hashes_param, "tags": ",".join(add_tags)}, "add_tags"),
                    _step(
                        "/api/v2/torrents/removeTags",
                        {"hashes": hashes_param, "tags": ",".join(remove_tags)},
                        "remove_tags",
                    ),
                ]
            )
        )
    else:
        if add_tags:
            coros.append(
                _step("/api/v2/torrents/addTags", {"hashes": hashes_param, "tags": ",".join(add_tags)}, "add_tags")
            )
        if remove_tags:
            coros.append(
                _step(
                    "/api/v2/torrents/removeTags",
                    {"hashes": hashes_param, "tags": ",".join(remove_tags)},
                    "remove_tags",
                )
            )

    coros.extend(
        _build_qb_limit_coroutines(
            _step,
            hashes_param,
            ratio_limit=ratio_limit,
            seeding_time_limit=seeding_time_limit,
            download_limit=download_limit,
            upload_limit=upload_limit,
            share_limit_groups=share_limit_groups,
        )
    )
    return coros


async def _qb_update_metadata(
    cfg: _ConfiguredClient,
    hashes: list[str],
    *,
    category: str | None,
    add_tags: list[str] | None,
    remove_tags: list[str] | None,
    save_path: str | None,
    ratio_limit: float | None = None,
    seeding_time_limit: int | None = None,
    download_limit: int | None = None,
    upload_limit: int | None = None,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    hashes_param = "|".join(hashes)
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        share_limit_groups: list[tuple[str, float, int]] | None = None
        if (ratio_limit is None) != (seeding_time_limit is None):
            share_limit_groups = await _resolve_qb_partial_share_limit_groups(
                client,
                cfg,
                state,
                hashes,
                hashes_param,
                ratio_limit=ratio_limit,
                seeding_time_limit=seeding_time_limit,
                timeout=timeout,
                deadline=deadline,
            )

        coros = _build_qb_metadata_coroutines(
            client,
            cfg,
            state,
            hashes_param,
            category=category,
            add_tags=add_tags,
            remove_tags=remove_tags,
            save_path=save_path,
            ratio_limit=ratio_limit,
            seeding_time_limit=seeding_time_limit,
            download_limit=download_limit,
            upload_limit=upload_limit,
            timeout=timeout,
            deadline=deadline,
            share_limit_groups=share_limit_groups,
        )
        if len(coros) == 1:
            await coros[0]
            return
        if len(coros) > 1:
            results = await asyncio.gather(*coros, return_exceptions=True)
            for res in results:
                if isinstance(res, BaseException):
                    raise res
