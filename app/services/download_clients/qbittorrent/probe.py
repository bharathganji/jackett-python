import logging
import time
from typing import Any

import httpx

from app.services.download_clients.config import _client_info
from app.services.download_clients.http import (
    _acquire_download_http_client,
    _get_qb_session_state,
    _remaining_budget,
    _run_primary_with_telemetry,
)
from app.services.download_clients.qbittorrent.auth import (
    _qb_ensure_authenticated,
    _qb_get_authed,
)
from app.services.download_clients.schemas import (
    DownloadClientInfo,
    _ConfiguredClient,
    _QbSessionState,
)
from app.services.download_helpers import safe_non_negative_int

logger = logging.getLogger(__name__)


def _extract_qb_category_save_paths(payload: Any) -> tuple[list[str], dict[str, str]]:
    if not isinstance(payload, dict):
        return [], {}
    categories = sorted(payload.keys())
    save_paths: dict[str, str] = {}
    for key in categories:
        entry = payload.get(key)
        if isinstance(entry, dict):
            raw_path = entry.get("savePath")
            if isinstance(raw_path, str) and raw_path.strip():
                save_paths[key] = raw_path.strip()
    return categories, save_paths


async def _qb_fetch_tags_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> list[str]:
    try:
        response = await _qb_get_authed(client, cfg, state, "/api/v2/torrents/tags", timeout, deadline=deadline)
        if response.status_code != 200:
            return []
        raw = response.json()
        if not isinstance(raw, list):
            return []
        return sorted({t.strip() for t in raw if isinstance(t, str) and t.strip()})
    except Exception:  # noqa: BLE001
        return []


async def _qb_fetch_default_save_path_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> str | None:
    try:
        response = await _qb_get_authed(client, cfg, state, "/api/v2/app/defaultSavePath", timeout, deadline=deadline)
        if response.status_code != 200:
            return None
        text = response.text.strip()
        return text or None
    except Exception:  # noqa: BLE001
        return None


async def _qb_fetch_free_space_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> int | None:
    if state.last_free_space_bytes is not None:
        return state.last_free_space_bytes
    try:
        response = await _qb_get_authed(
            client,
            cfg,
            state,
            "/api/v2/sync/maindata",
            timeout,
            params={"rid": "0"},
            deadline=deadline,
        )
        if response.status_code != 200:
            return None
        payload = response.json()
        if not isinstance(payload, dict):
            return None
        server_state = payload.get("server_state")
        if not isinstance(server_state, dict):
            return None
        free_space = safe_non_negative_int(server_state.get("free_space_on_disk"))
        if free_space is not None:
            state.last_free_space_bytes = free_space
        return free_space
    except Exception:  # noqa: BLE001
        return None


async def _probe_qbittorrent(cfg: _ConfiguredClient, timeout: float) -> DownloadClientInfo:
    deadline = time.monotonic() + timeout
    try:
        async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
            state = _get_qb_session_state(cfg, client)
            auth_remaining = _remaining_budget(deadline, timeout)
            if auth_remaining is None:
                return _client_info(cfg, reachable=False, categories=[])
            if not await _qb_ensure_authenticated(client, cfg, state, auth_remaining, deadline=deadline):
                return _client_info(cfg, reachable=False, categories=[])

            meta_remaining = _remaining_budget(deadline, timeout)
            if meta_remaining is None:
                return _client_info(cfg, reachable=False, categories=[])

            response, telemetry = await _run_primary_with_telemetry(
                _qb_get_authed(client, cfg, state, "/api/v2/torrents/categories", meta_remaining, deadline=deadline),
                [
                    (_qb_fetch_tags_best_effort(client, cfg, state, meta_remaining, deadline=deadline), []),
                    (
                        _qb_fetch_default_save_path_best_effort(client, cfg, state, meta_remaining, deadline=deadline),
                        None,
                    ),
                    (
                        _qb_fetch_free_space_best_effort(client, cfg, state, meta_remaining, deadline=deadline),
                        None,
                    ),
                ],
                deadline=deadline,
            )
            available_tags, default_save_path, free_space_bytes = telemetry[0], telemetry[1], telemetry[2]
            if response.status_code != 200:
                return _client_info(cfg, reachable=False, categories=[])

            categories, category_save_paths = _extract_qb_category_save_paths(response.json())
            return _client_info(
                cfg,
                reachable=True,
                categories=categories,
                category_save_paths=category_save_paths,
                available_tags=available_tags,
                default_save_path=default_save_path,
                free_space_bytes=free_space_bytes,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent probe failed (%s)", type(exc).__name__)
        return _client_info(cfg, reachable=False, categories=[])
