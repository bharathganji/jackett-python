import asyncio
import json
import time
from typing import Any

import httpx

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _get_or_create_qb_session_state,
    _remaining_budget,
    _run_primary_with_telemetry,
)
from app.services.download_clients.qbittorrent.auth import (
    _qb_ensure_authenticated,
    _qb_get_authed,
)
from app.services.download_clients.qbittorrent.sync_state import (
    _QB_JSON_ENCODE_OFFLOAD_MIN_ITEMS,
    _QB_SYNC_JSON_OFFLOAD_MIN_BYTES,
    _apply_full_sync_snapshot,
    _apply_incremental_sync_delta,
    _decode_sync_payload,
    _encode_torrents_response_json,
    _ensure_cached_sync_json,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    _ConfiguredClient,
    _QbSessionState,
    _QbSyncFlight,
)
from app.services.download_helpers import (
    build_download_telemetry,
    normalize_qb_torrent,
    safe_non_negative_int,
)

__all__ = [
    "_list_qb_torrents_json",
    "_list_qb_torrents_with_telemetry",
    "_qb_seed_sync_for_free_space_best_effort",
]


class _QbSyncUnavailableError(RuntimeError):
    """Internal signal that sync/maindata could not be applied when fallback is disabled."""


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
        free_space = safe_non_negative_int(payload.get("free_space_on_disk"))
        if free_space is not None:
            state.last_free_space_bytes = free_space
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


async def _list_qb_torrents_fallback(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    deadline: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    preserved_free_space = safe_non_negative_int(state.sync_server_state.get("free_space_on_disk"))
    if preserved_free_space is None:
        preserved_free_space = state.last_free_space_bytes
    if preserved_free_space is not None:
        state.last_free_space_bytes = preserved_free_space
    state.reset_sync_cache()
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
        if len(response.content) >= _QB_SYNC_JSON_OFFLOAD_MIN_BYTES:
            payload = await asyncio.to_thread(json.loads, response.content)
        else:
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
    free_space_bytes = state.last_free_space_bytes if state.last_free_space_bytes is not None else preserved_free_space
    telemetry = build_download_telemetry(free_space_bytes, dl_speed, up_speed, alt_speed_enabled)
    return torrents, telemetry


async def _fetch_sync_once(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    deadline: float,
) -> tuple[bool, bool]:
    """
    Perform one /api/v2/sync/maindata call and apply it to state.
    Returns (applied_ok, should_retry_full_rid0).
    """
    sent_rid = state.sync_rid if state.sync_initialized else 0
    auth_gen_before = state.generation
    sync_response = await _qb_get_authed(
        client, cfg, state, "/api/v2/sync/maindata", timeout, params={"rid": str(sent_rid)}, deadline=deadline
    )
    payload = await _decode_sync_payload(sync_response)
    if payload is None:
        return False, False

    full_update = bool(payload.get("full_update"))
    if state.generation != auth_gen_before and sent_rid != 0 and not full_update:
        state.reset_sync_cache()
        state.sync_auth_generation = state.generation
        return False, True

    if full_update or sent_rid == 0 or not state.sync_initialized:
        applied = await _apply_full_sync_snapshot(
            state,
            payload,
            offload=len(sync_response.content) >= _QB_SYNC_JSON_OFFLOAD_MIN_BYTES,
        )
        return applied, False

    if _apply_incremental_sync_delta(state, payload):
        return True, False

    state.reset_sync_cache()
    return False, True


async def _execute_qb_sync_flight(
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    clear_cookies: bool,
    encode_json: bool,
    allow_fallback: bool = True,
    deadline: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], bytes | None]:
    effective_deadline = deadline if deadline is not None else time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        if clear_cookies:
            client.cookies.clear()
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=effective_deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        if state.sync_auth_generation != state.generation:
            state.reset_sync_cache()
            state.sync_auth_generation = state.generation

        applied, retry_rid0 = await _fetch_sync_once(client, cfg, state, timeout, effective_deadline)
        if not applied and retry_rid0:
            applied, _ = await _fetch_sync_once(client, cfg, state, timeout, effective_deadline)

        if applied:
            torrents = list(state.sync_normalized_torrents.values())
            telemetry = dict(state.sync_telemetry)
            encoded = (
                await _ensure_cached_sync_json(state, cfg.id, torrents, telemetry)
                if encode_json
                else state.sync_cached_json
            )
            return torrents, telemetry, encoded

        if not allow_fallback:
            raise _QbSyncUnavailableError("qBittorrent sync/maindata unavailable")

        torrents, telemetry = await _list_qb_torrents_fallback(client, cfg, state, timeout, effective_deadline)
        return torrents, telemetry, None


async def _run_qb_fallback_only(
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    clear_cookies: bool,
    deadline: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], bytes | None]:
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        if clear_cookies:
            client.cookies.clear()
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)
        torrents, telemetry = await _list_qb_torrents_fallback(client, cfg, state, timeout, deadline)
        return torrents, telemetry, None


async def _run_qb_sync_singleflight(
    cfg: _ConfiguredClient,
    timeout: float,
    *,
    encode_json: bool,
    allow_fallback: bool = True,
    deadline: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], bytes | None]:
    effective_deadline = deadline if deadline is not None else time.monotonic() + timeout
    wait_timeout = _remaining_budget(effective_deadline, timeout)
    if wait_timeout is None:
        raise TimeoutError("Download client request timed out")

    state, switched = _get_or_create_qb_session_state(cfg)
    flight = state.sync_flight
    if flight is None or flight.task.done() or flight.task.cancelling() > 0:
        task = asyncio.create_task(
            _execute_qb_sync_flight(
                cfg,
                state,
                wait_timeout,
                clear_cookies=switched,
                encode_json=encode_json,
                allow_fallback=allow_fallback,
                deadline=effective_deadline,
            )
        )
        flight = _QbSyncFlight(task=task, waiters=0)
        state.sync_flight = flight

    flight.waiters += 1
    try:
        async with asyncio.timeout(wait_timeout):
            return await asyncio.shield(flight.task)
    except _QbSyncUnavailableError:
        if not allow_fallback:
            raise
        fallback_timeout = _remaining_budget(effective_deadline, timeout)
        if fallback_timeout is None:
            raise TimeoutError("Download client request timed out") from None
        return await _run_qb_fallback_only(
            cfg, state, fallback_timeout, clear_cookies=switched, deadline=effective_deadline
        )
    finally:
        flight.waiters -= 1
        should_cancel = flight.waiters <= 0 and not flight.task.done()
        if state.sync_flight is flight and (flight.task.done() or flight.waiters <= 0):
            state.sync_flight = None
        if should_cancel:
            flight.task.cancel()
            await asyncio.gather(flight.task, return_exceptions=True)


async def _qb_seed_sync_for_free_space_best_effort(
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> int | None:
    if state.last_free_space_bytes is not None:
        return state.last_free_space_bytes
    try:
        _, telemetry, _ = await _run_qb_sync_singleflight(
            cfg,
            timeout,
            encode_json=False,
            allow_fallback=False,
            deadline=deadline,
        )
        free_space = safe_non_negative_int(telemetry.get("free_space_bytes"))
        return free_space if free_space is not None else state.last_free_space_bytes
    except Exception:  # noqa: BLE001
        return None


async def _list_qb_torrents_with_telemetry(
    cfg: _ConfiguredClient,
    timeout: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    torrents, telemetry, _ = await _run_qb_sync_singleflight(cfg, timeout, encode_json=False)
    return torrents, telemetry


async def _list_qb_torrents_json(
    cfg: _ConfiguredClient,
    timeout: float,
) -> bytes:
    torrents, telemetry, encoded = await _run_qb_sync_singleflight(cfg, timeout, encode_json=True)
    if encoded is not None:
        return encoded
    if len(torrents) >= _QB_JSON_ENCODE_OFFLOAD_MIN_ITEMS:
        return await asyncio.to_thread(_encode_torrents_response_json, cfg.id, torrents, telemetry)
    return _encode_torrents_response_json(cfg.id, torrents, telemetry)
