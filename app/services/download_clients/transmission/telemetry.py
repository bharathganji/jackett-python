import asyncio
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
    _TransmissionSyncFlight,
)
from app.services.download_clients.transmission.rpc import _transmission_rpc_call_shared
from app.services.download_clients.transmission.sync_state import (
    _TR_JSON_ENCODE_OFFLOAD_MIN_ITEMS,
    _TR_SYNC_JSON_OFFLOAD_MIN_BYTES,
    _TRANSMISSION_SESSION_TELEMETRY_TTL_SECONDS,
    _apply_tr_delta,
    _apply_tr_full_snapshot,
    _decode_tr_sync_body,
    _encode_tr_torrents_response_json,
    _ensure_cached_tr_sync_json,
    _should_force_tr_full_sync,
)
from app.services.download_helpers import (
    build_download_telemetry,
    safe_non_negative_int,
)

__all__ = [
    "_list_transmission_torrents_json",
    "_list_transmission_torrents_with_telemetry",
]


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


async def _transmission_fetch_and_cache_session_telemetry(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> tuple[bool | None, int | None]:
    alt_speed, free_space = await _transmission_fetch_session_telemetry_best_effort(
        client, cfg, state, timeout, deadline=deadline
    )
    if alt_speed is not None or free_space is not None:
        state.session_telemetry_alt_speed = alt_speed
        state.session_telemetry_free_space = free_space
        state.session_telemetry_cached_until = time.monotonic() + _TRANSMISSION_SESSION_TELEMETRY_TTL_SECONDS
    return alt_speed, free_space


def _build_tr_torrent_get_payload(*, recently_active: bool) -> dict[str, Any]:
    arguments: dict[str, Any] = {"fields": _TRANSMISSION_TORRENT_FIELDS}
    if recently_active:
        arguments["ids"] = "recently-active"
    return {"method": "torrent-get", "arguments": arguments}


def _raise_for_bad_tr_response(response: httpx.Response, body: dict[str, Any] | None) -> dict[str, Any]:
    if response.status_code != 200:
        raise DownloadClientUpstreamError(
            f"Transmission returned HTTP {response.status_code} while listing torrents",
            status_code=502,
        )
    if body is None:
        try:
            parsed = json.loads(response.content)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise DownloadClientUpstreamError(
                "Invalid torrent list response from Transmission", status_code=502
            ) from exc
        if not isinstance(parsed, dict) or parsed.get("result") != "success":
            raise DownloadClientUpstreamError("Transmission rejected torrent-get request", status_code=502)
        return parsed
    return body


async def _fetch_tr_full_snapshot(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    deadline: float,
    telemetry: dict[str, Any],
    *,
    synced_at: float,
) -> None:
    response = await _transmission_rpc_call_shared(
        client,
        cfg,
        _build_tr_torrent_get_payload(recently_active=False),
        state,
        timeout=timeout,
        deadline=deadline,
    )
    body = _raise_for_bad_tr_response(response, await _decode_tr_sync_body(response))
    raw_torrents = body.get("arguments", {}).get("torrents", [])
    if not isinstance(raw_torrents, list):
        raise DownloadClientUpstreamError("Invalid torrent list response from Transmission", status_code=502)
    await _apply_tr_full_snapshot(
        state,
        raw_torrents,
        telemetry,
        offload=len(response.content) >= _TR_SYNC_JSON_OFFLOAD_MIN_BYTES,
        synced_at=synced_at,
    )


async def _try_apply_tr_delta_response(
    response: httpx.Response,
    state: _TransmissionSessionState,
    session_id_before: str | None,
    telemetry: dict[str, Any],
    *,
    synced_at: float,
) -> bool:
    if state.session_id != session_id_before:
        return False
    body = await _decode_tr_sync_body(response)
    if body is None:
        return False
    args = body.get("arguments")
    if not isinstance(args, dict):
        return False
    raw_torrents = args.get("torrents")
    removed_ids = args.get("removed")
    if not isinstance(raw_torrents, list):
        return False
    if removed_ids is not None and not isinstance(removed_ids, list):
        return False
    _apply_tr_delta(state, raw_torrents, removed_ids, telemetry, synced_at=synced_at)
    return True


async def _execute_transmission_sync_flight(
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    encode_json: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], bytes | None]:
    poll_started_at = time.monotonic()
    deadline = poll_started_at + timeout
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        if state.sync_initialized and _should_force_tr_full_sync(state, poll_started_at):
            state.reset_sync_cache()

        use_delta = state.sync_initialized
        session_id_before = state.session_id
        session_cache_valid = poll_started_at < state.session_telemetry_cached_until

        telemetry_specs: list[tuple[Any, Any]] = [
            (_transmission_fetch_stats_best_effort(client, cfg, state, timeout, deadline=deadline), (None, None)),
        ]
        if not session_cache_valid:
            telemetry_specs.append(
                (
                    _transmission_fetch_and_cache_session_telemetry(client, cfg, state, timeout, deadline=deadline),
                    (None, None),
                )
            )

        response, telemetry_vals = await _run_primary_with_telemetry(
            _transmission_rpc_call_shared(
                client,
                cfg,
                _build_tr_torrent_get_payload(recently_active=use_delta),
                state,
                timeout=timeout,
                deadline=deadline,
            ),
            telemetry_specs,
            deadline=deadline,
        )

        dl_speed, up_speed = telemetry_vals[0]
        if session_cache_valid:
            alt_speed_enabled = state.session_telemetry_alt_speed
            free_space_bytes = state.session_telemetry_free_space
        else:
            alt_speed_enabled, free_space_bytes = telemetry_vals[1]
        telemetry = build_download_telemetry(free_space_bytes, dl_speed, up_speed, alt_speed_enabled)

        if use_delta:
            applied_delta = await _try_apply_tr_delta_response(
                response, state, session_id_before, telemetry, synced_at=poll_started_at
            )
            if not applied_delta:
                state.reset_sync_cache()
                await _fetch_tr_full_snapshot(
                    client, cfg, state, timeout, deadline, telemetry, synced_at=poll_started_at
                )
        else:
            body = _raise_for_bad_tr_response(response, await _decode_tr_sync_body(response))
            raw_torrents = body.get("arguments", {}).get("torrents", [])
            if not isinstance(raw_torrents, list):
                raise DownloadClientUpstreamError("Invalid torrent list response from Transmission", status_code=502)
            await _apply_tr_full_snapshot(
                state,
                raw_torrents,
                telemetry,
                offload=len(response.content) >= _TR_SYNC_JSON_OFFLOAD_MIN_BYTES,
                synced_at=poll_started_at,
            )

        torrents = list(state.sync_normalized_torrents.values())
        final_telemetry = dict(state.sync_telemetry)
        encoded = (
            await _ensure_cached_tr_sync_json(state, cfg.id, torrents, final_telemetry)
            if encode_json
            else state.sync_cached_json
        )
        return torrents, final_telemetry, encoded


async def _run_transmission_sync_singleflight(
    cfg: _ConfiguredClient,
    timeout: float,
    *,
    encode_json: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], bytes | None]:
    state = _get_transmission_session_state(cfg)
    flight = state.sync_flight
    if flight is None or flight.task.done() or flight.task.cancelling() > 0:
        task = asyncio.create_task(_execute_transmission_sync_flight(cfg, state, timeout, encode_json=encode_json))
        flight = _TransmissionSyncFlight(task=task, waiters=0)
        state.sync_flight = flight

    flight.waiters += 1
    try:
        async with asyncio.timeout(timeout):
            return await asyncio.shield(flight.task)
    finally:
        flight.waiters -= 1
        should_cancel = flight.waiters <= 0 and not flight.task.done()
        if state.sync_flight is flight and (flight.task.done() or flight.waiters <= 0):
            state.sync_flight = None
        if should_cancel:
            flight.task.cancel()
            await asyncio.gather(flight.task, return_exceptions=True)


async def _list_transmission_torrents_with_telemetry(
    cfg: _ConfiguredClient,
    timeout: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    torrents, telemetry, _ = await _run_transmission_sync_singleflight(cfg, timeout, encode_json=False)
    return torrents, telemetry


async def _list_transmission_torrents_json(
    cfg: _ConfiguredClient,
    timeout: float,
) -> bytes:
    torrents, telemetry, encoded = await _run_transmission_sync_singleflight(cfg, timeout, encode_json=True)
    if encoded is not None:
        return encoded
    if len(torrents) >= _TR_JSON_ENCODE_OFFLOAD_MIN_ITEMS:
        return await asyncio.to_thread(_encode_tr_torrents_response_json, cfg.id, torrents, telemetry)
    return _encode_tr_torrents_response_json(cfg.id, torrents, telemetry)
