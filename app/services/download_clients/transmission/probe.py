import asyncio
import json
import logging
import time
from collections.abc import Callable, Coroutine
from typing import Any

import httpx

from app.config import get_settings
from app.services.download_clients.config import _client_info
from app.services.download_clients.http import (
    _acquire_download_http_client,
    _get_transmission_session_state,
    _remaining_budget,
    _run_primary_with_telemetry,
)
from app.services.download_clients.schemas import (
    _TRANSMISSION_LABELS_MIN_RPC,
    DownloadClientInfo,
    _ConfiguredClient,
    _LabelsFlight,
    _TransmissionSessionState,
)
from app.services.download_clients.sync_common import (
    SYNC_JSON_OFFLOAD_MIN_BYTES,
    run_bytes_offload,
)
from app.services.download_clients.transmission.rpc import _transmission_rpc_call_shared
from app.services.download_clients.transmission.sync_state import (
    _TRANSMISSION_LABELS_CACHE_TTL_SECONDS,
    _derive_sorted_labels_from_normalized,
)
from app.services.download_helpers import safe_non_negative_int

logger = logging.getLogger(__name__)


def _is_warm_sync_labels_fresh(state: _TransmissionSessionState, now: float) -> bool:
    return (
        state.sync_initialized
        and state.sync_last_updated_at > 0.0
        and (state.sync_session_id is None or state.sync_session_id == state.session_id)
        and (now - state.sync_last_updated_at) < _TRANSMISSION_LABELS_CACHE_TTL_SECONDS
    )


def _has_fresh_transmission_labels(state: _TransmissionSessionState, now: float | None = None) -> bool:
    current = time.monotonic() if now is None else now
    return current < state.labels_cached_until or _is_warm_sync_labels_fresh(state, current)


def _get_fresh_transmission_labels(state: _TransmissionSessionState, now: float | None = None) -> list[str] | None:
    current = time.monotonic() if now is None else now
    if current < state.labels_cached_until:
        return list(state.cached_labels)
    if _is_warm_sync_labels_fresh(state, current):
        sorted_labels = (
            sorted(state.sync_label_counts)
            if state.sync_label_counts or not state.sync_normalized_torrents
            else _derive_sorted_labels_from_normalized(state.sync_normalized_torrents)
        )
        state.cached_labels = sorted_labels
        state.labels_cached_until = state.sync_last_updated_at + _TRANSMISSION_LABELS_CACHE_TTL_SECONDS
        return list(sorted_labels)
    return None


def _decode_and_extract_transmission_labels(raw_bytes: bytes) -> list[str] | None:
    body = json.loads(raw_bytes)
    if not isinstance(body, dict) or body.get("result") != "success":
        return None
    raw_args = body.get("arguments")
    if not isinstance(raw_args, dict):
        return None
    torrents = raw_args.get("torrents", [])
    if not isinstance(torrents, list):
        return None
    labels: set[str] = set()
    for entry in torrents:
        if isinstance(entry, dict) and isinstance(entry.get("labels"), list):
            for lbl in entry["labels"]:
                if isinstance(lbl, str):
                    cleaned = lbl.strip()
                    if cleaned:
                        labels.add(cleaned)
    return sorted(labels)


async def _run_labels_singleflight(
    state: _TransmissionSessionState,
    coro_factory: Callable[[], Coroutine[Any, Any, list[str]]],
    wait_timeout: float,
) -> list[str]:
    """Coalesce concurrent Transmission label RPCs on state.labels_flight with timeout, shielding, and last-waiter cancel."""
    flight = state.labels_flight
    if flight is None or flight.task.done() or flight.task.cancelling() > 0:
        task = asyncio.create_task(coro_factory())
        flight = _LabelsFlight(task=task, waiters=0)
        state.labels_flight = flight

    flight.waiters += 1
    try:
        async with asyncio.timeout(wait_timeout):
            return list(await asyncio.shield(flight.task))
    finally:
        flight.waiters -= 1
        should_cancel = flight.waiters <= 0 and not flight.task.done()
        if state.labels_flight is flight and (flight.task.done() or flight.waiters <= 0):
            state.labels_flight = None
        if should_cancel:
            flight.task.cancel()
            await asyncio.gather(flight.task, return_exceptions=True)


async def _transmission_fetch_labels_rpc_once(
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
) -> list[str]:
    flight_timeout = max(timeout, get_settings().DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
    flight_deadline = time.monotonic() + flight_timeout
    try:
        async with _acquire_download_http_client(flight_timeout, client_type="transmission") as client:
            response = await _transmission_rpc_call_shared(
                client,
                cfg,
                {"method": "torrent-get", "arguments": {"fields": ["labels"]}},
                state,
                timeout=flight_timeout,
                deadline=flight_deadline,
            )
            if response.status_code != 200:
                return []
            sorted_labels = await run_bytes_offload(
                response.content,
                _decode_and_extract_transmission_labels,
                min_bytes=SYNC_JSON_OFFLOAD_MIN_BYTES,
            )
            if sorted_labels is None:
                return []
            state.cached_labels = sorted_labels
            state.labels_cached_until = time.monotonic() + _TRANSMISSION_LABELS_CACHE_TTL_SECONDS
            return list(sorted_labels)
    except Exception:  # noqa: BLE001
        return []


async def _transmission_fetch_labels_best_effort(
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> list[str]:
    fresh = _get_fresh_transmission_labels(state)
    if fresh is not None:
        return fresh
    wait_timeout = _remaining_budget(deadline, timeout) if deadline is not None else timeout
    if wait_timeout is None or wait_timeout <= 0.0:
        return []
    try:
        return await _run_labels_singleflight(
            state,
            lambda: _transmission_fetch_labels_rpc_once(cfg, state, timeout),
            wait_timeout,
        )
    except Exception:  # noqa: BLE001
        return []


def _parse_transmission_probe_session(
    response: httpx.Response,
    state: _TransmissionSessionState,
) -> tuple[bool, bool, str | None, int | None]:
    if response.status_code != 200:
        return False, False, None, None
    data = response.json()
    if not isinstance(data, dict) or data.get("result") != "success":
        return False, False, None, None
    raw_args = data.get("arguments")
    args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
    raw_rpc = args.get("rpc-version")
    rpc_version = raw_rpc if isinstance(raw_rpc, int) and not isinstance(raw_rpc, bool) else 0
    state.rpc_version = rpc_version
    supports_tags = rpc_version >= _TRANSMISSION_LABELS_MIN_RPC
    raw_download_dir = args.get("download-dir")
    default_save_path = (
        raw_download_dir.strip() if isinstance(raw_download_dir, str) and raw_download_dir.strip() else None
    )
    free_space_bytes = safe_non_negative_int(args.get("download-dir-free-space"))
    return True, supports_tags, default_save_path, free_space_bytes


async def _probe_transmission(cfg: _ConfiguredClient, timeout: float) -> DownloadClientInfo:
    deadline = time.monotonic() + timeout
    session_payload = {
        "method": "session-get",
        "arguments": {"fields": ["rpc-version", "download-dir", "download-dir-free-space"]},
    }
    try:
        async with _acquire_download_http_client(timeout, client_type="transmission") as client:
            state = _get_transmission_session_state(cfg)
            warm_parallel = (
                state.session_id is not None
                and state.rpc_version is not None
                and state.rpc_version >= _TRANSMISSION_LABELS_MIN_RPC
                and not _has_fresh_transmission_labels(state)
            )
            if warm_parallel:
                remaining = _remaining_budget(deadline, timeout)
                if remaining is None:
                    return _client_info(cfg, reachable=False, categories=[])
                response, (gathered_labels,) = await _run_primary_with_telemetry(
                    _transmission_rpc_call_shared(
                        client, cfg, session_payload, state, timeout=remaining, deadline=deadline
                    ),
                    [
                        (
                            _transmission_fetch_labels_best_effort(cfg, state, remaining, deadline=deadline),
                            [],
                        )
                    ],
                    deadline=deadline,
                )
                reachable, supports_tags, default_save_path, free_space_bytes = _parse_transmission_probe_session(
                    response, state
                )
                if not reachable:
                    return _client_info(cfg, reachable=False, categories=[])
                available_tags = gathered_labels if supports_tags else []
            else:
                remaining = _remaining_budget(deadline, timeout)
                if remaining is None:
                    return _client_info(cfg, reachable=False, categories=[])
                response = await _transmission_rpc_call_shared(
                    client, cfg, session_payload, state, timeout=remaining, deadline=deadline
                )
                reachable, supports_tags, default_save_path, free_space_bytes = _parse_transmission_probe_session(
                    response, state
                )
                if not reachable:
                    return _client_info(cfg, reachable=False, categories=[])
                labels_remaining = _remaining_budget(deadline, timeout)
                if supports_tags and labels_remaining is not None:
                    available_tags = await _transmission_fetch_labels_best_effort(
                        cfg, state, labels_remaining, deadline=deadline
                    )
                else:
                    available_tags = []

            return _client_info(
                cfg,
                reachable=True,
                categories=[],
                available_tags=available_tags,
                default_save_path=default_save_path,
                free_space_bytes=free_space_bytes,
                supports_tags=supports_tags,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Transmission probe failed (%s)", type(exc).__name__)
        return _client_info(cfg, reachable=False, categories=[])


async def _transmission_supports_labels(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> bool:
    if state.rpc_version is not None:
        return state.rpc_version >= _TRANSMISSION_LABELS_MIN_RPC
    try:
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "session-get", "arguments": {"fields": ["rpc-version"]}},
            state,
            timeout=timeout,
            deadline=deadline,
        )
        if response.status_code != 200:
            return False
        body = response.json()
        if not isinstance(body, dict) or body.get("result") != "success":
            return False
        raw_args = body.get("arguments")
        if not isinstance(raw_args, dict):
            return False
        raw_rpc = raw_args.get("rpc-version")
        if not isinstance(raw_rpc, int) or isinstance(raw_rpc, bool) or raw_rpc <= 0:
            return False
        state.rpc_version = raw_rpc
        return raw_rpc >= _TRANSMISSION_LABELS_MIN_RPC
    except Exception:  # noqa: BLE001
        return False
