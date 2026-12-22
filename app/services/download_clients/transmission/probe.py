import logging
import time
from typing import Any

import httpx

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
    _TransmissionSessionState,
)
from app.services.download_clients.transmission.rpc import _transmission_rpc_call_shared
from app.services.download_helpers import safe_non_negative_int

logger = logging.getLogger(__name__)

_TRANSMISSION_LABELS_CACHE_TTL_SECONDS = 30.0


async def _transmission_fetch_labels_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> list[str]:
    if time.monotonic() < state.labels_cached_until:
        return list(state.cached_labels)
    try:
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "torrent-get", "arguments": {"fields": ["labels"]}},
            state,
            timeout=timeout,
            deadline=deadline,
        )
        if response.status_code != 200:
            return []
        body = response.json()
        if not isinstance(body, dict) or body.get("result") != "success":
            return []
        torrents = body.get("arguments", {}).get("torrents", [])
        if not isinstance(torrents, list):
            return []
        labels: set[str] = set()
        for entry in torrents:
            if isinstance(entry, dict) and isinstance(entry.get("labels"), list):
                for lbl in entry["labels"]:
                    if isinstance(lbl, str) and lbl.strip():
                        labels.add(lbl.strip())
        sorted_labels = sorted(labels)
        state.cached_labels = sorted_labels
        state.labels_cached_until = time.monotonic() + _TRANSMISSION_LABELS_CACHE_TTL_SECONDS
        return list(sorted_labels)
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
                and time.monotonic() >= state.labels_cached_until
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
                            _transmission_fetch_labels_best_effort(client, cfg, state, remaining, deadline=deadline),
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
                        client, cfg, state, labels_remaining, deadline=deadline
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
