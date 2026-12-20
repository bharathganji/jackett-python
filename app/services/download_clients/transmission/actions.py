import time
from typing import Any

import httpx

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _acquire_lock_with_deadline,
    _decode_json_response,
    _get_transmission_session_state,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    DownloadItemValidationError,
    TorrentAction,
    _ConfiguredClient,
    _TransmissionSessionState,
)
from app.services.download_clients.transmission.probe import _transmission_supports_labels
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
                get_body = _decode_json_response(get_resp, "Invalid speed limit response from Transmission")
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
            set_body = _decode_json_response(set_resp, "Invalid speed limit update response from Transmission")
            if not isinstance(set_body, dict) or set_body.get("result") != "success":
                raise DownloadClientUpstreamError("Transmission rejected session-set request", status_code=502)
            return target_enabled


_TRANSMISSION_SIMPLE_ACTION_METHODS: dict[str, str] = {
    "pause": "torrent-stop",
    "resume": "torrent-start",
    "recheck": "torrent-verify",
    "reannounce": "torrent-reannounce",
    "top_prio": "queue-move-top",
}


async def _transmission_rpc_expect_success(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    payload: dict[str, Any],
    state: _TransmissionSessionState,
    action_label: str,
    timeout: float,
    deadline: float,
) -> dict[str, Any]:
    response = await _transmission_rpc_call_shared(client, cfg, payload, state, timeout=timeout, deadline=deadline)
    if response.status_code != 200:
        raise DownloadClientUpstreamError(
            f"Transmission returned HTTP {response.status_code} for {action_label}",
            status_code=502,
        )
    body = _decode_json_response(response, f"Invalid {action_label} response from Transmission")
    if not isinstance(body, dict) or body.get("result") != "success":
        raise DownloadClientUpstreamError(f"Transmission rejected {action_label}", status_code=502)
    return body


async def _transmission_perform_action(
    cfg: _ConfiguredClient,
    action: TorrentAction,
    hashes: list[str],
    delete_files: bool,
    timeout: float,
) -> None:
    if action == "toggle_sequential":
        raise DownloadItemValidationError("Sequential download toggle is not supported by Transmission")

    deadline = time.monotonic() + timeout
    if action in _TRANSMISSION_SIMPLE_ACTION_METHODS:
        payload: dict[str, Any] = {
            "method": _TRANSMISSION_SIMPLE_ACTION_METHODS[action],
            "arguments": {"ids": hashes},
        }
    else:
        payload = {"method": "torrent-remove", "arguments": {"ids": hashes, "delete-local-data": delete_files}}

    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        await _transmission_rpc_expect_success(client, cfg, payload, state, f"{action} action", timeout, deadline)


def _merge_transmission_labels(
    existing_raw: object,
    add_tags: list[str] | None,
    remove_tags: list[str] | None,
) -> list[str]:
    remove_set = set(remove_tags or [])
    merged: list[str] = []
    seen: set[str] = set()
    if isinstance(existing_raw, list):
        for raw_label in existing_raw:
            if not isinstance(raw_label, str):
                continue
            cleaned = raw_label.strip()
            if cleaned and cleaned not in remove_set and cleaned not in seen:
                seen.add(cleaned)
                merged.append(cleaned)
    for tag in add_tags or []:
        if tag not in remove_set and tag not in seen:
            seen.add(tag)
            merged.append(tag)
    return merged


async def _transmission_update_labels(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    hashes: list[str],
    add_tags: list[str] | None,
    remove_tags: list[str] | None,
    timeout: float,
    deadline: float,
) -> None:
    supports_labels = await _transmission_supports_labels(client, cfg, state, timeout, deadline=deadline)
    if not supports_labels:
        raise DownloadItemValidationError("Transmission RPC version does not support labels (requires RPC >= 16)")

    get_body = await _transmission_rpc_expect_success(
        client,
        cfg,
        {"method": "torrent-get", "arguments": {"ids": hashes, "fields": ["hashString", "labels"]}},
        state,
        "torrent-get labels",
        timeout,
        deadline,
    )
    torrents = get_body.get("arguments", {}).get("torrents")
    if not isinstance(torrents, list):
        raise DownloadClientUpstreamError("Invalid torrent-get labels response from Transmission", status_code=502)

    existing_by_hash: dict[str, object] = {}
    for torrent in torrents:
        if not isinstance(torrent, dict):
            continue
        raw_hash = torrent.get("hashString")
        if isinstance(raw_hash, str) and raw_hash.strip():
            existing_by_hash[raw_hash.strip().lower()] = torrent.get("labels")

    for torrent_hash in hashes:
        updated_labels = _merge_transmission_labels(existing_by_hash.get(torrent_hash), add_tags, remove_tags)
        await _transmission_rpc_expect_success(
            client,
            cfg,
            {"method": "torrent-set", "arguments": {"ids": [torrent_hash], "labels": updated_labels}},
            state,
            "torrent-set labels",
            timeout,
            deadline,
        )
    state.labels_cached_until = 0.0


async def _transmission_update_metadata(
    cfg: _ConfiguredClient,
    hashes: list[str],
    *,
    add_tags: list[str] | None,
    remove_tags: list[str] | None,
    save_path: str | None,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        if add_tags or remove_tags:
            await _transmission_update_labels(client, cfg, state, hashes, add_tags, remove_tags, timeout, deadline)
        if save_path is not None:
            await _transmission_rpc_expect_success(
                client,
                cfg,
                {"method": "torrent-set-location", "arguments": {"ids": hashes, "location": save_path, "move": True}},
                state,
                "torrent-set-location",
                timeout,
                deadline,
            )
