import asyncio
import time
from typing import Any

import httpx

from app.services.download_clients.http import (
    _acquire_download_http_client,
    _acquire_lock_with_deadline,
    _cancel_and_await_tasks,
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
from app.services.download_clients.transmission.limits import _build_transmission_limit_arguments
from app.services.download_clients.transmission.probe import _transmission_supports_labels
from app.services.download_clients.transmission.rpc import _transmission_rpc_call_shared

__all__ = [
    "_build_transmission_limit_arguments",
    "_transmission_perform_action",
    "_transmission_set_speed_limit",
    "_transmission_update_metadata",
]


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
            state.invalidate_session_telemetry()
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
    if action == "toggle_first_last_prio":
        raise DownloadItemValidationError("First/last piece priority toggle is not supported by Transmission")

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
        state.reset_sync_cache()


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


def _group_hashes_by_merged_labels(
    hashes: list[str],
    existing_by_hash: dict[str, object],
    add_tags: list[str] | None,
    remove_tags: list[str] | None,
) -> list[tuple[list[str], list[str]]]:
    groups: dict[tuple[str, ...], list[str]] = {}
    for torrent_hash in hashes:
        updated_labels = _merge_transmission_labels(existing_by_hash.get(torrent_hash), add_tags, remove_tags)
        key = tuple(updated_labels)
        bucket = groups.get(key)
        if bucket is None:
            bucket = []
            groups[key] = bucket
        bucket.append(torrent_hash)
    return [(group_hashes, list(label_tuple)) for label_tuple, group_hashes in groups.items()]


async def _prepare_transmission_label_groups(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    hashes: list[str],
    add_tags: list[str] | None,
    remove_tags: list[str] | None,
    timeout: float,
    deadline: float,
) -> list[tuple[list[str], list[str]]]:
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

    return _group_hashes_by_merged_labels(hashes, existing_by_hash, add_tags, remove_tags)


async def _dispatch_transmission_write_rpcs(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    write_specs: list[tuple[dict[str, Any], str]],
    timeout: float,
    deadline: float,
    concurrency: int,
) -> None:
    if not write_specs:
        return
    if len(write_specs) == 1:
        payload, label = write_specs[0]
        await _transmission_rpc_expect_success(client, cfg, payload, state, label, timeout, deadline)
        return

    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _run_one(payload: dict[str, Any], label: str) -> None:
        async with semaphore:
            await _transmission_rpc_expect_success(client, cfg, payload, state, label, timeout, deadline)

    tasks = [asyncio.create_task(_run_one(payload, label)) for payload, label in write_specs]
    try:
        pending: set[asyncio.Task[None]] = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_EXCEPTION)
            for finished in done:
                exc = finished.exception()
                if exc is not None:
                    await _cancel_and_await_tasks(tasks)
                    raise exc
    except BaseException:
        await _cancel_and_await_tasks(tasks)
        raise


async def _transmission_update_labels(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    hashes: list[str],
    add_tags: list[str] | None,
    remove_tags: list[str] | None,
    timeout: float,
    deadline: float,
    *,
    concurrency: int = 5,
) -> None:
    label_groups = await _prepare_transmission_label_groups(
        client, cfg, state, hashes, add_tags, remove_tags, timeout, deadline
    )
    write_specs: list[tuple[dict[str, Any], str]] = [
        (
            {"method": "torrent-set", "arguments": {"ids": group_hashes, "labels": updated_labels}},
            "torrent-set labels",
        )
        for group_hashes, updated_labels in label_groups
    ]
    try:
        await _dispatch_transmission_write_rpcs(client, cfg, state, write_specs, timeout, deadline, concurrency)
    finally:
        state.labels_cached_until = 0.0


async def _transmission_update_metadata(
    cfg: _ConfiguredClient,
    hashes: list[str],
    *,
    add_tags: list[str] | None,
    remove_tags: list[str] | None,
    save_path: str | None,
    ratio_limit: float | None = None,
    seeding_time_limit: int | None = None,
    download_limit: int | None = None,
    upload_limit: int | None = None,
    timeout: float,
    concurrency: int = 5,
) -> None:
    deadline = time.monotonic() + timeout
    limit_args = _build_transmission_limit_arguments(
        ratio_limit=ratio_limit,
        seeding_time_limit=seeding_time_limit,
        download_limit=download_limit,
        upload_limit=upload_limit,
    )
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        write_specs: list[tuple[dict[str, Any], str]] = []
        attempted_labels = False

        if add_tags or remove_tags:
            label_groups = await _prepare_transmission_label_groups(
                client, cfg, state, hashes, add_tags, remove_tags, timeout, deadline
            )
            attempted_labels = True
            for group_hashes, updated_labels in label_groups:
                arguments: dict[str, Any] = {"ids": group_hashes, "labels": updated_labels, **limit_args}
                write_specs.append(({"method": "torrent-set", "arguments": arguments}, "torrent-set labels"))
        elif limit_args:
            write_specs.append(
                ({"method": "torrent-set", "arguments": {"ids": hashes, **limit_args}}, "torrent-set limits")
            )

        if save_path is not None:
            write_specs.append(
                (
                    {
                        "method": "torrent-set-location",
                        "arguments": {"ids": hashes, "location": save_path, "move": True},
                    },
                    "torrent-set-location",
                )
            )

        try:
            await _dispatch_transmission_write_rpcs(client, cfg, state, write_specs, timeout, deadline, concurrency)
        finally:
            if attempted_labels:
                state.labels_cached_until = 0.0
            state.reset_sync_cache()
