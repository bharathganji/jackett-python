import asyncio
import logging
import time
from typing import Any

import httpx

from app.config import Settings
from app.services.download_clients.http import _decode_json_response, _remaining_budget
from app.services.download_clients.schemas import (
    _TRANSPORT_ERRORS,
    DownloadItemResult,
    _ConfiguredClient,
    _TransmissionSessionState,
)
from app.services.download_clients.transmission.rpc import _transmission_rpc_call_shared

logger = logging.getLogger(__name__)

_PendingLimitEntry = tuple[int, int | str, dict[str, Any]]


def _limit_args_group_key(limit_args: dict[str, Any]) -> tuple[tuple[str, type[Any], Any], ...]:
    return tuple((key, type(value), value) for key, value in sorted(limit_args.items()))


async def _apply_transmission_limits_rpc(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    ids: list[int | str],
    limit_args: dict[str, Any],
    settings: Settings,
    deadline: float,
    *,
    abort_event: asyncio.Event | None = None,
) -> str | None:
    limit_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
    if limit_timeout is None:
        return "Torrent queued, but applying per-torrent limits timed out"
    try:
        resp = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "torrent-set", "arguments": {"ids": ids, **limit_args}},
            state,
            timeout=limit_timeout,
            deadline=deadline,
        )
        if resp.status_code != 200:
            return f"Torrent queued, but applying per-torrent limits failed (HTTP {resp.status_code})"
        body = _decode_json_response(resp, "Invalid torrent-set response from Transmission")
        if not isinstance(body, dict) or body.get("result") != "success":
            return "Torrent queued, but Transmission rejected per-torrent limits"
        return None
    except _TRANSPORT_ERRORS as exc:
        if abort_event is not None:
            abort_event.set()
        logger.warning("Transmission post-add limit application failed (%s)", type(exc).__name__)
        return "Torrent queued, but applying per-torrent limits failed"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Transmission post-add limit application failed (%s)", type(exc).__name__)
        return "Torrent queued, but applying per-torrent limits failed"


async def _apply_transmission_post_add_limits_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    added_id: int | str | None,
    limit_args: dict[str, Any],
    settings: Settings,
    deadline: float,
    *,
    abort_event: asyncio.Event | None = None,
) -> str | None:
    if added_id is None:
        return "Torrent queued, but Transmission did not return an ID to apply per-torrent limits"
    return await _apply_transmission_limits_rpc(
        client, cfg, state, [added_id], limit_args, settings, deadline, abort_event=abort_event
    )


def _attach_queued_warning(
    results_by_index: dict[int, DownloadItemResult],
    item_index: int,
    warning: str,
) -> None:
    existing = results_by_index[item_index]
    results_by_index[item_index] = DownloadItemResult(
        index=existing.index,
        id=existing.id,
        title=existing.title,
        status="queued",
        error=warning,
    )


async def _retry_transmission_limit_group_per_item(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    group: list[_PendingLimitEntry],
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    submit_semaphore: asyncio.Semaphore,
    results_by_index: dict[int, DownloadItemResult],
) -> None:
    for item_index, added_id, item_limit_args in group:
        if abort_event.is_set():
            _attach_queued_warning(
                results_by_index, item_index, "Torrent queued, but applying per-torrent limits failed"
            )
            continue
        async with submit_semaphore:
            if abort_event.is_set():
                item_warning: str | None = "Torrent queued, but applying per-torrent limits failed"
            else:
                item_warning = await _apply_transmission_post_add_limits_best_effort(
                    client, cfg, state, added_id, item_limit_args, settings, deadline, abort_event=abort_event
                )
        if item_warning is not None:
            _attach_queued_warning(results_by_index, item_index, item_warning)


async def _flush_transmission_limit_group(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    group: list[_PendingLimitEntry],
    limit_args: dict[str, Any],
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    submit_semaphore: asyncio.Semaphore,
    results_by_index: dict[int, DownloadItemResult],
) -> None:
    if abort_event.is_set():
        for item_index, _, _ in group:
            _attach_queued_warning(
                results_by_index, item_index, "Torrent queued, but applying per-torrent limits failed"
            )
        return

    group_ids = [added_id for _, added_id, _ in group]
    async with submit_semaphore:
        if abort_event.is_set():
            warning: str | None = "Torrent queued, but applying per-torrent limits failed"
        else:
            warning = await _apply_transmission_limits_rpc(
                client, cfg, state, group_ids, limit_args, settings, deadline, abort_event=abort_event
            )
    if warning is None:
        return

    deadline_expired = warning == "Torrent queued, but applying per-torrent limits timed out" or (
        time.monotonic() >= deadline
    )
    if len(group) == 1 or deadline_expired or abort_event.is_set():
        for item_index, _, _ in group:
            _attach_queued_warning(results_by_index, item_index, warning)
        return

    await _retry_transmission_limit_group_per_item(
        client, cfg, state, group, settings, deadline, abort_event, submit_semaphore, results_by_index
    )


async def _flush_transmission_post_add_limits(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    pending_limits: list[_PendingLimitEntry],
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    submit_semaphore: asyncio.Semaphore,
    results_by_index: dict[int, DownloadItemResult],
) -> None:
    if not pending_limits:
        return
    grouped: dict[tuple[tuple[str, type[Any], Any], ...], tuple[dict[str, Any], list[_PendingLimitEntry]]] = {}
    for entry in pending_limits:
        _, _, limit_args = entry
        key = _limit_args_group_key(limit_args)
        bucket = grouped.get(key)
        if bucket is None:
            grouped[key] = (limit_args, [entry])
        else:
            bucket[1].append(entry)

    await asyncio.gather(
        *(
            _flush_transmission_limit_group(
                client,
                cfg,
                state,
                group,
                limit_args,
                settings,
                deadline,
                abort_event,
                submit_semaphore,
                results_by_index,
            )
            for limit_args, group in grouped.values()
        )
    )
