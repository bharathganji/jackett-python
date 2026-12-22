import asyncio
import logging
import time
from typing import Any

import httpx

from app.config import Settings
from app.services.download_clients.http import (
    _acquire_download_http_client,
    _decode_json_response,
    _failed_item,
    _get_transmission_session_state,
    _remaining_budget,
)
from app.services.download_clients.schemas import (
    _TRANSPORT_ERRORS,
    DownloadClientUpstreamError,
    DownloadItemResult,
    _ConfiguredClient,
    _TransmissionSessionState,
    _ValidatedItem,
)
from app.services.download_clients.transmission.actions import _build_transmission_limit_arguments
from app.services.download_clients.transmission.batch_limits import (
    _apply_transmission_post_add_limits_best_effort,
    _flush_transmission_post_add_limits,
    _PendingLimitEntry,
)
from app.services.download_clients.transmission.probe import _transmission_supports_labels
from app.services.download_clients.transmission.rpc import (
    _b64encode_ascii,
    _transmission_rpc_call_shared,
)
from app.services.torrent_proxy import (
    TorrentFetchError,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    fetch_jackett_torrent,
)

logger = logging.getLogger(__name__)


async def _prepare_transmission_arguments(
    item: _ValidatedItem,
    paused: bool,
    labels: list[str],
    save_path: str | None,
    settings: Settings,
    fetch_timeout: float,
) -> dict[str, Any]:
    arguments: dict[str, Any] = {"paused": paused}
    if labels:
        arguments["labels"] = labels
    if save_path:
        arguments["download-dir"] = save_path
    if item.unwanted_file_indices:
        arguments["files-unwanted"] = list(item.unwanted_file_indices)

    if item.magnet_uri is not None:
        arguments["filename"] = item.magnet_uri
        return arguments

    assert item.download_url is not None
    fetched = await fetch_jackett_torrent(
        item.download_url,
        settings=settings,
        timeout_override=fetch_timeout,
    )
    if fetched.magnet_uri is not None:
        arguments["filename"] = fetched.magnet_uri
        return arguments

    assert fetched.torrent_bytes is not None
    if len(fetched.torrent_bytes) >= settings.TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES:
        arguments["metainfo"] = await asyncio.to_thread(_b64encode_ascii, fetched.torrent_bytes)
    else:
        arguments["metainfo"] = _b64encode_ascii(fetched.torrent_bytes)
    return arguments


def _parse_transmission_add_response(
    item: _ValidatedItem,
    response: httpx.Response,
) -> tuple[DownloadItemResult, int | str | None]:
    if response.status_code != 200:
        return _failed_item(item, f"Transmission RPC error (HTTP {response.status_code})"), None
    body = _decode_json_response(response, "Invalid torrent submission response from Transmission")
    if isinstance(body, dict) and body.get("result") == "success":
        resp_args = body.get("arguments")
        if isinstance(resp_args, dict) and "torrent-duplicate" in resp_args:
            return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="duplicate"), None
        added_id: int | str | None = None
        if isinstance(resp_args, dict):
            added_obj = resp_args.get("torrent-added")
            if isinstance(added_obj, dict):
                raw_id = added_obj.get("id")
                raw_hash = added_obj.get("hashString")
                if isinstance(raw_id, int) and not isinstance(raw_id, bool):
                    added_id = raw_id
                elif isinstance(raw_hash, str) and raw_hash.strip():
                    added_id = raw_hash.strip().lower()
        return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="queued"), added_id
    rpc_err = body.get("result") if isinstance(body, dict) else None
    return _failed_item(item, str(rpc_err) if rpc_err else "Transmission rejected torrent"), None


def _map_transmission_submit_exception(
    item: _ValidatedItem,
    exc: Exception,
    deadline: float,
    abort_event: asyncio.Event,
) -> DownloadItemResult:
    if isinstance(exc, (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError)):
        return _failed_item(item, str(exc))
    if isinstance(exc, DownloadClientUpstreamError):
        return _failed_item(item, str(exc))
    if isinstance(exc, _TRANSPORT_ERRORS):
        abort_event.set()
        logger.warning("Transmission transport failure; aborting remaining batch items (%s)", type(exc).__name__)
        return _failed_item(item, "Failed to connect to Transmission")
    if isinstance(exc, TimeoutError) or (isinstance(exc, httpx.TimeoutException) and time.monotonic() >= deadline):
        return _failed_item(item, "Batch download deadline exceeded")
    logger.warning("Transmission item submission failed (%s)", type(exc).__name__)
    return _failed_item(item, "Failed to submit torrent to Transmission")


async def _transmission_prepare_with_semaphore(
    item: _ValidatedItem,
    paused: bool,
    labels: list[str],
    save_path: str | None,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    fetch_semaphore: asyncio.Semaphore | None,
) -> dict[str, Any] | DownloadItemResult:
    if item.magnet_uri is None and fetch_semaphore is not None:
        async with fetch_semaphore:
            if abort_event.is_set():
                return _failed_item(item, "Transmission is unreachable")
            fetch_timeout = _remaining_budget(deadline, settings.TORRENT_PROXY_TIMEOUT_SECONDS)
            if fetch_timeout is None:
                return _failed_item(item, "Batch download deadline exceeded")
            return await _prepare_transmission_arguments(item, paused, labels, save_path, settings, fetch_timeout)
    fetch_timeout = _remaining_budget(deadline, settings.TORRENT_PROXY_TIMEOUT_SECONDS)
    if fetch_timeout is None:
        return _failed_item(item, "Batch download deadline exceeded")
    return await _prepare_transmission_arguments(item, paused, labels, save_path, settings, fetch_timeout)


async def _transmission_execute_add_rpc(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    item: _ValidatedItem,
    arguments: dict[str, Any],
    limit_args: dict[str, Any],
    state: _TransmissionSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    *,
    pending_limits: list[_PendingLimitEntry] | None = None,
) -> DownloadItemResult:
    if abort_event.is_set():
        return _failed_item(item, "Transmission is unreachable")
    client_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
    if client_timeout is None:
        return _failed_item(item, "Batch download deadline exceeded")
    response = await _transmission_rpc_call_shared(
        client,
        cfg,
        {"method": "torrent-add", "arguments": arguments},
        state,
        timeout=client_timeout,
        deadline=deadline,
    )
    result, added_id = _parse_transmission_add_response(item, response)
    if result.status == "queued" and limit_args:
        if added_id is None:
            return DownloadItemResult(
                index=result.index,
                id=result.id,
                title=result.title,
                status="queued",
                error="Torrent queued, but Transmission did not return an ID to apply per-torrent limits",
            )
        if pending_limits is not None:
            pending_limits.append((item.index, added_id, limit_args))
            return result
        warning = await _apply_transmission_post_add_limits_best_effort(
            client, cfg, state, added_id, limit_args, settings, deadline, abort_event=abort_event
        )
        if warning is not None:
            return DownloadItemResult(
                index=result.index, id=result.id, title=result.title, status="queued", error=warning
            )
    return result


async def _transmission_submit_item(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    item: _ValidatedItem,
    paused: bool,
    labels: list[str],
    save_path: str | None,
    state: _TransmissionSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    *,
    fetch_semaphore: asyncio.Semaphore | None = None,
    submit_semaphore: asyncio.Semaphore | None = None,
    pending_limits: list[_PendingLimitEntry] | None = None,
) -> DownloadItemResult:
    if abort_event.is_set():
        return _failed_item(item, "Transmission is unreachable")

    try:
        prepared = await _transmission_prepare_with_semaphore(
            item, paused, labels, save_path, settings, deadline, abort_event, fetch_semaphore
        )
        if isinstance(prepared, DownloadItemResult):
            return prepared

        limit_args = _build_transmission_limit_arguments(
            ratio_limit=item.ratio_limit,
            seeding_time_limit=item.seeding_time_limit,
            download_limit=item.download_limit,
            upload_limit=item.upload_limit,
        )
        if submit_semaphore is not None:
            async with submit_semaphore:
                return await _transmission_execute_add_rpc(
                    client,
                    cfg,
                    item,
                    prepared,
                    limit_args,
                    state,
                    settings,
                    deadline,
                    abort_event,
                    pending_limits=pending_limits,
                )
        return await _transmission_execute_add_rpc(
            client,
            cfg,
            item,
            prepared,
            limit_args,
            state,
            settings,
            deadline,
            abort_event,
            pending_limits=pending_limits,
        )
    except Exception as exc:  # noqa: BLE001
        return _map_transmission_submit_exception(item, exc, deadline, abort_event)


def _resolve_transmission_item_labels(item: _ValidatedItem, default_tags: list[str]) -> list[str]:
    raw_tags = list(item.tags) if item.tags is not None else default_tags
    return [tag.strip() for tag in raw_tags if tag.strip()]


async def _send_batch_transmission(
    cfg: _ConfiguredClient,
    items: list[_ValidatedItem],
    tags: list[str],
    paused: bool,
    save_path: str | None,
    settings: Settings,
) -> list[DownloadItemResult]:
    concurrency = max(1, settings.DOWNLOAD_BATCH_CONCURRENCY)
    fetch_semaphore = asyncio.Semaphore(concurrency)
    submit_semaphore = asyncio.Semaphore(concurrency)
    state = _get_transmission_session_state(cfg)
    deadline = time.monotonic() + settings.DOWNLOAD_BATCH_DEADLINE_SECONDS
    abort_event = asyncio.Event()
    per_item_labels = [_resolve_transmission_item_labels(item, tags) for item in items]
    any_labels = any(bool(labels) for labels in per_item_labels)
    pending_limits: list[_PendingLimitEntry] = []

    async def _submit_with_limits(
        client: httpx.AsyncClient,
        item: _ValidatedItem,
        item_labels: list[str],
    ) -> DownloadItemResult:
        item_paused = item.paused if item.paused is not None else paused
        item_save_path = item.save_path if item.save_path is not None else save_path
        return await _transmission_submit_item(
            client,
            cfg,
            item,
            item_paused,
            item_labels,
            item_save_path,
            state,
            settings,
            deadline,
            abort_event,
            fetch_semaphore=fetch_semaphore,
            submit_semaphore=submit_semaphore,
            pending_limits=pending_limits,
        )

    async with _acquire_download_http_client(
        settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS, client_type="transmission"
    ) as client:
        labels_supported = False
        if any_labels:
            probe_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            if probe_timeout is not None:
                labels_supported = await _transmission_supports_labels(
                    client, cfg, state, probe_timeout, deadline=deadline
                )

        if labels_supported:
            state.labels_cached_until = 0.0

        results = await asyncio.gather(
            *(
                _submit_with_limits(client, item, item_labels if labels_supported else [])
                for item, item_labels in zip(items, per_item_labels, strict=True)
            )
        )
        results_by_index = {res.index: res for res in results}
        await _flush_transmission_post_add_limits(
            client,
            cfg,
            state,
            pending_limits,
            settings,
            deadline,
            abort_event,
            submit_semaphore,
            results_by_index,
        )
        state.reset_sync_cache()
        return [results_by_index[item.index] for item in items]
