import asyncio
import logging
import time

import httpx

from app.config import Settings
from app.services.download_clients.http import (
    _acquire_download_http_client,
    _failed_item,
    _get_qb_session_state,
    _remaining_budget,
)
from app.services.download_clients.qbittorrent.actions import _qb_post_pause_or_resume
from app.services.download_clients.qbittorrent.auth import (
    _qb_ensure_authenticated,
    _qb_post_authed,
)
from app.services.download_clients.qbittorrent.batch_helpers import (
    _QB_HASH_CHUNK_SIZE,
    _group_prepared_qb_items,
    _mark_duplicates_and_claim,
    _partition_ready_and_fetch_items,
    _partition_upfront_qb_items,
    _qb_fetch_existing_hashes_best_effort,
    _record_ready_results,
)
from app.services.download_clients.qbittorrent.payload import (
    _parse_qb_add_response,
    _prepare_ready_magnet_item,
    _prepare_single_qb_item,
    _PreparedQbItem,
)
from app.services.download_clients.schemas import (
    _TRANSPORT_ERRORS,
    DownloadItemResult,
    _ConfiguredClient,
    _QbSessionState,
    _ValidatedItem,
)

logger = logging.getLogger(__name__)

__all__ = [
    "_QB_HASH_CHUNK_SIZE",
    "_qb_fetch_existing_hashes_best_effort",
    "_send_batch_qbittorrent",
]


_QB_FILE_PRIO_RETRY_DELAYS = (0.15, 0.3)


async def _qb_post_add(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    data: dict[str, str],
    files: dict[str, tuple[str, bytes, str]] | None,
    timeout: float,
    *,
    deadline: float | None = None,
) -> httpx.Response:
    return await _qb_post_authed(
        client, cfg, state, "/api/v2/torrents/add", data, timeout, files=files, deadline=deadline
    )


async def _qb_apply_unwanted_files_after_add(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    info_hash: str,
    unwanted_indices: tuple[int, ...],
    requested_paused: bool,
    settings: Settings,
    deadline: float,
) -> str | None:
    id_param = "|".join(str(idx) for idx in unwanted_indices)
    payload = {"hash": info_hash, "id": id_param, "priority": "0"}
    last_status = 0
    for attempt in range(len(_QB_FILE_PRIO_RETRY_DELAYS) + 1):
        prio_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if prio_timeout is None:
            return "Batch download deadline exceeded"
        resp = await _qb_post_authed(
            client, cfg, state, "/api/v2/torrents/filePrio", payload, prio_timeout, deadline=deadline
        )
        last_status = resp.status_code
        if resp.status_code == 200:
            break
        if resp.status_code not in (404, 409) or attempt >= len(_QB_FILE_PRIO_RETRY_DELAYS):
            return f"qBittorrent failed to apply file selection (HTTP {last_status})"
        remaining = deadline - time.monotonic()
        delay = _QB_FILE_PRIO_RETRY_DELAYS[attempt]
        if remaining <= delay:
            return "Batch download deadline exceeded"
        await asyncio.sleep(delay)

    if not requested_paused:
        resume_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if resume_timeout is None:
            return "Batch download deadline exceeded"
        resume_resp = await _qb_post_pause_or_resume(client, cfg, state, "resume", info_hash, resume_timeout, deadline)
        if resume_resp.status_code != 200:
            return f"qBittorrent failed to resume torrent after file selection (HTTP {resume_resp.status_code})"
    return None


async def _submit_prepared_qb_item(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    prepared: _PreparedQbItem,
    state: _QbSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    semaphore: asyncio.Semaphore,
) -> DownloadItemResult:
    item = prepared.item
    if prepared.early_result is not None:
        return prepared.early_result

    async with semaphore:
        if abort_event.is_set():
            return _failed_item(item, "qBittorrent is unreachable")

        client_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if client_timeout is None:
            return _failed_item(item, "Batch download deadline exceeded")

        assert prepared.data is not None
        try:
            response = await _qb_post_add(
                client, cfg, state, prepared.data, prepared.files, client_timeout, deadline=deadline
            )
            result = _parse_qb_add_response(item, response)
            if result.status == "queued" and item.unwanted_file_indices:
                if not prepared.resolved_hash:
                    return _failed_item(item, "Unable to resolve torrent info_hash for file selection")
                prio_err = await _qb_apply_unwanted_files_after_add(
                    client,
                    cfg,
                    state,
                    prepared.resolved_hash,
                    item.unwanted_file_indices,
                    prepared.requested_paused,
                    settings,
                    deadline,
                )
                if prio_err is not None:
                    return _failed_item(item, prio_err)
            return result
        except _TRANSPORT_ERRORS as exc:
            abort_event.set()
            logger.warning("qBittorrent transport failure; aborting remaining batch items (%s)", type(exc).__name__)
            return _failed_item(item, "Failed to connect to qBittorrent")
        except TimeoutError:
            return _failed_item(item, "Batch download deadline exceeded")
        except Exception as exc:  # noqa: BLE001
            logger.warning("qBittorrent item submission failed (%s)", type(exc).__name__)
            return _failed_item(item, "Failed to submit torrent to qBittorrent")


async def _submit_qb_item_group(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    group: list[_PreparedQbItem],
    state: _QbSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    semaphore: asyncio.Semaphore,
) -> list[DownloadItemResult]:
    group_results: list[DownloadItemResult] = []
    hash_queued = False
    for entry in group:
        if hash_queued:
            group_results.append(
                DownloadItemResult(
                    index=entry.item.index,
                    id=entry.item.id,
                    title=entry.item.title,
                    status="duplicate",
                )
            )
            continue
        result = await _submit_prepared_qb_item(client, cfg, entry, state, settings, deadline, abort_event, semaphore)
        group_results.append(result)
        if result.status == "queued":
            hash_queued = True
    return group_results


async def _preflight_unauthed_qb_reachability(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    items: list[_ValidatedItem],
    deadline: float,
    settings: Settings,
) -> list[DownloadItemResult] | None:
    reach_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
    if reach_timeout is None:
        return [_failed_item(item, "Batch download deadline exceeded") for item in items]
    try:
        await client.get(f"{cfg.url}/api/v2/app/version", timeout=reach_timeout)
    except _TRANSPORT_ERRORS as exc:
        logger.warning("qBittorrent transport failure before batch prepare (%s)", type(exc).__name__)
        return [_failed_item(item, "Failed to connect to qBittorrent") for item in items]
    return None


async def _submit_prepared_groups(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    ordered_prepared: list[_PreparedQbItem],
    state: _QbSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    semaphore: asyncio.Semaphore,
) -> list[DownloadItemResult]:
    if not ordered_prepared:
        return []
    groups = _group_prepared_qb_items(ordered_prepared)
    grouped_results = await asyncio.gather(
        *(
            _submit_qb_item_group(client, cfg, group, state, settings, deadline, abort_event, semaphore)
            for group in groups
        )
    )
    return [res for group_res in grouped_results for res in group_res]


async def _send_batch_qbittorrent(
    cfg: _ConfiguredClient,
    items: list[_ValidatedItem],
    category: str | None,
    tags: list[str],
    paused: bool,
    save_path: str | None,
    settings: Settings,
) -> list[DownloadItemResult]:
    concurrency = max(1, settings.DOWNLOAD_BATCH_CONCURRENCY)
    fetch_semaphore = asyncio.Semaphore(concurrency)
    submit_semaphore = asyncio.Semaphore(concurrency)
    deadline = time.monotonic() + settings.DOWNLOAD_BATCH_DEADLINE_SECONDS
    abort_event = asyncio.Event()

    try:
        async with _acquire_download_http_client(
            settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS, client_type="qbittorrent"
        ) as client:
            state = _get_qb_session_state(cfg, client)
            auth_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            if auth_timeout is None:
                return [_failed_item(item, "Batch download deadline exceeded") for item in items]
            if not await _qb_ensure_authenticated(client, cfg, state, auth_timeout):
                return [_failed_item(item, "Failed to authenticate with qBittorrent") for item in items]

            upfront_hashes = {item.info_hash for item in items if item.info_hash}
            info_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            existing_hashes = (
                await _qb_fetch_existing_hashes_best_effort(
                    client, cfg, state, info_timeout, upfront_hashes, concurrency=concurrency, deadline=deadline
                )
                if upfront_hashes and info_timeout is not None
                else set()
            )

            prepared_by_index, to_prepare = _partition_upfront_qb_items(items, existing_hashes)

            if not cfg.username and not cfg.password and not upfront_hashes and len(to_prepare) > 1:
                preflight_failed = await _preflight_unauthed_qb_reachability(client, cfg, items, deadline, settings)
                if preflight_failed is not None:
                    return preflight_failed

            ready_magnets, fetch_items, deferred_magnets = _partition_ready_and_fetch_items(to_prepare)
            ready_prepared = [
                _prepare_ready_magnet_item(item, category, tags, paused, save_path) for item in ready_magnets
            ]
            ready_hash_by_index = {p.item.index: p.resolved_hash for p in ready_prepared if p.resolved_hash}

            ready_results, fetched_prepared = await asyncio.gather(
                _submit_prepared_groups(
                    client, cfg, ready_prepared, state, settings, deadline, abort_event, submit_semaphore
                ),
                asyncio.gather(
                    *(
                        _prepare_single_qb_item(
                            item, category, tags, paused, save_path, settings, deadline, abort_event, fetch_semaphore
                        )
                        for item in fetch_items
                    )
                ),
            )

            results_by_index: dict[int, DownloadItemResult] = {
                idx: entry.early_result for idx, entry in prepared_by_index.items() if entry.early_result is not None
            }
            queued_hashes = _record_ready_results(ready_results, ready_hash_by_index, results_by_index)

            deferred_hashes = {
                p.resolved_hash
                for p in fetched_prepared
                if p.early_result is None
                and p.resolved_hash
                and p.resolved_hash not in upfront_hashes
                and p.resolved_hash not in queued_hashes
            }
            deferred_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            if deferred_hashes and deferred_timeout is not None:
                existing_hashes |= await _qb_fetch_existing_hashes_best_effort(
                    client, cfg, state, deferred_timeout, deferred_hashes, concurrency=concurrency, deadline=deadline
                )

            deferred_prepared = list(fetched_prepared) + [
                _prepare_ready_magnet_item(item, category, tags, paused, save_path) for item in deferred_magnets
            ]
            deferred_prepared.sort(key=lambda p: p.item.index)
            _mark_duplicates_and_claim(deferred_prepared, existing_hashes | queued_hashes)

            deferred_results = await _submit_prepared_groups(
                client, cfg, deferred_prepared, state, settings, deadline, abort_event, submit_semaphore
            )
            results_by_index.update({res.index: res for res in deferred_results})
            return [results_by_index[item.index] for item in items]
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent batch connection failed (%s)", type(exc).__name__)
        return [_failed_item(item, "Failed to connect to qBittorrent") for item in items]
