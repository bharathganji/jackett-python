import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx

from app.config import Settings
from app.services.download_clients.http import _failed_item, _remaining_budget
from app.services.download_clients.qbittorrent.auth import _qb_post_authed
from app.services.download_clients.qbittorrent.batch_helpers import (
    _QB_HASH_CHUNK_SIZE,
    _group_prepared_qb_items,
    _qb_handle_post_add_file_selection,
    _qb_resume_after_file_selection,
    _qb_rollback_added_torrent,
)
from app.services.download_clients.qbittorrent.hash_coalescer import (
    _QB_HASH_COALESCE_WINDOW_SECONDS,
    _QbHashCheckCoalescer,
)
from app.services.download_clients.qbittorrent.payload import (
    _parse_qb_add_response,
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


_QbPostAddFn = Callable[..., Awaitable[httpx.Response]]

__all__ = [
    "_QB_HASH_COALESCE_WINDOW_SECONDS",
    "_QbBatchRunState",
    "_QbHashCheckCoalescer",
    "_flush_batched_resumes",
    "_preflight_unauthed_qb_reachability",
    "_qb_post_add",
    "_submit_prepared_groups",
    "_submit_prepared_qb_item",
]


@dataclass
class _QbBatchRunState:
    client: httpx.AsyncClient
    cfg: _ConfiguredClient
    session_state: _QbSessionState
    settings: Settings
    deadline: float
    abort_event: asyncio.Event
    fetch_semaphore: asyncio.Semaphore
    submit_semaphore: asyncio.Semaphore
    present_hashes: set[str]
    checked_hashes: set[str]
    post_add: _QbPostAddFn | None = None
    warm_sync_checked: bool = False
    hash_coalescer: _QbHashCheckCoalescer | None = None
    pending_resumes: list[tuple[_ValidatedItem, str]] = field(default_factory=list)
    hash_locks: dict[str, asyncio.Lock] = field(default_factory=dict)

    def get_hash_lock(self, info_hash: str) -> asyncio.Lock:
        lock = self.hash_locks.get(info_hash)
        if lock is None:
            lock = asyncio.Lock()
            self.hash_locks[info_hash] = lock
        return lock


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


async def _qb_post_add_under_semaphore(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    prepared: _PreparedQbItem,
    state: _QbSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    semaphore: asyncio.Semaphore,
    post_add: _QbPostAddFn | None = None,
) -> DownloadItemResult:
    assert prepared.data is not None
    post_fn = post_add or _qb_post_add
    async with semaphore:
        if abort_event.is_set():
            return _failed_item(prepared.item, "qBittorrent is unreachable")
        client_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if client_timeout is None:
            return _failed_item(prepared.item, "Batch download deadline exceeded")
        response = await post_fn(client, cfg, state, prepared.data, prepared.files, client_timeout, deadline=deadline)
        return _parse_qb_add_response(prepared.item, response)


async def _submit_prepared_qb_item(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    prepared: _PreparedQbItem,
    state: _QbSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    semaphore: asyncio.Semaphore,
    *,
    pending_resumes: list[tuple[_ValidatedItem, str]] | None = None,
    post_add: _QbPostAddFn | None = None,
) -> tuple[DownloadItemResult, bool]:
    item = prepared.item
    if prepared.early_result is not None:
        return prepared.early_result, False
    if item.unwanted_file_indices and not prepared.resolved_hash:
        return _failed_item(item, "Unable to resolve torrent info_hash for file selection"), False

    try:
        result = await _qb_post_add_under_semaphore(
            client, cfg, prepared, state, settings, deadline, abort_event, semaphore, post_add=post_add
        )
        if result.status == "queued" and item.unwanted_file_indices:
            assert prepared.resolved_hash is not None
            defer_resume = pending_resumes is not None
            prio_err, remains_in_client = await _qb_handle_post_add_file_selection(
                client,
                cfg,
                state,
                prepared.resolved_hash,
                item.unwanted_file_indices,
                prepared.requested_paused,
                settings,
                deadline,
                semaphore=semaphore,
                defer_resume=defer_resume,
            )
            if prio_err is not None:
                return _failed_item(item, prio_err), remains_in_client
            if defer_resume and not prepared.requested_paused:
                assert pending_resumes is not None
                pending_resumes.append((item, prepared.resolved_hash))
        return result, result.status == "queued"
    except _TRANSPORT_ERRORS as exc:
        abort_event.set()
        logger.warning("qBittorrent transport failure; aborting remaining batch items (%s)", type(exc).__name__)
        return _failed_item(item, "Failed to connect to qBittorrent"), False
    except (TimeoutError, httpx.TimeoutException):
        return _failed_item(item, "Batch download deadline exceeded"), False
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent item submission failed (%s)", type(exc).__name__)
        return _failed_item(item, "Failed to submit torrent to qBittorrent"), False


async def _submit_qb_item_group(
    run: _QbBatchRunState,
    group: list[_PreparedQbItem],
) -> tuple[list[DownloadItemResult], set[str]]:
    group_results: list[DownloadItemResult] = []
    present_hashes: set[str] = set()
    hash_present = False
    for entry in group:
        if hash_present:
            group_results.append(
                DownloadItemResult(
                    index=entry.item.index,
                    id=entry.item.id,
                    title=entry.item.title,
                    status="duplicate",
                )
            )
            continue
        result, in_client = await _submit_prepared_qb_item(
            run.client,
            run.cfg,
            entry,
            run.session_state,
            run.settings,
            run.deadline,
            run.abort_event,
            run.submit_semaphore,
            pending_resumes=run.pending_resumes,
            post_add=run.post_add,
        )
        group_results.append(result)
        if result.status == "queued" or in_client:
            hash_present = True
            if entry.resolved_hash:
                present_hashes.add(entry.resolved_hash)
    return group_results, present_hashes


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
        async with asyncio.timeout(reach_timeout):
            await client.get(f"{cfg.url}/api/v2/app/version", timeout=reach_timeout)
    except (TimeoutError, httpx.TimeoutException):
        return [_failed_item(item, "Batch download deadline exceeded") for item in items]
    except _TRANSPORT_ERRORS as exc:
        logger.warning("qBittorrent transport failure before batch prepare (%s)", type(exc).__name__)
        return [_failed_item(item, "Failed to connect to qBittorrent") for item in items]
    return None


async def _submit_prepared_groups(
    run: _QbBatchRunState,
    ordered_prepared: list[_PreparedQbItem],
) -> tuple[list[DownloadItemResult], set[str]]:
    if not ordered_prepared:
        return [], set()
    groups = _group_prepared_qb_items(ordered_prepared)
    grouped_results = await asyncio.gather(*(_submit_qb_item_group(run, group) for group in groups))
    results: list[DownloadItemResult] = []
    present_hashes: set[str] = set()
    for group_res, group_hashes in grouped_results:
        results.extend(group_res)
        present_hashes |= group_hashes
    return results, present_hashes


async def _rollback_resume_failure(
    run: _QbBatchRunState,
    item: _ValidatedItem,
    info_hash: str,
    err: str,
) -> DownloadItemResult:
    if await _qb_rollback_added_torrent(run.client, run.cfg, run.session_state, info_hash):
        return _failed_item(item, f"{err}; rolled back added torrent")
    return _failed_item(item, f"{err}; rollback failed, torrent remains paused in qBittorrent")


async def _resume_chunk_with_fallback(
    run: _QbBatchRunState,
    chunk: list[tuple[_ValidatedItem, str]],
    results_by_index: dict[int, DownloadItemResult],
) -> None:
    hashes_param = "|".join(info_hash for _, info_hash in chunk)
    err = await _qb_resume_after_file_selection(
        run.client,
        run.cfg,
        run.session_state,
        hashes_param,
        run.settings,
        run.deadline,
        semaphore=run.submit_semaphore,
    )
    if err is None:
        return

    if len(chunk) > 1 and err != "Batch download deadline exceeded":
        for item, info_hash in chunk:
            item_err = await _qb_resume_after_file_selection(
                run.client,
                run.cfg,
                run.session_state,
                info_hash,
                run.settings,
                run.deadline,
                semaphore=run.submit_semaphore,
            )
            if item_err is not None:
                results_by_index[item.index] = await _rollback_resume_failure(run, item, info_hash, item_err)
        return

    for item, info_hash in chunk:
        results_by_index[item.index] = await _rollback_resume_failure(run, item, info_hash, err)


async def _flush_batched_resumes(
    run: _QbBatchRunState,
    results_by_index: dict[int, DownloadItemResult],
) -> None:
    if not run.pending_resumes:
        return
    chunks = [
        run.pending_resumes[i : i + _QB_HASH_CHUNK_SIZE]
        for i in range(0, len(run.pending_resumes), _QB_HASH_CHUNK_SIZE)
    ]
    await asyncio.gather(*(_resume_chunk_with_fallback(run, chunk, results_by_index) for chunk in chunks))
