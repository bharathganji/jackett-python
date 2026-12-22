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
from app.services.download_clients.qbittorrent.auth import _qb_ensure_authenticated
from app.services.download_clients.qbittorrent.batch_helpers import (
    _QB_FILE_PRIO_RETRY_DELAYS,
    _QB_HASH_CHUNK_SIZE,
    _mark_duplicates_and_claim,
    _partition_ready_and_fetch_items,
    _partition_upfront_qb_items,
    _qb_fetch_existing_hashes_best_effort,
    _record_ready_results,
)
from app.services.download_clients.qbittorrent.batch_submit import (
    _flush_batched_resumes,
    _preflight_unauthed_qb_reachability,
    _qb_post_add,
    _QbBatchRunState,
    _QbHashCheckCoalescer,
    _submit_prepared_groups,
    _submit_prepared_qb_item,
)
from app.services.download_clients.qbittorrent.payload import (
    _prepare_ready_magnet_item,
    _prepare_single_qb_item,
    _PreparedQbItem,
)
from app.services.download_clients.schemas import (
    DownloadItemResult,
    _ConfiguredClient,
    _QbSessionState,
    _ValidatedItem,
)

logger = logging.getLogger(__name__)

_QB_WARM_SYNC_FRESHNESS_SECONDS = 5.0

__all__ = [
    "_QB_FILE_PRIO_RETRY_DELAYS",
    "_QB_HASH_CHUNK_SIZE",
    "_qb_fetch_existing_hashes_best_effort",
    "_qb_post_add",
    "_send_batch_qbittorrent",
]


def _has_fresh_qb_sync_state(state: _QbSessionState) -> bool:
    return (
        state.sync_initialized
        and state.sync_auth_generation == state.generation
        and state.sync_updated_at > 0.0
        and (time.monotonic() - state.sync_updated_at) <= _QB_WARM_SYNC_FRESHNESS_SECONDS
    )


async def _ensure_pipelined_hash_checked(
    run: _QbBatchRunState,
    resolved_hash: str,
    hash_check_future: asyncio.Future[None] | None,
) -> None:
    if hash_check_future is not None:
        await asyncio.shield(hash_check_future)
        return
    if run.warm_sync_checked or resolved_hash in run.present_hashes or resolved_hash in run.checked_hashes:
        return
    if run.hash_coalescer is not None:
        fut = run.hash_coalescer.register(resolved_hash, decrement_fetcher=False)
        await asyncio.shield(fut)
        return
    run.checked_hashes.add(resolved_hash)
    check_timeout = _remaining_budget(run.deadline, run.settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
    if check_timeout is not None and not run.abort_event.is_set():
        found = await _qb_fetch_existing_hashes_best_effort(
            run.client,
            run.cfg,
            run.session_state,
            check_timeout,
            [resolved_hash],
            concurrency=1,
            deadline=run.deadline,
        )
        run.present_hashes |= found


async def _submit_pipelined_prepared_item(
    run: _QbBatchRunState,
    prepared: _PreparedQbItem,
    upfront_events: dict[str, list[tuple[int, asyncio.Event]]],
    *,
    hash_check_future: asyncio.Future[None] | None = None,
) -> DownloadItemResult:
    if prepared.early_result is not None:
        return prepared.early_result

    resolved_hash = prepared.resolved_hash
    if not resolved_hash:
        result, _ = await _submit_prepared_qb_item(
            run.client,
            run.cfg,
            prepared,
            run.session_state,
            run.settings,
            run.deadline,
            run.abort_event,
            run.submit_semaphore,
            pending_resumes=run.pending_resumes,
            post_add=run.post_add,
        )
        return result

    for earlier_idx, earlier_event in upfront_events.get(resolved_hash, []):
        if earlier_idx < prepared.item.index:
            await earlier_event.wait()

    await _ensure_pipelined_hash_checked(run, resolved_hash, hash_check_future)

    async with run.get_hash_lock(resolved_hash):
        if resolved_hash in run.present_hashes:
            return DownloadItemResult(
                index=prepared.item.index,
                id=prepared.item.id,
                title=prepared.item.title,
                status="duplicate",
            )
        result, in_client = await _submit_prepared_qb_item(
            run.client,
            run.cfg,
            prepared,
            run.session_state,
            run.settings,
            run.deadline,
            run.abort_event,
            run.submit_semaphore,
            pending_resumes=run.pending_resumes,
            post_add=run.post_add,
        )
        if result.status == "queued" or in_client:
            run.present_hashes.add(resolved_hash)
        return result


def _register_prepared_for_coalescer(
    run: _QbBatchRunState,
    coalescer: _QbHashCheckCoalescer,
    prepared: _PreparedQbItem,
) -> asyncio.Future[None] | None:
    resolved_hash = prepared.resolved_hash
    if (
        prepared.early_result is None
        and resolved_hash
        and resolved_hash not in run.checked_hashes
        and resolved_hash not in run.present_hashes
    ):
        return coalescer.register(resolved_hash, decrement_fetcher=True)
    coalescer.fetcher_done()
    return None


async def _pipeline_fetch_items(
    run: _QbBatchRunState,
    fetch_items: list[_ValidatedItem],
    category: str | None,
    tags: list[str],
    paused: bool,
    save_path: str | None,
) -> list[DownloadItemResult]:
    if not fetch_items:
        return []
    upfront_events: dict[str, list[tuple[int, asyncio.Event]]] = {}
    event_by_index: dict[int, asyncio.Event] = {}
    for item in fetch_items:
        if item.info_hash:
            evt = asyncio.Event()
            event_by_index[item.index] = evt
            upfront_events.setdefault(item.info_hash, []).append((item.index, evt))

    coalescer = run.hash_coalescer
    if not run.warm_sync_checked and coalescer is None:
        coalescer = _QbHashCheckCoalescer(run, active_fetchers=len(fetch_items))
        run.hash_coalescer = coalescer

    async def _run_single(item: _ValidatedItem) -> DownloadItemResult:
        decremented = False
        try:
            prepared = await _prepare_single_qb_item(
                item,
                category,
                tags,
                paused,
                save_path,
                run.settings,
                run.deadline,
                run.abort_event,
                run.fetch_semaphore,
            )
            hash_check_future: asyncio.Future[None] | None = None
            if coalescer is not None:
                hash_check_future = _register_prepared_for_coalescer(run, coalescer, prepared)
                decremented = True
            return await _submit_pipelined_prepared_item(
                run, prepared, upfront_events, hash_check_future=hash_check_future
            )
        finally:
            if not decremented and coalescer is not None:
                coalescer.fetcher_done()
            evt = event_by_index.get(item.index)
            if evt is not None:
                evt.set()

    try:
        return list(await asyncio.gather(*(_run_single(item) for item in fetch_items)))
    finally:
        if coalescer is not None:
            await coalescer.aclose()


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
            if not await _qb_ensure_authenticated(client, cfg, state, auth_timeout, deadline=deadline):
                return [_failed_item(item, "Failed to authenticate with qBittorrent") for item in items]

            upfront_hashes = {item.info_hash for item in items if item.info_hash}
            warm_sync_fresh = _has_fresh_qb_sync_state(state)
            if warm_sync_fresh:
                existing_hashes = {
                    torrent_hash.strip().lower()
                    for torrent_hash in state.sync_raw_torrents
                    if isinstance(torrent_hash, str) and torrent_hash.strip()
                }
            else:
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

            run = _QbBatchRunState(
                client=client,
                cfg=cfg,
                session_state=state,
                settings=settings,
                deadline=deadline,
                abort_event=abort_event,
                fetch_semaphore=fetch_semaphore,
                submit_semaphore=submit_semaphore,
                present_hashes=set(existing_hashes),
                checked_hashes=set(upfront_hashes),
                post_add=_qb_post_add,
                warm_sync_checked=warm_sync_fresh,
            )

            (ready_results, ready_present_hashes), pipelined_results = await asyncio.gather(
                _submit_prepared_groups(run, ready_prepared),
                _pipeline_fetch_items(run, fetch_items, category, tags, paused, save_path),
            )

            results_by_index: dict[int, DownloadItemResult] = {
                idx: entry.early_result for idx, entry in prepared_by_index.items() if entry.early_result is not None
            }
            queued_hashes = _record_ready_results(
                ready_results,
                ready_hash_by_index,
                results_by_index,
                extra_present_hashes=ready_present_hashes,
            )
            run.present_hashes |= queued_hashes
            for res in pipelined_results:
                results_by_index[res.index] = res

            if deferred_magnets:
                deferred_prepared = [
                    _prepare_ready_magnet_item(item, category, tags, paused, save_path) for item in deferred_magnets
                ]
                deferred_prepared.sort(key=lambda p: p.item.index)
                _mark_duplicates_and_claim(deferred_prepared, run.present_hashes)
                deferred_results, _ = await _submit_prepared_groups(run, deferred_prepared)
                results_by_index.update({res.index: res for res in deferred_results})

            await _flush_batched_resumes(run, results_by_index)
            return [results_by_index[item.index] for item in items]
    except (TimeoutError, httpx.TimeoutException):
        return [_failed_item(item, "Batch download deadline exceeded") for item in items]
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent batch connection failed (%s)", type(exc).__name__)
        return [_failed_item(item, "Failed to connect to qBittorrent") for item in items]
