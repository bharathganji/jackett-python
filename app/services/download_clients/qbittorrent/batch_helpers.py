import asyncio
import json
import logging
import time
from collections.abc import Iterable

import httpx

from app.config import Settings
from app.services.download_clients.http import _remaining_budget
from app.services.download_clients.qbittorrent.actions import _qb_post_pause_or_resume
from app.services.download_clients.qbittorrent.auth import _qb_get_authed, _qb_post_authed
from app.services.download_clients.qbittorrent.payload import _PreparedQbItem
from app.services.download_clients.schemas import (
    DownloadItemResult,
    _ConfiguredClient,
    _QbSessionState,
    _ValidatedItem,
)

logger = logging.getLogger(__name__)

_QB_HASH_CHUNK_SIZE = 25
_QB_FILE_PRIO_RETRY_DELAYS = (0.15, 0.3, 0.5, 1.0, 1.5)
_QB_ROLLBACK_DELETE_TIMEOUT_SECONDS = 3.0


async def _qb_fetch_hash_chunk_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    chunk: list[str],
    semaphore: asyncio.Semaphore,
    deadline: float | None,
) -> set[str]:
    found: set[str] = set()
    try:
        async with semaphore:
            step_timeout = _remaining_budget(deadline, timeout) if deadline is not None else timeout
            if step_timeout is None:
                return found
            response = await _qb_get_authed(
                client,
                cfg,
                state,
                "/api/v2/torrents/info",
                step_timeout,
                params={"hashes": "|".join(chunk)},
                deadline=deadline,
            )
            if response.status_code != 200:
                return found
            payload = json.loads(response.content)
            if not isinstance(payload, list):
                return found
            for entry in payload:
                if isinstance(entry, dict) and entry.get("hash"):
                    found.add(str(entry["hash"]).strip().lower())
    except Exception:  # noqa: BLE001
        return found
    return found


async def _qb_fetch_existing_hashes_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    hashes: Iterable[str],
    *,
    concurrency: int = 5,
    deadline: float | None = None,
) -> set[str]:
    unique_hashes = sorted({h.strip().lower() for h in hashes if h and h.strip()})
    if not unique_hashes:
        return set()

    chunks = [unique_hashes[i : i + _QB_HASH_CHUNK_SIZE] for i in range(0, len(unique_hashes), _QB_HASH_CHUNK_SIZE)]
    chunk_semaphore = asyncio.Semaphore(max(1, concurrency))
    chunk_results = await asyncio.gather(
        *(
            _qb_fetch_hash_chunk_best_effort(client, cfg, state, timeout, chunk, chunk_semaphore, deadline)
            for chunk in chunks
        ),
        return_exceptions=True,
    )
    found: set[str] = set()
    for res in chunk_results:
        if isinstance(res, set):
            found |= res
    return found


def _mark_duplicates_and_claim(
    prepared_items: list[_PreparedQbItem],
    existing_hashes: set[str],
) -> None:
    for entry in prepared_items:
        if entry.early_result is not None:
            continue
        item_hash = entry.resolved_hash
        if item_hash and item_hash in existing_hashes:
            entry.early_result = DownloadItemResult(
                index=entry.item.index,
                id=entry.item.id,
                title=entry.item.title,
                status="duplicate",
            )


def _partition_upfront_qb_items(
    items: list[_ValidatedItem],
    existing_hashes: set[str],
) -> tuple[dict[int, _PreparedQbItem], list[_ValidatedItem]]:
    prepared_by_index: dict[int, _PreparedQbItem] = {}
    to_prepare: list[_ValidatedItem] = []
    for item in items:
        if item.info_hash and item.info_hash in existing_hashes:
            prepared_by_index[item.index] = _PreparedQbItem(
                item=item,
                resolved_hash=item.info_hash,
                early_result=DownloadItemResult(index=item.index, id=item.id, title=item.title, status="duplicate"),
            )
            continue
        to_prepare.append(item)
    return prepared_by_index, to_prepare


def _partition_ready_and_fetch_items(
    to_prepare: list[_ValidatedItem],
) -> tuple[list[_ValidatedItem], list[_ValidatedItem], list[_ValidatedItem]]:
    """
    Split to_prepare into:
    - ready_magnets: magnet_uri items safe to submit immediately
    - fetch_items: download_url items requiring Jackett .torrent fetch
    - deferred_magnets: magnet_uri items whose upfront info_hash appears on an earlier fetch item
    """
    earlier_fetch_hashes: set[str] = set()
    ready_magnets: list[_ValidatedItem] = []
    fetch_items: list[_ValidatedItem] = []
    deferred_magnets: list[_ValidatedItem] = []

    for item in to_prepare:
        if item.magnet_uri is None:
            fetch_items.append(item)
            if item.info_hash:
                earlier_fetch_hashes.add(item.info_hash)
        elif item.info_hash and item.info_hash in earlier_fetch_hashes:
            deferred_magnets.append(item)
        else:
            ready_magnets.append(item)

    return ready_magnets, fetch_items, deferred_magnets


def _group_prepared_qb_items(ordered_prepared: list[_PreparedQbItem]) -> list[list[_PreparedQbItem]]:
    groups: list[list[_PreparedQbItem]] = []
    groups_by_hash: dict[str, list[_PreparedQbItem]] = {}
    for entry in ordered_prepared:
        if entry.early_result is not None or not entry.resolved_hash:
            groups.append([entry])
            continue
        group = groups_by_hash.get(entry.resolved_hash)
        if group is None:
            group = []
            groups_by_hash[entry.resolved_hash] = group
            groups.append(group)
        group.append(entry)
    return groups


def _record_ready_results(
    ready_results: list[DownloadItemResult],
    ready_hash_by_index: dict[int, str],
    results_by_index: dict[int, DownloadItemResult],
    *,
    extra_present_hashes: set[str] | None = None,
) -> set[str]:
    queued_hashes: set[str] = set(extra_present_hashes) if extra_present_hashes else set()
    for res in ready_results:
        results_by_index[res.index] = res
        if res.status == "queued":
            resolved = ready_hash_by_index.get(res.index)
            if resolved:
                queued_hashes.add(resolved)
    return queued_hashes


async def _qb_rollback_added_torrent(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    info_hash: str,
) -> bool:
    """Best-effort delete of a newly added torrent with deleteFiles=false after a post-add failure."""
    rollback_timeout = _QB_ROLLBACK_DELETE_TIMEOUT_SECONDS
    rollback_deadline = time.monotonic() + rollback_timeout
    try:
        resp = await _qb_post_authed(
            client,
            cfg,
            state,
            "/api/v2/torrents/delete",
            {"hashes": info_hash, "deleteFiles": "false"},
            rollback_timeout,
            deadline=rollback_deadline,
        )
        return resp.status_code == 200
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent rollback delete failed (%s)", type(exc).__name__)
        return False


async def _qb_resume_after_file_selection(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    hashes_param: str,
    settings: Settings,
    deadline: float,
    *,
    semaphore: asyncio.Semaphore | None = None,
) -> str | None:
    async def _do_resume() -> str | None:
        resume_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if resume_timeout is None:
            return "Batch download deadline exceeded"
        try:
            resume_resp = await _qb_post_pause_or_resume(
                client, cfg, state, "resume", hashes_param, resume_timeout, deadline
            )
        except (TimeoutError, httpx.TimeoutException):
            return "Batch download deadline exceeded"
        if resume_resp.status_code != 200:
            return f"qBittorrent failed to resume torrent after file selection (HTTP {resume_resp.status_code})"
        return None

    if semaphore is not None:
        async with semaphore:
            return await _do_resume()
    return await _do_resume()


async def _qb_post_file_prio_once(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    payload: dict[str, str],
    settings: Settings,
    deadline: float,
    semaphore: asyncio.Semaphore | None,
) -> tuple[int | None, str | None]:
    async def _call() -> tuple[int | None, str | None]:
        prio_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if prio_timeout is None:
            return None, "Batch download deadline exceeded"
        try:
            resp = await _qb_post_authed(
                client, cfg, state, "/api/v2/torrents/filePrio", payload, prio_timeout, deadline=deadline
            )
        except (TimeoutError, httpx.TimeoutException):
            return None, "Batch download deadline exceeded"
        return resp.status_code, None

    if semaphore is not None:
        async with semaphore:
            return await _call()
    return await _call()


async def _qb_apply_unwanted_files_after_add(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    info_hash: str,
    unwanted_indices: tuple[int, ...],
    requested_paused: bool,
    settings: Settings,
    deadline: float,
    *,
    semaphore: asyncio.Semaphore | None = None,
    defer_resume: bool = False,
) -> str | None:
    payload = {"hash": info_hash, "id": "|".join(str(idx) for idx in unwanted_indices), "priority": "0"}
    for attempt in range(len(_QB_FILE_PRIO_RETRY_DELAYS) + 1):
        status_code, call_err = await _qb_post_file_prio_once(
            client, cfg, state, payload, settings, deadline, semaphore
        )
        if call_err is not None:
            return call_err
        assert status_code is not None
        if status_code == 200:
            break
        if status_code not in (404, 409) or attempt >= len(_QB_FILE_PRIO_RETRY_DELAYS):
            return f"qBittorrent failed to apply file selection (HTTP {status_code})"
        delay = _QB_FILE_PRIO_RETRY_DELAYS[attempt]
        if deadline - time.monotonic() <= delay:
            return "Batch download deadline exceeded"
        await asyncio.sleep(delay)

    if not requested_paused and not defer_resume:
        return await _qb_resume_after_file_selection(
            client, cfg, state, info_hash, settings, deadline, semaphore=semaphore
        )
    return None


async def _qb_handle_post_add_file_selection(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    info_hash: str,
    unwanted_indices: tuple[int, ...],
    requested_paused: bool,
    settings: Settings,
    deadline: float,
    *,
    semaphore: asyncio.Semaphore | None = None,
    defer_resume: bool = False,
) -> tuple[str | None, bool]:
    """Apply file selection post-add and roll back on failure. Returns (error_message, remains_in_client)."""
    try:
        prio_err = await _qb_apply_unwanted_files_after_add(
            client,
            cfg,
            state,
            info_hash,
            unwanted_indices,
            requested_paused,
            settings,
            deadline,
            semaphore=semaphore,
            defer_resume=defer_resume,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent post-add file selection failed (%s)", type(exc).__name__)
        prio_err = "Failed to apply file selection in qBittorrent"

    if prio_err is None:
        return None, False

    if await _qb_rollback_added_torrent(client, cfg, state, info_hash):
        return f"{prio_err}; rolled back added torrent", False
    return f"{prio_err}; rollback failed, torrent remains paused in qBittorrent", True
