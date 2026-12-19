import asyncio
import json
from collections.abc import Iterable

import httpx

from app.services.download_clients.http import _remaining_budget
from app.services.download_clients.qbittorrent.auth import _qb_get_authed
from app.services.download_clients.qbittorrent.payload import _PreparedQbItem
from app.services.download_clients.schemas import (
    DownloadItemResult,
    _ConfiguredClient,
    _QbSessionState,
    _ValidatedItem,
)

_QB_HASH_CHUNK_SIZE = 25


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
) -> set[str]:
    queued_hashes: set[str] = set()
    for res in ready_results:
        results_by_index[res.index] = res
        if res.status == "queued":
            resolved = ready_hash_by_index.get(res.index)
            if resolved:
                queued_hashes.add(resolved)
    return queued_hashes
