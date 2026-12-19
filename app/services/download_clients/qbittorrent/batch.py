import asyncio
import json
import logging
import time
from collections.abc import Iterable

import httpx

from app.config import Settings
from app.services.download_clients.http import (
    _acquire_download_http_client,
    _failed_item,
    _get_qb_session_state,
    _remaining_budget,
)
from app.services.download_clients.qbittorrent.auth import (
    _qb_ensure_authenticated,
    _qb_get_authed,
    _qb_post_authed,
)
from app.services.download_clients.qbittorrent.payload import (
    _parse_qb_add_response,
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

_QB_HASH_CHUNK_SIZE = 25


async def _qb_post_add(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    data: dict[str, str],
    files: dict[str, tuple[str, bytes, str]] | None,
    timeout: float,
) -> httpx.Response:
    return await _qb_post_authed(client, cfg, state, "/api/v2/torrents/add", data, timeout, files=files)


async def _qb_fetch_existing_hashes_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    hashes: Iterable[str],
) -> set[str]:
    unique_hashes = sorted({h.strip().lower() for h in hashes if h and h.strip()})
    if not unique_hashes:
        return set()

    found: set[str] = set()
    try:
        for i in range(0, len(unique_hashes), _QB_HASH_CHUNK_SIZE):
            chunk = unique_hashes[i : i + _QB_HASH_CHUNK_SIZE]
            response = await _qb_get_authed(
                client,
                cfg,
                state,
                "/api/v2/torrents/info",
                timeout,
                params={"hashes": "|".join(chunk)},
            )
            if response.status_code != 200:
                continue
            payload = json.loads(response.content)
            if not isinstance(payload, list):
                continue
            for entry in payload:
                if isinstance(entry, dict) and entry.get("hash"):
                    found.add(str(entry["hash"]).strip().lower())
    except Exception:  # noqa: BLE001
        return found
    return found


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
            response = await _qb_post_add(client, cfg, state, prepared.data, prepared.files, client_timeout)
            return _parse_qb_add_response(item, response)
        except _TRANSPORT_ERRORS as exc:
            abort_event.set()
            logger.warning("qBittorrent transport failure; aborting remaining batch items (%s)", type(exc).__name__)
            return _failed_item(item, "Failed to connect to qBittorrent")
        except Exception as exc:  # noqa: BLE001
            logger.warning("qBittorrent item submission failed (%s)", type(exc).__name__)
            return _failed_item(item, "Failed to submit torrent to qBittorrent")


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
    semaphore = asyncio.Semaphore(concurrency)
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
                await _qb_fetch_existing_hashes_best_effort(client, cfg, state, info_timeout, upfront_hashes)
                if upfront_hashes and info_timeout is not None
                else set()
            )

            prepared_by_index, to_prepare = _partition_upfront_qb_items(items, existing_hashes)

            if not cfg.username and not cfg.password and not upfront_hashes and len(to_prepare) > 1:
                preflight_failed = await _preflight_unauthed_qb_reachability(client, cfg, items, deadline, settings)
                if preflight_failed is not None:
                    return preflight_failed

            prepared_list = await asyncio.gather(
                *(
                    _prepare_single_qb_item(
                        item, category, tags, paused, save_path, settings, deadline, abort_event, semaphore
                    )
                    for item in to_prepare
                )
            )

            deferred_hashes = {
                p.resolved_hash
                for p in prepared_list
                if p.early_result is None and p.resolved_hash and p.resolved_hash not in upfront_hashes
            }
            deferred_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            if deferred_hashes and deferred_timeout is not None:
                existing_hashes |= await _qb_fetch_existing_hashes_best_effort(
                    client, cfg, state, deferred_timeout, deferred_hashes
                )

            _mark_duplicates_and_claim([p for p in prepared_list if not p.item.info_hash], existing_hashes)
            prepared_by_index.update({p.item.index: p for p in prepared_list})

            ordered_prepared = [prepared_by_index[item.index] for item in items]
            groups = _group_prepared_qb_items(ordered_prepared)
            grouped_results = await asyncio.gather(
                *(
                    _submit_qb_item_group(client, cfg, group, state, settings, deadline, abort_event, semaphore)
                    for group in groups
                )
            )
            results_by_index = {res.index: res for group_res in grouped_results for res in group_res}
            return [results_by_index[item.index] for item in items]
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent batch connection failed (%s)", type(exc).__name__)
        return [_failed_item(item, "Failed to connect to qBittorrent") for item in items]
