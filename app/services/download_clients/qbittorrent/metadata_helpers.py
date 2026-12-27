import asyncio
import json
import time
from collections.abc import Coroutine
from typing import Any

import httpx

from app.services.download_clients.http import _cancel_and_await_tasks, _remaining_budget
from app.services.download_clients.qbittorrent.auth import _qb_get_authed
from app.services.download_clients.qbittorrent.payload import (
    _group_qb_partial_share_limits,
    _parse_qb_live_ratio_limit,
    _parse_qb_live_seeding_time_limit,
)
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    _ConfiguredClient,
    _QbSessionState,
)
from app.services.download_clients.sync_common import decode_json_bytes, encode_torrent_fragment_json
from app.services.download_helpers import _safe_positive_float, _safe_positive_int

_QB_METADATA_HASH_CHUNK_SIZE = 25
_QB_SYNC_SHARE_LIMIT_FRESH_SECONDS = 30.0


def _is_valid_cached_share_limit_entry(
    entry: dict[str, Any],
    *,
    ratio_limit: float | None,
    seeding_time_limit: int | None,
) -> bool:
    try:
        if ratio_limit is None:
            _parse_qb_live_ratio_limit(entry.get("ratio_limit"))
        if seeding_time_limit is None:
            _parse_qb_live_seeding_time_limit(entry.get("seeding_time_limit"))
    except DownloadClientUpstreamError:
        return False
    return True


def _extract_warm_share_limit_entries(
    state: _QbSessionState,
    hashes: list[str],
    *,
    ratio_limit: float | None,
    seeding_time_limit: int | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Look up requested hashes in warm state.sync_raw_torrents (case-insensitively).
    Entries with missing or invalid needed share-limit fields are treated as cache misses.
    """
    if (
        not state.sync_initialized
        or state.sync_updated_at <= 0.0
        or (time.monotonic() - state.sync_updated_at) >= _QB_SYNC_SHARE_LIMIT_FRESH_SECONDS
        or not state.sync_raw_torrents
    ):
        return [], list(hashes)

    raw_by_lower: dict[str, dict[str, Any]] = {}
    for key, entry in state.sync_raw_torrents.items():
        if not isinstance(entry, dict):
            continue
        raw_by_lower[key.strip().lower()] = entry
        raw_hash = entry.get("hash")
        if isinstance(raw_hash, str) and raw_hash.strip():
            raw_by_lower[raw_hash.strip().lower()] = entry

    cached_entries: list[dict[str, Any]] = []
    missing_hashes: list[str] = []
    for torrent_hash in hashes:
        lower_hash = torrent_hash.lower()
        cached_entry = raw_by_lower.get(lower_hash)
        if cached_entry is not None and _is_valid_cached_share_limit_entry(
            cached_entry, ratio_limit=ratio_limit, seeding_time_limit=seeding_time_limit
        ):
            cached_entries.append(cached_entry if cached_entry.get("hash") else {**cached_entry, "hash": lower_hash})
        else:
            missing_hashes.append(torrent_hash)
    return cached_entries, missing_hashes


async def _fetch_qb_share_limit_chunk(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    chunk: list[str],
    *,
    timeout: float,
    deadline: float,
    semaphore: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    async with semaphore:
        step_timeout = _remaining_budget(deadline, timeout)
        if step_timeout is None:
            raise TimeoutError("Download client request timed out")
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
            raise DownloadClientUpstreamError(
                f"qBittorrent returned HTTP {response.status_code} while reading share limits",
                status_code=502,
            )
        try:
            decoded = await decode_json_bytes(response.content)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise DownloadClientUpstreamError(
                "Invalid torrent info response from qBittorrent", status_code=502
            ) from exc
        if not isinstance(decoded, list):
            raise DownloadClientUpstreamError("Invalid torrent info response from qBittorrent", status_code=502)
        return decoded


async def _fetch_qb_share_limit_chunks(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    missing_hashes: list[str],
    *,
    timeout: float,
    deadline: float,
    semaphore: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    chunks = [
        missing_hashes[i : i + _QB_METADATA_HASH_CHUNK_SIZE]
        for i in range(0, len(missing_hashes), _QB_METADATA_HASH_CHUNK_SIZE)
    ]
    if len(chunks) == 1:
        return await _fetch_qb_share_limit_chunk(
            client, cfg, state, chunks[0], timeout=timeout, deadline=deadline, semaphore=semaphore
        )

    tasks = [
        asyncio.create_task(
            _fetch_qb_share_limit_chunk(
                client, cfg, state, chunk, timeout=timeout, deadline=deadline, semaphore=semaphore
            )
        )
        for chunk in chunks
    ]
    try:
        pending: set[asyncio.Task[list[dict[str, Any]]]] = set(tasks)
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

    fetched: list[dict[str, Any]] = []
    for task in tasks:
        fetched.extend(task.result())
    return fetched


async def _resolve_qb_partial_share_limit_groups(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    hashes: list[str],
    _hashes_param: str,
    *,
    ratio_limit: float | None,
    seeding_time_limit: int | None,
    timeout: float,
    deadline: float,
    semaphore: asyncio.Semaphore | None = None,
) -> list[tuple[str, float, int]]:
    cached_entries, missing_hashes = _extract_warm_share_limit_entries(
        state,
        hashes,
        ratio_limit=ratio_limit,
        seeding_time_limit=seeding_time_limit,
    )
    raw_torrents: list[dict[str, Any]] = list(cached_entries)
    if missing_hashes:
        active_sem = semaphore if semaphore is not None else asyncio.Semaphore(5)
        fetched = await _fetch_qb_share_limit_chunks(
            client,
            cfg,
            state,
            missing_hashes,
            timeout=timeout,
            deadline=deadline,
            semaphore=active_sem,
        )
        raw_torrents.extend(fetched)
    return _group_qb_partial_share_limits(
        hashes, raw_torrents, ratio_limit=ratio_limit, seeding_time_limit=seeding_time_limit
    )


async def _dispatch_qb_metadata_coros(coros: list[Coroutine[Any, Any, None]]) -> None:
    if not coros:
        return
    if len(coros) == 1:
        await coros[0]
        return

    tasks = [asyncio.create_task(coro) for coro in coros]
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


def _build_share_limit_updates_by_hash(
    hashes: list[str],
    *,
    ratio_limit: float | None,
    seeding_time_limit: int | None,
    share_limit_groups: list[tuple[str, float, int]] | None,
) -> dict[str, tuple[float, int]]:
    updates: dict[str, tuple[float, int]] = {}
    if share_limit_groups is not None:
        for group_hashes_str, eff_ratio, eff_seed in share_limit_groups:
            for torrent_hash in group_hashes_str.split("|"):
                if torrent_hash:
                    updates[torrent_hash.lower()] = (eff_ratio, eff_seed)
    elif ratio_limit is not None and seeding_time_limit is not None:
        for torrent_hash in hashes:
            updates[torrent_hash.lower()] = (ratio_limit, seeding_time_limit)
    return updates


def _lookup_share_limits_for_entry(
    key: str,
    entry: Any,
    hash_field: str,
    updates_by_lower: dict[str, tuple[float, int]],
) -> tuple[float, int] | None:
    if not isinstance(entry, dict):
        return None
    raw_hash = entry.get(hash_field)
    lookup_key = raw_hash.strip().lower() if isinstance(raw_hash, str) and raw_hash.strip() else key.strip().lower()
    return updates_by_lower.get(lookup_key) or updates_by_lower.get(key.strip().lower())


def _update_cached_qb_share_limits(
    state: _QbSessionState,
    hashes: list[str],
    *,
    ratio_limit: float | None,
    seeding_time_limit: int | None,
    share_limit_groups: list[tuple[str, float, int]] | None,
) -> None:
    if not state.sync_raw_torrents and not state.sync_normalized_torrents:
        return
    updates_by_lower = _build_share_limit_updates_by_hash(
        hashes,
        ratio_limit=ratio_limit,
        seeding_time_limit=seeding_time_limit,
        share_limit_groups=share_limit_groups,
    )
    if not updates_by_lower:
        return

    updated_any = False
    for key, entry in state.sync_raw_torrents.items():
        limits = _lookup_share_limits_for_entry(key, entry, "hash", updates_by_lower)
        if limits is not None:
            entry["ratio_limit"], entry["seeding_time_limit"] = limits
            updated_any = True

    for key, entry in state.sync_normalized_torrents.items():
        limits = _lookup_share_limits_for_entry(key, entry, "info_hash", updates_by_lower)
        if limits is None:
            continue
        raw_ratio, raw_seed = limits
        entry["ratio_limit"] = _safe_positive_float(raw_ratio)
        entry["seeding_time_limit"] = _safe_positive_int(raw_seed)
        if state.sync_torrent_json_fragments:
            state.sync_torrent_json_fragments[key] = encode_torrent_fragment_json(entry)
        updated_any = True

    if updated_any:
        state.invalidate_sync_response_cache()
