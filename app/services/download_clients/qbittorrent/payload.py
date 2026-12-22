import asyncio
import logging
import math
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings
from app.services.download_clients.http import _failed_item, _remaining_budget
from app.services.download_clients.schemas import (
    DownloadClientUpstreamError,
    DownloadItemResult,
    _ValidatedItem,
)
from app.services.download_helpers import (
    extract_magnet_infohash,
    extract_torrent_bytes_infohash,
)
from app.services.torrent_proxy import (
    TorrentFetchError,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    fetch_jackett_torrent,
    sanitize_torrent_filename,
)

logger = logging.getLogger(__name__)


def _format_qb_ratio_limit(ratio_limit: float) -> str:
    if ratio_limit == -2.0:
        return "-2"
    if ratio_limit <= 0.0:
        return "-1"
    return str(ratio_limit)


def _format_qb_seeding_time_limit(seeding_time_limit: int) -> str:
    if seeding_time_limit == -2:
        return "-2"
    if seeding_time_limit <= 0:
        return "-1"
    return str(seeding_time_limit)


def _parse_qb_live_ratio_limit(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise DownloadClientUpstreamError("Invalid ratio_limit in qBittorrent torrent info", status_code=502)
    return float(raw)


def _parse_qb_live_seeding_time_limit(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise DownloadClientUpstreamError("Invalid seeding_time_limit in qBittorrent torrent info", status_code=502)
    return raw


def _group_qb_partial_share_limits(
    hashes: list[str],
    raw_torrents: object,
    *,
    ratio_limit: float | None,
    seeding_time_limit: int | None,
) -> list[tuple[str, float, int]]:
    if not isinstance(raw_torrents, list):
        raise DownloadClientUpstreamError("Invalid torrent info response from qBittorrent", status_code=502)
    by_hash: dict[str, dict[str, Any]] = {}
    for entry in raw_torrents:
        if isinstance(entry, dict):
            raw_hash = entry.get("hash")
            if isinstance(raw_hash, str) and raw_hash.strip():
                by_hash[raw_hash.strip().lower()] = entry

    groups: dict[tuple[str, str], tuple[list[str], float, int]] = {}
    for torrent_hash in hashes:
        info = by_hash.get(torrent_hash.lower())
        if info is None:
            continue
        eff_ratio = ratio_limit if ratio_limit is not None else _parse_qb_live_ratio_limit(info.get("ratio_limit"))
        eff_seed = (
            seeding_time_limit
            if seeding_time_limit is not None
            else _parse_qb_live_seeding_time_limit(info.get("seeding_time_limit"))
        )
        key = (_format_qb_ratio_limit(eff_ratio), _format_qb_seeding_time_limit(eff_seed))
        bucket = groups.get(key)
        if bucket is None:
            groups[key] = ([torrent_hash], eff_ratio, eff_seed)
        else:
            bucket[0].append(torrent_hash)
    return [("|".join(group_hashes), eff_ratio, eff_seed) for group_hashes, eff_ratio, eff_seed in groups.values()]


def _format_qb_speed_limit(limit: int) -> str:
    return "0" if limit <= 0 else str(limit)


_QbMetadataStepFn = Callable[[str, dict[str, str], str], Coroutine[Any, Any, None]]


def _build_qb_limit_coroutines(
    step_fn: _QbMetadataStepFn,
    hashes_param: str,
    *,
    ratio_limit: float | None,
    seeding_time_limit: int | None,
    download_limit: int | None,
    upload_limit: int | None,
    share_limit_groups: list[tuple[str, float, int]] | None = None,
) -> list[Coroutine[Any, Any, None]]:
    coros: list[Coroutine[Any, Any, None]] = []
    if share_limit_groups is not None:
        for group_hashes, eff_ratio, eff_seed in share_limit_groups:
            coros.append(
                step_fn(
                    "/api/v2/torrents/setShareLimits",
                    {
                        "hashes": group_hashes,
                        "ratioLimit": _format_qb_ratio_limit(eff_ratio),
                        "seedingTimeLimit": _format_qb_seeding_time_limit(eff_seed),
                    },
                    "share_limits",
                )
            )
    elif ratio_limit is not None and seeding_time_limit is not None:
        coros.append(
            step_fn(
                "/api/v2/torrents/setShareLimits",
                {
                    "hashes": hashes_param,
                    "ratioLimit": _format_qb_ratio_limit(ratio_limit),
                    "seedingTimeLimit": _format_qb_seeding_time_limit(seeding_time_limit),
                },
                "share_limits",
            )
        )
    if download_limit is not None:
        coros.append(
            step_fn(
                "/api/v2/torrents/setDownloadLimit",
                {"hashes": hashes_param, "limit": _format_qb_speed_limit(download_limit)},
                "download_limit",
            )
        )
    if upload_limit is not None:
        coros.append(
            step_fn(
                "/api/v2/torrents/setUploadLimit",
                {"hashes": hashes_param, "limit": _format_qb_speed_limit(upload_limit)},
                "upload_limit",
            )
        )
    return coros


@dataclass
class _PreparedQbItem:
    item: _ValidatedItem
    data: dict[str, str] | None = None
    files: dict[str, tuple[str, bytes, str]] | None = None
    resolved_hash: str | None = None
    requested_paused: bool = False
    early_result: DownloadItemResult | None = None


def _apply_qb_optional_limits(
    data: dict[str, str],
    *,
    ratio_limit: float | None = None,
    seeding_time_limit: int | None = None,
    download_limit: int | None = None,
    upload_limit: int | None = None,
) -> None:
    if ratio_limit is not None:
        data["ratioLimit"] = _format_qb_ratio_limit(ratio_limit)
    if seeding_time_limit is not None:
        data["seedingTimeLimit"] = _format_qb_seeding_time_limit(seeding_time_limit)
    if download_limit is not None:
        data["dlLimit"] = _format_qb_speed_limit(download_limit)
    if upload_limit is not None:
        data["upLimit"] = _format_qb_speed_limit(upload_limit)


def _build_qb_form_data(
    category: str | None,
    tags: list[str],
    paused: bool,
    save_path: str | None,
    *,
    sequential_download: bool | None = None,
    first_last_piece_prio: bool | None = None,
    ratio_limit: float | None = None,
    seeding_time_limit: int | None = None,
    download_limit: int | None = None,
    upload_limit: int | None = None,
) -> dict[str, str]:
    data: dict[str, str] = {"paused": "true" if paused else "false"}
    if category:
        data["category"] = category
    if tags:
        cleaned_tags = [tag.strip() for tag in tags if tag.strip()]
        if cleaned_tags:
            data["tags"] = ",".join(cleaned_tags)
    if save_path:
        data["savepath"] = save_path
    if sequential_download is not None:
        data["sequentialDownload"] = "true" if sequential_download else "false"
    if first_last_piece_prio is not None:
        data["firstLastPiecePrio"] = "true" if first_last_piece_prio else "false"
    _apply_qb_optional_limits(
        data,
        ratio_limit=ratio_limit,
        seeding_time_limit=seeding_time_limit,
        download_limit=download_limit,
        upload_limit=upload_limit,
    )
    return data


def _prepare_ready_magnet_item(
    item: _ValidatedItem,
    category: str | None,
    tags: list[str],
    paused: bool,
    save_path: str | None,
) -> _PreparedQbItem:
    assert item.magnet_uri is not None
    item_category = item.category if item.category is not None else category
    item_tags = list(item.tags) if item.tags is not None else tags
    item_paused = item.paused if item.paused is not None else paused
    effective_paused = True if item.unwanted_file_indices else item_paused
    item_save_path = item.save_path if item.save_path is not None else save_path
    data = _build_qb_form_data(
        item_category,
        item_tags,
        effective_paused,
        item_save_path,
        sequential_download=item.sequential_download,
        first_last_piece_prio=item.first_last_piece_prio,
        ratio_limit=item.ratio_limit,
        seeding_time_limit=item.seeding_time_limit,
        download_limit=item.download_limit,
        upload_limit=item.upload_limit,
    )
    data["urls"] = item.magnet_uri
    return _PreparedQbItem(
        item=item,
        data=data,
        files=None,
        resolved_hash=item.info_hash,
        requested_paused=item_paused,
    )


async def _prepare_qb_payload(
    item: _ValidatedItem,
    category: str | None,
    tags: list[str],
    paused: bool,
    save_path: str | None,
    settings: Settings,
    fetch_timeout: float,
) -> tuple[dict[str, str], dict[str, tuple[str, bytes, str]] | None, str | None]:
    data = _build_qb_form_data(
        category,
        tags,
        paused,
        save_path,
        sequential_download=item.sequential_download,
        first_last_piece_prio=item.first_last_piece_prio,
        ratio_limit=item.ratio_limit,
        seeding_time_limit=item.seeding_time_limit,
        download_limit=item.download_limit,
        upload_limit=item.upload_limit,
    )

    if item.magnet_uri is not None:
        data["urls"] = item.magnet_uri
        return data, None, item.info_hash

    assert item.download_url is not None
    fetched = await fetch_jackett_torrent(
        item.download_url,
        settings=settings,
        timeout_override=fetch_timeout,
        compute_infohash=item.info_hash is None,
    )
    if fetched.magnet_uri is not None:
        data["urls"] = fetched.magnet_uri
        return data, None, item.info_hash or extract_magnet_infohash(fetched.magnet_uri)

    assert fetched.torrent_bytes is not None
    filename = sanitize_torrent_filename(item.title)
    resolved_hash = (
        item.info_hash
        or fetched.info_hash
        or extract_torrent_bytes_infohash(fetched.torrent_bytes, info_span=fetched.info_span)
    )
    return data, {"torrents": (filename, fetched.torrent_bytes, "application/x-bittorrent")}, resolved_hash


def _parse_qb_add_response(item: _ValidatedItem, response: httpx.Response) -> DownloadItemResult:
    if response.status_code == 200 and "fails" not in response.text.strip().lower():
        return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="queued")
    return _failed_item(item, f"qBittorrent rejected torrent (HTTP {response.status_code})")


async def _prepare_single_qb_item(
    item: _ValidatedItem,
    category: str | None,
    tags: list[str],
    paused: bool,
    save_path: str | None,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    semaphore: asyncio.Semaphore,
) -> _PreparedQbItem:
    async with semaphore:
        if abort_event.is_set():
            return _PreparedQbItem(item=item, early_result=_failed_item(item, "qBittorrent is unreachable"))
        fetch_timeout = _remaining_budget(deadline, settings.TORRENT_PROXY_TIMEOUT_SECONDS)
        if fetch_timeout is None:
            return _PreparedQbItem(item=item, early_result=_failed_item(item, "Batch download deadline exceeded"))
        try:
            item_category = item.category if item.category is not None else category
            item_tags = list(item.tags) if item.tags is not None else tags
            item_paused = item.paused if item.paused is not None else paused
            effective_paused = True if item.unwanted_file_indices else item_paused
            item_save_path = item.save_path if item.save_path is not None else save_path
            data, files, resolved_hash = await _prepare_qb_payload(
                item, item_category, item_tags, effective_paused, item_save_path, settings, fetch_timeout
            )
            return _PreparedQbItem(
                item=item,
                data=data,
                files=files,
                resolved_hash=resolved_hash,
                requested_paused=item_paused,
            )
        except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError) as exc:
            return _PreparedQbItem(item=item, early_result=_failed_item(item, str(exc)))
        except Exception as exc:  # noqa: BLE001
            logger.warning("qBittorrent item preparation failed (%s)", type(exc).__name__)
            return _PreparedQbItem(
                item=item, early_result=_failed_item(item, "Failed to submit torrent to qBittorrent")
            )
