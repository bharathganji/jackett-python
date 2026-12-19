import asyncio
import logging
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.services.download_clients.http import _failed_item, _remaining_budget
from app.services.download_clients.schemas import DownloadItemResult, _ValidatedItem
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


@dataclass
class _PreparedQbItem:
    item: _ValidatedItem
    data: dict[str, str] | None = None
    files: dict[str, tuple[str, bytes, str]] | None = None
    resolved_hash: str | None = None
    requested_paused: bool = False
    early_result: DownloadItemResult | None = None


def _build_qb_form_data(
    category: str | None,
    tags: list[str],
    paused: bool,
    save_path: str | None,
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
    data = _build_qb_form_data(item_category, item_tags, effective_paused, item_save_path)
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
    data = _build_qb_form_data(category, tags, paused, save_path)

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
