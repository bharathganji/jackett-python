import asyncio
import json
import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings
from app.services.download_clients.config import _client_info
from app.services.download_clients.http import (
    _acquire_download_http_client,
    _acquire_lock_with_deadline,
    _failed_item,
    _get_qb_session_state,
    _remaining_budget,
    _require_budget,
    _run_primary_with_telemetry,
)
from app.services.download_clients.schemas import (
    _TRANSPORT_ERRORS,
    DownloadClientInfo,
    DownloadClientUpstreamError,
    DownloadItemResult,
    TorrentAction,
    _ConfiguredClient,
    _QbSessionState,
    _ValidatedItem,
)
from app.services.download_helpers import (
    extract_magnet_infohash,
    extract_torrent_bytes_infohash,
    normalize_qb_torrent,
)
from app.services.http_client import is_secure_url
from app.services.torrent_proxy import (
    TorrentFetchError,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    fetch_jackett_torrent,
    sanitize_torrent_filename,
)

logger = logging.getLogger(__name__)

_QB_HASH_CHUNK_SIZE = 25


@dataclass
class _PreparedQbItem:
    item: _ValidatedItem
    data: dict[str, str] | None = None
    files: dict[str, tuple[str, bytes, str]] | None = None
    resolved_hash: str | None = None
    early_result: DownloadItemResult | None = None


async def _qb_login(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    *,
    timeout: float | None = None,
) -> bool:
    """Authenticate with qBittorrent Web API when credentials are configured."""
    if not cfg.username and not cfg.password:
        return True
    if not is_secure_url(cfg.url):
        logger.warning("Refusing to send qBittorrent credentials over an insecure URL")
        return False
    kwargs: dict[str, Any] = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
        async with asyncio.timeout(timeout):
            response = await client.post(
                f"{cfg.url}/api/v2/auth/login",
                data={"username": cfg.username, "password": cfg.password},
                **kwargs,
            )
    else:
        response = await client.post(
            f"{cfg.url}/api/v2/auth/login",
            data={"username": cfg.username, "password": cfg.password},
        )
    return response.status_code == 200 and response.text.strip().lower() == "ok."


async def _qb_ensure_authenticated(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> bool:
    if not cfg.username and not cfg.password:
        return True
    if state.authenticated:
        return True
    if deadline is not None:
        async with _acquire_lock_with_deadline(state.lock, deadline, timeout):
            if state.authenticated:
                return True
            step_timeout = _require_budget(deadline, timeout)
            ok = await _qb_login(client, cfg, timeout=step_timeout)
            state.authenticated = ok
            if ok:
                state.generation += 1
            return ok
    async with state.lock:
        if state.authenticated:
            return True
        ok = await _qb_login(client, cfg, timeout=timeout)
        state.authenticated = ok
        if ok:
            state.generation += 1
        return ok


async def _qb_reauthenticate(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    failed_generation: int,
    timeout: float,
    *,
    deadline: float | None = None,
) -> bool:
    if not cfg.username and not cfg.password:
        return False
    if deadline is not None:
        async with _acquire_lock_with_deadline(state.lock, deadline, timeout):
            if state.authenticated and state.generation != failed_generation:
                return True
            state.authenticated = False
            step_timeout = _require_budget(deadline, timeout)
            ok = await _qb_login(client, cfg, timeout=step_timeout)
            state.authenticated = ok
            if ok:
                state.generation += 1
            return ok
    async with state.lock:
        if state.authenticated and state.generation != failed_generation:
            return True
        state.authenticated = False
        ok = await _qb_login(client, cfg, timeout=timeout)
        state.authenticated = ok
        if ok:
            state.generation += 1
        return ok


async def _qb_get_once(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, str] | None,
    timeout: float,
    deadline: float | None,
) -> httpx.Response:
    step_timeout = _require_budget(deadline, timeout) if deadline is not None else timeout
    async with asyncio.timeout(step_timeout):
        return await client.get(url, params=params, timeout=step_timeout)


async def _qb_post_once(
    client: httpx.AsyncClient,
    url: str,
    data: dict[str, str],
    files: dict[str, tuple[str, bytes, str]] | None,
    timeout: float,
    deadline: float | None,
) -> httpx.Response:
    step_timeout = _require_budget(deadline, timeout) if deadline is not None else timeout
    async with asyncio.timeout(step_timeout):
        return await client.post(url, data=data, files=files, timeout=step_timeout)


async def _qb_get_authed(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    path: str,
    timeout: float,
    *,
    params: dict[str, str] | None = None,
    deadline: float | None = None,
) -> httpx.Response:
    gen = state.generation
    url = f"{cfg.url}{path}"
    response = await _qb_get_once(client, url, params, timeout, deadline)
    if response.status_code in (401, 403) and await _qb_reauthenticate(
        client, cfg, state, gen, timeout, deadline=deadline
    ):
        response = await _qb_get_once(client, url, params, timeout, deadline)
    return response


async def _qb_post_authed(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    path: str,
    data: dict[str, str],
    timeout: float,
    *,
    files: dict[str, tuple[str, bytes, str]] | None = None,
    deadline: float | None = None,
) -> httpx.Response:
    gen = state.generation
    url = f"{cfg.url}{path}"
    response = await _qb_post_once(client, url, data, files, timeout, deadline)
    if response.status_code in (401, 403) and await _qb_reauthenticate(
        client, cfg, state, gen, timeout, deadline=deadline
    ):
        response = await _qb_post_once(client, url, data, files, timeout, deadline)
    return response


def _extract_qb_category_save_paths(payload: Any) -> tuple[list[str], dict[str, str]]:
    if not isinstance(payload, dict):
        return [], {}
    categories = sorted(payload.keys())
    save_paths: dict[str, str] = {}
    for key in categories:
        entry = payload.get(key)
        if isinstance(entry, dict):
            raw_path = entry.get("savePath")
            if isinstance(raw_path, str) and raw_path.strip():
                save_paths[key] = raw_path.strip()
    return categories, save_paths


async def _qb_fetch_tags_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> list[str]:
    try:
        response = await _qb_get_authed(client, cfg, state, "/api/v2/torrents/tags", timeout, deadline=deadline)
        if response.status_code != 200:
            return []
        raw = response.json()
        if not isinstance(raw, list):
            return []
        return sorted({t.strip() for t in raw if isinstance(t, str) and t.strip()})
    except Exception:  # noqa: BLE001
        return []


async def _qb_fetch_default_save_path_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> str | None:
    try:
        response = await _qb_get_authed(client, cfg, state, "/api/v2/app/defaultSavePath", timeout, deadline=deadline)
        if response.status_code != 200:
            return None
        text = response.text.strip()
        return text or None
    except Exception:  # noqa: BLE001
        return None


async def _probe_qbittorrent(cfg: _ConfiguredClient, timeout: float) -> DownloadClientInfo:
    deadline = time.monotonic() + timeout
    try:
        async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
            state = _get_qb_session_state(cfg, client)
            auth_remaining = _remaining_budget(deadline, timeout)
            if auth_remaining is None:
                return _client_info(cfg, reachable=False, categories=[])
            if not await _qb_ensure_authenticated(client, cfg, state, auth_remaining, deadline=deadline):
                return _client_info(cfg, reachable=False, categories=[])

            meta_remaining = _remaining_budget(deadline, timeout)
            if meta_remaining is None:
                return _client_info(cfg, reachable=False, categories=[])

            response, telemetry = await _run_primary_with_telemetry(
                _qb_get_authed(client, cfg, state, "/api/v2/torrents/categories", meta_remaining, deadline=deadline),
                [
                    (_qb_fetch_tags_best_effort(client, cfg, state, meta_remaining, deadline=deadline), []),
                    (
                        _qb_fetch_default_save_path_best_effort(client, cfg, state, meta_remaining, deadline=deadline),
                        None,
                    ),
                ],
                deadline=deadline,
            )
            available_tags, default_save_path = telemetry[0], telemetry[1]
            if response.status_code != 200:
                return _client_info(cfg, reachable=False, categories=[])

            categories, category_save_paths = _extract_qb_category_save_paths(response.json())
            return _client_info(
                cfg,
                reachable=True,
                categories=categories,
                category_save_paths=category_save_paths,
                available_tags=available_tags,
                default_save_path=default_save_path,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent probe failed (%s)", type(exc).__name__)
        return _client_info(cfg, reachable=False, categories=[])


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


async def _prepare_qb_payload(
    item: _ValidatedItem,
    category: str | None,
    tags: list[str],
    paused: bool,
    save_path: str | None,
    settings: Settings,
    fetch_timeout: float,
) -> tuple[dict[str, str], dict[str, tuple[str, bytes, str]] | None, str | None]:
    data: dict[str, str] = {"paused": "true" if paused else "false"}
    if category:
        data["category"] = category
    if tags:
        cleaned_tags = [tag.strip() for tag in tags if tag.strip()]
        if cleaned_tags:
            data["tags"] = ",".join(cleaned_tags)
    if save_path:
        data["savepath"] = save_path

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
            item_save_path = item.save_path if item.save_path is not None else save_path
            data, files, resolved_hash = await _prepare_qb_payload(
                item, item_category, item_tags, item_paused, item_save_path, settings, fetch_timeout
            )
            return _PreparedQbItem(item=item, data=data, files=files, resolved_hash=resolved_hash)
        except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError) as exc:
            return _PreparedQbItem(item=item, early_result=_failed_item(item, str(exc)))
        except Exception as exc:  # noqa: BLE001
            logger.warning("qBittorrent item preparation failed (%s)", type(exc).__name__)
            return _PreparedQbItem(
                item=item, early_result=_failed_item(item, "Failed to submit torrent to qBittorrent")
            )


async def _submit_prepared_qb_item(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    prepared: _PreparedQbItem,
    state: _QbSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
    claimed_hashes: set[str],
    semaphore: asyncio.Semaphore,
) -> DownloadItemResult:
    item = prepared.item
    if prepared.early_result is not None:
        return prepared.early_result

    async with semaphore:
        if abort_event.is_set():
            if prepared.resolved_hash:
                claimed_hashes.discard(prepared.resolved_hash)
            return _failed_item(item, "qBittorrent is unreachable")

        client_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if client_timeout is None:
            if prepared.resolved_hash:
                claimed_hashes.discard(prepared.resolved_hash)
            return _failed_item(item, "Batch download deadline exceeded")

        assert prepared.data is not None
        try:
            response = await _qb_post_add(client, cfg, state, prepared.data, prepared.files, client_timeout)
            return _parse_qb_add_response(item, response)
        except _TRANSPORT_ERRORS as exc:
            if prepared.resolved_hash:
                claimed_hashes.discard(prepared.resolved_hash)
            abort_event.set()
            logger.warning("qBittorrent transport failure; aborting remaining batch items (%s)", type(exc).__name__)
            return _failed_item(item, "Failed to connect to qBittorrent")
        except Exception as exc:  # noqa: BLE001
            if prepared.resolved_hash:
                claimed_hashes.discard(prepared.resolved_hash)
            logger.warning("qBittorrent item submission failed (%s)", type(exc).__name__)
            return _failed_item(item, "Failed to submit torrent to qBittorrent")


def _mark_duplicates_and_claim(
    prepared_items: list[_PreparedQbItem],
    existing_hashes: set[str],
    claimed_hashes: set[str],
) -> None:
    for entry in prepared_items:
        if entry.early_result is not None:
            continue
        item_hash = entry.resolved_hash
        if not item_hash:
            continue
        if item_hash in existing_hashes or item_hash in claimed_hashes:
            entry.early_result = DownloadItemResult(
                index=entry.item.index,
                id=entry.item.id,
                title=entry.item.title,
                status="duplicate",
            )
        else:
            claimed_hashes.add(item_hash)


def _partition_upfront_qb_items(
    items: list[_ValidatedItem],
    existing_hashes: set[str],
    claimed_hashes: set[str],
) -> tuple[dict[int, _PreparedQbItem], list[_ValidatedItem]]:
    prepared_by_index: dict[int, _PreparedQbItem] = {}
    to_prepare: list[_ValidatedItem] = []
    for item in items:
        if item.info_hash and (item.info_hash in existing_hashes or item.info_hash in claimed_hashes):
            prepared_by_index[item.index] = _PreparedQbItem(
                item=item,
                resolved_hash=item.info_hash,
                early_result=DownloadItemResult(index=item.index, id=item.id, title=item.title, status="duplicate"),
            )
            continue
        if item.info_hash:
            claimed_hashes.add(item.info_hash)
        to_prepare.append(item)
    return prepared_by_index, to_prepare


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

            claimed_hashes: set[str] = set()
            prepared_by_index, to_prepare = _partition_upfront_qb_items(items, existing_hashes, claimed_hashes)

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

            _mark_duplicates_and_claim(
                [p for p in prepared_list if not p.item.info_hash], existing_hashes, claimed_hashes
            )
            prepared_by_index.update({p.item.index: p for p in prepared_list})

            ordered_prepared = [prepared_by_index[item.index] for item in items]
            results = await asyncio.gather(
                *(
                    _submit_prepared_qb_item(
                        client, cfg, entry, state, settings, deadline, abort_event, claimed_hashes, semaphore
                    )
                    for entry in ordered_prepared
                )
            )
            return list(results)
    except Exception as exc:  # noqa: BLE001
        logger.warning("qBittorrent batch connection failed (%s)", type(exc).__name__)
        return [_failed_item(item, "Failed to connect to qBittorrent") for item in items]


def _safe_non_negative_metric(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


async def _qb_fetch_transfer_info_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> tuple[int | None, int | None]:
    try:
        response = await _qb_get_authed(client, cfg, state, "/api/v2/transfer/info", timeout, deadline=deadline)
        if response.status_code != 200:
            return None, None
        payload = json.loads(response.content)
        if not isinstance(payload, dict):
            return None, None
        return (
            _safe_non_negative_metric(payload.get("dl_info_speed")),
            _safe_non_negative_metric(payload.get("up_info_speed")),
        )
    except Exception:  # noqa: BLE001
        return None, None


async def _qb_fetch_speed_limit_mode_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> bool | None:
    try:
        response = await _qb_get_authed(
            client, cfg, state, "/api/v2/transfer/speedLimitsMode", timeout, deadline=deadline
        )
        if response.status_code != 200:
            return None
        text = response.text.strip()
        if text == "1":
            return True
        if text == "0":
            return False
        return None
    except Exception:  # noqa: BLE001
        return None


def _build_qb_telemetry(
    free_space_bytes: int | None,
    dl_speed: int | None,
    up_speed: int | None,
    alt_speed_enabled: bool | None,
) -> dict[str, Any]:
    candidates: dict[str, Any] = {
        "free_space_bytes": free_space_bytes,
        "download_speed": dl_speed,
        "upload_speed": up_speed,
        "alt_speed_enabled": alt_speed_enabled,
    }
    return {key: val for key, val in candidates.items() if val is not None}


def _parse_qb_sync_maindata_snapshot(response: httpx.Response) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    if response.status_code != 200:
        return None
    try:
        payload = json.loads(response.content)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_torrents = payload.get("torrents")
    if not isinstance(raw_torrents, dict):
        return None

    torrents: list[dict[str, Any]] = []
    for torrent_hash, entry in raw_torrents.items():
        if not isinstance(entry, dict):
            continue
        item_dict = entry if entry.get("hash") else {**entry, "hash": torrent_hash}
        normalized = normalize_qb_torrent(item_dict)
        if normalized is not None:
            torrents.append(normalized)

    server_state = payload.get("server_state")
    if isinstance(server_state, dict):
        free_space_bytes = _safe_non_negative_metric(server_state.get("free_space_on_disk"))
        dl_speed = _safe_non_negative_metric(server_state.get("dl_info_speed"))
        up_speed = _safe_non_negative_metric(server_state.get("up_info_speed"))
        raw_alt = server_state.get("use_alt_speed_limits")
        alt_speed_enabled = raw_alt if isinstance(raw_alt, bool) else None
    else:
        free_space_bytes = dl_speed = up_speed = None
        alt_speed_enabled = None

    telemetry = _build_qb_telemetry(free_space_bytes, dl_speed, up_speed, alt_speed_enabled)
    return torrents, telemetry


async def _list_qb_torrents_fallback(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _QbSessionState,
    timeout: float,
    deadline: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    response, telemetry_vals = await _run_primary_with_telemetry(
        _qb_get_authed(client, cfg, state, "/api/v2/torrents/info", timeout, deadline=deadline),
        [
            (_qb_fetch_transfer_info_best_effort(client, cfg, state, timeout, deadline=deadline), (None, None)),
            (_qb_fetch_speed_limit_mode_best_effort(client, cfg, state, timeout, deadline=deadline), None),
        ],
        deadline=deadline,
    )
    if response.status_code != 200:
        raise DownloadClientUpstreamError(
            f"qBittorrent returned HTTP {response.status_code} while listing torrents",
            status_code=502,
        )
    try:
        payload = json.loads(response.content)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise DownloadClientUpstreamError("Invalid torrent list response from qBittorrent", status_code=502) from exc
    if not isinstance(payload, list):
        raise DownloadClientUpstreamError("Invalid torrent list response from qBittorrent", status_code=502)
    torrents: list[dict[str, Any]] = []
    for entry in payload:
        if isinstance(entry, dict):
            normalized = normalize_qb_torrent(entry)
            if normalized is not None:
                torrents.append(normalized)

    dl_speed, up_speed = telemetry_vals[0]
    alt_speed_enabled = telemetry_vals[1]
    telemetry = _build_qb_telemetry(None, dl_speed, up_speed, alt_speed_enabled)
    return torrents, telemetry


async def _list_qb_torrents_with_telemetry(
    cfg: _ConfiguredClient,
    timeout: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        sync_response = await _qb_get_authed(
            client, cfg, state, "/api/v2/sync/maindata", timeout, params={"rid": "0"}, deadline=deadline
        )
        snapshot = _parse_qb_sync_maindata_snapshot(sync_response)
        if snapshot is not None:
            return snapshot

        return await _list_qb_torrents_fallback(client, cfg, state, timeout, deadline)


async def _list_qb_torrents(cfg: _ConfiguredClient, timeout: float) -> list[dict[str, Any]]:
    torrents, _ = await _list_qb_torrents_with_telemetry(cfg, timeout)
    return torrents


async def _qb_set_speed_limit(
    cfg: _ConfiguredClient,
    alt_speed_enabled: bool | None,
    timeout: float,
) -> bool:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        async with _acquire_lock_with_deadline(state.speed_limit_lock, deadline, timeout):
            mode_resp = await _qb_get_authed(
                client, cfg, state, "/api/v2/transfer/speedLimitsMode", timeout, deadline=deadline
            )
            if mode_resp.status_code != 200 or mode_resp.text.strip() not in ("0", "1"):
                raise DownloadClientUpstreamError("Failed to query qBittorrent speed limit mode", status_code=502)
            current_enabled = mode_resp.text.strip() == "1"

            target_enabled = (not current_enabled) if alt_speed_enabled is None else alt_speed_enabled
            if target_enabled != current_enabled:
                toggle_resp = await _qb_post_authed(
                    client,
                    cfg,
                    state,
                    "/api/v2/transfer/toggleSpeedLimitsMode",
                    {},
                    timeout,
                    deadline=deadline,
                )
                if toggle_resp.status_code != 200:
                    raise DownloadClientUpstreamError(
                        f"qBittorrent rejected speed-limit toggle (HTTP {toggle_resp.status_code})",
                        status_code=502,
                    )
            return target_enabled


async def _qb_perform_action(
    cfg: _ConfiguredClient,
    action: TorrentAction,
    hashes: list[str],
    delete_files: bool,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    hashes_param = "|".join(hashes)
    async with _acquire_download_http_client(timeout, client_type="qbittorrent") as client:
        state = _get_qb_session_state(cfg, client)
        if not await _qb_ensure_authenticated(client, cfg, state, timeout, deadline=deadline):
            raise DownloadClientUpstreamError("Failed to authenticate with qBittorrent", status_code=502)

        if action == "remove":
            response = await _qb_post_authed(
                client,
                cfg,
                state,
                "/api/v2/torrents/delete",
                {"hashes": hashes_param, "deleteFiles": "true" if delete_files else "false"},
                timeout,
                deadline=deadline,
            )
        elif action == "pause":
            response = await _qb_post_authed(
                client, cfg, state, "/api/v2/torrents/pause", {"hashes": hashes_param}, timeout, deadline=deadline
            )
            if response.status_code == 404:
                response = await _qb_post_authed(
                    client, cfg, state, "/api/v2/torrents/stop", {"hashes": hashes_param}, timeout, deadline=deadline
                )
        elif action == "recheck":
            response = await _qb_post_authed(
                client, cfg, state, "/api/v2/torrents/recheck", {"hashes": hashes_param}, timeout, deadline=deadline
            )
        else:
            response = await _qb_post_authed(
                client, cfg, state, "/api/v2/torrents/resume", {"hashes": hashes_param}, timeout, deadline=deadline
            )
            if response.status_code == 404:
                response = await _qb_post_authed(
                    client, cfg, state, "/api/v2/torrents/start", {"hashes": hashes_param}, timeout, deadline=deadline
                )

        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"qBittorrent rejected {action} action (HTTP {response.status_code})",
                status_code=502,
            )
