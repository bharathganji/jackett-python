import asyncio
import json
import time
from typing import Any

import httpx

from app.services.download_clients.schemas import DownloadClientUpstreamError, QbSessionState
from app.services.download_clients.sync_common import (
    JSON_ENCODE_OFFLOAD_MIN_ITEMS,
    SYNC_JSON_OFFLOAD_MIN_BYTES,
    SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS,
    decode_json_bytes,
    encode_torrent_fragment_json,
    encode_torrents_response_json,
    ensure_cached_sync_json,
)
from app.services.download_helpers import (
    build_download_telemetry,
    normalize_qb_torrent,
    safe_non_negative_int,
)

_QB_SYNC_JSON_OFFLOAD_MIN_BYTES = SYNC_JSON_OFFLOAD_MIN_BYTES
_QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS = SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS
_QB_JSON_ENCODE_OFFLOAD_MIN_ITEMS = JSON_ENCODE_OFFLOAD_MIN_ITEMS


def _extract_telemetry_from_server_state(server_state: Any) -> dict[str, Any]:
    if isinstance(server_state, dict):
        free_space_bytes = safe_non_negative_int(server_state.get("free_space_on_disk"))
        dl_speed = safe_non_negative_int(server_state.get("dl_info_speed"))
        up_speed = safe_non_negative_int(server_state.get("up_info_speed"))
        raw_alt = server_state.get("use_alt_speed_limits")
        alt_speed_enabled = raw_alt if isinstance(raw_alt, bool) else None
    else:
        free_space_bytes = dl_speed = up_speed = None
        alt_speed_enabled = None
    return build_download_telemetry(free_space_bytes, dl_speed, up_speed, alt_speed_enabled)


def _build_full_sync_maps(
    raw_torrents: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    raw_map: dict[str, dict[str, Any]] = {}
    normalized_map: dict[str, dict[str, Any]] = {}
    for torrent_hash, entry in raw_torrents.items():
        if not isinstance(entry, dict):
            continue
        item_dict = entry if entry.get("hash") else {**entry, "hash": torrent_hash}
        raw_map[torrent_hash] = item_dict
        normalized = normalize_qb_torrent(item_dict)
        if normalized is not None:
            normalized_map[torrent_hash] = normalized
    return raw_map, normalized_map


def _encode_torrents_response_json(
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
) -> bytes:
    return encode_torrents_response_json(client_id, torrents, telemetry)


async def _decode_sync_payload(response: httpx.Response) -> dict[str, Any] | None:
    if response.status_code != 200:
        return None
    try:
        payload = await decode_json_bytes(response.content, min_bytes=_QB_SYNC_JSON_OFFLOAD_MIN_BYTES)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _valid_rid(raw_rid: Any) -> int | None:
    if isinstance(raw_rid, int) and not isinstance(raw_rid, bool) and raw_rid >= 0:
        return raw_rid
    return None


def _build_sync_fragments(normalized_map: dict[str, dict[str, Any]]) -> dict[str, bytes]:
    return {torrent_hash: encode_torrent_fragment_json(entry) for torrent_hash, entry in normalized_map.items()}


async def _apply_full_sync_snapshot(
    state: QbSessionState,
    payload: dict[str, Any],
    *,
    offload: bool,
) -> bool:
    raw_torrents = payload.get("torrents")
    if not isinstance(raw_torrents, dict):
        return False

    if offload or len(raw_torrents) >= _QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS:
        raw_map, normalized_map = await asyncio.to_thread(_build_full_sync_maps, raw_torrents)
        fragments_map = await asyncio.to_thread(_build_sync_fragments, normalized_map)
    else:
        raw_map, normalized_map = _build_full_sync_maps(raw_torrents)
        fragments_map = _build_sync_fragments(normalized_map)

    server_state = payload.get("server_state")
    state.sync_raw_torrents = raw_map
    state.sync_normalized_torrents = normalized_map
    state.sync_torrent_json_fragments = fragments_map
    state.sync_server_state = dict(server_state) if isinstance(server_state, dict) else {}
    state.sync_telemetry = _extract_telemetry_from_server_state(state.sync_server_state)
    if isinstance(state.sync_telemetry.get("free_space_bytes"), int):
        state.last_free_space_bytes = state.sync_telemetry["free_space_bytes"]
    state.sync_initialized = True
    state.sync_updated_at = time.monotonic()
    next_rid = _valid_rid(payload.get("rid"))
    if next_rid is not None:
        state.sync_rid = next_rid
    state.invalidate_sync_response_cache()
    return True


def _build_delta_sync_updates(
    existing_raw: dict[str, dict[str, Any]],
    raw_torrents: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, bytes], list[str], bool]:
    merged_raw: dict[str, dict[str, Any]] = {}
    normalized_updates: dict[str, dict[str, Any]] = {}
    fragment_updates: dict[str, bytes] = {}
    dropped_hashes: list[str] = []
    changed = False
    for torrent_hash, patch in raw_torrents.items():
        if not isinstance(patch, dict):
            continue
        existing = existing_raw.get(torrent_hash)
        merged = {**existing, **patch} if existing is not None else dict(patch)
        if not merged.get("hash"):
            merged["hash"] = torrent_hash
        merged_raw[torrent_hash] = merged
        normalized = normalize_qb_torrent(merged)
        if normalized is not None:
            normalized_updates[torrent_hash] = normalized
            fragment_updates[torrent_hash] = encode_torrent_fragment_json(normalized)
        else:
            dropped_hashes.append(torrent_hash)
        changed = True
    return merged_raw, normalized_updates, fragment_updates, dropped_hashes, changed


def _commit_delta_sync_updates(
    state: QbSessionState,
    merged_raw: dict[str, dict[str, Any]],
    normalized_updates: dict[str, dict[str, Any]],
    fragment_updates: dict[str, bytes],
    dropped_hashes: list[str],
) -> None:
    if merged_raw:
        state.sync_raw_torrents.update(merged_raw)
    if normalized_updates:
        state.sync_normalized_torrents.update(normalized_updates)
    if fragment_updates:
        state.sync_torrent_json_fragments.update(fragment_updates)
    for dropped_hash in dropped_hashes:
        state.sync_normalized_torrents.pop(dropped_hash, None)
        state.sync_torrent_json_fragments.pop(dropped_hash, None)


async def _merge_delta_torrents(
    state: QbSessionState,
    raw_torrents: dict[str, Any],
    *,
    offload: bool = False,
) -> bool:
    if offload or len(raw_torrents) >= _QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS:
        existing_snapshot = {
            torrent_hash: existing
            for torrent_hash in raw_torrents
            if (existing := state.sync_raw_torrents.get(torrent_hash)) is not None
        }
        merged_raw, normalized_updates, fragment_updates, dropped_hashes, changed = await asyncio.to_thread(
            _build_delta_sync_updates,
            existing_snapshot,
            raw_torrents,
        )
    else:
        merged_raw, normalized_updates, fragment_updates, dropped_hashes, changed = _build_delta_sync_updates(
            state.sync_raw_torrents,
            raw_torrents,
        )
    _commit_delta_sync_updates(state, merged_raw, normalized_updates, fragment_updates, dropped_hashes)
    return changed


def _remove_delta_torrents(state: QbSessionState, torrents_removed: list[Any]) -> bool:
    changed = False
    for removed_hash in torrents_removed:
        if isinstance(removed_hash, str):
            had_raw = state.sync_raw_torrents.pop(removed_hash, None) is not None
            had_norm = state.sync_normalized_torrents.pop(removed_hash, None) is not None
            state.sync_torrent_json_fragments.pop(removed_hash, None)
            if had_raw or had_norm:
                changed = True
    return changed


async def _apply_incremental_sync_delta(
    state: QbSessionState,
    payload: dict[str, Any],
    *,
    offload: bool = False,
) -> bool:
    raw_torrents = payload.get("torrents")
    torrents_removed = payload.get("torrents_removed")
    server_state = payload.get("server_state")

    if raw_torrents is not None and not isinstance(raw_torrents, dict):
        return False
    if torrents_removed is not None and not isinstance(torrents_removed, list):
        return False
    if server_state is not None and not isinstance(server_state, dict):
        return False

    changed = await _merge_delta_torrents(state, raw_torrents, offload=offload) if raw_torrents else False
    if torrents_removed and _remove_delta_torrents(state, torrents_removed):
        changed = True

    if server_state:
        state.sync_server_state.update(server_state)
        new_telemetry = _extract_telemetry_from_server_state(state.sync_server_state)
        if isinstance(new_telemetry.get("free_space_bytes"), int):
            state.last_free_space_bytes = new_telemetry["free_space_bytes"]
        if new_telemetry != state.sync_telemetry:
            state.sync_telemetry = new_telemetry
            changed = True

    next_rid = _valid_rid(payload.get("rid"))
    if next_rid is not None:
        state.sync_rid = next_rid
    state.sync_updated_at = time.monotonic()
    if changed:
        state.invalidate_sync_response_cache()
    return True


async def _ensure_cached_sync_json(
    state: QbSessionState,
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
) -> bytes:
    return await ensure_cached_sync_json(
        state,
        client_id,
        torrents,
        telemetry,
        encoder=_encode_torrents_response_json,
        normalized_torrents=state.sync_normalized_torrents,
        fragments=state.sync_torrent_json_fragments,
    )


def _normalize_qb_torrents_list(payload: object) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        raise DownloadClientUpstreamError("Invalid torrent list response from qBittorrent", status_code=502)
    torrents: list[dict[str, Any]] = []
    for entry in payload:
        if isinstance(entry, dict):
            normalized = normalize_qb_torrent(entry)
            if normalized is not None:
                torrents.append(normalized)
    return torrents


def _decode_and_normalize_qb_torrents(raw_bytes: bytes) -> list[dict[str, Any]]:
    try:
        payload = json.loads(raw_bytes)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise DownloadClientUpstreamError("Invalid torrent list response from qBittorrent", status_code=502) from exc
    return _normalize_qb_torrents_list(payload)


async def _parse_qb_fallback_torrents(raw_bytes: bytes) -> list[dict[str, Any]]:
    if len(raw_bytes) >= _QB_SYNC_JSON_OFFLOAD_MIN_BYTES:
        return await asyncio.to_thread(_decode_and_normalize_qb_torrents, raw_bytes)
    try:
        payload = json.loads(raw_bytes)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise DownloadClientUpstreamError("Invalid torrent list response from qBittorrent", status_code=502) from exc
    if not isinstance(payload, list):
        raise DownloadClientUpstreamError("Invalid torrent list response from qBittorrent", status_code=502)
    if len(payload) >= _QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS:
        return await asyncio.to_thread(_normalize_qb_torrents_list, payload)
    return _normalize_qb_torrents_list(payload)
