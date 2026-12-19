import asyncio
import json
from typing import Any

import httpx

from app.services.download_clients.schemas import _QbSessionState
from app.services.download_helpers import (
    build_download_telemetry,
    normalize_qb_torrent,
    safe_non_negative_int,
)

_QB_SYNC_JSON_OFFLOAD_MIN_BYTES = 65536
_QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS = 200
_QB_JSON_ENCODE_OFFLOAD_MIN_ITEMS = 100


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
    payload = {"client_id": client_id, "torrents": torrents, **telemetry}
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


async def _decode_sync_payload(response: httpx.Response) -> dict[str, Any] | None:
    if response.status_code != 200:
        return None
    content = response.content
    try:
        if len(content) >= _QB_SYNC_JSON_OFFLOAD_MIN_BYTES:
            payload = await asyncio.to_thread(json.loads, content)
        else:
            payload = json.loads(content)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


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

    _, normalized_map = _build_full_sync_maps(raw_torrents)
    telemetry = _extract_telemetry_from_server_state(payload.get("server_state"))
    return list(normalized_map.values()), telemetry


def _valid_rid(raw_rid: Any) -> int | None:
    if isinstance(raw_rid, int) and not isinstance(raw_rid, bool) and raw_rid >= 0:
        return raw_rid
    return None


async def _apply_full_sync_snapshot(
    state: _QbSessionState,
    payload: dict[str, Any],
    *,
    offload: bool,
) -> bool:
    raw_torrents = payload.get("torrents")
    if not isinstance(raw_torrents, dict):
        return False

    if offload or len(raw_torrents) >= _QB_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS:
        raw_map, normalized_map = await asyncio.to_thread(_build_full_sync_maps, raw_torrents)
    else:
        raw_map, normalized_map = _build_full_sync_maps(raw_torrents)

    server_state = payload.get("server_state")
    state.sync_raw_torrents = raw_map
    state.sync_normalized_torrents = normalized_map
    state.sync_server_state = dict(server_state) if isinstance(server_state, dict) else {}
    state.sync_telemetry = _extract_telemetry_from_server_state(state.sync_server_state)
    state.sync_initialized = True
    next_rid = _valid_rid(payload.get("rid"))
    if next_rid is not None:
        state.sync_rid = next_rid
    state.sync_cached_json = None
    return True


def _merge_delta_torrents(state: _QbSessionState, raw_torrents: dict[str, Any]) -> bool:
    changed = False
    for torrent_hash, patch in raw_torrents.items():
        if not isinstance(patch, dict):
            continue
        existing = state.sync_raw_torrents.get(torrent_hash)
        merged = {**existing, **patch} if existing is not None else dict(patch)
        if not merged.get("hash"):
            merged["hash"] = torrent_hash
        state.sync_raw_torrents[torrent_hash] = merged
        normalized = normalize_qb_torrent(merged)
        if normalized is not None:
            state.sync_normalized_torrents[torrent_hash] = normalized
        else:
            state.sync_normalized_torrents.pop(torrent_hash, None)
        changed = True
    return changed


def _remove_delta_torrents(state: _QbSessionState, torrents_removed: list[Any]) -> bool:
    changed = False
    for removed_hash in torrents_removed:
        if isinstance(removed_hash, str):
            had_raw = state.sync_raw_torrents.pop(removed_hash, None) is not None
            had_norm = state.sync_normalized_torrents.pop(removed_hash, None) is not None
            if had_raw or had_norm:
                changed = True
    return changed


def _apply_incremental_sync_delta(state: _QbSessionState, payload: dict[str, Any]) -> bool:
    raw_torrents = payload.get("torrents")
    torrents_removed = payload.get("torrents_removed")
    server_state = payload.get("server_state")

    if raw_torrents is not None and not isinstance(raw_torrents, dict):
        return False
    if torrents_removed is not None and not isinstance(torrents_removed, list):
        return False
    if server_state is not None and not isinstance(server_state, dict):
        return False

    changed = _merge_delta_torrents(state, raw_torrents) if raw_torrents else False
    if torrents_removed and _remove_delta_torrents(state, torrents_removed):
        changed = True

    if server_state:
        state.sync_server_state.update(server_state)
        new_telemetry = _extract_telemetry_from_server_state(state.sync_server_state)
        if new_telemetry != state.sync_telemetry:
            state.sync_telemetry = new_telemetry
            changed = True

    next_rid = _valid_rid(payload.get("rid"))
    if next_rid is not None:
        state.sync_rid = next_rid
    if changed:
        state.sync_cached_json = None
    return True


async def _ensure_cached_sync_json(
    state: _QbSessionState,
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
) -> bytes:
    if state.sync_cached_json is not None and state.sync_cached_client_id == client_id:
        return state.sync_cached_json
    if len(torrents) >= _QB_JSON_ENCODE_OFFLOAD_MIN_ITEMS:
        encoded = await asyncio.to_thread(_encode_torrents_response_json, client_id, torrents, telemetry)
    else:
        encoded = _encode_torrents_response_json(client_id, torrents, telemetry)
    state.sync_cached_client_id = client_id
    state.sync_cached_json = encoded
    return encoded
