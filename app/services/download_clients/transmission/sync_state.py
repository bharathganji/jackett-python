import asyncio
import json
import time
from typing import Any

import httpx

from app.services.download_clients.schemas import _TransmissionSessionState
from app.services.download_clients.sync_common import (
    JSON_ENCODE_OFFLOAD_MIN_ITEMS,
    SYNC_JSON_OFFLOAD_MIN_BYTES,
    SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS,
    decode_json_bytes,
    encode_torrents_response_json,
    ensure_cached_sync_json,
)
from app.services.download_helpers import normalize_transmission_torrent

_TR_SYNC_JSON_OFFLOAD_MIN_BYTES = SYNC_JSON_OFFLOAD_MIN_BYTES
_TR_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS = SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS
_TR_JSON_ENCODE_OFFLOAD_MIN_ITEMS = JSON_ENCODE_OFFLOAD_MIN_ITEMS
_TRANSMISSION_SESSION_TELEMETRY_TTL_SECONDS = 20.0
_TRANSMISSION_DELTA_MAX_AGE_SECONDS = 45.0
_TRANSMISSION_FULL_RESYNC_INTERVAL_SECONDS = 300.0
_TRANSMISSION_LABELS_CACHE_TTL_SECONDS = 30.0


def _should_force_tr_full_sync(state: _TransmissionSessionState, poll_started_at: float) -> bool:
    if not state.sync_initialized:
        return True
    if state.sync_session_id is not None and state.session_id != state.sync_session_id:
        return True
    if state.sync_last_updated_at <= 0.0 or (poll_started_at - state.sync_last_updated_at) >= (
        _TRANSMISSION_DELTA_MAX_AGE_SECONDS
    ):
        return True
    return state.sync_last_full_at <= 0.0 or (poll_started_at - state.sync_last_full_at) >= (
        _TRANSMISSION_FULL_RESYNC_INTERVAL_SECONDS
    )


def _valid_torrent_id(raw_id: Any) -> int | None:
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return raw_id
    return None


def _encode_tr_torrents_response_json(
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
) -> bytes:
    return encode_torrents_response_json(client_id, torrents, telemetry)


async def _decode_tr_sync_body(response: httpx.Response) -> dict[str, Any] | None:
    if response.status_code != 200:
        return None
    try:
        body = await decode_json_bytes(response.content, min_bytes=_TR_SYNC_JSON_OFFLOAD_MIN_BYTES)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(body, dict) or body.get("result") != "success":
        return None
    return body


def _derive_sorted_labels_from_normalized(
    normalized_map: dict[str, dict[str, Any]],
) -> list[str]:
    labels: set[str] = set()
    for entry in normalized_map.values():
        raw_tags = entry.get("tags")
        if isinstance(raw_tags, list):
            for tag in raw_tags:
                if isinstance(tag, str):
                    cleaned = tag.strip()
                    if cleaned:
                        labels.add(cleaned)
    return sorted(labels)


def _build_full_tr_sync_maps(
    raw_torrents: list[Any],
) -> tuple[dict[int, str], dict[str, dict[str, Any]]]:
    id_to_hash: dict[int, str] = {}
    normalized_map: dict[str, dict[str, Any]] = {}
    for entry in raw_torrents:
        if not isinstance(entry, dict):
            continue
        normalized = normalize_transmission_torrent(entry)
        if normalized is None:
            continue
        info_hash = normalized["info_hash"]
        normalized_map[info_hash] = normalized
        tid = _valid_torrent_id(entry.get("id"))
        if tid is not None:
            id_to_hash[tid] = info_hash
    return id_to_hash, normalized_map


def _build_full_tr_sync_maps_with_labels(
    raw_torrents: list[Any],
) -> tuple[dict[int, str], dict[str, dict[str, Any]], list[str]]:
    id_to_hash, normalized_map = _build_full_tr_sync_maps(raw_torrents)
    return id_to_hash, normalized_map, _derive_sorted_labels_from_normalized(normalized_map)


async def _apply_tr_full_snapshot(
    state: _TransmissionSessionState,
    raw_torrents: list[Any],
    telemetry: dict[str, Any],
    *,
    offload: bool,
    synced_at: float | None = None,
) -> None:
    if offload or len(raw_torrents) >= _TR_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS:
        id_to_hash, normalized_map, sorted_labels = await asyncio.to_thread(
            _build_full_tr_sync_maps_with_labels, raw_torrents
        )
    else:
        id_to_hash, normalized_map, sorted_labels = _build_full_tr_sync_maps_with_labels(raw_torrents)

    ts = synced_at if synced_at is not None else time.monotonic()
    state.sync_id_to_hash = id_to_hash
    state.sync_normalized_torrents = normalized_map
    state.sync_telemetry = dict(telemetry)
    state.sync_initialized = True
    state.sync_session_id = state.session_id
    state.sync_last_updated_at = ts
    state.sync_last_full_at = ts
    state.cached_labels = sorted_labels
    state.labels_cached_until = ts + _TRANSMISSION_LABELS_CACHE_TTL_SECONDS
    state.invalidate_sync_response_cache()


def _commit_tr_delta_maps(
    state: _TransmissionSessionState,
    id_to_hash: dict[int, str],
    normalized_map: dict[str, dict[str, Any]],
) -> bool:
    changed = False
    if id_to_hash:
        state.sync_id_to_hash.update(id_to_hash)
    for info_hash, normalized in normalized_map.items():
        existing = state.sync_normalized_torrents.get(info_hash)
        if existing != normalized:
            state.sync_normalized_torrents[info_hash] = normalized
            changed = True
    return changed


async def _merge_tr_delta_entries(
    state: _TransmissionSessionState,
    raw_torrents: list[Any],
    *,
    offload: bool = False,
) -> bool:
    if offload or len(raw_torrents) >= _TR_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS:
        id_to_hash, normalized_map = await asyncio.to_thread(_build_full_tr_sync_maps, raw_torrents)
    else:
        id_to_hash, normalized_map = _build_full_tr_sync_maps(raw_torrents)
    return _commit_tr_delta_maps(state, id_to_hash, normalized_map)


def _remove_tr_delta_ids(state: _TransmissionSessionState, removed_ids: list[Any]) -> bool:
    changed = False
    for raw_id in removed_ids:
        tid = _valid_torrent_id(raw_id)
        if tid is None:
            continue
        info_hash = state.sync_id_to_hash.pop(tid, None)
        if info_hash is not None:
            state.sync_normalized_torrents.pop(info_hash, None)
            changed = True
    return changed


async def _apply_tr_delta(
    state: _TransmissionSessionState,
    raw_torrents: list[Any],
    removed_ids: list[Any] | None,
    telemetry: dict[str, Any],
    *,
    offload: bool = False,
    synced_at: float | None = None,
) -> None:
    changed = await _merge_tr_delta_entries(state, raw_torrents, offload=offload) if raw_torrents else False
    if removed_ids and _remove_tr_delta_ids(state, removed_ids):
        changed = True
    if telemetry != state.sync_telemetry:
        state.sync_telemetry = dict(telemetry)
        changed = True
    ts = synced_at if synced_at is not None else time.monotonic()
    state.sync_last_updated_at = ts
    if changed or state.labels_cached_until <= 0.0:
        state.cached_labels = _derive_sorted_labels_from_normalized(state.sync_normalized_torrents)
    state.labels_cached_until = ts + _TRANSMISSION_LABELS_CACHE_TTL_SECONDS
    if changed:
        state.invalidate_sync_response_cache()


async def _ensure_cached_tr_sync_json(
    state: _TransmissionSessionState,
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
) -> bytes:
    return await ensure_cached_sync_json(
        state,
        client_id,
        torrents,
        telemetry,
        encoder=_encode_tr_torrents_response_json,
    )
