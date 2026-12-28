import asyncio
import json
import time
from typing import Any

import httpx

from app.services.download_clients.schemas import TransmissionSessionState
from app.services.download_clients.sync_common import (
    JSON_ENCODE_OFFLOAD_MIN_ITEMS,
    SYNC_JSON_OFFLOAD_MIN_BYTES,
    SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS,
    decode_json_bytes,
    encode_torrent_fragment_json,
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


def _should_force_tr_full_sync(state: TransmissionSessionState, poll_started_at: float) -> bool:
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


def _extract_entry_labels(entry: dict[str, Any]) -> set[str]:
    raw_tags = entry.get("tags")
    if not isinstance(raw_tags, list):
        return set()
    labels: set[str] = set()
    for tag in raw_tags:
        if isinstance(tag, str):
            cleaned = tag.strip()
            if cleaned:
                labels.add(cleaned)
    return labels


def _apply_label_count_deltas(label_counts: dict[str, int], deltas: dict[str, int]) -> bool:
    membership_changed = False
    for lbl, delta in deltas.items():
        if delta == 0:
            continue
        prev = label_counts.get(lbl, 0)
        nxt = prev + delta
        if nxt <= 0:
            if lbl in label_counts:
                del label_counts[lbl]
                membership_changed = True
        else:
            label_counts[lbl] = nxt
            if prev <= 0:
                membership_changed = True
    return membership_changed


def _derive_sorted_labels_from_normalized(
    normalized_map: dict[str, dict[str, Any]],
) -> list[str]:
    labels: set[str] = set()
    for entry in normalized_map.values():
        labels.update(_extract_entry_labels(entry))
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
) -> tuple[dict[int, str], dict[str, dict[str, Any]], dict[str, bytes], dict[str, int], list[str]]:
    id_to_hash, normalized_map = _build_full_tr_sync_maps(raw_torrents)
    fragments_map: dict[str, bytes] = {}
    label_counts: dict[str, int] = {}
    for info_hash, normalized in normalized_map.items():
        fragments_map[info_hash] = encode_torrent_fragment_json(normalized)
        for lbl in _extract_entry_labels(normalized):
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
    return id_to_hash, normalized_map, fragments_map, label_counts, sorted(label_counts)


async def _apply_tr_full_snapshot(
    state: TransmissionSessionState,
    raw_torrents: list[Any],
    telemetry: dict[str, Any],
    *,
    offload: bool,
    synced_at: float | None = None,
) -> None:
    if offload or len(raw_torrents) >= _TR_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS:
        id_to_hash, normalized_map, fragments_map, label_counts, sorted_labels = await asyncio.to_thread(
            _build_full_tr_sync_maps_with_labels, raw_torrents
        )
    else:
        id_to_hash, normalized_map, fragments_map, label_counts, sorted_labels = _build_full_tr_sync_maps_with_labels(
            raw_torrents
        )

    ts = synced_at if synced_at is not None else time.monotonic()
    state.sync_id_to_hash = id_to_hash
    state.sync_normalized_torrents = normalized_map
    state.sync_torrent_json_fragments = fragments_map
    state.sync_label_counts = label_counts
    state.sync_telemetry = dict(telemetry)
    state.sync_initialized = True
    state.sync_session_id = state.session_id
    state.sync_last_updated_at = ts
    state.sync_last_full_at = ts
    state.cached_labels = sorted_labels
    state.labels_cached_until = ts + _TRANSMISSION_LABELS_CACHE_TTL_SECONDS
    state.invalidate_sync_response_cache()


def _build_tr_delta_updates(
    existing_normalized: dict[str, dict[str, Any]],
    raw_torrents: list[Any],
) -> tuple[dict[int, str], dict[str, dict[str, Any]], dict[str, bytes], dict[str, int]]:
    id_to_hash, normalized_map = _build_full_tr_sync_maps(raw_torrents)
    changed_normalized: dict[str, dict[str, Any]] = {}
    changed_fragments: dict[str, bytes] = {}
    label_deltas: dict[str, int] = {}
    for info_hash, normalized in normalized_map.items():
        existing = existing_normalized.get(info_hash)
        if existing == normalized:
            continue
        changed_normalized[info_hash] = normalized
        changed_fragments[info_hash] = encode_torrent_fragment_json(normalized)
        old_labels = _extract_entry_labels(existing) if existing is not None else set()
        new_labels = _extract_entry_labels(normalized)
        for lbl in old_labels - new_labels:
            label_deltas[lbl] = label_deltas.get(lbl, 0) - 1
        for lbl in new_labels - old_labels:
            label_deltas[lbl] = label_deltas.get(lbl, 0) + 1
    return id_to_hash, changed_normalized, changed_fragments, label_deltas


def _commit_tr_delta_maps(
    state: TransmissionSessionState,
    id_to_hash: dict[int, str],
    changed_normalized: dict[str, dict[str, Any]],
    changed_fragments: dict[str, bytes],
    label_deltas: dict[str, int],
) -> tuple[bool, bool]:
    if id_to_hash:
        state.sync_id_to_hash.update(id_to_hash)
    if not changed_normalized:
        return False, False
    state.sync_normalized_torrents.update(changed_normalized)
    state.sync_torrent_json_fragments.update(changed_fragments)
    labels_changed = _apply_label_count_deltas(state.sync_label_counts, label_deltas) if label_deltas else False
    return True, labels_changed


def _is_tr_sync_generation_stale(
    state: TransmissionSessionState,
    expected_sync_generation: int | None,
) -> bool:
    return expected_sync_generation is not None and (
        state.sync_generation != expected_sync_generation or not state.sync_initialized
    )


async def _merge_tr_delta_entries(
    state: TransmissionSessionState,
    raw_torrents: list[Any],
    *,
    offload: bool = False,
    expected_sync_generation: int | None = None,
) -> tuple[bool, bool] | None:
    if offload or len(raw_torrents) >= _TR_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS:
        id_to_hash, changed_normalized, changed_fragments, label_deltas = await asyncio.to_thread(
            _build_tr_delta_updates,
            dict(state.sync_normalized_torrents),
            raw_torrents,
        )
    else:
        id_to_hash, changed_normalized, changed_fragments, label_deltas = _build_tr_delta_updates(
            state.sync_normalized_torrents,
            raw_torrents,
        )
    if _is_tr_sync_generation_stale(state, expected_sync_generation):
        return None
    return _commit_tr_delta_maps(state, id_to_hash, changed_normalized, changed_fragments, label_deltas)


def _remove_tr_delta_ids(state: TransmissionSessionState, removed_ids: list[Any]) -> tuple[bool, bool]:
    changed = False
    labels_changed = False
    for raw_id in removed_ids:
        tid = _valid_torrent_id(raw_id)
        if tid is None:
            continue
        info_hash = state.sync_id_to_hash.pop(tid, None)
        if info_hash is not None:
            removed_entry = state.sync_normalized_torrents.pop(info_hash, None)
            state.sync_torrent_json_fragments.pop(info_hash, None)
            if removed_entry is not None:
                removed_deltas = {lbl: -1 for lbl in _extract_entry_labels(removed_entry)}
                if removed_deltas and _apply_label_count_deltas(state.sync_label_counts, removed_deltas):
                    labels_changed = True
            changed = True
    return changed, labels_changed


def _finalize_tr_delta_state(
    state: TransmissionSessionState,
    telemetry: dict[str, Any],
    *,
    changed: bool,
    labels_changed: bool,
    synced_at: float | None,
) -> None:
    if telemetry != state.sync_telemetry:
        state.sync_telemetry = dict(telemetry)
        changed = True
    ts = synced_at if synced_at is not None else time.monotonic()
    state.sync_last_updated_at = ts
    if labels_changed or state.labels_cached_until <= 0.0:
        state.cached_labels = sorted(state.sync_label_counts)
    state.labels_cached_until = ts + _TRANSMISSION_LABELS_CACHE_TTL_SECONDS
    if changed:
        state.invalidate_sync_response_cache()


async def _apply_tr_delta(
    state: TransmissionSessionState,
    raw_torrents: list[Any],
    removed_ids: list[Any] | None,
    telemetry: dict[str, Any],
    *,
    offload: bool = False,
    synced_at: float | None = None,
    expected_sync_generation: int | None = None,
) -> bool:
    if _is_tr_sync_generation_stale(state, expected_sync_generation):
        return False
    changed = False
    labels_changed = False
    if raw_torrents:
        merge_result = await _merge_tr_delta_entries(
            state,
            raw_torrents,
            offload=offload,
            expected_sync_generation=expected_sync_generation,
        )
        if merge_result is None:
            return False
        changed, labels_changed = merge_result
    if _is_tr_sync_generation_stale(state, expected_sync_generation):
        return False
    if removed_ids:
        rem_changed, rem_labels_changed = _remove_tr_delta_ids(state, removed_ids)
        changed = changed or rem_changed
        labels_changed = labels_changed or rem_labels_changed
    _finalize_tr_delta_state(
        state,
        telemetry,
        changed=changed,
        labels_changed=labels_changed,
        synced_at=synced_at,
    )
    return True


async def _ensure_cached_tr_sync_json(
    state: TransmissionSessionState,
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
    *,
    expected_sync_generation: int | None = None,
) -> bytes:
    can_store = (
        (lambda: state.sync_generation == expected_sync_generation and state.sync_initialized)
        if expected_sync_generation is not None
        else None
    )
    return await ensure_cached_sync_json(
        state,
        client_id,
        torrents,
        telemetry,
        encoder=_encode_tr_torrents_response_json,
        normalized_torrents=state.sync_normalized_torrents,
        fragments=state.sync_torrent_json_fragments,
        can_store=can_store,
    )
