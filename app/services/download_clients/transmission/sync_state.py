import asyncio
import json
from typing import Any

import httpx

from app.services.download_clients.schemas import _TransmissionSessionState
from app.services.download_helpers import normalize_transmission_torrent

_TR_SYNC_JSON_OFFLOAD_MIN_BYTES = 65536
_TR_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS = 200
_TR_JSON_ENCODE_OFFLOAD_MIN_ITEMS = 100
_TRANSMISSION_SESSION_TELEMETRY_TTL_SECONDS = 20.0


def _valid_torrent_id(raw_id: Any) -> int | None:
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return raw_id
    return None


def _encode_tr_torrents_response_json(
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
) -> bytes:
    payload = {"client_id": client_id, "torrents": torrents, **telemetry}
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


async def _decode_tr_sync_body(response: httpx.Response) -> dict[str, Any] | None:
    if response.status_code != 200:
        return None
    content = response.content
    try:
        if len(content) >= _TR_SYNC_JSON_OFFLOAD_MIN_BYTES:
            body = await asyncio.to_thread(json.loads, content)
        else:
            body = json.loads(content)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(body, dict) or body.get("result") != "success":
        return None
    return body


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


async def _apply_tr_full_snapshot(
    state: _TransmissionSessionState,
    raw_torrents: list[Any],
    telemetry: dict[str, Any],
    *,
    offload: bool,
) -> None:
    if offload or len(raw_torrents) >= _TR_SYNC_NORMALIZE_OFFLOAD_MIN_ITEMS:
        id_to_hash, normalized_map = await asyncio.to_thread(_build_full_tr_sync_maps, raw_torrents)
    else:
        id_to_hash, normalized_map = _build_full_tr_sync_maps(raw_torrents)

    state.sync_id_to_hash = id_to_hash
    state.sync_normalized_torrents = normalized_map
    state.sync_telemetry = dict(telemetry)
    state.sync_initialized = True
    state.sync_session_id = state.session_id
    state.sync_cached_json = None


def _merge_tr_delta_entries(state: _TransmissionSessionState, raw_torrents: list[Any]) -> bool:
    changed = False
    for entry in raw_torrents:
        if not isinstance(entry, dict):
            continue
        normalized = normalize_transmission_torrent(entry)
        if normalized is None:
            continue
        info_hash = normalized["info_hash"]
        tid = _valid_torrent_id(entry.get("id"))
        if tid is not None:
            state.sync_id_to_hash[tid] = info_hash
        existing = state.sync_normalized_torrents.get(info_hash)
        if existing != normalized:
            state.sync_normalized_torrents[info_hash] = normalized
            changed = True
    return changed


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


def _apply_tr_delta(
    state: _TransmissionSessionState,
    raw_torrents: list[Any],
    removed_ids: list[Any] | None,
    telemetry: dict[str, Any],
) -> None:
    changed = _merge_tr_delta_entries(state, raw_torrents) if raw_torrents else False
    if removed_ids and _remove_tr_delta_ids(state, removed_ids):
        changed = True
    if telemetry != state.sync_telemetry:
        state.sync_telemetry = dict(telemetry)
        changed = True
    if changed:
        state.sync_cached_json = None


async def _ensure_cached_tr_sync_json(
    state: _TransmissionSessionState,
    client_id: str,
    torrents: list[dict[str, Any]],
    telemetry: dict[str, Any],
) -> bytes:
    if state.sync_cached_json is not None and state.sync_cached_client_id == client_id:
        return state.sync_cached_json
    if len(torrents) >= _TR_JSON_ENCODE_OFFLOAD_MIN_ITEMS:
        encoded = await asyncio.to_thread(_encode_tr_torrents_response_json, client_id, torrents, telemetry)
    else:
        encoded = _encode_tr_torrents_response_json(client_id, torrents, telemetry)
    state.sync_cached_client_id = client_id
    state.sync_cached_json = encoded
    return encoded
