import asyncio
import base64
import json
import logging
import time
from typing import Any

import httpx

from app.config import Settings
from app.services.download_clients.config import _client_info
from app.services.download_clients.http import (
    _acquire_download_http_client,
    _acquire_lock_with_deadline,
    _failed_item,
    _get_transmission_session_state,
    _remaining_budget,
    _require_budget,
    _run_primary_with_telemetry,
)
from app.services.download_clients.schemas import (
    _TRANSMISSION_LABELS_MIN_RPC,
    _TRANSMISSION_TORRENT_FIELDS,
    _TRANSPORT_ERRORS,
    DownloadClientConfigError,
    DownloadClientInfo,
    DownloadClientUpstreamError,
    DownloadItemResult,
    TorrentAction,
    _ConfiguredClient,
    _TransmissionSessionState,
    _ValidatedItem,
)
from app.services.download_helpers import normalize_transmission_torrent
from app.services.http_client import is_secure_url
from app.services.torrent_proxy import (
    TorrentFetchError,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    fetch_jackett_torrent,
)

logger = logging.getLogger(__name__)

_TRANSMISSION_LABELS_CACHE_TTL_SECONDS = 30.0


def _b64encode_ascii(payload: bytes) -> str:
    return base64.b64encode(payload).decode("ascii")


def _transmission_auth(cfg: _ConfiguredClient) -> httpx.BasicAuth | None:
    if cfg.username or cfg.password:
        return httpx.BasicAuth(cfg.username, cfg.password)
    return None


async def _transmission_post(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float | None = None,
    deadline: float | None = None,
) -> httpx.Response:
    auth = _transmission_auth(cfg)
    if auth is not None and not is_secure_url(cfg.url):
        logger.warning("Refusing to send Transmission credentials over an insecure URL")
        raise DownloadClientConfigError("Refusing to send Transmission credentials over an insecure URL")

    effective_timeout = timeout
    if deadline is not None:
        cap = timeout if timeout is not None else max(0.001, deadline - time.monotonic())
        effective_timeout = _require_budget(deadline, cap)

    kwargs: dict[str, Any] = {"json": payload, "headers": headers}
    if auth is not None:
        kwargs["auth"] = auth
    if effective_timeout is not None:
        kwargs["timeout"] = effective_timeout
        async with asyncio.timeout(effective_timeout):
            return await client.post(cfg.url, **kwargs)
    return await client.post(cfg.url, **kwargs)


async def _transmission_rpc_call(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    payload: dict[str, Any],
    session_id: str | None,
    *,
    timeout: float | None = None,
    deadline: float | None = None,
) -> tuple[httpx.Response, str | None]:
    """Perform a Transmission RPC call, transparently handling the 409 X-Transmission-Session-Id handshake."""
    headers: dict[str, str] = {}
    if session_id:
        headers["X-Transmission-Session-Id"] = session_id

    response = await _transmission_post(client, cfg, payload, headers, timeout=timeout, deadline=deadline)
    if response.status_code == 409:
        new_session_id = response.headers.get("X-Transmission-Session-Id")
        if new_session_id:
            headers["X-Transmission-Session-Id"] = new_session_id
            response = await _transmission_post(client, cfg, payload, headers, timeout=timeout, deadline=deadline)
            return response, new_session_id
    return response, session_id


async def _transmission_rpc_call_shared(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    payload: dict[str, Any],
    state: _TransmissionSessionState,
    *,
    timeout: float | None = None,
    deadline: float | None = None,
) -> httpx.Response:
    """Execute a Transmission RPC call while coordinating cached/rotated 409 session handshakes."""
    current_session_id = state.session_id
    if current_session_id is None:
        if deadline is not None:
            cap = timeout if timeout is not None else max(0.001, deadline - time.monotonic())
            async with _acquire_lock_with_deadline(state.lock, deadline, cap):
                if state.session_id is None:
                    response, new_session_id = await _transmission_rpc_call(
                        client, cfg, payload, None, timeout=timeout, deadline=deadline
                    )
                    state.session_id = new_session_id
                    return response
                current_session_id = state.session_id
        else:
            async with state.lock:
                if state.session_id is None:
                    response, new_session_id = await _transmission_rpc_call(client, cfg, payload, None, timeout=timeout)
                    state.session_id = new_session_id
                    return response
                current_session_id = state.session_id

    response = await _transmission_post(
        client,
        cfg,
        payload,
        {"X-Transmission-Session-Id": current_session_id},
        timeout=timeout,
        deadline=deadline,
    )
    if response.status_code != 409:
        return response

    async with state.lock:
        if state.session_id == current_session_id:
            refreshed = response.headers.get("X-Transmission-Session-Id")
            if refreshed:
                state.session_id = refreshed
        retry_session_id = state.session_id

    if not retry_session_id:
        return response
    return await _transmission_post(
        client,
        cfg,
        payload,
        {"X-Transmission-Session-Id": retry_session_id},
        timeout=timeout,
        deadline=deadline,
    )


async def _transmission_fetch_labels_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> list[str]:
    if time.monotonic() < state.labels_cached_until:
        return list(state.cached_labels)
    try:
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "torrent-get", "arguments": {"fields": ["labels"]}},
            state,
            timeout=timeout,
            deadline=deadline,
        )
        if response.status_code != 200:
            return []
        body = response.json()
        if not isinstance(body, dict) or body.get("result") != "success":
            return []
        torrents = body.get("arguments", {}).get("torrents", [])
        if not isinstance(torrents, list):
            return []
        labels: set[str] = set()
        for entry in torrents:
            if isinstance(entry, dict) and isinstance(entry.get("labels"), list):
                for lbl in entry["labels"]:
                    if isinstance(lbl, str) and lbl.strip():
                        labels.add(lbl.strip())
        sorted_labels = sorted(labels)
        state.cached_labels = sorted_labels
        state.labels_cached_until = time.monotonic() + _TRANSMISSION_LABELS_CACHE_TTL_SECONDS
        return list(sorted_labels)
    except Exception:  # noqa: BLE001
        return []


def _parse_transmission_probe_session(
    response: httpx.Response,
    state: _TransmissionSessionState,
) -> tuple[bool, bool, str | None]:
    if response.status_code != 200:
        return False, False, None
    data = response.json()
    if not isinstance(data, dict) or data.get("result") != "success":
        return False, False, None
    raw_args = data.get("arguments")
    args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
    raw_rpc = args.get("rpc-version")
    rpc_version = raw_rpc if isinstance(raw_rpc, int) and not isinstance(raw_rpc, bool) else 0
    state.rpc_version = rpc_version
    supports_tags = rpc_version >= _TRANSMISSION_LABELS_MIN_RPC
    raw_download_dir = args.get("download-dir")
    default_save_path = (
        raw_download_dir.strip() if isinstance(raw_download_dir, str) and raw_download_dir.strip() else None
    )
    return True, supports_tags, default_save_path


async def _probe_transmission(cfg: _ConfiguredClient, timeout: float) -> DownloadClientInfo:
    deadline = time.monotonic() + timeout
    session_payload = {"method": "session-get", "arguments": {"fields": ["rpc-version", "download-dir"]}}
    try:
        async with _acquire_download_http_client(timeout, client_type="transmission") as client:
            state = _get_transmission_session_state(cfg)
            warm_parallel = (
                state.session_id is not None
                and state.rpc_version is not None
                and state.rpc_version >= _TRANSMISSION_LABELS_MIN_RPC
                and time.monotonic() >= state.labels_cached_until
            )
            if warm_parallel:
                remaining = _remaining_budget(deadline, timeout)
                if remaining is None:
                    return _client_info(cfg, reachable=False, categories=[])
                response, gathered_labels = await asyncio.wait_for(
                    asyncio.gather(
                        _transmission_rpc_call_shared(
                            client, cfg, session_payload, state, timeout=remaining, deadline=deadline
                        ),
                        _transmission_fetch_labels_best_effort(client, cfg, state, remaining, deadline=deadline),
                    ),
                    timeout=remaining,
                )
                reachable, supports_tags, default_save_path = _parse_transmission_probe_session(response, state)
                if not reachable:
                    return _client_info(cfg, reachable=False, categories=[])
                available_tags = gathered_labels if supports_tags else []
            else:
                remaining = _remaining_budget(deadline, timeout)
                if remaining is None:
                    return _client_info(cfg, reachable=False, categories=[])
                response = await _transmission_rpc_call_shared(
                    client, cfg, session_payload, state, timeout=remaining, deadline=deadline
                )
                reachable, supports_tags, default_save_path = _parse_transmission_probe_session(response, state)
                if not reachable:
                    return _client_info(cfg, reachable=False, categories=[])
                labels_remaining = _remaining_budget(deadline, timeout)
                if supports_tags and labels_remaining is not None:
                    available_tags = await _transmission_fetch_labels_best_effort(
                        client, cfg, state, labels_remaining, deadline=deadline
                    )
                else:
                    available_tags = []

            return _client_info(
                cfg,
                reachable=True,
                categories=[],
                available_tags=available_tags,
                default_save_path=default_save_path,
                supports_tags=supports_tags,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Transmission probe failed (%s)", type(exc).__name__)
        return _client_info(cfg, reachable=False, categories=[])


async def _transmission_supports_labels(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> bool:
    if state.rpc_version is not None:
        return state.rpc_version >= _TRANSMISSION_LABELS_MIN_RPC
    try:
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "session-get", "arguments": {"fields": ["rpc-version"]}},
            state,
            timeout=timeout,
            deadline=deadline,
        )
        if response.status_code != 200:
            return False
        body = response.json()
        raw_args = body.get("arguments") if isinstance(body, dict) else None
        args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
        raw_rpc = args.get("rpc-version")
        rpc_version = raw_rpc if isinstance(raw_rpc, int) and not isinstance(raw_rpc, bool) else 0
        state.rpc_version = rpc_version
        return rpc_version >= _TRANSMISSION_LABELS_MIN_RPC
    except Exception:  # noqa: BLE001
        return False


async def _prepare_transmission_arguments(
    item: _ValidatedItem,
    paused: bool,
    labels: list[str],
    save_path: str | None,
    settings: Settings,
    fetch_timeout: float,
) -> dict[str, Any]:
    arguments: dict[str, Any] = {"paused": paused}
    if labels:
        arguments["labels"] = labels
    if save_path:
        arguments["download-dir"] = save_path

    if item.magnet_uri is not None:
        arguments["filename"] = item.magnet_uri
        return arguments

    assert item.download_url is not None
    fetched = await fetch_jackett_torrent(
        item.download_url,
        settings=settings,
        timeout_override=fetch_timeout,
    )
    if fetched.magnet_uri is not None:
        arguments["filename"] = fetched.magnet_uri
        return arguments

    assert fetched.torrent_bytes is not None
    if len(fetched.torrent_bytes) >= settings.TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES:
        arguments["metainfo"] = await asyncio.to_thread(_b64encode_ascii, fetched.torrent_bytes)
    else:
        arguments["metainfo"] = _b64encode_ascii(fetched.torrent_bytes)
    return arguments


def _parse_transmission_add_response(item: _ValidatedItem, response: httpx.Response) -> DownloadItemResult:
    if response.status_code != 200:
        return _failed_item(item, f"Transmission RPC error (HTTP {response.status_code})")
    body = response.json()
    if isinstance(body, dict) and body.get("result") == "success":
        resp_args = body.get("arguments")
        if isinstance(resp_args, dict) and "torrent-duplicate" in resp_args:
            return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="duplicate")
        return DownloadItemResult(index=item.index, id=item.id, title=item.title, status="queued")
    rpc_err = body.get("result") if isinstance(body, dict) else None
    return _failed_item(item, str(rpc_err) if rpc_err else "Transmission rejected torrent")


async def _transmission_submit_item(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    item: _ValidatedItem,
    paused: bool,
    labels: list[str],
    save_path: str | None,
    state: _TransmissionSessionState,
    settings: Settings,
    deadline: float,
    abort_event: asyncio.Event,
) -> DownloadItemResult:
    if abort_event.is_set():
        return _failed_item(item, "Transmission is unreachable")

    fetch_timeout = _remaining_budget(deadline, settings.TORRENT_PROXY_TIMEOUT_SECONDS)
    if fetch_timeout is None:
        return _failed_item(item, "Batch download deadline exceeded")

    try:
        arguments = await _prepare_transmission_arguments(item, paused, labels, save_path, settings, fetch_timeout)
        if abort_event.is_set():
            return _failed_item(item, "Transmission is unreachable")

        client_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
        if client_timeout is None:
            return _failed_item(item, "Batch download deadline exceeded")

        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "torrent-add", "arguments": arguments},
            state,
            timeout=client_timeout,
        )
        return _parse_transmission_add_response(item, response)
    except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError) as exc:
        return _failed_item(item, str(exc))
    except _TRANSPORT_ERRORS as exc:
        abort_event.set()
        logger.warning("Transmission transport failure; aborting remaining batch items (%s)", type(exc).__name__)
        return _failed_item(item, "Failed to connect to Transmission")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Transmission item submission failed (%s)", type(exc).__name__)
        return _failed_item(item, "Failed to submit torrent to Transmission")


def _resolve_transmission_item_labels(item: _ValidatedItem, default_tags: list[str]) -> list[str]:
    raw_tags = list(item.tags) if item.tags is not None else default_tags
    return [tag.strip() for tag in raw_tags if tag.strip()]


async def _send_batch_transmission(
    cfg: _ConfiguredClient,
    items: list[_ValidatedItem],
    tags: list[str],
    paused: bool,
    save_path: str | None,
    settings: Settings,
) -> list[DownloadItemResult]:
    concurrency = max(1, settings.DOWNLOAD_BATCH_CONCURRENCY)
    semaphore = asyncio.Semaphore(concurrency)
    state = _get_transmission_session_state(cfg)
    deadline = time.monotonic() + settings.DOWNLOAD_BATCH_DEADLINE_SECONDS
    abort_event = asyncio.Event()
    per_item_labels = [_resolve_transmission_item_labels(item, tags) for item in items]
    any_labels = any(bool(labels) for labels in per_item_labels)

    async def _submit_with_limit(
        client: httpx.AsyncClient,
        item: _ValidatedItem,
        item_labels: list[str],
    ) -> DownloadItemResult:
        item_paused = item.paused if item.paused is not None else paused
        item_save_path = item.save_path if item.save_path is not None else save_path
        async with semaphore:
            return await _transmission_submit_item(
                client,
                cfg,
                item,
                item_paused,
                item_labels,
                item_save_path,
                state,
                settings,
                deadline,
                abort_event,
            )

    async with _acquire_download_http_client(
        settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS, client_type="transmission"
    ) as client:
        labels_supported = False
        if any_labels:
            probe_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            if probe_timeout is not None:
                labels_supported = await _transmission_supports_labels(
                    client, cfg, state, probe_timeout, deadline=deadline
                )

        if labels_supported:
            state.labels_cached_until = 0.0

        results = await asyncio.gather(
            *(
                _submit_with_limit(client, item, item_labels if labels_supported else [])
                for item, item_labels in zip(items, per_item_labels, strict=True)
            )
        )
        return list(results)


def _safe_non_negative_metric(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


async def _transmission_fetch_stats_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> tuple[int | None, int | None]:
    try:
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "session-stats"},
            state,
            timeout=timeout,
            deadline=deadline,
        )
        if response.status_code != 200:
            return None, None
        body = json.loads(response.content)
        if not isinstance(body, dict) or body.get("result") != "success":
            return None, None
        args = body.get("arguments")
        if not isinstance(args, dict):
            return None, None
        return (
            _safe_non_negative_metric(args.get("downloadSpeed")),
            _safe_non_negative_metric(args.get("uploadSpeed")),
        )
    except Exception:  # noqa: BLE001
        return None, None


async def _transmission_fetch_session_telemetry_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
    *,
    deadline: float | None = None,
) -> tuple[bool | None, int | None]:
    try:
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "session-get", "arguments": {"fields": ["alt-speed-enabled", "download-dir-free-space"]}},
            state,
            timeout=timeout,
            deadline=deadline,
        )
        if response.status_code != 200:
            return None, None
        body = json.loads(response.content)
        if not isinstance(body, dict) or body.get("result") != "success":
            return None, None
        args = body.get("arguments")
        if not isinstance(args, dict):
            return None, None
        raw_alt = args.get("alt-speed-enabled")
        alt_speed = raw_alt if isinstance(raw_alt, bool) else None
        free_space = _safe_non_negative_metric(args.get("download-dir-free-space"))
        return alt_speed, free_space
    except Exception:  # noqa: BLE001
        return None, None


def _build_transmission_telemetry(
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


async def _list_transmission_torrents_with_telemetry(
    cfg: _ConfiguredClient,
    timeout: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        response, telemetry_vals = await _run_primary_with_telemetry(
            _transmission_rpc_call_shared(
                client,
                cfg,
                {"method": "torrent-get", "arguments": {"fields": _TRANSMISSION_TORRENT_FIELDS}},
                state,
                timeout=timeout,
                deadline=deadline,
            ),
            [
                (_transmission_fetch_stats_best_effort(client, cfg, state, timeout, deadline=deadline), (None, None)),
                (
                    _transmission_fetch_session_telemetry_best_effort(client, cfg, state, timeout, deadline=deadline),
                    (None, None),
                ),
            ],
            deadline=deadline,
        )
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"Transmission returned HTTP {response.status_code} while listing torrents",
                status_code=502,
            )
        try:
            body = json.loads(response.content)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise DownloadClientUpstreamError(
                "Invalid torrent list response from Transmission", status_code=502
            ) from exc
        if not isinstance(body, dict) or body.get("result") != "success":
            raise DownloadClientUpstreamError("Transmission rejected torrent-get request", status_code=502)
        raw_torrents = body.get("arguments", {}).get("torrents", [])
        if not isinstance(raw_torrents, list):
            raise DownloadClientUpstreamError("Invalid torrent list response from Transmission", status_code=502)
        torrents: list[dict[str, Any]] = []
        for entry in raw_torrents:
            if isinstance(entry, dict):
                normalized = normalize_transmission_torrent(entry)
                if normalized is not None:
                    torrents.append(normalized)

        dl_speed, up_speed = telemetry_vals[0]
        alt_speed_enabled, free_space_bytes = telemetry_vals[1]
        telemetry = _build_transmission_telemetry(free_space_bytes, dl_speed, up_speed, alt_speed_enabled)
        return torrents, telemetry


async def _list_transmission_torrents(cfg: _ConfiguredClient, timeout: float) -> list[dict[str, Any]]:
    torrents, _ = await _list_transmission_torrents_with_telemetry(cfg, timeout)
    return torrents


async def _transmission_set_speed_limit(
    cfg: _ConfiguredClient,
    alt_speed_enabled: bool | None,
    timeout: float,
) -> bool:
    deadline = time.monotonic() + timeout
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        async with _acquire_lock_with_deadline(state.speed_limit_lock, deadline, timeout):
            target_enabled = alt_speed_enabled
            if target_enabled is None:
                get_resp = await _transmission_rpc_call_shared(
                    client,
                    cfg,
                    {"method": "session-get", "arguments": {"fields": ["alt-speed-enabled"]}},
                    state,
                    timeout=timeout,
                    deadline=deadline,
                )
                if get_resp.status_code != 200:
                    raise DownloadClientUpstreamError(
                        f"Transmission returned HTTP {get_resp.status_code} while reading speed limit",
                        status_code=502,
                    )
                get_body = get_resp.json()
                if not isinstance(get_body, dict) or get_body.get("result") != "success":
                    raise DownloadClientUpstreamError("Transmission rejected session-get request", status_code=502)
                raw_current = get_body.get("arguments", {}).get("alt-speed-enabled")
                if not isinstance(raw_current, bool):
                    raise DownloadClientUpstreamError(
                        "Invalid alt-speed-enabled value from Transmission", status_code=502
                    )
                target_enabled = not raw_current

            set_resp = await _transmission_rpc_call_shared(
                client,
                cfg,
                {"method": "session-set", "arguments": {"alt-speed-enabled": target_enabled}},
                state,
                timeout=timeout,
                deadline=deadline,
            )
            if set_resp.status_code != 200:
                raise DownloadClientUpstreamError(
                    f"Transmission returned HTTP {set_resp.status_code} while setting speed limit",
                    status_code=502,
                )
            set_body = set_resp.json()
            if not isinstance(set_body, dict) or set_body.get("result") != "success":
                raise DownloadClientUpstreamError("Transmission rejected session-set request", status_code=502)
            return target_enabled


async def _transmission_perform_action(
    cfg: _ConfiguredClient,
    action: TorrentAction,
    hashes: list[str],
    delete_files: bool,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    if action == "pause":
        payload: dict[str, Any] = {"method": "torrent-stop", "arguments": {"ids": hashes}}
    elif action == "resume":
        payload = {"method": "torrent-start", "arguments": {"ids": hashes}}
    elif action == "recheck":
        payload = {"method": "torrent-verify", "arguments": {"ids": hashes}}
    else:
        payload = {"method": "torrent-remove", "arguments": {"ids": hashes, "delete-local-data": delete_files}}

    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        response = await _transmission_rpc_call_shared(client, cfg, payload, state, timeout=timeout, deadline=deadline)
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"Transmission returned HTTP {response.status_code} for {action} action",
                status_code=502,
            )
        body = response.json()
        if not isinstance(body, dict) or body.get("result") != "success":
            raise DownloadClientUpstreamError(f"Transmission rejected {action} action", status_code=502)
