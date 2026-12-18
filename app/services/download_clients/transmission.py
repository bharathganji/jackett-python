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
    _failed_item,
    _get_transmission_session_state,
    _remaining_budget,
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
) -> httpx.Response:
    auth = _transmission_auth(cfg)
    if auth is not None and not is_secure_url(cfg.url):
        logger.warning("Refusing to send Transmission credentials over an insecure URL")
        raise DownloadClientConfigError("Refusing to send Transmission credentials over an insecure URL")

    kwargs: dict[str, Any] = {"json": payload, "headers": headers}
    if auth is not None:
        kwargs["auth"] = auth
    if timeout is not None:
        kwargs["timeout"] = timeout
    return await client.post(cfg.url, **kwargs)


async def _transmission_rpc_call(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    payload: dict[str, Any],
    session_id: str | None,
    *,
    timeout: float | None = None,
) -> tuple[httpx.Response, str | None]:
    """Perform a Transmission RPC call, transparently handling the 409 X-Transmission-Session-Id handshake."""
    headers: dict[str, str] = {}
    if session_id:
        headers["X-Transmission-Session-Id"] = session_id

    response = await _transmission_post(client, cfg, payload, headers, timeout=timeout)
    if response.status_code == 409:
        new_session_id = response.headers.get("X-Transmission-Session-Id")
        if new_session_id:
            headers["X-Transmission-Session-Id"] = new_session_id
            response = await _transmission_post(client, cfg, payload, headers, timeout=timeout)
            return response, new_session_id
    return response, session_id


async def _transmission_rpc_call_shared(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    payload: dict[str, Any],
    state: _TransmissionSessionState,
    *,
    timeout: float | None = None,
) -> httpx.Response:
    """Execute a Transmission RPC call while coordinating cached/rotated 409 session handshakes."""
    current_session_id = state.session_id
    if current_session_id is None:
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
    )


async def _transmission_fetch_labels_best_effort(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    state: _TransmissionSessionState,
    timeout: float,
) -> list[str]:
    try:
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "torrent-get", "arguments": {"fields": ["labels"]}},
            state,
            timeout=timeout,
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
        return sorted(labels)
    except Exception:  # noqa: BLE001
        return []


async def _probe_transmission(cfg: _ConfiguredClient, timeout: float) -> DownloadClientInfo:
    try:
        async with _acquire_download_http_client(timeout, client_type="transmission") as client:
            state = _get_transmission_session_state(cfg)
            response = await _transmission_rpc_call_shared(
                client,
                cfg,
                {"method": "session-get"},
                state,
                timeout=timeout,
            )
            if response.status_code != 200:
                return _client_info(cfg, reachable=False, categories=[])
            data = response.json()
            reachable = isinstance(data, dict) and data.get("result") == "success"
            if not reachable:
                return _client_info(cfg, reachable=False, categories=[])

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
            available_tags = (
                await _transmission_fetch_labels_best_effort(client, cfg, state, timeout) if supports_tags else []
            )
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
) -> bool:
    if state.rpc_version is not None:
        return state.rpc_version >= _TRANSMISSION_LABELS_MIN_RPC
    try:
        response = await _transmission_rpc_call_shared(client, cfg, {"method": "session-get"}, state, timeout=timeout)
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
    arguments["metainfo"] = base64.b64encode(fetched.torrent_bytes).decode("ascii")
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
    cleaned_tags = [tag.strip() for tag in tags if tag.strip()]

    async def _submit_with_limit(
        client: httpx.AsyncClient,
        effective_labels: list[str],
        item: _ValidatedItem,
    ) -> DownloadItemResult:
        async with semaphore:
            return await _transmission_submit_item(
                client, cfg, item, paused, effective_labels, save_path, state, settings, deadline, abort_event
            )

    async with _acquire_download_http_client(
        settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS, client_type="transmission"
    ) as client:
        effective_labels: list[str] = []
        if cleaned_tags:
            probe_timeout = _remaining_budget(deadline, settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            if probe_timeout is not None and await _transmission_supports_labels(client, cfg, state, probe_timeout):
                effective_labels = cleaned_tags
        results = await asyncio.gather(*(_submit_with_limit(client, effective_labels, item) for item in items))
        return list(results)


async def _list_transmission_torrents(cfg: _ConfiguredClient, timeout: float) -> list[dict[str, Any]]:
    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        response = await _transmission_rpc_call_shared(
            client,
            cfg,
            {"method": "torrent-get", "arguments": {"fields": _TRANSMISSION_TORRENT_FIELDS}},
            state,
            timeout=timeout,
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
        return torrents


async def _transmission_perform_action(
    cfg: _ConfiguredClient,
    action: TorrentAction,
    hashes: list[str],
    delete_files: bool,
    timeout: float,
) -> None:
    if action == "pause":
        payload: dict[str, Any] = {"method": "torrent-stop", "arguments": {"ids": hashes}}
    elif action == "resume":
        payload = {"method": "torrent-start", "arguments": {"ids": hashes}}
    else:
        payload = {"method": "torrent-remove", "arguments": {"ids": hashes, "delete-local-data": delete_files}}

    async with _acquire_download_http_client(timeout, client_type="transmission") as client:
        state = _get_transmission_session_state(cfg)
        response = await _transmission_rpc_call_shared(client, cfg, payload, state, timeout=timeout)
        if response.status_code != 200:
            raise DownloadClientUpstreamError(
                f"Transmission returned HTTP {response.status_code} for {action} action",
                status_code=502,
            )
        body = response.json()
        if not isinstance(body, dict) or body.get("result") != "success":
            raise DownloadClientUpstreamError(f"Transmission rejected {action} action", status_code=502)
