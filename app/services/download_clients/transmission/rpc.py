import asyncio
import base64
import json
import logging
import time
from typing import Any

import httpx

from app.services.download_clients.http import (
    _acquire_lock_with_deadline,
    _require_budget,
)
from app.services.download_clients.schemas import (
    _TRANSMISSION_TORRENT_FIELDS,
    DownloadClientConfigError,
    DownloadClientUpstreamError,
    _ConfiguredClient,
    _TransmissionSessionState,
)
from app.services.http_client import is_secure_url

logger = logging.getLogger(__name__)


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
        if new_session_id and new_session_id != session_id:
            headers["X-Transmission-Session-Id"] = new_session_id
            response = await _transmission_post(client, cfg, payload, headers, timeout=timeout, deadline=deadline)
            return response, new_session_id
    return response, session_id


async def _acquire_initial_transmission_session(
    client: httpx.AsyncClient,
    cfg: _ConfiguredClient,
    payload: dict[str, Any],
    state: _TransmissionSessionState,
    *,
    timeout: float | None,
    deadline: float | None,
) -> tuple[httpx.Response | None, str | None]:
    if deadline is not None:
        cap = timeout if timeout is not None else max(0.001, deadline - time.monotonic())
        async with _acquire_lock_with_deadline(state.lock, deadline, cap):
            if state.session_id is None:
                response, new_session_id = await _transmission_rpc_call(
                    client, cfg, payload, None, timeout=timeout, deadline=deadline
                )
                state.session_id = new_session_id
                return response, None
            return None, state.session_id

    async with state.lock:
        if state.session_id is None:
            response, new_session_id = await _transmission_rpc_call(client, cfg, payload, None, timeout=timeout)
            state.session_id = new_session_id
            return response, None
        return None, state.session_id


async def _refresh_transmission_session_id(
    state: _TransmissionSessionState,
    current_session_id: str,
    refreshed: str | None,
    *,
    timeout: float | None,
    deadline: float | None,
) -> str | None:
    if deadline is not None:
        cap = timeout if timeout is not None else max(0.001, deadline - time.monotonic())
        async with _acquire_lock_with_deadline(state.lock, deadline, cap):
            if state.session_id == current_session_id and refreshed:
                state.session_id = refreshed
            return state.session_id

    async with state.lock:
        if state.session_id == current_session_id and refreshed:
            state.session_id = refreshed
        return state.session_id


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
        initial_response, current_session_id = await _acquire_initial_transmission_session(
            client, cfg, payload, state, timeout=timeout, deadline=deadline
        )
        if initial_response is not None:
            return initial_response

    assert current_session_id is not None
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

    retry_session_id = await _refresh_transmission_session_id(
        state,
        current_session_id,
        response.headers.get("X-Transmission-Session-Id"),
        timeout=timeout,
        deadline=deadline,
    )
    if not retry_session_id or retry_session_id == current_session_id:
        return response
    return await _transmission_post(
        client,
        cfg,
        payload,
        {"X-Transmission-Session-Id": retry_session_id},
        timeout=timeout,
        deadline=deadline,
    )


def _build_tr_torrent_get_payload(*, recently_active: bool) -> dict[str, Any]:
    arguments: dict[str, Any] = {"fields": _TRANSMISSION_TORRENT_FIELDS}
    if recently_active:
        arguments["ids"] = "recently-active"
    return {"method": "torrent-get", "arguments": arguments}


def _raise_for_bad_tr_response(response: httpx.Response, body: dict[str, Any] | None) -> dict[str, Any]:
    if response.status_code != 200:
        raise DownloadClientUpstreamError(
            f"Transmission returned HTTP {response.status_code} while listing torrents",
            status_code=502,
        )
    if body is None:
        try:
            parsed = json.loads(response.content)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise DownloadClientUpstreamError(
                "Invalid torrent list response from Transmission", status_code=502
            ) from exc
        if not isinstance(parsed, dict) or parsed.get("result") != "success":
            raise DownloadClientUpstreamError("Transmission rejected torrent-get request", status_code=502)
        return parsed
    return body
