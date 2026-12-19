import asyncio
import logging
from typing import Any

import httpx

from app.services.download_clients.http import (
    _acquire_lock_with_deadline,
    _require_budget,
)
from app.services.download_clients.schemas import _ConfiguredClient, _QbSessionState
from app.services.http_client import is_secure_url

logger = logging.getLogger(__name__)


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
                state.reset_sync_cache()
                state.sync_auth_generation = state.generation
            return ok
    async with state.lock:
        if state.authenticated and state.generation != failed_generation:
            return True
        state.authenticated = False
        ok = await _qb_login(client, cfg, timeout=timeout)
        state.authenticated = ok
        if ok:
            state.generation += 1
            state.reset_sync_cache()
            state.sync_auth_generation = state.generation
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
