import asyncio
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any

from app.services.download_clients.config import _client_info
from app.services.download_clients.schemas import (
    DownloadClientInfo,
    DownloadClientsResponse,
    _ConfiguredClient,
)

_ClientProbeKey = tuple[tuple[_ConfiguredClient, ...], str | None]


@dataclass
class _ClientProbeFlight:
    task: asyncio.Task[DownloadClientsResponse]
    waiters: int = 0


@dataclass(frozen=True)
class _CachedClientProbe:
    response: DownloadClientsResponse
    expires_at: float


_client_probe_cache: dict[_ClientProbeKey, _CachedClientProbe] = {}
_client_probe_flights: dict[_ClientProbeKey, _ClientProbeFlight] = {}
_client_probe_cache_generation: int = 0


def _collect_and_clear_client_probe_flights() -> list[asyncio.Task[Any]]:
    tasks: list[asyncio.Task[Any]] = []
    flights = list(_client_probe_flights.values())
    _client_probe_flights.clear()
    for flight in flights:
        if not flight.task.done():
            tasks.append(flight.task)
    return tasks


def _reset_client_probe_cache() -> None:
    global _client_probe_cache_generation
    _client_probe_cache_generation += 1
    _client_probe_cache.clear()
    for task in _collect_and_clear_client_probe_flights():
        task.cancel()


def _get_client_probe_cache_generation() -> int:
    return _client_probe_cache_generation


def _get_cached_client_probe(cache_key: _ClientProbeKey, ttl: float) -> DownloadClientsResponse | None:
    if ttl <= 0.0:
        return None
    cached = _client_probe_cache.get(cache_key)
    if cached is None:
        return None
    if time.monotonic() < cached.expires_at:
        return cached.response.model_copy(deep=True)
    _client_probe_cache.pop(cache_key, None)
    return None


def _store_cached_client_probe(
    cache_key: _ClientProbeKey,
    response: DownloadClientsResponse,
    *,
    ttl: float,
    gen_before: int,
) -> None:
    if (
        ttl > 0.0
        and all(client.reachable for client in response.clients)
        and _client_probe_cache_generation == gen_before
    ):
        _client_probe_cache.clear()
        _client_probe_cache[cache_key] = _CachedClientProbe(
            response=response,
            expires_at=time.monotonic() + ttl,
        )


async def _run_client_probe_singleflight(
    cache_key: _ClientProbeKey,
    configured: list[_ConfiguredClient],
    default_client_id: str | None,
    coro_factory: Callable[[], Coroutine[Any, Any, DownloadClientsResponse]],
    wait_timeout: float,
) -> DownloadClientsResponse:
    flight = _client_probe_flights.get(cache_key)
    if flight is None or flight.task.done() or flight.task.cancelling() > 0:
        task = asyncio.create_task(coro_factory())
        flight = _ClientProbeFlight(task=task, waiters=0)
        _client_probe_flights[cache_key] = flight

    flight.waiters += 1
    try:
        try:
            async with asyncio.timeout(wait_timeout):
                result = await asyncio.shield(flight.task)
                return result.model_copy(deep=True)
        except TimeoutError:
            return DownloadClientsResponse(
                clients=[_client_info(cfg, reachable=False, categories=[]) for cfg in configured],
                default_client_id=default_client_id,
            )
    finally:
        flight.waiters -= 1
        should_cancel = flight.waiters <= 0 and not flight.task.done()
        if _client_probe_flights.get(cache_key) is flight and (flight.task.done() or flight.waiters <= 0):
            _client_probe_flights.pop(cache_key, None)
        if should_cancel:
            flight.task.cancel()
            await asyncio.gather(flight.task, return_exceptions=True)


async def _probe_download_clients_cached(
    configured: list[_ConfiguredClient],
    default_client_id: str | None,
    *,
    probe_client: Callable[[_ConfiguredClient, float], Coroutine[Any, Any, DownloadClientInfo]],
    timeout: float,
    ttl: float,
) -> DownloadClientsResponse:
    cache_key: _ClientProbeKey = (tuple(configured), default_client_id)
    cached = _get_cached_client_probe(cache_key, ttl)
    if cached is not None:
        return cached

    async def _execute_flight() -> DownloadClientsResponse:
        gen_before = _get_client_probe_cache_generation()
        probed = await asyncio.gather(*(probe_client(cfg, timeout) for cfg in configured))
        response = DownloadClientsResponse(clients=list(probed), default_client_id=default_client_id)
        _store_cached_client_probe(cache_key, response, ttl=ttl, gen_before=gen_before)
        return response

    return await _run_client_probe_singleflight(
        cache_key,
        configured,
        default_client_id,
        _execute_flight,
        timeout,
    )
