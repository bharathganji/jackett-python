import asyncio
import os
import signal
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app.config import Settings, get_settings, reset_settings_cache
from app.services import cpu_pool as cpu_pool_module
from app.services.cpu_pool import (
    close_cpu_pool,
    get_active_cpu_pool,
    get_cpu_pool,
    init_cpu_pool,
    mark_cpu_pool_broken,
    run_in_cpu_pool_with_fallback,
)
from app.services.jackett_client import circuit_breaker
from app.services.jackett_client.stream import _classify_stream_error


def _square_worker(value: int) -> int:
    return value * value


def _kill_self_worker(_unused: int) -> int:
    os.kill(os.getpid(), signal.SIGKILL)
    return 0  # pragma: no cover


@pytest.mark.asyncio
async def test_cpu_pool_self_heals_after_live_worker_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "1")
    monkeypatch.setenv("PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS", "0.05")
    reset_settings_cache()

    pool = init_cpu_pool(get_settings())
    assert pool is not None
    assert await run_in_cpu_pool_with_fallback(_square_worker, 6) == 36

    # Crash the worker process directly with SIGKILL.
    with pytest.raises(BrokenProcessPool):
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(pool, _kill_self_worker, 1)

    # Next call hits BrokenProcessPool, shuts down the broken pool, enters cooldown,
    # and falls back to asyncio.to_thread without failing the payload.
    assert await run_in_cpu_pool_with_fallback(_square_worker, 7) == 49
    assert get_active_cpu_pool() is None

    # During cooldown, calls still succeed via thread fallback without recreating the pool.
    assert await run_in_cpu_pool_with_fallback(_square_worker, 8) == 64

    # Wait for cooldown to elapse, then verify a fresh ProcessPoolExecutor is recreated.
    await asyncio.sleep(0.08)
    assert await run_in_cpu_pool_with_fallback(_square_worker, 9) == 81
    recovered = get_active_cpu_pool()
    assert recovered is not None
    assert recovered is not pool

    close_cpu_pool()


@pytest.mark.asyncio
async def test_cpu_pool_concurrent_failures_shut_down_broken_generation_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "2")
    monkeypatch.setenv("PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS", "5.0")
    reset_settings_cache()

    fake_pool = MagicMock(spec=ProcessPoolExecutor)
    created_pools: list[MagicMock] = [fake_pool]

    def _fake_create(workers: int) -> ProcessPoolExecutor:
        return created_pools[0]

    with patch.object(cpu_pool_module, "_create_process_pool", side_effect=_fake_create):
        pool = init_cpu_pool(get_settings())
        assert pool is fake_pool

        loop = asyncio.get_running_loop()

        real_run_in_executor = loop.run_in_executor

        def _failing_run_in_executor(executor: object, fn: object, *args: object) -> asyncio.Future[Any]:
            if executor is fake_pool:
                fut: asyncio.Future[Any] = loop.create_future()
                fut.set_exception(BrokenProcessPool("worker died"))
                return fut
            return real_run_in_executor(executor, fn, *args)  # type: ignore[arg-type]

        with patch.object(loop, "run_in_executor", side_effect=_failing_run_in_executor):
            results = await asyncio.gather(
                run_in_cpu_pool_with_fallback(_square_worker, 3),
                run_in_cpu_pool_with_fallback(_square_worker, 4),
                run_in_cpu_pool_with_fallback(_square_worker, 5),
            )

    assert list(results) == [9, 16, 25]
    # Broken generation must be shut down exactly once even under concurrent failures.
    fake_pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
    assert get_active_cpu_pool() is None


def test_cpu_pool_cooldown_gates_recreation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "2")
    monkeypatch.setenv("PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS", "10.0")
    reset_settings_cache()
    settings = get_settings()

    first_pool = MagicMock(spec=ProcessPoolExecutor)
    second_pool = MagicMock(spec=ProcessPoolExecutor)
    pools = iter([first_pool, second_pool])

    now = 100.0
    with (
        patch.object(cpu_pool_module, "_create_process_pool", side_effect=lambda _w: next(pools)),
        patch.object(time, "monotonic", side_effect=lambda: now),
    ):
        assert init_cpu_pool(settings) is first_pool
        _, gen1 = get_cpu_pool(settings)
        assert mark_cpu_pool_broken(gen1, settings=settings) is True
        # Second mark on same generation is a no-op.
        assert mark_cpu_pool_broken(gen1, settings=settings) is False

        # Still inside cooldown -> no recreation.
        now = 105.0
        pool_during, _ = get_cpu_pool(settings)
        assert pool_during is None

        # After cooldown -> recreates fresh pool.
        now = 111.0
        pool_after, gen2 = get_cpu_pool(settings)
        assert pool_after is second_pool
        assert gen2 == gen1 + 1

    close_cpu_pool()


def test_cpu_pool_disabled_when_workers_zero() -> None:
    settings = Settings(TORZNAB_XML_PARSE_WORKERS=0)
    assert init_cpu_pool(settings) is None
    pool, _ = get_cpu_pool(settings)
    assert pool is None


def test_classify_stream_error_treats_broken_process_pool_as_local_error() -> None:
    record_failure, msg = _classify_stream_error(
        BrokenProcessPool("worker died"),
        "idx1",
        api_key="test-key",
        base_url="https://jackett.test",
    )
    assert record_failure is False
    assert msg

    # Verify circuit breaker remains closed / does not record failures for local errors.
    circuit_breaker.reset()
    assert circuit_breaker.get_state("idx1") == "closed"
    if record_failure:
        circuit_breaker.record_failure("idx1")
    assert circuit_breaker.get_state("idx1") == "closed"
