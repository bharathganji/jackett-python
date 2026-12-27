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


@pytest.mark.process_pool
@pytest.mark.asyncio
async def test_cpu_pool_self_heals_after_live_worker_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "1")
    monkeypatch.setenv("PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS", "0.05")
    reset_settings_cache()

    pool = init_cpu_pool(get_settings())
    assert pool is not None
    assert await run_in_cpu_pool_with_fallback(_square_worker, 6) == 36

    # Crash the worker process directly with SIGKILL.
    loop = asyncio.get_running_loop()
    with pytest.raises(BrokenProcessPool):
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


def _sample_torznab_xml(title: str = "Recovered Release") -> bytes:
    return (
        b'<?xml version="1.0"?><rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">'
        + f"<channel><item><title>{title}</title></item></channel></rss>".encode()
    )


@pytest.mark.process_pool
@pytest.mark.asyncio
async def test_torznab_xml_offloaded_self_heals_after_live_worker_crash(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from app.services.jackett_client import (
        close_torznab_xml_pool,
        get_torznab_xml_pool,
        init_torznab_xml_pool,
    )
    from app.services.jackett_client.torznab_search import _parse_torznab_xml_offloaded

    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "1")
    monkeypatch.setenv("TORZNAB_XML_PROCESS_POOL_MIN_BYTES", "16")
    monkeypatch.setenv("PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS", "0.05")
    reset_settings_cache()

    pool1 = init_torznab_xml_pool(get_settings())
    assert pool1 is not None
    assert get_torznab_xml_pool() is pool1

    try:
        initial = await _parse_torznab_xml_offloaded(_sample_torznab_xml("Gen1"), "idx1")
        assert [item["Title"] for item in initial] == ["Gen1"]

        # Crash the live worker with SIGKILL.
        loop = asyncio.get_running_loop()
        with pytest.raises(BrokenProcessPool):
            await loop.run_in_executor(pool1, _kill_self_worker, 1)

        # First call detects the dead pool, enters cooldown, and falls back to thread.
        fallback = await _parse_torznab_xml_offloaded(_sample_torznab_xml("Fallback"), "idx1")
        assert [item["Title"] for item in fallback] == ["Fallback"]
        assert get_active_cpu_pool() is None
        assert get_torznab_xml_pool() is None

        # During cooldown, parses continue via thread fallback with no BrokenProcessPool warnings.
        caplog.clear()
        with caplog.at_level("WARNING", logger="app.services.cpu_pool"):
            during = await _parse_torznab_xml_offloaded(_sample_torznab_xml("Cooldown"), "idx1")
        assert [item["Title"] for item in during] == ["Cooldown"]
        assert get_torznab_xml_pool() is None
        assert not caplog.records

        # After cooldown elapses, _parse_torznab_xml_offloaded recreates generation 2 cleanly.
        await asyncio.sleep(0.08)
        caplog.clear()
        with caplog.at_level("WARNING", logger="app.services.cpu_pool"):
            recovered = await _parse_torznab_xml_offloaded(_sample_torznab_xml("Gen2"), "idx1")
        assert [item["Title"] for item in recovered] == ["Gen2"]
        pool2 = get_torznab_xml_pool()
        assert pool2 is not None
        assert pool2 is not pool1
        assert pool2 is get_active_cpu_pool()
        assert not caplog.records
    finally:
        close_torznab_xml_pool()
        assert get_torznab_xml_pool() is None


@pytest.mark.process_pool
@pytest.mark.asyncio
async def test_torznab_xml_offloaded_uses_generation_2_recovered_by_another_caller(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from app.services.jackett_client import (
        close_torznab_xml_pool,
        get_torznab_xml_pool,
        init_torznab_xml_pool,
    )
    from app.services.jackett_client.torznab_search import _parse_torznab_xml_offloaded

    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "1")
    monkeypatch.setenv("TORZNAB_XML_PROCESS_POOL_MIN_BYTES", "16")
    monkeypatch.setenv("PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS", "0.05")
    reset_settings_cache()

    pool1 = init_torznab_xml_pool(get_settings())
    assert pool1 is not None

    try:
        loop = asyncio.get_running_loop()
        with pytest.raises(BrokenProcessPool):
            await loop.run_in_executor(pool1, _kill_self_worker, 1)

        # Trigger broken detection via another subsystem caller and wait for cooldown.
        assert await run_in_cpu_pool_with_fallback(_square_worker, 5) == 25
        assert get_torznab_xml_pool() is None
        await asyncio.sleep(0.08)

        # Another caller recovers generation 2 first.
        assert await run_in_cpu_pool_with_fallback(_square_worker, 6) == 36
        pool2 = get_active_cpu_pool()
        assert pool2 is not None
        assert pool2 is not pool1
        assert get_torznab_xml_pool() is pool2

        # Torznab XML offloaded parsing executes on generation 2 with zero fallback warnings.
        caplog.clear()
        with caplog.at_level("WARNING", logger="app.services.cpu_pool"):
            parsed = await _parse_torznab_xml_offloaded(_sample_torznab_xml("SharedGen2"), "idx1")
        assert [item["Title"] for item in parsed] == ["SharedGen2"]
        assert get_torznab_xml_pool() is pool2
        assert not caplog.records
    finally:
        close_torznab_xml_pool()
        assert get_torznab_xml_pool() is None


@pytest.mark.asyncio
async def test_cpu_pool_spawn_failure_during_init_and_lifespan_falls_back_with_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from app.api import create_app

    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "2")
    monkeypatch.setenv("PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS", "10.0")
    reset_settings_cache()
    settings = get_settings()

    fresh_pool = MagicMock(spec=ProcessPoolExecutor)
    now = 500.0
    create_calls = 0

    def _flaky_create(_workers: int) -> ProcessPoolExecutor:
        nonlocal create_calls
        create_calls += 1
        if create_calls == 1:
            raise PermissionError("SemLock denied in restricted container")
        return fresh_pool

    with (
        patch.object(cpu_pool_module, "_create_process_pool", side_effect=_flaky_create),
        patch.object(time, "monotonic", side_effect=lambda: now),
    ):
        # init_cpu_pool catches PermissionError, enters cooldown, and returns None
        assert init_cpu_pool(settings) is None
        assert get_active_cpu_pool() is None
        assert create_calls == 1

        # During cooldown, run_in_cpu_pool_with_fallback uses thread fallback without retrying spawn
        assert await run_in_cpu_pool_with_fallback(_square_worker, 11, settings=settings) == 121
        assert create_calls == 1

        # After cooldown, lazy recreation succeeds
        now = 515.0
        recovered, _ = get_cpu_pool(settings)
        assert recovered is fresh_pool
        assert create_calls == 2

    close_cpu_pool()

    # Lifespan startup also survives PermissionError cleanly
    with (
        patch.object(cpu_pool_module, "_create_process_pool", side_effect=PermissionError("no /dev/shm")),
        TestClient(create_app(settings=settings)) as client,
    ):
        resp = client.get("/health")
        assert resp.status_code == 200
    close_cpu_pool()


@pytest.mark.asyncio
async def test_cpu_pool_first_submit_spawn_failure_falls_back_and_gates_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "2")
    monkeypatch.setenv("PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS", "10.0")
    reset_settings_cache()
    settings = get_settings()

    fake_pool = MagicMock(spec=ProcessPoolExecutor)
    with patch.object(cpu_pool_module, "_create_process_pool", return_value=fake_pool):
        assert init_cpu_pool(settings) is fake_pool
        loop = asyncio.get_running_loop()
        real_run_in_executor = loop.run_in_executor

        def _oserror_on_submit(executor: object, fn: object, *args: object) -> asyncio.Future[Any]:
            if executor is fake_pool:
                raise OSError("fork failed")
            return real_run_in_executor(executor, fn, *args)  # type: ignore[arg-type]

        with patch.object(loop, "run_in_executor", side_effect=_oserror_on_submit):
            result = await run_in_cpu_pool_with_fallback(_square_worker, 12, settings=settings)

    assert result == 144
    fake_pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
    assert get_active_cpu_pool() is None
    close_cpu_pool()


@pytest.mark.asyncio
async def test_classify_stream_error_and_stream_keep_breaker_closed_on_cpu_pool_execution_error() -> None:
    from unittest.mock import AsyncMock

    from app.services.cpu_pool import CpuPoolExecutionError
    from app.services.jackett_client.stream import stream_jackett_results_for_indexer
    from app.services.resilience import CircuitBreaker

    record_failure, msg = _classify_stream_error(
        CpuPoolExecutionError("local pool failure"),
        "idx1",
        api_key="test-key",
        base_url="https://jackett.test",
    )
    assert record_failure is False
    assert msg

    cb = CircuitBreaker()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    with patch(
        "app.services.jackett_client.stream._fetch_results_from_jackett",
        new_callable=AsyncMock,
        side_effect=CpuPoolExecutionError("local pool failure"),
    ):
        await stream_jackett_results_for_indexer("idx1", "ubuntu", queue, "cookie", circuit_breaker=cb)

    ev = await queue.get()
    assert ev["type"] == "indexer_error"
    assert cb.get_status("idx1")["consecutive_failures"] == 0
