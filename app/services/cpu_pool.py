import asyncio
import logging
import multiprocessing
import threading
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_pool_lock = threading.Lock()
_cpu_pool: ProcessPoolExecutor | None = None
_cpu_pool_generation: int = 0
_cpu_pool_enabled: bool = False
_cpu_pool_cooldown_until: float = 0.0


class CpuPoolExecutionError(RuntimeError):
    """Raised when local CPU worker pool execution fails due to an unrecoverable local error."""


def _create_process_pool(workers: int) -> ProcessPoolExecutor:
    mp_context = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp_context)


def _enter_spawn_cooldown_locked(current: Settings, exc: Exception, context: str) -> None:
    global _cpu_pool, _cpu_pool_cooldown_until
    cooldown = max(0.0, current.PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS)
    _cpu_pool = None
    _cpu_pool_cooldown_until = time.monotonic() + cooldown
    logger.warning(
        "Failed to %s CPU ProcessPoolExecutor (%s); entering %.1fs cooldown and falling back to threads",
        context,
        type(exc).__name__,
        cooldown,
    )


def init_cpu_pool(settings: Settings | None = None) -> ProcessPoolExecutor | None:
    """Initialize the bounded, fork-safe shared CPU ProcessPoolExecutor."""
    global _cpu_pool, _cpu_pool_generation, _cpu_pool_enabled, _cpu_pool_cooldown_until
    current = settings or get_settings()
    workers = current.TORZNAB_XML_PARSE_WORKERS
    if workers <= 0:
        return None
    with _pool_lock:
        _cpu_pool_enabled = True
        if _cpu_pool is not None:
            return _cpu_pool
        try:
            _cpu_pool = _create_process_pool(workers)
        except (OSError, RuntimeError) as exc:
            _enter_spawn_cooldown_locked(current, exc, "initialize")
            return None
        _cpu_pool_generation += 1
        _cpu_pool_cooldown_until = 0.0
        return _cpu_pool


def get_cpu_pool(settings: Settings | None = None) -> tuple[ProcessPoolExecutor | None, int]:
    """
    Return (active_pool, generation), lazily recreating a broken pool once the
    crash-recovery cooldown has elapsed if the pool was initialized and workers > 0.
    """
    global _cpu_pool, _cpu_pool_generation, _cpu_pool_cooldown_until
    current = settings or get_settings()
    workers = current.TORZNAB_XML_PARSE_WORKERS
    if workers <= 0:
        return None, _cpu_pool_generation

    with _pool_lock:
        if _cpu_pool is not None:
            return _cpu_pool, _cpu_pool_generation
        if not _cpu_pool_enabled:
            return None, _cpu_pool_generation
        if time.monotonic() < _cpu_pool_cooldown_until:
            return None, _cpu_pool_generation
        try:
            _cpu_pool = _create_process_pool(workers)
        except (OSError, RuntimeError) as exc:
            _enter_spawn_cooldown_locked(current, exc, "recreate")
            return None, _cpu_pool_generation
        _cpu_pool_generation += 1
        _cpu_pool_cooldown_until = 0.0
        logger.info("Recreated CPU ProcessPoolExecutor (generation=%d)", _cpu_pool_generation)
        return _cpu_pool, _cpu_pool_generation


def get_active_cpu_pool() -> ProcessPoolExecutor | None:
    """Return the currently active CPU ProcessPoolExecutor without triggering lazy creation."""
    with _pool_lock:
        return _cpu_pool


def mark_cpu_pool_broken(failed_generation: int, settings: Settings | None = None) -> bool:
    """
    Mark and shut down a broken ProcessPoolExecutor once per generation, entering
    crash-recovery cooldown. Returns True if this call handled the broken generation.
    """
    global _cpu_pool, _cpu_pool_cooldown_until
    current = settings or get_settings()
    cooldown = max(0.0, current.PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS)
    broken_pool: ProcessPoolExecutor | None = None

    with _pool_lock:
        if _cpu_pool is None or _cpu_pool_generation != failed_generation:
            return False
        broken_pool = _cpu_pool
        _cpu_pool = None
        _cpu_pool_cooldown_until = time.monotonic() + cooldown

    try:
        broken_pool.shutdown(wait=False, cancel_futures=True)
    except Exception:  # noqa: BLE001
        logger.warning("Error shutting down broken CPU ProcessPoolExecutor")
    return True


def close_cpu_pool() -> None:
    """Shut down and clear the shared CPU ProcessPoolExecutor cleanly."""
    global _cpu_pool, _cpu_pool_enabled, _cpu_pool_cooldown_until
    with _pool_lock:
        pool = _cpu_pool
        _cpu_pool = None
        _cpu_pool_enabled = False
        _cpu_pool_cooldown_until = 0.0
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


async def run_in_cpu_pool_with_fallback[R](
    fn: Callable[..., R],
    *args: Any,
    settings: Settings | None = None,
    pool_override: ProcessPoolExecutor | None = None,
) -> R:
    """
    Execute a CPU-bound picklable function in the shared ProcessPoolExecutor.
    If the pool is unavailable, in cooldown, or fails to spawn/execute
    (BrokenProcessPool / OSError / RuntimeError), shut down the broken generation once
    and fall back to asyncio.to_thread for this payload.
    """
    if pool_override is not None:
        pool: ProcessPoolExecutor | None = pool_override
        generation = _cpu_pool_generation
        managed = pool_override is get_active_cpu_pool()
    else:
        try:
            pool, generation = get_cpu_pool(settings)
        except (OSError, RuntimeError) as exc:
            logger.warning(
                "CPU ProcessPoolExecutor lookup failed (%s); falling back to thread execution", type(exc).__name__
            )
            return await asyncio.to_thread(fn, *args)
        managed = True

    if pool is None:
        return await asyncio.to_thread(fn, *args)

    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(pool, fn, *args)
    except (BrokenProcessPool, OSError, RuntimeError) as exc:
        logger.warning("CPU ProcessPoolExecutor failed (%s); falling back to thread execution", type(exc).__name__)
        if managed:
            mark_cpu_pool_broken(generation, settings=settings)
        return await asyncio.to_thread(fn, *args)
