import asyncio
from typing import TYPE_CHECKING

from app.services.download_clients.http import _remaining_budget
from app.services.download_clients.qbittorrent.batch_helpers import (
    _QB_HASH_CHUNK_SIZE,
    _qb_fetch_existing_hashes_best_effort,
)

if TYPE_CHECKING:
    from app.services.download_clients.qbittorrent.batch_submit import _QbBatchRunState

_QB_HASH_COALESCE_WINDOW_SECONDS = 0.015


class _QbHashCheckCoalescer:
    """Coalesce pipelined qBittorrent duplicate hash checks into chunks of up to 25 hashes."""

    def __init__(
        self,
        run: "_QbBatchRunState",
        *,
        active_fetchers: int,
        window_seconds: float | None = None,
        chunk_size: int = _QB_HASH_CHUNK_SIZE,
    ) -> None:
        self._run = run
        self._active_fetchers = max(0, active_fetchers)
        self._window_seconds = _QB_HASH_COALESCE_WINDOW_SECONDS if window_seconds is None else window_seconds
        self._chunk_size = max(1, chunk_size)
        self._pending: dict[str, asyncio.Future[None]] = {}
        self._inflight: dict[str, asyncio.Future[None]] = {}
        self._timer: asyncio.TimerHandle | None = None
        self._flush_tasks: set[asyncio.Task[None]] = set()

    def register(self, info_hash: str, *, decrement_fetcher: bool = False) -> asyncio.Future[None]:
        if decrement_fetcher:
            self._active_fetchers = max(0, self._active_fetchers - 1)
        existing = self._inflight.get(info_hash) or self._pending.get(info_hash)
        if existing is not None:
            fut = existing
        else:
            fut = asyncio.get_running_loop().create_future()
            self._pending[info_hash] = fut
        self._maybe_schedule_or_flush()
        return fut

    def fetcher_done(self) -> None:
        self._active_fetchers = max(0, self._active_fetchers - 1)
        self._maybe_schedule_or_flush()

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _maybe_schedule_or_flush(self) -> None:
        while len(self._pending) >= self._chunk_size:
            self._flush_pending(max_items=self._chunk_size)

        if not self._pending:
            self._cancel_timer()
            return

        if self._active_fetchers <= 0:
            self._cancel_timer()
            self._flush_pending()
            return

        if self._timer is None:
            loop = asyncio.get_running_loop()
            self._timer = loop.call_later(self._window_seconds, self._on_timer)

    def _on_timer(self) -> None:
        self._timer = None
        if self._pending:
            self._flush_pending()

    def _flush_pending(self, *, max_items: int | None = None) -> None:
        if not self._pending:
            return
        limit = max_items if max_items is not None else len(self._pending)
        batch: dict[str, asyncio.Future[None]] = {}
        for _ in range(min(limit, len(self._pending))):
            info_hash = next(iter(self._pending))
            batch[info_hash] = self._pending.pop(info_hash)
        if not self._pending:
            self._cancel_timer()
        self._inflight.update(batch)
        task = asyncio.create_task(self._execute_flush(batch))
        self._flush_tasks.add(task)
        task.add_done_callback(self._flush_tasks.discard)

    async def _execute_flush(self, batch: dict[str, asyncio.Future[None]]) -> None:
        hashes = list(batch.keys())
        try:
            self._run.checked_hashes.update(hashes)
            check_timeout = _remaining_budget(self._run.deadline, self._run.settings.DOWNLOAD_CLIENT_TIMEOUT_SECONDS)
            if check_timeout is not None and not self._run.abort_event.is_set():
                found = await _qb_fetch_existing_hashes_best_effort(
                    self._run.client,
                    self._run.cfg,
                    self._run.session_state,
                    check_timeout,
                    hashes,
                    concurrency=1,
                    deadline=self._run.deadline,
                )
                self._run.present_hashes |= found
        except Exception:  # noqa: BLE001
            pass
        finally:
            for info_hash, fut in batch.items():
                self._inflight.pop(info_hash, None)
                if not fut.done():
                    fut.set_result(None)

    async def aclose(self) -> None:
        self._cancel_timer()
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_result(None)
        self._pending.clear()
        tasks = [task for task in list(self._flush_tasks) if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
