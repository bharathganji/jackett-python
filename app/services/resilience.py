import asyncio
import random
import time
from dataclasses import dataclass
from typing import Any

from app.config import Settings, get_settings

TRANSIENT_HTTP_STATUSES = frozenset({502, 503, 504})

_indexer_semaphore: asyncio.Semaphore | None = None
_indexer_semaphore_limit: int = 0


def compute_retry_delay(attempt: int, base_delay: float) -> float:
    """Compute exponential backoff delay with jitter for 1-indexed retry attempt."""
    return float(base_delay * (2 ** (attempt - 1)) + random.uniform(0, base_delay * 0.5))


def get_indexer_semaphore(settings: Settings | None = None) -> asyncio.Semaphore:
    """Return a bounded asyncio.Semaphore capping concurrent upstream indexer requests."""
    global _indexer_semaphore, _indexer_semaphore_limit
    current_settings = settings or get_settings()
    limit = current_settings.MAX_CONCURRENT_INDEXERS
    if _indexer_semaphore is None or _indexer_semaphore_limit != limit:
        _indexer_semaphore = asyncio.Semaphore(limit)
        _indexer_semaphore_limit = limit
    return _indexer_semaphore


def reset_indexer_semaphore() -> None:
    """Reset the concurrency semaphore (useful in tests)."""
    global _indexer_semaphore, _indexer_semaphore_limit
    _indexer_semaphore = None
    _indexer_semaphore_limit = 0


@dataclass
class _CircuitState:
    consecutive_failures: int = 0
    opened_at: float | None = None
    state: str = "closed"  # "closed" | "open" | "half_open"
    half_open_in_flight: bool = False


class CircuitBreaker:
    """In-memory per-indexer circuit breaker with closed, open, and half-open states."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings
        self._states: dict[str, _CircuitState] = {}
        self._generation: int = 0

    @property
    def generation(self) -> int:
        return self._generation

    def has_open_circuit(self) -> bool:
        """Return True when any tracked indexer circuit is currently in the open state."""
        return any(state.state == "open" for state in self._states.values())

    def _current_settings(self) -> Settings:
        return self._settings or get_settings()

    def _get_or_create(self, indexer_id: str) -> _CircuitState:
        state = self._states.get(indexer_id)
        if state is None:
            state = _CircuitState()
            self._states[indexer_id] = state
        return state

    def allow_request(self, indexer_id: str, *, force: bool = False) -> bool:
        state = self._states.get(indexer_id)
        if state is None or state.state == "closed":
            return True

        if state.state == "open":
            cooldown = self._current_settings().CIRCUIT_BREAKER_COOLDOWN_SECONDS
            cooldown_elapsed = state.opened_at is not None and (time.monotonic() - state.opened_at) >= cooldown
            if cooldown_elapsed or force:
                state.state = "half_open"
                state.half_open_in_flight = True
                self._generation += 1
                return True
            return False

        # half_open: admit only one concurrent probe at a time
        if state.half_open_in_flight:
            return False
        state.half_open_in_flight = True
        self._generation += 1
        return True

    def record_success(self, indexer_id: str) -> None:
        state = self._states.get(indexer_id)
        if state is None or (
            state.state == "closed"
            and state.consecutive_failures == 0
            and state.opened_at is None
            and not state.half_open_in_flight
        ):
            return
        state.consecutive_failures = 0
        state.opened_at = None
        state.state = "closed"
        state.half_open_in_flight = False
        self._generation += 1

    def record_failure(self, indexer_id: str) -> None:
        state = self._get_or_create(indexer_id)
        threshold = self._current_settings().CIRCUIT_BREAKER_FAILURE_THRESHOLD
        state.consecutive_failures += 1
        state.half_open_in_flight = False
        if state.state == "half_open" or state.consecutive_failures >= threshold:
            state.state = "open"
            state.opened_at = time.monotonic()
        self._generation += 1

    def release_probe(self, indexer_id: str) -> None:
        """Release an in-flight half-open probe slot without recording a failure."""
        state = self._states.get(indexer_id)
        if state is not None and state.state == "half_open":
            state.half_open_in_flight = False
            if state.opened_at is not None:
                cooldown = self._current_settings().CIRCUIT_BREAKER_COOLDOWN_SECONDS
                if (time.monotonic() - state.opened_at) < cooldown:
                    state.state = "open"
            self._generation += 1

    def get_state(self, indexer_id: str) -> str:
        state = self._states.get(indexer_id)
        if state is None:
            return "closed"
        if state.state == "open" and state.opened_at is not None:
            cooldown = self._current_settings().CIRCUIT_BREAKER_COOLDOWN_SECONDS
            if (time.monotonic() - state.opened_at) >= cooldown:
                return "half_open"
        return state.state

    def get_status(self, indexer_id: str) -> dict[str, Any]:
        """Return live circuit breaker status metadata for an indexer."""
        state = self._states.get(indexer_id)
        if state is None:
            return {
                "circuit_state": "closed",
                "cooldown_remaining_s": 0.0,
                "consecutive_failures": 0,
            }

        effective_state = self.get_state(indexer_id)
        remaining = 0.0
        if effective_state == "open" and state.opened_at is not None:
            cooldown = self._current_settings().CIRCUIT_BREAKER_COOLDOWN_SECONDS
            remaining = max(0.0, round(cooldown - (time.monotonic() - state.opened_at), 1))

        return {
            "circuit_state": effective_state,
            "cooldown_remaining_s": remaining,
            "consecutive_failures": state.consecutive_failures,
        }

    def reset(self) -> None:
        self._states.clear()
        self._generation += 1


circuit_breaker = CircuitBreaker()
