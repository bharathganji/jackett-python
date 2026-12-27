from dataclasses import dataclass
from typing import Any

import httpx


class JackettAuthError(Exception):
    """Raised when Jackett authentication or cookie refresh fails."""


class IndexerQueueTimeoutError(TimeoutError):
    """Raised when waiting for an indexer concurrency slot exceeds the remaining deadline."""


@dataclass
class IndexerExecutionBudget:
    """Tracks monotonic search deadline and active execution deadline started on first semaphore admission."""

    total_timeout: float
    search_deadline: float
    active_deadline: float | None = None

    def mark_admitted(self, now: float) -> None:
        if self.active_deadline is None:
            self.active_deadline = now + self.total_timeout

    def remaining_budget(self, now: float) -> float:
        remaining = self.search_deadline - now
        if self.active_deadline is not None:
            remaining = min(remaining, self.total_timeout, self.active_deadline - now)
        return remaining

    def compute_request_timeout(self, request_timeout: float, now: float) -> float:
        return min(request_timeout, self.total_timeout, self.remaining_budget(now))


def _has_login_redirect_location(headers: Any) -> bool:
    location = str(headers.get("Location", ""))
    return "/UI/Login" in location or "login" in location.lower()


def _is_auth_failure_response(response: httpx.Response) -> bool:
    """
    Check if response indicates an authentication failure (redirect to login, 401/403, or HTML page).
    """
    if response.status_code in (401, 403):
        return True

    if response.status_code in (301, 302, 303, 307, 308) and _has_login_redirect_location(response.headers):
        return True

    if response.history and any(_has_login_redirect_location(h.headers) for h in response.history):
        return True

    url_str = str(response.url)
    if any(path in url_str for path in ("/UI/Login", "/UI/Dashboard")):
        return True

    content_type = response.headers.get("content-type", "")
    return 200 <= response.status_code < 300 and "text/html" in content_type.lower()
