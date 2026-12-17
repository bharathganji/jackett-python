import asyncio
import ipaddress
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.services.cache import (
    DetailedIndexer,
    clear_jackett_cookie_cache,
    get_jackett_cookie_from_cache,
    set_jackett_cookie_in_cache,
)
from app.services.utils import sanitize_http_url

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants for error messages
INVALID_RESPONSE_FORMAT = "Invalid response format from Jackett API"
NO_CONFIGURED_INDEXERS = "No configured indexers found"
TRANSIENT_HTTP_STATUSES = frozenset({502, 503, 504})

_APIKEY_PARAM_RE = re.compile(r"(?i)(apikey=)([^&\s'\"]+)")
_cookie_lock = asyncio.Lock()
_last_auth_failure_time: float | None = None
_http_client: httpx.AsyncClient | None = None
_indexer_semaphore: asyncio.Semaphore | None = None
_indexer_semaphore_limit: int = 0


class JackettAuthError(Exception):
    """Raised when Jackett authentication or cookie refresh fails."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    JACKETT_API_URL: str = ""
    API_KEY: str = ""
    PORT: int = 8000
    APP_AUTH_TOKEN: str = ""
    CORS_ALLOWED_ORIGINS: str = ""
    CORS_ALLOW_CREDENTIALS: bool = False
    MAX_CONCURRENT_INDEXERS: int = 10
    MAX_INDEXER_IDS: int = 100
    MAX_QUERY_LENGTH: int = 500
    SEARCH_DEADLINE_SECONDS: float = 120.0
    REFRESH_COOLDOWN_SECONDS: float = 5.0
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = 5
    CIRCUIT_BREAKER_COOLDOWN_SECONDS: float = 60.0
    HTTP_MAX_CONNECTIONS: int = 100
    HTTP_MAX_KEEPALIVE_CONNECTIONS: int = 20
    RETRY_MAX_ATTEMPTS: int = 2
    RETRY_BASE_DELAY_SECONDS: float = 0.25
    AUTH_FAILURE_COOLDOWN_SECONDS: float = 5.0


def get_settings() -> Settings:
    """Return current settings read lazily from environment / .env."""
    return Settings()


def redact_url(url: str | httpx.URL) -> str:
    """Return only the URL path, stripping scheme, host, port, and query parameters (including apikey)."""
    parsed = urlparse(str(url))
    return parsed.path or "/"


def sanitize_error_text(text: str, api_key: str = "", base_url: str = "") -> str:
    """Scrub API keys, apikey query parameters, internal base URLs, and line breaks from error text."""
    sanitized = _APIKEY_PARAM_RE.sub(r"\1[REDACTED]", text)
    if api_key:
        sanitized = sanitized.replace(api_key, "[REDACTED]")
    if base_url:
        sanitized = sanitized.replace(base_url, "[REDACTED_URL]")
    sanitized = sanitized.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return sanitized.strip()


def init_http_client() -> httpx.AsyncClient:
    """Initialize the shared pooled httpx.AsyncClient for the FastAPI lifespan."""
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        return _http_client

    current_settings = get_settings()
    limits = httpx.Limits(
        max_connections=current_settings.HTTP_MAX_CONNECTIONS,
        max_keepalive_connections=current_settings.HTTP_MAX_KEEPALIVE_CONNECTIONS,
    )
    _http_client = httpx.AsyncClient(
        verify=True,
        follow_redirects=True,
        limits=limits,
    )
    return _http_client


async def close_http_client() -> None:
    """Close and clear the shared httpx.AsyncClient."""
    global _http_client
    if _http_client is not None:
        if not _http_client.is_closed:
            await _http_client.aclose()
        _http_client = None


def get_http_client() -> httpx.AsyncClient | None:
    """Return the active shared httpx.AsyncClient if initialized and open."""
    if _http_client is not None and not _http_client.is_closed:
        return _http_client
    return None


def get_indexer_semaphore() -> asyncio.Semaphore:
    """Return a bounded asyncio.Semaphore capping concurrent upstream indexer requests."""
    global _indexer_semaphore, _indexer_semaphore_limit
    limit = max(1, get_settings().MAX_CONCURRENT_INDEXERS)
    if _indexer_semaphore is None or _indexer_semaphore_limit != limit:
        _indexer_semaphore = asyncio.Semaphore(limit)
        _indexer_semaphore_limit = limit
    return _indexer_semaphore


def reset_indexer_semaphore() -> None:
    """Reset the concurrency semaphore (useful in tests)."""
    global _indexer_semaphore, _indexer_semaphore_limit
    _indexer_semaphore = None
    _indexer_semaphore_limit = 0


def reset_auth_failure_cooldown() -> None:
    """Reset the login failure cooldown timestamp and cookie lock (useful in tests)."""
    global _last_auth_failure_time, _cookie_lock
    _last_auth_failure_time = None
    _cookie_lock = asyncio.Lock()


@dataclass
class _CircuitState:
    consecutive_failures: int = 0
    opened_at: float | None = None
    state: str = "closed"  # "closed" | "open" | "half_open"
    half_open_in_flight: bool = False


class CircuitBreaker:
    """In-memory per-indexer circuit breaker with closed, open, and half-open states."""

    def __init__(self) -> None:
        self._states: dict[str, _CircuitState] = {}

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
            cooldown = get_settings().CIRCUIT_BREAKER_COOLDOWN_SECONDS
            if state.opened_at is not None and (time.monotonic() - state.opened_at) >= cooldown:
                state.state = "half_open"
                state.half_open_in_flight = True
                return True
            if force:
                state.state = "half_open"
                state.half_open_in_flight = True
                return True
            return False

        # half_open: admit only one concurrent probe at a time
        if state.half_open_in_flight:
            return False
        state.half_open_in_flight = True
        return True

    def record_success(self, indexer_id: str) -> None:
        state = self._get_or_create(indexer_id)
        state.consecutive_failures = 0
        state.opened_at = None
        state.state = "closed"
        state.half_open_in_flight = False

    def record_failure(self, indexer_id: str) -> None:
        state = self._get_or_create(indexer_id)
        threshold = max(1, get_settings().CIRCUIT_BREAKER_FAILURE_THRESHOLD)
        state.consecutive_failures += 1
        state.half_open_in_flight = False
        if state.state == "half_open" or state.consecutive_failures >= threshold:
            state.state = "open"
            state.opened_at = time.monotonic()

    def release_probe(self, indexer_id: str) -> None:
        """Release an in-flight half-open probe slot without recording a failure."""
        state = self._states.get(indexer_id)
        if state is not None and state.state == "half_open":
            state.half_open_in_flight = False
            if state.opened_at is not None:
                cooldown = get_settings().CIRCUIT_BREAKER_COOLDOWN_SECONDS
                if (time.monotonic() - state.opened_at) < cooldown:
                    state.state = "open"

    def get_state(self, indexer_id: str) -> str:
        state = self._states.get(indexer_id)
        if state is None:
            return "closed"
        if state.state == "open" and state.opened_at is not None:
            cooldown = get_settings().CIRCUIT_BREAKER_COOLDOWN_SECONDS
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
            cooldown = max(0.0, get_settings().CIRCUIT_BREAKER_COOLDOWN_SECONDS)
            remaining = max(0.0, round(cooldown - (time.monotonic() - state.opened_at), 1))

        return {
            "circuit_state": effective_state,
            "cooldown_remaining_s": remaining,
            "consecutive_failures": state.consecutive_failures,
        }

    def reset(self) -> None:
        self._states.clear()


circuit_breaker = CircuitBreaker()


def is_secure_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme == "https":
        return True

    hostname = parsed.hostname
    if not hostname:
        return False

    if hostname in ("localhost", "127.0.0.1", "::1"):
        return True

    try:
        # Allow private IP networks (RFC 1918)
        ip = ipaddress.ip_address(hostname)
        if ip.is_private:
            return True
    except ValueError:
        pass

    # Allow dotless hostnames (e.g. docker service names like 'jackett')
    if "." not in hostname:
        return True

    return False


def _is_auth_failure_response(response: httpx.Response) -> bool:
    """
    Check if response indicates an authentication failure (redirect to login, 401/403, or HTML page).
    """
    if response.status_code in (401, 403):
        return True

    if response.status_code in (301, 302, 303, 307, 308):
        location = response.headers.get("Location", "")
        if "/UI/Login" in location or "login" in location.lower():
            return True

    if response.history:
        for history_resp in response.history:
            loc = history_resp.headers.get("Location", "")
            if "/UI/Login" in loc or "login" in loc.lower():
                return True

    url_str = str(response.url)
    if any(path in url_str for path in ("/UI/Login", "/UI/Dashboard")):
        return True

    content_type = response.headers.get("content-type", "")
    if 200 <= response.status_code < 300 and "text/html" in content_type.lower():
        return True

    return False


async def _get_with_auth_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    current_cookie: str,
    timeout: float,
) -> httpx.Response:
    """
    Perform an authenticated GET request with coalesced single-retry cookie refresh on auth failure.
    Raises JackettAuthError if re-authentication fails or auth still fails after retry.
    """
    response = await client.get(url, params=params, headers=headers, timeout=timeout)

    if _is_auth_failure_response(response):
        logger.warning(
            f"Jackett cookie invalid or expired (status={response.status_code}, path={redact_url(response.url)}). "
            "Refreshing cookie and retrying..."
        )
        new_cookie = await get_jackett_cookie_cached(force_refresh=True, failed_cookie=current_cookie)
        if not new_cookie:
            raise JackettAuthError("Failed to re-authenticate with Jackett")

        retry_headers = dict(headers)
        retry_headers["Cookie"] = f"Jackett={new_cookie.strip()}"
        response = await client.get(url, params=params, headers=retry_headers, timeout=timeout)

        if _is_auth_failure_response(response):
            logger.error(f"Authentication failed even after refreshing cookie: status={response.status_code}")
            raise JackettAuthError("Authentication failed with Jackett API after cookie refresh")

    return response


async def fetch_indexers_data(
    jackett_cookie: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch raw indexer data from Jackett API.
    Common function used by get_configured_indexers and get_detailed_configured_indexers.
    If the provided or cached cookie is expired/invalid, automatically refreshes the cookie and retries once.
    """
    current_settings = get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    api_key = current_settings.API_KEY

    if not is_secure_url(base_url):
        raise HTTPException(
            status_code=400,
            detail="Insecure JACKETT_API_URL: HTTPS or localhost is required to transmit credentials securely",
        )

    resolved_cookie: str | None = jackett_cookie.strip() if jackett_cookie else None
    if not resolved_cookie:
        resolved_cookie = await get_jackett_cookie_cached()
    if not resolved_cookie:
        raise HTTPException(status_code=400, detail="Jackett cookie is required")

    cookie = resolved_cookie.strip()
    params = {"apikey": api_key, "configured": "true"}
    headers = {
        "Cookie": f"Jackett={cookie}",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
    }
    url = f"{base_url}/api/v2.0/indexers"
    max_retries = max(0, current_settings.RETRY_MAX_ATTEMPTS)
    base_delay = max(0.0, current_settings.RETRY_BASE_DELAY_SECONDS)

    async def _fetch_once_with_retries(active_client: httpx.AsyncClient) -> httpx.Response:
        attempt = 0
        while True:
            try:
                resp = await _get_with_auth_retry(active_client, url, params, headers, cookie, timeout=30.0)
                resp.raise_for_status()
                return resp
            except httpx.HTTPStatusError as e:
                if e.response.status_code in TRANSIENT_HTTP_STATUSES and attempt < max_retries:
                    attempt += 1
                    delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, base_delay * 0.5)
                    logger.warning(
                        f"Transient HTTP {e.response.status_code} fetching indexers, "
                        f"retrying ({attempt}/{max_retries})..."
                    )
                    await asyncio.sleep(delay)
                    continue
                raise
            except (httpx.TimeoutException, httpx.TransportError) as e:
                if attempt < max_retries:
                    attempt += 1
                    delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, base_delay * 0.5)
                    logger.warning(
                        f"Transient {type(e).__name__} fetching indexers, "
                        f"retrying ({attempt}/{max_retries})..."
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

    try:
        active_client = client or get_http_client()
        if active_client is not None:
            response = await _fetch_once_with_retries(active_client)
        else:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True, verify=True) as fallback_client:
                response = await _fetch_once_with_retries(fallback_client)

        try:
            indexers_data = response.json()
        except (ValueError, json.JSONDecodeError) as e:
            logger.error(f"Failed to parse indexers JSON response ({type(e).__name__})")
            raise HTTPException(status_code=500, detail=INVALID_RESPONSE_FORMAT) from e

        if not isinstance(indexers_data, list):
            raise HTTPException(status_code=500, detail=INVALID_RESPONSE_FORMAT)

        return indexers_data

    except HTTPException:
        raise
    except JackettAuthError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e
    except httpx.HTTPStatusError as e:
        error_message = f"Jackett API HTTP error: {e.response.status_code}"
        logger.error(error_message)
        raise HTTPException(status_code=e.response.status_code, detail=error_message) from e
    except httpx.TimeoutException as e:
        error_message = "Timeout connecting to Jackett API"
        logger.error(error_message)
        raise HTTPException(status_code=504, detail=error_message) from e
    except httpx.HTTPError as e:
        logger.error(f"Error connecting to Jackett API ({type(e).__name__})")
        raise HTTPException(status_code=500, detail="Error connecting to Jackett API") from e
    except Exception as e:  # noqa: BLE001
        logger.error(f"Unexpected error fetching indexers ({type(e).__name__})")
        raise HTTPException(status_code=500, detail="Unexpected error fetching indexers") from e


async def get_configured_indexers(
    jackett_cookie: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[str]:
    indexers_data = await fetch_indexers_data(jackett_cookie, client=client)
    configured_indexers = [
        indexer["id"]
        for indexer in indexers_data
        if isinstance(indexer, dict) and indexer.get("configured", False) and indexer.get("id")
    ]
    if not configured_indexers:
        logger.warning(NO_CONFIGURED_INDEXERS)
    return configured_indexers


TORZNAB_PARENT_GROUPS: dict[int, str] = {
    1000: "Console",
    2000: "Movies",
    3000: "Audio",
    4000: "PC",
    5000: "TV",
    6000: "XXX",
    7000: "Books",
    8000: "Other",
}


def _parse_indexer_categories(caps: Any) -> list[str]:
    """Normalize Jackett indexer `caps` entries into unique, sorted top-level category groups."""
    if not isinstance(caps, list):
        return []

    groups: set[str] = set()

    for item in caps:
        if not isinstance(item, dict):
            continue

        raw_id = item.get("ID", item.get("id"))
        raw_name = item.get("Name", item.get("name"))
        if (
            not isinstance(raw_id, (int, str))
            or isinstance(raw_id, bool)
            or not isinstance(raw_name, str)
        ):
            continue

        id_str = str(raw_id).strip()
        name_str = raw_name.strip()
        if not id_str or not name_str:
            continue

        group = "Other"
        try:
            num_id = int(id_str)
        except ValueError:
            num_id = None

        if num_id is not None and 1000 <= num_id <= 8999:
            group = TORZNAB_PARENT_GROUPS.get((num_id // 1000) * 1000, "Other")

        groups.add(group)

    return sorted(groups, key=lambda g: (g == "Other", g))


async def get_detailed_configured_indexers(
    jackett_cookie: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[DetailedIndexer]:
    """
    Get detailed information about configured indexers including id, name, type, last_error,
    site_link, and categories.
    """
    current_settings = get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    api_key = current_settings.API_KEY

    indexers_data = await fetch_indexers_data(jackett_cookie, client=client)
    detailed_indexers: list[DetailedIndexer] = []
    for indexer in indexers_data:
        if isinstance(indexer, dict) and indexer.get("configured", False) and indexer.get("id"):
            indexer_id = str(indexer["id"])
            raw_name = indexer.get("name")
            raw_type = indexer.get("type")
            raw_last_error = indexer.get("last_error")
            safe_last_error = (
                sanitize_error_text(raw_last_error, api_key=api_key, base_url=base_url)
                if isinstance(raw_last_error, str) and raw_last_error.strip()
                else ""
            )
            detailed_indexers.append(
                {
                    "id": indexer_id,
                    "name": raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else indexer_id,
                    "type": raw_type.strip() if isinstance(raw_type, str) else "",
                    "last_error": safe_last_error,
                    "site_link": sanitize_http_url(indexer.get("site_link")) or "",
                    "categories": _parse_indexer_categories(indexer.get("caps")),
                }
            )
    if not detailed_indexers:
        logger.warning(NO_CONFIGURED_INDEXERS)
    return detailed_indexers


async def _fetch_results_once(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    cookie: str,
) -> list[dict[str, Any]]:
    response = await _get_with_auth_retry(client, url, params, headers, cookie, timeout=60.0)
    response.raise_for_status()

    try:
        data = response.json()
    except (ValueError, json.JSONDecodeError) as e:
        raise ValueError(INVALID_RESPONSE_FORMAT) from e

    if not isinstance(data, dict):
        raise ValueError(INVALID_RESPONSE_FORMAT)

    results = data.get("Results", [])
    if not isinstance(results, list):
        raise ValueError("Invalid results format from Jackett API")

    return results


async def _fetch_results_from_jackett(
    indexer_id: str,
    query: str,
    jackett_cookie: str,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch results from the Jackett API for a single indexer with bounded retries on transient errors.
    Raises ValueError, JackettAuthError, or httpx exceptions on failure.
    """
    if not indexer_id or not indexer_id.strip():
        raise ValueError("Invalid indexer_id provided")

    if not query or not query.strip():
        raise ValueError("Invalid query provided")

    if not jackett_cookie or not jackett_cookie.strip():
        raise ValueError("Invalid jackett_cookie provided")

    current_settings = get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    api_key = current_settings.API_KEY
    max_retries = max(0, current_settings.RETRY_MAX_ATTEMPTS)
    base_delay = max(0.0, current_settings.RETRY_BASE_DELAY_SECONDS)

    cookie = jackett_cookie.strip()
    url = f"{base_url}/api/v2.0/indexers/{indexer_id.strip()}/results"
    params: dict[str, Any] = {"apikey": api_key, "Query": query.strip()}
    if categories:
        params["Category[]"] = list(categories)
    headers = {
        "Cookie": f"Jackett={cookie}",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
    }

    async def _run_with_retries(active_client: httpx.AsyncClient) -> list[dict[str, Any]]:
        attempt = 0
        while True:
            try:
                return await _fetch_results_once(active_client, url, params, headers, cookie)
            except httpx.HTTPStatusError as e:
                if e.response.status_code in TRANSIENT_HTTP_STATUSES and attempt < max_retries:
                    attempt += 1
                    delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, base_delay * 0.5)
                    logger.warning(
                        f"Transient HTTP {e.response.status_code} for indexer {indexer_id!r}, "
                        f"retrying ({attempt}/{max_retries})..."
                    )
                    await asyncio.sleep(delay)
                    continue
                raise
            except (httpx.TimeoutException, httpx.TransportError) as e:
                if attempt < max_retries:
                    attempt += 1
                    delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, base_delay * 0.5)
                    logger.warning(
                        f"Transient {type(e).__name__} for indexer {indexer_id!r}, "
                        f"retrying ({attempt}/{max_retries})..."
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

    shared_client = client or get_http_client()
    if shared_client is not None:
        return await _run_with_retries(shared_client)

    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True, verify=True) as fallback_client:
        return await _run_with_retries(fallback_client)


async def _enqueue_message(
    result_queue: asyncio.Queue[dict[str, Any]],
    indexer_id: str,
    message_type: str,
    data: Any = None,
) -> None:
    """
    Helper function to enqueue a message for stream_jackett_results_for_indexer.
    """
    try:
        await result_queue.put(
            {
                "type": message_type,
                "indexer_id": indexer_id,
                "data": data,
            }
        )
    except Exception as queue_error:  # noqa: BLE001
        logger.error(f"Failed to put {message_type} in queue for {indexer_id!r}: {type(queue_error).__name__}")


async def stream_jackett_results_for_indexer(
    indexer_id: str,
    query: str,
    result_queue: asyncio.Queue[dict[str, Any]],
    jackett_cookie: str,
    client: httpx.AsyncClient | None = None,
    categories: list[str] | None = None,
    force: bool = False,
) -> None:
    """
    Fetch results from a single indexer and put them in the queue as they arrive.
    Always enqueues a terminal indexer_complete or indexer_error event (except on cancellation).
    """
    current_settings = get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    api_key = current_settings.API_KEY

    if not is_secure_url(base_url):
        error_msg = "Insecure JACKETT_API_URL: HTTPS or localhost is required"
        logger.error(error_msg)
        await _enqueue_message(result_queue, indexer_id, "indexer_error", {"error": error_msg})
        return

    if not circuit_breaker.allow_request(indexer_id, force=force):
        logger.warning(f"Circuit breaker open for indexer {indexer_id!r}; skipping upstream call")
        await _enqueue_message(
            result_queue,
            indexer_id,
            "indexer_error",
            {"error": "Indexer temporarily unavailable (circuit open)"},
        )
        return

    try:
        async with get_indexer_semaphore():
            if categories:
                results = await _fetch_results_from_jackett(
                    indexer_id,
                    query,
                    jackett_cookie,
                    client=client,
                    categories=categories,
                )
            else:
                results = await _fetch_results_from_jackett(indexer_id, query, jackett_cookie, client=client)

        circuit_breaker.record_success(indexer_id)

        for result in results:
            if isinstance(result, dict):
                await _enqueue_message(result_queue, indexer_id, "result", result)

        await _enqueue_message(result_queue, indexer_id, "indexer_complete", None)

    except asyncio.CancelledError:
        circuit_breaker.release_probe(indexer_id)
        raise
    except JackettAuthError:
        circuit_breaker.release_probe(indexer_id)
        logger.warning(f"Authentication failed fetching from indexer {indexer_id!r}")
        await _enqueue_message(
            result_queue,
            indexer_id,
            "indexer_error",
            {"error": "Authentication failed with Jackett API"},
        )
    except httpx.HTTPStatusError as e:
        circuit_breaker.record_failure(indexer_id)
        logger.error(f"HTTP error fetching from indexer {indexer_id!r}: status={e.response.status_code}")
        await _enqueue_message(
            result_queue,
            indexer_id,
            "indexer_error",
            {"error": f"Upstream indexer error (HTTP {e.response.status_code})"},
        )
    except httpx.TimeoutException:
        circuit_breaker.record_failure(indexer_id)
        logger.warning(f"Timeout fetching from indexer {indexer_id!r}")
        await _enqueue_message(
            result_queue,
            indexer_id,
            "indexer_error",
            {"error": "Timeout fetching from upstream indexer"},
        )
    except httpx.HTTPError as e:
        circuit_breaker.record_failure(indexer_id)
        logger.error(f"Transport error fetching from indexer {indexer_id!r} ({type(e).__name__})")
        await _enqueue_message(
            result_queue,
            indexer_id,
            "indexer_error",
            {"error": "Error connecting to upstream indexer"},
        )
    except ValueError as e:
        circuit_breaker.record_failure(indexer_id)
        safe_msg = sanitize_error_text(str(e), api_key=api_key, base_url=base_url) or INVALID_RESPONSE_FORMAT
        logger.error(f"Invalid response from indexer {indexer_id!r}: {safe_msg}")
        await _enqueue_message(result_queue, indexer_id, "indexer_error", {"error": safe_msg})
    except Exception as e:  # noqa: BLE001
        circuit_breaker.record_failure(indexer_id)
        logger.error(f"Unexpected error fetching from indexer {indexer_id!r} ({type(e).__name__})")
        await _enqueue_message(
            result_queue,
            indexer_id,
            "indexer_error",
            {"error": "Unexpected error fetching from upstream indexer"},
        )


async def get_jackett_cookie_cached(
    force_refresh: bool = False,
    failed_cookie: str | None = None,
) -> str | None:
    """
    Retrieves the 'Jackett' cookie from in-memory cache first, and if not available or refresh is requested,
    fetches it using the authentication flow and caches it in memory.

    When `failed_cookie` is supplied, concurrent refresh requests are coalesced inside `_cookie_lock`:
    if another task already replaced `failed_cookie`, the newly cached cookie is returned immediately
    without running another login flow.
    """
    global _last_auth_failure_time

    if not force_refresh and failed_cookie is None:
        cached_cookie = get_jackett_cookie_from_cache()
        if cached_cookie:
            logger.info("Using cached Jackett cookie")
            return cached_cookie

    async with _cookie_lock:
        cached_cookie = get_jackett_cookie_from_cache()

        if failed_cookie is not None:
            if cached_cookie and cached_cookie != failed_cookie:
                logger.info("Reusing freshly refreshed Jackett cookie from another task")
                return cached_cookie
            clear_jackett_cookie_cache()
        elif not force_refresh and cached_cookie:
            logger.info("Using cached Jackett cookie")
            return cached_cookie

        cooldown = max(0.0, get_settings().AUTH_FAILURE_COOLDOWN_SECONDS)
        if _last_auth_failure_time is not None and cooldown > 0.0:
            if (time.monotonic() - _last_auth_failure_time) < cooldown:
                logger.warning("Skipping Jackett login during auth failure cooldown window")
                return None

        logger.info(f"Fetching new Jackett cookie (force_refresh={force_refresh})")
        cookie = await get_jackett_cookie()
        if cookie:
            _last_auth_failure_time = None
            set_jackett_cookie_in_cache(cookie)
        else:
            _last_auth_failure_time = time.monotonic()

        return cookie


async def _perform_jackett_login_flow(dashboard_url: str, login_url: str) -> str | None:
    """
    Executes the multi-step login flow to obtain the Jackett cookie using an isolated cookie jar.
    """
    async with httpx.AsyncClient(follow_redirects=True, verify=True) as client:
        logger.info("Step 1: Requesting Dashboard (expecting redirect to Login)")
        response = await client.get(dashboard_url)
        logger.debug(f"Dashboard response status: {response.status_code}")
        response.raise_for_status()

        logger.info("Step 2: Requesting Login with TestCookie")
        response = await client.get(login_url, cookies={"TestCookie": "1"})
        logger.debug(f"Login with TestCookie response status: {response.status_code}")
        response.raise_for_status()

        logger.info("Step 3: Requesting Login with cookiesChecked")
        response = await client.get(f"{login_url}?cookiesChecked=1")
        logger.debug(f"Login with cookiesChecked response status: {response.status_code}")
        response.raise_for_status()

        logger.info("Step 4: Final request to Dashboard with Jackett cookie")
        response = await client.get(dashboard_url)
        logger.debug(f"Final Dashboard response status: {response.status_code}")
        response.raise_for_status()

        return client.cookies.get("Jackett")


async def get_jackett_cookie() -> str | None:
    """
    Retrieves the 'Jackett' cookie by following the authentication flow.
    Returns the value of the 'Jackett' cookie, or None if the login fails.
    """
    base_url = get_settings().JACKETT_API_URL.rstrip("/")
    if not is_secure_url(base_url):
        logger.error("Insecure JACKETT_API_URL: HTTPS or localhost is required for authentication")
        return None

    dashboard_url = f"{base_url}/UI/Dashboard"
    login_url = f"{base_url}/UI/Login"

    try:
        jackett_cookie = await _perform_jackett_login_flow(dashboard_url, login_url)

        if not jackett_cookie:
            logger.warning("Jackett cookie not found after authentication flow")
            return None

        logger.info("Successfully obtained Jackett cookie")
        return jackett_cookie
    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error during Jackett authentication: status={e.response.status_code}")
        return None
    except httpx.TimeoutException:
        logger.error("Timeout during Jackett authentication")
        return None
    except Exception as e:  # noqa: BLE001
        logger.error(f"Unexpected error during Jackett authentication ({type(e).__name__})")
        return None
