import json
import logging
import time

import httpx
from fastapi import HTTPException

from app.config import Settings, get_settings
from app.services.auth import (
    IndexerExecutionBudget,
    IndexerQueueTimeoutError,
    JackettAuthError,
    post_with_auth_retry,
)
from app.services.http_client import (
    format_pool_diagnostics,
    get_http_client,
    is_secure_url,
    sanitize_error_text,
)
from app.services.jackett_client.pool import (
    _build_jackett_headers,
    _get_indexer_test_lock,
)

logger = logging.getLogger(__name__)


class IndexerProbeResult(tuple[bool, float, str | None]):
    """3-tuple (ok, latency_ms, error) carrying circuit-breaker failure policy."""

    should_record_circuit_failure: bool

    def __new__(
        cls,
        ok: bool,
        latency_ms: float,
        error: str | None,
        *,
        should_record_circuit_failure: bool | None = None,
    ) -> "IndexerProbeResult":
        instance = super().__new__(cls, (ok, latency_ms, error))
        instance.should_record_circuit_failure = (
            (not ok) if should_record_circuit_failure is None else should_record_circuit_failure
        )
        return instance


def _parse_probe_error_detail(response: httpx.Response, *, api_key: str, base_url: str) -> str:
    raw_detail = ""
    try:
        body = json.loads(response.content)
        if isinstance(body, dict):
            raw_detail = str(body.get("error") or body.get("result") or body.get("message") or "")
    except (json.JSONDecodeError, ValueError, TypeError):
        raw_detail = response.text[:300]
    safe_detail = sanitize_error_text(raw_detail, api_key=api_key, base_url=base_url)
    return safe_detail or f"Upstream indexer test failed (HTTP {response.status_code})"


async def test_jackett_indexer(
    indexer_id: str,
    jackett_cookie: str,
    *,
    client: httpx.AsyncClient | None = None,
    settings: Settings | None = None,
) -> IndexerProbeResult:
    """
    Probe a single configured Jackett indexer via `/api/v2.0/indexers/{indexer_id}/test`
    with bounded timeout and per-indexer concurrency guard.
    Returns (ok, latency_ms, sanitized_error).
    """
    current_settings = settings or get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    api_key = current_settings.API_KEY
    if not is_secure_url(base_url):
        raise HTTPException(
            status_code=400,
            detail="Insecure JACKETT_API_URL: HTTPS or localhost is required",
        )

    cookie = jackett_cookie.strip()
    url = f"{base_url}/api/v2.0/indexers/{indexer_id.strip()}/test"
    params = {"apikey": api_key}
    headers = _build_jackett_headers(cookie)
    timeout = current_settings.INDEXER_REQUEST_TIMEOUT_SECONDS

    lock = _get_indexer_test_lock(indexer_id)
    async with lock:
        started = time.monotonic()
        budget = IndexerExecutionBudget(
            total_timeout=max(0.0, timeout),
            search_deadline=started + max(0.0, timeout),
        )
        active_client = client or get_http_client()
        try:
            if active_client is not None:
                response = await post_with_auth_retry(
                    active_client,
                    url,
                    params,
                    headers,
                    cookie,
                    timeout=timeout,
                    semaphore=None,
                    budget=budget,
                    settings=current_settings,
                )
            else:
                async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, verify=True) as fallback_client:
                    response = await post_with_auth_retry(
                        fallback_client,
                        url,
                        params,
                        headers,
                        cookie,
                        timeout=timeout,
                        semaphore=None,
                        budget=budget,
                        settings=current_settings,
                    )
            latency_ms = round((time.monotonic() - started) * 1000.0, 1)
            if 200 <= response.status_code < 300:
                return IndexerProbeResult(True, latency_ms, None, should_record_circuit_failure=False)

            error_msg = _parse_probe_error_detail(response, api_key=api_key, base_url=base_url)
            return IndexerProbeResult(False, latency_ms, error_msg, should_record_circuit_failure=True)
        except (HTTPException, JackettAuthError):
            raise
        except httpx.PoolTimeout:
            latency_ms = round((time.monotonic() - started) * 1000.0, 1)
            pool_diag = format_pool_diagnostics(active_client)
            logger.warning(f"HTTP connection pool timeout testing indexer {indexer_id!r} ({pool_diag})")
            return IndexerProbeResult(
                False,
                latency_ms,
                "HTTP connection pool timeout while testing upstream indexer",
                should_record_circuit_failure=False,
            )
        except (httpx.TimeoutException, IndexerQueueTimeoutError):
            latency_ms = round((time.monotonic() - started) * 1000.0, 1)
            return IndexerProbeResult(
                False,
                latency_ms,
                "Timeout testing upstream indexer",
                should_record_circuit_failure=True,
            )
        except httpx.HTTPError:
            latency_ms = round((time.monotonic() - started) * 1000.0, 1)
            return IndexerProbeResult(
                False,
                latency_ms,
                "Error connecting to upstream indexer",
                should_record_circuit_failure=True,
            )
        except Exception as exc:  # noqa: BLE001
            latency_ms = round((time.monotonic() - started) * 1000.0, 1)
            safe_msg = sanitize_error_text(str(exc), api_key=api_key, base_url=base_url)
            return IndexerProbeResult(
                False,
                latency_ms,
                safe_msg or "Unexpected error testing upstream indexer",
                should_record_circuit_failure=True,
            )
