import asyncio
import logging
import time
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.services.http_client import is_secure_url

logger = logging.getLogger(__name__)


async def _login_get(
    client: httpx.AsyncClient,
    url: str,
    *,
    cookies: dict[str, str] | None = None,
    deadline: float | None = None,
) -> httpx.Response:
    kwargs: dict[str, Any] = {}
    if cookies is not None:
        kwargs["cookies"] = cookies
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise httpx.TimeoutException("Timed out during Jackett login flow")
        kwargs["timeout"] = remaining
        async with asyncio.timeout(remaining):
            return await client.get(url, **kwargs)
    return await client.get(url, **kwargs)


async def _perform_jackett_login_flow(
    dashboard_url: str,
    login_url: str,
    *,
    deadline: float | None = None,
) -> str | None:
    """
    Executes the multi-step login flow to obtain the Jackett cookie using an isolated cookie jar.
    """
    async with httpx.AsyncClient(follow_redirects=True, verify=True) as client:
        logger.info("Step 1: Requesting Dashboard (expecting redirect to Login)")
        response = await _login_get(client, dashboard_url, deadline=deadline)
        logger.debug(f"Dashboard response status: {response.status_code}")
        response.raise_for_status()

        logger.info("Step 2: Requesting Login with TestCookie")
        response = await _login_get(client, login_url, cookies={"TestCookie": "1"}, deadline=deadline)
        logger.debug(f"Login with TestCookie response status: {response.status_code}")
        response.raise_for_status()

        logger.info("Step 3: Requesting Login with cookiesChecked")
        response = await _login_get(client, f"{login_url}?cookiesChecked=1", deadline=deadline)
        logger.debug(f"Login with cookiesChecked response status: {response.status_code}")
        response.raise_for_status()

        logger.info("Step 4: Final request to Dashboard with Jackett cookie")
        response = await _login_get(client, dashboard_url, deadline=deadline)
        logger.debug(f"Final Dashboard response status: {response.status_code}")
        response.raise_for_status()

        return client.cookies.get("Jackett")


async def get_jackett_cookie(
    *,
    timeout: float | None = None,
    deadline: float | None = None,
    settings: Settings | None = None,
) -> str | None:
    """
    Retrieves the 'Jackett' cookie by following the authentication flow.
    Returns the value of the 'Jackett' cookie, or None if the login fails.
    """
    current_settings = settings or get_settings()
    base_url = current_settings.JACKETT_API_URL.rstrip("/")
    if not is_secure_url(base_url):
        logger.error("Insecure JACKETT_API_URL: HTTPS or localhost is required for authentication")
        return None

    dashboard_url = f"{base_url}/UI/Dashboard"
    login_url = f"{base_url}/UI/Login"
    effective_deadline = (
        deadline if deadline is not None else (time.monotonic() + max(0.0, timeout) if timeout is not None else None)
    )

    try:
        jackett_cookie = await _perform_jackett_login_flow(dashboard_url, login_url, deadline=effective_deadline)

        if not jackett_cookie:
            logger.warning("Jackett cookie not found after authentication flow")
            return None

        logger.info("Successfully obtained Jackett cookie")
        return jackett_cookie
    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error during Jackett authentication: status={e.response.status_code}")
        return None
    except (httpx.TimeoutException, TimeoutError):
        logger.error("Timeout during Jackett authentication")
        return None
    except Exception as e:  # noqa: BLE001
        logger.error(f"Unexpected error during Jackett authentication ({type(e).__name__})")
        return None
