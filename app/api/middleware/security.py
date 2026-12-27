import re
from typing import Any
from urllib.parse import urlsplit

from fastapi.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
)

_CORS_ALLOW_METHODS: list[str] = ["GET", "POST", "DELETE", "OPTIONS"]
_CORS_ALLOW_HEADERS: list[str] = [
    "Authorization",
    "Content-Type",
    "Accept",
    "Cache-Control",
    "If-None-Match",
    "Mcp-Session-Id",
    "MCP-Protocol-Version",
    "Last-Event-ID",
]
_CORS_EXPOSE_HEADERS: list[str] = ["ETag", "Mcp-Session-Id"]


class SecurityHeadersMiddleware:
    """
    Pure ASGI middleware that attaches baseline security headers to all HTTP responses
    without buffering StreamingResponse / SSE streams.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {name.lower() for name, _ in headers}
                for header_name, header_value in SECURITY_HEADERS:
                    if header_name not in existing:
                        headers.append((header_name, header_value))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_security_headers)


def build_cors_config(allowed_origins_raw: str, allow_credentials: bool = False) -> dict[str, Any]:
    """
    Build safe CORSMiddleware configuration from environment settings.
    Rejects combining wildcard '*' with allow_credentials=True.
    """
    origins = [origin.strip() for origin in allowed_origins_raw.split(",") if origin.strip()]
    has_wildcard = "*" in origins

    if has_wildcard and allow_credentials:
        raise ValueError("CORS_ALLOW_CREDENTIALS cannot be True when CORS_ALLOWED_ORIGINS contains '*'")

    effective_credentials = False if (not origins or has_wildcard) else allow_credentials

    return {
        "allow_origins": origins,
        "allow_credentials": effective_credentials,
        "allow_methods": list(_CORS_ALLOW_METHODS),
        "allow_headers": list(_CORS_ALLOW_HEADERS),
        "expose_headers": list(_CORS_EXPOSE_HEADERS),
    }


def _wildcard_port_origin_to_regex(pattern: str) -> str | None:
    prefix = pattern[:-2]
    parsed = urlsplit(prefix)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    return rf"{re.escape(prefix)}(?::\d+)?"


def build_mcp_cors_config(allowed_origins_raw: str) -> dict[str, Any]:
    """
    Build CORSMiddleware configuration for /mcp from MCP_ALLOWED_ORIGINS.
    Maps exact origins or '*' to allow_origins, converts ':*' port patterns into an escaped
    allow_origin_regex, and always forces allow_credentials=False.
    """
    allow_origins: list[str] = []
    regex_parts: list[str] = []

    for raw_entry in allowed_origins_raw.split(","):
        cleaned = raw_entry.strip().rstrip("/")
        if not cleaned:
            continue
        if cleaned == "*":
            allow_origins.append("*")
        elif cleaned.endswith(":*"):
            regex_fragment = _wildcard_port_origin_to_regex(cleaned)
            if regex_fragment is not None:
                regex_parts.append(regex_fragment)
        else:
            parsed = urlsplit(cleaned)
            if parsed.scheme in ("http", "https") and parsed.hostname and not parsed.path and not parsed.query:
                allow_origins.append(cleaned)

    allow_origin_regex = rf"^(?:{'|'.join(regex_parts)})$" if regex_parts else None
    return {
        "allow_origins": allow_origins,
        "allow_origin_regex": allow_origin_regex,
        "allow_credentials": False,
        "allow_methods": list(_CORS_ALLOW_METHODS),
        "allow_headers": list(_CORS_ALLOW_HEADERS),
        "expose_headers": list(_CORS_EXPOSE_HEADERS),
    }


class PathScopedCORSMiddleware:
    """
    Pure ASGI CORS router applying MCP_ALLOWED_ORIGINS on /mcp and /mcp/*
    while keeping CORS_ALLOWED_ORIGINS strictly scoped to REST routes.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        rest_cors_config: dict[str, Any],
        mcp_cors_config: dict[str, Any],
    ) -> None:
        self.app = app
        self._rest_cors = CORSMiddleware(app, **rest_cors_config)
        self._mcp_cors = CORSMiddleware(app, **mcp_cors_config)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path", ""))
        if path == "/mcp" or path.startswith("/mcp/"):
            await self._mcp_cors(scope, receive, send)
            return
        await self._rest_cors(scope, receive, send)
