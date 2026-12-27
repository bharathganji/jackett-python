from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
)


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
        "allow_methods": ["GET", "POST", "DELETE", "OPTIONS"],
        "allow_headers": [
            "Authorization",
            "Content-Type",
            "Accept",
            "Cache-Control",
            "If-None-Match",
            "Mcp-Session-Id",
            "MCP-Protocol-Version",
            "Last-Event-ID",
        ],
        "expose_headers": ["ETag", "Mcp-Session-Id"],
    }
