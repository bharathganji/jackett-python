"""MCP indexer listing and safe torrent/magnet inspection."""

import logging
from typing import Any

import httpx
from fastapi import HTTPException

from app.api.indexers import load_detailed_indexers
from app.api.routes import IndexerStatusItem
from app.config import Settings, get_settings
from app.services.mcp_search.schemas import (
    McpIndexerListOutput,
    McpInspectExtensionItem,
    McpInspectFileItem,
    McpInspectOutput,
    _safe_error,
)
from app.services.mcp_serializer import is_internal_or_secret_url, resolve_inspect_token
from app.services.resilience import CircuitBreaker
from app.services.resilience import circuit_breaker as default_circuit_breaker
from app.services.torrent_proxy.inspect import inspect_jackett_torrent, inspect_magnet_uri
from app.services.torrent_proxy.validation import (
    TorrentFetchError,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    validate_jackett_torrent_url,
)
from app.services.utils import sanitize_magnet_uri

logger = logging.getLogger(__name__)


def _sanitize_indexer_item(raw_indexer: dict[str, Any], settings: Settings) -> dict[str, Any]:
    cleaned = dict(raw_indexer)
    site_link = cleaned.get("site_link")
    if isinstance(site_link, str) and is_internal_or_secret_url(site_link, settings.JACKETT_API_URL):
        cleaned["site_link"] = ""
    last_error = cleaned.get("last_error")
    if isinstance(last_error, str) and last_error:
        cleaned["last_error"] = _safe_error(last_error, settings)
    description = cleaned.get("description")
    if isinstance(description, str) and description:
        cleaned["description"] = _safe_error(description, settings)
    return cleaned


async def mcp_list_indexers(
    *,
    settings: Settings | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> McpIndexerListOutput:
    """
    List configured indexers with categories, subcategories, tags, search capabilities,
    and live circuit breaker status. Always enforces refresh=False.
    """
    current = settings or get_settings()
    active_cb = circuit_breaker if circuit_breaker is not None else default_circuit_breaker

    try:
        detailed_indexers = await load_detailed_indexers(refresh=False, settings=current)
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else "Failed to load indexers"
        raise RuntimeError(_safe_error(detail, current)) from exc
    except Exception as exc:
        logger.error("MCP list_indexers failed (%s)", type(exc).__name__)
        raise RuntimeError("Failed to load configured indexers") from exc

    items = [
        IndexerStatusItem.model_validate(
            {
                **_sanitize_indexer_item(dict(indexer), current),
                **active_cb.get_status(indexer["id"]),
            }
        )
        for indexer in detailed_indexers
    ]
    return McpIndexerListOutput(indexers=items, total=len(items))


def _apply_mcp_inspect_caps(raw_meta: dict[str, Any], settings: Settings) -> McpInspectOutput:
    max_files = settings.MCP_INSPECT_MAX_FILES
    files = list(raw_meta.get("files", []))
    truncated = bool(raw_meta.get("truncated", False))
    if len(files) > max_files:
        files = files[:max_files]
        truncated = True

    suspicious = list(raw_meta.get("suspicious_files", []))[:max_files]
    comment = raw_meta.get("comment")
    safe_comment = _safe_error(comment, settings) if isinstance(comment, str) and comment else None

    return McpInspectOutput(
        source=raw_meta["source"],
        name=raw_meta.get("name"),
        total_size=int(raw_meta.get("total_size", 0)),
        total_files=int(raw_meta.get("total_files", 0)),
        truncated=truncated,
        files=[McpInspectFileItem.model_validate(entry) for entry in files],
        extensions=[McpInspectExtensionItem.model_validate(entry) for entry in raw_meta.get("extensions", [])],
        suspicious_files=suspicious,
        is_private=bool(raw_meta.get("is_private", False)),
        comment=safe_comment,
        creation_date=raw_meta.get("creation_date"),
        piece_length=raw_meta.get("piece_length"),
        piece_count=raw_meta.get("piece_count"),
        trackers=list(raw_meta.get("trackers", [])),
        info_hash=raw_meta.get("info_hash"),
    )


async def mcp_inspect_torrent(
    *,
    magnet_uri: str | None = None,
    inspect_token: str | None = None,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> McpInspectOutput:
    """
    Safely inspect a magnet: URI or an opaque inspect_token issued by search_torrents.
    Rejects raw HTTP(S) URLs, forged tokens, and expired tokens without making outbound HTTP requests.
    """
    current = settings or get_settings()
    has_magnet = bool(magnet_uri and magnet_uri.strip())
    has_token = bool(inspect_token and inspect_token.strip())

    if has_magnet == has_token:
        raise ValueError("Provide exactly one of 'magnet_uri' or 'inspect_token'")

    if has_magnet:
        assert magnet_uri is not None
        validated_magnet = sanitize_magnet_uri(magnet_uri)
        if validated_magnet is None:
            raise ValueError("Invalid magnet_uri: expected a valid magnet: URI")
        return _apply_mcp_inspect_caps(inspect_magnet_uri(validated_magnet), current)

    assert inspect_token is not None
    resolved_url = resolve_inspect_token(inspect_token)
    if resolved_url is None:
        raise ValueError("Invalid or expired inspect_token")

    try:
        validated_url = validate_jackett_torrent_url(resolved_url, current.JACKETT_API_URL)
    except TorrentUrlValidationError as exc:
        raise ValueError("Invalid or expired inspect_token") from exc

    try:
        raw_meta = await inspect_jackett_torrent(validated_url, settings=current, http_client=http_client)
    except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError) as exc:
        raise RuntimeError(_safe_error(str(exc), current)) from exc
    except Exception as exc:
        logger.error("MCP inspect_torrent failed (%s)", type(exc).__name__)
        raise RuntimeError("Failed to inspect torrent") from exc

    return _apply_mcp_inspect_caps(raw_meta, current)
