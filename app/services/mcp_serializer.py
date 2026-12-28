"""Public MCP result serializer and bounded opaque inspect-token store."""

import heapq
import secrets
import threading
import time
from collections import OrderedDict
from typing import Any

from app.config import Settings, get_settings
from app.services.http_client import sanitize_error_text
from app.services.mcp_url_policy import (
    is_internal_or_secret_url as is_internal_or_secret_url,
)
from app.services.mcp_url_policy import (
    sanitize_public_http_url as _sanitize_public_http_url,
)
from app.services.mcp_url_policy import (
    sanitize_public_magnet_uri as _sanitize_public_magnet_uri,
)
from app.services.torrent_proxy.validation import (
    TorrentUrlValidationError,
    validate_jackett_torrent_url,
)
from app.services.torznab import normalize_imdb_id
from app.services.utils import (
    MAX_DESCRIPTION_LENGTH,
    sanitize_http_url,
    sanitize_string_list,
    validate_infohash,
)

_TOKEN_PREFIX = "itok_"
_token_lock = threading.Lock()
# Bounded LRU + TTL store: opaque_token -> (validated_internal_dl_url, expires_at_monotonic)
_inspect_token_store: OrderedDict[str, tuple[str, float]] = OrderedDict()
_inspect_token_expiry_heap: list[tuple[float, str]] = []

_MCP_PASSTHROUGH_FIELDS: tuple[tuple[str, str], ...] = (
    ("Title", "Title"),
    ("Size", "Size"),
    ("Seeders", "Seeders"),
    ("InfoHash", "InfoHash"),
    ("IndexerId", "Tracker"),
    ("Year", "Year"),
    ("PublishDate", "PublishDate"),
    ("Category", "Category"),
    ("CategoryDesc", "CategoryDesc"),
    ("Grabs", "Grabs"),
    ("DownloadVolumeFactor", "DownloadVolumeFactor"),
    ("UploadVolumeFactor", "UploadVolumeFactor"),
    ("TMDb", "TMDb"),
    ("TVDBId", "TVDBId"),
    ("Files", "Files"),
    ("MinimumRatio", "MinimumRatio"),
    ("MinimumSeedTime", "MinimumSeedTime"),
    ("TrackerType", "TrackerType"),
)


def reset_inspect_token_store() -> None:
    """Clear all opaque inspect tokens from memory (for tests and shutdown)."""
    with _token_lock:
        _inspect_token_store.clear()
        _inspect_token_expiry_heap.clear()


def _prune_expired_tokens_locked(now: float, max_entries: int) -> None:
    if not _inspect_token_store:
        _inspect_token_expiry_heap.clear()
        return

    while _inspect_token_expiry_heap and _inspect_token_expiry_heap[0][0] <= now:
        _, tok = heapq.heappop(_inspect_token_expiry_heap)
        entry = _inspect_token_store.get(tok)
        if entry is not None and entry[1] <= now:
            _inspect_token_store.pop(tok, None)

    while len(_inspect_token_store) > max_entries:
        _inspect_token_store.popitem(last=False)

    if len(_inspect_token_expiry_heap) > max(max_entries * 2, 64):
        _inspect_token_expiry_heap[:] = [(exp, tok) for tok, (_, exp) in _inspect_token_store.items()]
        heapq.heapify(_inspect_token_expiry_heap)


def issue_inspect_token(
    raw_dl_url: str,
    *,
    settings: Settings | None = None,
    now: float | None = None,
) -> str | None:
    """
    Validate raw_dl_url as a Jackett /dl/ URL and store it under a short-lived opaque token.
    Returns the opaque token, or None if raw_dl_url is not a valid Jackett /dl/ URL.
    """
    current = settings or get_settings()
    try:
        validated_url = validate_jackett_torrent_url(raw_dl_url, current.JACKETT_API_URL)
    except TorrentUrlValidationError:
        return None

    current_time = time.monotonic() if now is None else now
    expires_at = current_time + current.MCP_INSPECT_TOKEN_TTL_SECONDS
    token = f"{_TOKEN_PREFIX}{secrets.token_urlsafe(24)}"

    with _token_lock:
        _inspect_token_store[token] = (validated_url, expires_at)
        _inspect_token_store.move_to_end(token)
        heapq.heappush(_inspect_token_expiry_heap, (expires_at, token))
        _prune_expired_tokens_locked(current_time, current.MCP_INSPECT_TOKEN_MAX_ENTRIES)

    return token


def resolve_inspect_token(
    token: str,
    *,
    now: float | None = None,
) -> str | None:
    """
    Resolve an opaque inspect_token to its stored internal Jackett /dl/ URL if present and unexpired.
    Returns None for unknown, forged, malformed, or expired tokens.
    """
    stripped = token.strip()
    if not stripped or not stripped.startswith(_TOKEN_PREFIX):
        return None

    current_time = time.monotonic() if now is None else now
    with _token_lock:
        entry = _inspect_token_store.get(stripped)
        if entry is None:
            return None
        url, expires_at = entry
        if current_time >= expires_at:
            _inspect_token_store.pop(stripped, None)
            return None
        _inspect_token_store.move_to_end(stripped)
        return url


def is_inspect_token_live(token: str, *, now: float | None = None) -> bool:
    """Return True if an opaque inspect_token is currently present in memory and unexpired."""
    stripped = token.strip()
    if not stripped or not stripped.startswith(_TOKEN_PREFIX):
        return False
    current_time = time.monotonic() if now is None else now
    with _token_lock:
        entry = _inspect_token_store.get(stripped)
        if entry is None:
            return False
        _, expires_at = entry
        if current_time >= expires_at:
            _inspect_token_store.pop(stripped, None)
            return False
        return True


def _extra_internal_urls(settings: Settings) -> tuple[str, ...]:
    return (settings.QBITTORRENT_URL, settings.TRANSMISSION_URL)


def _sanitize_public_description(raw_description: Any, settings: Settings) -> str | None:
    if not isinstance(raw_description, str):
        return None
    cleaned = sanitize_error_text(
        raw_description,
        api_key=settings.API_KEY,
        base_url=settings.JACKETT_API_URL.rstrip("/"),
        settings=settings,
    )
    if not cleaned:
        return None
    if len(cleaned) > MAX_DESCRIPTION_LENGTH:
        return cleaned[:MAX_DESCRIPTION_LENGTH]
    return cleaned


def extract_candidate_dl_url(raw_result: dict[str, Any]) -> str | None:
    """Extract a sanitized HTTP(S) candidate download URL from raw Jackett result fields."""
    for key in ("DownloadLink", "Link"):
        candidate = raw_result.get(key)
        if isinstance(candidate, str) and candidate.strip():
            sanitized = sanitize_http_url(candidate)
            if sanitized is not None:
                return sanitized
    return None


def _resolve_public_links(
    raw_result: dict[str, Any],
    jackett_api_url: str,
    extra_internal_urls: tuple[str, ...] = (),
) -> tuple[str | None, str | None]:
    """Return (public_magnet_uri, public_link) with zero internal URLs, API keys, or tracker passkeys."""
    sanitized_magnet = _sanitize_public_magnet_uri(raw_result.get("MagnetUri"))
    if sanitized_magnet is None:
        valid_hash = validate_infohash(raw_result.get("InfoHash"))
        if valid_hash is not None:
            sanitized_magnet = f"magnet:?xt=urn:btih:{valid_hash}"

    raw_link = raw_result.get("Link")
    if sanitized_magnet is not None:
        return sanitized_magnet, sanitized_magnet

    magnet_from_link = _sanitize_public_magnet_uri(raw_link)
    if magnet_from_link is not None:
        return magnet_from_link, magnet_from_link

    safe_http_link = _sanitize_public_http_url(raw_link, jackett_api_url, extra_internal_urls=extra_internal_urls)
    return None, safe_http_link


def _assign_public_optional_fields(
    serialized: dict[str, Any],
    raw_result: dict[str, Any],
    settings: Settings,
    now: float | None,
    *,
    include_inspect_token: bool = True,
) -> None:
    jackett_api_url = settings.JACKETT_API_URL
    extra_urls = _extra_internal_urls(settings)
    optional_values: tuple[tuple[str, Any], ...] = (
        ("Details", _sanitize_public_http_url(raw_result.get("Details"), jackett_api_url, extra_urls)),
        ("Poster", _sanitize_public_http_url(raw_result.get("Poster"), jackett_api_url, extra_urls)),
        ("Comments", _sanitize_public_http_url(raw_result.get("Comments"), jackett_api_url, extra_urls)),
        ("Genres", sanitize_string_list(raw_result.get("Genres"))),
        ("Tags", sanitize_string_list(raw_result.get("Tags"))),
        ("Imdb", normalize_imdb_id(raw_result.get("Imdb")) if raw_result.get("Imdb") is not None else None),
        ("Description", _sanitize_public_description(raw_result.get("Description"), settings)),
    )
    for key, value in optional_values:
        if value is not None:
            serialized[key] = value

    if include_inspect_token:
        dl_url = extract_candidate_dl_url(raw_result)
        if dl_url is not None:
            token = issue_inspect_token(dl_url, settings=settings, now=now)
            if token is not None:
                serialized["inspect_token"] = token


def serialize_mcp_result(
    raw_result: dict[str, Any],
    *,
    indexer_id: str,
    settings: Settings | None = None,
    now: float | None = None,
    include_inspect_token: bool = True,
) -> dict[str, Any]:
    """
    Serialize a raw Jackett result into a public, secret-free MCP result dict.
    Never emits DownloadLink, strips internal JACKETT_API_URL or secret query URLs,
    scrubs tracker/external-source params from magnet URIs, preserves safe external metadata,
    and optionally attaches a short-lived opaque inspect_token when a valid Jackett /dl/ URL is present.
    """
    current = settings or get_settings()

    serialized: dict[str, Any] = {
        out_key: raw_result[src_key]
        for out_key, src_key in _MCP_PASSTHROUGH_FIELDS
        if raw_result.get(src_key) is not None
    }
    serialized["IndexerId"] = indexer_id

    leechers = raw_result.get("Leechers")
    if leechers is None:
        leechers = raw_result.get("Peers")
    if leechers is not None:
        serialized["Leechers"] = leechers

    public_magnet, public_link = _resolve_public_links(
        raw_result,
        current.JACKETT_API_URL,
        extra_internal_urls=_extra_internal_urls(current),
    )
    if public_magnet is not None:
        serialized["MagnetUri"] = public_magnet
    if public_link is not None:
        serialized["Link"] = public_link

    _assign_public_optional_fields(
        serialized,
        raw_result,
        current,
        now,
        include_inspect_token=include_inspect_token,
    )
    return serialized
