"""Public URL classification and strict magnet URI allowlist helpers for MCP responses."""

import ipaddress
import re
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

from app.services.torrent_proxy.validation import TorrentUrlValidationError, extract_origin
from app.services.utils import sanitize_http_url, sanitize_magnet_uri

_SECRET_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "passkey",
        "authkey",
        "torrent_pass",
        "rsskey",
        "token",
        "auth",
        "key",
        "secret",
        "apikey",
        "jackett_apikey",
    }
)
_MAGNET_ALLOWED_PARAMS: frozenset[str] = frozenset({"xt", "dn", "xl"})
_NON_PUBLIC_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".lan",
    ".home.arpa",
)
_SECRET_PATH_SEGMENTS: frozenset[str] = frozenset(
    {
        "passkey",
        "authkey",
        "torrent_pass",
        "rsskey",
        "apikey",
        "jackett_apikey",
        "secret",
    }
)
_HEX_PASSKEY_SEGMENT_RE = re.compile(r"^[0-9a-fA-F]{32,}$")


def _has_secret_query_param(url: str) -> bool:
    parsed = urlsplit(url)
    if not parsed.query:
        return False
    return any(key.lower() in _SECRET_QUERY_PARAMS for key, _ in parse_qsl(parsed.query, keep_blank_values=True))


def _is_non_public_host(hostname: str) -> bool:
    """Return True if hostname is a non-global IP literal, localhost, internal suffix, or dotless hostname."""
    normalized = hostname.strip().lower().rstrip(".")
    if not normalized:
        return True
    candidate_ip = normalized[1:-1] if normalized.startswith("[") and normalized.endswith("]") else normalized
    try:
        addr = ipaddress.ip_address(candidate_ip)
    except ValueError:
        if normalized == "localhost" or normalized.endswith(_NON_PUBLIC_HOST_SUFFIXES):
            return True
        return "." not in normalized
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return not addr.ipv4_mapped.is_global
    return not addr.is_global


def _has_secret_path_segment(url: str) -> bool:
    """Return True if any unquoted URL path segment looks like a bare 32+ hex passkey or secret keyword."""
    decoded_path = unquote(urlsplit(url).path)
    for segment in decoded_path.split("/"):
        if not segment:
            continue
        if _HEX_PASSKEY_SEGMENT_RE.match(segment):
            return True
        lower_segment = segment.lower()
        if lower_segment in _SECRET_PATH_SEGMENTS:
            return True
        if "=" in lower_segment and lower_segment.split("=", 1)[0] in _SECRET_QUERY_PARAMS:
            return True
    return False


def _matches_any_internal_origin(
    candidate_origin: tuple[str, str, int],
    internal_urls: tuple[str, ...],
) -> bool:
    for raw_internal in internal_urls:
        stripped = raw_internal.strip()
        if not stripped:
            continue
        try:
            expected_origin = extract_origin(stripped)
        except TorrentUrlValidationError:
            continue
        if candidate_origin == expected_origin:
            return True
    return False


def is_internal_or_secret_url(
    url: str,
    jackett_api_url: str,
    extra_internal_urls: tuple[str, ...] = (),
) -> bool:
    """
    Return True if url contains secret query params or path segments, fails origin validation
    (e.g. embedded credentials or invalid ports), targets a non-public host, or matches
    JACKETT_API_URL or any configured extra internal service origin.
    """
    if _has_secret_query_param(url) or _has_secret_path_segment(url):
        return True

    try:
        candidate_origin = extract_origin(url)
    except TorrentUrlValidationError:
        return True

    if _is_non_public_host(candidate_origin[1]):
        return True

    return _matches_any_internal_origin(candidate_origin, (jackett_api_url, *extra_internal_urls))


def sanitize_public_http_url(
    raw_url: Any,
    jackett_api_url: str,
    extra_internal_urls: tuple[str, ...] = (),
) -> str | None:
    sanitized = sanitize_http_url(raw_url)
    if sanitized is None:
        return None
    if is_internal_or_secret_url(sanitized, jackett_api_url, extra_internal_urls=extra_internal_urls):
        return None
    return sanitized


def sanitize_public_magnet_uri(raw_magnet: Any) -> str | None:
    """Keep only allowlisted magnet params (xt, dn, xl) and require a non-empty xt value."""
    sanitized = sanitize_magnet_uri(raw_magnet)
    if sanitized is None:
        return None
    parsed = urlsplit(sanitized)
    filtered_params = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() in _MAGNET_ALLOWED_PARAMS
    ]
    if not any(key.lower() == "xt" and value.strip() for key, value in filtered_params):
        return None
    encoded_query = urlencode(filtered_params, safe=":")
    return f"magnet:?{encoded_query}"
