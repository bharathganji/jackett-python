"""Public URL classification and strict magnet URI allowlist helpers for MCP responses."""

import ipaddress
import re
import socket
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
_ALLOWED_TRACKER_SCHEMES: frozenset[str] = frozenset({"http", "https", "udp", "ws", "wss"})
_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")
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


def _query_part_has_secret(raw_part: str) -> bool:
    if not raw_part:
        return False
    candidates = [raw_part]
    if "?" in raw_part:
        candidates.append(raw_part.split("?", 1)[1])
    for part in candidates:
        if any(key.lower() in _SECRET_QUERY_PARAMS for key, _ in parse_qsl(part, keep_blank_values=True)):
            return True
    return False


def _has_secret_query_param(url: str) -> bool:
    parsed = urlsplit(url)
    return _query_part_has_secret(parsed.query) or _query_part_has_secret(parsed.fragment)


def _parse_ip_literal(candidate: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(candidate)
    except OSError:
        return None
    return ipaddress.IPv4Address(packed)


def _is_non_public_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return not addr.ipv4_mapped.is_global
        if addr.sixtofour is not None and not addr.sixtofour.is_global:
            return True
        if addr in _NAT64_WELL_KNOWN_PREFIX:
            embedded_v4 = ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
            return not embedded_v4.is_global
    return not addr.is_global


def _is_non_public_host(hostname: str) -> bool:
    """Return True if hostname is a non-global IP literal, localhost, internal suffix, or dotless hostname."""
    normalized = hostname.strip().lower().rstrip(".")
    if not normalized:
        return True
    candidate_ip = normalized[1:-1] if normalized.startswith("[") and normalized.endswith("]") else normalized
    addr = _parse_ip_literal(candidate_ip)
    if addr is None:
        if normalized == "localhost" or normalized.endswith(_NON_PUBLIC_HOST_SUFFIXES):
            return True
        return "." not in normalized
    return _is_non_public_ip(addr)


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


def _extract_internal_hosts(internal_urls: tuple[str, ...]) -> frozenset[str]:
    hosts: set[str] = set()
    for raw_internal in internal_urls:
        stripped = raw_internal.strip()
        if not stripped:
            continue
        try:
            _, host, _ = extract_origin(stripped)
        except TorrentUrlValidationError:
            continue
        hosts.add(host)
    return frozenset(hosts)


def is_public_tracker_url(
    url: str,
    jackett_api_url: str = "",
    extra_internal_urls: tuple[str, ...] = (),
) -> bool:
    """
    Return True if url is a public tracker URL using http/https/udp/ws/wss with no embedded
    credentials, no secret query/fragment/path tokens, a global/public host, and not matching
    any configured internal service host.
    """
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        return False
    stripped = url.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        return False
    if _has_secret_query_param(stripped) or _has_secret_path_segment(stripped):
        return False
    try:
        parsed = urlsplit(stripped)
        _ = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() not in _ALLOWED_TRACKER_SCHEMES:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    hostname = (parsed.hostname or "").lower()
    if not hostname or _is_non_public_host(hostname):
        return False
    internal_hosts = _extract_internal_hosts((jackett_api_url, *extra_internal_urls))
    return hostname not in internal_hosts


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
