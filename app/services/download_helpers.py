import base64
import hashlib
import posixpath
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from app.services.bencode import find_bencoded_info_span
from app.services.download_normalizers import (
    normalize_qb_torrent,
    normalize_transmission_torrent,
    safe_non_negative_int,
    safe_optional_str,
    safe_positive_float,
    safe_positive_int,
)

_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_B32_RE = re.compile(r"^[A-Za-z2-7]{32}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def parse_allowed_save_paths(raw_paths: str) -> tuple[str, ...]:
    """Parse comma-separated absolute POSIX directory prefixes from DOWNLOAD_ALLOWED_SAVE_PATHS."""
    result: list[str] = []
    seen: set[str] = set()
    for token in raw_paths.split(","):
        stripped = token.strip()
        if not stripped or _CONTROL_RE.search(stripped) or "\\" in stripped:
            continue
        if not stripped.startswith("/") or ".." in stripped.split("/"):
            continue
        normalized = posixpath.normpath(stripped)
        if normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return tuple(result)


def validate_save_path(raw_save_path: str | None, raw_allowed: str) -> str | None:
    """
    Strictly validate an optional custom save_path against DOWNLOAD_ALLOWED_SAVE_PATHS.
    Rejects null bytes, control chars, backslashes, relative paths, `..` traversal segments,
    unconfigured allowlists, and paths outside the allowlist with ValueError.
    """
    if raw_save_path is None:
        return None
    if _CONTROL_RE.search(raw_save_path) or "\\" in raw_save_path:
        raise ValueError("Invalid save_path: contains forbidden characters")

    stripped = raw_save_path.strip()
    if not stripped:
        return None

    if not stripped.startswith("/"):
        raise ValueError("Invalid save_path: must be an absolute path")

    if ".." in stripped.split("/"):
        raise ValueError("Invalid save_path: parent directory traversal is not allowed")

    allowed_paths = parse_allowed_save_paths(raw_allowed)
    if not allowed_paths:
        raise ValueError("Custom save_path is not enabled on this server")

    normalized = posixpath.normpath(stripped)
    for allowed in allowed_paths:
        if allowed == "/" or normalized == allowed or normalized.startswith(allowed + "/"):
            return normalized

    raise ValueError("Invalid save_path: path is outside DOWNLOAD_ALLOWED_SAVE_PATHS")


def extract_magnet_infohash(magnet_uri: str | None) -> str | None:
    """Extract lowercase 40-char hex SHA-1 info_hash from a magnet: URI if present."""
    if not magnet_uri:
        return None
    try:
        query = parse_qs(urlparse(magnet_uri).query)
    except ValueError:
        return None
    for xt in query.get("xt", []):
        lower_xt = xt.strip()
        if not lower_xt.lower().startswith("urn:btih:"):
            continue
        raw_hash = lower_xt[len("urn:btih:") :].strip()
        if _HEX40_RE.fullmatch(raw_hash):
            return raw_hash.lower()
        if _B32_RE.fullmatch(raw_hash):
            try:
                return base64.b32decode(raw_hash.upper()).hex().lower()
            except ValueError:
                return None
    return None


def extract_torrent_bytes_infohash(
    payload: bytes,
    info_span: tuple[int, int] | None = None,
) -> str | None:
    """Compute lowercase BitTorrent v1 SHA-1 info_hash from raw bencoded .torrent bytes."""
    if info_span is None:
        try:
            span = find_bencoded_info_span(payload)
        except ValueError:
            return None
        if span is None:
            return None
    else:
        span = info_span
        if span[0] < 0 or span[1] < span[0] or span[1] > len(payload):
            return None
    start, end = span
    return hashlib.sha1(memoryview(payload)[start:end], usedforsecurity=False).hexdigest().lower()


def build_download_telemetry(
    free_space_bytes: int | None,
    download_speed: int | None,
    upload_speed: int | None,
    alt_speed_enabled: bool | None,
) -> dict[str, Any]:
    """Build a sparse telemetry dict omitting None values for DownloadTorrentsResponse."""
    candidates: dict[str, Any] = {
        "free_space_bytes": free_space_bytes,
        "download_speed": download_speed,
        "upload_speed": upload_speed,
        "alt_speed_enabled": alt_speed_enabled,
    }
    return {key: val for key, val in candidates.items() if val is not None}


def sanitize_tracker_url(raw_url: Any) -> str:
    """Sanitize a tracker announce URL to scheme://host[:port], stripping passkeys, paths, and query strings."""
    if not isinstance(raw_url, str):
        return ""
    cleaned = _CONTROL_RE.sub("", raw_url).strip()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        return cleaned
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return ""
    scheme = (parsed.scheme or "").lower()
    hostname = parsed.hostname
    if not scheme or not hostname:
        return ""
    host = f"[{hostname}]" if ":" in hostname else hostname
    try:
        port = parsed.port
    except ValueError:
        port = None
    return f"{scheme}://{host}:{port}" if port is not None else f"{scheme}://{host}"


__all__ = [
    "build_download_telemetry",
    "extract_magnet_infohash",
    "extract_torrent_bytes_infohash",
    "normalize_qb_torrent",
    "normalize_transmission_torrent",
    "parse_allowed_save_paths",
    "safe_non_negative_int",
    "safe_optional_str",
    "safe_positive_float",
    "safe_positive_int",
    "sanitize_tracker_url",
    "validate_save_path",
]
