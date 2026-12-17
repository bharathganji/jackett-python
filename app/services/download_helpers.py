import base64
import hashlib
import posixpath
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_B32_RE = re.compile(r"^[A-Za-z2-7]{32}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

_QB_STATE_MAP: dict[str, str] = {
    "pauseddl": "paused",
    "pausedup": "paused",
    "stoppeddl": "paused",
    "stoppedup": "paused",
    "downloading": "downloading",
    "forceddl": "downloading",
    "metadl": "downloading",
    "forcedmetadl": "downloading",
    "allocating": "downloading",
    "stalleddl": "stalled",
    "uploading": "seeding",
    "forcedup": "seeding",
    "stalledup": "seeding",
    "checkingdl": "checking",
    "checkingup": "checking",
    "checkingresumedata": "checking",
    "moving": "checking",
    "queueddl": "queued",
    "queuedup": "queued",
    "error": "error",
    "missingfiles": "error",
}

_TR_STATUS_MAP: dict[int, tuple[str, str]] = {
    0: ("paused", "stopped"),
    1: ("checking", "check_wait"),
    2: ("checking", "checking"),
    3: ("queued", "download_wait"),
    4: ("downloading", "downloading"),
    5: ("queued", "seed_wait"),
    6: ("seeding", "seeding"),
}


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


def _bencode_skip(data: bytes, idx: int, depth: int = 0) -> int:
    """Advance past a single bencoded value starting at idx, returning the next index."""
    if depth > 64 or idx >= len(data):
        raise ValueError("Invalid bencode")
    token = data[idx : idx + 1]
    if token == b"i":
        end = data.index(b"e", idx + 1)
        return end + 1
    if token == b"l":
        pos = idx + 1
        while pos < len(data) and data[pos : pos + 1] != b"e":
            pos = _bencode_skip(data, pos, depth + 1)
        if pos >= len(data):
            raise ValueError("Unterminated bencode list")
        return pos + 1
    if token == b"d":
        pos = idx + 1
        while pos < len(data) and data[pos : pos + 1] != b"e":
            pos = _bencode_skip(data, pos, depth + 1)
            pos = _bencode_skip(data, pos, depth + 1)
        if pos >= len(data):
            raise ValueError("Unterminated bencode dict")
        return pos + 1
    colon = data.index(b":", idx)
    length = int(data[idx:colon])
    if length < 0 or colon + 1 + length > len(data):
        raise ValueError("Invalid bencode string length")
    return colon + 1 + length


def extract_torrent_bytes_infohash(payload: bytes) -> str | None:
    """Compute lowercase BitTorrent v1 SHA-1 info_hash from raw bencoded .torrent bytes."""
    if not payload or not payload.startswith(b"d"):
        return None
    try:
        pos = 1
        while pos < len(payload) and payload[pos : pos + 1] != b"e":
            colon = payload.index(b":", pos)
            key_len = int(payload[pos:colon])
            key_start = colon + 1
            key_end = key_start + key_len
            key = payload[key_start:key_end]
            val_start = key_end
            val_end = _bencode_skip(payload, val_start)
            if key == b"info":
                return hashlib.sha1(payload[val_start:val_end], usedforsecurity=False).hexdigest().lower()
            pos = val_end
    except (ValueError, IndexError):
        return None
    return None


def _clamp_progress(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if num < 0.0:
        return 0.0
    if num > 1.0:
        return 1.0
    return round(num, 6)


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize_qb_torrent(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a qBittorrent /api/v2/torrents/info entry into the API response shape."""
    info_hash = str(raw.get("hash") or "").strip().lower()
    if not info_hash:
        return None

    raw_state = str(raw.get("state") or "").strip()
    normalized_state = _QB_STATE_MAP.get(raw_state.lower(), "unknown")

    raw_eta = raw.get("eta")
    eta = _safe_int(raw_eta, -1)
    normalized_eta = eta if 0 <= eta < 8640000 else None

    raw_cat = raw.get("category")
    category = raw_cat.strip() if isinstance(raw_cat, str) and raw_cat.strip() else None

    raw_tags = raw.get("tags")
    tags = [t.strip() for t in raw_tags.split(",") if t.strip()] if isinstance(raw_tags, str) else []

    raw_save = raw.get("save_path")
    save_path = raw_save.strip() if isinstance(raw_save, str) and raw_save.strip() else None

    size = _safe_int(raw.get("size")) or _safe_int(raw.get("total_size"))

    return {
        "info_hash": info_hash,
        "name": str(raw.get("name") or ""),
        "state": normalized_state,
        "raw_state": raw_state or None,
        "progress": _clamp_progress(raw.get("progress", 0.0)),
        "size": max(0, size),
        "download_speed": max(0, _safe_int(raw.get("dlspeed"))),
        "upload_speed": max(0, _safe_int(raw.get("upspeed"))),
        "eta": normalized_eta,
        "category": category,
        "tags": tags,
        "save_path": save_path,
    }


def normalize_transmission_torrent(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a Transmission torrent-get entry into the API response shape."""
    info_hash = str(raw.get("hashString") or "").strip().lower()
    if not info_hash:
        return None

    status_code = _safe_int(raw.get("status"), -1)
    normalized_state, raw_state = _TR_STATUS_MAP.get(status_code, ("unknown", str(status_code)))
    if _safe_int(raw.get("error"), 0) != 0:
        normalized_state = "error"

    eta = _safe_int(raw.get("eta"), -1)
    normalized_eta = eta if eta >= 0 else None

    raw_labels = raw.get("labels")
    tags = (
        [str(lbl).strip() for lbl in raw_labels if isinstance(lbl, str) and lbl.strip()]
        if isinstance(raw_labels, list)
        else []
    )

    raw_dir = raw.get("downloadDir")
    save_path = raw_dir.strip() if isinstance(raw_dir, str) and raw_dir.strip() else None

    return {
        "info_hash": info_hash,
        "name": str(raw.get("name") or ""),
        "state": normalized_state,
        "raw_state": raw_state,
        "progress": _clamp_progress(raw.get("percentDone", 0.0)),
        "size": max(0, _safe_int(raw.get("totalSize"))),
        "download_speed": max(0, _safe_int(raw.get("rateDownload"))),
        "upload_speed": max(0, _safe_int(raw.get("rateUpload"))),
        "eta": normalized_eta,
        "category": None,
        "tags": tags,
        "save_path": save_path,
    }
