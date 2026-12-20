import base64
import hashlib
import math
import posixpath
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from app.services.bencode import find_bencoded_info_span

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


def _clamp_progress(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num):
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


def safe_non_negative_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


_safe_non_negative_int = safe_non_negative_int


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


def _safe_non_negative_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0:
        return None
    return round(num, 4)


def _safe_optional_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = _CONTROL_RE.sub("", value).strip()
    return cleaned or None


def _safe_positive_int(value: Any) -> int | None:
    parsed = _safe_non_negative_int(value)
    return parsed if parsed is not None and parsed > 0 else None


def _safe_positive_float(value: Any) -> float | None:
    parsed = _safe_non_negative_float(value)
    return parsed if parsed is not None and parsed > 0.0 else None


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
    added_on = _safe_non_negative_int(raw.get("added_on"))
    error_message = _safe_optional_str(raw.get("error_message")) or _safe_optional_str(raw.get("tracker_msg"))

    raw_seq = raw.get("seq_dl")
    sequential_download = raw_seq if isinstance(raw_seq, bool) else None
    raw_fl = raw.get("f_l_piece_prio")
    first_last_piece_prio = raw_fl if isinstance(raw_fl, bool) else None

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
        "ratio": _safe_non_negative_float(raw.get("ratio")),
        "seeding_time": _safe_non_negative_int(raw.get("seeding_time")),
        "num_seeds": _safe_non_negative_int(raw.get("num_seeds")),
        "num_leechs": _safe_non_negative_int(raw.get("num_leechs")),
        "added_on": added_on if added_on and added_on > 0 else None,
        "error_message": error_message,
        "sequential_download": sequential_download,
        "first_last_piece_prio": first_last_piece_prio,
        "ratio_limit": _safe_positive_float(raw.get("ratio_limit")),
        "seeding_time_limit": _safe_positive_int(raw.get("seeding_time_limit")),
        "download_limit": _safe_positive_int(raw.get("dl_limit")),
        "upload_limit": _safe_positive_int(raw.get("up_limit")),
    }


def _extract_transmission_limits(raw: dict[str, Any]) -> tuple[float | None, int | None, int | None, int | None]:
    ratio_limit = (
        _safe_positive_float(raw.get("seedRatioLimit")) if _safe_int(raw.get("seedRatioMode"), 0) == 1 else None
    )
    seeding_time_limit = (
        _safe_positive_int(raw.get("seedIdleLimit")) if _safe_int(raw.get("seedIdleMode"), 0) == 1 else None
    )
    raw_dl = _safe_positive_int(raw.get("downloadLimit")) if raw.get("downloadLimited") is True else None
    raw_ul = _safe_positive_int(raw.get("uploadLimit")) if raw.get("uploadLimited") is True else None
    download_limit = raw_dl * 1000 if raw_dl is not None else None
    upload_limit = raw_ul * 1000 if raw_ul is not None else None
    return ratio_limit, seeding_time_limit, download_limit, upload_limit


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
    added_on = _safe_non_negative_int(raw.get("addedDate"))
    ratio_limit, seeding_time_limit, download_limit, upload_limit = _extract_transmission_limits(raw)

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
        "ratio": _safe_non_negative_float(raw.get("uploadRatio")),
        "seeding_time": _safe_non_negative_int(raw.get("secondsSeeding")),
        "num_seeds": _safe_non_negative_int(raw.get("peersSendingToUs")),
        "num_leechs": _safe_non_negative_int(raw.get("peersGettingFromUs")),
        "added_on": added_on if added_on and added_on > 0 else None,
        "error_message": _safe_optional_str(raw.get("errorString")),
        "sequential_download": None,
        "first_last_piece_prio": None,
        "ratio_limit": ratio_limit,
        "seeding_time_limit": seeding_time_limit,
        "download_limit": download_limit,
        "upload_limit": upload_limit,
    }
