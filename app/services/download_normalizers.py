import math
import re
from typing import Any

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


def safe_optional_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = _CONTROL_RE.sub("", value).strip()
    return cleaned or None


def safe_positive_int(value: Any) -> int | None:
    parsed = safe_non_negative_int(value)
    return parsed if parsed is not None and parsed > 0 else None


def safe_positive_float(value: Any) -> float | None:
    parsed = _safe_non_negative_float(value)
    return parsed if parsed is not None and parsed > 0.0 else None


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
    added_on = safe_non_negative_int(raw.get("added_on"))
    error_message = safe_optional_str(raw.get("error_message")) or safe_optional_str(raw.get("tracker_msg"))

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
        "seeding_time": safe_non_negative_int(raw.get("seeding_time")),
        "num_seeds": safe_non_negative_int(raw.get("num_seeds")),
        "num_leechs": safe_non_negative_int(raw.get("num_leechs")),
        "added_on": added_on if added_on and added_on > 0 else None,
        "error_message": error_message,
        "sequential_download": sequential_download,
        "first_last_piece_prio": first_last_piece_prio,
        "ratio_limit": safe_positive_float(raw.get("ratio_limit")),
        "seeding_time_limit": safe_positive_int(raw.get("seeding_time_limit")),
        "download_limit": safe_positive_int(raw.get("dl_limit")),
        "upload_limit": safe_positive_int(raw.get("up_limit")),
    }


def _extract_transmission_limits(raw: dict[str, Any]) -> tuple[float | None, int | None, int | None, int | None]:
    ratio_limit = (
        safe_positive_float(raw.get("seedRatioLimit")) if _safe_int(raw.get("seedRatioMode"), 0) == 1 else None
    )
    seeding_time_limit = (
        safe_positive_int(raw.get("seedIdleLimit")) if _safe_int(raw.get("seedIdleMode"), 0) == 1 else None
    )
    raw_dl = safe_positive_int(raw.get("downloadLimit")) if raw.get("downloadLimited") is True else None
    raw_ul = safe_positive_int(raw.get("uploadLimit")) if raw.get("uploadLimited") is True else None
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
    added_on = safe_non_negative_int(raw.get("addedDate"))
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
        "seeding_time": safe_non_negative_int(raw.get("secondsSeeding")),
        "num_seeds": safe_non_negative_int(raw.get("peersSendingToUs")),
        "num_leechs": safe_non_negative_int(raw.get("peersGettingFromUs")),
        "added_on": added_on if added_on and added_on > 0 else None,
        "error_message": safe_optional_str(raw.get("errorString")),
        "sequential_download": None,
        "first_last_piece_prio": None,
        "ratio_limit": ratio_limit,
        "seeding_time_limit": seeding_time_limit,
        "download_limit": download_limit,
        "upload_limit": upload_limit,
    }


__all__ = [
    "normalize_qb_torrent",
    "normalize_transmission_torrent",
    "safe_non_negative_int",
    "safe_optional_str",
    "safe_positive_float",
    "safe_positive_int",
]
