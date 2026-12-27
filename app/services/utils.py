import json
import logging
import re
from collections.abc import Callable
from typing import Any

from app.services.torznab import normalize_imdb_id

logger = logging.getLogger(__name__)

FramedSearchResult = tuple[str | None, bytes]

MAX_DESCRIPTION_LENGTH = 1024
MAX_METADATA_LIST_ITEMS = 32
MAX_METADATA_ITEM_LENGTH = 100

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_INFOHASH_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[A-Za-z2-7]{32}|[0-9a-fA-F]{64})$")
_HTTP_URL_RE = re.compile(r"^https?://[^\s/?#]+", re.IGNORECASE)
_MAGNET_URI_RE = re.compile(r"^magnet:(?:\?[^#]+|[^?#][^#]*)", re.IGNORECASE)


def sanitize_http_url(value: Any) -> str | None:
    """
    Validate that value is an http or https URL with a non-empty netloc and no ASCII control chars.
    Returns the stripped URL string or None if invalid.
    """
    if not isinstance(value, str) or _CONTROL_CHARS_RE.search(value):
        return None
    candidate = value.strip()
    if not candidate or _HTTP_URL_RE.match(candidate) is None:
        return None
    return candidate


def sanitize_magnet_uri(value: Any) -> str | None:
    """
    Validate that value is a magnet: URI with no ASCII control chars.
    Returns the stripped URI string or None if invalid.
    """
    if not isinstance(value, str) or _CONTROL_CHARS_RE.search(value):
        return None
    candidate = value.strip()
    if not candidate or _MAGNET_URI_RE.match(candidate) is None:
        return None
    return candidate


def validate_infohash(value: Any) -> str | None:
    """
    Validate BitTorrent InfoHash syntax (40-char hex SHA-1, 32-char base32 SHA-1, or 64-char hex SHA-256).
    Returns normalized lowercase hash or None if invalid.
    """
    if not isinstance(value, str) or _CONTROL_CHARS_RE.search(value):
        return None
    candidate = value.strip()
    if not candidate or not _INFOHASH_RE.fullmatch(candidate):
        return None
    return candidate.lower()


def _sanitize_description(value: Any) -> str | None:
    """Trim description whitespace, drop blank/non-string values, and cap length at MAX_DESCRIPTION_LENGTH."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if len(stripped) > MAX_DESCRIPTION_LENGTH:
        return stripped[:MAX_DESCRIPTION_LENGTH]
    return stripped


def sanitize_string_list(
    value: Any,
    *,
    max_items: int = MAX_METADATA_LIST_ITEMS,
    max_length: int = MAX_METADATA_ITEM_LENGTH,
) -> list[str] | None:
    """
    Sanitize a list of metadata strings (e.g. Genres, Tags): ignore non-strings, drop blank or
    ASCII control-character entries, trim whitespace, deduplicate case-insensitively, and cap
    item count and per-item length. Returns None when empty or not a list.
    """
    if not isinstance(value, list):
        return None
    sanitized: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or _CONTROL_CHARS_RE.search(item):
            continue
        cleaned = item.strip()
        if not cleaned:
            continue
        if len(cleaned) > max_length:
            cleaned = cleaned[:max_length].strip()
            if not cleaned:
                continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        sanitized.append(cleaned)
        if len(sanitized) >= max_items:
            break
    return sanitized or None


_sanitize_string_list = sanitize_string_list


def _resolve_magnet_link(
    raw_link: Any,
    sanitized_magnet: str | None,
    sanitized_http_link: str | None,
    infohash: Any,
) -> str | None:
    """
    Resolve primary Link preserving fallback order:
    valid MagnetUri -> valid InfoHash (when raw Link is not None) -> valid HTTP Link -> magnet Link.
    """
    if sanitized_magnet is not None:
        return sanitized_magnet

    valid_hash = validate_infohash(infohash)
    if raw_link is not None and valid_hash is not None:
        return f"magnet:?xt=urn:btih:{valid_hash}"

    if sanitized_http_link is not None:
        return sanitized_http_link

    return sanitize_magnet_uri(raw_link)


def create_magnet_link(result: dict[str, Any]) -> str | None:
    """
    Creates a validated magnet or download link from a result dictionary.
    Preserves fallback order: valid MagnetUri -> valid InfoHash (when Link is present) -> valid Link.
    """
    raw_link = result.get("Link")
    sanitized_magnet = sanitize_magnet_uri(result.get("MagnetUri"))
    if sanitized_magnet is not None:
        return sanitized_magnet
    return _resolve_magnet_link(
        raw_link,
        None,
        sanitize_http_url(raw_link),
        result.get("InfoHash"),
    )


_PASSTHROUGH_RESULT_FIELDS: tuple[tuple[str, str], ...] = (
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


def _is_magnet_scheme(value: Any) -> bool:
    return isinstance(value, str) and value.lstrip()[:7].lower() == "magnet:"


_OPTIONAL_FIELD_SANITIZERS: tuple[tuple[str, Callable[[Any], Any]], ...] = (
    ("Details", sanitize_http_url),
    ("Poster", sanitize_http_url),
    ("Comments", sanitize_http_url),
    ("Genres", _sanitize_string_list),
    ("Tags", _sanitize_string_list),
    ("Imdb", normalize_imdb_id),
    ("Description", _sanitize_description),
)


def _assign_sanitized_optional_fields(trimmed: dict[str, Any], result: dict[str, Any]) -> None:
    for key, sanitizer in _OPTIONAL_FIELD_SANITIZERS:
        raw_value = result.get(key)
        if raw_value is not None:
            sanitized_value = sanitizer(raw_value)
            if sanitized_value is not None:
                trimmed[key] = sanitized_value


def trimmed_result(result: dict[str, Any]) -> dict[str, Any]:
    """
    Trims and formats a result dictionary for API response.
    Emits PascalCase keys aligned with jackett-search-ui, omitting keys whose value is None
    while preserving valid falsy values (0, 0.0, []).
    """
    trimmed: dict[str, Any] = {}
    for out_key, src_key in _PASSTHROUGH_RESULT_FIELDS:
        value = result.get(src_key)
        if value is not None:
            trimmed[out_key] = value

    leechers = result.get("Leechers")
    if leechers is None:
        leechers = result.get("Peers")
    if leechers is not None:
        trimmed["Leechers"] = leechers

    raw_magnet = result.get("MagnetUri")
    sanitized_magnet = sanitize_magnet_uri(raw_magnet) if raw_magnet is not None else None
    raw_link = result.get("Link")
    sanitized_http_link = None if raw_link is None or _is_magnet_scheme(raw_link) else sanitize_http_url(raw_link)
    primary_link = _resolve_magnet_link(
        raw_link,
        sanitized_magnet,
        sanitized_http_link,
        result.get("InfoHash"),
    )
    if primary_link is not None:
        trimmed["Link"] = primary_link
    if sanitized_magnet is not None:
        trimmed["MagnetUri"] = sanitized_magnet
    if sanitized_http_link is not None:
        trimmed["DownloadLink"] = sanitized_http_link

    _assign_sanitized_optional_fields(trimmed, result)
    return trimmed


def format_sse_result_bytes(result_data: dict[str, Any]) -> bytes:
    """
    Frame a compact JSON result payload directly as UTF-8 SSE bytes without line-splitting.
    Compact json.dumps output contains zero raw CR or LF bytes, preserving SSE frame safety.
    """
    encoded = json.dumps(result_data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return b"data: " + encoded + b"\n\n"


def normalize_result_infohash(result: dict[str, Any]) -> str | None:
    """Return the normalized lowercase InfoHash for deduplication, or None if absent/blank."""
    infohash = result.get("InfoHash")
    if isinstance(infohash, str):
        normalized = infohash.strip().lower()
        if normalized:
            return normalized
    return None


def frame_search_results(raw_results: list[Any], indexer_id: str) -> list[FramedSearchResult]:
    """
    Validate, trim, and frame raw parsed search results into (normalized_infohash, sse_bytes) tuples.
    Isolates and logs malformed entries per item so valid sibling results are preserved.
    """
    framed: list[FramedSearchResult] = []
    for raw_data in raw_results:
        try:
            if not isinstance(raw_data, dict):
                raise TypeError(f"Expected dict result item, got {type(raw_data).__name__}")
            normalized_infohash = normalize_result_infohash(raw_data)
            result_data = trimmed_result(raw_data)
            result_data["IndexerId"] = indexer_id
            framed.append((normalized_infohash, format_sse_result_bytes(result_data)))
        except Exception as item_err:  # noqa: BLE001
            logger.warning("Skipping malformed result from indexer %r (%s)", indexer_id, type(item_err).__name__)
    return framed


class ResultDeduplicator:
    """
    Helper class to deduplicate search results based on InfoHash (case-insensitive).
    """

    def __init__(self) -> None:
        self.seen_infohashes: set[str] = set()

    def is_duplicate_infohash(self, normalized_infohash: str | None) -> bool:
        """
        Check if a pre-normalized lowercase InfoHash is a duplicate.
        Returns True if duplicate, False if unique or absent.
        """
        if not normalized_infohash:
            return False
        if normalized_infohash in self.seen_infohashes:
            return True
        self.seen_infohashes.add(normalized_infohash)
        return False

    def is_duplicate(self, result: dict[str, Any]) -> bool:
        """
        Check if a result is a duplicate based on InfoHash.
        Returns True if duplicate, False if unique.
        """
        return self.is_duplicate_infohash(normalize_result_infohash(result))

    def reset(self) -> None:
        """Reset the deduplicator for a new search."""
        self.seen_infohashes = set()
