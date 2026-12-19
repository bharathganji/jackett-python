import re
from typing import Any

from app.services.torznab import normalize_imdb_id

MAX_DESCRIPTION_LENGTH = 1024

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


def sanitize_download_url(value: Any) -> str | None:
    """Validate that value is an allowed http, https, or magnet download URL."""
    return sanitize_http_url(value) or sanitize_magnet_uri(value)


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


def _assign_sanitized_optional_fields(trimmed: dict[str, Any], result: dict[str, Any]) -> None:
    raw_details = result.get("Details")
    if raw_details is not None:
        sanitized_details = sanitize_http_url(raw_details)
        if sanitized_details is not None:
            trimmed["Details"] = sanitized_details

    raw_imdb = result.get("Imdb")
    if raw_imdb is not None:
        normalized_imdb = normalize_imdb_id(raw_imdb)
        if normalized_imdb is not None:
            trimmed["Imdb"] = normalized_imdb

    raw_poster = result.get("Poster")
    if raw_poster is not None:
        sanitized_poster = sanitize_http_url(raw_poster)
        if sanitized_poster is not None:
            trimmed["Poster"] = sanitized_poster

    raw_description = result.get("Description")
    if raw_description is not None:
        sanitized_description = _sanitize_description(raw_description)
        if sanitized_description is not None:
            trimmed["Description"] = sanitized_description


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


class ResultDeduplicator:
    """
    Helper class to deduplicate search results based on InfoHash (case-insensitive).
    """

    def __init__(self) -> None:
        self.seen_infohashes: set[str] = set()

    def is_duplicate(self, result: dict[str, Any]) -> bool:
        """
        Check if a result is a duplicate based on InfoHash.
        Returns True if duplicate, False if unique.
        """
        infohash = result.get("InfoHash")
        if isinstance(infohash, str):
            normalized = infohash.strip().lower()
            if normalized:
                if normalized in self.seen_infohashes:
                    return True
                self.seen_infohashes.add(normalized)
        return False

    def reset(self) -> None:
        """Reset the deduplicator for a new search."""
        self.seen_infohashes = set()
