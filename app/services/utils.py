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


def trimmed_result(result: dict[str, Any]) -> dict[str, Any]:
    """
    Trims and formats a result dictionary for API response.
    Emits PascalCase keys aligned with jackett-search-ui, omitting keys whose value is None
    while preserving valid falsy values (0, 0.0, []).
    """
    raw_link = result.get("Link")
    sanitized_magnet = sanitize_magnet_uri(result.get("MagnetUri"))
    sanitized_http_link = sanitize_http_url(raw_link)
    primary_link = _resolve_magnet_link(
        raw_link,
        sanitized_magnet,
        sanitized_http_link,
        result.get("InfoHash"),
    )

    leechers = result.get("Leechers")
    if leechers is None:
        leechers = result.get("Peers")

    raw_fields: dict[str, Any] = {
        "Title": result.get("Title"),
        "Link": primary_link,
        "Size": result.get("Size"),
        "Seeders": result.get("Seeders"),
        "Leechers": leechers,
        "InfoHash": result.get("InfoHash"),
        "IndexerId": result.get("Tracker"),
        "Year": result.get("Year"),
        "Details": sanitize_http_url(result.get("Details")),
        "PublishDate": result.get("PublishDate"),
        "Category": result.get("Category"),
        "CategoryDesc": result.get("CategoryDesc"),
        "Grabs": result.get("Grabs"),
        "DownloadVolumeFactor": result.get("DownloadVolumeFactor"),
        "UploadVolumeFactor": result.get("UploadVolumeFactor"),
        "MagnetUri": sanitized_magnet,
        "DownloadLink": sanitized_http_link,
        "Imdb": normalize_imdb_id(result.get("Imdb")),
        "TMDb": result.get("TMDb"),
        "TVDBId": result.get("TVDBId"),
        "Poster": sanitize_http_url(result.get("Poster")),
        "Files": result.get("Files"),
        "MinimumRatio": result.get("MinimumRatio"),
        "MinimumSeedTime": result.get("MinimumSeedTime"),
        "TrackerType": result.get("TrackerType"),
        "Description": _sanitize_description(result.get("Description")),
    }
    return {key: value for key, value in raw_fields.items() if value is not None}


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
