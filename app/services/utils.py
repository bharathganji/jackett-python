import re
from typing import Any
from urllib.parse import urlparse

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_INFOHASH_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[A-Za-z2-7]{32}|[0-9a-fA-F]{64})$")


def sanitize_http_url(value: Any) -> str | None:
    """
    Validate that value is an http or https URL with a non-empty netloc and no ASCII control chars.
    Returns the stripped URL string or None if invalid.
    """
    if not isinstance(value, str) or _CONTROL_CHARS_RE.search(value):
        return None
    candidate = value.strip()
    if not candidate:
        return None
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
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
    if not candidate:
        return None
    parsed = urlparse(candidate)
    if parsed.scheme.lower() != "magnet" or not (parsed.query or parsed.path):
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


def create_magnet_link(result: dict[str, Any]) -> str | None:
    """
    Creates a validated magnet or download link from a result dictionary.
    Preserves fallback order: valid MagnetUri -> valid InfoHash (when Link is present) -> valid Link.
    """
    torrenturl = result.get("Link")
    infohash = result.get("InfoHash")
    magneturi = result.get("MagnetUri")

    valid_magnet = sanitize_magnet_uri(magneturi)
    if valid_magnet is not None:
        return valid_magnet

    valid_hash = validate_infohash(infohash)
    if torrenturl is not None and valid_hash is not None:
        return f"magnet:?xt=urn:btih:{valid_hash}"

    return sanitize_download_url(torrenturl)


def trimmed_result(result: dict[str, Any]) -> dict[str, Any]:
    """
    Trims and formats a result dictionary for API response.
    Emits PascalCase keys aligned with jackett-search-ui, including additive metadata fields.
    """
    leechers = result.get("Leechers")
    if leechers is None:
        leechers = result.get("Peers")

    return {
        "Title": result.get("Title"),
        "Link": create_magnet_link(result),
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
        "MagnetUri": sanitize_magnet_uri(result.get("MagnetUri")),
        "DownloadLink": sanitize_http_url(result.get("Link")),
        "Imdb": result.get("Imdb"),
        "TMDb": result.get("TMDb"),
        "TVDBId": result.get("TVDBId"),
        "Poster": sanitize_http_url(result.get("Poster")),
        "Files": result.get("Files"),
        "MinimumRatio": result.get("MinimumRatio"),
        "MinimumSeedTime": result.get("MinimumSeedTime"),
        "TrackerType": result.get("TrackerType"),
        "Description": result.get("Description"),
    }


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
