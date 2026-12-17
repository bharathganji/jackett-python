from typing import Any


def create_magnet_link(result: dict[str, Any]) -> str | None:
    """
    Creates a magnet link from a result dictionary.
    Safely handles empty, whitespace-only, or non-string fields.
    """
    torrenturl = result.get("Link")
    infohash = result.get("InfoHash")
    magneturi = result.get("MagnetUri")

    if isinstance(magneturi, str) and magneturi.strip():
        return magneturi.strip()

    if torrenturl is not None and isinstance(infohash, str) and infohash.strip():
        return f"magnet:?xt=urn:btih:{infohash.strip().lower()}"

    return torrenturl if isinstance(torrenturl, str) else None


def trimmed_result(result: dict[str, Any]) -> dict[str, Any]:
    """
    Trims and formats a result dictionary for API response.
    Emits PascalCase keys aligned with jackett-search-ui (including Year).
    """
    return {
        "Title": result.get("Title"),
        "Link": create_magnet_link(result),
        "Size": result.get("Size"),
        "Seeders": result.get("Seeders"),
        "Leechers": result.get("Leechers"),
        "InfoHash": result.get("InfoHash"),
        "IndexerId": result.get("Tracker"),
        "Year": result.get("Year"),
        "Details": result.get("Details"),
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
