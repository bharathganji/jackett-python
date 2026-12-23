import json
from typing import Any

from app.services.cache import DetailedIndexer, IndexerSubcategory
from app.services.http_client import sanitize_error_text
from app.services.jackett_client.pool import INVALID_RESPONSE_FORMAT, TORZNAB_PARENT_GROUPS
from app.services.torznab import parse_indexer_search_capabilities
from app.services.utils import sanitize_http_url


def _parse_indexers_json(content: bytes) -> list[dict[str, Any]]:
    try:
        indexers_data = json.loads(content)
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        raise ValueError(INVALID_RESPONSE_FORMAT) from e

    if not isinstance(indexers_data, list):
        raise ValueError(INVALID_RESPONSE_FORMAT)

    return indexers_data


def _resolve_torznab_parent_group(num_id: int | None) -> str:
    if num_id is not None and 1000 <= num_id <= 8999:
        return TORZNAB_PARENT_GROUPS.get((num_id // 1000) * 1000, "Other")
    return "Other"


def _parse_indexer_caps(caps: Any) -> tuple[list[str], list[IndexerSubcategory]]:
    """
    Single-pass extraction of top-level category groups and exact numeric subcategories
    from Jackett `caps`. Matches `_parse_indexer_categories` (non-integer or non-positive
    IDs map to "Other") and `_parse_indexer_subcategories` (skips non-integer/non-positive
    IDs and keeps the first name for duplicate IDs).
    """
    if not isinstance(caps, list):
        return [], []

    groups: set[str] = set()
    by_id: dict[int, IndexerSubcategory] = {}
    for item in caps:
        if not isinstance(item, dict):
            continue

        raw_id = item.get("ID", item.get("id"))
        raw_name = item.get("Name", item.get("name"))
        if not isinstance(raw_id, (int, str)) or isinstance(raw_id, bool) or not isinstance(raw_name, str):
            continue

        id_str = str(raw_id).strip()
        name = raw_name.strip()
        if not id_str or not name:
            continue

        try:
            num_id: int | None = int(id_str)
        except ValueError:
            num_id = None

        group = _resolve_torznab_parent_group(num_id)
        groups.add(group)
        if num_id is not None and num_id > 0 and num_id not in by_id:
            by_id[num_id] = {"id": num_id, "name": name, "group": group}

    categories = sorted(groups, key=lambda g: (g == "Other", g))
    subcategories = [by_id[sub_id] for sub_id in sorted(by_id)]
    return categories, subcategories


def _parse_indexer_subcategories(caps: Any) -> list[IndexerSubcategory]:
    """Extract exact numeric subcategory IDs, labels, and parent groups from Jackett `caps`."""
    _, subcategories = _parse_indexer_caps(caps)
    return subcategories


def _parse_indexer_categories(caps: Any) -> list[str]:
    """Normalize Jackett indexer `caps` entries into unique, sorted top-level category groups."""
    categories, _ = _parse_indexer_caps(caps)
    return categories


def _parse_indexer_tags(raw_tags: Any) -> list[str]:
    """Normalize Jackett indexer `tags` into unique, sorted non-empty strings."""
    if isinstance(raw_tags, str):
        tokens = [token.strip() for token in raw_tags.split(",") if token.strip()]
    elif isinstance(raw_tags, list):
        tokens = [item.strip() for item in raw_tags if isinstance(item, str) and item.strip()]
    else:
        return []
    return sorted(set(tokens), key=str.lower)


def _normalize_single_indexer(
    indexer: dict[str, Any],
    *,
    api_key: str,
    base_url: str,
) -> DetailedIndexer:
    indexer_id = str(indexer["id"])
    raw_name = indexer.get("name")
    raw_type = indexer.get("type")
    raw_last_error = indexer.get("last_error")
    raw_language = indexer.get("language")
    raw_description = indexer.get("description")
    safe_last_error = (
        sanitize_error_text(raw_last_error, api_key=api_key, base_url=base_url)
        if isinstance(raw_last_error, str) and raw_last_error.strip()
        else ""
    )
    safe_description = (
        sanitize_error_text(raw_description, api_key=api_key, base_url=base_url) or None
        if isinstance(raw_description, str) and raw_description.strip()
        else None
    )
    language = raw_language.strip() if isinstance(raw_language, str) and raw_language.strip() else None
    categories, subcategories = _parse_indexer_caps(indexer.get("caps"))
    tags = _parse_indexer_tags(indexer.get("tags"))
    return {
        "id": indexer_id,
        "name": raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else indexer_id,
        "type": raw_type.strip() if isinstance(raw_type, str) else "",
        "last_error": safe_last_error,
        "site_link": sanitize_http_url(indexer.get("site_link")) or "",
        "categories": categories,
        "subcategories": subcategories,
        "tags": tags,
        "language": language,
        "description": safe_description,
        "search_capabilities": parse_indexer_search_capabilities(indexer, categories),
    }


def _normalize_configured_indexers(
    indexers_data: list[dict[str, Any]],
    *,
    api_key: str,
    base_url: str,
) -> list[DetailedIndexer]:
    detailed_indexers: list[DetailedIndexer] = []
    for indexer in indexers_data:
        if isinstance(indexer, dict) and indexer.get("configured", False) and indexer.get("id"):
            detailed_indexers.append(_normalize_single_indexer(indexer, api_key=api_key, base_url=base_url))
    return detailed_indexers


def _decode_and_normalize_configured_indexers(
    content: bytes,
    api_key: str,
    base_url: str,
) -> list[DetailedIndexer]:
    """Top-level picklable worker function fusing JSON decode and single-pass indexer normalization."""
    indexers_data = _parse_indexers_json(content)
    return _normalize_configured_indexers(indexers_data, api_key=api_key, base_url=base_url)
