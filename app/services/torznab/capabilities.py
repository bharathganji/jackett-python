from typing import Any

from app.services.torznab.types import (
    IndexerSearchCapabilities,
    SearchType,
    StructuredSearchParams,
)


def _normalize_param_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    elif isinstance(raw, list):
        tokens = [str(t).strip().lower() for t in raw if isinstance(t, str) and t.strip()]
    else:
        return []
    return sorted(set(tokens))


def _extract_explicit_caps(indexer: dict[str, Any]) -> IndexerSearchCapabilities | None:
    """Extract explicit Torznab capability metadata when present in Jackett indexer JSON."""
    nested = indexer.get("search_capabilities") or indexer.get("torznab_caps") or indexer.get("capabilities")
    if isinstance(nested, dict):
        result: IndexerSearchCapabilities = {}
        for key, aliases in (
            ("search", ("search", "search_params")),
            ("movie_search", ("movie_search", "movie-search", "movie_search_params")),
            ("tv_search", ("tv_search", "tv-search", "tv_search_params")),
            ("music_search", ("music_search", "music-search", "audio_search", "audio-search", "music_search_params")),
            ("book_search", ("book_search", "book-search", "book_search_params")),
        ):
            for alias in aliases:
                if alias in nested:
                    result[key] = _normalize_param_list(nested[alias])  # type: ignore[literal-required]
                    break
        if result:
            return result

    top_map = (
        ("search", "search_params"),
        ("movie_search", "movie_search_params"),
        ("tv_search", "tv_search_params"),
        ("music_search", "music_search_params"),
        ("book_search", "book_search_params"),
    )
    top_result: IndexerSearchCapabilities = {}
    for target_key, source_key in top_map:
        if source_key in indexer:
            top_result[target_key] = _normalize_param_list(indexer[source_key])  # type: ignore[literal-required]
    return top_result or None


def parse_indexer_search_capabilities(
    indexer: dict[str, Any],
    categories: list[str],
) -> IndexerSearchCapabilities:
    """
    Build normalized Torznab search capabilities for an indexer from Jackett metadata.
    Uses explicit capability metadata when present; otherwise derives baseline capabilities
    from Jackett's category groups and potatoenabled flag.
    """
    explicit = _extract_explicit_caps(indexer)
    if explicit is not None:
        caps: IndexerSearchCapabilities = {
            "search": explicit.get("search", ["q"]),
            "movie_search": explicit.get("movie_search", []),
            "tv_search": explicit.get("tv_search", []),
        }
        if "music_search" in explicit:
            caps["music_search"] = explicit["music_search"]
        if "book_search" in explicit:
            caps["book_search"] = explicit["book_search"]
        return caps

    movie_params: list[str] = []
    if "Movies" in categories or bool(indexer.get("potatoenabled")):
        movie_params = ["imdbid", "q", "tmdbid", "year"]

    tv_params: list[str] = []
    if "TV" in categories:
        tv_params = ["ep", "imdbid", "q", "season", "tmdbid", "tvdbid"]

    derived: IndexerSearchCapabilities = {
        "search": ["q"],
        "movie_search": movie_params,
        "tv_search": tv_params,
    }
    if "Audio" in categories:
        derived["music_search"] = ["album", "artist", "genre", "label", "q", "track", "year"]
    if "Books" in categories:
        derived["book_search"] = ["author", "publisher", "q", "title", "year"]
    return derived


def resolve_torznab_function(params: StructuredSearchParams) -> SearchType:
    """Determine the Torznab `t` function to invoke for the given structured search parameters."""
    if params.search_type in ("movie", "tvsearch", "music", "book"):
        return params.search_type
    if params.has_music_fields:
        return "music"
    if params.has_book_fields:
        return "book"
    if params.tvdb_id or params.season is not None or params.ep is not None:
        return "tvsearch"
    if params.imdb_id or params.tmdb_id:
        return "movie"
    return "search"


def _get_supported_params(caps: IndexerSearchCapabilities, func: SearchType) -> set[str]:
    if func == "movie":
        return set(caps.get("movie_search", []))
    if func == "tvsearch":
        return set(caps.get("tv_search", []))
    if func == "music":
        return set(caps.get("music_search", []))
    if func == "book":
        return set(caps.get("book_search", []))
    return set(caps.get("search", []))


def _requested_structured_field_names(params: StructuredSearchParams, func: SearchType) -> list[str]:
    if func == "music":
        pairs: tuple[tuple[str, str | None], ...] = (
            ("artist", params.artist),
            ("album", params.album),
            ("track", params.track),
            ("label", params.label),
            ("genre", params.genre),
        )
        return [name for name, val in pairs if val]
    if func == "book":
        pairs = (
            ("author", params.author),
            ("title", params.title),
            ("publisher", params.publisher),
        )
        return [name for name, val in pairs if val]
    pairs = (
        ("imdbid", params.imdb_id),
        ("tmdbid", params.tmdb_id),
        ("tvdbid", params.tvdb_id),
    )
    return [name for name, val in pairs if val]


def indexer_supports_structured_search(
    caps: IndexerSearchCapabilities | None,
    params: StructuredSearchParams,
    query: str,
) -> bool:
    """
    Check whether an indexer's cached capabilities support the requested Torznab search.
    Returns True when capabilities are unknown (allowing optimistic Torznab attempt with fallback).
    """
    if caps is None:
        return True

    func = resolve_torznab_function(params)
    supported = _get_supported_params(caps, func)
    if not supported:
        return False

    requested_fields = _requested_structured_field_names(params, func)
    if requested_fields and not any(param in supported for param in requested_fields) and not query.strip():
        return False

    if func == "tvsearch" and (params.season is not None or params.ep is not None):
        if params.season is not None and "season" not in supported:
            return False
        if params.ep is not None and "ep" not in supported:
            return False

    return True
