from app.services.torznab.capabilities import resolve_torznab_function
from app.services.torznab.types import StructuredSearchParams


def _iter_structured_torznab_params(params: StructuredSearchParams) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for key, str_val in (
        ("imdbid", params.imdb_id),
        ("tmdbid", params.tmdb_id),
        ("tvdbid", params.tvdb_id),
        ("artist", params.artist),
        ("album", params.album),
        ("track", params.track),
        ("label", params.label),
        ("genre", params.genre),
        ("author", params.author),
        ("title", params.title),
        ("publisher", params.publisher),
    ):
        if str_val:
            pairs.append((key, str_val))
    for key, int_val in (
        ("season", params.season),
        ("ep", params.ep),
        ("year", params.year),
    ):
        if int_val is not None:
            pairs.append((key, str(int_val)))
    return pairs


def build_torznab_query_params(
    *,
    api_key: str,
    query: str,
    params: StructuredSearchParams,
    categories: list[str] | None = None,
) -> dict[str, str]:
    """Build Torznab API query parameters for `/api/v2.0/indexers/{id}/results/torznab/api`."""
    func = resolve_torznab_function(params)
    result: dict[str, str] = {
        "apikey": api_key,
        "t": func,
    }
    cleaned_query = query.strip()
    if cleaned_query:
        result["q"] = cleaned_query
    if categories:
        result["cat"] = ",".join(categories)
    for key, val in _iter_structured_torznab_params(params):
        result[key] = val
    return result


def get_torznab_param_scope(params: StructuredSearchParams, query: str) -> tuple[str, ...]:
    """Return sorted parameter names sent in a structured Torznab request for negative-cache scoping."""
    scope: list[str] = []
    if query.strip():
        scope.append("q")
    for key, _ in _iter_structured_torznab_params(params):
        scope.append(key)
    return tuple(sorted(scope))


def _collect_fallback_text_tokens(query: str, params: StructuredSearchParams) -> list[str]:
    cleaned_query = query.strip()
    text_fields = [
        val
        for val in (
            params.artist,
            params.album,
            params.track,
            params.label,
            params.author,
            params.title,
            params.publisher,
            params.genre,
        )
        if val
    ]
    if cleaned_query:
        parts = [cleaned_query]
        base_lower = cleaned_query.lower()
        for field in text_fields:
            if field.lower() not in base_lower:
                parts.append(field)
        return parts
    if text_fields:
        return text_fields
    if params.imdb_id:
        return [params.imdb_id.strip()]
    return []


def synthesize_fallback_text_query(query: str, params: StructuredSearchParams) -> str:
    """
    Build a fallback free-text query for indexers that do not support structured Torznab search.
    Combines title text (or music/book fields, or imdb_id when query is empty) with year and
    formatted SxxEyy / Sxx / Exx tokens. Returns an empty string when query is empty and only
    numeric tmdb_id / tvdb_id or filter tokens are present.
    """
    parts = _collect_fallback_text_tokens(query, params)
    if not parts:
        return ""

    base = " ".join(parts)
    if params.year is not None:
        year_str = str(params.year)
        if year_str not in base:
            parts.append(year_str)

    if params.season is not None and params.ep is not None:
        parts.append(f"S{params.season:02d}E{params.ep:02d}")
    elif params.season is not None:
        parts.append(f"S{params.season:02d}")
    elif params.ep is not None:
        parts.append(f"E{params.ep:02d}")

    return " ".join(parts).strip()
