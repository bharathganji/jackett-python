import hmac
import re

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.services.torznab import SearchType, StructuredSearchParams

QUERY_REQUIRED_ERROR = "Query parameter is required and cannot be empty"
INDEXER_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
CATEGORY_ID_PATTERN = re.compile(r"^[0-9]{1,10}$")
IMDB_ID_PATTERN = re.compile(r"^(?:tt)?([0-9]{5,10})$", re.IGNORECASE)
POSITIVE_INT_ID_PATTERN = re.compile(r"^[0-9]{1,10}$")
VALID_SEARCH_TYPES: frozenset[str] = frozenset({"search", "movie", "tvsearch", "music", "book"})
MIN_YEAR = 1870
MAX_YEAR = 2100
MAX_SEASON = 9999
MAX_EPISODE = 99999
MAX_CATEGORY_IDS = 50
MAX_STRUCTURED_TEXT_LENGTH = 200
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

_bearer_scheme = HTTPBearer(auto_error=False)


class MultipleIndexerSearchRequest(BaseModel):
    indexer_ids: list[str] = Field(
        ...,
        min_length=1,
        description="List of configured indexer IDs to search",
    )


def get_request_settings(request: Request) -> Settings:
    """Return app-scoped Settings override when provided to create_app(), else dynamic get_settings()."""
    app_settings: Settings | None = getattr(request.app.state, "settings", None)
    return app_settings if app_settings is not None else get_settings()


def _validate_indexer_id(indexer_id: str) -> str:
    stripped = indexer_id.strip()
    if not stripped:
        raise HTTPException(status_code=400, detail="Indexer ID is required and cannot be empty")
    if not INDEXER_ID_PATTERN.fullmatch(stripped):
        raise HTTPException(status_code=400, detail="Invalid indexer ID format")
    return stripped


def _validate_query(
    query: str,
    *,
    max_length: int | None = None,
    allow_empty: bool = False,
) -> str:
    stripped = query.strip()
    if not stripped:
        if allow_empty:
            return ""
        raise HTTPException(status_code=400, detail=QUERY_REQUIRED_ERROR)
    max_len = max_length if max_length is not None else get_settings().MAX_QUERY_LENGTH
    if len(stripped) > max_len:
        raise HTTPException(status_code=400, detail=f"Query exceeds maximum length of {max_len} characters")
    return stripped


def _validate_search_type(raw_search_type: str | None) -> SearchType:
    if raw_search_type is None or not raw_search_type.strip():
        return "search"
    normalized = raw_search_type.strip().lower()
    if normalized not in VALID_SEARCH_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Invalid search_type: must be one of 'search', 'movie', 'tvsearch', 'music', or 'book'",
        )
    return normalized  # type: ignore[return-value]


def _validate_imdb_id(raw_imdb_id: str | None) -> str | None:
    if raw_imdb_id is None or not raw_imdb_id.strip():
        return None
    match = IMDB_ID_PATTERN.fullmatch(raw_imdb_id.strip())
    if match is None or int(match.group(1)) <= 0:
        raise HTTPException(status_code=400, detail="Invalid imdb_id format (expected e.g. tt0468569)")
    digits = match.group(1)
    return f"tt{digits.zfill(7)}"


def _validate_positive_numeric_id(raw_value: str | None, field_name: str) -> str | None:
    if raw_value is None or not raw_value.strip():
        return None
    stripped = raw_value.strip()
    if not POSITIVE_INT_ID_PATTERN.fullmatch(stripped) or int(stripped) <= 0:
        raise HTTPException(status_code=400, detail=f"Invalid {field_name} format (expected positive integer)")
    return str(int(stripped))


def _validate_bounded_int(
    raw_value: int | str | None,
    field_name: str,
    *,
    min_value: int,
    max_value: int,
) -> int | None:
    if raw_value is None:
        return None
    if isinstance(raw_value, bool):
        raise HTTPException(status_code=400, detail=f"Invalid {field_name} value")
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return None
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid {field_name} value") from exc
    else:
        parsed = raw_value

    if parsed < min_value or parsed > max_value:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {field_name}: must be between {min_value} and {max_value}",
        )
    return parsed


def _validate_structured_text_param(
    raw_value: str | None,
    field_name: str,
    *,
    max_length: int = MAX_STRUCTURED_TEXT_LENGTH,
) -> str | None:
    if raw_value is None:
        return None
    if _CONTROL_CHARS_RE.search(raw_value):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {field_name}: contains control characters",
        )
    stripped = raw_value.strip()
    if not stripped:
        return None
    if len(stripped) > max_length:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {field_name}: exceeds maximum length of {max_length} characters",
        )
    return stripped


def _validate_structured_search_params(
    *,
    search_type: str | None = None,
    imdb_id: str | None = None,
    tmdb_id: str | None = None,
    tvdb_id: str | None = None,
    season: int | str | None = None,
    ep: int | str | None = None,
    episode: int | str | None = None,
    year: int | str | None = None,
    artist: str | None = None,
    album: str | None = None,
    track: str | None = None,
    label: str | None = None,
    genre: str | None = None,
    author: str | None = None,
    title: str | None = None,
    publisher: str | None = None,
) -> StructuredSearchParams:
    """Validate and normalize optional structured movie/TV/music/book search parameters."""
    validated_type = _validate_search_type(search_type)
    validated_imdb = _validate_imdb_id(imdb_id)
    validated_tmdb = _validate_positive_numeric_id(tmdb_id, "tmdb_id")
    validated_tvdb = _validate_positive_numeric_id(tvdb_id, "tvdb_id")
    validated_season = _validate_bounded_int(season, "season", min_value=0, max_value=MAX_SEASON)
    validated_ep = _validate_bounded_int(ep, "ep", min_value=0, max_value=MAX_EPISODE)
    validated_episode = _validate_bounded_int(episode, "episode", min_value=0, max_value=MAX_EPISODE)
    if validated_ep is not None and validated_episode is not None and validated_ep != validated_episode:
        raise HTTPException(status_code=400, detail="Conflicting ep and episode parameters provided")
    effective_ep = validated_ep if validated_ep is not None else validated_episode
    validated_year = _validate_bounded_int(year, "year", min_value=MIN_YEAR, max_value=MAX_YEAR)

    return StructuredSearchParams(
        search_type=validated_type,
        imdb_id=validated_imdb,
        tmdb_id=validated_tmdb,
        tvdb_id=validated_tvdb,
        season=validated_season,
        ep=effective_ep,
        year=validated_year,
        artist=_validate_structured_text_param(artist, "artist"),
        album=_validate_structured_text_param(album, "album"),
        track=_validate_structured_text_param(track, "track"),
        label=_validate_structured_text_param(label, "label"),
        genre=_validate_structured_text_param(genre, "genre"),
        author=_validate_structured_text_param(author, "author"),
        title=_validate_structured_text_param(title, "title"),
        publisher=_validate_structured_text_param(publisher, "publisher"),
    )


def _validate_categories(raw_categories: list[str] | None) -> list[str] | None:
    """
    Parse and validate optional Torznab numeric category IDs from comma-separated or repeated query params.
    Returns a deduplicated list of numeric strings, or None when empty/omitted.
    """
    if not raw_categories:
        return None

    validated: list[str] = []
    seen: set[str] = set()

    for entry in raw_categories:
        for token in entry.split(","):
            stripped = token.strip()
            if not stripped:
                continue
            if not CATEGORY_ID_PATTERN.fullmatch(stripped) or int(stripped) <= 0:
                raise HTTPException(status_code=400, detail="Invalid category ID format")
            if stripped not in seen:
                seen.add(stripped)
                validated.append(stripped)
                if len(validated) > MAX_CATEGORY_IDS:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Too many category IDs requested (maximum {MAX_CATEGORY_IDS})",
                    )

    return validated or None


def _validate_and_deduplicate_indexer_ids(
    raw_indexer_ids: list[str],
    *,
    max_ids: int | None = None,
) -> list[str]:
    """Enforce MAX_INDEXER_IDS, strip whitespace, validate each ID, and preserve order while deduplicating."""
    effective_max_ids = max_ids if max_ids is not None else get_settings().MAX_INDEXER_IDS
    if len(raw_indexer_ids) > effective_max_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Too many indexer IDs requested (maximum {effective_max_ids})",
        )

    stripped_ids = [idx.strip() for idx in raw_indexer_ids if idx and idx.strip()]
    if not stripped_ids:
        raise HTTPException(status_code=400, detail="At least one valid indexer ID is required")

    unique_indexer_ids: list[str] = []
    seen: set[str] = set()
    for raw_id in stripped_ids:
        validated_id = _validate_indexer_id(raw_id)
        if validated_id not in seen:
            seen.add(validated_id)
            unique_indexer_ids.append(validated_id)
    return unique_indexer_ids


async def require_api_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_request_settings),
) -> None:
    """
    Enforce Bearer token authentication against APP_AUTH_TOKEN using constant-time comparison.
    Fails closed with HTTP 503 when APP_AUTH_TOKEN is unset or empty.
    """
    expected_token = settings.APP_AUTH_TOKEN.strip()
    if not expected_token:
        raise HTTPException(status_code=503, detail="Server authentication is not configured")

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not hmac.compare_digest(credentials.credentials, expected_token)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
