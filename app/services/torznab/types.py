import re
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

SearchType = Literal["search", "movie", "tvsearch", "music", "book"]

_IMDB_DIGITS_RE = re.compile(r"^(?:tt)?([0-9]{5,10})$", re.IGNORECASE)
_TORZNAB_AUTH_ERROR_CODES = frozenset({"100", "101", "102"})
_TORZNAB_UNSUPPORTED_ERROR_CODES = frozenset({"200", "201", "202", "203"})
_TORZNAB_FUNCTION_UNSUPPORTED_CODES = frozenset({"202", "203"})


class IndexerSearchCapabilities(TypedDict, total=False):
    search: list[str]
    movie_search: list[str]
    tv_search: list[str]
    music_search: list[str]
    book_search: list[str]


class TorznabAuthError(Exception):
    """Raised when Torznab returns an authentication error code (100/101/102)."""


class TorznabUnsupportedError(ValueError):
    """Raised when an indexer rejects a Torznab function or structured parameter."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status

    @property
    def is_function_level(self) -> bool:
        return self.http_status == 501 or self.code in _TORZNAB_FUNCTION_UNSUPPORTED_CODES

    def __reduce__(self) -> tuple[Any, ...]:
        return (_reconstruct_torznab_unsupported_error, (str(self), self.code, self.http_status))


def _reconstruct_torznab_unsupported_error(
    message: str,
    code: str | None,
    http_status: int | None,
) -> TorznabUnsupportedError:
    return TorznabUnsupportedError(message, code=code, http_status=http_status)


class TorznabParseError(ValueError):
    """Raised when a Torznab XML response is malformed or unsafe."""


@dataclass(frozen=True)
class StructuredSearchParams:
    search_type: SearchType = "search"
    imdb_id: str | None = None
    tmdb_id: str | None = None
    tvdb_id: str | None = None
    season: int | None = None
    ep: int | None = None
    year: int | None = None
    artist: str | None = None
    album: str | None = None
    track: str | None = None
    label: str | None = None
    genre: str | None = None
    author: str | None = None
    title: str | None = None
    publisher: str | None = None

    @property
    def has_media_id(self) -> bool:
        return bool(self.imdb_id or self.tmdb_id or self.tvdb_id)

    @property
    def has_music_fields(self) -> bool:
        return bool(self.artist or self.album or self.track or self.label or self.genre)

    @property
    def has_book_fields(self) -> bool:
        return bool(self.author or self.title or self.publisher)

    @property
    def allows_empty_query(self) -> bool:
        return self.has_media_id or self.has_music_fields or self.has_book_fields

    @property
    def is_structured(self) -> bool:
        return (
            self.search_type in ("movie", "tvsearch", "music", "book")
            or self.allows_empty_query
            or self.season is not None
            or self.ep is not None
            or self.year is not None
        )


def normalize_imdb_id(value: Any) -> str | None:
    """
    Normalize a raw IMDb identifier (int or str, with or without `tt` prefix) into a canonical
    `tt`-prefixed string zero-padded to at least 7 digits (accepting 5 to 10 positive digits).
    Returns None for invalid, non-positive, under-5-digit, or over-10-digit values.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        if value <= 0:
            return None
        raw = str(value)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
    else:
        return None

    match = _IMDB_DIGITS_RE.fullmatch(raw)
    if match is None:
        return None
    digits = match.group(1)
    if int(digits) <= 0:
        return None
    return f"tt{digits.zfill(7)}"
