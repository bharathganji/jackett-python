import re
from dataclasses import dataclass
from typing import Any, Literal, TypedDict
from xml.parsers import expat

SearchType = Literal["search", "movie", "tvsearch", "music", "book"]

_XML_FORBIDDEN_DECL_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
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
    if requested_fields and not any(param in supported for param in requested_fields):
        if not query.strip():
            return False

    if func == "tvsearch" and (params.season is not None or params.ep is not None):
        if params.season is not None and "season" not in supported:
            return False
        if params.ep is not None and "ep" not in supported:
            return False

    return True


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


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return None


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError:
        return None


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


def _parse_imdb_value(value: str) -> str | None:
    return normalize_imdb_id(value)


_INT_TORZNAB_ATTRS: dict[str, str] = {
    "seeders": "Seeders",
    "peers": "Peers",
    "leechers": "Leechers",
    "grabs": "Grabs",
    "tmdbid": "TMDb",
    "tmdb": "TMDb",
    "tvdbid": "TVDBId",
    "year": "Year",
    "files": "Files",
    "minimumseedtime": "MinimumSeedTime",
    "size": "Size",
}

_FLOAT_TORZNAB_ATTRS: dict[str, str] = {
    "downloadvolumefactor": "DownloadVolumeFactor",
    "uploadvolumefactor": "UploadVolumeFactor",
    "minimumratio": "MinimumRatio",
}

_STR_TORZNAB_ATTRS: dict[str, str] = {
    "infohash": "InfoHash",
    "magneturl": "MagnetUri",
    "coverurl": "Poster",
}

_LIST_TORZNAB_ATTRS: dict[str, str] = {
    "genre": "Genres",
    "tag": "Tags",
}


_RSS_TEXT_FIELDS: dict[str, str] = {
    "title": "Title",
    "link": "Link",
    "comments": "Comments",
    "pubdate": "PublishDate",
    "description": "Description",
}


def _append_category(categories: list[int], raw_val: str) -> None:
    cat_id = _parse_int(raw_val)
    if cat_id is not None and cat_id not in categories:
        categories.append(cat_id)


def _append_delimited_values(item_dict: dict[str, Any], field: str, raw_val: str) -> None:
    tokens = [token.strip() for token in raw_val.split(",") if token.strip()]
    if not tokens:
        return
    target: list[str] = item_dict.setdefault(field, [])
    existing_lower = {entry.lower() for entry in target}
    for token in tokens:
        lowered = token.lower()
        if lowered not in existing_lower:
            existing_lower.add(lowered)
            target.append(token)


def _apply_typed_attr(item_dict: dict[str, Any], key: str, val: str) -> None:
    if key in _INT_TORZNAB_ATTRS:
        parsed_int = _parse_int(val)
        if parsed_int is not None:
            item_dict[_INT_TORZNAB_ATTRS[key]] = parsed_int
    elif key in _FLOAT_TORZNAB_ATTRS:
        parsed_float = _parse_float(val)
        if parsed_float is not None:
            item_dict[_FLOAT_TORZNAB_ATTRS[key]] = parsed_float
    elif key in _STR_TORZNAB_ATTRS:
        item_dict[_STR_TORZNAB_ATTRS[key]] = val
    elif key in _LIST_TORZNAB_ATTRS:
        _append_delimited_values(item_dict, _LIST_TORZNAB_ATTRS[key], val)


def _apply_torznab_attr(
    item_dict: dict[str, Any],
    categories: list[int],
    name: str,
    value: str,
) -> None:
    key = name.strip().lower()
    val = value.strip()
    if not key or not val:
        return
    if key == "category":
        _append_category(categories, val)
    elif key in ("imdb", "imdbid"):
        parsed_imdb = _parse_imdb_value(val)
        if parsed_imdb is not None:
            item_dict["Imdb"] = parsed_imdb
    else:
        _apply_typed_attr(item_dict, key, val)


def _apply_enclosure(item_dict: dict[str, Any], attrib: dict[str, str]) -> None:
    enc_url = attrib.get("url", "").strip()
    if enc_url and "Link" not in item_dict:
        item_dict["Link"] = enc_url
    enc_len = _parse_int(attrib.get("length"))
    if enc_len is not None and "Size" not in item_dict:
        item_dict["Size"] = enc_len


def _apply_leaf_field(
    item_dict: dict[str, Any],
    categories: list[int],
    tag: str,
    attrs: dict[str, str],
    text: str,
) -> None:
    if tag in _RSS_TEXT_FIELDS and text:
        item_dict[_RSS_TEXT_FIELDS[tag]] = text
    elif tag == "guid" and text and "Details" not in item_dict:
        if attrs.get("isPermaLink", "true").lower() != "false" and text.startswith(("http://", "https://")):
            item_dict["Details"] = text
    elif tag == "size":
        parsed_size = _parse_int(text)
        if parsed_size is not None:
            item_dict["Size"] = parsed_size
    elif tag == "category":
        _append_category(categories, text)


def _reject_unsafe_xml_decl(*_args: Any, **_kwargs: Any) -> Any:
    raise TorznabParseError("Unsafe XML declaration rejected from Torznab API")


_TRACKED_LEAF_TAGS = frozenset(_RSS_TEXT_FIELDS.keys()) | frozenset({"guid", "size", "category"})


class _TorznabStreamParser:
    """Single-pass streaming Expat state machine for Torznab RSS XML responses."""

    def __init__(self, indexer_id: str) -> None:
        self._indexer_id = indexer_id
        self.depth = 0
        self.saw_root = False
        self.root_error: tuple[str, str] | None = None
        self.found_channel = False
        self._in_first_channel = False
        self._in_item = False
        self._current_item: dict[str, Any] | None = None
        self._current_categories: list[int] = []
        self._active_field_tag: str | None = None
        self._active_field_attrs: dict[str, str] = {}
        self._saw_nested_in_field = False
        self._text_chunks: list[str] = []
        self.results: list[dict[str, Any]] = []

    def _start_item_child(self, tag: str, attrs: dict[str, str]) -> None:
        assert self._current_item is not None
        if tag == "attr":
            _apply_torznab_attr(
                self._current_item,
                self._current_categories,
                attrs.get("name", ""),
                attrs.get("value", ""),
            )
        elif tag == "enclosure":
            _apply_enclosure(self._current_item, attrs)
        elif tag in _TRACKED_LEAF_TAGS:
            self._active_field_tag = tag
            self._active_field_attrs = attrs
            self._saw_nested_in_field = False
            self._text_chunks.clear()

    def start_element(self, name: str, attrs: dict[str, str]) -> None:
        self.depth += 1
        tag = _local_tag(name)
        if self.depth == 1:
            self.saw_root = True
            if tag == "error":
                code = attrs.get("code", "").strip()
                description = attrs.get("description", "Torznab API error").strip()
                self.root_error = (code, description)
        elif self.depth == 2:
            if tag == "channel" and not self.found_channel:
                self.found_channel = True
                self._in_first_channel = True
        elif self.depth == 3 and self._in_first_channel:
            if tag == "item":
                self._in_item = True
                self._current_item = {"Tracker": self._indexer_id}
                self._current_categories = []
        elif self.depth == 4 and self._in_item:
            self._start_item_child(tag, attrs)
        elif self.depth == 5 and self._active_field_tag is not None:
            self._saw_nested_in_field = True

    def char_data(self, data: str) -> None:
        if self.depth == 4 and self._active_field_tag is not None and not self._saw_nested_in_field:
            self._text_chunks.append(data)

    def end_element(self, _name: str) -> None:
        if self.depth == 4 and self._active_field_tag is not None and self._current_item is not None:
            text = "".join(self._text_chunks).strip()
            _apply_leaf_field(
                self._current_item,
                self._current_categories,
                self._active_field_tag,
                self._active_field_attrs,
                text,
            )
            self._active_field_tag = None
            self._active_field_attrs = {}
            self._saw_nested_in_field = False
            self._text_chunks.clear()
        elif self.depth == 3 and self._in_item and self._current_item is not None:
            if "Details" not in self._current_item and "Comments" in self._current_item:
                self._current_item["Details"] = self._current_item["Comments"]
            if self._current_categories:
                self._current_item["Category"] = self._current_categories
            self.results.append(self._current_item)
            self._in_item = False
            self._current_item = None
            self._current_categories = []
        elif self.depth == 2 and self._in_first_channel:
            self._in_first_channel = False
        self.depth -= 1


def _raise_torznab_root_error(code: str, description: str) -> None:
    if code in _TORZNAB_AUTH_ERROR_CODES:
        raise TorznabAuthError(f"Torznab authentication failed (code {code})")
    if code in _TORZNAB_UNSUPPORTED_ERROR_CODES:
        raise TorznabUnsupportedError(f"Torznab unsupported query (code {code}): {description}", code=code)
    raise TorznabParseError(f"Torznab error {code}: {description}" if code else description)


def parse_torznab_xml(content: bytes, indexer_id: str) -> list[dict[str, Any]]:
    """
    Safely parse a Torznab RSS XML response in a single streaming Expat pass into raw result dicts
    compatible with `trimmed_result`. Rejects DOCTYPE/ENTITY declarations across all encodings to
    prevent XXE and entity expansion attacks. Raises TorznabAuthError on auth errors,
    TorznabUnsupportedError on unsupported-parameter errors, and TorznabParseError on malformed or unsafe XML.
    """
    if not content:
        raise TorznabParseError("Empty XML response from Torznab API")

    stream = _TorznabStreamParser(indexer_id)
    parser = expat.ParserCreate(namespace_separator="}")
    parser.buffer_text = True
    parser.StartDoctypeDeclHandler = _reject_unsafe_xml_decl
    parser.EntityDeclHandler = _reject_unsafe_xml_decl
    parser.UnparsedEntityDeclHandler = _reject_unsafe_xml_decl
    parser.ExternalEntityRefHandler = _reject_unsafe_xml_decl
    parser.StartElementHandler = stream.start_element
    parser.CharacterDataHandler = stream.char_data
    parser.EndElementHandler = stream.end_element

    try:
        parser.Parse(content, True)
    except TorznabParseError:
        raise
    except expat.ExpatError as exc:
        if not stream.saw_root and not content.strip():
            raise TorznabParseError("Empty XML response from Torznab API") from exc
        if _XML_FORBIDDEN_DECL_RE.search(content):
            raise TorznabParseError("Unsafe XML declaration rejected from Torznab API") from exc
        raise TorznabParseError("Invalid XML response from Torznab API") from exc

    if stream.root_error is not None:
        _raise_torznab_root_error(*stream.root_error)

    if not stream.found_channel:
        raise TorznabParseError("Invalid Torznab RSS structure: missing channel")

    return stream.results
