import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Literal, TypedDict
from xml.parsers import expat

SearchType = Literal["search", "movie", "tvsearch"]

_XML_FORBIDDEN_DECL_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_IMDB_DIGITS_RE = re.compile(r"^(?:tt)?([0-9]{5,10})$", re.IGNORECASE)
_TORZNAB_AUTH_ERROR_CODES = frozenset({"100", "101", "102"})
_TORZNAB_UNSUPPORTED_ERROR_CODES = frozenset({"200", "201", "202", "203"})
_TORZNAB_FUNCTION_UNSUPPORTED_CODES = frozenset({"202", "203"})


class IndexerSearchCapabilities(TypedDict, total=False):
    search: list[str]
    movie_search: list[str]
    tv_search: list[str]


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

    @property
    def has_media_id(self) -> bool:
        return bool(self.imdb_id or self.tmdb_id or self.tvdb_id)

    @property
    def is_structured(self) -> bool:
        return (
            self.search_type in ("movie", "tvsearch")
            or self.has_media_id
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
        return {
            "search": explicit.get("search", ["q"]),
            "movie_search": explicit.get("movie_search", []),
            "tv_search": explicit.get("tv_search", []),
        }

    movie_params: list[str] = []
    if "Movies" in categories or bool(indexer.get("potatoenabled")):
        movie_params = ["imdbid", "q", "tmdbid", "year"]

    tv_params: list[str] = []
    if "TV" in categories:
        tv_params = ["ep", "imdbid", "q", "season", "tmdbid", "tvdbid"]

    return {
        "search": ["q"],
        "movie_search": movie_params,
        "tv_search": tv_params,
    }


def resolve_torznab_function(params: StructuredSearchParams) -> SearchType:
    """Determine the Torznab `t` function to invoke for the given structured search parameters."""
    if params.search_type in ("movie", "tvsearch"):
        return params.search_type
    if params.tvdb_id or params.season is not None or params.ep is not None:
        return "tvsearch"
    if params.imdb_id or params.tmdb_id:
        return "movie"
    return "search"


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
    if func == "movie":
        supported_list = caps.get("movie_search", [])
    elif func == "tvsearch":
        supported_list = caps.get("tv_search", [])
    else:
        supported_list = caps.get("search", [])
    supported = set(supported_list)
    if not supported:
        return False

    requested_ids = [
        name
        for name, val in (("imdbid", params.imdb_id), ("tmdbid", params.tmdb_id), ("tvdbid", params.tvdb_id))
        if val
    ]
    if requested_ids and not any(param in supported for param in requested_ids):
        if not query.strip():
            return False

    if func == "tvsearch" and (params.season is not None or params.ep is not None):
        if params.season is not None and "season" not in supported:
            return False
        if params.ep is not None and "ep" not in supported:
            return False

    return True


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
    if params.imdb_id:
        result["imdbid"] = params.imdb_id
    if params.tmdb_id:
        result["tmdbid"] = params.tmdb_id
    if params.tvdb_id:
        result["tvdbid"] = params.tvdb_id
    if params.season is not None:
        result["season"] = str(params.season)
    if params.ep is not None:
        result["ep"] = str(params.ep)
    if params.year is not None:
        result["year"] = str(params.year)
    return result


def get_torznab_param_scope(params: StructuredSearchParams, query: str) -> tuple[str, ...]:
    """Return sorted parameter names sent in a structured Torznab request for negative-cache scoping."""
    scope: list[str] = []
    if query.strip():
        scope.append("q")
    if params.imdb_id:
        scope.append("imdbid")
    if params.tmdb_id:
        scope.append("tmdbid")
    if params.tvdb_id:
        scope.append("tvdbid")
    if params.season is not None:
        scope.append("season")
    if params.ep is not None:
        scope.append("ep")
    if params.year is not None:
        scope.append("year")
    return tuple(sorted(scope))


def synthesize_fallback_text_query(query: str, params: StructuredSearchParams) -> str:
    """
    Build a fallback free-text query for indexers that do not support structured Torznab search.
    Combines title text (or imdb_id when query is empty) with year and formatted SxxEyy / Sxx / Exx tokens.
    Returns an empty string when query is empty and only numeric tmdb_id / tvdb_id or filter tokens are present.
    """
    cleaned_query = query.strip()
    if cleaned_query:
        base = cleaned_query
    elif params.imdb_id:
        base = params.imdb_id.strip()
    else:
        return ""

    parts: list[str] = [base]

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


_RSS_TEXT_FIELDS: dict[str, str] = {
    "title": "Title",
    "link": "Link",
    "comments": "Details",
    "pubdate": "PublishDate",
    "description": "Description",
}


def _append_category(categories: list[int], raw_val: str) -> None:
    cat_id = _parse_int(raw_val)
    if cat_id is not None and cat_id not in categories:
        categories.append(cat_id)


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


def _apply_rss_child(
    item_dict: dict[str, Any],
    categories: list[int],
    child: ET.Element,
) -> None:
    tag = _local_tag(child.tag)
    text = (child.text or "").strip()

    if tag == "attr":
        _apply_torznab_attr(item_dict, categories, child.attrib.get("name", ""), child.attrib.get("value", ""))
    elif tag in _RSS_TEXT_FIELDS and text:
        item_dict[_RSS_TEXT_FIELDS[tag]] = text
    elif tag == "guid" and text and "Details" not in item_dict:
        if child.attrib.get("isPermaLink", "true").lower() != "false" and text.startswith(("http://", "https://")):
            item_dict["Details"] = text
    elif tag == "size":
        parsed_size = _parse_int(text)
        if parsed_size is not None:
            item_dict["Size"] = parsed_size
    elif tag == "category":
        _append_category(categories, text)
    elif tag == "enclosure":
        _apply_enclosure(item_dict, child.attrib)


def _parse_rss_item(elem: ET.Element, indexer_id: str) -> dict[str, Any]:
    item_dict: dict[str, Any] = {"Tracker": indexer_id}
    categories: list[int] = []
    for child in elem:
        _apply_rss_child(item_dict, categories, child)
    if categories:
        item_dict["Category"] = categories
    return item_dict


def _reject_unsafe_xml_decl(*_args: Any, **_kwargs: Any) -> Any:
    raise TorznabParseError("Unsafe XML declaration rejected from Torznab API")


def _validate_xml_with_expat(content: bytes) -> None:
    """
    Validate XML bytes at the Expat parser layer across all encodings (UTF-8, UTF-16LE/BE, UTF-32)
    so DOCTYPE and ENTITY declarations are rejected before ElementTree expands entities.
    """
    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = _reject_unsafe_xml_decl
    parser.EntityDeclHandler = _reject_unsafe_xml_decl
    parser.UnparsedEntityDeclHandler = _reject_unsafe_xml_decl
    parser.ExternalEntityRefHandler = _reject_unsafe_xml_decl
    try:
        parser.Parse(content, True)
    except TorznabParseError:
        raise
    except expat.ExpatError as exc:
        raise TorznabParseError("Invalid XML response from Torznab API") from exc


def parse_torznab_xml(content: bytes, indexer_id: str) -> list[dict[str, Any]]:
    """
    Safely parse a Torznab RSS XML response into raw result dicts compatible with `trimmed_result`.
    Rejects DOCTYPE/ENTITY declarations across all encodings to prevent XXE and entity expansion attacks.
    Raises TorznabAuthError on auth errors, TorznabUnsupportedError on unsupported-parameter errors,
    and TorznabParseError on malformed or unsafe XML.
    """
    if not content or not content.strip():
        raise TorznabParseError("Empty XML response from Torznab API")

    if _XML_FORBIDDEN_DECL_RE.search(content):
        raise TorznabParseError("Unsafe XML declaration rejected from Torznab API")

    _validate_xml_with_expat(content)

    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise TorznabParseError("Invalid XML response from Torznab API") from exc

    root_tag = _local_tag(root.tag)
    if root_tag == "error":
        code = root.attrib.get("code", "").strip()
        description = root.attrib.get("description", "Torznab API error").strip()
        if code in _TORZNAB_AUTH_ERROR_CODES:
            raise TorznabAuthError(f"Torznab authentication failed (code {code})")
        if code in _TORZNAB_UNSUPPORTED_ERROR_CODES:
            raise TorznabUnsupportedError(f"Torznab unsupported query (code {code}): {description}", code=code)
        raise TorznabParseError(f"Torznab error {code}: {description}" if code else description)

    channel = next((child for child in root if _local_tag(child.tag) == "channel"), None)
    if channel is None:
        raise TorznabParseError("Invalid Torznab RSS structure: missing channel")

    results: list[dict[str, Any]] = []
    for child in channel:
        if _local_tag(child.tag) == "item":
            results.append(_parse_rss_item(child, indexer_id))
    return results
