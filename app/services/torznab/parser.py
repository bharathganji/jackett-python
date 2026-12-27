import re
from typing import Any
from xml.parsers import expat

from app.services.torznab.types import (
    _TORZNAB_AUTH_ERROR_CODES,
    _TORZNAB_UNSUPPORTED_ERROR_CODES,
    TorznabAuthError,
    TorznabParseError,
    TorznabUnsupportedError,
    normalize_imdb_id,
)

_XML_FORBIDDEN_DECL_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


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
