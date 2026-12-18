from dataclasses import dataclass

MAX_BENCODE_DEPTH = 64


@dataclass(frozen=True)
class TorrentInspectFileEntry:
    """Compact representation of a multi-file torrent entry using byte-span offsets."""

    size: int
    path_spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class TorrentInspectParsed:
    """Single-pass selectively parsed metadata for torrent inspection."""

    info_span: tuple[int, int]
    name: bytes | None = None
    name_utf8: bytes | None = None
    length: int | None = None
    piece_length: int | None = None
    pieces_byte_length: int | None = None
    private: int | None = None
    files: list[TorrentInspectFileEntry] | None = None
    announce: bytes | None = None
    announce_list: list[object] | None = None
    comment: bytes | None = None
    creation_date: int | None = None


def _parse_bencode_int(data: bytes, pos: int) -> int:
    end = data.find(b"e", pos + 1)
    if end == -1:
        raise ValueError("Unterminated bencode integer")
    num_bytes = data[pos + 1 : end]
    if not num_bytes or num_bytes == b"-" or num_bytes == b"-0":
        raise ValueError("Invalid bencode integer")
    digits = num_bytes[1:] if num_bytes.startswith(b"-") else num_bytes
    if not digits.isdigit() or (len(digits) > 1 and digits.startswith(b"0")):
        raise ValueError("Malformed bencode integer")
    return end + 1


def _parse_bencode_bytes_span(data: bytes, pos: int) -> tuple[int, int, int]:
    colon = data.find(b":", pos)
    if colon == -1:
        raise ValueError("Missing bencode string length delimiter")
    length_bytes = data[pos:colon]
    if not length_bytes or not length_bytes.isdigit() or (len(length_bytes) > 1 and length_bytes.startswith(b"0")):
        raise ValueError("Invalid bencode string length")
    length = int(length_bytes)
    start = colon + 1
    end = start + length
    if end > len(data):
        raise ValueError("Truncated bencode byte string")
    return start, end, end


def _parse_bencode_list(data: bytes, pos: int, depth: int) -> int:
    if depth >= MAX_BENCODE_DEPTH:
        raise ValueError("Bencode nesting depth exceeded")
    pos += 1
    while pos < len(data) and data[pos] != 0x65:  # 'e'
        pos = _parse_bencode_value(data, pos, depth + 1)
    if pos >= len(data):
        raise ValueError("Unterminated bencode list")
    return pos + 1


def _parse_bencode_dict(data: bytes, pos: int, depth: int) -> int:
    if depth >= MAX_BENCODE_DEPTH:
        raise ValueError("Bencode nesting depth exceeded")
    pos += 1
    while pos < len(data) and data[pos] != 0x65:  # 'e'
        _, _, pos = _parse_bencode_bytes_span(data, pos)
        pos = _parse_bencode_value(data, pos, depth + 1)
    if pos >= len(data):
        raise ValueError("Unterminated bencode dict")
    return pos + 1


def _parse_bencode_value(data: bytes, pos: int, depth: int) -> int:
    if pos >= len(data):
        raise ValueError("Unexpected end of bencode payload")
    token = data[pos]
    if token == 0x69:  # 'i'
        return _parse_bencode_int(data, pos)
    if token == 0x6C:  # 'l'
        return _parse_bencode_list(data, pos, depth)
    if token == 0x64:  # 'd'
        return _parse_bencode_dict(data, pos, depth)
    if 0x30 <= token <= 0x39:  # '0'-'9'
        _, _, next_pos = _parse_bencode_bytes_span(data, pos)
        return next_pos
    raise ValueError("Invalid bencode token")


def find_bencoded_info_span(payload: bytes) -> tuple[int, int] | None:
    """
    Strictly validate a top-level bencoded dictionary with no trailing data and
    return the (start, end) byte span of its top-level `b"info"` dictionary, or None if absent.
    Raises ValueError on any malformed bencode structure, overflow, trailing bytes, or excessive depth.
    """
    if not payload or payload[0] != 0x64:  # 'd'
        raise ValueError("Bencode payload must start with a dictionary")

    info_span: tuple[int, int] | None = None
    pos = 1
    while pos < len(payload) and payload[pos] != 0x65:  # 'e'
        key_start, key_end, val_pos = _parse_bencode_bytes_span(payload, pos)
        if val_pos >= len(payload):
            raise ValueError("Missing value for bencode dict key")
        next_pos = _parse_bencode_value(payload, val_pos, depth=1)
        if payload[key_start:key_end] == b"info" and payload[val_pos] == 0x64:  # 'd'
            info_span = (val_pos, next_pos)
        pos = next_pos

    if pos != len(payload) - 1 or payload[pos] != 0x65:
        raise ValueError("Unterminated or trailing data in bencode torrent")

    return info_span


def _decode_bencode_int(data: bytes, pos: int) -> tuple[int, int]:
    next_pos = _parse_bencode_int(data, pos)
    return int(data[pos + 1 : next_pos - 1]), next_pos


def _decode_bencode_bytes(data: bytes, pos: int) -> tuple[bytes, int]:
    start, end, next_pos = _parse_bencode_bytes_span(data, pos)
    return data[start:end], next_pos


def _decode_bencode_list(data: bytes, pos: int, depth: int) -> tuple[list[object], int]:
    if depth >= MAX_BENCODE_DEPTH:
        raise ValueError("Bencode nesting depth exceeded")
    pos += 1
    items: list[object] = []
    while pos < len(data) and data[pos] != 0x65:  # 'e'
        value, pos = _decode_bencode_value(data, pos, depth + 1)
        items.append(value)
    if pos >= len(data):
        raise ValueError("Unterminated bencode list")
    return items, pos + 1


def _decode_bencode_dict(data: bytes, pos: int, depth: int) -> tuple[dict[bytes, object], int]:
    if depth >= MAX_BENCODE_DEPTH:
        raise ValueError("Bencode nesting depth exceeded")
    pos += 1
    mapping: dict[bytes, object] = {}
    while pos < len(data) and data[pos] != 0x65:  # 'e'
        key, pos = _decode_bencode_bytes(data, pos)
        if pos >= len(data):
            raise ValueError("Missing value for bencode dict key")
        value, pos = _decode_bencode_value(data, pos, depth + 1)
        mapping[key] = value
    if pos >= len(data):
        raise ValueError("Unterminated bencode dict")
    return mapping, pos + 1


def _decode_bencode_value(data: bytes, pos: int, depth: int) -> tuple[object, int]:
    if pos >= len(data):
        raise ValueError("Unexpected end of bencode payload")
    token = data[pos]
    if token == 0x69:  # 'i'
        return _decode_bencode_int(data, pos)
    if token == 0x6C:  # 'l'
        return _decode_bencode_list(data, pos, depth)
    if token == 0x64:  # 'd'
        return _decode_bencode_dict(data, pos, depth)
    if 0x30 <= token <= 0x39:  # '0'-'9'
        return _decode_bencode_bytes(data, pos)
    raise ValueError("Invalid bencode token")


def decode_bencode(payload: bytes) -> object:
    """
    Strictly decode a complete bencode payload with bounded nesting depth and no trailing bytes.
    Raises ValueError on malformed input or excessive depth.
    """
    if not payload:
        raise ValueError("Empty bencode payload")
    value, end_pos = _decode_bencode_value(payload, 0, depth=0)
    if end_pos != len(payload):
        raise ValueError("Trailing data in bencode payload")
    return value


def _parse_path_spans_list(data: bytes, pos: int, depth: int) -> tuple[tuple[tuple[int, int], ...], int]:
    if depth >= MAX_BENCODE_DEPTH:
        raise ValueError("Bencode nesting depth exceeded")
    pos += 1
    spans: list[tuple[int, int]] = []
    while pos < len(data) and data[pos] != 0x65:  # 'e'
        if 0x30 <= data[pos] <= 0x39:
            start, end, pos = _parse_bencode_bytes_span(data, pos)
            spans.append((start, end))
        else:
            pos = _parse_bencode_value(data, pos, depth + 1)
    if pos >= len(data):
        raise ValueError("Unterminated bencode list")
    return tuple(spans), pos + 1


def _parse_file_dict_entry(data: bytes, pos: int, depth: int) -> tuple[TorrentInspectFileEntry | None, int]:
    if depth >= MAX_BENCODE_DEPTH:
        raise ValueError("Bencode nesting depth exceeded")
    pos += 1
    size = 0
    path_spans: tuple[tuple[int, int], ...] | None = None
    path_utf8_spans: tuple[tuple[int, int], ...] | None = None

    while pos < len(data) and data[pos] != 0x65:  # 'e'
        k_start, k_end, val_pos = _parse_bencode_bytes_span(data, pos)
        if val_pos >= len(data):
            raise ValueError("Missing value for bencode dict key")
        key = data[k_start:k_end]
        token = data[val_pos]
        if key == b"length" and token == 0x69:
            raw_len, pos = _decode_bencode_int(data, val_pos)
            if raw_len >= 0:
                size = raw_len
        elif key == b"path.utf-8" and token == 0x6C:
            path_utf8_spans, pos = _parse_path_spans_list(data, val_pos, depth + 1)
        elif key == b"path" and token == 0x6C:
            path_spans, pos = _parse_path_spans_list(data, val_pos, depth + 1)
        else:
            pos = _parse_bencode_value(data, val_pos, depth + 1)

    if pos >= len(data):
        raise ValueError("Unterminated bencode dict")
    chosen = path_utf8_spans if path_utf8_spans else path_spans
    entry = TorrentInspectFileEntry(size=size, path_spans=chosen) if chosen is not None else None
    return entry, pos + 1


def _parse_files_list(data: bytes, pos: int, depth: int) -> tuple[list[TorrentInspectFileEntry], int]:
    if depth >= MAX_BENCODE_DEPTH:
        raise ValueError("Bencode nesting depth exceeded")
    pos += 1
    entries: list[TorrentInspectFileEntry] = []
    while pos < len(data) and data[pos] != 0x65:  # 'e'
        if data[pos] == 0x64:  # 'd'
            entry, pos = _parse_file_dict_entry(data, pos, depth + 1)
            if entry is not None:
                entries.append(entry)
        else:
            pos = _parse_bencode_value(data, pos, depth + 1)
    if pos >= len(data):
        raise ValueError("Unterminated bencode list")
    return entries, pos + 1


def _parse_info_dict_selective(data: bytes, pos: int, depth: int) -> tuple[dict[str, object], int]:
    if depth >= MAX_BENCODE_DEPTH:
        raise ValueError("Bencode nesting depth exceeded")
    pos += 1
    fields: dict[str, object] = {}

    while pos < len(data) and data[pos] != 0x65:  # 'e'
        k_start, k_end, val_pos = _parse_bencode_bytes_span(data, pos)
        if val_pos >= len(data):
            raise ValueError("Missing value for bencode dict key")
        key = data[k_start:k_end]
        pos = _parse_info_field(data, key, val_pos, depth + 1, fields)

    if pos >= len(data):
        raise ValueError("Unterminated bencode dict")
    return fields, pos + 1


def _parse_info_field(
    data: bytes,
    key: bytes,
    val_pos: int,
    depth: int,
    fields: dict[str, object],
) -> int:
    token = data[val_pos]
    if key == b"pieces" and 0x30 <= token <= 0x39:
        start, end, next_pos = _parse_bencode_bytes_span(data, val_pos)
        fields["pieces_byte_length"] = end - start
        return next_pos
    if key == b"files" and token == 0x6C:
        files, next_pos = _parse_files_list(data, val_pos, depth)
        fields["files"] = files
        return next_pos
    if key in (b"name", b"name.utf-8") and 0x30 <= token <= 0x39:
        val_bytes, next_pos = _decode_bencode_bytes(data, val_pos)
        fields["name_utf8" if key == b"name.utf-8" else "name"] = val_bytes
        return next_pos
    if key in (b"length", b"piece length", b"private") and token == 0x69:
        val_int, next_pos = _decode_bencode_int(data, val_pos)
        field_name = "piece_length" if key == b"piece length" else key.decode("ascii")
        fields[field_name] = val_int
        return next_pos
    return _parse_bencode_value(data, val_pos, depth)


def _parse_top_level_field(
    data: bytes,
    key: bytes,
    val_pos: int,
    top_fields: dict[str, object],
) -> int:
    token = data[val_pos]
    if key == b"info" and token == 0x64:
        info_fields, next_pos = _parse_info_dict_selective(data, val_pos, depth=1)
        top_fields["info_span"] = (val_pos, next_pos)
        top_fields["info_fields"] = info_fields
        return next_pos
    if key in (b"announce", b"comment") and 0x30 <= token <= 0x39:
        val_bytes, next_pos = _decode_bencode_bytes(data, val_pos)
        top_fields[key.decode("ascii")] = val_bytes
        return next_pos
    if key == b"announce-list" and token == 0x6C:
        val_list, next_pos = _decode_bencode_list(data, val_pos, depth=1)
        top_fields["announce_list"] = val_list
        return next_pos
    if key == b"creation date" and token == 0x69:
        val_int, next_pos = _decode_bencode_int(data, val_pos)
        top_fields["creation_date"] = val_int
        return next_pos
    return _parse_bencode_value(data, val_pos, depth=1)


def parse_torrent_for_inspection(payload: bytes) -> TorrentInspectParsed | None:
    """
    Strictly validate a top-level bencoded torrent dictionary in a single pass,
    extracting only the fields needed for inspection without copying `b"pieces"`.
    Returns TorrentInspectParsed, or None if the top-level `b"info"` dict is absent.
    Raises ValueError on malformed bencode, excessive nesting depth, or trailing bytes.
    """
    if not payload or payload[0] != 0x64:  # 'd'
        raise ValueError("Bencode payload must start with a dictionary")

    top_fields: dict[str, object] = {}
    pos = 1
    while pos < len(payload) and payload[pos] != 0x65:  # 'e'
        k_start, k_end, val_pos = _parse_bencode_bytes_span(payload, pos)
        if val_pos >= len(payload):
            raise ValueError("Missing value for bencode dict key")
        pos = _parse_top_level_field(payload, payload[k_start:k_end], val_pos, top_fields)

    if pos != len(payload) - 1 or payload[pos] != 0x65:
        raise ValueError("Unterminated or trailing data in bencode torrent")

    info_span = top_fields.get("info_span")
    info_fields = top_fields.get("info_fields")
    if not isinstance(info_span, tuple) or not isinstance(info_fields, dict):
        return None

    announce_raw = top_fields.get("announce")
    announce_list_raw = top_fields.get("announce_list")
    comment_raw = top_fields.get("comment")
    creation_date_raw = top_fields.get("creation_date")

    return TorrentInspectParsed(
        info_span=info_span,
        name=info_fields.get("name"),
        name_utf8=info_fields.get("name_utf8"),
        length=info_fields.get("length"),
        piece_length=info_fields.get("piece_length"),
        pieces_byte_length=info_fields.get("pieces_byte_length"),
        private=info_fields.get("private"),
        files=info_fields.get("files"),
        announce=announce_raw if isinstance(announce_raw, bytes) else None,
        announce_list=announce_list_raw if isinstance(announce_list_raw, list) else None,
        comment=comment_raw if isinstance(comment_raw, bytes) else None,
        creation_date=creation_date_raw if isinstance(creation_date_raw, int) else None,
    )
