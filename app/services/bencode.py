MAX_BENCODE_DEPTH = 64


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
