import asyncio
import hashlib
import posixpath
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx

from app.config import Settings, get_settings
from app.services.bencode import TorrentInspectFileEntry, parse_torrent_for_inspection
from app.services.cpu_pool import run_in_cpu_pool_with_fallback
from app.services.download_helpers import extract_magnet_infohash
from app.services.torrent_proxy.fetch import fetch_jackett_torrent
from app.services.torrent_proxy.inspect_cache import (
    make_torrent_inspect_cache_key,
    run_single_flight_torrent_inspect,
)
from app.services.torrent_proxy.validation import (
    _CONTROL_CHARS_RE,
    MAX_INSPECT_FILES,
    SUSPICIOUS_EXTENSIONS,
    TorrentFetchError,
    validate_jackett_torrent_url,
)


def _decode_bencode_text(raw: object) -> str | None:
    if not isinstance(raw, bytes):
        return None
    text = _CONTROL_CHARS_RE.sub("", raw.decode("utf-8", errors="replace")).strip()
    return text or None


def _redact_tracker_text(raw_text: str) -> str | None:
    cleaned = _CONTROL_CHARS_RE.sub("", raw_text).strip()
    if not cleaned:
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not scheme or not host:
        return None
    formatted_host = f"[{host}]" if ":" in host else host
    return f"{scheme}://{formatted_host}"


def _redact_tracker_url(raw: object) -> str | None:
    if isinstance(raw, str):
        return _redact_tracker_text(raw)
    text = _decode_bencode_text(raw)
    if not text:
        return None
    return _redact_tracker_text(text)


def _extract_redacted_trackers_from_fields(
    announce: bytes | None,
    announce_list: list[object] | None,
) -> list[str]:
    trackers: set[str] = set()
    primary = _redact_tracker_url(announce)
    if primary:
        trackers.add(primary)

    if isinstance(announce_list, list):
        for tier in announce_list:
            if isinstance(tier, list):
                for entry in tier:
                    redacted = _redact_tracker_url(entry)
                    if redacted:
                        trackers.add(redacted)
            else:
                redacted = _redact_tracker_url(tier)
                if redacted:
                    trackers.add(redacted)
    return sorted(trackers)


def _extract_magnet_trackers(raw_trackers: list[str]) -> list[str]:
    trackers: set[str] = set()
    for entry in raw_trackers:
        redacted = _redact_tracker_url(entry)
        if redacted:
            trackers.add(redacted)
    return sorted(trackers)


def _extract_file_extension(path: str) -> str:
    basename = path.rsplit("/", 1)[-1]
    _, ext = posixpath.splitext(basename)
    return ext.lower() if ext else "(none)"


def _clean_segment_span(payload: bytes, start: int, end: int) -> str:
    text = _CONTROL_CHARS_RE.sub("", payload[start:end].decode("utf-8", errors="replace")).strip()
    if not text:
        return ""
    return text.replace("\\", "/").strip("/")


def _last_non_empty_segment(payload: bytes, spans: tuple[tuple[int, int], ...]) -> str | None:
    for start, end in reversed(spans):
        cleaned = _clean_segment_span(payload, start, end)
        if cleaned:
            return cleaned
    return None


def _join_normalized_path(payload: bytes, spans: tuple[tuple[int, int], ...]) -> str:
    parts: list[str] = []
    for start, end in spans:
        cleaned = _clean_segment_span(payload, start, end)
        if cleaned:
            parts.append(cleaned)
    return "/".join(parts)


def _format_extensions_summary(ext_stats: dict[str, list[int]]) -> list[dict[str, Any]]:
    return [
        {"extension": ext, "count": stats[0], "size": stats[1]}
        for ext, stats in sorted(ext_stats.items(), key=lambda kv: (-kv[1][1], -kv[1][0], kv[0]))
    ]


def _summarize_multifile_spans(
    payload: bytes,
    entries: list[TorrentInspectFileEntry],
) -> tuple[int, int, bool, list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    total_files = 0
    total_size = 0
    ext_stats: dict[str, list[int]] = {}
    suspicious_files: list[str] = []
    bounded_files: list[dict[str, Any]] = []

    for file_index, entry in enumerate(entries):
        last_seg = _last_non_empty_segment(payload, entry.path_spans)
        if last_seg is None:
            continue
        total_files += 1
        size = entry.size
        total_size += size
        ext = _extract_file_extension(last_seg)
        bucket = ext_stats.get(ext)
        if bucket is None:
            ext_stats[ext] = [1, size]
        else:
            bucket[0] += 1
            bucket[1] += size

        need_bounded = total_files <= MAX_INSPECT_FILES
        need_suspicious = ext in SUSPICIOUS_EXTENSIONS and len(suspicious_files) < MAX_INSPECT_FILES
        if need_bounded or need_suspicious:
            full_path = _join_normalized_path(payload, entry.path_spans)
            if need_bounded:
                bounded_files.append({"index": file_index, "path": full_path, "size": size})
            if need_suspicious:
                suspicious_files.append(full_path)

    return (
        total_size,
        total_files,
        total_files > MAX_INSPECT_FILES,
        bounded_files,
        _format_extensions_summary(ext_stats),
        suspicious_files,
    )


def _summarize_single_file(
    name: str,
    size: int,
) -> tuple[int, int, bool, list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    ext = _extract_file_extension(name)
    suspicious_files = [name] if ext in SUSPICIOUS_EXTENSIONS else []
    return (
        size,
        1,
        False,
        [{"index": 0, "path": name, "size": size}],
        [{"extension": ext, "count": 1, "size": size}],
        suspicious_files,
    )


def inspect_torrent_bytes(payload: bytes) -> dict[str, Any]:
    """Decode validated .torrent bytes in a single selective pass into bounded file-tree and metadata output."""
    try:
        parsed = parse_torrent_for_inspection(payload)
    except ValueError as exc:
        raise TorrentFetchError("Upstream Jackett response is not a valid .torrent file") from exc

    if parsed is None:
        raise TorrentFetchError("Upstream Jackett response is missing a valid torrent info dictionary")

    start, end = parsed.info_span
    info_hash = hashlib.sha1(memoryview(payload)[start:end], usedforsecurity=False).hexdigest().lower()
    name = _decode_bencode_text(parsed.name_utf8 or parsed.name) or "Unknown"

    if parsed.files is not None:
        total_size, total_files, truncated, files, extensions, suspicious_files = _summarize_multifile_spans(
            payload, parsed.files
        )
    else:
        single_size = parsed.length if parsed.length is not None and parsed.length >= 0 else 0
        total_size, total_files, truncated, files, extensions, suspicious_files = _summarize_single_file(
            name, single_size
        )

    piece_length = parsed.piece_length if parsed.piece_length is not None and parsed.piece_length > 0 else None
    piece_count = (
        parsed.pieces_byte_length // 20
        if parsed.pieces_byte_length is not None and parsed.pieces_byte_length >= 20
        else None
    )
    creation_date = parsed.creation_date if parsed.creation_date is not None and parsed.creation_date > 0 else None
    is_private = parsed.private == 1

    return {
        "source": "torrent",
        "name": name,
        "total_size": total_size,
        "total_files": total_files,
        "truncated": truncated,
        "files": files,
        "extensions": extensions,
        "suspicious_files": suspicious_files,
        "is_private": is_private,
        "comment": _decode_bencode_text(parsed.comment),
        "creation_date": creation_date,
        "piece_length": piece_length,
        "piece_count": piece_count,
        "trackers": _extract_redacted_trackers_from_fields(parsed.announce, parsed.announce_list),
        "info_hash": info_hash,
    }


def inspect_magnet_uri(magnet_uri: str) -> dict[str, Any]:
    """Return structured inspection metadata for a URL that resolved to a magnet: redirect."""
    parsed = urlsplit(magnet_uri)
    params = parse_qs(parsed.query)
    raw_dn = params.get("dn", [None])[0]
    name = _CONTROL_CHARS_RE.sub("", raw_dn).strip() if isinstance(raw_dn, str) and raw_dn.strip() else None
    trackers = _extract_magnet_trackers(params.get("tr", []))

    return {
        "source": "magnet",
        "name": name,
        "total_size": 0,
        "total_files": 0,
        "truncated": False,
        "files": [],
        "extensions": [],
        "suspicious_files": [],
        "is_private": False,
        "comment": None,
        "creation_date": None,
        "piece_length": None,
        "piece_count": None,
        "trackers": trackers,
        "info_hash": extract_magnet_infohash(magnet_uri),
    }


async def inspect_jackett_torrent(
    url: str,
    *,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Fetch a Jackett .torrent (or magnet redirect) and validate/inspect it with TTL caching and coalescing."""
    current = settings or get_settings()
    validated_url = validate_jackett_torrent_url(url, current.JACKETT_API_URL)
    cache_key = make_torrent_inspect_cache_key(validated_url)

    async def _fetch_and_inspect() -> dict[str, Any]:
        fetched = await fetch_jackett_torrent(
            validated_url,
            settings=current,
            http_client=http_client,
            validate_bencode=False,
        )
        if fetched.magnet_uri is not None:
            return inspect_magnet_uri(fetched.magnet_uri)
        assert fetched.torrent_bytes is not None
        payload = fetched.torrent_bytes
        if current.TORZNAB_XML_PARSE_WORKERS > 0 and len(payload) >= current.TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES:
            return await run_in_cpu_pool_with_fallback(inspect_torrent_bytes, payload, settings=current)
        return await asyncio.to_thread(inspect_torrent_bytes, payload)

    return await run_single_flight_torrent_inspect(cache_key, _fetch_and_inspect, settings=current)
