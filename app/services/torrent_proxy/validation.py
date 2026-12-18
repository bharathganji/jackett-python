import hashlib
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

import httpx

from app.config import Settings, get_settings
from app.services.bencode import find_bencoded_info_span
from app.services.cpu_pool import run_in_cpu_pool_with_fallback
from app.services.utils import sanitize_http_url

MAX_REDIRECT_HOPS = 3
MAX_FILENAME_LENGTH = 180
MAX_INSPECT_FILES = 500
STREAM_CHUNK_SIZE = 65536
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_ENCODED_TRAVERSAL_RE = re.compile(r"%(?:2e|2f|5c|3b|00)", re.IGNORECASE)
SUSPICIOUS_EXTENSIONS = frozenset(
    {
        ".exe",
        ".bat",
        ".scr",
        ".lnk",
        ".msi",
        ".vbs",
        ".ps1",
        ".cmd",
        ".com",
        ".pif",
        ".jar",
        ".sh",
    }
)
_REJECTED_MEDIA_TYPES = frozenset(
    {
        "application/json",
        "application/xml",
        "application/xhtml+xml",
        "application/javascript",
        "application/problem+json",
        "application/problem+xml",
    }
)


@dataclass(frozen=True)
class TorrentFetchResult:
    """Typed result for buffered Jackett torrent fetches: either .torrent bytes or a resolved magnet URI."""

    torrent_bytes: bytes | None = None
    magnet_uri: str | None = None
    info_span: tuple[int, int] | None = None
    info_hash: str | None = None


@dataclass(frozen=True)
class TorrentStreamResult:
    """Typed result for streamed Jackett torrent fetches: either a byte stream or a resolved magnet URI."""

    stream: AsyncIterator[bytes] | None = None
    magnet_uri: str | None = None


class TorrentUrlValidationError(ValueError):
    """Raised when a torrent URL fails syntax or Jackett origin SSRF validation."""


class TorrentTooLargeError(ValueError):
    """Raised when a fetched .torrent payload exceeds the configured size limit."""


class TorrentTimeoutError(TimeoutError):
    """Raised when fetching a .torrent file from Jackett times out."""


class TorrentFetchError(RuntimeError):
    """Raised when fetching a .torrent file from Jackett fails upstream."""


def _extract_origin(raw_url: str) -> tuple[str, str, int]:
    """Return normalized (scheme, hostname, effective_port) or raise TorrentUrlValidationError."""
    sanitized = sanitize_http_url(raw_url)
    if sanitized is None:
        raise TorrentUrlValidationError("URL must be a valid http or https URL")

    parsed = urlsplit(sanitized)
    if parsed.username is not None or parsed.password is not None:
        raise TorrentUrlValidationError("URL must not contain embedded credentials")

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise TorrentUrlValidationError("URL must include a valid hostname")

    scheme = parsed.scheme.lower()
    try:
        port = parsed.port
    except ValueError as exc:
        raise TorrentUrlValidationError("URL contains an invalid port") from exc

    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    return scheme, hostname, effective_port


def _build_required_dl_prefix(jackett_api_url: str) -> str:
    """Return the normalized '<jackett_base_path>/dl/' prefix derived from JACKETT_API_URL."""
    sanitized_base = sanitize_http_url(jackett_api_url)
    if sanitized_base is None:
        raise TorrentUrlValidationError("Jackett API URL is not valid")
    base_path = urlsplit(sanitized_base).path.rstrip("/")
    return f"{base_path}/dl/"


def _validate_torrent_path(raw_path: str, required_prefix: str) -> None:
    """Reject traversal, semicolons, encoded separators, backslashes, control chars, and non-/dl/ paths."""
    if (
        "\\" in raw_path
        or ";" in raw_path
        or _CONTROL_CHARS_RE.search(raw_path)
        or _ENCODED_TRAVERSAL_RE.search(raw_path)
    ):
        raise TorrentUrlValidationError("Torrent URL path contains disallowed characters or encoding")

    if ".." in raw_path.split("/"):
        raise TorrentUrlValidationError("Torrent URL path must not contain dot-segment traversal")

    decoded_path = unquote(raw_path)
    if (
        "\\" in decoded_path
        or ";" in decoded_path
        or _CONTROL_CHARS_RE.search(decoded_path)
        or ".." in decoded_path.split("/")
    ):
        raise TorrentUrlValidationError("Torrent URL path contains disallowed traversal or control characters")

    if not raw_path.startswith(required_prefix):
        raise TorrentUrlValidationError("Torrent URL path must be under the configured Jackett /dl/ endpoint")


def _extract_httpx_origin(parsed_url: httpx.URL) -> tuple[str, str, int]:
    """Extract normalized (scheme, host, effective_port) from httpx.URL and reject embedded credentials."""
    if parsed_url.username or parsed_url.password:
        raise TorrentUrlValidationError("URL must not contain embedded credentials")
    scheme = parsed_url.scheme.lower()
    host = (parsed_url.host or "").lower()
    if scheme not in ("http", "https") or not host:
        raise TorrentUrlValidationError("URL must be a valid http or https URL")
    port = parsed_url.port
    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    return scheme, host, effective_port


def validate_jackett_torrent_url(url: str, jackett_api_url: str) -> str:
    """
    Validate that url is an HTTP(S) URL matching the configured JACKETT_API_URL
    scheme, hostname, effective port, and normalized '<base_path>/dl/' path prefix to prevent SSRF.
    Uses both urlsplit and httpx.URL so the exact RFC 3986 path sent by httpx is validated and returned.
    """
    if not jackett_api_url or not jackett_api_url.strip():
        raise TorrentUrlValidationError("Jackett API URL is not configured")

    expected_origin = _extract_origin(jackett_api_url)
    candidate_origin = _extract_origin(url)
    if candidate_origin != expected_origin:
        raise TorrentUrlValidationError("Torrent URL does not match configured Jackett origin")

    sanitized = sanitize_http_url(url)
    assert sanitized is not None

    required_prefix = _build_required_dl_prefix(jackett_api_url)
    _validate_torrent_path(urlsplit(sanitized).path, required_prefix)

    try:
        parsed_httpx = httpx.URL(sanitized)
    except httpx.InvalidURL as exc:
        raise TorrentUrlValidationError("URL is not a valid HTTP URL") from exc

    if _extract_httpx_origin(parsed_httpx) != expected_origin:
        raise TorrentUrlValidationError("Torrent URL does not match configured Jackett origin")

    try:
        raw_httpx_path = parsed_httpx.raw_path.decode("ascii").split("?", 1)[0]
    except UnicodeDecodeError as exc:
        raise TorrentUrlValidationError("Torrent URL path contains invalid non-ASCII bytes") from exc

    _validate_torrent_path(raw_httpx_path, required_prefix)
    _validate_torrent_path(parsed_httpx.path, required_prefix)
    return str(parsed_httpx)


def sanitize_torrent_filename(filename: str | None) -> str:
    """Return a safe ASCII attachment filename guaranteed to end with .torrent."""
    if not filename:
        return "download.torrent"

    cleaned = _CONTROL_CHARS_RE.sub("", filename).strip()
    cleaned = cleaned.replace("/", " ").replace("\\", " ")
    cleaned = _SAFE_FILENAME_RE.sub("_", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" ._-")

    if cleaned.lower().endswith(".torrent"):
        cleaned = cleaned[:-8].strip(" ._-")

    if not cleaned:
        cleaned = "download"

    max_stem = MAX_FILENAME_LENGTH - len(".torrent")
    return f"{cleaned[:max_stem].rstrip(' ._-') or 'download'}.torrent"


def _validate_torrent_content_type(response: httpx.Response) -> None:
    """Reject obviously non-torrent Content-Type headers while allowing binary or omitted types."""
    raw_content_type = response.headers.get("content-type", "")
    media_type = raw_content_type.split(";", 1)[0].strip().lower()
    if not media_type:
        return

    if (
        media_type.startswith("text/")
        or media_type in _REJECTED_MEDIA_TYPES
        or media_type.endswith("+json")
        or media_type.endswith("+xml")
    ):
        raise TorrentFetchError(f"Upstream Jackett returned non-torrent content type: {media_type}")


def validate_bencoded_torrent(payload: bytes) -> tuple[int, int]:
    """
    Validate that payload is a complete bencoded dictionary containing a top-level 'info' dictionary
    and return its validated (start, end) byte span.
    """
    try:
        info_span = find_bencoded_info_span(payload)
    except ValueError as exc:
        raise TorrentFetchError("Upstream Jackett response is not a valid .torrent file") from exc

    if info_span is None:
        raise TorrentFetchError("Upstream Jackett response is missing a valid torrent info dictionary")
    return info_span


def _validate_torrent_payload_worker(
    payload: bytes,
    compute_infohash: bool = False,
) -> tuple[tuple[int, int], str | None]:
    """Top-level picklable worker validating a .torrent payload and optionally computing SHA-1 infohash."""
    info_span = validate_bencoded_torrent(payload)
    info_hash: str | None = None
    if compute_infohash:
        start, end = info_span
        info_hash = hashlib.sha1(memoryview(payload)[start:end], usedforsecurity=False).hexdigest().lower()
    return info_span, info_hash


async def _validate_torrent_payload_offloaded(
    payload: bytes,
    *,
    compute_infohash: bool = False,
    settings: Settings | None = None,
) -> tuple[tuple[int, int], str | None]:
    current = settings or get_settings()
    if current.TORZNAB_XML_PARSE_WORKERS > 0 and len(payload) >= current.TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES:
        return await run_in_cpu_pool_with_fallback(
            _validate_torrent_payload_worker,
            payload,
            compute_infohash,
            settings=current,
        )
    return _validate_torrent_payload_worker(payload, compute_infohash)
