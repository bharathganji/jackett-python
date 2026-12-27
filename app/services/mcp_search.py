"""Dedicated non-SSE search aggregation, indexer listing, and torrent inspection service for MCP."""

import asyncio
import json
import logging
import time
from typing import Any, Literal

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.api.indexers import (
    AuthError,
    _format_single_line_text,
    ensure_jackett_auth_and_indexers,
    load_detailed_indexers,
)
from app.api.routes import IndexerStatusItem
from app.api.security import (
    _validate_and_deduplicate_indexer_ids,
    _validate_categories,
    _validate_query,
    _validate_structured_search_params,
)
from app.api.streaming import managed_indexer_tasks
from app.config import Settings, get_settings
from app.services.cache import (
    build_search_cache_key,
    get_search_results_from_cache,
    set_search_results_in_cache,
)
from app.services.http_client import sanitize_error_text
from app.services.mcp_serializer import (
    _is_internal_or_secret_url,
    resolve_inspect_token,
    serialize_mcp_result,
)
from app.services.resilience import CircuitBreaker
from app.services.resilience import circuit_breaker as default_circuit_breaker
from app.services.torrent_proxy.inspect import inspect_jackett_torrent, inspect_magnet_uri
from app.services.torrent_proxy.validation import (
    TorrentFetchError,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    validate_jackett_torrent_url,
)
from app.services.torznab import StructuredSearchParams
from app.services.utils import ResultDeduplicator, sanitize_magnet_uri

logger = logging.getLogger(__name__)


class McpIndexerListOutput(BaseModel):
    """Structured read-only response for the list_indexers MCP tool."""

    model_config = ConfigDict(extra="forbid")

    indexers: list[IndexerStatusItem]
    total: int = Field(ge=0)


class McpSearchResultItem(BaseModel):
    """Public, secret-scrubbed torrent search result returned by search_torrents."""

    model_config = ConfigDict(extra="forbid")

    Title: str | None = None
    Size: int | None = None
    Seeders: int | None = None
    Leechers: int | None = None
    InfoHash: str | None = None
    IndexerId: str | None = None
    Year: int | None = None
    PublishDate: str | None = None
    Category: list[int] | None = None
    CategoryDesc: str | None = None
    Grabs: int | None = None
    DownloadVolumeFactor: float | None = None
    UploadVolumeFactor: float | None = None
    Imdb: str | None = None
    TMDb: int | None = None
    TVDBId: int | None = None
    Files: int | None = None
    MinimumRatio: float | None = None
    MinimumSeedTime: int | None = None
    TrackerType: str | None = None
    Link: str | None = None
    MagnetUri: str | None = None
    Details: str | None = None
    Poster: str | None = None
    Description: str | None = None
    inspect_token: str | None = None


class McpSearchOutput(BaseModel):
    """Structured response for the search_torrents MCP tool."""

    model_config = ConfigDict(extra="forbid")

    results: list[McpSearchResultItem]
    total_returned: int = Field(ge=0)
    total_found: int = Field(ge=0)
    truncated: bool = False
    cached: bool = False
    completed_indexers: list[str]
    failed_indexers: list[str]
    indexer_errors: dict[str, str] = Field(default_factory=dict)


class McpInspectFileItem(BaseModel):
    """Single file entry inside an inspected torrent."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    path: str
    size: int = Field(ge=0)


class McpInspectExtensionItem(BaseModel):
    """Aggregated extension statistics inside an inspected torrent."""

    model_config = ConfigDict(extra="forbid")

    extension: str
    count: int = Field(ge=0)
    size: int = Field(ge=0)


class McpInspectOutput(BaseModel):
    """Structured response for the inspect_torrent MCP tool."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["torrent", "magnet"]
    name: str | None = None
    total_size: int = Field(ge=0)
    total_files: int = Field(ge=0)
    truncated: bool = False
    files: list[McpInspectFileItem]
    extensions: list[McpInspectExtensionItem]
    suspicious_files: list[str]
    is_private: bool = False
    comment: str | None = None
    creation_date: int | None = None
    piece_length: int | None = None
    piece_count: int | None = None
    trackers: list[str]
    info_hash: str | None = None


def _safe_error(message: str, settings: Settings) -> str:
    return (
        sanitize_error_text(
            _format_single_line_text(message, settings=settings),
            api_key=settings.API_KEY,
            base_url=settings.JACKETT_API_URL.rstrip("/"),
            settings=settings,
        )
        or "Request failed"
    )


def _sanitize_indexer_item(raw_indexer: dict[str, Any], settings: Settings) -> dict[str, Any]:
    cleaned = dict(raw_indexer)
    site_link = cleaned.get("site_link")
    if isinstance(site_link, str) and _is_internal_or_secret_url(site_link, settings.JACKETT_API_URL):
        cleaned["site_link"] = ""
    last_error = cleaned.get("last_error")
    if isinstance(last_error, str) and last_error:
        cleaned["last_error"] = _safe_error(last_error, settings)
    description = cleaned.get("description")
    if isinstance(description, str) and description:
        cleaned["description"] = _safe_error(description, settings)
    return cleaned


async def mcp_list_indexers(
    *,
    settings: Settings | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> McpIndexerListOutput:
    """
    List configured indexers with categories, subcategories, tags, search capabilities,
    and live circuit breaker status. Always enforces refresh=False.
    """
    current = settings or get_settings()
    active_cb = circuit_breaker if circuit_breaker is not None else default_circuit_breaker

    try:
        detailed_indexers = await load_detailed_indexers(refresh=False, settings=current)
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else "Failed to load indexers"
        raise RuntimeError(_safe_error(detail, current)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("MCP list_indexers failed (%s)", type(exc).__name__)
        raise RuntimeError("Failed to load configured indexers") from exc

    items = [
        IndexerStatusItem.model_validate(
            {
                **_sanitize_indexer_item(dict(indexer), current),
                **active_cb.get_status(indexer["id"]),
            }
        )
        for indexer in detailed_indexers
    ]
    return McpIndexerListOutput(indexers=items, total=len(items))


def _resolve_mcp_limit(limit: int | None, settings: Settings) -> int:
    if limit is None:
        return settings.MCP_SEARCH_DEFAULT_LIMIT
    if limit < 1 or limit > settings.MCP_SEARCH_MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {settings.MCP_SEARCH_MAX_LIMIT}")
    return limit


def _validate_mcp_search_inputs(
    *,
    query: str,
    indexer_ids: list[str] | None,
    categories: list[str] | None,
    search_type: str | None,
    imdb_id: str | None,
    tmdb_id: str | None,
    tvdb_id: str | None,
    season: int | None,
    episode: int | None,
    year: int | None,
    limit: int | None,
    settings: Settings,
) -> tuple[str, list[str] | None, list[str] | None, StructuredSearchParams, int]:
    effective_limit = _resolve_mcp_limit(limit, settings)
    try:
        validated_structured = _validate_structured_search_params(
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
            episode=episode,
            year=year,
        )
        validated_categories = _validate_categories(categories)
        validated_query = _validate_query(
            query,
            max_length=settings.MAX_QUERY_LENGTH,
            allow_empty=validated_structured.has_media_id or bool(validated_categories),
        )
        validated_indexers = (
            _validate_and_deduplicate_indexer_ids(indexer_ids, max_ids=settings.MCP_MAX_INDEXER_IDS)
            if indexer_ids is not None
            else None
        )
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else "Invalid search parameters"
        raise ValueError(_safe_error(detail, settings)) from exc

    return validated_query, validated_indexers, validated_categories, validated_structured, effective_limit


def _decode_framed_entry(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, tuple) or len(entry) != 2:
        return None
    _, frame = entry
    if not isinstance(frame, bytes):
        return None
    raw = frame.strip()
    if raw.startswith(b"data:"):
        raw = raw[5:].strip()
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return decoded if isinstance(decoded, dict) else None


def _extract_raw_dicts_from_queue_item(item: dict[str, Any]) -> list[dict[str, Any]]:
    item_type = item.get("type")
    data = item.get("data")
    if item_type == "result" and isinstance(data, dict):
        return [data]
    if item_type == "result_batch" and isinstance(data, list):
        return [entry for entry in data if isinstance(entry, dict)]
    if item_type == "framed_result_batch" and isinstance(data, list):
        decoded = [_decode_framed_entry(entry) for entry in data]
        return [entry for entry in decoded if entry is not None]
    return []


def _sort_key_for_result(item: dict[str, Any]) -> tuple[int, int, str]:
    raw_seeders = item.get("Seeders")
    seeders = int(raw_seeders) if isinstance(raw_seeders, (int, float)) else -1
    raw_size = item.get("Size")
    size = int(raw_size) if isinstance(raw_size, (int, float)) else -1
    title = str(item.get("Title") or "")
    return (-seeders, -size, title.lower())


def _process_mcp_queue_item(
    item: dict[str, Any],
    *,
    deduplicator: ResultDeduplicator | None,
    collected: list[dict[str, Any]],
    completed_indexers: set[str],
    failed_indexers: set[str],
    indexer_errors: dict[str, str],
    settings: Settings,
) -> None:
    item_type = item.get("type")
    indexer_id = str(item.get("indexer_id", ""))
    if item_type in ("result", "result_batch", "framed_result_batch"):
        for raw_entry in _extract_raw_dicts_from_queue_item(item):
            if deduplicator is not None and deduplicator.is_duplicate(raw_entry):
                continue
            serialized = serialize_mcp_result(raw_entry, indexer_id=indexer_id, settings=settings)
            collected.append(serialized)
        return

    if item_type == "indexer_complete":
        completed_indexers.add(indexer_id)
    elif item_type == "indexer_error":
        failed_indexers.add(indexer_id)
        err_payload = item.get("data")
        raw_err = str(err_payload.get("error", "Upstream indexer error")) if isinstance(err_payload, dict) else "Error"
        indexer_errors[indexer_id] = _safe_error(raw_err, settings)


async def _collect_queue_results(
    result_queue: asyncio.Queue[dict[str, Any]],
    target_indexers: list[str],
    *,
    deduplicator: ResultDeduplicator | None,
    deadline_seconds: float,
    settings: Settings,
) -> tuple[list[dict[str, Any]], set[str], set[str], dict[str, str]]:
    collected: list[dict[str, Any]] = []
    completed: set[str] = set()
    failed: set[str] = set()
    indexer_errors: dict[str, str] = {}
    total_indexers = len(target_indexers)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, deadline_seconds)

    while len(completed) + len(failed) < total_indexers:
        remaining = deadline - loop.time()
        if remaining <= 0.0:
            break
        try:
            item = await asyncio.wait_for(result_queue.get(), timeout=remaining)
        except TimeoutError:
            break
        _process_mcp_queue_item(
            item,
            deduplicator=deduplicator,
            collected=collected,
            completed_indexers=completed,
            failed_indexers=failed,
            indexer_errors=indexer_errors,
            settings=settings,
        )

    for idx_id in target_indexers:
        if idx_id not in completed and idx_id not in failed:
            failed.add(idx_id)
            indexer_errors[idx_id] = "Timeout"

    return collected, completed, failed, indexer_errors


def _build_output_from_cached(cached_payload: dict[str, Any], limit: int) -> McpSearchOutput:
    raw_results = list(cached_payload.get("results", []))
    total_found = int(cached_payload.get("total_found", len(raw_results)))
    sliced = raw_results[:limit]
    return McpSearchOutput(
        results=[McpSearchResultItem.model_validate(item) for item in sliced],
        total_returned=len(sliced),
        total_found=total_found,
        truncated=total_found > len(sliced),
        cached=True,
        completed_indexers=list(cached_payload.get("completed_indexers", [])),
        failed_indexers=list(cached_payload.get("failed_indexers", [])),
        indexer_errors=dict(cached_payload.get("indexer_errors", {})),
    )


async def mcp_search_torrents(
    *,
    query: str = "",
    indexer_ids: list[str] | None = None,
    categories: list[str] | None = None,
    search_type: str | None = None,
    imdb_id: str | None = None,
    tmdb_id: str | None = None,
    tvdb_id: str | None = None,
    season: int | None = None,
    episode: int | None = None,
    year: int | None = None,
    include_mirrors: bool = False,
    limit: int | None = None,
    settings: Settings | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> McpSearchOutput:
    """
    Execute a bounded, non-SSE, public read-only torrent search across configured Jackett indexers.
    Always runs with force=False, consults the normalized TTL search cache, and scrubs all secrets.
    """
    current = settings or get_settings()
    active_cb = circuit_breaker if circuit_breaker is not None else default_circuit_breaker

    validated_query, validated_indexers, validated_categories, structured, effective_limit = (
        _validate_mcp_search_inputs(
            query=query,
            indexer_ids=indexer_ids,
            categories=categories,
            search_type=search_type,
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            tvdb_id=tvdb_id,
            season=season,
            episode=episode,
            year=year,
            limit=limit,
            settings=current,
        )
    )

    cache_key = build_search_cache_key(
        query=validated_query,
        categories=validated_categories,
        indexer_ids=validated_indexers,
        structured=structured if structured.is_structured else None,
        include_mirrors=include_mirrors,
    )
    cached_payload = await asyncio.to_thread(get_search_results_from_cache, cache_key, settings=current)
    if cached_payload is not None:
        return _build_output_from_cached(cached_payload, effective_limit)

    try:
        jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers(settings=current)
    except AuthError as exc:
        raise RuntimeError(_safe_error(str(exc), current)) from exc

    invalid_indexers: list[str] = []
    if validated_indexers is not None:
        invalid_indexers = [idx for idx in validated_indexers if idx not in configured_indexers]
        target_indexers = [idx for idx in validated_indexers if idx in configured_indexers]
    else:
        target_indexers = sorted(configured_indexers)[: current.MCP_MAX_INDEXER_IDS]

    indexer_errors: dict[str, str] = {idx: "Indexer not found or not configured" for idx in invalid_indexers}
    if not target_indexers:
        return McpSearchOutput(
            results=[],
            total_returned=0,
            total_found=0,
            truncated=False,
            cached=False,
            completed_indexers=[],
            failed_indexers=sorted(invalid_indexers),
            indexer_errors=indexer_errors,
        )

    deduplicator = None if include_mirrors else ResultDeduplicator()
    deadline_seconds = current.MCP_SEARCH_DEADLINE_SECONDS
    search_deadline = time.monotonic() + deadline_seconds

    async with managed_indexer_tasks(
        target_indexers,
        validated_query,
        jackett_cookie,
        categories=validated_categories,
        force=False,
        structured=structured if structured.is_structured else None,
        search_deadline=search_deadline,
        circuit_breaker=active_cb,
        settings=current,
        preframe_sse=False,
    ) as result_queue:
        collected, completed, failed, run_errors = await _collect_queue_results(
            result_queue,
            target_indexers,
            deduplicator=deduplicator,
            deadline_seconds=deadline_seconds,
            settings=current,
        )

    indexer_errors.update(run_errors)
    all_failed = sorted(failed.union(invalid_indexers))
    all_completed = sorted(completed)

    collected.sort(key=_sort_key_for_result)
    total_found = len(collected)
    max_cached_results = collected[: current.MCP_SEARCH_MAX_LIMIT]

    cacheable_payload = {
        "results": max_cached_results,
        "total_found": total_found,
        "completed_indexers": all_completed,
        "failed_indexers": all_failed,
        "indexer_errors": indexer_errors,
    }
    await asyncio.to_thread(set_search_results_in_cache, cache_key, cacheable_payload, settings=current)

    sliced = max_cached_results[:effective_limit]
    return McpSearchOutput(
        results=[McpSearchResultItem.model_validate(item) for item in sliced],
        total_returned=len(sliced),
        total_found=total_found,
        truncated=total_found > len(sliced),
        cached=False,
        completed_indexers=all_completed,
        failed_indexers=all_failed,
        indexer_errors=indexer_errors,
    )


def _apply_mcp_inspect_caps(raw_meta: dict[str, Any], settings: Settings) -> McpInspectOutput:
    max_files = settings.MCP_INSPECT_MAX_FILES
    files = list(raw_meta.get("files", []))
    truncated = bool(raw_meta.get("truncated", False))
    if len(files) > max_files:
        files = files[:max_files]
        truncated = True

    suspicious = list(raw_meta.get("suspicious_files", []))[:max_files]
    comment = raw_meta.get("comment")
    safe_comment = _safe_error(comment, settings) if isinstance(comment, str) and comment else None

    return McpInspectOutput(
        source=raw_meta["source"],
        name=raw_meta.get("name"),
        total_size=int(raw_meta.get("total_size", 0)),
        total_files=int(raw_meta.get("total_files", 0)),
        truncated=truncated,
        files=[McpInspectFileItem.model_validate(entry) for entry in files],
        extensions=[McpInspectExtensionItem.model_validate(entry) for entry in raw_meta.get("extensions", [])],
        suspicious_files=suspicious,
        is_private=bool(raw_meta.get("is_private", False)),
        comment=safe_comment,
        creation_date=raw_meta.get("creation_date"),
        piece_length=raw_meta.get("piece_length"),
        piece_count=raw_meta.get("piece_count"),
        trackers=list(raw_meta.get("trackers", [])),
        info_hash=raw_meta.get("info_hash"),
    )


async def mcp_inspect_torrent(
    *,
    magnet_uri: str | None = None,
    inspect_token: str | None = None,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> McpInspectOutput:
    """
    Safely inspect a magnet: URI or an opaque inspect_token issued by search_torrents.
    Rejects raw HTTP(S) URLs, forged tokens, and expired tokens without making outbound HTTP requests.
    """
    current = settings or get_settings()
    has_magnet = bool(magnet_uri and magnet_uri.strip())
    has_token = bool(inspect_token and inspect_token.strip())

    if has_magnet == has_token:
        raise ValueError("Provide exactly one of 'magnet_uri' or 'inspect_token'")

    if has_magnet:
        assert magnet_uri is not None
        validated_magnet = sanitize_magnet_uri(magnet_uri)
        if validated_magnet is None:
            raise ValueError("Invalid magnet_uri: expected a valid magnet: URI")
        return _apply_mcp_inspect_caps(inspect_magnet_uri(validated_magnet), current)

    assert inspect_token is not None
    resolved_url = resolve_inspect_token(inspect_token)
    if resolved_url is None:
        raise ValueError("Invalid or expired inspect_token")

    try:
        validated_url = validate_jackett_torrent_url(resolved_url, current.JACKETT_API_URL)
    except TorrentUrlValidationError as exc:
        raise ValueError("Invalid or expired inspect_token") from exc

    try:
        raw_meta = await inspect_jackett_torrent(validated_url, settings=current, http_client=http_client)
    except (TorrentUrlValidationError, TorrentTooLargeError, TorrentTimeoutError, TorrentFetchError) as exc:
        raise RuntimeError(_safe_error(str(exc), current)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("MCP inspect_torrent failed (%s)", type(exc).__name__)
        raise RuntimeError("Failed to inspect torrent") from exc

    return _apply_mcp_inspect_caps(raw_meta, current)
