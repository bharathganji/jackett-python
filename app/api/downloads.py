import inspect
import json
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from app.api.security import get_request_settings, require_api_auth
from app.config import Settings
from app.services.download_clients import (
    DownloadClientConfigError,
    DownloadClientsResponse,
    DownloadClientUpstreamError,
    DownloadItemValidationError,
    DownloadSendRequest,
    DownloadSendResponse,
    DownloadSpeedLimitRequest,
    DownloadSpeedLimitResponse,
    DownloadTorrentActionRequest,
    DownloadTorrentActionResponse,
    DownloadTorrentFilesResponse,
    DownloadTorrentFilesUpdateRequest,
    DownloadTorrentFilesUpdateResponse,
    DownloadTorrentMetadataRequest,
    DownloadTorrentMetadataResponse,
    DownloadTorrentsResponse,
    list_download_clients,
    list_download_torrent_files,
    list_download_torrents,
    list_download_torrents_json,
    perform_download_torrent_action,
    send_to_download_client,
    set_download_speed_limit,
    update_download_torrent_files,
    update_download_torrent_metadata,
)
from app.services.torrent_proxy import (
    TorrentFetchError,
    TorrentStreamResult,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    inspect_jackett_torrent,
    open_jackett_torrent_stream,
    sanitize_torrent_filename,
)


class TorrentInspectFileItem(BaseModel):
    index: int
    path: str
    size: int


class TorrentInspectExtensionItem(BaseModel):
    extension: str
    count: int
    size: int


class TorrentInspectResponse(BaseModel):
    source: Literal["torrent", "magnet"]
    name: str | None = None
    total_size: int = 0
    total_files: int = 0
    truncated: bool = False
    files: list[TorrentInspectFileItem] = Field(default_factory=list)
    extensions: list[TorrentInspectExtensionItem] = Field(default_factory=list)
    suspicious_files: list[str] = Field(default_factory=list)
    is_private: bool = False
    comment: str | None = None
    creation_date: int | None = None
    piece_length: int | None = None
    piece_count: int | None = None
    trackers: list[str] = Field(default_factory=list)
    info_hash: str | None = None


async def _close_stream_if_possible(stream: AsyncIterator[bytes] | None) -> None:
    if stream is None:
        return
    aclose = getattr(stream, "aclose", None)
    if callable(aclose):
        maybe_coro = aclose()
        if inspect.isawaitable(maybe_coro):
            await maybe_coro


def _build_torrent_response(result: TorrentStreamResult, filename: str | None) -> Response:
    if result.magnet_uri is not None:
        return Response(
            status_code=302,
            headers={
                "Location": result.magnet_uri,
                "Cache-Control": "no-store",
            },
        )

    assert result.stream is not None
    safe_filename = sanitize_torrent_filename(filename)
    aclose = getattr(result.stream, "aclose", None)
    background = BackgroundTask(aclose) if callable(aclose) else None
    return StreamingResponse(
        result.stream,
        media_type="application/x-bittorrent",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_filename}"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
        background=background,
    )


async def _get_download_clients_handler(
    settings: Settings = Depends(get_request_settings),
) -> DownloadClientsResponse:
    """Return configured download clients with live reachability and categories."""
    return await list_download_clients(settings=settings)


async def _proxy_torrent_handler(
    url: str,
    filename: str | None = None,
    settings: Settings = Depends(get_request_settings),
) -> Response:
    """Stream a validated Jackett .torrent file server-side or redirect on validated magnet: Location."""
    try:
        result = await open_jackett_torrent_stream(url, settings=settings)
    except TorrentUrlValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TorrentTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except TorrentTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except TorrentFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    try:
        return _build_torrent_response(result, filename)
    except BaseException:
        await _close_stream_if_possible(result.stream)
        raise


_default_list_download_torrents = list_download_torrents


async def _get_download_torrents_handler(
    client_id: str | None = None,
    settings: Settings = Depends(get_request_settings),
) -> Response:
    """List normalized active torrents from a configured download client."""
    try:
        if list_download_torrents is not _default_list_download_torrents:
            payload = await list_download_torrents(client_id=client_id, settings=settings)
            encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        else:
            encoded = await list_download_torrents_json(client_id=client_id, settings=settings)
        return Response(content=encoded, media_type="application/json")
    except (DownloadClientConfigError, DownloadClientUpstreamError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


async def _torrent_action_handler(
    request: DownloadTorrentActionRequest,
    settings: Settings = Depends(get_request_settings),
) -> DownloadTorrentActionResponse:
    """Pause, resume, recheck, remove, reannounce, reprioritize, or toggle sequential mode on queued torrents."""
    try:
        return await perform_download_torrent_action(request, settings=settings)
    except (DownloadClientConfigError, DownloadClientUpstreamError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except DownloadItemValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _get_torrent_files_handler(
    hash: str,
    client_id: str | None = None,
    settings: Settings = Depends(get_request_settings),
) -> DownloadTorrentFilesResponse:
    """List normalized files and priorities for a queued torrent."""
    try:
        return await list_download_torrent_files(hash, client_id=client_id, settings=settings)
    except (DownloadClientConfigError, DownloadClientUpstreamError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except DownloadItemValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _update_torrent_files_handler(
    request: DownloadTorrentFilesUpdateRequest,
    settings: Settings = Depends(get_request_settings),
) -> DownloadTorrentFilesUpdateResponse:
    """Update download priorities for one or more files in a queued torrent."""
    try:
        return await update_download_torrent_files(request, settings=settings)
    except (DownloadClientConfigError, DownloadClientUpstreamError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except DownloadItemValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _update_torrent_metadata_handler(
    request: DownloadTorrentMetadataRequest,
    settings: Settings = Depends(get_request_settings),
) -> DownloadTorrentMetadataResponse:
    """Update category, tags/labels, or allowlisted save_path for one or more queued torrents."""
    try:
        return await update_download_torrent_metadata(request, settings=settings)
    except (DownloadClientConfigError, DownloadClientUpstreamError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except DownloadItemValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _inspect_torrent_handler(
    url: str,
    settings: Settings = Depends(get_request_settings),
) -> TorrentInspectResponse:
    """Fetch a validated Jackett .torrent (or magnet redirect) and return parsed file tree and metadata."""
    try:
        payload = await inspect_jackett_torrent(url, settings=settings)
        return TorrentInspectResponse.model_validate(payload)
    except TorrentUrlValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TorrentTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except TorrentTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except TorrentFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


async def _speed_limit_handler(
    request: DownloadSpeedLimitRequest,
    settings: Settings = Depends(get_request_settings),
) -> DownloadSpeedLimitResponse:
    """Toggle or set alternate speed limits on a configured download client."""
    try:
        return await set_download_speed_limit(request, settings=settings)
    except (DownloadClientConfigError, DownloadClientUpstreamError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


async def _send_downloads_handler(
    request: DownloadSendRequest,
    settings: Settings = Depends(get_request_settings),
) -> DownloadSendResponse:
    """Submit one or more magnet URIs or Jackett .torrent URLs to a configured download client."""
    try:
        return await send_to_download_client(request, settings=settings)
    except DownloadClientConfigError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except DownloadItemValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def build_downloads_router() -> APIRouter:
    """Create and configure the /downloads/* API router protected by bearer auth."""
    router = APIRouter(prefix="/downloads", dependencies=[Depends(require_api_auth)])
    router.add_api_route(
        "/clients", _get_download_clients_handler, methods=["GET"], response_model=DownloadClientsResponse
    )
    router.add_api_route("/torrent", _proxy_torrent_handler, methods=["GET"])
    router.add_api_route(
        "/torrent/inspect",
        _inspect_torrent_handler,
        methods=["GET"],
        response_model=TorrentInspectResponse,
    )
    router.add_api_route(
        "/torrents", _get_download_torrents_handler, methods=["GET"], response_model=DownloadTorrentsResponse
    )
    router.add_api_route(
        "/torrents/action",
        _torrent_action_handler,
        methods=["POST"],
        response_model=DownloadTorrentActionResponse,
    )
    router.add_api_route(
        "/torrents/files",
        _get_torrent_files_handler,
        methods=["GET"],
        response_model=DownloadTorrentFilesResponse,
    )
    router.add_api_route(
        "/torrents/files",
        _update_torrent_files_handler,
        methods=["POST"],
        response_model=DownloadTorrentFilesUpdateResponse,
    )
    router.add_api_route(
        "/torrents/metadata",
        _update_torrent_metadata_handler,
        methods=["POST"],
        response_model=DownloadTorrentMetadataResponse,
    )
    router.add_api_route(
        "/speed-limit",
        _speed_limit_handler,
        methods=["POST"],
        response_model=DownloadSpeedLimitResponse,
    )
    router.add_api_route("/send", _send_downloads_handler, methods=["POST"], response_model=DownloadSendResponse)
    return router
