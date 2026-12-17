from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import StreamingResponse

from app.api.security import get_request_settings, require_api_auth
from app.config import Settings
from app.services.download_clients import (
    DownloadClientConfigError,
    DownloadClientsResponse,
    DownloadItemValidationError,
    DownloadSendRequest,
    DownloadSendResponse,
    list_download_clients,
    send_to_download_client,
)
from app.services.torrent_proxy import (
    TorrentFetchError,
    TorrentStreamResult,
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    open_jackett_torrent_stream,
    sanitize_torrent_filename,
)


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
    return StreamingResponse(
        result.stream,
        media_type="application/x-bittorrent",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_filename}"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


def build_downloads_router() -> APIRouter:
    """Create and configure the /downloads/* API router protected by bearer auth."""
    router = APIRouter(prefix="/downloads", dependencies=[Depends(require_api_auth)])

    @router.get("/clients", response_model=DownloadClientsResponse)
    async def get_download_clients(
        settings: Settings = Depends(get_request_settings),
    ) -> DownloadClientsResponse:
        """Return configured download clients with live reachability and categories."""
        return await list_download_clients(settings=settings)

    @router.get("/torrent")
    async def proxy_torrent(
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

        return _build_torrent_response(result, filename)

    @router.post("/send", response_model=DownloadSendResponse)
    async def send_downloads(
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

    return router
