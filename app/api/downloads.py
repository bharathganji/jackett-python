from fastapi import APIRouter, Depends, HTTPException, Response

from app.api.security import require_api_auth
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
    TorrentTimeoutError,
    TorrentTooLargeError,
    TorrentUrlValidationError,
    fetch_jackett_torrent,
    sanitize_torrent_filename,
)


def build_downloads_router() -> APIRouter:
    """Create and configure the /downloads/* API router protected by bearer auth."""
    router = APIRouter(prefix="/downloads", dependencies=[Depends(require_api_auth)])

    @router.get("/clients", response_model=DownloadClientsResponse)
    async def get_download_clients() -> DownloadClientsResponse:
        """Return configured download clients with live reachability and categories."""
        return await list_download_clients()

    @router.get("/torrent")
    async def proxy_torrent(url: str, filename: str | None = None) -> Response:
        """Fetch a validated Jackett .torrent file server-side and return it as a safe attachment."""
        try:
            torrent_bytes = await fetch_jackett_torrent(url)
        except TorrentUrlValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TorrentTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except TorrentTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except TorrentFetchError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        safe_filename = sanitize_torrent_filename(filename)
        return Response(
            content=torrent_bytes,
            media_type="application/x-bittorrent",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_filename}"',
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @router.post("/send", response_model=DownloadSendResponse)
    async def send_downloads(request: DownloadSendRequest) -> DownloadSendResponse:
        """Submit one or more magnet URIs or Jackett .torrent URLs to a configured download client."""
        try:
            return await send_to_download_client(request)
        except DownloadClientConfigError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except DownloadItemValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
