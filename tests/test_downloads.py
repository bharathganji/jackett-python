import asyncio
import base64
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings, reset_settings_cache
from app.services.download_clients import (
    DownloadClientConfigError,
    get_configured_clients,
    reset_download_client_state,
)
from app.services.download_clients.qbittorrent.auth import _qb_login
from app.services.download_clients.schemas import ConfiguredClient
from app.services.download_clients.transmission.rpc import _transmission_rpc_call
from app.services.http_client import close_http_client, get_http_client, init_http_client
from app.services.torrent_proxy import (
    STREAM_CHUNK_SIZE,
    TorrentFetchError,
    TorrentTimeoutError,
    TorrentUrlValidationError,
    fetch_jackett_torrent,
    sanitize_torrent_filename,
    validate_bencoded_torrent,
    validate_jackett_torrent_url,
)
from tests.conftest import (
    TEST_APP_AUTH_TOKEN,
    TEST_JACKETT_URL,
    AsyncBarrier,
)
from tests.conftest import bencode as _bencode
from tests.conftest import mock_async_client as _mock_async_client

AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}
SAMPLE_TORRENT_BYTES = b"d8:announce24:https://tracker.test/ann4:infod4:name4:testee"
SAMPLE_MAGNET = "magnet:?xt=urn:btih:abcdef0123456789abcdef0123456789abcdef01"


# ---------------------------------------------------------------------------
# SSRF & filename sanitization unit tests
# ---------------------------------------------------------------------------


def test_validate_jackett_torrent_url_accepts_matching_origin_and_default_port() -> None:
    assert (
        validate_jackett_torrent_url(
            "https://jackett.test/dl/tracker/?jackett_apikey=secret&file=test",
            "https://jackett.test",
        )
        == "https://jackett.test/dl/tracker/?jackett_apikey=secret&file=test"
    )
    assert (
        validate_jackett_torrent_url(
            "HTTPS://JACKETT.TEST:443/dl/tracker/file.torrent",
            "https://jackett.test/",
        )
        == "https://jackett.test:443/dl/tracker/file.torrent"
    )
    assert (
        validate_jackett_torrent_url(
            "http://jackett:9117/dl/tracker/file.torrent",
            "http://jackett:9117",
        )
        == "http://jackett:9117/dl/tracker/file.torrent"
    )


@pytest.mark.parametrize(
    ("bad_url", "jackett_url"),
    [
        ("http://jackett.test/dl/1", "https://jackett.test"),  # scheme mismatch
        ("https://evil.test/dl/1", "https://jackett.test"),  # host mismatch
        ("https://jackett.test.evil.com/dl/1", "https://jackett.test"),  # suffix host attack
        ("https://jackett.test:9117/dl/1", "https://jackett.test"),  # port mismatch
        ("http://jackett:8080/dl/1", "http://jackett:9117"),  # explicit port mismatch
        ("https://user:pass@jackett.test/dl/1", "https://jackett.test"),  # embedded credentials
        ("file:///etc/passwd", "https://jackett.test"),  # non-http scheme
        ("javascript:alert(1)", "https://jackett.test"),  # javascript scheme
        ("https://jackett.test/dl/\n1", "https://jackett.test"),  # control char
        ("https://jackett.test/dl/1", ""),  # unconfigured jackett url
    ],
)
def test_validate_jackett_torrent_url_rejects_ssrf_and_invalid_inputs(bad_url: str, jackett_url: str) -> None:
    with pytest.raises(TorrentUrlValidationError):
        validate_jackett_torrent_url(bad_url, jackett_url)


def test_sanitize_torrent_filename() -> None:
    assert sanitize_torrent_filename(None) == "download.torrent"
    assert sanitize_torrent_filename("") == "download.torrent"
    assert sanitize_torrent_filename("Ubuntu 24.04 ISO") == "Ubuntu 24.04 ISO.torrent"
    assert sanitize_torrent_filename("Ubuntu.24.04.torrent") == "Ubuntu.24.04.torrent"
    assert sanitize_torrent_filename('../../evil"\r\nname.torrent') == "evil_name.torrent"
    assert sanitize_torrent_filename("///...") == "download.torrent"


# ---------------------------------------------------------------------------
# Auth enforcement on all /downloads/* routes
# ---------------------------------------------------------------------------


def test_download_routes_require_bearer_auth(client: TestClient) -> None:
    assert client.get("/downloads/clients").status_code == 401
    assert client.get("/downloads/torrent", params={"url": f"{TEST_JACKETT_URL}/dl/1"}).status_code == 401
    assert (
        client.post(
            "/downloads/send",
            json={"items": [{"magnet_uri": SAMPLE_MAGNET}]},
        ).status_code
        == 401
    )


def test_download_routes_fail_closed_when_auth_unconfigured(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_AUTH_TOKEN", "")
    reset_settings_cache()
    assert client.get("/downloads/clients", headers=AUTH_HEADERS).status_code == 503


# ---------------------------------------------------------------------------
# GET /downloads/clients
# ---------------------------------------------------------------------------


def test_get_download_clients_unconfigured(client: TestClient) -> None:
    response = client.get("/downloads/clients", headers=AUTH_HEADERS)
    assert response.status_code == 200
    assert response.json() == {"clients": [], "default_client_id": None}


def test_get_download_clients_qbittorrent_and_transmission_reachable(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080/")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "qbadmin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "super-secret-qb-pass")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_CATEGORY", "movies")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_TAGS", "jackett, hd")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_PAUSED", "true")
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091")
    monkeypatch.setenv("TRANSMISSION_USERNAME", "truser")
    monkeypatch.setenv("TRANSMISSION_PASSWORD", "super-secret-tr-pass")
    monkeypatch.setenv("TRANSMISSION_DEFAULT_PAUSED", "false")
    monkeypatch.setenv("DOWNLOAD_CLIENT_DEFAULT", "transmission")
    reset_settings_cache()

    tr_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal tr_calls
        url = str(request.url)
        if url == "http://qbittorrent:8080/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if url == "http://qbittorrent:8080/api/v2/torrents/categories":
            return httpx.Response(200, json={"tv": {"name": "tv"}, "movies": {"name": "movies"}})
        if url == "http://transmission:9091/transmission/rpc":
            tr_calls += 1
            if tr_calls == 1:
                return httpx.Response(409, headers={"X-Transmission-Session-Id": "sess-123"})
            assert request.headers.get("X-Transmission-Session-Id") == "sess-123"
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(handler),
    ):
        response = client.get("/downloads/clients", headers=AUTH_HEADERS)

    assert response.status_code == 200
    raw_text = response.text
    assert "super-secret-qb-pass" not in raw_text
    assert "super-secret-tr-pass" not in raw_text
    assert "qbadmin" not in raw_text
    assert "truser" not in raw_text

    data = response.json()
    assert data["default_client_id"] == "transmission"
    assert data["clients"] == [
        {
            "id": "qbittorrent",
            "type": "qbittorrent",
            "name": "qBittorrent",
            "configured": True,
            "reachable": True,
            "categories": ["movies", "tv"],
            "category_save_paths": {},
            "available_tags": [],
            "default_save_path": None,
            "free_space_bytes": None,
            "default_category": "movies",
            "default_tags": ["jackett", "hd"],
            "default_paused": True,
            "supports_categories": True,
            "supports_tags": True,
            "supports_paused": True,
            "supports_save_path": False,
        },
        {
            "id": "transmission",
            "type": "transmission",
            "name": "Transmission",
            "configured": True,
            "reachable": True,
            "categories": [],
            "category_save_paths": {},
            "available_tags": [],
            "default_save_path": None,
            "free_space_bytes": None,
            "default_category": None,
            "default_tags": [],
            "default_paused": False,
            "supports_categories": False,
            "supports_tags": False,
            "supports_paused": True,
            "supports_save_path": False,
        },
    ]


def test_get_download_clients_gracefully_handles_unreachable_client(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent-offline:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "top-secret-password")
    reset_settings_cache()

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connection timed out")

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(timeout_handler),
    ):
        response = client.get("/downloads/clients", headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert "top-secret-password" not in response.text
    data = response.json()
    assert data["default_client_id"] == "qbittorrent"
    assert len(data["clients"]) == 1
    assert data["clients"][0]["reachable"] is False
    assert data["clients"][0]["categories"] == []


# ---------------------------------------------------------------------------
# GET /downloads/torrent
# ---------------------------------------------------------------------------


def test_proxy_torrent_success_and_headers(client: TestClient) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{TEST_JACKETT_URL}/dl/tracker/?file=release"
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    with patch("app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(handler)):
        response = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/?file=release", "filename": "My Release (2024)"},
            headers=AUTH_HEADERS,
        )

    assert response.status_code == 200
    assert response.content == SAMPLE_TORRENT_BYTES
    assert response.headers["content-type"].startswith("application/x-bittorrent")
    assert response.headers["content-disposition"] == 'attachment; filename="My Release _2024.torrent"'
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"


def test_proxy_torrent_rejects_ssrf_and_cross_origin_redirect(client: TestClient) -> None:
    # Direct SSRF mismatch -> 400
    resp_host = client.get(
        "/downloads/torrent",
        params={"url": "https://evil.test/dl/file.torrent"},
        headers=AUTH_HEADERS,
    )
    assert resp_host.status_code == 400

    # Cross-origin redirect -> 400
    def redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://evil.test/malicious.torrent"})

    with patch(
        "app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(redirect_handler)
    ):
        resp_redirect = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/redirect"},
            headers=AUTH_HEADERS,
        )
    assert resp_redirect.status_code == 400


def test_proxy_torrent_allows_same_origin_redirect(client: TestClient) -> None:
    def redirect_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/dl/step1":
            return httpx.Response(302, headers={"Location": "/dl/step2"})
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    with patch(
        "app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(redirect_handler)
    ):
        response = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/step1"},
            headers=AUTH_HEADERS,
        )
    assert response.status_code == 200
    assert response.content == SAMPLE_TORRENT_BYTES


def test_proxy_torrent_enforces_max_size_and_timeout(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORRENT_PROXY_MAX_BYTES", "16")
    reset_settings_cache()

    def large_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 64)

    with patch(
        "app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(large_handler)
    ):
        resp_large = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/big"},
            headers=AUTH_HEADERS,
        )
    assert resp_large.status_code == 413

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out")

    with patch(
        "app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(timeout_handler)
    ):
        resp_timeout = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/slow"},
            headers=AUTH_HEADERS,
        )
    assert resp_timeout.status_code == 504


# ---------------------------------------------------------------------------
# POST /downloads/send
# ---------------------------------------------------------------------------


def test_send_downloads_qbittorrent_magnet_and_torrent_upload(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "secret")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_CATEGORY", "default_cat")
    reset_settings_cache()

    captured_requests: list[httpx.Request] = []

    def qb_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/add":
            return httpx.Response(200, text="Ok.")
        return httpx.Response(404)

    def jackett_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(qb_handler),
        ),
        patch(
            "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
            return_value=_mock_async_client(jackett_handler),
        ),
    ):
        response = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "category": "movies",
                "tags": ["4k", "hdr"],
                "paused": True,
                "items": [
                    {"id": "1", "title": "Magnet Release", "magnet_uri": SAMPLE_MAGNET},
                    {
                        "id": "2",
                        "title": "Private Release",
                        "download_url": f"{TEST_JACKETT_URL}/dl/private/123",
                    },
                ],
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data == {
        "client_id": "qbittorrent",
        "queued": 2,
        "duplicates": 0,
        "failed": 0,
        "results": [
            {"index": 0, "id": "1", "title": "Magnet Release", "status": "queued", "error": None},
            {"index": 1, "id": "2", "title": "Private Release", "status": "queued", "error": None},
        ],
    }

    add_requests = [r for r in captured_requests if r.url.path == "/api/v2/torrents/add"]
    assert len(add_requests) == 2
    assert SAMPLE_MAGNET.encode() in add_requests[0].content or "magnet" in add_requests[0].content.decode(
        "utf-8", errors="ignore"
    )
    assert SAMPLE_TORRENT_BYTES in add_requests[1].content
    assert b"Private Release.torrent" in add_requests[1].content


def test_send_downloads_transmission_handshake_and_partial_failure(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091/transmission/rpc")
    monkeypatch.setenv("TRANSMISSION_USERNAME", "truser")
    monkeypatch.setenv("TRANSMISSION_PASSWORD", "trpass")
    reset_settings_cache()

    rpc_payloads: list[dict[str, Any]] = []
    sent_409 = False

    def tr_handler(request: httpx.Request) -> httpx.Response:
        nonlocal sent_409
        if not sent_409:
            sent_409 = True
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "tr-session-42"})
        assert request.headers.get("X-Transmission-Session-Id") == "tr-session-42"
        body = json.loads(request.content.decode("utf-8"))
        rpc_payloads.append(body)
        if body["arguments"].get("filename") == SAMPLE_MAGNET:
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 1}}})
        return httpx.Response(200, json={"result": "invalid or corrupt torrent file"})

    def jackett_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/dl/good":
            return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)
        return httpx.Response(502, text="Upstream failure")

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(tr_handler),
        ),
        patch(
            "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
            return_value=_mock_async_client(jackett_handler),
        ),
    ):
        response = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "paused": True,
                "items": [
                    {"id": "m1", "title": "Good Magnet", "magnet_uri": SAMPLE_MAGNET},
                    {"id": "t1", "title": "Rejected Torrent", "download_url": f"{TEST_JACKETT_URL}/dl/good"},
                    {"id": "t2", "title": "Broken Upstream", "download_url": f"{TEST_JACKETT_URL}/dl/broken"},
                ],
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["client_id"] == "transmission"
    assert data["queued"] == 1
    assert data["failed"] == 2
    assert data["results"][0]["status"] == "queued"
    assert data["results"][1]["status"] == "failed"
    assert "corrupt" in (data["results"][1]["error"] or "")
    assert data["results"][2]["status"] == "failed"
    assert "502" in (data["results"][2]["error"] or "")

    # Verify Transmission received magnet filename and base64 metainfo
    assert rpc_payloads[0] == {
        "method": "torrent-add",
        "arguments": {"paused": True, "filename": SAMPLE_MAGNET},
    }
    assert rpc_payloads[1] == {
        "method": "torrent-add",
        "arguments": {
            "paused": True,
            "metainfo": base64.b64encode(SAMPLE_TORRENT_BYTES).decode("ascii"),
        },
    }


def test_send_downloads_validation_and_unconfigured_errors(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No client configured -> 503
    resp_unconfigured = client.post(
        "/downloads/send",
        headers=AUTH_HEADERS,
        json={"items": [{"magnet_uri": SAMPLE_MAGNET}]},
    )
    assert resp_unconfigured.status_code == 503

    # Configure qBittorrent for remaining validation checks
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    reset_settings_cache()

    # Unknown client_id -> 400
    resp_unknown = client.post(
        "/downloads/send",
        headers=AUTH_HEADERS,
        json={"client_id": "transmission", "items": [{"magnet_uri": SAMPLE_MAGNET}]},
    )
    assert resp_unknown.status_code == 400

    # SSRF download_url -> 400
    resp_ssrf = client.post(
        "/downloads/send",
        headers=AUTH_HEADERS,
        json={"items": [{"download_url": "https://evil.test/steal.torrent"}]},
    )
    assert resp_ssrf.status_code == 400

    # Invalid magnet_uri -> 400
    resp_bad_magnet = client.post(
        "/downloads/send",
        headers=AUTH_HEADERS,
        json={"items": [{"magnet_uri": "javascript:alert(1)"}]},
    )
    assert resp_bad_magnet.status_code == 400

    # Neither magnet_uri nor download_url -> 400
    resp_empty_item = client.post(
        "/downloads/send",
        headers=AUTH_HEADERS,
        json={"items": [{"title": "Missing links"}]},
    )
    assert resp_empty_item.status_code == 400

    # Empty items list -> 422
    resp_empty_batch = client.post("/downloads/send", headers=AUTH_HEADERS, json={"items": []})
    assert resp_empty_batch.status_code == 422

    # > 50 items -> 422
    resp_too_many = client.post(
        "/downloads/send",
        headers=AUTH_HEADERS,
        json={"items": [{"magnet_uri": SAMPLE_MAGNET} for _ in range(51)]},
    )
    assert resp_too_many.status_code == 422


# ---------------------------------------------------------------------------
# Path scoping, traversal rejection & same-origin redirect enforcement
# ---------------------------------------------------------------------------


def test_validate_jackett_torrent_url_supports_subpath_base_urls() -> None:
    assert (
        validate_jackett_torrent_url(
            "https://jackett.test/jackett/dl/tracker/sample.torrent?file=test",
            "https://jackett.test/jackett",
        )
        == "https://jackett.test/jackett/dl/tracker/sample.torrent?file=test"
    )
    assert (
        validate_jackett_torrent_url(
            "https://jackett.test/jackett/dl/tracker/sample.torrent",
            "https://jackett.test/jackett/",
        )
        == "https://jackett.test/jackett/dl/tracker/sample.torrent"
    )
    assert (
        validate_jackett_torrent_url(
            "https://jackett.test/a/b/dl/tracker/sample.torrent",
            "https://jackett.test/a/b///",
        )
        == "https://jackett.test/a/b/dl/tracker/sample.torrent"
    )


@pytest.mark.parametrize(
    ("bad_url", "jackett_url"),
    [
        ("https://jackett.test/api/v2.0/server/config", "https://jackett.test"),
        ("https://jackett.test/UI/Dashboard", "https://jackett.test"),
        ("https://jackett.test/dl", "https://jackett.test"),
        ("https://jackett.test/dl2/file.torrent", "https://jackett.test"),
        ("https://jackett.test/other-service/internal-canary", "https://jackett.test/jackett"),
        ("https://jackett.test/jackett/api/v2.0/server/config", "https://jackett.test/jackett"),
        ("https://jackett.test/dl/tracker/sample.torrent", "https://jackett.test/jackett"),
        ("https://jackett.test/dl/../api/v2.0/server/config", "https://jackett.test"),
        ("https://jackett.test/jackett/dl/../../other-service/canary", "https://jackett.test/jackett"),
        ("https://jackett.test/dl/%2e%2e/admin", "https://jackett.test"),
        ("https://jackett.test/dl/%2E%2E/admin", "https://jackett.test"),
        ("https://jackett.test/dl/tracker%2f..%2fadmin", "https://jackett.test"),
        ("https://jackett.test/dl/tracker%5cadmin", "https://jackett.test"),
        ("https://jackett.test/dl/tracker\\admin", "https://jackett.test"),
        ("https://jackett.test/dl/tracker%00.torrent", "https://jackett.test"),
        ("https://jackett.test/dl/tracker%0a.torrent", "https://jackett.test"),
    ],
)
def test_validate_jackett_torrent_url_rejects_non_dl_and_traversal_paths(
    bad_url: str,
    jackett_url: str,
) -> None:
    with pytest.raises(TorrentUrlValidationError):
        validate_jackett_torrent_url(bad_url, jackett_url)


@pytest.mark.parametrize(
    "redirect_location",
    [
        "/api/v2.0/server/config",
        "../api/v2.0/server/config",
        "/UI/Dashboard",
        "/other-service/internal-canary",
        "/jackett/api/v2.0/server/config",
        "/jackett/dl/%2e%2e/api/v2.0/server/config",
    ],
)
def test_proxy_torrent_rejects_same_origin_redirect_escaping_dl_prefix(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    redirect_location: str,
) -> None:
    monkeypatch.setenv("JACKETT_API_URL", "https://jackett.test/jackett")
    reset_settings_cache()

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": redirect_location})

    with patch(
        "app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(redirect_handler)
    ):
        response = client.get(
            "/downloads/torrent",
            params={"url": "https://jackett.test/jackett/dl/step1"},
            headers=AUTH_HEADERS,
        )
    assert response.status_code == 400


def test_proxy_torrent_allows_subpath_dl_download_and_redirect(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JACKETT_API_URL", "https://jackett.test/jackett/")
    reset_settings_cache()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/jackett/dl/step1":
            return httpx.Response(302, headers={"Location": "/jackett/dl/step2"})
        assert request.url.path == "/jackett/dl/step2"
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    with patch("app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(handler)):
        response = client.get(
            "/downloads/torrent",
            params={"url": "https://jackett.test/jackett/dl/step1"},
            headers=AUTH_HEADERS,
        )
    assert response.status_code == 200
    assert response.content == SAMPLE_TORRENT_BYTES


# ---------------------------------------------------------------------------
# Cookie isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shared_http_client_does_not_persist_cookies_and_proxy_sends_no_cookie() -> None:
    shared_client = init_http_client()
    try:
        assert get_http_client() is shared_client

        def jackett_api_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json=[],
                headers={"Set-Cookie": "Jackett=super-secret-ui-cookie; Path=/; HttpOnly"},
            )

        # Simulate a Set-Cookie response passing through the shared Jackett client
        shared_with_mock = httpx.AsyncClient(
            transport=httpx.MockTransport(jackett_api_handler),
            cookies=shared_client.cookies.jar,
        )
        async with shared_with_mock:
            await shared_with_mock.get(f"{TEST_JACKETT_URL}/api/v2.0/indexers")

        assert dict(shared_client.cookies) == {}

        # Even if someone manually mutates a cookie on the shared client, fetch_jackett_torrent
        # uses its isolated cookieless client and never sends a Cookie header.
        captured_cookie_headers: list[str | None] = []

        def proxy_handler(request: httpx.Request) -> httpx.Response:
            captured_cookie_headers.append(request.headers.get("cookie"))
            return httpx.Response(
                200,
                content=SAMPLE_TORRENT_BYTES,
                headers={"Set-Cookie": "TrackerCookie=should-not-persist; Path=/"},
            )

        mock_proxy = httpx.AsyncClient(
            transport=httpx.MockTransport(proxy_handler),
            follow_redirects=False,
            cookies=init_http_client().cookies.jar,
        )
        async with mock_proxy:
            with patch("app.services.torrent_proxy.fetch.get_torrent_proxy_client", return_value=mock_proxy):
                first = await fetch_jackett_torrent(f"{TEST_JACKETT_URL}/dl/tracker/1")
                second = await fetch_jackett_torrent(f"{TEST_JACKETT_URL}/dl/tracker/2")

        assert first.torrent_bytes == SAMPLE_TORRENT_BYTES
        assert second.torrent_bytes == SAMPLE_TORRENT_BYTES
        assert captured_cookie_headers == [None, None]
    finally:
        await close_http_client()


# ---------------------------------------------------------------------------
# Content-Type & bencoded .torrent payload validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_payload",
    [
        b"",
        b"<html><body>Login</body></html>",
        b'{"error": "unauthorized"}',
        b"l4:infoe",  # top-level list, not dict
        b"i42e",  # top-level int
        b"d8:announce24:https://tracker.test/anne",  # dict missing info
        b"d4:info4:notae",  # info is bytes, not dict
        b"d4:infod4:name4:teste",  # truncated (missing outer e)
        b"d4:infod4:name4:testeeEXTRA",  # trailing bytes
        b"d4:infod3:numi01eee",  # leading zero int
        b"d4:infod3:numi-0eee",  # negative zero int
        b"d4:infod1:a" + b"l" * 80 + b"e" * 80 + b"ee",  # excessive nesting depth
    ],
)
def test_validate_bencoded_torrent_rejects_invalid_payloads(bad_payload: bytes) -> None:
    with pytest.raises(TorrentFetchError):
        validate_bencoded_torrent(bad_payload)


def test_validate_bencoded_torrent_accepts_complex_valid_torrent() -> None:
    payload = (
        b"d8:announce24:https://tracker.test/ann"
        b"13:announce-listll24:https://tracker.test/annee"
        b"13:creation datei1700000000e"
        b"4:infod6:lengthi1024e4:name10:sample.iso12:piece lengthi16384e6:pieces20:\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\x11\x12\x13ee"
    )
    validate_bencoded_torrent(payload)


@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("text/html; charset=utf-8", SAMPLE_TORRENT_BYTES),
        ("application/json", b'{"secret":"value"}'),
        ("application/xml", b"<error>bad</error>"),
        ("text/plain", b"Not a torrent"),
        ("application/x-bittorrent", b"<html>login page</html>"),
        ("application/octet-stream", b"d8:announce4:testee"),  # missing info dict
    ],
)
def test_proxy_torrent_rejects_non_torrent_payloads_with_502(
    client: TestClient,
    content_type: str,
    body: bytes,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"Content-Type": content_type})

    with patch("app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(handler)):
        response = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/bad"},
            headers=AUTH_HEADERS,
        )
    assert response.status_code == 502


@pytest.mark.parametrize(
    "headers",
    [
        {"Content-Type": "application/x-bittorrent"},
        {"Content-Type": "application/octet-stream"},
        {},
    ],
)
def test_proxy_torrent_accepts_valid_torrent_with_allowed_or_omitted_content_type(
    client: TestClient,
    headers: dict[str, str],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES, headers=headers)

    with patch("app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(handler)):
        response = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/valid"},
            headers=AUTH_HEADERS,
        )
    assert response.status_code == 200
    assert response.content == SAMPLE_TORRENT_BYTES


def test_send_downloads_records_item_failure_on_non_torrent_upstream_payload(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    reset_settings_cache()

    def qb_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/add":
            return httpx.Response(200, text="Ok.")
        return httpx.Response(404)

    def jackett_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/dl/html":
            return httpx.Response(200, text="<html>Login</html>", headers={"Content-Type": "text/html"})
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(qb_handler),
        ),
        patch(
            "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
            return_value=_mock_async_client(jackett_handler),
        ),
    ):
        response = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "items": [
                    {"id": "1", "title": "HTML Error", "download_url": f"{TEST_JACKETT_URL}/dl/html"},
                    {"id": "2", "title": "Valid Torrent", "download_url": f"{TEST_JACKETT_URL}/dl/good"},
                ]
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["queued"] == 1
    assert data["failed"] == 1
    assert data["results"][0]["status"] == "failed"
    assert data["results"][1]["status"] == "queued"


# ---------------------------------------------------------------------------
# Monotonic deadline across multi-hop redirects
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proxy_torrent_enforces_single_monotonic_deadline_across_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORRENT_PROXY_TIMEOUT_SECONDS", "0.18")
    reset_settings_cache()

    observed_timeouts: list[float] = []

    async def slow_redirect_handler(request: httpx.Request) -> httpx.Response:
        timeout_ext = request.extensions.get("timeout", {})
        if isinstance(timeout_ext, dict) and isinstance(timeout_ext.get("read"), (int, float)):
            observed_timeouts.append(float(timeout_ext["read"]))
        await asyncio.sleep(0.08)
        if request.url.path == "/dl/hop1":
            return httpx.Response(302, headers={"Location": "/dl/hop2"})
        if request.url.path == "/dl/hop2":
            return httpx.Response(302, headers={"Location": "/dl/hop3"})
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(slow_redirect_handler), follow_redirects=False)
    async with mock_client:
        with pytest.raises(TorrentTimeoutError):
            await fetch_jackett_torrent(f"{TEST_JACKETT_URL}/dl/hop1", http_client=mock_client)

    assert len(observed_timeouts) >= 2
    assert observed_timeouts[1] < observed_timeouts[0]


def test_proxy_torrent_route_returns_504_on_redirect_chain_deadline_exceeded(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORRENT_PROXY_TIMEOUT_SECONDS", "0.12")
    reset_settings_cache()

    async def slow_redirect_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.07)
        if request.url.path == "/dl/hop1":
            return httpx.Response(302, headers={"Location": "/dl/hop2"})
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    with patch(
        "app.services.torrent_proxy.stream.get_torrent_proxy_client",
        return_value=_mock_async_client(slow_redirect_handler),
    ):
        response = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/hop1"},
            headers=AUTH_HEADERS,
        )
    assert response.status_code == 504


# ---------------------------------------------------------------------------
# Bounded asyncio concurrency for batch download submissions
# ---------------------------------------------------------------------------


def test_download_batch_concurrency_setting_defaults_and_bounds() -> None:
    assert Settings().DOWNLOAD_BATCH_CONCURRENCY == 5
    assert Settings(DOWNLOAD_BATCH_CONCURRENCY=1).DOWNLOAD_BATCH_CONCURRENCY == 1
    with pytest.raises(ValidationError):
        Settings(DOWNLOAD_BATCH_CONCURRENCY=0)


def test_send_downloads_qbittorrent_runs_concurrently_with_semaphore_bound_and_order(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "secret")
    monkeypatch.setenv("DOWNLOAD_BATCH_CONCURRENCY", "4")
    reset_settings_cache()

    login_calls = 0
    active_fetches = 0
    max_active_fetches = 0
    concurrency_barrier = AsyncBarrier(4)
    barrier_entered = 0

    async def qb_handler(request: httpx.Request) -> httpx.Response:
        nonlocal login_calls
        if request.url.path == "/api/v2/auth/login":
            login_calls += 1
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/add":
            if b"item-3.torrent" in request.content:
                return httpx.Response(200, text="Fails.")
            return httpx.Response(200, text="Ok.")
        return httpx.Response(404)

    async def jackett_handler(request: httpx.Request) -> httpx.Response:
        nonlocal active_fetches, max_active_fetches, barrier_entered
        active_fetches += 1
        max_active_fetches = max(max_active_fetches, active_fetches)
        try:
            if barrier_entered < 4:
                barrier_entered += 1
                await concurrency_barrier.wait()
            if request.url.path.endswith("/fail"):
                return httpx.Response(502, text="Upstream error")
            suffix = request.url.path.rsplit("/", 1)[-1].encode("ascii")
            unique_torrent = (
                b"d8:announce24:https://tracker.test/ann4:infod4:name"
                + str(len(suffix)).encode("ascii")
                + b":"
                + suffix
                + b"12:piece lengthi16384e6:pieces20:12345678901234567890ee"
            )
            return httpx.Response(200, content=unique_torrent)
        finally:
            active_fetches -= 1

    items = [
        {
            "id": f"id-{i}",
            "title": f"item-{i}",
            "download_url": f"{TEST_JACKETT_URL}/dl/tracker/{'fail' if i == 6 else i}",
        }
        for i in range(12)
    ]

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(qb_handler),
        ),
        patch(
            "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
            return_value=_mock_async_client(jackett_handler),
        ),
    ):
        response = client.post("/downloads/send", headers=AUTH_HEADERS, json={"items": items})

    assert response.status_code == 200
    assert login_calls == 1
    assert max_active_fetches == 4, f"Expected full DOWNLOAD_BATCH_CONCURRENCY=4 overlap (saw {max_active_fetches})"

    data = response.json()
    assert data["queued"] == 10
    assert data["failed"] == 2
    assert [r["index"] for r in data["results"]] == list(range(12))
    assert [r["id"] for r in data["results"]] == [f"id-{i}" for i in range(12)]
    assert data["results"][3]["status"] == "failed"
    assert data["results"][6]["status"] == "failed"


def test_send_downloads_transmission_runs_concurrently_with_single_409_handshake(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091/transmission/rpc")
    monkeypatch.setenv("DOWNLOAD_BATCH_CONCURRENCY", "4")
    reset_settings_cache()

    handshake_409_count = 0
    active_fetches = 0
    max_active_fetches = 0
    concurrency_barrier = AsyncBarrier(4)
    barrier_entered = 0

    async def tr_handler(request: httpx.Request) -> httpx.Response:
        nonlocal handshake_409_count
        session_id = request.headers.get("X-Transmission-Session-Id")
        if session_id != "tr-concurrent-session":
            handshake_409_count += 1
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "tr-concurrent-session"})
        return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 1}}})

    async def jackett_handler(request: httpx.Request) -> httpx.Response:
        nonlocal active_fetches, max_active_fetches, barrier_entered
        active_fetches += 1
        max_active_fetches = max(max_active_fetches, active_fetches)
        try:
            if barrier_entered < 4:
                barrier_entered += 1
                await concurrency_barrier.wait()
            # Item 0 fails before reaching Transmission to verify lock handles non-zero first RPC caller
            if request.url.path.endswith("/0") or request.url.path.endswith("/7"):
                return httpx.Response(502, text="Upstream error")
            return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)
        finally:
            active_fetches -= 1

    items = [
        {"id": f"tr-{i}", "title": f"Torrent {i}", "download_url": f"{TEST_JACKETT_URL}/dl/tracker/{i}"}
        for i in range(12)
    ]

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(tr_handler),
        ),
        patch(
            "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
            return_value=_mock_async_client(jackett_handler),
        ),
    ):
        response = client.post("/downloads/send", headers=AUTH_HEADERS, json={"items": items})

    assert response.status_code == 200
    assert handshake_409_count == 1, f"Expected single 409 session handshake, saw {handshake_409_count}"
    assert max_active_fetches == 4, f"Expected full DOWNLOAD_BATCH_CONCURRENCY=4 overlap (saw {max_active_fetches})"

    data = response.json()
    assert data["queued"] == 10
    assert data["failed"] == 2
    assert [r["index"] for r in data["results"]] == list(range(12))
    assert [r["id"] for r in data["results"]] == [f"tr-{i}" for i in range(12)]
    assert data["results"][0]["status"] == "failed"
    assert data["results"][7]["status"] == "failed"


# ---------------------------------------------------------------------------
# Wave 6: Streaming proxy & magnet: redirect handling
# ---------------------------------------------------------------------------


def test_proxy_torrent_streams_multi_chunk_payload_and_closes_upstream(client: TestClient) -> None:
    # Build a valid bencoded torrent larger than 2 * STREAM_CHUNK_SIZE
    pieces_len = STREAM_CHUNK_SIZE * 2 + 100
    large_torrent = (
        b"d8:announce24:https://tracker.test/ann4:infod4:name4:test6:pieces"
        + str(pieces_len).encode("ascii")
        + b":"
        + (b"A" * pieces_len)
        + b"ee"
    )
    stream_closed = False

    class ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            step = 16384
            for offset in range(0, len(large_torrent), step):
                yield large_torrent[offset : offset + step]

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=ChunkedStream(),
            headers={"Content-Type": "application/x-bittorrent"},
        )

    with patch("app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(handler)):
        response = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/large"},
            headers=AUTH_HEADERS,
        )

    assert response.status_code == 200
    assert response.content == large_torrent
    assert stream_closed is True


def test_proxy_torrent_returns_302_for_single_and_multi_hop_magnet_redirects(client: TestClient) -> None:
    def single_hop(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": SAMPLE_MAGNET})

    with patch(
        "app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(single_hop)
    ):
        resp = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/magnet1"},
            headers=AUTH_HEADERS,
            follow_redirects=False,
        )
    assert resp.status_code == 302
    assert resp.headers["location"] == SAMPLE_MAGNET
    assert resp.headers["cache-control"] == "no-store"

    def multi_hop(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/dl/tracker/hop1":
            return httpx.Response(302, headers={"Location": "/dl/tracker/hop2"})
        return httpx.Response(302, headers={"Location": SAMPLE_MAGNET})

    with patch(
        "app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(multi_hop)
    ):
        resp_multi = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/hop1"},
            headers=AUTH_HEADERS,
            follow_redirects=False,
        )
    assert resp_multi.status_code == 302
    assert resp_multi.headers["location"] == SAMPLE_MAGNET

    # Malformed magnet: redirect returns 400
    def bad_magnet(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "magnet:"})

    with patch(
        "app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(bad_magnet)
    ):
        resp_bad = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/badmagnet"},
            headers=AUTH_HEADERS,
            follow_redirects=False,
        )
    assert resp_bad.status_code == 400


def test_send_downloads_handles_jackett_magnet_redirect_for_qb_and_transmission(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091/transmission/rpc")
    reset_settings_cache()

    qb_payloads: list[bytes] = []
    tr_payloads: list[dict[str, Any]] = []

    def dl_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "qbittorrent" and request.url.path == "/api/v2/torrents/add":
            qb_payloads.append(request.content)
            return httpx.Response(200, text="Ok.")
        if request.url.host == "transmission":
            if request.headers.get("X-Transmission-Session-Id") != "sess-mag":
                return httpx.Response(409, headers={"X-Transmission-Session-Id": "sess-mag"})
            tr_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 9}}})
        return httpx.Response(404)

    def jackett_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": SAMPLE_MAGNET})

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(dl_handler),
        ),
        patch(
            "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
            return_value=_mock_async_client(jackett_handler),
        ),
    ):
        resp_qb = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [{"id": "m1", "title": "Magnet Redirect", "download_url": f"{TEST_JACKETT_URL}/dl/t/1"}],
            },
        )
        resp_tr = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "transmission",
                "items": [{"id": "m2", "title": "Magnet Redirect", "download_url": f"{TEST_JACKETT_URL}/dl/t/2"}],
            },
        )

    assert resp_qb.status_code == 200
    assert resp_qb.json()["queued"] == 1
    assert parse_qs(qb_payloads[0].decode("utf-8"))["urls"] == [SAMPLE_MAGNET]

    assert resp_tr.status_code == 200
    assert resp_tr.json()["queued"] == 1
    assert tr_payloads[0]["arguments"]["filename"] == SAMPLE_MAGNET


# ---------------------------------------------------------------------------
# Wave 6: Pooled download client & cached sessions
# ---------------------------------------------------------------------------


def test_pooled_download_client_reuses_qbittorrent_and_transmission_sessions_and_recovers(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "qbuser")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "qbpass")
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091/transmission/rpc")
    reset_settings_cache()

    qb_logins = 0
    qb_adds = 0
    qb_expire_next = False
    tr_409s = 0
    tr_adds = 0
    tr_active_session = "sess-v1"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal qb_logins, qb_adds, qb_expire_next, tr_409s, tr_adds
        if request.url.host == "qbittorrent":
            if request.url.path == "/api/v2/auth/login":
                qb_logins += 1
                return httpx.Response(200, text="Ok.")
            if request.url.path == "/api/v2/torrents/add":
                if qb_expire_next:
                    qb_expire_next = False
                    return httpx.Response(403, text="Forbidden")
                qb_adds += 1
                return httpx.Response(200, text="Ok.")
        if request.url.host == "transmission":
            if request.headers.get("X-Transmission-Session-Id") != tr_active_session:
                tr_409s += 1
                return httpx.Response(409, headers={"X-Transmission-Session-Id": tr_active_session})
            tr_adds += 1
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": tr_adds}}})
        return httpx.Response(404)

    pooled_mock = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with patch.dict(
        "app.services.download_clients.http._download_http_clients",
        {"qbittorrent": pooled_mock, "transmission": pooled_mock},
        clear=True,
    ):
        # 5 consecutive single-item qBittorrent sends -> 1 login + 5 adds
        for i in range(5):
            r = client.post(
                "/downloads/send",
                headers=AUTH_HEADERS,
                json={"client_id": "qbittorrent", "items": [{"id": f"q{i}", "magnet_uri": SAMPLE_MAGNET}]},
            )
            assert r.status_code == 200
            assert r.json()["queued"] == 1
        assert qb_logins == 1
        assert qb_adds == 5

        # Expired qBittorrent session (403) transparently re-authenticates once and succeeds
        qb_expire_next = True
        r_reauth = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={"client_id": "qbittorrent", "items": [{"id": "q-reauth", "magnet_uri": SAMPLE_MAGNET}]},
        )
        assert r_reauth.status_code == 200
        assert r_reauth.json()["queued"] == 1
        assert qb_logins == 2

        # Credential change invalidates cached qBittorrent auth state
        monkeypatch.setenv("QBITTORRENT_PASSWORD", "qbpass-rotated")
        reset_settings_cache()
        r_rot = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={"client_id": "qbittorrent", "items": [{"id": "q-rot", "magnet_uri": SAMPLE_MAGNET}]},
        )
        assert r_rot.status_code == 200
        assert qb_logins == 3

        # 5 consecutive single-item Transmission sends -> 1 409 handshake + 5 adds
        for i in range(5):
            r = client.post(
                "/downloads/send",
                headers=AUTH_HEADERS,
                json={"client_id": "transmission", "items": [{"id": f"t{i}", "magnet_uri": SAMPLE_MAGNET}]},
            )
            assert r.status_code == 200
            assert r.json()["queued"] == 1
        assert tr_409s == 1
        assert tr_adds == 5

        # Rotated Transmission session triggers 1 refresh 409 and succeeds
        tr_active_session = "sess-v2"
        r_tr_rot = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={"client_id": "transmission", "items": [{"id": "t-rot", "magnet_uri": SAMPLE_MAGNET}]},
        )
        assert r_tr_rot.status_code == 200
        assert r_tr_rot.json()["queued"] == 1
        assert tr_409s == 2

    asyncio.run(pooled_mock.aclose())


# ---------------------------------------------------------------------------
# Wave 6: Batch transport fail-fast & monotonic batch deadline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("client_id", ["qbittorrent", "transmission"])
def test_send_downloads_aborts_batch_on_transport_error_with_at_most_one_jackett_fetch(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    client_id: str,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091/transmission/rpc")
    monkeypatch.setenv("DOWNLOAD_BATCH_CONCURRENCY", "1")
    reset_settings_cache()

    jackett_fetches = 0

    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    def jackett_handler(request: httpx.Request) -> httpx.Response:
        nonlocal jackett_fetches
        jackett_fetches += 1
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    items = [
        {"id": f"item-{i}", "title": f"Item {i}", "download_url": f"{TEST_JACKETT_URL}/dl/t/{i}"} for i in range(15)
    ]

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(offline_handler),
        ),
        patch(
            "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
            return_value=_mock_async_client(jackett_handler),
        ),
    ):
        response = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={"client_id": client_id, "items": items},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["queued"] == 0
    assert data["failed"] == 15
    assert jackett_fetches <= 1
    assert all(r["status"] == "failed" and r["error"] for r in data["results"])


def test_send_downloads_enforces_monotonic_batch_deadline(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("DOWNLOAD_BATCH_CONCURRENCY", "1")
    monkeypatch.setenv("DOWNLOAD_CLIENT_TIMEOUT_SECONDS", "0.25")
    monkeypatch.setenv("DOWNLOAD_BATCH_DEADLINE_SECONDS", "0.25")
    reset_settings_cache()

    async def slow_qb_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        await asyncio.sleep(0.08)
        return httpx.Response(200, text="Ok.")

    items = [{"id": f"d-{i}", "magnet_uri": f"magnet:?xt=urn:btih:{i + 1:040x}&dn=item-{i}"} for i in range(6)]
    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(slow_qb_handler),
    ):
        response = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={"client_id": "qbittorrent", "items": items},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["queued"] >= 1
    assert data["failed"] >= 1
    assert any("deadline" in (r["error"] or "").lower() for r in data["results"] if r["status"] == "failed")


# ---------------------------------------------------------------------------
# Wave 6: is_secure_url enforcement on download client URLs (CWE-319)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_download_clients_reject_remote_plaintext_http_urls_with_zero_outbound_requests(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://remote-qb.example.com:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "secret-qb-user")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "secret-qb-pass")
    monkeypatch.setenv("TRANSMISSION_URL", "http://remote-tr.example.com:9091")
    monkeypatch.setenv("TRANSMISSION_USERNAME", "secret-tr-user")
    monkeypatch.setenv("TRANSMISSION_PASSWORD", "secret-tr-pass")
    reset_settings_cache()

    outbound_requests: list[str] = []

    def trap_handler(request: httpx.Request) -> httpx.Response:
        outbound_requests.append(str(request.url))
        return httpx.Response(200, text="Ok.")

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(trap_handler),
    ):
        resp_clients = client.get("/downloads/clients", headers=AUTH_HEADERS)
        resp_send = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={"items": [{"magnet_uri": SAMPLE_MAGNET}]},
        )

    assert resp_clients.status_code == 200
    assert resp_clients.json() == {"clients": [], "default_client_id": None}
    assert resp_send.status_code == 503
    assert get_configured_clients() == []
    assert outbound_requests == []

    # Defense-in-depth: direct internal calls with credentials also refuse insecure URLs
    insecure_qb = ConfiguredClient(
        id="qbittorrent",
        type="qbittorrent",
        name="qBittorrent",
        url="http://remote-qb.example.com:8080",
        username="secret-qb-user",
        password="secret-qb-pass",
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=True,
        supports_tags=True,
        supports_paused=True,
    )
    insecure_tr = ConfiguredClient(
        id="transmission",
        type="transmission",
        name="Transmission",
        url="http://remote-tr.example.com:9091/transmission/rpc",
        username="secret-tr-user",
        password="secret-tr-pass",
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=False,
        supports_tags=False,
        supports_paused=True,
    )
    async with _mock_async_client(trap_handler) as mock_client:
        assert await _qb_login(mock_client, insecure_qb) is False
        with pytest.raises(DownloadClientConfigError, match="insecure URL"):
            await _transmission_rpc_call(mock_client, insecure_tr, {"method": "session-get"}, session_id=None)
    assert outbound_requests == []
    reset_download_client_state()


@pytest.mark.asyncio
async def test_torrent_proxy_stream_cleanup_unstarted_error_timeout_and_cancellation() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from app.config import get_settings
    from app.services.torrent_proxy import (
        ManagedTorrentStream,
        TorrentTimeoutError,
        open_jackett_torrent_stream,
    )
    from app.services.torrent_proxy.stream import _close_stream_resources

    # 1. _close_stream_resources closes owned_client even when response.aclose() raises
    bad_response = MagicMock(spec=httpx.Response)
    bad_response.aclose = AsyncMock(side_effect=RuntimeError("boom"))
    owned_client = MagicMock(spec=httpx.AsyncClient)
    owned_client.aclose = AsyncMock()
    with pytest.raises(RuntimeError, match="boom"):
        await _close_stream_resources(bad_response, owned_client)
    owned_client.aclose.assert_awaited_once()

    # 2. Unstarted ManagedTorrentStream.aclose() closes response and owned_client idempotently
    async def dummy_gen() -> AsyncIterator[bytes]:
        yield b"chunk"

    resp_mock = MagicMock(spec=httpx.Response)
    resp_mock.aclose = AsyncMock()
    client_mock = MagicMock(spec=httpx.AsyncClient)
    client_mock.aclose = AsyncMock()
    managed = ManagedTorrentStream(dummy_gen(), response=resp_mock, owned_client=client_mock)  # type: ignore[arg-type]
    await managed.aclose()
    await managed.aclose()
    resp_mock.aclose.assert_awaited_once()
    client_mock.aclose.assert_awaited_once()

    # 3. Mid-stream TimeoutError converts to TorrentTimeoutError and closes upstream
    stream_closed = False

    class SlowSecondChunkStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"d8:announce1:a4:infod4:name1:xee" + (b"x" * 100)
            await asyncio.sleep(5.0)
            yield b"never"

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    def slow_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=SlowSecondChunkStream(), headers={"Content-Type": "application/x-bittorrent"})

    settings_short = get_settings().model_copy(update={"TORRENT_PROXY_TIMEOUT_SECONDS": 0.15})
    result = await open_jackett_torrent_stream(
        f"{TEST_JACKETT_URL}/dl/tracker/slow",
        settings=settings_short,
        http_client=_mock_async_client(slow_handler),
        chunk_size=16,
    )
    assert result.stream is not None
    with pytest.raises(TorrentTimeoutError):
        async for _ in result.stream:
            pass
    assert stream_closed is True

    # 4. Cancellation during _pre_read_first_chunk still closes upstream response
    cancel_closed = False

    class BlockingFirstChunkStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            await asyncio.sleep(5.0)
            yield b"never"

        async def aclose(self) -> None:
            nonlocal cancel_closed
            cancel_closed = True

    def cancel_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, stream=BlockingFirstChunkStream(), headers={"Content-Type": "application/x-bittorrent"}
        )

    task = asyncio.create_task(
        open_jackett_torrent_stream(
            f"{TEST_JACKETT_URL}/dl/tracker/cancel",
            http_client=_mock_async_client(cancel_handler),
        )
    )
    await asyncio.sleep(0.03)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancel_closed is True


@pytest.mark.asyncio
async def test_probe_qbittorrent_runs_concurrently_coalesces_401_and_enforces_shared_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.download_clients import list_download_clients

    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "secret")
    monkeypatch.setenv("DOWNLOAD_CLIENT_TIMEOUT_SECONDS", "5.0")
    reset_settings_cache()

    login_calls = 0
    active_meta = 0
    max_active_meta = 0
    authed = False
    meta_barrier = AsyncBarrier(3)

    async def qb_handler(request: httpx.Request) -> httpx.Response:
        nonlocal login_calls, active_meta, max_active_meta, authed
        path = request.url.path
        if path == "/api/v2/auth/login":
            login_calls += 1
            authed = True
            return httpx.Response(200, text="Ok.")
        if path in ("/api/v2/torrents/categories", "/api/v2/torrents/tags", "/api/v2/app/defaultSavePath"):
            if not authed:
                return httpx.Response(403, text="Forbidden")
            active_meta += 1
            max_active_meta = max(max_active_meta, active_meta)
            try:
                await meta_barrier.wait()
                if path == "/api/v2/torrents/categories":
                    return httpx.Response(200, json={"movies": {"name": "movies"}})
                if path == "/api/v2/torrents/tags":
                    return httpx.Response(500, text="err")  # best-effort fallback -> []
                return httpx.Response(200, text="/downloads")
            finally:
                active_meta -= 1
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(qb_handler),
    ):
        resp = await asyncio.wait_for(list_download_clients(), timeout=5.0)

    assert len(resp.clients) == 1
    info = resp.clients[0]
    assert info.reachable is True
    assert info.categories == ["movies"]
    assert info.available_tags == []
    assert info.default_save_path == "/downloads"
    assert login_calls == 1
    assert max_active_meta == 3

    # Slow metadata endpoints stop at the shared deadline
    monkeypatch.setenv("DOWNLOAD_CLIENT_TIMEOUT_SECONDS", "0.08")
    reset_settings_cache()
    reset_download_client_state()
    slow_cancelled = asyncio.Event()

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            slow_cancelled.set()
            raise
        return httpx.Response(200, json={})

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(slow_handler),
    ):
        slow_resp = await asyncio.wait_for(list_download_clients(), timeout=5.0)

    assert slow_resp.clients[0].reachable is False
    assert slow_cancelled.is_set()


def test_qbittorrent_sid_cookie_never_leaks_to_transmission_on_same_host(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://127.0.0.1:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "secret")
    monkeypatch.setenv("TRANSMISSION_URL", "http://127.0.0.1:9091/transmission/rpc")
    reset_settings_cache()

    transmission_cookies: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8080:
            if request.url.path == "/api/v2/auth/login":
                return httpx.Response(200, text="Ok.", headers={"Set-Cookie": "SID=secret_qb_sid; Path=/"})
            if request.url.path == "/api/v2/torrents/categories":
                return httpx.Response(200, json={})
            if request.url.path == "/api/v2/torrents/tags":
                return httpx.Response(200, json=[])
            if request.url.path == "/api/v2/app/defaultSavePath":
                return httpx.Response(200, text="/downloads")
            return httpx.Response(200, text="Ok.")
        # Transmission on same host, different port
        transmission_cookies.append(request.headers.get("cookie", ""))
        return httpx.Response(200, json={"result": "success", "arguments": {"rpc-version": 17}})

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(handler),
    ):
        resp = client.get("/downloads/clients", headers=AUTH_HEADERS)

    assert resp.status_code == 200
    assert transmission_cookies
    assert all("SID=" not in cookie_hdr for cookie_hdr in transmission_cookies)


def test_qbittorrent_send_uses_filtered_hashes_and_deduplicates_within_batch(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "secret")
    reset_settings_cache()

    info_queries: list[str | None] = []
    add_count = 0

    def qb_handler(request: httpx.Request) -> httpx.Response:
        nonlocal add_count
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/info":
            info_queries.append(request.url.params.get("hashes"))
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/add":
            add_count += 1
            return httpx.Response(200, text="Ok.")
        return httpx.Response(404)

    def jackett_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(qb_handler),
        ),
        patch(
            "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
            return_value=_mock_async_client(jackett_handler),
        ),
    ):
        # Mixed batch with duplicate magnets AND duplicate .torrent URLs
        resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [
                    {"id": "m1", "magnet_uri": SAMPLE_MAGNET},
                    {"id": "m2", "magnet_uri": SAMPLE_MAGNET},
                    {"id": "t1", "title": "t1", "download_url": f"{TEST_JACKETT_URL}/dl/tracker/t1"},
                    {"id": "t2", "title": "t2", "download_url": f"{TEST_JACKETT_URL}/dl/tracker/t2"},
                ],
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["queued"] == 2
    assert data["duplicates"] == 2
    assert data["failed"] == 0
    assert [r["status"] for r in data["results"]] == ["queued", "duplicate", "queued", "duplicate"]
    assert add_count == 2
    # Never call /api/v2/torrents/info without a non-empty hashes query parameter
    assert len(info_queries) == 2
    assert all(q and len(q) >= 40 for q in info_queries)


# ---------------------------------------------------------------------------
# Wave 9: RFC 3986 semicolon path traversal & torrent metadata inspector tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_url", "jackett_url"),
    [
        ("https://jackett.test/dl/tracker;param/../../api/v2.0/server/config", "https://jackett.test"),
        ("https://jackett.test/dl/tracker;/../api/v2.0/indexers", "https://jackett.test"),
        ("https://jackett.test/dl/tracker;x/%2e%2e/%2e%2e/api/v2.0/indexers", "https://jackett.test"),
        ("https://jackett.test/dl/tracker%3bfoo/file.torrent", "https://jackett.test"),
        ("https://jackett.test/dl/tracker%3Bfoo/file.torrent", "https://jackett.test"),
        ("https://jackett.test/jackett/dl/tracker;foo/../../secret", "https://jackett.test/jackett"),
    ],
)
def test_validate_jackett_torrent_url_rejects_semicolon_path_smuggling(bad_url: str, jackett_url: str) -> None:
    with pytest.raises(TorrentUrlValidationError):
        validate_jackett_torrent_url(bad_url, jackett_url)


def test_validate_jackett_torrent_url_accepts_base_path_dl_url() -> None:
    validated = validate_jackett_torrent_url(
        "https://jackett.test/jackett/dl/tracker/?jackett_apikey=abc&file=test.torrent",
        "https://jackett.test/jackett",
    )
    assert validated == "https://jackett.test/jackett/dl/tracker/?jackett_apikey=abc&file=test.torrent"


def test_downloads_torrent_rejects_redirect_location_with_semicolon(client: TestClient) -> None:
    def redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": "/dl/tracker;smuggle/../../api/v2.0/server/config"},
        )

    with patch(
        "app.services.torrent_proxy.stream.get_torrent_proxy_client", return_value=_mock_async_client(redirect_handler)
    ):
        resp = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/start.torrent"},
            headers=AUTH_HEADERS,
        )

    assert resp.status_code == 400


def test_inspect_torrent_endpoint_single_and_multifile_with_redaction_and_suspicious_files(
    client: TestClient,
) -> None:
    # Unauthenticated -> 401
    unauth = client.get("/downloads/torrent/inspect", params={"url": f"{TEST_JACKETT_URL}/dl/tracker/a.torrent"})
    assert unauth.status_code == 401

    # Invalid / off-origin URL -> 400
    bad_url = client.get(
        "/downloads/torrent/inspect",
        params={"url": "https://evil.example/dl/tracker/a.torrent"},
        headers=AUTH_HEADERS,
    )
    assert bad_url.status_code == 400

    # Multi-file torrent with tracker passkeys and suspicious files
    multifile_torrent = _bencode(
        {
            "announce": "https://tracker.private.example:8443/announce?passkey=SUPER_SECRET_KEY&uid=42",
            "announce-list": [
                ["udp://open.tracker.example:6969/announce/secret_token"],
                ["https://tracker.private.example:8443/announce?passkey=SUPER_SECRET_KEY"],
            ],
            "comment": "Release pack comment",
            "creation date": 1700000123,
            "info": {
                "name": "Season.Pack.S01",
                "piece length": 262144,
                "pieces": b"1" * 60,
                "private": 1,
                "files": [
                    {"length": 1000, "path": ["Season 1", "ep01.mkv"]},
                    {"length": 2000, "path": ["Season 1", "ep02.mkv"]},
                    {"length": 500, "path": ["Extras", "readme.txt"]},
                    {"length": 128, "path": ["Extras", "codec_installer.exe"]},
                    {"length": 64, "path": ["run_me.ps1"]},
                ],
            },
        }
    )

    def torrent_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=multifile_torrent)

    with patch(
        "app.services.torrent_proxy.fetch.get_torrent_proxy_client", return_value=_mock_async_client(torrent_handler)
    ):
        resp = client.get(
            "/downloads/torrent/inspect",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/pack.torrent"},
            headers=AUTH_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "torrent"
    assert body["name"] == "Season.Pack.S01"
    assert body["total_size"] == 3692
    assert body["total_files"] == 5
    assert body["truncated"] is False
    assert len(body["files"]) == 5
    assert body["suspicious_files"] == ["Extras/codec_installer.exe", "run_me.ps1"]
    assert body["is_private"] is True
    assert body["comment"] == "Release pack comment"
    assert body["creation_date"] == 1700000123
    assert body["piece_length"] == 262144
    assert body["piece_count"] == 3
    assert len(body["info_hash"]) == 40
    # Trackers must ONLY contain scheme://host without passkeys, ports, or paths
    assert body["trackers"] == ["https://tracker.private.example", "udp://open.tracker.example"]
    assert "SUPER_SECRET_KEY" not in json.dumps(body)
    assert "secret_token" not in json.dumps(body)
    ext_map = {entry["extension"]: entry for entry in body["extensions"]}
    assert ext_map[".mkv"] == {"extension": ".mkv", "count": 2, "size": 3000}


def test_inspect_torrent_endpoint_truncates_at_500_files_and_handles_magnet_redirect(client: TestClient) -> None:
    many_files = [{"length": 10, "path": [f"file_{i:04d}.txt"]} for i in range(510)]
    large_torrent = _bencode(
        {
            "info": {
                "name": "HugePack",
                "piece length": 16384,
                "pieces": b"a" * 20,
                "files": many_files,
            }
        }
    )

    with patch(
        "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
        return_value=_mock_async_client(lambda req: httpx.Response(200, content=large_torrent)),
    ):
        resp = client.get(
            "/downloads/torrent/inspect",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/huge.torrent"},
            headers=AUTH_HEADERS,
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["total_files"] == 510
    assert len(data["files"]) == 500
    assert data["truncated"] is True
    assert data["total_size"] == 5100

    # Magnet redirect returns HTTP 200 with source="magnet" instead of 502
    magnet_target = "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567&dn=Ubuntu%2024.04%20ISO"
    with patch(
        "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
        return_value=_mock_async_client(lambda req: httpx.Response(302, headers={"Location": magnet_target})),
    ):
        mag_resp = client.get(
            "/downloads/torrent/inspect",
            params={"url": f"{TEST_JACKETT_URL}/dl/tracker/magnet_redirect"},
            headers=AUTH_HEADERS,
        )

    assert mag_resp.status_code == 200
    mag_data = mag_resp.json()
    assert mag_data["source"] == "magnet"
    assert mag_data["info_hash"] == "0123456789abcdef0123456789abcdef01234567"
    assert mag_data["name"] == "Ubuntu 24.04 ISO"
    assert mag_data["files"] == []


# ---------------------------------------------------------------------------
# Wave 12: qBittorrent batch hash-claim only after successful submission
# ---------------------------------------------------------------------------


def test_qbittorrent_batch_promotes_fallback_on_upfront_fetch_failure(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "secret")
    reset_settings_cache()

    from app.services.download_helpers import extract_torrent_bytes_infohash

    torrent_hash = extract_torrent_bytes_infohash(SAMPLE_TORRENT_BYTES)
    assert torrent_hash is not None
    add_count = 0

    def qb_handler(request: httpx.Request) -> httpx.Response:
        nonlocal add_count
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/add":
            add_count += 1
            return httpx.Response(200, text="Ok.")
        return httpx.Response(404)

    def jackett_handler(request: httpx.Request) -> httpx.Response:
        if "bad.torrent" in str(request.url):
            return httpx.Response(502, text="Upstream mirror failed")
        return httpx.Response(200, content=SAMPLE_TORRENT_BYTES)

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(qb_handler),
        ),
        patch(
            "app.services.torrent_proxy.fetch.get_torrent_proxy_client",
            return_value=_mock_async_client(jackett_handler),
        ),
    ):
        # Case 1: upfront-to-upfront fetch failure promotes item-1 and deduplicates item-2.
        resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [
                    {
                        "id": "u0",
                        "title": "Mirror 0",
                        "info_hash": torrent_hash,
                        "download_url": f"{TEST_JACKETT_URL}/dl/tracker/bad.torrent",
                    },
                    {
                        "id": "u1",
                        "title": "Mirror 1",
                        "info_hash": torrent_hash,
                        "download_url": f"{TEST_JACKETT_URL}/dl/tracker/good1.torrent",
                    },
                    {
                        "id": "u2",
                        "title": "Mirror 2",
                        "info_hash": torrent_hash,
                        "download_url": f"{TEST_JACKETT_URL}/dl/tracker/good2.torrent",
                    },
                ],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert [r["status"] for r in data["results"]] == ["failed", "queued", "duplicate"]
        assert data["queued"] == 1
        assert data["duplicates"] == 1
        assert data["failed"] == 1
        assert add_count == 1

        # Case 2: upfront-to-deferred fetch failure promotes deferred item-1 with the same resolved hash.
        add_count = 0
        resp2 = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [
                    {
                        "id": "d0",
                        "title": "Upfront Bad",
                        "info_hash": torrent_hash,
                        "download_url": f"{TEST_JACKETT_URL}/dl/tracker/bad.torrent",
                    },
                    {
                        "id": "d1",
                        "title": "Deferred Good",
                        "download_url": f"{TEST_JACKETT_URL}/dl/tracker/good-deferred.torrent",
                    },
                ],
            },
        )
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert [r["status"] for r in data2["results"]] == ["failed", "queued"]
        assert data2["queued"] == 1
        assert data2["duplicates"] == 0
        assert data2["failed"] == 1
        assert add_count == 1


def _configure_qb_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "secret")
    reset_settings_cache()


def test_qbittorrent_batch_promotes_fallback_on_submission_rejection(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_qb_env(monkeypatch)
    add_attempt = 0

    def qb_rejection_handler(request: httpx.Request) -> httpx.Response:
        nonlocal add_attempt
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/add":
            add_attempt += 1
            if add_attempt == 1:
                return httpx.Response(200, text="Fails.")
            if add_attempt == 2:
                return httpx.Response(415, text="Unsupported Media Type")
            return httpx.Response(200, text="Ok.")
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(qb_rejection_handler),
    ):
        resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [
                    {"id": "m0", "magnet_uri": SAMPLE_MAGNET},
                    {"id": "m1", "magnet_uri": SAMPLE_MAGNET},
                    {"id": "m2", "magnet_uri": SAMPLE_MAGNET},
                    {"id": "m3", "magnet_uri": SAMPLE_MAGNET},
                ],
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert [r["status"] for r in data["results"]] == ["failed", "failed", "queued", "duplicate"]
    assert data["queued"] == 1
    assert data["duplicates"] == 1
    assert data["failed"] == 2
    assert add_attempt == 3


def test_qbittorrent_batch_promotes_fallback_on_submission_exception(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_qb_env(monkeypatch)
    post_calls = 0

    async def flaky_post_add(*args: Any, **kwargs: Any) -> httpx.Response:
        nonlocal post_calls
        post_calls += 1
        if post_calls == 1:
            raise RuntimeError("transient client glitch")
        return httpx.Response(200, text="Ok.")

    def qb_info_only_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    with (
        patch(
            "app.services.download_clients.http._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(qb_info_only_handler),
        ),
        patch("app.services.download_clients.qbittorrent.batch._qb_post_add", side_effect=flaky_post_add),
    ):
        resp_exc = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [
                    {"id": "e0", "magnet_uri": SAMPLE_MAGNET},
                    {"id": "e1", "magnet_uri": SAMPLE_MAGNET},
                ],
            },
        )

    assert resp_exc.status_code == 200
    data_exc = resp_exc.json()
    assert [r["status"] for r in data_exc["results"]] == ["failed", "queued"]
    assert post_calls == 2


def test_qbittorrent_batch_aborts_same_hash_candidates_on_transport_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_qb_env(monkeypatch)

    def qb_transport_fail_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/add":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(qb_transport_fail_handler),
    ):
        resp_abort = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [
                    {"id": "a0", "magnet_uri": SAMPLE_MAGNET},
                    {"id": "a1", "magnet_uri": SAMPLE_MAGNET},
                ],
            },
        )

    assert resp_abort.status_code == 200
    data_abort = resp_abort.json()
    assert [r["status"] for r in data_abort["results"]] == ["failed", "failed"]
    assert data_abort["duplicates"] == 0
    assert data_abort["failed"] == 2


@pytest.mark.asyncio
async def test_inspect_jackett_torrent_ttl_cache_lru_mutation_isolation_and_error_non_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.torrent_proxy import inspect as inspect_module
    from app.services.torrent_proxy import inspect_cache as inspect_cache_module
    from app.services.torrent_proxy.validation import TorrentFetchResult

    fake_now = 100.0
    monkeypatch.setattr("app.services.torrent_proxy.inspect_cache.time.monotonic", lambda: fake_now)

    settings = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY="test-api-key",
        TORRENT_INSPECT_CACHE_TTL_SECONDS=60.0,
        TORRENT_INSPECT_CACHE_MAX_ENTRIES=2,
    )

    with pytest.raises(TorrentUrlValidationError):
        await inspect_module.inspect_jackett_torrent("https://evil.example/dl/bad", settings=settings)

    fetch_calls: list[str] = []
    fail_once = True

    async def fake_fetch(
        url: str,
        *,
        settings: Settings | None = None,
        http_client: Any = None,
        validate_bencode: bool = True,
    ) -> TorrentFetchResult:
        nonlocal fail_once
        fetch_calls.append(url)
        if "id=err" in url and fail_once:
            fail_once = False
            raise TorrentFetchError("upstream error")
        return TorrentFetchResult(torrent_bytes=SAMPLE_TORRENT_BYTES)

    monkeypatch.setattr(inspect_module, "fetch_jackett_torrent", fake_fetch)

    url1 = f"{TEST_JACKETT_URL}/dl/idx/?id=1&jackett_apikey=secret-token-value"
    url2 = f"{TEST_JACKETT_URL}/dl/idx/?id=2"
    url3 = f"{TEST_JACKETT_URL}/dl/idx/?id=3"
    url_err = f"{TEST_JACKETT_URL}/dl/idx/?id=err"

    # Sequential repeat uses cache (1 fetch instead of 2) and isolates caller mutations
    first = await inspect_module.inspect_jackett_torrent(url1, settings=settings)
    first["name"] = "MUTATED"
    first["files"].append({"index": 99, "path": "evil.exe", "size": 1})
    second = await inspect_module.inspect_jackett_torrent(url1, settings=settings)
    assert len(fetch_calls) == 1
    assert second["name"] != "MUTATED"
    assert len(second["files"]) == 1
    assert all("secret-token-value" not in key for key in inspect_cache_module._torrent_inspect_cache)

    # Failed fetches are never cached
    with pytest.raises(TorrentFetchError):
        await inspect_module.inspect_jackett_torrent(url_err, settings=settings)
    await inspect_module.inspect_jackett_torrent(url_err, settings=settings)
    assert len(fetch_calls) == 3

    # LRU eviction (max_entries=2): touch url1, insert url2 -> url_err evicted; insert url3 -> url2 evicted
    await inspect_module.inspect_jackett_torrent(url1, settings=settings)
    await inspect_module.inspect_jackett_torrent(url2, settings=settings)
    await inspect_module.inspect_jackett_torrent(url1, settings=settings)
    assert len(fetch_calls) == 4
    await inspect_module.inspect_jackett_torrent(url3, settings=settings)
    assert len(fetch_calls) == 5
    await inspect_module.inspect_jackett_torrent(url2, settings=settings)
    assert len(fetch_calls) == 6

    # TTL expiry triggers fresh fetch
    fake_now += 61.0
    await inspect_module.inspect_jackett_torrent(url2, settings=settings)
    assert len(fetch_calls) == 7

    # TTL=0 or max_entries=0 disables caching cleanly
    disabled = Settings(
        JACKETT_API_URL=TEST_JACKETT_URL,
        API_KEY="test-api-key",
        TORRENT_INSPECT_CACHE_TTL_SECONDS=0.0,
    )
    await inspect_module.inspect_jackett_torrent(url1, settings=disabled)
    await inspect_module.inspect_jackett_torrent(url1, settings=disabled)
    assert len(fetch_calls) == 9


@pytest.mark.asyncio
async def test_inspect_jackett_torrent_single_flight_coalescing_and_shutdown_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.torrent_proxy import (
        close_in_flight_torrent_inspects,
        inspect_jackett_torrent,
    )
    from app.services.torrent_proxy import inspect as inspect_module
    from app.services.torrent_proxy import inspect_cache as inspect_cache_module
    from app.services.torrent_proxy.validation import TorrentFetchResult

    settings = Settings(JACKETT_API_URL=TEST_JACKETT_URL, API_KEY="test-api-key")
    started = asyncio.Event()
    release = asyncio.Event()
    fetch_count = 0

    async def slow_fetch(
        url: str,
        *,
        settings: Settings | None = None,
        http_client: Any = None,
        validate_bencode: bool = True,
    ) -> TorrentFetchResult:
        nonlocal fetch_count
        fetch_count += 1
        started.set()
        await release.wait()
        return TorrentFetchResult(torrent_bytes=SAMPLE_TORRENT_BYTES)

    monkeypatch.setattr(inspect_module, "fetch_jackett_torrent", slow_fetch)
    url = f"{TEST_JACKETT_URL}/dl/idx/?id=coalesce"

    tasks = [asyncio.create_task(inspect_jackett_torrent(url, settings=settings)) for _ in range(5)]
    await asyncio.wait_for(started.wait(), timeout=5.0)
    await asyncio.sleep(0)

    # Cancelling one waiter leaves the other 4 coalesced callers intact
    tasks[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await tasks[0]

    release.set()
    results = await asyncio.gather(*tasks[1:])
    assert fetch_count == 1
    assert len(results) == 4
    assert all(res["info_hash"] == results[0]["info_hash"] for res in results)
    assert not inspect_cache_module._in_flight_torrent_inspects

    # Shutdown cleanup cancels detached in-flight tasks
    inspect_cache_module.reset_torrent_inspect_state()
    started2 = asyncio.Event()
    cancelled = asyncio.Event()

    async def hanging_fetch(
        url: str,
        *,
        settings: Settings | None = None,
        http_client: Any = None,
        validate_bencode: bool = True,
    ) -> TorrentFetchResult:
        started2.set()
        try:
            await asyncio.sleep(60.0)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return TorrentFetchResult(torrent_bytes=SAMPLE_TORRENT_BYTES)

    monkeypatch.setattr(inspect_module, "fetch_jackett_torrent", hanging_fetch)
    waiter = asyncio.create_task(inspect_jackett_torrent(f"{TEST_JACKETT_URL}/dl/idx/?id=hang", settings=settings))
    await asyncio.wait_for(started2.wait(), timeout=5.0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert inspect_cache_module._in_flight_torrent_inspects

    await close_in_flight_torrent_inspects()
    assert cancelled.is_set()
    assert not inspect_cache_module._in_flight_torrent_inspects
