import base64
import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import reset_settings_cache
from app.services.torrent_proxy import (
    TorrentUrlValidationError,
    sanitize_torrent_filename,
    validate_jackett_torrent_url,
)
from tests.conftest import TEST_APP_AUTH_TOKEN, TEST_JACKETT_URL

AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}
SAMPLE_TORRENT_BYTES = b"d8:announce24:https://tracker.test/ann4:infod4:name4:teste"
SAMPLE_MAGNET = "magnet:?xt=urn:btih:abcdef0123456789abcdef0123456789abcdef01"


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def _mock_async_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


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
        == "HTTPS://JACKETT.TEST:443/dl/tracker/file.torrent"
    )
    assert (
        validate_jackett_torrent_url(
            "http://jackett:9117/dl/tracker/file.torrent",
            "http://jackett:9117",
        )
        == "http://jackett:9117/dl/tracker/file.torrent"
    )


@pytest.mark.parametrize(
    "bad_url,jackett_url",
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
    monkeypatch.setenv("QBITTORRENT_URL", "http://qb.internal:8080/")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "qbadmin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "super-secret-qb-pass")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_CATEGORY", "movies")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_TAGS", "jackett, hd")
    monkeypatch.setenv("QBITTORRENT_DEFAULT_PAUSED", "true")
    monkeypatch.setenv("TRANSMISSION_URL", "http://tr.internal:9091")
    monkeypatch.setenv("TRANSMISSION_USERNAME", "truser")
    monkeypatch.setenv("TRANSMISSION_PASSWORD", "super-secret-tr-pass")
    monkeypatch.setenv("TRANSMISSION_DEFAULT_PAUSED", "false")
    monkeypatch.setenv("DOWNLOAD_CLIENT_DEFAULT", "transmission")
    reset_settings_cache()

    tr_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal tr_calls
        url = str(request.url)
        if url == "http://qb.internal:8080/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if url == "http://qb.internal:8080/api/v2/torrents/categories":
            return httpx.Response(200, json={"tv": {"name": "tv"}, "movies": {"name": "movies"}})
        if url == "http://tr.internal:9091/transmission/rpc":
            tr_calls += 1
            if tr_calls == 1:
                return httpx.Response(409, headers={"X-Transmission-Session-Id": "sess-123"})
            assert request.headers.get("X-Transmission-Session-Id") == "sess-123"
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(404)

    with patch(
        "app.services.download_clients._create_download_http_client",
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
            "default_category": "movies",
            "default_tags": ["jackett", "hd"],
            "default_paused": True,
            "supports_categories": True,
            "supports_tags": True,
            "supports_paused": True,
        },
        {
            "id": "transmission",
            "type": "transmission",
            "name": "Transmission",
            "configured": True,
            "reachable": True,
            "categories": [],
            "default_category": None,
            "default_tags": [],
            "default_paused": False,
            "supports_categories": False,
            "supports_tags": False,
            "supports_paused": True,
        },
    ]


def test_get_download_clients_gracefully_handles_unreachable_client(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qb.offline:8080")
    monkeypatch.setenv("QBITTORRENT_USERNAME", "admin")
    monkeypatch.setenv("QBITTORRENT_PASSWORD", "top-secret-password")
    reset_settings_cache()

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connection timed out")

    with patch(
        "app.services.download_clients._create_download_http_client",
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

    with patch("app.services.torrent_proxy.get_http_client", return_value=_mock_async_client(handler)):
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

    with patch("app.services.torrent_proxy.get_http_client", return_value=_mock_async_client(redirect_handler)):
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

    with patch("app.services.torrent_proxy.get_http_client", return_value=_mock_async_client(redirect_handler)):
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

    with patch("app.services.torrent_proxy.get_http_client", return_value=_mock_async_client(large_handler)):
        resp_large = client.get(
            "/downloads/torrent",
            params={"url": f"{TEST_JACKETT_URL}/dl/big"},
            headers=AUTH_HEADERS,
        )
    assert resp_large.status_code == 413

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out")

    with patch("app.services.torrent_proxy.get_http_client", return_value=_mock_async_client(timeout_handler)):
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
    monkeypatch.setenv("QBITTORRENT_URL", "http://qb.internal:8080")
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
            "app.services.download_clients._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(qb_handler),
        ),
        patch("app.services.torrent_proxy.get_http_client", return_value=_mock_async_client(jackett_handler)),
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
    monkeypatch.setenv("TRANSMISSION_URL", "http://tr.internal:9091/transmission/rpc")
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
            "app.services.download_clients._create_download_http_client",
            side_effect=lambda timeout: _mock_async_client(tr_handler),
        ),
        patch("app.services.torrent_proxy.get_http_client", return_value=_mock_async_client(jackett_handler)),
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
    monkeypatch.setenv("QBITTORRENT_URL", "http://qb.internal:8080")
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
