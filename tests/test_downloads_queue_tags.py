import hashlib
import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import reset_settings_cache
from app.services.download_helpers import (
    extract_magnet_infohash,
    extract_torrent_bytes_infohash,
    parse_allowed_save_paths,
    validate_save_path,
)
from tests.conftest import TEST_APP_AUTH_TOKEN, TEST_JACKETT_URL
from tests.conftest import mock_async_client as _mock_async_client

AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}
SAMPLE_TORRENT_BYTES = b"d8:announce24:https://tracker.test/ann4:infod4:name4:testee"
SAMPLE_TORRENT_HASH = hashlib.sha1(b"d4:name4:teste", usedforsecurity=False).hexdigest().lower()
SAMPLE_HASH_A = "abcdef0123456789abcdef0123456789abcdef01"
SAMPLE_HASH_B = "0123456789abcdef0123456789abcdef01234567"
SAMPLE_MAGNET_A = f"magnet:?xt=urn:btih:{SAMPLE_HASH_A.upper()}&dn=ReleaseA"
SAMPLE_MAGNET_B = f"magnet:?xt=urn:btih:{SAMPLE_HASH_B}&dn=ReleaseB"
# Base32 encoding of 20 zero bytes -> 40 hex zeros
SAMPLE_B32_HASH_HEX = "0" * 40
SAMPLE_MAGNET_B32 = "magnet:?xt=urn:btih:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"


@pytest.fixture
def client() -> Iterator[TestClient]:
    from app.services.download_clients import http as dc_http

    with TestClient(app) as test_client:
        dc_http._download_http_clients.clear()
        yield test_client


# ---------------------------------------------------------------------------
# Save-path allowlist & infohash extraction unit tests
# ---------------------------------------------------------------------------


def test_parse_and_validate_save_path_allowlist() -> None:
    assert parse_allowed_save_paths("/downloads/movies, /downloads/tv/ , relative/bad, /a/../b") == (
        "/downloads/movies",
        "/downloads/tv",
    )
    assert validate_save_path(None, "") is None
    assert validate_save_path("  ", "") is None
    assert validate_save_path("/downloads/movies", "/downloads/movies,/downloads/tv") == "/downloads/movies"
    assert validate_save_path("/downloads/movies/4k/", "/downloads/movies") == "/downloads/movies/4k"


@pytest.mark.parametrize(
    "bad_path,allowlist",
    [
        ("/downloads/movies", ""),  # allowlist not configured
        ("downloads/movies", "/downloads/movies"),  # relative path
        ("/downloads/movies/../tv", "/downloads/movies,/downloads/tv"),  # traversal segment
        ("/downloads/movies\x00/x", "/downloads/movies"),  # null byte
        ("/downloads\\movies", "/downloads/movies"),  # backslash
        ("/downloads/movies2", "/downloads/movies"),  # prefix confusion
        ("/etc/passwd", "/downloads/movies"),  # outside allowlist
    ],
)
def test_validate_save_path_rejects_unsafe_paths(bad_path: str, allowlist: str) -> None:
    with pytest.raises(ValueError):
        validate_save_path(bad_path, allowlist)


def test_extract_infohashes() -> None:
    assert extract_magnet_infohash(SAMPLE_MAGNET_A) == SAMPLE_HASH_A
    assert extract_magnet_infohash(SAMPLE_MAGNET_B32) == SAMPLE_B32_HASH_HEX
    assert extract_magnet_infohash("magnet:?dn=NoHash") is None
    assert extract_torrent_bytes_infohash(SAMPLE_TORRENT_BYTES) == SAMPLE_TORRENT_HASH
    assert extract_torrent_bytes_infohash(b"not-bencode") is None


# ---------------------------------------------------------------------------
# Feature 2: GET /downloads/torrents & POST /downloads/torrents/action
# ---------------------------------------------------------------------------


def test_download_queue_routes_require_bearer_auth(client: TestClient) -> None:
    assert client.get("/downloads/torrents").status_code == 401
    assert (
        client.post(
            "/downloads/torrents/action",
            json={"hashes": [SAMPLE_HASH_A], "action": "pause"},
        ).status_code
        == 401
    )


def test_get_download_torrents_qbittorrent_and_errors(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unconfigured -> 503
    resp_unconf = client.get("/downloads/torrents", headers=AUTH_HEADERS)
    assert resp_unconf.status_code == 503

    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    reset_settings_cache()

    # Unknown client_id -> 400
    resp_unknown = client.get("/downloads/torrents", params={"client_id": "deluge"}, headers=AUTH_HEADERS)
    assert resp_unknown.status_code == 400

    def qb_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(
                200,
                json=[
                    {
                        "hash": SAMPLE_HASH_A.upper(),
                        "name": "Ubuntu 24.04",
                        "state": "downloading",
                        "progress": 0.64,
                        "size": 4000000000,
                        "dlspeed": 10485760,
                        "upspeed": 512000,
                        "eta": 180,
                        "category": "isos",
                        "tags": "linux, 64bit",
                        "save_path": "/downloads/isos",
                    },
                    {
                        "hash": SAMPLE_HASH_B,
                        "name": "Debian 12",
                        "state": "pausedUP",
                        "progress": 1.0,
                        "size": 2000000000,
                        "dlspeed": 0,
                        "upspeed": 0,
                        "eta": 8640000,
                        "category": "",
                        "tags": "",
                    },
                ],
            )
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(qb_handler),
    ):
        response = client.get("/downloads/torrents", params={"client_id": "qbittorrent"}, headers=AUTH_HEADERS)

    assert response.status_code == 200
    data = response.json()
    assert data["client_id"] == "qbittorrent"
    assert len(data["torrents"]) == 2
    assert data["torrents"][0] == {
        "info_hash": SAMPLE_HASH_A,
        "name": "Ubuntu 24.04",
        "state": "downloading",
        "raw_state": "downloading",
        "progress": 0.64,
        "size": 4000000000,
        "download_speed": 10485760,
        "upload_speed": 512000,
        "eta": 180,
        "category": "isos",
        "tags": ["linux", "64bit"],
        "save_path": "/downloads/isos",
        "ratio": None,
        "seeding_time": None,
        "num_seeds": None,
        "num_leechs": None,
        "added_on": None,
        "error_message": None,
        "sequential_download": None,
        "first_last_piece_prio": None,
        "ratio_limit": None,
        "seeding_time_limit": None,
        "download_limit": None,
        "upload_limit": None,
    }
    assert data["torrents"][1]["state"] == "paused"
    assert data["torrents"][1]["eta"] is None
    assert data["torrents"][1]["category"] is None
    assert data["torrents"][1]["tags"] == []

    # Unreachable client -> 502
    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(fail_handler),
    ):
        err_resp = client.get("/downloads/torrents", headers=AUTH_HEADERS)
    assert err_resp.status_code == 502


def test_get_download_torrents_transmission(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091")
    reset_settings_cache()

    def tr_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["method"] == "torrent-get"
        return httpx.Response(
            200,
            json={
                "result": "success",
                "arguments": {
                    "torrents": [
                        {
                            "hashString": SAMPLE_HASH_A.upper(),
                            "name": "Linux Mint",
                            "status": 6,
                            "percentDone": 1.0,
                            "totalSize": 3000000000,
                            "rateDownload": 0,
                            "rateUpload": 204800,
                            "eta": -1,
                            "labels": ["linux", "seeding"],
                            "downloadDir": "/downloads/linux",
                            "error": 0,
                        },
                        {
                            "hashString": SAMPLE_HASH_B,
                            "name": "Broken Release",
                            "status": 4,
                            "percentDone": 0.25,
                            "totalSize": 1000000,
                            "rateDownload": 0,
                            "rateUpload": 0,
                            "eta": -2,
                            "labels": [],
                            "downloadDir": "/downloads",
                            "error": 3,
                        },
                    ]
                },
            },
        )

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(tr_handler),
    ):
        response = client.get("/downloads/torrents", params={"client_id": "transmission"}, headers=AUTH_HEADERS)

    assert response.status_code == 200
    data = response.json()
    assert data["client_id"] == "transmission"
    assert data["torrents"][0]["info_hash"] == SAMPLE_HASH_A
    assert data["torrents"][0]["state"] == "seeding"
    assert data["torrents"][0]["eta"] is None
    assert data["torrents"][0]["tags"] == ["linux", "seeding"]
    assert data["torrents"][0]["save_path"] == "/downloads/linux"
    assert data["torrents"][1]["state"] == "error"


def test_torrent_actions_qbittorrent_v4_and_v5_fallback(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    reset_settings_cache()

    calls: list[tuple[str, str]] = []

    def qb_handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, request.content.decode("utf-8")))
        if request.url.path == "/api/v2/torrents/pause":
            return httpx.Response(404)  # simulate qBittorrent v5.0+
        if request.url.path in ("/api/v2/torrents/stop", "/api/v2/torrents/resume", "/api/v2/torrents/delete"):
            return httpx.Response(200, text="Ok.")
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(qb_handler),
    ):
        # Invalid hash -> 400
        bad_resp = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"hashes": ["not-a-valid-hash"], "action": "pause"},
        )
        assert bad_resp.status_code == 400

        pause_resp = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"hashes": [SAMPLE_HASH_A.upper(), SAMPLE_HASH_A], "action": "pause"},
        )
        resume_resp = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"hashes": [SAMPLE_HASH_A], "action": "resume"},
        )
        remove_resp = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"hashes": [SAMPLE_HASH_A, SAMPLE_HASH_B], "action": "remove", "delete_files": True},
        )

    assert pause_resp.status_code == 200
    assert pause_resp.json()["hashes"] == [SAMPLE_HASH_A]
    assert resume_resp.status_code == 200
    assert remove_resp.status_code == 200
    assert any(path == "/api/v2/torrents/stop" for path, _ in calls)
    assert any(path == "/api/v2/torrents/resume" for path, _ in calls)
    delete_body = next(body for path, body in calls if path == "/api/v2/torrents/delete")
    assert "deleteFiles=true" in delete_body


def test_torrent_actions_transmission(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091")
    reset_settings_cache()

    rpc_calls: list[dict[str, Any]] = []

    def tr_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rpc_calls.append(body)
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(tr_handler),
    ):
        for action in ("pause", "resume", "remove"):
            resp = client.post(
                "/downloads/torrents/action",
                headers=AUTH_HEADERS,
                json={"client_id": "transmission", "hashes": [SAMPLE_HASH_A], "action": action},
            )
            assert resp.status_code == 200

    assert rpc_calls[0] == {"method": "torrent-stop", "arguments": {"ids": [SAMPLE_HASH_A]}}
    assert rpc_calls[1] == {"method": "torrent-start", "arguments": {"ids": [SAMPLE_HASH_A]}}
    assert rpc_calls[2] == {
        "method": "torrent-remove",
        "arguments": {"ids": [SAMPLE_HASH_A], "delete-local-data": False},
    }


# ---------------------------------------------------------------------------
# Feature 2: Duplicate detection during POST /downloads/send
# ---------------------------------------------------------------------------


def test_send_downloads_detects_duplicates_in_qbittorrent_and_transmission(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091")
    reset_settings_cache()

    qb_add_calls = 0

    def qb_handler(request: httpx.Request) -> httpx.Response:
        nonlocal qb_add_calls
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(
                200,
                json=[
                    {"hash": SAMPLE_HASH_A},
                    {"hash": SAMPLE_TORRENT_HASH},
                ],
            )
        if request.url.path == "/api/v2/torrents/add":
            qb_add_calls += 1
            return httpx.Response(200, text="Ok.")
        return httpx.Response(404)

    def tr_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["arguments"].get("filename") == SAMPLE_MAGNET_A:
            return httpx.Response(
                200,
                json={"result": "success", "arguments": {"torrent-duplicate": {"id": 7, "hashString": SAMPLE_HASH_A}}},
            )
        return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 8}}})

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
        qb_resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [
                    {"id": "1", "title": "Dup Magnet", "magnet_uri": SAMPLE_MAGNET_A},
                    {"id": "2", "title": "New Magnet", "magnet_uri": SAMPLE_MAGNET_B},
                    {"id": "3", "title": "Dup Torrent", "download_url": f"{TEST_JACKETT_URL}/dl/dup.torrent"},
                ],
            },
        )

    assert qb_resp.status_code == 200
    qb_data = qb_resp.json()
    assert qb_data["queued"] == 1
    assert qb_data["duplicates"] == 2
    assert qb_data["failed"] == 0
    assert [r["status"] for r in qb_data["results"]] == ["duplicate", "queued", "duplicate"]
    assert qb_add_calls == 1

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(tr_handler),
    ):
        tr_resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "transmission",
                "items": [
                    {"id": "1", "title": "Dup Magnet", "magnet_uri": SAMPLE_MAGNET_A},
                    {"id": "2", "title": "New Magnet", "magnet_uri": SAMPLE_MAGNET_B},
                ],
            },
        )

    assert tr_resp.status_code == 200
    tr_data = tr_resp.json()
    assert tr_data["queued"] == 1
    assert tr_data["duplicates"] == 1
    assert tr_data["failed"] == 0
    assert [r["status"] for r in tr_data["results"]] == ["duplicate", "queued"]


# ---------------------------------------------------------------------------
# Feature 3: Tag/label discovery, category save paths, and allowlisted save paths
# ---------------------------------------------------------------------------


def test_probe_discovers_tags_category_save_paths_and_transmission_rpc_labels(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091")
    monkeypatch.setenv("TRANSMISSION_DEFAULT_LABELS", "jackett, 4k")
    monkeypatch.setenv("DOWNLOAD_ALLOWED_SAVE_PATHS", "/downloads/movies,/downloads/tv")
    reset_settings_cache()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://qbittorrent:8080/api/v2/torrents/categories":
            return httpx.Response(
                200,
                json={
                    "tv": {"name": "tv", "savePath": "/downloads/tv"},
                    "movies": {"name": "movies", "savePath": "/downloads/movies"},
                    "misc": {"name": "misc", "savePath": ""},
                },
            )
        if url == "http://qbittorrent:8080/api/v2/torrents/tags":
            return httpx.Response(200, json=["remux", "4k", "hdr", "4k"])
        if url == "http://qbittorrent:8080/api/v2/app/defaultSavePath":
            return httpx.Response(200, text="/downloads/default")
        if url == "http://transmission:9091/transmission/rpc":
            body = json.loads(request.content.decode("utf-8"))
            if body["method"] == "session-get":
                return httpx.Response(
                    200,
                    json={"result": "success", "arguments": {"rpc-version": 17, "download-dir": "/downloads/tr"}},
                )
            if body["method"] == "torrent-get":
                return httpx.Response(
                    200,
                    json={
                        "result": "success",
                        "arguments": {
                            "torrents": [
                                {"labels": ["linux", "iso"]},
                                {"labels": ["4k", "linux"]},
                            ]
                        },
                    },
                )
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(handler),
    ):
        response = client.get("/downloads/clients", headers=AUTH_HEADERS)

    assert response.status_code == 200
    clients = {c["id"]: c for c in response.json()["clients"]}

    qb = clients["qbittorrent"]
    assert qb["categories"] == ["misc", "movies", "tv"]
    assert qb["category_save_paths"] == {"movies": "/downloads/movies", "tv": "/downloads/tv"}
    assert qb["available_tags"] == ["4k", "hdr", "remux"]
    assert qb["default_save_path"] == "/downloads/default"
    assert qb["supports_save_path"] is True

    tr = clients["transmission"]
    assert tr["supports_tags"] is True
    assert tr["default_tags"] == ["jackett", "4k"]
    assert tr["available_tags"] == ["4k", "iso", "linux"]
    assert tr["default_save_path"] == "/downloads/tr"
    assert tr["supports_save_path"] is True


def test_send_forwards_allowlisted_save_path_and_transmission_labels(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091")
    monkeypatch.setenv("TRANSMISSION_DEFAULT_LABELS", "default-lbl")
    monkeypatch.setenv("DOWNLOAD_ALLOWED_SAVE_PATHS", "/downloads/movies,/downloads/tv")
    reset_settings_cache()

    qb_payloads: list[str] = []
    tr_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v2/torrents/add":
            qb_payloads.append(request.content.decode("utf-8"))
            return httpx.Response(200, text="Ok.")
        if request.url.path == "/transmission/rpc":
            body = json.loads(request.content.decode("utf-8"))
            tr_payloads.append(body)
            if body["method"] == "session-get":
                return httpx.Response(200, json={"result": "success", "arguments": {"rpc-version": 16}})
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 1}}})
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(handler),
    ):
        # Rejected save_path -> 400
        bad_path = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "save_path": "/downloads/movies/../secret",
                "items": [{"magnet_uri": SAMPLE_MAGNET_A}],
            },
        )
        assert bad_path.status_code == 400

        # Valid save_path to qBittorrent
        qb_ok = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "save_path": "/downloads/movies/4k",
                "items": [{"magnet_uri": SAMPLE_MAGNET_A}],
            },
        )
        assert qb_ok.status_code == 200
        assert "savepath=%2Fdownloads%2Fmovies%2F4k" in qb_payloads[0]

        # Valid save_path + default labels to Transmission RPC >= 16
        tr_ok = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "transmission",
                "save_path": "/downloads/tv/show",
                "items": [{"magnet_uri": SAMPLE_MAGNET_B}],
            },
        )
        assert tr_ok.status_code == 200

    add_call = next(p for p in tr_payloads if p["method"] == "torrent-add")
    assert add_call["arguments"]["download-dir"] == "/downloads/tv/show"
    assert add_call["arguments"]["labels"] == ["default-lbl"]


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"not-bencode",
        b"d-1:a4:infod4:name1:xee",  # negative string length
        b"d04:infod4:name1:xee",  # leading zero in string length
        b"d99999999999999999999:a4:infod4:name1:xee",  # length overflow
        b"d4:info4:not-a-dicte",  # non-dict info
        b"d4:infod4:name4:test",  # truncated
        b"d4:infod4:name4:testeeTRAILING",  # trailing bytes
        b"d4:infod1:a" + (b"l" * 70) + (b"e" * 70) + b"ee",  # excessive nesting depth
        b"d4:infod1:ai-0eee",  # negative zero integer
        b"d4:infod1:ai01eee",  # leading zero integer
    ],
)
def test_extract_torrent_bytes_infohash_rejects_malformed_bencode(payload: bytes) -> None:
    from app.services.download_helpers import extract_torrent_bytes_infohash

    assert extract_torrent_bytes_infohash(payload) is None


def test_get_download_torrents_handles_malformed_json_nonfinite_progress_and_openapi_parity(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.download_clients import DownloadTorrentsResponse
    from app.services.download_helpers import normalize_qb_torrent

    # Non-finite progress values (NaN / Inf) clamp to 0.0 instead of breaking strict JSON
    nan_item = normalize_qb_torrent({"hash": "a" * 40, "name": "nan", "progress": float("nan")})
    inf_item = normalize_qb_torrent({"hash": "b" * 40, "name": "inf", "progress": float("inf")})
    assert nan_item is not None and nan_item["progress"] == 0.0
    assert inf_item is not None and inf_item["progress"] == 0.0

    # OpenAPI schema still exposes DownloadTorrentsResponse
    openapi = client.get("/openapi.json").json()
    torrents_get = openapi["paths"]["/downloads/torrents"]["get"]
    schema_ref = torrents_get["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    assert schema_ref.endswith("/DownloadTorrentsResponse")

    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    reset_settings_cache()

    # Malformed upstream JSON -> HTTP 502
    def malformed_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{invalid-json", headers={"content-type": "application/json"})

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(malformed_handler),
    ):
        bad_resp = client.get("/downloads/torrents", headers=AUTH_HEADERS)
    assert bad_resp.status_code == 502

    # Valid upstream JSON -> exact schema parity with DownloadTorrentsResponse
    def valid_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps(
                [
                    {
                        "hash": "a" * 40,
                        "name": "Ubuntu ISO",
                        "state": "downloading",
                        "progress": 0.5,
                        "size": 1000,
                        "dlspeed": 100,
                        "upspeed": 10,
                        "eta": 5,
                        "category": "linux",
                        "tags": "iso, fast",
                        "save_path": "/downloads",
                        "added_on": 1700000000,
                    }
                ]
            ).encode("utf-8"),
        )

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(valid_handler),
    ):
        ok_resp = client.get("/downloads/torrents", headers=AUTH_HEADERS)
    assert ok_resp.status_code == 200
    parsed = DownloadTorrentsResponse.model_validate(ok_resp.json())
    assert parsed.client_id == "qbittorrent"
    assert len(parsed.torrents) == 1
    assert parsed.torrents[0].tags == ["iso", "fast"]


# ---------------------------------------------------------------------------
# Wave 9: Queue telemetry, graceful degradation, alt-speed limit, and recheck
# ---------------------------------------------------------------------------


def test_normalize_qb_and_transmission_extended_telemetry_fields() -> None:
    from app.services.download_helpers import normalize_qb_torrent, normalize_transmission_torrent

    qb = normalize_qb_torrent(
        {
            "hash": SAMPLE_HASH_A,
            "name": "Debian ISO",
            "state": "uploading",
            "progress": 1.0,
            "size": 1000,
            "dlspeed": 0,
            "upspeed": 500,
            "eta": 8640000,
            "ratio": 2.34567,
            "seeding_time": 7200,
            "num_seeds": 12,
            "num_leechs": 3,
            "added_on": 1700000000,
            "tracker_msg": "Tracker error: unregistered",
        }
    )
    assert qb is not None
    assert qb["ratio"] == 2.3457
    assert qb["seeding_time"] == 7200
    assert qb["num_seeds"] == 12
    assert qb["num_leechs"] == 3
    assert qb["added_on"] == 1700000000
    assert qb["error_message"] == "Tracker error: unregistered"

    tr = normalize_transmission_torrent(
        {
            "hashString": SAMPLE_HASH_B,
            "name": "Fedora ISO",
            "status": 6,
            "percentDone": 1.0,
            "totalSize": 2000,
            "rateDownload": 0,
            "rateUpload": 800,
            "eta": -1,
            "uploadRatio": 1.5,
            "secondsSeeding": 3600,
            "peersSendingToUs": 0,
            "peersGettingFromUs": 4,
            "addedDate": 1700001234,
            "errorString": "Disk full",
        }
    )
    assert tr is not None
    assert tr["ratio"] == 1.5
    assert tr["seeding_time"] == 3600
    assert tr["num_seeds"] == 0
    assert tr["num_leechs"] == 4
    assert tr["added_on"] == 1700001234
    assert tr["error_message"] == "Disk full"


def test_qb_telemetry_graceful_degradation_recheck_and_speed_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QBITTORRENT_URL", "http://qbittorrent:8080")
    reset_settings_cache()

    speed_mode = "0"
    recheck_called = False

    def qb_handler(request: httpx.Request) -> httpx.Response:
        nonlocal speed_mode, recheck_called
        path = request.url.path
        if path == "/api/v2/auth/login":
            return httpx.Response(200, text="Ok.")
        if path == "/api/v2/torrents/info":
            return httpx.Response(
                200, json=[{"hash": SAMPLE_HASH_A, "name": "ISO", "state": "downloading", "progress": 0.5}]
            )
        if path == "/api/v2/transfer/info":
            return httpx.Response(200, json={"dl_info_speed": 1024, "up_info_speed": 256})
        if path == "/api/v2/transfer/speedLimitsMode":
            return httpx.Response(200, text=speed_mode)
        if path == "/api/v2/sync/maindata":
            # Simulate secondary endpoint failure -> graceful degradation (free_space_bytes=None)
            return httpx.Response(500, text="Internal error")
        if path == "/api/v2/transfer/toggleSpeedLimitsMode":
            speed_mode = "1" if speed_mode == "0" else "0"
            return httpx.Response(200, text="Ok.")
        if path == "/api/v2/torrents/recheck":
            recheck_called = True
            return httpx.Response(200, text="Ok.")
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(qb_handler),
    ):
        list_resp = client.get("/downloads/torrents", params={"client_id": "qbittorrent"}, headers=AUTH_HEADERS)
        assert list_resp.status_code == 200
        body = list_resp.json()
        assert body["download_speed"] == 1024
        assert body["upload_speed"] == 256
        assert body["alt_speed_enabled"] is False
        assert body.get("free_space_bytes") is None

        # Toggle alt-speed (omitted -> toggles False to True)
        toggle_resp = client.post("/downloads/speed-limit", json={"client_id": "qbittorrent"}, headers=AUTH_HEADERS)
        assert toggle_resp.status_code == 200
        assert toggle_resp.json() == {"client_id": "qbittorrent", "alt_speed_enabled": True}

        # Explicit set to False
        set_resp = client.post(
            "/downloads/speed-limit",
            json={"client_id": "qbittorrent", "alt_speed_enabled": False},
            headers=AUTH_HEADERS,
        )
        assert set_resp.status_code == 200
        assert set_resp.json() == {"client_id": "qbittorrent", "alt_speed_enabled": False}

        # Recheck action
        recheck_resp = client.post(
            "/downloads/torrents/action",
            json={"client_id": "qbittorrent", "hashes": [SAMPLE_HASH_A], "action": "recheck"},
            headers=AUTH_HEADERS,
        )
        assert recheck_resp.status_code == 200
        assert recheck_called is True


def test_transmission_telemetry_recheck_and_speed_limit(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRANSMISSION_URL", "http://transmission:9091/transmission/rpc")
    reset_settings_cache()

    alt_enabled = False
    verify_called = False

    def tr_handler(request: httpx.Request) -> httpx.Response:
        nonlocal alt_enabled, verify_called
        payload = json.loads(request.content.decode("utf-8"))
        method = payload.get("method")
        if method == "torrent-get":
            return httpx.Response(200, json={"result": "success", "arguments": {"torrents": []}})
        if method == "session-stats":
            return httpx.Response(
                200, json={"result": "success", "arguments": {"downloadSpeed": 2048, "uploadSpeed": 512}}
            )
        if method == "session-get":
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {
                        "alt-speed-enabled": alt_enabled,
                        "download-dir": "/downloads",
                        "download-dir-free-space": 999999999,
                    },
                },
            )
        if method == "session-set":
            alt_enabled = bool(payload["arguments"]["alt-speed-enabled"])
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        if method == "torrent-verify":
            verify_called = True
            return httpx.Response(200, json={"result": "success", "arguments": {}})
        return httpx.Response(404)

    with patch(
        "app.services.download_clients.http._create_download_http_client",
        side_effect=lambda timeout: _mock_async_client(tr_handler),
    ):
        list_resp = client.get("/downloads/torrents", params={"client_id": "transmission"}, headers=AUTH_HEADERS)
        assert list_resp.status_code == 200
        body = list_resp.json()
        assert body["download_speed"] == 2048
        assert body["upload_speed"] == 512
        assert body["alt_speed_enabled"] is False
        assert body["free_space_bytes"] == 999999999

        toggle_resp = client.post("/downloads/speed-limit", json={"client_id": "transmission"}, headers=AUTH_HEADERS)
        assert toggle_resp.status_code == 200
        assert toggle_resp.json() == {"client_id": "transmission", "alt_speed_enabled": True}

        recheck_resp = client.post(
            "/downloads/torrents/action",
            json={"client_id": "transmission", "hashes": [SAMPLE_HASH_A], "action": "recheck"},
            headers=AUTH_HEADERS,
        )
        assert recheck_resp.status_code == 200
        assert verify_called is True
