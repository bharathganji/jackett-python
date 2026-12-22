import json
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import create_app
from app.config import Settings
from app.services.download_clients import (
    DownloadItemRequest,
    DownloadTorrentFilesUpdateRequest,
    reset_download_client_state,
)
from app.services.torrent_proxy.inspect import inspect_torrent_bytes
from tests.test_downloads import AUTH_HEADERS

VALID_HASH = "0123456789abcdef0123456789abcdef01234567"
VALID_HASH_2 = "fedcba9876543210fedcba9876543210fedcba98"


def _bencode(value: object) -> bytes:
    if isinstance(value, int):
        return f"i{value}e".encode("ascii")
    if isinstance(value, bytes):
        return f"{len(value)}:".encode("ascii") + value
    if isinstance(value, list):
        return b"l" + b"".join(_bencode(item) for item in value) + b"e"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: kv[0])
        return b"d" + b"".join(_bencode(k) + _bencode(v) for k, v in items) + b"e"
    raise TypeError(f"Unsupported bencode type: {type(value)}")


def _bencode_torrent(
    *,
    name: bytes,
    length: int | None = None,
    files: list[dict[bytes, object]] | None = None,
) -> bytes:
    info: dict[bytes, object] = {
        b"name": name,
        b"piece length": 16384,
        b"pieces": b"\x00" * 20,
    }
    if files is not None:
        info[b"files"] = files
    elif length is not None:
        info[b"length"] = length
    return _bencode({b"announce": b"https://tracker.example.com/announce", b"info": info})


def _make_client_with_settings(settings: Settings) -> TestClient:
    return TestClient(create_app(settings=settings))


# ---------------------------------------------------------------------------
# Item 5: 0-based file indices on inspection & schema validation
# ---------------------------------------------------------------------------


def test_inspect_torrent_bytes_emits_zero_based_file_indices() -> None:
    single = _bencode_torrent(name=b"Solo.mkv", length=4096)
    single_result = inspect_torrent_bytes(single)
    assert single_result["files"] == [{"index": 0, "path": "Solo.mkv", "size": 4096}]

    multi = _bencode_torrent(
        name=b"Pack",
        files=[
            {b"length": 1000, b"path": [b"Episode1.mkv"]},
            {b"length": 200, b"path": [b"Extras", b"readme.txt"]},
            {b"length": 50, b"path": [b"setup.exe"]},
        ],
    )
    multi_result = inspect_torrent_bytes(multi)
    assert multi_result["files"] == [
        {"index": 0, "path": "Episode1.mkv", "size": 1000},
        {"index": 1, "path": "Extras/readme.txt", "size": 200},
        {"index": 2, "path": "setup.exe", "size": 50},
    ]


@pytest.mark.parametrize("bad_indices", [[-1], [0, -2], [1, 1], [True], [False, 0]])
def test_file_index_validators_reject_invalid_values(bad_indices: list[Any]) -> None:
    with pytest.raises(ValidationError):
        DownloadItemRequest(
            magnet_uri=f"magnet:?xt=urn:btih:{VALID_HASH}",
            unwanted_file_indices=bad_indices,
        )
    with pytest.raises(ValidationError):
        DownloadTorrentFilesUpdateRequest(
            hash=VALID_HASH,
            file_indices=bad_indices,
            priority=0,
        )


def test_unwanted_file_indices_accepts_omitted_and_empty_list() -> None:
    omitted = DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{VALID_HASH}")
    assert omitted.unwanted_file_indices is None
    empty = DownloadItemRequest(magnet_uri=f"magnet:?xt=urn:btih:{VALID_HASH}", unwanted_file_indices=[])
    assert empty.unwanted_file_indices == []


# ---------------------------------------------------------------------------
# Item 5: Pre-send unwanted_file_indices for Transmission & qBittorrent
# ---------------------------------------------------------------------------


def test_send_transmission_forwards_files_unwanted(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        TRANSMISSION_URL="http://transmission:9091/transmission/rpc",
    )
    captured_rpc: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("X-Transmission-Session-Id") != "sid-1":
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-1"})
        body = json.loads(request.content)
        captured_rpc.append(body)
        return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 1}}})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with _make_client_with_settings(settings) as client:
        resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "transmission",
                "items": [
                    {
                        "magnet_uri": f"magnet:?xt=urn:btih:{VALID_HASH}",
                        "unwanted_file_indices": [1, 3],
                    }
                ],
            },
        )
    assert resp.status_code == 200
    assert resp.json()["queued"] == 1
    assert captured_rpc[0]["method"] == "torrent-add"
    assert captured_rpc[0]["arguments"]["files-unwanted"] == [1, 3]


@pytest.mark.parametrize("requested_paused", [False, True])
def test_send_qbittorrent_applies_file_prio_and_respects_paused(
    monkeypatch: pytest.MonkeyPatch, requested_paused: bool
) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        QBITTORRENT_URL="http://qbittorrent:8080",
    )
    calls: list[tuple[str, dict[str, list[str]]]] = []
    file_prio_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal file_prio_attempts
        path = request.url.path
        parsed = parse_qs(request.content.decode("utf-8")) if request.content else {}
        calls.append((path, parsed))
        if path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if path == "/api/v2/torrents/add":
            return httpx.Response(200, text="Ok.")
        if path == "/api/v2/torrents/filePrio":
            file_prio_attempts += 1
            # Simulate transient 404 on first attempt while qB registers the torrent.
            if file_prio_attempts == 1:
                return httpx.Response(404, text="Not Found")
            return httpx.Response(200, text="")
        if path == "/api/v2/torrents/resume":
            return httpx.Response(200, text="")
        return httpx.Response(200, text="")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)
    monkeypatch.setattr("app.services.download_clients.qbittorrent.batch._QB_FILE_PRIO_RETRY_DELAYS", (0.01, 0.01))

    with _make_client_with_settings(settings) as client:
        resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "paused": requested_paused,
                "items": [
                    {
                        "magnet_uri": f"magnet:?xt=urn:btih:{VALID_HASH}",
                        "unwanted_file_indices": [0, 2],
                    }
                ],
            },
        )
    assert resp.status_code == 200
    assert resp.json()["queued"] == 1

    add_calls = [data for path, data in calls if path == "/api/v2/torrents/add"]
    assert len(add_calls) == 1
    assert add_calls[0]["paused"] == ["true"]

    prio_calls = [data for path, data in calls if path == "/api/v2/torrents/filePrio"]
    assert len(prio_calls) == 2
    assert prio_calls[1] == {"hash": [VALID_HASH], "id": ["0|2"], "priority": ["0"]}

    resume_calls = [data for path, data in calls if path == "/api/v2/torrents/resume"]
    if requested_paused:
        assert resume_calls == []
    else:
        assert resume_calls == [{"hashes": [VALID_HASH]}]


# ---------------------------------------------------------------------------
# Item 5: GET /downloads/torrents/files & POST /downloads/torrents/files
# ---------------------------------------------------------------------------


def test_qbittorrent_list_and_update_torrent_files(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        QBITTORRENT_URL="http://qbittorrent:8080",
    )
    prio_payloads: list[dict[str, list[str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/torrents/files":
            assert request.url.params.get("hash") == VALID_HASH
            return httpx.Response(
                200,
                json=[
                    {"index": 1, "name": "pack/b.mkv", "size": 500, "progress": 0.5, "priority": 0},
                    {"index": 0, "name": "pack/a.mkv", "size": 1000, "progress": 1.0, "priority": 1},
                ],
            )
        if request.url.path == "/api/v2/torrents/filePrio":
            prio_payloads.append(parse_qs(request.content.decode("utf-8")))
            return httpx.Response(200, text="")
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with _make_client_with_settings(settings) as client:
        get_resp = client.get(
            f"/downloads/torrents/files?hash={VALID_HASH}&client_id=qbittorrent", headers=AUTH_HEADERS
        )
        assert get_resp.status_code == 200
        assert get_resp.json() == {
            "client_id": "qbittorrent",
            "info_hash": VALID_HASH,
            "files": [
                {"index": 0, "path": "pack/a.mkv", "size": 1000, "progress": 1.0, "priority": 1},
                {"index": 1, "path": "pack/b.mkv", "size": 500, "progress": 0.5, "priority": 0},
            ],
        }

        post_resp = client.post(
            "/downloads/torrents/files",
            headers=AUTH_HEADERS,
            json={"client_id": "qbittorrent", "hash": VALID_HASH, "file_indices": [1], "priority": 6},
        )
        assert post_resp.status_code == 200
        assert post_resp.json()["success"] is True
        assert prio_payloads == [{"hash": [VALID_HASH], "id": ["1"], "priority": ["6"]}]

        bad_hash = client.get("/downloads/torrents/files?hash=not-a-hash", headers=AUTH_HEADERS)
        assert bad_hash.status_code == 400


def test_transmission_list_and_update_torrent_files(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        TRANSMISSION_URL="http://transmission:9091/transmission/rpc",
    )
    rpc_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("X-Transmission-Session-Id") != "sid-files":
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-files"})
        body = json.loads(request.content)
        rpc_calls.append(body)
        if body["method"] == "torrent-get":
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {
                        "torrents": [
                            {
                                "hashString": VALID_HASH,
                                "files": [
                                    {"name": "dir/ep1.mkv", "length": 1000, "bytesCompleted": 250},
                                    {"name": "dir/bad.exe", "length": 100, "bytesCompleted": 0},
                                ],
                                "fileStats": [
                                    {"wanted": True, "priority": 1},
                                    {"wanted": False, "priority": 0},
                                ],
                            }
                        ]
                    },
                },
            )
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with _make_client_with_settings(settings) as client:
        get_resp = client.get(
            f"/downloads/torrents/files?hash={VALID_HASH}&client_id=transmission", headers=AUTH_HEADERS
        )
        assert get_resp.status_code == 200
        assert get_resp.json()["files"] == [
            {"index": 0, "path": "dir/ep1.mkv", "size": 1000, "progress": 0.25, "priority": 6},
            {"index": 1, "path": "dir/bad.exe", "size": 100, "progress": 0.0, "priority": 0},
        ]

        # Skip file 0
        skip_resp = client.post(
            "/downloads/torrents/files",
            headers=AUTH_HEADERS,
            json={"client_id": "transmission", "hash": VALID_HASH, "file_indices": [0], "priority": 0},
        )
        assert skip_resp.status_code == 200
        assert rpc_calls[-1] == {
            "method": "torrent-set",
            "arguments": {"ids": [VALID_HASH], "files-unwanted": [0]},
        }

        # Re-enable file 1 at normal priority
        want_resp = client.post(
            "/downloads/torrents/files",
            headers=AUTH_HEADERS,
            json={"client_id": "transmission", "hash": VALID_HASH, "file_indices": [1], "priority": 1},
        )
        assert want_resp.status_code == 200
        assert rpc_calls[-1] == {
            "method": "torrent-set",
            "arguments": {"ids": [VALID_HASH], "files-wanted": [1], "priority-normal": [1]},
        }


# ---------------------------------------------------------------------------
# Item 6: Extended TorrentAction & POST /downloads/torrents/metadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "expected_path"),
    [
        ("reannounce", "/api/v2/torrents/reannounce"),
        ("top_prio", "/api/v2/torrents/topPrio"),
        ("toggle_sequential", "/api/v2/torrents/toggleSequentialDownload"),
    ],
)
def test_qbittorrent_new_torrent_actions(monkeypatch: pytest.MonkeyPatch, action: str, expected_path: str) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        QBITTORRENT_URL="http://qbittorrent:8080",
    )
    recorded: list[tuple[str, dict[str, list[str]]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append((request.url.path, parse_qs(request.content.decode("utf-8"))))
        return httpx.Response(200, text="")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with _make_client_with_settings(settings) as client:
        resp = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"client_id": "qbittorrent", "hashes": [VALID_HASH, VALID_HASH_2], "action": action},
        )
    assert resp.status_code == 200
    assert recorded == [(expected_path, {"hashes": [f"{VALID_HASH}|{VALID_HASH_2}"]})]


def test_transmission_new_actions_and_toggle_sequential_400(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        TRANSMISSION_URL="http://transmission:9091/transmission/rpc",
    )
    rpc_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("X-Transmission-Session-Id") != "sid-act":
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-act"})
        rpc_calls.append(json.loads(request.content))
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with _make_client_with_settings(settings) as client:
        r1 = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"client_id": "transmission", "hashes": [VALID_HASH], "action": "reannounce"},
        )
        assert r1.status_code == 200
        assert rpc_calls[-1] == {"method": "torrent-reannounce", "arguments": {"ids": [VALID_HASH]}}

        r2 = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"client_id": "transmission", "hashes": [VALID_HASH], "action": "top_prio"},
        )
        assert r2.status_code == 200
        assert rpc_calls[-1] == {"method": "queue-move-top", "arguments": {"ids": [VALID_HASH]}}

        r3 = client.post(
            "/downloads/torrents/action",
            headers=AUTH_HEADERS,
            json={"client_id": "transmission", "hashes": [VALID_HASH], "action": "toggle_sequential"},
        )
        assert r3.status_code == 400
        assert "not supported" in r3.json()["detail"].lower()


def test_qbittorrent_update_metadata_and_save_path_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        QBITTORRENT_URL="http://qbittorrent:8080",
        DOWNLOAD_ALLOWED_SAVE_PATHS="/downloads/movies,/downloads/tv",
    )
    recorded: list[tuple[str, dict[str, list[str]]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append((request.url.path, parse_qs(request.content.decode("utf-8"))))
        return httpx.Response(200, text="")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with _make_client_with_settings(settings) as client:
        # Disallowed save_path fails with 400 before calling qBittorrent.
        bad_path = client.post(
            "/downloads/torrents/metadata",
            headers=AUTH_HEADERS,
            json={"client_id": "qbittorrent", "hashes": [VALID_HASH], "save_path": "/etc/passwd"},
        )
        assert bad_path.status_code == 400
        assert recorded == []

        # Traversal save_path fails with 400 before calling qBittorrent.
        traversal = client.post(
            "/downloads/torrents/metadata",
            headers=AUTH_HEADERS,
            json={"client_id": "qbittorrent", "hashes": [VALID_HASH], "save_path": "/downloads/movies/../secret"},
        )
        assert traversal.status_code == 400
        assert recorded == []

        # Empty metadata payload fails with 400.
        empty = client.post(
            "/downloads/torrents/metadata",
            headers=AUTH_HEADERS,
            json={"client_id": "qbittorrent", "hashes": [VALID_HASH]},
        )
        assert empty.status_code == 400
        assert recorded == []

        # Valid full metadata mutation hits all four qBittorrent endpoints.
        ok = client.post(
            "/downloads/torrents/metadata",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "hashes": [VALID_HASH],
                "category": "movies",
                "add_tags": ["hd", "remux"],
                "remove_tags": ["temp"],
                "save_path": "/downloads/movies/4k",
            },
        )
        assert ok.status_code == 200
        assert ok.json() == {"client_id": "qbittorrent", "hashes": [VALID_HASH], "success": True}
        expected_calls = [
            ("/api/v2/torrents/setCategory", {"hashes": [VALID_HASH], "category": ["movies"]}),
            ("/api/v2/torrents/addTags", {"hashes": [VALID_HASH], "tags": ["hd,remux"]}),
            ("/api/v2/torrents/removeTags", {"hashes": [VALID_HASH], "tags": ["temp"]}),
            ("/api/v2/torrents/setLocation", {"hashes": [VALID_HASH], "location": ["/downloads/movies/4k"]}),
        ]
        assert len(recorded) == len(expected_calls)
        for call in expected_calls:
            assert call in recorded
        paths = [path for path, _ in recorded]
        assert paths.index("/api/v2/torrents/setCategory") < paths.index("/api/v2/torrents/setLocation")


def test_transmission_update_metadata_labels_location_and_capability_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        TRANSMISSION_URL="http://transmission:9091/transmission/rpc",
        DOWNLOAD_ALLOWED_SAVE_PATHS="/downloads/media",
    )
    rpc_calls: list[dict[str, Any]] = []
    rpc_version = 17

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("X-Transmission-Session-Id") != "sid-meta":
            return httpx.Response(409, headers={"X-Transmission-Session-Id": "sid-meta"})
        body = json.loads(request.content)
        rpc_calls.append(body)
        if body["method"] == "session-get":
            return httpx.Response(200, json={"result": "success", "arguments": {"rpc-version": rpc_version}})
        if body["method"] == "torrent-get":
            return httpx.Response(
                200,
                json={
                    "result": "success",
                    "arguments": {
                        "torrents": [
                            {"hashString": VALID_HASH, "labels": ["old", "keep"]},
                        ]
                    },
                },
            )
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with _make_client_with_settings(settings) as client:
        # Category is rejected with HTTP 400 on Transmission.
        cat_resp = client.post(
            "/downloads/torrents/metadata",
            headers=AUTH_HEADERS,
            json={"client_id": "transmission", "hashes": [VALID_HASH], "category": "movies"},
        )
        assert cat_resp.status_code == 400
        assert rpc_calls == []

        # Valid label merge + location move.
        ok_resp = client.post(
            "/downloads/torrents/metadata",
            headers=AUTH_HEADERS,
            json={
                "client_id": "transmission",
                "hashes": [VALID_HASH],
                "add_tags": ["new_tag"],
                "remove_tags": ["old"],
                "save_path": "/downloads/media/movies",
            },
        )
        assert ok_resp.status_code == 200
        assert {"method": "torrent-set", "arguments": {"ids": [VALID_HASH], "labels": ["keep", "new_tag"]}} in rpc_calls
        assert {
            "method": "torrent-set-location",
            "arguments": {"ids": [VALID_HASH], "location": "/downloads/media/movies", "move": True},
        } in rpc_calls

        # RPC < 16 rejects label mutations with HTTP 400.
        reset_download_client_state()
        rpc_version = 15
        rpc_calls.clear()
        old_rpc_resp = client.post(
            "/downloads/torrents/metadata",
            headers=AUTH_HEADERS,
            json={"client_id": "transmission", "hashes": [VALID_HASH], "add_tags": ["new_tag"]},
        )
        assert old_rpc_resp.status_code == 400
        assert "rpc >= 16" in old_rpc_resp.json()["detail"].lower()


def test_send_qbittorrent_rejects_missing_hash_before_add_when_unwanted_files_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        QBITTORRENT_URL="http://qbittorrent:8080",
    )
    add_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal add_calls
        if request.url.path == "/api/v2/torrents/add":
            add_calls += 1
        return httpx.Response(200, text="Ok.")

    async def fake_fetch_torrent(*_args: Any, **_kwargs: Any) -> Any:
        from types import SimpleNamespace

        # Malformed torrent bytes without valid info_hash so resolved_hash is None
        return SimpleNamespace(
            torrent_bytes=b"not-a-valid-bencode",
            magnet_uri=None,
            filename="broken.torrent",
            info_hash=None,
            info_span=None,
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)
    monkeypatch.setattr("app.services.download_clients.qbittorrent.payload.fetch_jackett_torrent", fake_fetch_torrent)

    with _make_client_with_settings(settings) as client:
        resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [
                    {
                        "download_url": "https://jackett.test/dl/broken.torrent",
                        "unwanted_file_indices": [0],
                    }
                ],
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["failed"] == 1
    assert body["queued"] == 0
    assert "info_hash" in body["results"][0]["error"]
    assert add_calls == 0


def test_send_qbittorrent_rolls_back_with_delete_files_false_on_file_prio_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        QBITTORRENT_URL="http://qbittorrent:8080",
    )
    delete_payloads: list[dict[str, list[str]]] = []
    prio_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal prio_attempts
        path = request.url.path
        if path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if path == "/api/v2/torrents/add":
            return httpx.Response(200, text="Ok.")
        if path == "/api/v2/torrents/filePrio":
            prio_attempts += 1
            return httpx.Response(404 if prio_attempts % 2 else 409, text="Not ready")
        if path == "/api/v2/torrents/delete":
            delete_payloads.append(parse_qs(request.content.decode("utf-8")))
            return httpx.Response(200, text="")
        return httpx.Response(200, text="")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)
    monkeypatch.setattr(
        "app.services.download_clients.qbittorrent.batch_helpers._QB_FILE_PRIO_RETRY_DELAYS",
        (0.001, 0.001, 0.001, 0.001, 0.001),
    )

    with _make_client_with_settings(settings) as client:
        resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [{"magnet_uri": f"magnet:?xt=urn:btih:{VALID_HASH}", "unwanted_file_indices": [1]}],
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["failed"] == 1
    assert body["queued"] == 0
    assert prio_attempts == 6
    assert "rolled back added torrent" in body["results"][0]["error"]
    assert delete_payloads == [{"hashes": [VALID_HASH], "deleteFiles": ["false"]}]


def test_send_qbittorrent_rolls_back_on_resume_failure_after_file_prio(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        QBITTORRENT_URL="http://qbittorrent:8080",
    )
    delete_payloads: list[dict[str, list[str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if path in ("/api/v2/torrents/add", "/api/v2/torrents/filePrio"):
            return httpx.Response(200, text="Ok.")
        if path in ("/api/v2/torrents/start", "/api/v2/torrents/resume"):
            return httpx.Response(500, text="Internal error")
        if path == "/api/v2/torrents/delete":
            delete_payloads.append(parse_qs(request.content.decode("utf-8")))
            return httpx.Response(200, text="")
        return httpx.Response(200, text="")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with _make_client_with_settings(settings) as client:
        resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "paused": False,
                "items": [{"magnet_uri": f"magnet:?xt=urn:btih:{VALID_HASH}", "unwanted_file_indices": [0]}],
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["failed"] == 1
    assert "failed to resume" in body["results"][0]["error"]
    assert "rolled back added torrent" in body["results"][0]["error"]
    assert delete_payloads == [{"hashes": [VALID_HASH], "deleteFiles": ["false"]}]


def test_send_qbittorrent_failed_rollback_reports_paused_and_deduplicates_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_download_client_state()
    settings = Settings(
        JACKETT_API_URL="https://jackett.test",
        API_KEY="test-key",
        APP_AUTH_TOKEN="test-app-auth-token",
        QBITTORRENT_URL="http://qbittorrent:8080",
    )
    add_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal add_calls
        path = request.url.path
        if path == "/api/v2/torrents/info":
            return httpx.Response(200, json=[])
        if path == "/api/v2/torrents/add":
            add_calls += 1
            return httpx.Response(200, text="Ok.")
        if path == "/api/v2/torrents/filePrio":
            return httpx.Response(500, text="Server error")
        if path == "/api/v2/torrents/delete":
            return httpx.Response(503, text="Unavailable")
        return httpx.Response(200, text="")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.services.download_clients.http.get_download_http_client", lambda *_a, **_kw: mock_http)

    with _make_client_with_settings(settings) as client:
        resp = client.post(
            "/downloads/send",
            headers=AUTH_HEADERS,
            json={
                "client_id": "qbittorrent",
                "items": [
                    {"magnet_uri": f"magnet:?xt=urn:btih:{VALID_HASH}", "unwanted_file_indices": [0]},
                    {"magnet_uri": f"magnet:?xt=urn:btih:{VALID_HASH}"},
                ],
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert add_calls == 1
    assert body["failed"] == 1
    assert body["duplicates"] == 1
    assert body["results"][0]["status"] == "failed"
    assert "rollback failed, torrent remains paused in qBittorrent" in body["results"][0]["error"]
    assert body["results"][1]["status"] == "duplicate"


@pytest.mark.asyncio
async def test_transmission_supports_labels_does_not_cache_transient_or_malformed_session_get() -> None:
    from app.services.download_clients.schemas import _ConfiguredClient, _TransmissionSessionState
    from app.services.download_clients.transmission.probe import _transmission_supports_labels

    cfg = _ConfiguredClient(
        id="transmission",
        type="transmission",
        name="Transmission",
        url="https://tr-labels-guard.test/transmission/rpc",
        username="",
        password="",
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=False,
        supports_tags=True,
        supports_paused=True,
    )
    responses = iter(
        [
            httpx.Response(200, json={"result": "busy"}),
            httpx.Response(200, json={"result": "success", "arguments": "not-a-dict"}),
            httpx.Response(200, json={"result": "success", "arguments": {"rpc-version": True}}),
            httpx.Response(200, json={"result": "success", "arguments": {"rpc-version": 0}}),
            httpx.Response(200, json={"result": "success", "arguments": {"rpc-version": 17}}),
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return next(responses)

    state = _TransmissionSessionState(session_id="sid-1")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        for _ in range(4):
            assert await _transmission_supports_labels(client, cfg, state, timeout=2.0) is False
            assert state.rpc_version is None

        # Subsequent valid session-get recovers and caches rpc_version = 17.
        assert await _transmission_supports_labels(client, cfg, state, timeout=2.0) is True
        assert state.rpc_version == 17
        # Cached value is reused without hitting upstream again.
        assert await _transmission_supports_labels(client, cfg, state, timeout=2.0) is True
