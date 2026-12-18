import base64
import hashlib
import inspect
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.config import get_settings, reset_settings_cache
from app.services import bencode as bencode_module
from app.services import download_helpers
from app.services import torznab as torznab_module
from app.services.bencode import parse_torrent_for_inspection
from app.services.download_clients.qbittorrent import _prepare_qb_payload
from app.services.download_clients.schemas import _ConfiguredClient, _ValidatedItem
from app.services.download_clients.transmission import _send_batch_transmission
from app.services.torrent_proxy import (
    TorrentFetchError,
    TorrentFetchResult,
    fetch_jackett_torrent,
    inspect_jackett_torrent,
    inspect_torrent_bytes,
    validate_bencoded_torrent,
)
from app.services.torrent_proxy import inspect as tp_inspect
from app.services.torrent_proxy import validation as tp_validation
from app.services.torznab import TorznabParseError, parse_torznab_xml
from tests.conftest import TEST_JACKETT_URL


def _bencode(value: object) -> bytes:
    if isinstance(value, int):
        return f"i{value}e".encode("ascii")
    if isinstance(value, bytes):
        return f"{len(value)}:".encode("ascii") + value
    if isinstance(value, str):
        raw = value.encode("utf-8")
        return f"{len(raw)}:".encode("ascii") + raw
    if isinstance(value, list):
        return b"l" + b"".join(_bencode(v) for v in value) + b"e"
    if isinstance(value, dict):
        items = sorted(
            ((k.encode("utf-8") if isinstance(k, str) else k, v) for k, v in value.items()),
            key=lambda kv: kv[0],
        )
        return b"d" + b"".join(_bencode(k) + _bencode(v) for k, v in items) + b"e"
    raise TypeError(f"Unsupported bencode type: {type(value)}")


def _make_tr_cfg(url: str = "https://tr.test/transmission/rpc") -> _ConfiguredClient:
    return _ConfiguredClient(
        id="transmission",
        type="transmission",
        name="Transmission",
        url=url,
        username="",
        password="",
        default_category=None,
        default_tags=(),
        default_paused=False,
        supports_categories=False,
        supports_tags=True,
        supports_paused=True,
        supports_save_path=True,
    )


# ---------------------------------------------------------------------------
# Item 2: Single-pass selective bencode parsing, info-span reuse & offloading
# ---------------------------------------------------------------------------


def test_parse_torrent_for_inspection_extracts_metadata_without_copying_pieces() -> None:
    pieces = b"\xab" * 4000  # 200 pieces
    info_dict = {
        "name": "Example.Release",
        "piece length": 262144,
        "pieces": pieces,
        "private": 1,
        "files": [
            {"length": 1000, "path": ["video.mkv"]},
            {"length": 50, "path": ["sample", "readme.exe"]},
        ],
    }
    payload = _bencode(
        {
            "announce": "https://tracker.test/ann",
            "announce-list": [["https://tracker.test/ann", "https://backup.test/ann"]],
            "comment": "test comment",
            "creation date": 1700000000,
            "info": info_dict,
        }
    )

    parsed = parse_torrent_for_inspection(payload)
    assert parsed is not None
    assert parsed.pieces_byte_length == 4000
    assert parsed.piece_length == 262144
    assert parsed.private == 1
    assert parsed.announce == b"https://tracker.test/ann"
    assert parsed.comment == b"test comment"
    assert parsed.creation_date == 1700000000

    # Verify info_span matches exact SHA-1 of bencoded info dict.
    expected_hash = hashlib.sha1(_bencode(info_dict)).hexdigest()
    assert download_helpers.extract_torrent_bytes_infohash(payload, info_span=parsed.info_span) == expected_hash

    summary = inspect_torrent_bytes(payload)
    assert summary["info_hash"] == expected_hash
    assert summary["piece_count"] == 200
    assert summary["total_files"] == 2
    assert summary["total_size"] == 1050
    assert summary["is_private"] is True
    assert summary["suspicious_files"] == ["sample/readme.exe"]
    assert summary["trackers"] == ["https://backup.test", "https://tracker.test"]


def test_inspect_torrent_bytes_streams_large_multifile_lists_with_truncation() -> None:
    files = [{"length": 100, "path": [f"file_{i:04d}.bin"]} for i in range(600)]
    files.append({"length": 10, "path": ["payload.bat"]})
    payload = _bencode(
        {
            "announce": "https://tracker.test/ann",
            "info": {
                "name": "ManyFiles",
                "piece length": 65536,
                "pieces": b"\x00" * 20,
                "files": files,
            },
        }
    )
    summary = inspect_torrent_bytes(payload)
    assert summary["total_files"] == 601
    assert summary["truncated"] is True
    assert len(summary["files"]) == 500
    assert summary["suspicious_files"] == ["payload.bat"]


@pytest.mark.asyncio
async def test_qb_prepare_payload_reuses_info_span_for_single_bencode_parse() -> None:
    info_dict = {"name": "SinglePass", "length": 512, "piece length": 16384, "pieces": b"\x11" * 20}
    payload = _bencode({"announce": "https://tracker.test/ann", "info": info_dict})
    expected_hash = hashlib.sha1(_bencode(info_dict)).hexdigest()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload, headers={"content-type": "application/x-bittorrent"})

    item = _ValidatedItem(
        index=0,
        id="item-1",
        title="SinglePass",
        magnet_uri=None,
        download_url=f"{TEST_JACKETT_URL}/dl/single.torrent",
        info_hash=None,
    )

    real_find_span = bencode_module.find_bencoded_info_span
    call_count = 0

    def counting_find_span(data: bytes) -> tuple[int, int] | None:
        nonlocal call_count
        call_count += 1
        return real_find_span(data)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        with (
            patch("app.services.torrent_proxy.fetch.get_torrent_proxy_client", return_value=mock_client),
            patch("app.services.torrent_proxy.validation.find_bencoded_info_span", side_effect=counting_find_span),
            patch("app.services.download_helpers.find_bencoded_info_span", side_effect=counting_find_span),
        ):
            _form, _files, resolved_hash = await _prepare_qb_payload(
                item,
                category=None,
                tags=[],
                paused=False,
                save_path=None,
                settings=get_settings(),
                fetch_timeout=5.0,
            )

    assert resolved_hash == expected_hash
    # Only ONE bencode scan occurred (during fetch validation); infohash reused the span!
    assert call_count == 1


@pytest.mark.asyncio
async def test_torrent_bencode_offloads_large_payloads_and_keeps_small_inline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "2")
    monkeypatch.setenv("TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES", "500")
    reset_settings_cache()

    small_payload = _bencode(
        {"announce": "https://t.test/a", "info": {"name": "s", "length": 1, "pieces": b"\x00" * 20}}
    )
    large_payload = _bencode(
        {"announce": "https://t.test/a", "info": {"name": "l", "length": 1, "pieces": b"\x00" * 1000}}
    )
    assert len(small_payload) < 500
    assert len(large_payload) >= 500

    offload_mock = AsyncMock(side_effect=lambda fn, *args, **kwargs: fn(*args))

    with (
        patch.object(tp_validation, "run_in_cpu_pool_with_fallback", offload_mock),
        patch.object(tp_inspect, "run_in_cpu_pool_with_fallback", offload_mock),
    ):
        # Small payload fetch -> inline (0 offload calls).
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=small_payload))
        ) as mock_client:
            res_small = await fetch_jackett_torrent(
                f"{TEST_JACKETT_URL}/dl/small.torrent",
                http_client=mock_client,
                compute_infohash=True,
            )
            assert res_small.info_span is not None
            assert res_small.info_hash is not None
            assert offload_mock.await_count == 0

        # Large payload fetch -> offloaded (1 offload call).
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=large_payload))
        ) as mock_client:
            res_large = await fetch_jackett_torrent(
                f"{TEST_JACKETT_URL}/dl/large.torrent",
                http_client=mock_client,
                compute_infohash=True,
            )
            assert res_large.info_span is not None
            assert res_large.info_hash is not None
            assert offload_mock.await_count == 1

        # Large payload inspect_jackett_torrent -> fetches with validate_bencode=False and offloads inspect_torrent_bytes once.
        offload_mock.reset_mock()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=large_payload))
        ) as mock_client:
            inspected = await inspect_jackett_torrent(
                f"{TEST_JACKETT_URL}/dl/large.torrent",
                http_client=mock_client,
            )
            assert inspected["piece_count"] == 50
            assert offload_mock.await_count == 1


@pytest.mark.asyncio
async def test_torrent_bencode_offload_propagates_malformed_bencode_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORZNAB_XML_PARSE_WORKERS", "2")
    monkeypatch.setenv("TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES", "10")
    reset_settings_cache()

    bad_payload = b"not-a-valid-bencode-torrent-payload-at-all"
    offload_mock = AsyncMock(side_effect=lambda fn, *args, **kwargs: fn(*args))

    with patch.object(tp_validation, "run_in_cpu_pool_with_fallback", offload_mock):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=bad_payload))
        ) as mock_client:
            with pytest.raises(TorrentFetchError, match="not a valid .torrent file"):
                await fetch_jackett_torrent(
                    f"{TEST_JACKETT_URL}/dl/bad.torrent",
                    http_client=mock_client,
                )
    assert offload_mock.await_count == 1


@pytest.mark.asyncio
async def test_transmission_base64_offloads_large_torrent_payload_to_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES", "200")
    reset_settings_cache()

    large_payload = _bencode(
        {"announce": "https://t.test/a", "info": {"name": "tr", "length": 1, "pieces": b"\x22" * 400}}
    )
    assert len(large_payload) >= 200
    expected_b64 = base64.b64encode(large_payload).decode("ascii")

    rpc_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rpc_payloads.append(body)
        if body["method"] == "session-get":
            return httpx.Response(200, json={"result": "success", "arguments": {"rpc-version": 17}})
        if body["method"] == "torrent-add":
            return httpx.Response(200, json={"result": "success", "arguments": {"torrent-added": {"id": 1}}})
        return httpx.Response(200, json={"result": "success", "arguments": {}})

    cfg = _make_tr_cfg()
    item = _ValidatedItem(
        index=0,
        id="tr-1",
        title="LargeTR",
        magnet_uri=None,
        download_url=f"{TEST_JACKETT_URL}/dl/tr.torrent",
        info_hash=None,
    )

    to_thread_calls: list[object] = []

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        to_thread_calls.append(fn)
        return fn(*args, **kwargs)

    with (
        patch(
            "app.services.download_clients.transmission.batch._acquire_download_http_client",
            side_effect=lambda timeout, client_type="transmission": httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ),
        ),
        patch(
            "app.services.download_clients.transmission.batch.fetch_jackett_torrent",
            new=AsyncMock(return_value=TorrentFetchResult(torrent_bytes=large_payload)),
        ),
        patch("app.services.download_clients.transmission.batch.asyncio.to_thread", side_effect=spy_to_thread),
    ):
        results = await _send_batch_transmission(
            cfg,
            [item],
            tags=[],
            paused=False,
            save_path=None,
            settings=get_settings(),
        )

    assert len(results) == 1
    assert results[0].status == "queued"
    assert len(to_thread_calls) == 1
    add_call = next(p for p in rpc_payloads if p["method"] == "torrent-add")
    assert add_call["arguments"]["metainfo"] == expected_b64


def test_validate_bencoded_torrent_returns_info_span() -> None:
    payload = _bencode({"announce": "https://t.test/a", "info": {"name": "ok"}})
    span = validate_bencoded_torrent(payload)
    assert span is not None
    start, end = span
    assert payload[start:end] == _bencode({"name": "ok"})


# ---------------------------------------------------------------------------
# Item 4: Single-pass streaming Expat parser for Torznab XML
# ---------------------------------------------------------------------------


def test_torznab_module_does_not_import_element_tree() -> None:
    src = inspect.getsource(torznab_module)
    assert "ElementTree" not in src


def test_torznab_streaming_parser_whitespace_only_raises_empty_error() -> None:
    with pytest.raises(TorznabParseError, match="Empty XML response"):
        parse_torznab_xml(b"", "idx")
    with pytest.raises(TorznabParseError, match="Empty XML response"):
        parse_torznab_xml(b"   \n\t  ", "idx")


def test_torznab_streaming_parser_multiple_channels_uses_first_only() -> None:
    xml_bytes = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">
  <channel>
    <item><title>First Channel Item</title></item>
  </channel>
  <channel>
    <item><title>Second Channel Item</title></item>
  </channel>
</rss>"""
    items = parse_torznab_xml(xml_bytes, "idx")
    assert [i["Title"] for i in items] == ["First Channel Item"]


def test_torznab_streaming_parser_nested_subelements_and_guid_permalink() -> None:
    xml_bytes = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">
  <channel>
    <item>
      <title>Outer <b>Bold</b> Title</title>
      <guid isPermaLink="false">not-a-url-guid</guid>
      <comments>https://tracker.test/c/1</comments>
      <description>Desc <span>ignored</span> text</description>
      <torznab:attr name="seeders" value="42" />
    </item>
  </channel>
</rss>"""
    items = parse_torznab_xml(xml_bytes, "idx")
    assert len(items) == 1
    # Matches ElementTree .text semantics: ignores nested subelement text/tail inside leaf fields.
    assert items[0]["Title"] == "Outer"
    assert items[0]["Details"] == "https://tracker.test/c/1"
    assert items[0]["Seeders"] == 42


def test_torznab_streaming_parser_rejects_utf16_doctype_xxe() -> None:
    xml_utf16 = (
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<!DOCTYPE rss [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        "<rss><channel/></rss>"
    ).encode("utf-16")
    with pytest.raises(TorznabParseError, match="Unsafe XML declaration"):
        parse_torznab_xml(xml_utf16, "idx")
