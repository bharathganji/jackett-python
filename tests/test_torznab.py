import json
from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.services import cache as cache_module
from app.services.jackett_client import circuit_breaker, get_detailed_configured_indexers
from app.services.torznab import (
    StructuredSearchParams,
    TorznabAuthError,
    TorznabParseError,
    TorznabUnsupportedError,
    build_torznab_query_params,
    indexer_supports_structured_search,
    parse_indexer_search_capabilities,
    parse_torznab_xml,
    synthesize_fallback_text_query,
)
from app.services.utils import trimmed_result
from tests.conftest import TEST_APP_AUTH_TOKEN

AUTH_HEADERS = {"Authorization": f"Bearer {TEST_APP_AUTH_TOKEN}"}

SAMPLE_TORZNAB_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">
  <channel>
    <title>Test Indexer</title>
    <item>
      <title>The Dark Knight 2008 2160p BluRay</title>
      <guid isPermaLink="true">https://tracker.test/details/42</guid>
      <comments>https://tracker.test/details/42</comments>
      <pubDate>Mon, 01 Jan 2024 12:00:00 +0000</pubDate>
      <size>10737418240</size>
      <description>4K HDR remux</description>
      <link>https://jackett.test/dl/tracker/?file=tdk.torrent</link>
      <category>2000</category>
      <enclosure url="https://jackett.test/dl/tracker/?file=tdk.torrent" length="10737418240" type="application/x-bittorrent" />
      <torznab:attr name="category" value="2045" />
      <torznab:attr name="seeders" value="120" />
      <torznab:attr name="peers" value="15" />
      <torznab:attr name="grabs" value="500" />
      <torznab:attr name="infohash" value="ABCDEF0123456789ABCDEF0123456789ABCDEF01" />
      <torznab:attr name="magneturl" value="magnet:?xt=urn:btih:abcdef0123456789abcdef0123456789abcdef01&amp;dn=TDK" />
      <torznab:attr name="imdb" value="tt0468569" />
      <torznab:attr name="tmdbid" value="155" />
      <torznab:attr name="year" value="2008" />
      <torznab:attr name="downloadvolumefactor" value="0" />
      <torznab:attr name="uploadvolumefactor" value="1" />
      <torznab:attr name="coverurl" value="https://image.tmdb.org/t/p/w500/poster.jpg" />
      <torznab:attr name="files" value="3" />
      <torznab:attr name="minimumratio" value="1.0" />
      <torznab:attr name="minimumseedtime" value="86400" />
    </item>
  </channel>
</rss>
"""


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def _parse_sse_response_text(text: str) -> list[tuple[str | None, str]]:
    parsed: list[tuple[str | None, str]] = []
    for frame in text.split("\n\n"):
        if not frame.strip():
            continue
        event_name: str | None = None
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: ") :])
        parsed.append((event_name, "\n".join(data_lines)))
    return parsed


# ---------------------------------------------------------------------------
# Torznab XML parsing, XXE defense, and capability unit tests
# ---------------------------------------------------------------------------


def test_parse_torznab_xml_maps_all_fields_into_trimmed_result_shape() -> None:
    items = parse_torznab_xml(SAMPLE_TORZNAB_RSS, "test_indexer")
    assert len(items) == 1
    normalized = trimmed_result(items[0])
    assert normalized["Title"] == "The Dark Knight 2008 2160p BluRay"
    assert normalized["IndexerId"] == "test_indexer"
    assert normalized["Size"] == 10737418240
    assert normalized["Seeders"] == 120
    assert normalized["Leechers"] == 15
    assert normalized["Grabs"] == 500
    assert normalized["InfoHash"] == "ABCDEF0123456789ABCDEF0123456789ABCDEF01"
    assert normalized["MagnetUri"].startswith("magnet:?xt=urn:btih:abcdef")
    assert normalized["DownloadLink"] == "https://jackett.test/dl/tracker/?file=tdk.torrent"
    assert normalized["Imdb"] == "tt0468569"
    assert normalized["TMDb"] == 155
    assert normalized["Year"] == 2008
    assert normalized["Category"] == [2000, 2045]
    assert normalized["DownloadVolumeFactor"] == 0.0
    assert normalized["UploadVolumeFactor"] == 1.0
    assert normalized["Poster"] == "https://image.tmdb.org/t/p/w500/poster.jpg"
    assert normalized["Files"] == 3
    assert normalized["MinimumRatio"] == 1.0
    assert normalized["MinimumSeedTime"] == 86400
    assert normalized["Description"] == "4K HDR remux"


@pytest.mark.parametrize(
    "unsafe_xml",
    [
        b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><rss><channel/></rss>',
        b'<!doctype rss SYSTEM "http://evil.test/dtd"><rss><channel/></rss>',
        b"<!ENTITY lol 'lol'><rss><channel/></rss>",
    ],
)
def test_parse_torznab_xml_rejects_doctype_and_entity_declarations(unsafe_xml: bytes) -> None:
    with pytest.raises(TorznabParseError, match="Unsafe XML declaration"):
        parse_torznab_xml(unsafe_xml, "evil_indexer")


def test_parse_torznab_xml_error_codes() -> None:
    with pytest.raises(TorznabAuthError):
        parse_torznab_xml(b'<error code="100" description="Incorrect user credentials"/>', "idx")
    with pytest.raises(TorznabUnsupportedError):
        parse_torznab_xml(b'<error code="202" description="No such function"/>', "idx")
    with pytest.raises(TorznabParseError):
        parse_torznab_xml(b'<error code="900" description="Unknown error"/>', "idx")
    with pytest.raises(TorznabParseError):
        parse_torznab_xml(b"not xml at all", "idx")
    with pytest.raises(TorznabParseError):
        parse_torznab_xml(b"<rss/>", "idx")


def test_synthesize_fallback_text_query() -> None:
    assert (
        synthesize_fallback_text_query(
            "Breaking Bad",
            StructuredSearchParams(search_type="tvsearch", season=2, ep=5),
        )
        == "Breaking Bad S02E05"
    )
    assert (
        synthesize_fallback_text_query(
            "Breaking Bad",
            StructuredSearchParams(search_type="tvsearch", season=2),
        )
        == "Breaking Bad S02"
    )
    assert (
        synthesize_fallback_text_query(
            "Dune",
            StructuredSearchParams(search_type="movie", year=2021),
        )
        == "Dune 2021"
    )
    assert (
        synthesize_fallback_text_query(
            "",
            StructuredSearchParams(search_type="movie", imdb_id="tt0468569"),
        )
        == "tt0468569"
    )


def test_parse_indexer_search_capabilities_explicit_and_inferred() -> None:
    explicit = parse_indexer_search_capabilities(
        {
            "search_capabilities": {
                "search": ["q"],
                "movie-search": "q,imdbid,tmdbid",
                "tv-search": ["q", "tvdbid", "season", "ep"],
            }
        },
        ["Movies"],
    )
    assert explicit == {
        "search": ["q"],
        "movie_search": ["imdbid", "q", "tmdbid"],
        "tv_search": ["ep", "q", "season", "tvdbid"],
    }

    inferred = parse_indexer_search_capabilities({"potatoenabled": True}, ["Movies"])
    assert inferred.get("movie_search") == ["imdbid", "q", "tmdbid", "year"]
    assert inferred.get("tv_search") == []

    assert not indexer_supports_structured_search(
        inferred,
        StructuredSearchParams(search_type="tvsearch", season=1, ep=2),
        "Show",
    )
    assert indexer_supports_structured_search(
        inferred,
        StructuredSearchParams(search_type="movie", imdb_id="tt0468569"),
        "",
    )


def test_build_torznab_query_params_infers_function_and_serializes_fields() -> None:
    params = build_torznab_query_params(
        api_key="k",
        query="Breaking Bad",
        params=StructuredSearchParams(search_type="search", tvdb_id="81189", season=2, ep=5, year=2009),
        categories=["5000", "5040"],
    )
    assert params == {
        "apikey": "k",
        "t": "tvsearch",
        "q": "Breaking Bad",
        "cat": "5000,5040",
        "tvdbid": "81189",
        "season": "2",
        "ep": "5",
        "year": "2009",
    }


# ---------------------------------------------------------------------------
# API validation & end-to-end streaming + fallback tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query_string",
    [
        "",
        "search_type=invalid&query=test",
        "imdb_id=notanid",
        "tmdb_id=0",
        "tmdb_id=abc",
        "tvdb_id=-5",
        "query=test&season=-1",
        "query=test&ep=-2",
        "query=test&ep=2&episode=3",
        "query=test&year=1800",
        "query=test&year=2200",
        "query=test&year=abcd",
        "search_type=movie",  # no query and no media ID
    ],
)
def test_search_rejects_malformed_structured_params_with_400(client: TestClient, query_string: str) -> None:
    response = client.get(f"/search?{query_string}", headers=AUTH_HEADERS)
    assert response.status_code == 400


def test_search_id_only_movie_streams_torznab_results_and_normalizes_imdb_id(client: TestClient) -> None:
    captured_urls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(request.url)
        if request.url.path.endswith("/results/torznab/api"):
            return httpx.Response(200, content=SAMPLE_TORZNAB_RSS, headers={"Content-Type": "application/rss+xml"})
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cache_module.set_detailed_configured_indexers_in_cache(
        [
            {
                "id": "movie_idx",
                "site_link": "https://movie.test",
                "categories": ["Movies"],
                "search_capabilities": {
                    "search": ["q"],
                    "movie_search": ["imdbid", "q", "tmdbid", "year"],
                    "tv_search": [],
                },
            }
        ]
    )

    with (
        patch(
            "app.api.streaming.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"movie_idx"}),
        ),
        patch("app.services.jackett_client.retry.get_http_client", return_value=mock_http),
    ):
        response = client.get("/search?search_type=movie&imdb_id=0468569", headers=AUTH_HEADERS)

    assert response.status_code == 200
    events = _parse_sse_response_text(response.text)
    result_events = [json.loads(data) for ev, data in events if ev is None]
    assert len(result_events) == 1
    assert result_events[0]["Title"] == "The Dark Knight 2008 2160p BluRay"
    assert result_events[0]["Imdb"] == "tt0468569"
    assert len(captured_urls) == 1
    assert captured_urls[0].path == "/api/v2.0/indexers/movie_idx/results/torznab/api"
    assert captured_urls[0].params["t"] == "movie"
    assert captured_urls[0].params["imdbid"] == "tt0468569"
    assert "q" not in captured_urls[0].params


def test_search_tv_uses_torznab_and_falls_back_to_json_for_unsupported_indexers(client: TestClient) -> None:
    captured_requests: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((request.url.path, dict(request.url.params)))
        if request.url.path == "/api/v2.0/indexers/tv_idx/results/torznab/api":
            return httpx.Response(200, content=SAMPLE_TORZNAB_RSS)
        if request.url.path == "/api/v2.0/indexers/err_idx/results/torznab/api":
            return httpx.Response(200, content=b'<error code="202" description="No such function"/>')
        if request.url.path.endswith("/results"):
            return httpx.Response(
                200,
                json={
                    "Results": [
                        {
                            "Title": "Breaking Bad S02E05 1080p",
                            "MagnetUri": "magnet:?xt=urn:btih:1111111111111111111111111111111111111111",
                            "InfoHash": "1111111111111111111111111111111111111111",
                            "Seeders": 50,
                        }
                    ]
                },
            )
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cache_module.set_detailed_configured_indexers_in_cache(
        [
            {
                "id": "tv_idx",
                "site_link": "https://tv.test",
                "categories": ["TV"],
                "search_capabilities": {"search": ["q"], "movie_search": [], "tv_search": ["ep", "q", "season"]},
            },
            {
                "id": "text_only_idx",
                "site_link": "https://text.test",
                "categories": ["Movies"],
                "search_capabilities": {"search": ["q"], "movie_search": ["q"], "tv_search": []},
            },
            {
                "id": "err_idx",
                "site_link": "https://err.test",
                "categories": ["TV"],
                "search_capabilities": {"search": ["q"], "movie_search": [], "tv_search": ["ep", "q", "season"]},
            },
        ]
    )

    with (
        patch(
            "app.api.streaming.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"tv_idx", "text_only_idx", "err_idx"}),
        ),
        patch("app.services.jackett_client.retry.get_http_client", return_value=mock_http),
    ):
        response = client.post(
            "/search/multiple?search_type=tvsearch&query=Breaking+Bad&season=2&episode=5",
            json={"indexer_ids": ["tv_idx", "text_only_idx", "err_idx"]},
            headers=AUTH_HEADERS,
        )

    assert response.status_code == 200
    events = _parse_sse_response_text(response.text)
    complete_events = [json.loads(data) for ev, data in events if ev == "search_complete"]
    assert len(complete_events) == 1
    assert sorted(complete_events[0]["completed"]) == ["err_idx", "text_only_idx", "tv_idx"]
    assert complete_events[0]["failed"] == []

    paths_by_prefix = {path: params for path, params in captured_requests}
    assert "/api/v2.0/indexers/tv_idx/results/torznab/api" in paths_by_prefix
    assert paths_by_prefix["/api/v2.0/indexers/tv_idx/results/torznab/api"]["ep"] == "5"
    assert "/api/v2.0/indexers/text_only_idx/results/torznab/api" not in paths_by_prefix
    assert paths_by_prefix["/api/v2.0/indexers/text_only_idx/results"]["Query"] == "Breaking Bad S02E05"
    assert paths_by_prefix["/api/v2.0/indexers/err_idx/results"]["Query"] == "Breaking Bad S02E05"


def test_single_indexer_structured_search_and_circuit_breaker(client: TestClient) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<!DOCTYPE x><rss><channel/></rss>")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with (
        patch(
            "app.api.streaming.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"bad_xml_idx"}),
        ),
        patch("app.services.jackett_client.retry.get_http_client", return_value=mock_http),
    ):
        response = client.get("/search/bad_xml_idx?search_type=movie&tmdb_id=155", headers=AUTH_HEADERS)

    assert response.status_code == 200
    events = _parse_sse_response_text(response.text)
    error_events = [data for ev, data in events if ev == "indexer_error"]
    assert len(error_events) == 1
    assert "Unsafe XML declaration" in error_events[0]
    assert circuit_breaker.get_status("bad_xml_idx")["consecutive_failures"] == 1


@pytest.mark.asyncio
async def test_get_indexers_exposes_cached_search_capabilities(client: TestClient) -> None:
    sample_indexers = [
        {
            "id": "torznab_idx",
            "name": "Torznab Site",
            "type": "private",
            "configured": True,
            "site_link": "https://torznab.test/",
            "caps": [{"ID": "2000", "Name": "Movies"}, {"ID": "5000", "Name": "TV"}],
            "search_capabilities": {
                "search": ["q"],
                "movie_search": ["q", "imdbid", "tmdbid"],
                "tv_search": ["q", "tvdbid", "season", "ep"],
            },
        }
    ]
    with patch("app.services.jackett_client.indexers.fetch_indexers_data", return_value=sample_indexers):
        detailed = await get_detailed_configured_indexers("cookie")
    cache_module.set_detailed_configured_indexers_in_cache(detailed)

    response = client.get("/indexers", headers=AUTH_HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["indexers"][0]["search_capabilities"] == {
        "search": ["q"],
        "movie_search": ["imdbid", "q", "tmdbid"],
        "tv_search": ["ep", "q", "season", "tvdbid"],
    }


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_parse_torznab_xml_rejects_dtd_and_entities_across_multibyte_encodings(encoding: str) -> None:
    xml_text = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE rss [<!ENTITY xxe "INERT_MARKER">]>'
        '<rss version="2.0"><channel><item><title>&xxe;</title></item></channel></rss>'
    )
    payload = xml_text.encode(encoding)
    with pytest.raises(TorznabParseError, match="Unsafe XML declaration rejected from Torznab API"):
        parse_torznab_xml(payload, "utf_idx")


def test_parse_torznab_xml_rejects_utf32_dtd_payload() -> None:
    xml_text = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE rss [<!ENTITY xxe "INERT_MARKER">]>'
        '<rss version="2.0"><channel><item><title>&xxe;</title></item></channel></rss>'
    )
    with pytest.raises(TorznabParseError):
        parse_torznab_xml(xml_text.encode("utf-32"), "utf32_idx")


def test_parse_torznab_xml_maps_malformed_xml_to_parse_error() -> None:
    with pytest.raises(TorznabParseError, match="Invalid XML response from Torznab API"):
        parse_torznab_xml(b"<rss><channel><item></rss>", "broken_idx")


def test_search_route_rejects_utf16le_dtd_torznab_payload(client: TestClient) -> None:
    utf16_payload = (
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<!DOCTYPE rss [<!ENTITY marker "INERT_ENTITY">]>'
        '<rss version="2.0"><channel><item><title>&marker;</title></item></channel></rss>'
    ).encode("utf-16-le")
    # Prepend UTF-16LE BOM so Expat auto-detects UTF-16LE
    utf16_with_bom = b"\xff\xfe" + utf16_payload

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=utf16_with_bom, headers={"Content-Type": "application/rss+xml"})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cache_module.set_detailed_configured_indexers_in_cache(
        [
            {
                "id": "utf16_idx",
                "site_link": "https://utf16.test",
                "categories": ["Movies"],
                "search_capabilities": {
                    "search": ["q"],
                    "movie_search": ["imdbid", "q", "tmdbid", "year"],
                    "tv_search": [],
                },
            }
        ]
    )

    with (
        patch(
            "app.api.streaming.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"utf16_idx"}),
        ),
        patch("app.services.jackett_client.retry.get_http_client", return_value=mock_http),
    ):
        response = client.get("/search/utf16_idx?search_type=movie&imdb_id=tt0468569", headers=AUTH_HEADERS)

    assert response.status_code == 200
    events = _parse_sse_response_text(response.text)
    error_events = [data for ev, data in events if ev == "indexer_error"]
    assert len(error_events) == 1
    assert "Unsafe XML declaration" in error_events[0]


def test_inferred_capabilities_include_tmdbid_for_non_potato_movies_and_imdbid_tmdbid_for_tv() -> None:
    caps = parse_indexer_search_capabilities(
        {"potatoenabled": False},
        categories=["Movies", "TV"],
    )
    assert caps.get("movie_search") == ["imdbid", "q", "tmdbid", "year"]
    assert caps.get("tv_search") == ["ep", "imdbid", "q", "season", "tmdbid", "tvdbid"]
    assert indexer_supports_structured_search(
        caps,
        StructuredSearchParams(search_type="movie", tmdb_id="155"),
        "",
    )
    assert indexer_supports_structured_search(
        caps,
        StructuredSearchParams(search_type="tvsearch", imdb_id="tt0903747"),
        "",
    )


def test_synthesize_fallback_text_query_imdb_priority_and_numeric_id_suppression() -> None:
    # Empty query with IMDb ID puts IMDb ID before year/episode tokens
    assert (
        synthesize_fallback_text_query("", StructuredSearchParams(search_type="movie", imdb_id="tt0468569", year=2008))
        == "tt0468569 2008"
    )
    assert (
        synthesize_fallback_text_query(
            "", StructuredSearchParams(search_type="tvsearch", imdb_id="tt0903747", season=1, ep=1)
        )
        == "tt0903747 S01E01"
    )
    # Numeric-only TMDb/TVDB without a text title returns "" to avoid noisy JSON fallback
    assert (
        synthesize_fallback_text_query("", StructuredSearchParams(search_type="movie", tmdb_id="155", year=2008)) == ""
    )
    assert (
        synthesize_fallback_text_query("", StructuredSearchParams(search_type="tvsearch", tvdb_id="81189", season=1))
        == ""
    )
    # With a title present, numeric IDs do not block fallback
    assert (
        synthesize_fallback_text_query(
            "Inception", StructuredSearchParams(search_type="movie", tmdb_id="27205", year=2010)
        )
        == "Inception 2010"
    )


def test_imdb_normalization_and_search_route_validation(client: TestClient) -> None:
    from app.services.torznab import normalize_imdb_id

    assert normalize_imdb_id(68646) == "tt0068646"
    assert normalize_imdb_id("68646") == "tt0068646"
    assert normalize_imdb_id("TT68646") == "tt0068646"
    assert normalize_imdb_id("tt0068646") == "tt0068646"
    assert normalize_imdb_id("tt12345678") == "tt12345678"
    assert normalize_imdb_id("0000000") is None
    assert normalize_imdb_id("1234") is None
    assert normalize_imdb_id("12345678901") is None
    assert normalize_imdb_id(0) is None
    assert normalize_imdb_id(True) is None

    assert trimmed_result({"Title": "Godfather", "Imdb": 68646})["Imdb"] == "tt0068646"
    assert "Imdb" not in trimmed_result({"Title": "Invalid", "Imdb": "0000000"})

    # Reject non-positive, <5 digits, >10 digits with HTTP 400
    for bad_imdb in ("tt0000000", "00000", "tt1234", "tt12345678901"):
        resp = client.get(f"/search?search_type=movie&imdb_id={bad_imdb}", headers=AUTH_HEADERS)
        assert resp.status_code == 400, f"Expected 400 for imdb_id={bad_imdb}"

    # Accept 5-digit IMDb ID and zero-pad to 7 digits in Torznab request
    captured_urls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(request.url)
        return httpx.Response(200, content=SAMPLE_TORZNAB_RSS, headers={"Content-Type": "application/rss+xml"})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cache_module.set_detailed_configured_indexers_in_cache(
        [
            {
                "id": "movie_idx",
                "site_link": "https://movie.test",
                "categories": ["Movies"],
                "search_capabilities": {
                    "search": ["q"],
                    "movie_search": ["imdbid", "q", "tmdbid", "year"],
                    "tv_search": [],
                },
            }
        ]
    )
    with (
        patch(
            "app.api.streaming.ensure_jackett_auth_and_indexers",
            new_callable=AsyncMock,
            return_value=("cookie", {"movie_idx"}),
        ),
        patch("app.services.jackett_client.retry.get_http_client", return_value=mock_http),
    ):
        resp = client.get("/search?search_type=movie&imdb_id=tt68646", headers=AUTH_HEADERS)
    assert resp.status_code == 200
    assert captured_urls[0].params["imdbid"] == "tt0068646"


@pytest.mark.asyncio
async def test_negative_torznab_cache_avoids_repeat_unsupported_calls_and_clears_on_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.indexers import load_detailed_indexers
    from app.services.jackett_client.search import _fetch_structured_with_fallback

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("/results/torznab/api"):
            return httpx.Response(
                200,
                content=b'<?xml version="1.0"?><error code="201" description="Incorrect parameter"/>',
                headers={"Content-Type": "application/xml"},
            )
        return httpx.Response(
            200,
            content=json.dumps({"Results": [{"Title": "Fallback Hit"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    from app.services.torznab import IndexerSearchCapabilities

    caps_snapshot: dict[str, IndexerSearchCapabilities] = {
        "neg_idx": {
            "search": ["q"],
            "movie_search": ["imdbid", "q", "tmdbid", "year"],
            "tv_search": [],
        }
    }
    structured = StructuredSearchParams(search_type="movie", imdb_id="tt0468569")

    # First call hits Torznab -> 201 parameter error -> falls back to JSON and records negative cache
    res1 = await _fetch_structured_with_fallback(
        "neg_idx", "The Dark Knight", "cookie", structured, client=mock_http, capabilities_snapshot=caps_snapshot
    )
    assert res1 == [{"Title": "Fallback Hit"}]
    assert calls == [
        "/api/v2.0/indexers/neg_idx/results/torznab/api",
        "/api/v2.0/indexers/neg_idx/results",
    ]

    # Second call with same param scope skips Torznab entirely
    calls.clear()
    res2 = await _fetch_structured_with_fallback(
        "neg_idx", "The Dark Knight", "cookie", structured, client=mock_http, capabilities_snapshot=caps_snapshot
    )
    assert res2 == [{"Title": "Fallback Hit"}]
    assert calls == ["/api/v2.0/indexers/neg_idx/results"]

    # Different param scope (tmdbid) is NOT blocked by parameter-level 201 on imdbid
    calls.clear()
    res3 = await _fetch_structured_with_fallback(
        "neg_idx",
        "The Dark Knight",
        "cookie",
        StructuredSearchParams(search_type="movie", tmdb_id="155"),
        client=mock_http,
        capabilities_snapshot=caps_snapshot,
    )
    assert res3 == [{"Title": "Fallback Hit"}]
    assert calls[0] == "/api/v2.0/indexers/neg_idx/results/torznab/api"

    # Fresh indexer reload via load_detailed_indexers clears negative cache
    with (
        patch("app.api.indexers.get_detailed_configured_indexers_from_cache", return_value=None),
        patch("app.api.indexers.get_jackett_cookie_cached", new_callable=AsyncMock, return_value="cookie"),
        patch(
            "app.api.indexers.get_detailed_configured_indexers",
            new_callable=AsyncMock,
            return_value=[{"id": "neg_idx", "site_link": "https://neg.test", "categories": ["Movies"]}],
        ),
        patch("app.api.indexers.set_detailed_configured_indexers_in_cache"),
        patch("app.api.indexers.set_configured_indexers_in_cache"),
    ):
        await load_detailed_indexers()

    assert not cache_module.is_torznab_query_unsupported_in_cache("neg_idx", "movie", ("imdbid",))


@pytest.mark.asyncio
async def test_force_structured_search_bypasses_negative_cache_evicts_on_success_and_forwards_force() -> None:
    from app.config import Settings
    from app.services.jackett_client.search import _fetch_structured_with_fallback
    from app.services.torznab import IndexerSearchCapabilities

    torznab_mode = "reject_201"
    seen_calls: list[tuple[str, bool]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/results/torznab/api"):
            seen_calls.append(("torznab", True))
            if torznab_mode == "reject_201":
                return httpx.Response(
                    200,
                    content=b'<?xml version="1.0"?><error code="201" description="Incorrect parameter"/>',
                    headers={"Content-Type": "application/xml"},
                )
            if torznab_mode == "reject_501":
                return httpx.Response(501, text="Not Implemented")
            return httpx.Response(200, content=SAMPLE_TORZNAB_RSS, headers={"Content-Type": "application/rss+xml"})
        seen_calls.append(("json", True))
        return httpx.Response(
            200,
            content=json.dumps({"Results": [{"Title": "JSON Fallback"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    caps_snapshot: dict[str, IndexerSearchCapabilities] = {
        "idx_force": {
            "search": ["q"],
            "movie_search": ["imdbid", "q", "tmdbid", "year"],
            "tv_search": ["tvdbid", "q", "season", "ep"],
        }
    }
    structured_movie = StructuredSearchParams(search_type="movie", imdb_id="tt0468569")
    structured_tmdb_only = StructuredSearchParams(search_type="movie", tmdb_id="155")

    # Seed negative cache for idx_force and an unrelated indexer.
    cache_module.record_torznab_unsupported_in_cache("idx_force", "movie", ("imdbid",))
    cache_module.record_torznab_unsupported_in_cache("idx_force", "movie", ("tmdbid",))
    cache_module.record_torznab_unsupported_in_cache("other_idx", "movie", ("imdbid",))

    # 1. force=True on repeated 501 rejection refreshes negative cache and forwards force=True to JSON fallback.
    torznab_mode = "reject_501"
    with patch(
        "app.services.jackett_client.search._fetch_results_from_jackett",
        new_callable=AsyncMock,
        return_value=[{"Title": "Forced JSON"}],
    ) as spy_json:
        res_fallback = await _fetch_structured_with_fallback(
            "idx_force",
            "The Dark Knight",
            "cookie",
            structured_movie,
            client=mock_http,
            capabilities_snapshot=caps_snapshot,
            force=True,
        )
    assert res_fallback == [{"Title": "Forced JSON"}]
    assert seen_calls == [("torznab", True)]
    assert spy_json.await_args is not None
    assert spy_json.await_args.kwargs.get("force") is True
    assert cache_module.is_torznab_query_unsupported_in_cache("idx_force", "movie", ("imdbid",))

    # 2. force=True on tmdb_id-only query bypasses negative cache and evicts entry on Torznab success.
    seen_calls.clear()
    torznab_mode = "ok"
    res_tmdb = await _fetch_structured_with_fallback(
        "idx_force",
        "",
        "cookie",
        structured_tmdb_only,
        client=mock_http,
        capabilities_snapshot=caps_snapshot,
        force=True,
    )
    assert len(res_tmdb) == 1
    assert seen_calls == [("torznab", True)]
    assert not cache_module.is_torznab_query_unsupported_in_cache("idx_force", "movie", ("tmdbid",))
    # Unrelated indexer's negative cache entry remains intact.
    assert cache_module.is_torznab_query_unsupported_in_cache("other_idx", "movie", ("imdbid",))

    # 3. settings is threaded through capability cache lookup when capabilities_snapshot is omitted.
    custom_settings = Settings(JACKETT_API_URL="https://jackett.test", API_KEY="test-key", APP_AUTH_TOKEN="test-token")
    with patch(
        "app.services.jackett_client.search.get_indexer_search_capabilities_from_cache",
        return_value=caps_snapshot["idx_force"],
    ) as spy_caps:
        await _fetch_structured_with_fallback(
            "idx_force",
            "",
            "cookie",
            structured_tmdb_only,
            client=mock_http,
            settings=custom_settings,
        )
    spy_caps.assert_called_once_with("idx_force", settings=custom_settings)
