from app.services.utils import (
    MAX_DESCRIPTION_LENGTH,
    MAX_METADATA_ITEM_LENGTH,
    MAX_METADATA_LIST_ITEMS,
    ResultDeduplicator,
    _sanitize_string_list,
    create_magnet_link,
    sanitize_http_url,
    sanitize_magnet_uri,
    trimmed_result,
    validate_infohash,
)

VALID_SHA1_HEX = "ABCDEF0123456789ABCDEF0123456789ABCDEF01"
VALID_BASE32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
VALID_SHA256_HEX = "0123456789abcdef" * 4


def test_create_magnet_link_prefers_magneturi() -> None:
    result = {
        "MagnetUri": "magnet:?xt=urn:btih:EXISTING_URI",
        "Link": "https://example.com/torrent.torrent",
        "InfoHash": VALID_SHA1_HEX,
    }
    assert create_magnet_link(result) == "magnet:?xt=urn:btih:EXISTING_URI"


def test_create_magnet_link_constructs_from_infohash() -> None:
    result = {
        "Link": "https://example.com/torrent.torrent",
        "InfoHash": VALID_SHA1_HEX,
    }
    assert create_magnet_link(result) == f"magnet:?xt=urn:btih:{VALID_SHA1_HEX.lower()}"

    # Also supports 32-char base32 and 64-char v2 SHA-256 infohashes
    assert (
        create_magnet_link({"Link": "https://example.com/t.torrent", "InfoHash": VALID_BASE32})
        == f"magnet:?xt=urn:btih:{VALID_BASE32.lower()}"
    )
    assert (
        create_magnet_link({"Link": "https://example.com/t.torrent", "InfoHash": VALID_SHA256_HEX})
        == f"magnet:?xt=urn:btih:{VALID_SHA256_HEX.lower()}"
    )


def test_create_magnet_link_fallback_to_link() -> None:
    result = {
        "Link": "https://example.com/torrent.torrent",
    }
    assert create_magnet_link(result) == "https://example.com/torrent.torrent"


def test_create_magnet_link_none_when_empty() -> None:
    assert create_magnet_link({}) is None


def test_create_magnet_link_handles_empty_whitespace_and_non_string_fields() -> None:
    assert (
        create_magnet_link(
            {
                "MagnetUri": "",
                "Link": "https://example.com/file.torrent",
                "InfoHash": VALID_SHA1_HEX,
            }
        )
        == f"magnet:?xt=urn:btih:{VALID_SHA1_HEX.lower()}"
    )
    assert (
        create_magnet_link(
            {
                "MagnetUri": "   ",
                "Link": "https://example.com/file.torrent",
                "InfoHash": 12345,
            }
        )
        == "https://example.com/file.torrent"
    )
    assert (
        create_magnet_link(
            {
                "MagnetUri": 999,
                "Link": "https://example.com/file.torrent",
                "InfoHash": "   ",
            }
        )
        == "https://example.com/file.torrent"
    )


def test_url_and_infohash_sanitization_rejects_unsafe_schemes_and_injection() -> None:
    # Unsafe schemes and control characters
    for unsafe in (
        "javascript:alert(1)",
        "JAVASCRIPT:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "vbscript:msgbox(1)",
        "\x00https://example.com/file.torrent",
        "\thttps://example.com/file.torrent",
        "https://example.com/\ninjected",
        "http:///no-host",
        "   ",
        None,
        123,
    ):
        assert sanitize_http_url(unsafe) is None

    assert sanitize_http_url("  HTTPS://Example.COM/path?a=1  ") == "HTTPS://Example.COM/path?a=1"
    assert sanitize_magnet_uri("  MAGNET:?xt=urn:btih:abc  ") == "MAGNET:?xt=urn:btih:abc"
    assert sanitize_magnet_uri("magnet:") is None
    assert sanitize_magnet_uri("javascript:alert(1)") is None
    assert sanitize_magnet_uri("\x01magnet:?xt=urn:btih:abc") is None

    # InfoHash injection / invalid length
    assert validate_infohash("deadbeef&tr=http://evil.test/announce") is None
    assert validate_infohash("short123") is None
    assert validate_infohash("g" * 40) is None
    assert validate_infohash("0" * 32) is None  # '0' is not valid RFC 4648 base32
    assert validate_infohash(f"\x00{VALID_SHA1_HEX}") is None
    assert validate_infohash(f"  {VALID_SHA1_HEX}  ") == VALID_SHA1_HEX.lower()

    # Fallback order preserved: invalid MagnetUri -> valid InfoHash -> valid Link
    assert (
        create_magnet_link(
            {
                "MagnetUri": "javascript:inert-magnet-marker",
                "InfoHash": VALID_SHA1_HEX,
                "Link": "https://example.test/file.torrent",
            }
        )
        == f"magnet:?xt=urn:btih:{VALID_SHA1_HEX.lower()}"
    )
    assert (
        create_magnet_link(
            {
                "MagnetUri": "javascript:inert-magnet-marker",
                "InfoHash": "deadbeef&tr=http://inert-tracker.test/announce",
                "Link": "https://example.test/file.torrent",
            }
        )
        == "https://example.test/file.torrent"
    )
    assert (
        create_magnet_link(
            {
                "MagnetUri": "javascript:inert-magnet-marker",
                "InfoHash": "deadbeef&tr=http://inert-tracker.test/announce",
                "Link": "javascript:inert-link-marker",
            }
        )
        is None
    )


def test_trimmed_result_formats_keys() -> None:
    raw = {
        "Title": "Linux ISO 24.04",
        "Link": "https://example.com/linux.torrent",
        "MagnetUri": "magnet:?xt=urn:btih:EXISTING",
        "InfoHash": VALID_SHA1_HEX,
        "Size": 1024000,
        "Seeders": 50,
        "Leechers": 5,
        "Peers": 99,
        "Tracker": "ubuntu_tracker",
        "Year": 2024,
        "Details": "https://example.com/details/1",
        "PublishDate": "2025-01-15T12:00:00Z",
        "Category": [4000, 4050],
        "CategoryDesc": "PC/ISO",
        "Grabs": 420,
        "DownloadVolumeFactor": 0.0,
        "UploadVolumeFactor": 1.0,
    }
    trimmed = trimmed_result(raw)

    assert trimmed["Title"] == "Linux ISO 24.04"
    assert trimmed["Link"] == "magnet:?xt=urn:btih:EXISTING"
    assert trimmed["MagnetUri"] == "magnet:?xt=urn:btih:EXISTING"
    assert trimmed["DownloadLink"] == "https://example.com/linux.torrent"
    assert trimmed["Size"] == 1024000
    assert trimmed["Seeders"] == 50
    assert trimmed["Leechers"] == 5
    assert trimmed["InfoHash"] == VALID_SHA1_HEX
    assert trimmed["IndexerId"] == "ubuntu_tracker"
    assert trimmed["Year"] == 2024
    assert "year" not in trimmed
    assert trimmed["Details"] == "https://example.com/details/1"
    assert trimmed["PublishDate"] == "2025-01-15T12:00:00Z"
    assert trimmed["Category"] == [4000, 4050]
    assert trimmed["CategoryDesc"] == "PC/ISO"
    assert trimmed["Grabs"] == 420
    assert trimmed["DownloadVolumeFactor"] == 0.0
    assert trimmed["UploadVolumeFactor"] == 1.0


def test_trimmed_result_leechers_peers_fallback_and_sanitization() -> None:
    # Falls back to Peers when Leechers is absent/None
    res_peers = trimmed_result({"Title": "T1", "Peers": 17})
    assert res_peers["Leechers"] == 17

    # Preserves explicit Leechers == 0 without falling back to Peers
    res_zero = trimmed_result({"Title": "T2", "Leechers": 0, "Peers": 17})
    assert res_zero["Leechers"] == 0

    # Sanitizes unsafe Details, MagnetUri, Link, DownloadLink (omitted when None)
    res_unsafe = trimmed_result(
        {
            "Title": "Unsafe",
            "Details": "javascript:inert-details-marker",
            "MagnetUri": "javascript:inert-magnet-marker",
            "Link": "javascript:inert-link-marker",
            "InfoHash": "deadbeef&tr=http://inert-tracker.test/announce",
        }
    )
    assert "Details" not in res_unsafe
    assert "MagnetUri" not in res_unsafe
    assert "DownloadLink" not in res_unsafe
    assert "Link" not in res_unsafe


def test_trimmed_result_additive_metadata_and_poster_sanitization() -> None:
    raw = {
        "Title": "Example Movie 2024 2160p",
        "Link": "https://jackett.test/dl/1",
        "Tracker": "private_tracker",
        "Imdb": 1234567,
        "TMDb": 98765,
        "TVDBId": 54321,
        "Poster": "https://image.tmdb.org/t/p/w500/poster.jpg",
        "Files": 12,
        "MinimumRatio": 1.0,
        "MinimumSeedTime": 259200,
        "TrackerType": "private",
        "Description": "Full release description",
    }
    trimmed = trimmed_result(raw)

    assert all(v is not None for v in trimmed.values())
    assert trimmed["Imdb"] == "tt1234567"
    assert trimmed["TMDb"] == 98765
    assert trimmed["TVDBId"] == 54321
    assert trimmed["Poster"] == "https://image.tmdb.org/t/p/w500/poster.jpg"
    assert trimmed["Files"] == 12
    assert trimmed["MinimumRatio"] == 1.0
    assert trimmed["MinimumSeedTime"] == 259200
    assert trimmed["TrackerType"] == "private"
    assert trimmed["Description"] == "Full release description"

    # Optional fields are omitted when absent/None
    minimal = trimmed_result({"Title": "Minimal"})
    assert minimal == {"Title": "Minimal"}
    for key in (
        "Imdb",
        "TMDb",
        "TVDBId",
        "Poster",
        "Files",
        "MinimumRatio",
        "MinimumSeedTime",
        "TrackerType",
        "Description",
    ):
        assert key not in minimal

    # Poster URL sanitization rejects unsafe schemes and control characters (key omitted)
    for unsafe_poster in (
        "javascript:alert(1)",
        "data:image/png;base64,AAAA",
        "ftp://example.com/poster.jpg",
        "https://example.com/poster\n.jpg",
        12345,
    ):
        assert "Poster" not in trimmed_result({"Title": "Bad Poster", "Poster": unsafe_poster})


def test_url_and_magnet_regex_boundary_cases() -> None:
    for invalid_http in (
        "http://",
        "https://",
        "http:///no-host",
        "http://?query=1",
        "http://#fragment",
        "http://\x7fexample.com",
        "ftp://example.com/file",
    ):
        assert sanitize_http_url(invalid_http) is None

    assert sanitize_http_url("http://example.com") == "http://example.com"
    assert sanitize_http_url("HTTPS://Example.org:8443/dl/1?a=b#c") == "HTTPS://Example.org:8443/dl/1?a=b#c"

    for invalid_magnet in (
        "magnet:",
        "magnet:?",
        "magnet:#frag",
        "magnet:?#frag",
        "magnet:?xt=urn:btih:abc\n",
        "magnet:?xt=urn:btih:abc\x7f",
        "http://example.com",
    ):
        assert sanitize_magnet_uri(invalid_magnet) is None

    assert sanitize_magnet_uri("magnet:?xt=urn:btih:abc") == "magnet:?xt=urn:btih:abc"
    assert sanitize_magnet_uri("MAGNET:?xt=urn:btih:abc#frag") == "MAGNET:?xt=urn:btih:abc#frag"
    assert sanitize_magnet_uri("magnet:xt=urn:btih:abc") == "magnet:xt=urn:btih:abc"


def test_trimmed_result_preserves_falsy_non_none_values_and_caps_description() -> None:
    long_desc = "  " + ("A" * (MAX_DESCRIPTION_LENGTH + 250)) + "  "
    trimmed = trimmed_result(
        {
            "Title": "Zero Values",
            "Size": 0,
            "Seeders": 0,
            "Leechers": 0,
            "Files": 0,
            "Grabs": 0,
            "Category": [],
            "DownloadVolumeFactor": 0.0,
            "UploadVolumeFactor": 0.0,
            "MinimumRatio": 0.0,
            "MinimumSeedTime": 0,
            "Description": long_desc,
        }
    )

    assert trimmed["Size"] == 0
    assert trimmed["Seeders"] == 0
    assert trimmed["Leechers"] == 0
    assert trimmed["Files"] == 0
    assert trimmed["Grabs"] == 0
    assert trimmed["Category"] == []
    assert trimmed["DownloadVolumeFactor"] == 0.0
    assert trimmed["UploadVolumeFactor"] == 0.0
    assert trimmed["MinimumRatio"] == 0.0
    assert trimmed["MinimumSeedTime"] == 0
    assert trimmed["Description"] == "A" * MAX_DESCRIPTION_LENGTH

    # Blank or non-string descriptions are omitted
    assert "Description" not in trimmed_result({"Title": "Blank", "Description": "   \t\n  "})
    assert "Description" not in trimmed_result({"Title": "NonStr", "Description": 12345})


def test_result_deduplicator() -> None:
    dedup = ResultDeduplicator()

    res1 = {"InfoHash": "unique_hash_1"}
    res2 = {"InfoHash": "unique_hash_2"}
    res1_dup = {"InfoHash": "unique_hash_1"}
    res1_upper_dup = {"InfoHash": "UNIQUE_HASH_1"}
    res1_padded_dup = {"InfoHash": "  Unique_Hash_1  "}
    no_hash = {"Title": "No Hash Torrent"}
    int_hash = {"InfoHash": 123456}

    assert not dedup.is_duplicate(res1)
    assert not dedup.is_duplicate(res2)
    assert dedup.is_duplicate(res1_dup)
    assert dedup.is_duplicate(res1_upper_dup)
    assert dedup.is_duplicate(res1_padded_dup)
    # Result without string infohash is not treated as duplicate
    assert not dedup.is_duplicate(no_hash)
    assert not dedup.is_duplicate(int_hash)

    # Test reset
    dedup.reset()
    assert not dedup.is_duplicate(res1)


def test_sanitize_string_list_trims_deduplicates_filters_and_caps() -> None:
    assert _sanitize_string_list("not-a-list") is None
    assert _sanitize_string_list([]) is None
    assert _sanitize_string_list([None, 42, "   ", "\x00bad", "line\nbreak", "\ttab"]) is None

    raw_items: list[object] = [
        "  Sci-Fi  ",
        "sci-fi",
        "ACTION",
        "Action",
        123,
        None,
        "   ",
        "bad\x07genre",
        "Drama\r\n",
        "Thriller",
    ]
    assert _sanitize_string_list(raw_items) == ["Sci-Fi", "ACTION", "Thriller"]

    # Enforces per-item length cap and total item count cap
    overlong = "  " + ("X" * (MAX_METADATA_ITEM_LENGTH + 25)) + "  "
    capped_len = _sanitize_string_list([overlong])
    assert capped_len == ["X" * MAX_METADATA_ITEM_LENGTH]

    many = [f"tag-{i}" for i in range(MAX_METADATA_LIST_ITEMS + 10)]
    capped_count = _sanitize_string_list(many)
    assert capped_count is not None
    assert len(capped_count) == MAX_METADATA_LIST_ITEMS
    assert capped_count[0] == "tag-0"
    assert capped_count[-1] == f"tag-{MAX_METADATA_LIST_ITEMS - 1}"


def test_trimmed_result_passes_sanitized_genres_tags_and_comments() -> None:
    raw = {
        "Title": "Example Release",
        "Genres": ["  Sci-Fi ", "sci-fi", "Adventure", "bad\x00value", 99],
        "Tags": [" 4K ", "HDR10", "hdr10", "   ", "bad\ntag"],
        "Comments": "  https://tracker.test/comments/42  ",
    }
    trimmed = trimmed_result(raw)
    assert trimmed["Genres"] == ["Sci-Fi", "Adventure"]
    assert trimmed["Tags"] == ["4K", "HDR10"]
    assert trimmed["Comments"] == "https://tracker.test/comments/42"

    # Malformed Comments URLs and empty/invalid lists are omitted
    bad_raw = {
        "Title": "Bad Metadata",
        "Genres": ["   ", "ctrl\x1fchar", 123],
        "Tags": "not-a-list",
        "Comments": "javascript:alert(1)",
    }
    bad_trimmed = trimmed_result(bad_raw)
    assert bad_trimmed == {"Title": "Bad Metadata"}

    # Results without Genres, Tags, or Comments keep identical payloads
    plain = trimmed_result({"Title": "Plain", "Seeders": 10})
    assert plain == {"Title": "Plain", "Seeders": 10}
