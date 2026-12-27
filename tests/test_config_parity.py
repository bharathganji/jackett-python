import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.api import app
from app.config import Settings

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_env_keys(text: str) -> set[str]:
    return set(re.findall(r"(?m)^#?\s*([A-Z][A-Z0-9_]+)\s*=", text))


def _extract_compose_env_keys(text: str) -> set[str]:
    return set(re.findall(r"^\s*-\s*([A-Z][A-Z0-9_]+)=", text, flags=re.MULTILINE))


def test_all_settings_fields_documented_in_env_example_and_readme() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    env_keys = _extract_env_keys(env_example)
    settings_fields = set(Settings.model_fields.keys())

    missing_in_env_example = sorted(settings_fields - env_keys)
    assert not missing_in_env_example, f"Settings missing from .env.example: {missing_in_env_example}"

    missing_in_readme = sorted(field for field in settings_fields if field not in readme)
    assert not missing_in_readme, f"Settings missing from README.md: {missing_in_readme}"


def test_core_and_download_settings_present_in_docker_compose() -> None:
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose_keys = _extract_compose_env_keys(compose)

    required_keys = {
        "JACKETT_API_URL",
        "API_KEY",
        "APP_AUTH_TOKEN",
        "QBITTORRENT_URL",
        "TRANSMISSION_URL",
        "TRANSMISSION_DEFAULT_LABELS",
        "DOWNLOAD_ALLOWED_SAVE_PATHS",
        "TORZNAB_UNSUPPORTED_CACHE_TTL_SECONDS",
        "TORZNAB_XML_PARSE_WORKERS",
        "TORZNAB_XML_PROCESS_POOL_MIN_BYTES",
    }
    missing = sorted(required_keys - compose_keys)
    assert not missing, f"Required settings missing from docker-compose.yml: {missing}"


def test_all_openapi_routes_documented_in_readme() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    openapi_paths = app.openapi().get("paths", {})
    assert openapi_paths, "Expected non-empty OpenAPI paths"

    missing_routes: list[str] = []
    for path, operations in sorted(openapi_paths.items()):
        for method in sorted(operations):
            method_upper = method.upper()
            if method_upper not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
                continue
            route_token = f"{method_upper} {path}"
            if route_token not in readme:
                missing_routes.append(route_token)

    assert not missing_routes, f"OpenAPI routes missing from README.md: {missing_routes}"


def _numeric_settings_fields() -> dict[str, Any]:
    return {name: info for name, info in Settings.model_fields.items() if info.annotation in (int, float)}


def _extract_numeric_bounds(field_info: Any) -> tuple[float | int | None, float | int | None, float | int | None]:
    ge_val: float | int | None = None
    gt_val: float | int | None = None
    le_val: float | int | None = None
    for meta in field_info.metadata:
        if hasattr(meta, "ge") and meta.ge is not None:
            ge_val = meta.ge
        if hasattr(meta, "gt") and meta.gt is not None:
            gt_val = meta.gt
        if hasattr(meta, "le") and meta.le is not None:
            le_val = meta.le
    return ge_val, gt_val, le_val


def _companion_overrides_for(field_name: str, value: float | int) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if field_name == "HTTP_MAX_CONNECTIONS":
        overrides["HTTP_MAX_KEEPALIVE_CONNECTIONS"] = 0
    elif field_name == "HTTP_MAX_KEEPALIVE_CONNECTIONS":
        overrides["HTTP_MAX_CONNECTIONS"] = max(1, int(value))
    elif field_name == "SEARCH_DEADLINE_SECONDS":
        overrides["INDEXER_REQUEST_TIMEOUT_SECONDS"] = float(value)
        overrides["INDEXER_TOTAL_TIMEOUT_SECONDS"] = float(value)
        overrides["MCP_SEARCH_DEADLINE_SECONDS"] = min(30.0, float(value))
    elif field_name == "INDEXER_TOTAL_TIMEOUT_SECONDS":
        overrides["INDEXER_REQUEST_TIMEOUT_SECONDS"] = float(value)
        overrides["SEARCH_DEADLINE_SECONDS"] = max(120.0, float(value))
    elif field_name == "INDEXER_REQUEST_TIMEOUT_SECONDS":
        overrides["INDEXER_TOTAL_TIMEOUT_SECONDS"] = max(60.0, float(value))
        overrides["SEARCH_DEADLINE_SECONDS"] = max(120.0, float(value))
    elif field_name == "DOWNLOAD_BATCH_DEADLINE_SECONDS":
        overrides["DOWNLOAD_CLIENT_TIMEOUT_SECONDS"] = float(value)
    elif field_name == "DOWNLOAD_CLIENT_TIMEOUT_SECONDS":
        overrides["DOWNLOAD_BATCH_DEADLINE_SECONDS"] = max(60.0, float(value))
    elif field_name == "MAX_INDEXER_IDS":
        overrides["MCP_MAX_INDEXER_IDS"] = min(25, int(value))
    elif field_name == "MCP_SEARCH_MAX_LIMIT":
        overrides["MCP_SEARCH_DEFAULT_LIMIT"] = min(20, int(value))
    return overrides


def test_all_numeric_settings_declare_explicit_lower_bound() -> None:
    missing_lower: list[str] = []
    for field_name, field_info in _numeric_settings_fields().items():
        ge_val, gt_val, _ = _extract_numeric_bounds(field_info)
        if ge_val is None and gt_val is None:
            missing_lower.append(field_name)
    assert not missing_lower, f"Numeric settings missing explicit lower bound (ge/gt): {missing_lower}"


@pytest.mark.parametrize("field_name", sorted(_numeric_settings_fields().keys()))
def test_numeric_settings_enforce_bounds_and_accept_valid_boundaries(field_name: str) -> None:
    field_info = Settings.model_fields[field_name]
    is_float = field_info.annotation is float
    ge_val, gt_val, le_val = _extract_numeric_bounds(field_info)

    invalid_values: list[Any] = []
    valid_boundaries: list[Any] = []

    if ge_val is not None:
        invalid_values.append(ge_val - (0.1 if is_float else 1))
        valid_boundaries.append(ge_val)
    if gt_val is not None:
        invalid_values.extend([gt_val, gt_val - (1.0 if is_float else 1)])
        valid_boundaries.append(gt_val + (0.1 if is_float else 1))
    if le_val is not None:
        invalid_values.append(le_val + (0.1 if is_float else 1))
        valid_boundaries.append(le_val)
    if is_float:
        invalid_values.extend([float("inf"), float("-inf"), float("nan")])

    assert invalid_values, f"Expected at least one invalid test value for {field_name}"
    assert valid_boundaries, f"Expected at least one valid boundary for {field_name}"

    for bad in invalid_values:
        with pytest.raises(ValidationError):
            Settings(**{field_name: bad})

    for good in valid_boundaries:
        kwargs = _companion_overrides_for(field_name, good)
        kwargs[field_name] = good
        instance = Settings(**kwargs)
        assert getattr(instance, field_name) == good


def test_numeric_settings_preserve_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TORZNAB_XML_PARSE_WORKERS", raising=False)
    expected_defaults: dict[str, int | float] = {
        "PORT": 9889,
        "MAX_CONCURRENT_INDEXERS": 25,
        "MAX_INDEXER_IDS": 100,
        "MAX_QUERY_LENGTH": 500,
        "SEARCH_DEADLINE_SECONDS": 120.0,
        "SSE_KEEPALIVE_INTERVAL_SECONDS": 15.0,
        "INDEXER_REQUEST_TIMEOUT_SECONDS": 30.0,
        "INDEXER_TOTAL_TIMEOUT_SECONDS": 60.0,
        "REFRESH_COOLDOWN_SECONDS": 5.0,
        "STALE_FALLBACK_RETRY_SECONDS": 30.0,
        "CIRCUIT_BREAKER_FAILURE_THRESHOLD": 5,
        "CIRCUIT_BREAKER_COOLDOWN_SECONDS": 60.0,
        "HTTP_MAX_CONNECTIONS": 100,
        "HTTP_MAX_KEEPALIVE_CONNECTIONS": 30,
        "RETRY_MAX_ATTEMPTS": 2,
        "RETRY_BASE_DELAY_SECONDS": 0.0,  # Overridden to 0.0 in tests/conftest.py
        "AUTH_FAILURE_COOLDOWN_SECONDS": 5.0,
        "AUTH_LOGIN_TIMEOUT_SECONDS": 30.0,
        "TORZNAB_UNSUPPORTED_CACHE_TTL_SECONDS": 3600.0,
        "NEGATIVE_CACHE_MAX_ENTRIES": 1024,
        "TORZNAB_XML_PARSE_WORKERS": 2,
        "TORZNAB_XML_PROCESS_POOL_MIN_BYTES": 65536,
        "JACKETT_JSON_PROCESS_POOL_MIN_BYTES": 65536,
        "PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS": 5.0,
        "TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES": 65536,
        "DOWNLOAD_CLIENT_TIMEOUT_SECONDS": 15.0,
        "DOWNLOAD_CLIENTS_CACHE_TTL_SECONDS": 15.0,
        "DOWNLOAD_BATCH_CONCURRENCY": 5,
        "DOWNLOAD_BATCH_DEADLINE_SECONDS": 60.0,
        "TORRENT_PROXY_TIMEOUT_SECONDS": 15.0,
        "TORRENT_PROXY_MAX_BYTES": 10 * 1024 * 1024,
        "GZIP_MIN_BYTES": 500,
        "GZIP_COMPRESS_LEVEL": 5,
        "MCP_SEARCH_DEFAULT_LIMIT": 20,
        "MCP_SEARCH_MAX_LIMIT": 50,
        "MCP_MAX_INDEXER_IDS": 25,
        "MCP_SEARCH_DEADLINE_SECONDS": 30.0,
        "MCP_INSPECT_MAX_FILES": 100,
        "MCP_INSPECT_TOKEN_TTL_SECONDS": 900.0,
        "MCP_INSPECT_TOKEN_MAX_ENTRIES": 4096,
        "MCP_SEARCH_CACHE_TTL_SECONDS": 60.0,
        "MCP_SEARCH_CACHE_MAX_ENTRIES": 256,
        "MCP_RATE_LIMIT_RPS": 2.0,
        "MCP_RATE_LIMIT_BURST": 10,
        "MCP_MAX_CONCURRENT_REQUESTS_PER_IP": 4,
        "MCP_IP_TRACKER_MAX_ENTRIES": 4096,
        "MCP_MAX_REQUEST_BODY_BYTES": 65536,
    }
    numeric_fields = set(_numeric_settings_fields().keys())
    assert set(expected_defaults.keys()) == numeric_fields

    defaults = Settings()
    for field_name, expected in expected_defaults.items():
        assert getattr(defaults, field_name) == expected, f"Default mismatch for {field_name}"


@pytest.mark.parametrize(
    "valid_kwargs",
    [
        {"HTTP_MAX_CONNECTIONS": 10, "HTTP_MAX_KEEPALIVE_CONNECTIONS": 10},
        {
            "INDEXER_REQUEST_TIMEOUT_SECONDS": 30.0,
            "INDEXER_TOTAL_TIMEOUT_SECONDS": 30.0,
            "SEARCH_DEADLINE_SECONDS": 30.0,
        },
        {"DOWNLOAD_CLIENT_TIMEOUT_SECONDS": 15.0, "DOWNLOAD_BATCH_DEADLINE_SECONDS": 15.0},
        {"MCP_SEARCH_DEFAULT_LIMIT": 25, "MCP_SEARCH_MAX_LIMIT": 25},
        {"MCP_MAX_INDEXER_IDS": 10, "MAX_INDEXER_IDS": 10},
        {"MCP_SEARCH_DEADLINE_SECONDS": 120.0, "SEARCH_DEADLINE_SECONDS": 120.0},
    ],
)
def test_settings_cross_field_invariants_accept_equal_boundaries(valid_kwargs: dict[str, Any]) -> None:
    instance = Settings(**valid_kwargs)
    for key, expected in valid_kwargs.items():
        assert getattr(instance, key) == expected


@pytest.mark.parametrize(
    "invalid_kwargs",
    [
        {"HTTP_MAX_CONNECTIONS": 10, "HTTP_MAX_KEEPALIVE_CONNECTIONS": 11},
        {"INDEXER_REQUEST_TIMEOUT_SECONDS": 61.0, "INDEXER_TOTAL_TIMEOUT_SECONDS": 60.0},
        {"INDEXER_TOTAL_TIMEOUT_SECONDS": 121.0, "SEARCH_DEADLINE_SECONDS": 120.0},
        {"DOWNLOAD_CLIENT_TIMEOUT_SECONDS": 61.0, "DOWNLOAD_BATCH_DEADLINE_SECONDS": 60.0},
        {"MCP_SEARCH_DEFAULT_LIMIT": 51, "MCP_SEARCH_MAX_LIMIT": 50},
        {"MCP_MAX_INDEXER_IDS": 101, "MAX_INDEXER_IDS": 100},
        {"MCP_SEARCH_DEADLINE_SECONDS": 121.0, "SEARCH_DEADLINE_SECONDS": 120.0},
    ],
)
def test_settings_cross_field_invariants_reject_mismatched_values(invalid_kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Settings(**invalid_kwargs)
