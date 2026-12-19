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


@pytest.mark.parametrize(
    ("field_name", "invalid_values", "valid_boundaries"),
    [
        ("PORT", [0, -1, 65536], [1, 65535]),
        ("MAX_CONCURRENT_INDEXERS", [0, -1], [1]),
        ("MAX_INDEXER_IDS", [0, -5], [1]),
        ("MAX_QUERY_LENGTH", [0, -10], [1]),
        ("CIRCUIT_BREAKER_FAILURE_THRESHOLD", [0, -1], [1]),
        ("HTTP_MAX_CONNECTIONS", [0, -1], [1]),
        ("TORRENT_PROXY_MAX_BYTES", [0, -1], [1]),
        ("HTTP_MAX_KEEPALIVE_CONNECTIONS", [-1], [0, 1]),
        ("RETRY_MAX_ATTEMPTS", [-1], [0, 1]),
        ("SEARCH_DEADLINE_SECONDS", [0.0, -1.0, float("inf"), float("nan")], [0.1, 120.0]),
        ("INDEXER_REQUEST_TIMEOUT_SECONDS", [0.0, -1.0, float("inf"), float("nan")], [0.1, 30.0]),
        ("INDEXER_TOTAL_TIMEOUT_SECONDS", [0.0, -1.0, float("inf"), float("nan")], [0.1, 60.0]),
        ("DOWNLOAD_CLIENT_TIMEOUT_SECONDS", [0.0, -1.0, float("inf"), float("nan")], [0.1, 15.0]),
        ("TORRENT_PROXY_TIMEOUT_SECONDS", [0.0, -1.0, float("inf"), float("nan")], [0.1, 15.0]),
        ("REFRESH_COOLDOWN_SECONDS", [-0.1, float("inf"), float("nan")], [0.0, 5.0]),
        ("CIRCUIT_BREAKER_COOLDOWN_SECONDS", [-0.1, float("inf"), float("nan")], [0.0, 60.0]),
        ("RETRY_BASE_DELAY_SECONDS", [-0.1, float("inf"), float("nan")], [0.0, 1.0]),
        ("AUTH_FAILURE_COOLDOWN_SECONDS", [-0.1, float("inf"), float("nan")], [0.0, 5.0]),
    ],
)
def test_numeric_settings_enforce_bounds_and_accept_valid_boundaries(
    field_name: str,
    invalid_values: list[Any],
    valid_boundaries: list[Any],
) -> None:
    for bad in invalid_values:
        with pytest.raises(ValidationError):
            Settings(**{field_name: bad})

    for good in valid_boundaries:
        instance = Settings(**{field_name: good})
        assert getattr(instance, field_name) == good


def test_numeric_settings_preserve_defaults() -> None:
    defaults = Settings()
    assert defaults.PORT == 9889
    assert defaults.MAX_CONCURRENT_INDEXERS == 10
    assert defaults.MAX_INDEXER_IDS == 100
    assert defaults.MAX_QUERY_LENGTH == 500
    assert defaults.SEARCH_DEADLINE_SECONDS == 120.0
    assert defaults.INDEXER_REQUEST_TIMEOUT_SECONDS == 30.0
    assert defaults.INDEXER_TOTAL_TIMEOUT_SECONDS == 60.0
    assert defaults.REFRESH_COOLDOWN_SECONDS == 5.0
    assert defaults.CIRCUIT_BREAKER_FAILURE_THRESHOLD == 5
    assert defaults.CIRCUIT_BREAKER_COOLDOWN_SECONDS == 60.0
    assert defaults.HTTP_MAX_CONNECTIONS == 100
    assert defaults.HTTP_MAX_KEEPALIVE_CONNECTIONS == 20
    assert defaults.RETRY_MAX_ATTEMPTS == 2
    assert defaults.RETRY_BASE_DELAY_SECONDS == 0.0
    assert defaults.AUTH_FAILURE_COOLDOWN_SECONDS == 5.0
    assert defaults.DOWNLOAD_CLIENT_TIMEOUT_SECONDS == 15.0
    assert defaults.TORRENT_PROXY_TIMEOUT_SECONDS == 15.0
    assert defaults.TORRENT_PROXY_MAX_BYTES == 10 * 1024 * 1024
    assert defaults.NEGATIVE_CACHE_MAX_ENTRIES == 1024
