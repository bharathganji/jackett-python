import re
from pathlib import Path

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
