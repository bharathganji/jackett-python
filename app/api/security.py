import hmac
import re

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.config import Settings, get_settings

QUERY_REQUIRED_ERROR = "Query parameter is required and cannot be empty"
INDEXER_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
CATEGORY_ID_PATTERN = re.compile(r"^[0-9]{1,10}$")
MAX_CATEGORY_IDS = 50

_bearer_scheme = HTTPBearer(auto_error=False)


class MultipleIndexerSearchRequest(BaseModel):
    indexer_ids: list[str] = Field(
        ...,
        min_length=1,
        description="List of configured indexer IDs to search",
    )


def get_request_settings(request: Request) -> Settings:
    """Return app-scoped Settings override when provided to create_app(), else dynamic get_settings()."""
    app_settings: Settings | None = getattr(request.app.state, "settings", None)
    return app_settings if app_settings is not None else get_settings()


def _validate_indexer_id(indexer_id: str) -> str:
    stripped = indexer_id.strip()
    if not stripped:
        raise HTTPException(status_code=400, detail="Indexer ID is required and cannot be empty")
    if not INDEXER_ID_PATTERN.fullmatch(stripped):
        raise HTTPException(status_code=400, detail="Invalid indexer ID format")
    return stripped


def _validate_query(query: str, *, max_length: int | None = None) -> str:
    stripped = query.strip()
    if not stripped:
        raise HTTPException(status_code=400, detail=QUERY_REQUIRED_ERROR)
    max_len = max_length if max_length is not None else get_settings().MAX_QUERY_LENGTH
    if len(stripped) > max_len:
        raise HTTPException(status_code=400, detail=f"Query exceeds maximum length of {max_len} characters")
    return stripped


def _validate_categories(raw_categories: list[str] | None) -> list[str] | None:
    """
    Parse and validate optional Torznab numeric category IDs from comma-separated or repeated query params.
    Returns a deduplicated list of numeric strings, or None when empty/omitted.
    """
    if not raw_categories:
        return None

    validated: list[str] = []
    seen: set[str] = set()

    for entry in raw_categories:
        for token in entry.split(","):
            stripped = token.strip()
            if not stripped:
                continue
            if not CATEGORY_ID_PATTERN.fullmatch(stripped) or int(stripped) <= 0:
                raise HTTPException(status_code=400, detail="Invalid category ID format")
            if stripped not in seen:
                seen.add(stripped)
                validated.append(stripped)
                if len(validated) > MAX_CATEGORY_IDS:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Too many category IDs requested (maximum {MAX_CATEGORY_IDS})",
                    )

    return validated or None


def _validate_and_deduplicate_indexer_ids(
    raw_indexer_ids: list[str],
    *,
    max_ids: int | None = None,
) -> list[str]:
    """Enforce MAX_INDEXER_IDS, strip whitespace, validate each ID, and preserve order while deduplicating."""
    effective_max_ids = max_ids if max_ids is not None else get_settings().MAX_INDEXER_IDS
    if len(raw_indexer_ids) > effective_max_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Too many indexer IDs requested (maximum {effective_max_ids})",
        )

    stripped_ids = [idx.strip() for idx in raw_indexer_ids if idx and idx.strip()]
    if not stripped_ids:
        raise HTTPException(status_code=400, detail="At least one valid indexer ID is required")

    unique_indexer_ids: list[str] = []
    seen: set[str] = set()
    for raw_id in stripped_ids:
        validated_id = _validate_indexer_id(raw_id)
        if validated_id not in seen:
            seen.add(validated_id)
            unique_indexer_ids.append(validated_id)
    return unique_indexer_ids


async def require_api_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_request_settings),
) -> None:
    """
    Enforce Bearer token authentication against APP_AUTH_TOKEN using constant-time comparison.
    Fails closed with HTTP 503 when APP_AUTH_TOKEN is unset or empty.
    """
    expected_token = settings.APP_AUTH_TOKEN.strip()
    if not expected_token:
        raise HTTPException(status_code=503, detail="Server authentication is not configured")

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not hmac.compare_digest(credentials.credentials, expected_token)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
