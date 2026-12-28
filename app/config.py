import functools
from typing import Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True, allow_inf_nan=False)

    JACKETT_API_URL: str = ""
    API_KEY: str = ""
    PORT: int = Field(default=9889, ge=1, le=65535)
    APP_AUTH_TOKEN: str = ""
    CORS_ALLOWED_ORIGINS: str = ""
    CORS_ALLOW_CREDENTIALS: bool = False
    CACHE_DIR: str = ""
    MAX_CONCURRENT_INDEXERS: int = Field(default=25, ge=1)
    MAX_INDEXER_IDS: int = Field(default=100, ge=1)
    MAX_QUERY_LENGTH: int = Field(default=500, ge=1)
    SEARCH_DEADLINE_SECONDS: float = Field(default=120.0, gt=0.0)
    SSE_KEEPALIVE_INTERVAL_SECONDS: float = Field(default=15.0, ge=0.0)
    INDEXER_REQUEST_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.0)
    INDEXER_TOTAL_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0.0)
    REFRESH_COOLDOWN_SECONDS: float = Field(default=5.0, ge=0.0)
    STALE_FALLBACK_RETRY_SECONDS: float = Field(default=30.0, ge=0.0)
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = Field(default=5, ge=1)
    CIRCUIT_BREAKER_COOLDOWN_SECONDS: float = Field(default=60.0, ge=0.0)
    HTTP_MAX_CONNECTIONS: int = Field(default=100, ge=1)
    HTTP_MAX_KEEPALIVE_CONNECTIONS: int = Field(default=30, ge=0)
    RETRY_MAX_ATTEMPTS: int = Field(default=2, ge=0)
    RETRY_BASE_DELAY_SECONDS: float = Field(default=0.25, ge=0.0)
    AUTH_FAILURE_COOLDOWN_SECONDS: float = Field(default=5.0, ge=0.0)
    AUTH_LOGIN_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.0)
    TORZNAB_UNSUPPORTED_CACHE_TTL_SECONDS: float = Field(default=3600.0, ge=0.0)
    NEGATIVE_CACHE_MAX_ENTRIES: int = Field(default=1024, ge=0)
    TORZNAB_XML_PARSE_WORKERS: int = Field(default=2, ge=0)
    TORZNAB_XML_PROCESS_POOL_MIN_BYTES: int = Field(default=65536, ge=0)
    JACKETT_JSON_PROCESS_POOL_MIN_BYTES: int = Field(default=65536, ge=0)
    PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS: float = Field(default=5.0, ge=0.0)
    TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES: int = Field(default=65536, ge=0)

    # Download client bridge & .torrent proxy settings
    QBITTORRENT_URL: str = ""
    QBITTORRENT_USERNAME: str = ""
    QBITTORRENT_PASSWORD: str = ""
    QBITTORRENT_DEFAULT_CATEGORY: str = ""
    QBITTORRENT_DEFAULT_TAGS: str = ""
    QBITTORRENT_DEFAULT_PAUSED: bool = False
    TRANSMISSION_URL: str = ""
    TRANSMISSION_USERNAME: str = ""
    TRANSMISSION_PASSWORD: str = ""
    TRANSMISSION_DEFAULT_LABELS: str = ""
    TRANSMISSION_DEFAULT_PAUSED: bool = False
    DOWNLOAD_CLIENT_DEFAULT: str = ""
    DOWNLOAD_ALLOWED_SAVE_PATHS: str = ""
    DOWNLOAD_CLIENT_TIMEOUT_SECONDS: float = Field(default=15.0, gt=0.0)
    DOWNLOAD_CLIENTS_CACHE_TTL_SECONDS: float = Field(default=15.0, ge=0.0)
    DOWNLOAD_BATCH_CONCURRENCY: int = Field(default=5, ge=1)
    DOWNLOAD_BATCH_DEADLINE_SECONDS: float = Field(default=60.0, gt=0.0)
    TORRENT_PROXY_TIMEOUT_SECONDS: float = Field(default=15.0, gt=0.0)
    TORRENT_PROXY_MAX_BYTES: int = Field(default=10 * 1024 * 1024, ge=1)
    TORRENT_INSPECT_CACHE_TTL_SECONDS: float = Field(default=300.0, ge=0.0)
    TORRENT_INSPECT_CACHE_MAX_ENTRIES: int = Field(default=256, ge=0)

    # HTTP response compression settings
    GZIP_ENABLED: bool = True
    GZIP_MIN_BYTES: int = Field(default=500, ge=0)
    GZIP_COMPRESS_LEVEL: int = Field(default=5, ge=1, le=9)

    # Public read-only MCP server settings
    MCP_SEARCH_DEFAULT_LIMIT: int = Field(default=20, ge=1)
    MCP_SEARCH_MAX_LIMIT: int = Field(default=50, ge=1)
    MCP_MAX_INDEXER_IDS: int = Field(default=25, ge=1)
    MCP_SEARCH_DEADLINE_SECONDS: float = Field(default=30.0, gt=0.0)
    MCP_INSPECT_MAX_FILES: int = Field(default=100, ge=1, le=500)
    MCP_INSPECT_MAX_EXTENSIONS: int = Field(default=50, ge=1, le=500)
    MCP_INSPECT_MAX_TRACKERS: int = Field(default=20, ge=1, le=100)
    MCP_INSPECT_TOKEN_TTL_SECONDS: float = Field(default=900.0, gt=0.0)
    MCP_INSPECT_TOKEN_MAX_ENTRIES: int = Field(default=4096, ge=1)
    MCP_INSPECT_CACHE_TTL_SECONDS: float = Field(default=300.0, ge=0.0)
    MCP_INSPECT_CACHE_MAX_ENTRIES: int = Field(default=256, ge=0)
    MCP_INSPECT_MAX_CONCURRENT_FETCHES: int = Field(default=8, ge=1)
    MCP_SEARCH_CACHE_TTL_SECONDS: float = Field(default=60.0, ge=0.0)
    MCP_SEARCH_CACHE_MAX_ENTRIES: int = Field(default=256, ge=0)
    MCP_RATE_LIMIT_RPS: float = Field(default=2.0, gt=0.0)
    MCP_RATE_LIMIT_BURST: int = Field(default=10, ge=1)
    MCP_MAX_CONCURRENT_REQUESTS_PER_IP: int = Field(default=4, ge=1)
    MCP_IP_TRACKER_MAX_ENTRIES: int = Field(default=4096, ge=1)
    MCP_MAX_REQUEST_BODY_BYTES: int = Field(default=65536, ge=1)
    MCP_TRUSTED_PROXY_IPS: str = ""
    MCP_ALLOWED_HOSTS: str = "localhost,127.0.0.1,[::1]"
    MCP_ALLOWED_ORIGINS: str = "http://localhost,http://localhost:*,http://127.0.0.1,http://127.0.0.1:*"

    @model_validator(mode="after")
    def _validate_cross_field_invariants(self) -> Self:
        if self.HTTP_MAX_KEEPALIVE_CONNECTIONS > self.HTTP_MAX_CONNECTIONS:
            raise ValueError("HTTP_MAX_KEEPALIVE_CONNECTIONS must be less than or equal to HTTP_MAX_CONNECTIONS")
        if self.INDEXER_REQUEST_TIMEOUT_SECONDS > self.INDEXER_TOTAL_TIMEOUT_SECONDS:
            raise ValueError(
                "INDEXER_REQUEST_TIMEOUT_SECONDS must be less than or equal to INDEXER_TOTAL_TIMEOUT_SECONDS"
            )
        if self.INDEXER_TOTAL_TIMEOUT_SECONDS > self.SEARCH_DEADLINE_SECONDS:
            raise ValueError("INDEXER_TOTAL_TIMEOUT_SECONDS must be less than or equal to SEARCH_DEADLINE_SECONDS")
        if self.DOWNLOAD_CLIENT_TIMEOUT_SECONDS > self.DOWNLOAD_BATCH_DEADLINE_SECONDS:
            raise ValueError(
                "DOWNLOAD_CLIENT_TIMEOUT_SECONDS must be less than or equal to DOWNLOAD_BATCH_DEADLINE_SECONDS"
            )
        if self.MCP_SEARCH_DEFAULT_LIMIT > self.MCP_SEARCH_MAX_LIMIT:
            raise ValueError("MCP_SEARCH_DEFAULT_LIMIT must be less than or equal to MCP_SEARCH_MAX_LIMIT")
        if self.MCP_MAX_INDEXER_IDS > self.MAX_INDEXER_IDS:
            if "MCP_MAX_INDEXER_IDS" in self.model_fields_set:
                raise ValueError("MCP_MAX_INDEXER_IDS must be less than or equal to MAX_INDEXER_IDS")
            object.__setattr__(self, "MCP_MAX_INDEXER_IDS", self.MAX_INDEXER_IDS)
        if self.MCP_SEARCH_DEADLINE_SECONDS > self.SEARCH_DEADLINE_SECONDS:
            if "MCP_SEARCH_DEADLINE_SECONDS" in self.model_fields_set:
                raise ValueError("MCP_SEARCH_DEADLINE_SECONDS must be less than or equal to SEARCH_DEADLINE_SECONDS")
            object.__setattr__(self, "MCP_SEARCH_DEADLINE_SECONDS", self.SEARCH_DEADLINE_SECONDS)
        return self


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached, immutable application settings."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the cached Settings instance (useful in tests after env overrides)."""
    get_settings.cache_clear()
