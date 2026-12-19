import functools

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    JACKETT_API_URL: str = ""
    API_KEY: str = ""
    PORT: int = 9889
    APP_AUTH_TOKEN: str = ""
    CORS_ALLOWED_ORIGINS: str = ""
    CORS_ALLOW_CREDENTIALS: bool = False
    CACHE_DIR: str = ""
    MAX_CONCURRENT_INDEXERS: int = 10
    MAX_INDEXER_IDS: int = 100
    MAX_QUERY_LENGTH: int = 500
    SEARCH_DEADLINE_SECONDS: float = 120.0
    SSE_KEEPALIVE_INTERVAL_SECONDS: float = Field(default=15.0, ge=0.0)
    INDEXER_REQUEST_TIMEOUT_SECONDS: float = 30.0
    INDEXER_TOTAL_TIMEOUT_SECONDS: float = 60.0
    REFRESH_COOLDOWN_SECONDS: float = 5.0
    STALE_FALLBACK_RETRY_SECONDS: float = Field(default=30.0, ge=0.0)
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = 5
    CIRCUIT_BREAKER_COOLDOWN_SECONDS: float = 60.0
    HTTP_MAX_CONNECTIONS: int = 100
    HTTP_MAX_KEEPALIVE_CONNECTIONS: int = 20
    RETRY_MAX_ATTEMPTS: int = 2
    RETRY_BASE_DELAY_SECONDS: float = 0.25
    AUTH_FAILURE_COOLDOWN_SECONDS: float = 5.0
    AUTH_LOGIN_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.0)
    TORZNAB_UNSUPPORTED_CACHE_TTL_SECONDS: float = Field(default=3600.0, ge=0.0)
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
    DOWNLOAD_CLIENT_TIMEOUT_SECONDS: float = 15.0
    DOWNLOAD_BATCH_CONCURRENCY: int = Field(default=5, ge=1)
    DOWNLOAD_BATCH_DEADLINE_SECONDS: float = Field(default=60.0, gt=0.0)
    TORRENT_PROXY_TIMEOUT_SECONDS: float = 15.0
    TORRENT_PROXY_MAX_BYTES: int = 10 * 1024 * 1024


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached, immutable application settings."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the cached Settings instance (useful in tests after env overrides)."""
    get_settings.cache_clear()
