from app.config import Settings, get_settings, reset_settings_cache
from app.services.auth import (
    IndexerExecutionBudget,
    IndexerQueueTimeoutError,
    JackettAuthError,
    get_jackett_cookie,
    get_jackett_cookie_cached,
    reset_auth_failure_cooldown,
)
from app.services.http_client import (
    close_http_client,
    get_http_client,
    init_http_client,
    is_secure_url,
    redact_url,
    sanitize_error_text,
)
from app.services.jackett_client.indexers import (
    fetch_indexers_data,
    get_detailed_configured_indexers,
)
from app.services.jackett_client.pool import (
    INVALID_RESPONSE_FORMAT,
    NO_CONFIGURED_INDEXERS,
    TORZNAB_PARENT_GROUPS,
    close_torznab_xml_pool,
    get_torznab_xml_pool,
    init_torznab_xml_pool,
    reset_indexer_test_locks,
)
from app.services.jackett_client.probe import test_jackett_indexer
from app.services.jackett_client.stream import stream_jackett_results_for_indexer
from app.services.resilience import (
    TRANSIENT_HTTP_STATUSES,
    CircuitBreaker,
    circuit_breaker,
    get_indexer_semaphore,
    reset_indexer_semaphore,
)

__all__ = [
    "CircuitBreaker",
    "INVALID_RESPONSE_FORMAT",
    "IndexerExecutionBudget",
    "IndexerQueueTimeoutError",
    "JackettAuthError",
    "NO_CONFIGURED_INDEXERS",
    "Settings",
    "TORZNAB_PARENT_GROUPS",
    "TRANSIENT_HTTP_STATUSES",
    "circuit_breaker",
    "close_http_client",
    "close_torznab_xml_pool",
    "fetch_indexers_data",
    "get_detailed_configured_indexers",
    "get_http_client",
    "get_indexer_semaphore",
    "get_jackett_cookie",
    "get_jackett_cookie_cached",
    "get_settings",
    "get_torznab_xml_pool",
    "init_http_client",
    "init_torznab_xml_pool",
    "is_secure_url",
    "redact_url",
    "reset_auth_failure_cooldown",
    "reset_indexer_semaphore",
    "reset_indexer_test_locks",
    "reset_settings_cache",
    "sanitize_error_text",
    "stream_jackett_results_for_indexer",
    "test_jackett_indexer",
]
