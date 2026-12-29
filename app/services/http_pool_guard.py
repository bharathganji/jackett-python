import logging
from collections import Counter
from typing import Any

import httpx

logger = logging.getLogger("app.services.http_client")

_KNOWN_CONNECTION_STATES = frozenset({"CONNECTING", "CONNECTION FAILED", "NEW", "ACTIVE", "IDLE", "CLOSED", "USED"})
_UNBOUNDED_POOL_THRESHOLD = 1_000_000_000


def _httpcore_version() -> str:
    try:
        import httpcore

        return str(getattr(httpcore, "__version__", "unknown"))
    except ImportError:
        return "unknown"


def _extract_connection_state(conn: Any) -> str:
    """Return a strictly redacted state label for an httpcore connection (never includes URLs/hosts/secrets)."""
    info_fn = getattr(conn, "info", None)
    if callable(info_fn):
        raw_info = info_fn()
        if isinstance(raw_info, str):
            parts = [part.strip() for part in raw_info.split(",")]
            candidates = parts if len(parts) == 1 else parts[1:]
            for candidate in candidates:
                if candidate in _KNOWN_CONNECTION_STATES:
                    return candidate

    is_closed_fn = getattr(conn, "is_closed", None)
    if callable(is_closed_fn) and is_closed_fn():
        return "CLOSED"
    is_idle_fn = getattr(conn, "is_idle", None)
    if callable(is_idle_fn) and is_idle_fn():
        return "IDLE"
    return "UNKNOWN"


def _format_connection_state_counts(connections: list[Any]) -> str:
    if not connections:
        return "none"
    counts = Counter(_extract_connection_state(conn) for conn in connections)
    return ",".join(f"{state}={counts[state]}" for state in sorted(counts))


def _prune_orphaned_connections(pool: Any) -> list[Any]:
    """
    Evict unowned, non-idle, non-closed connections from an HTTP/1.1 httpcore pool.

    Covers both CONNECTING-state leaks (cancelled between assignment and handle_async_request)
    and NEW/ACTIVE-state leaks (cancelled after _connect() creates AsyncHTTP11Connection in NEW
    state and before AsyncHTTP11Connection.handle_async_request enters its cleanup block).
    Returns the evicted connections so httpcore._close_connections() closes their TCP sockets.
    """
    connections = getattr(pool, "_connections", None)
    requests = getattr(pool, "_requests", None)
    if not isinstance(connections, list) or not isinstance(requests, list):
        logger.warning(
            "Unable to prune orphaned httpcore connections: expected list attributes '_connections' and '_requests' "
            "on %s (httpx=%s, httpcore=%s)",
            type(pool).__name__,
            httpx.__version__,
            _httpcore_version(),
        )
        return []

    if getattr(pool, "_http2", False):
        return []

    assigned_ids = {id(req.connection) for req in requests if getattr(req, "connection", None) is not None}
    pruned: list[Any] = []
    for conn in list(connections):
        if id(conn) in assigned_ids or getattr(conn, "_http2", False):
            continue
        is_idle_fn = getattr(conn, "is_idle", None)
        is_closed_fn = getattr(conn, "is_closed", None)
        if callable(is_idle_fn) and callable(is_closed_fn) and not is_idle_fn() and not is_closed_fn():
            connections.remove(conn)
            pruned.append(conn)
    return pruned


def _iter_client_pools(client: httpx.AsyncClient) -> list[Any]:
    transports: list[Any] = [getattr(client, "_transport", None)]
    mounts = getattr(client, "_mounts", None)
    if isinstance(mounts, dict):
        transports.extend(mounts.values())

    pools: list[Any] = []
    seen_ids: set[int] = set()
    for transport in transports:
        pool = getattr(transport, "_pool", None)
        if pool is not None and id(pool) not in seen_ids:
            seen_ids.add(id(pool))
            pools.append(pool)
    return pools


def _format_single_pool_diagnostics(pool: Any) -> str:
    connections = getattr(pool, "_connections", None)
    requests = getattr(pool, "_requests", None)
    if not isinstance(connections, list) or not isinstance(requests, list):
        return "pool=unavailable"

    max_connections = getattr(pool, "_max_connections", None)
    if isinstance(max_connections, int) and max_connections < _UNBOUNDED_POOL_THRESHOLD:
        conn_summary = f"{len(connections)}/{max_connections}"
    else:
        conn_summary = str(len(connections))

    queued = sum(1 for req in requests if callable(getattr(req, "is_queued", None)) and req.is_queued())
    active = len(requests) - queued
    states = _format_connection_state_counts(connections)
    return f"connections={conn_summary} requests={active} active/{queued} queued states={states}"


def format_pool_diagnostics(client: httpx.AsyncClient | None) -> str:
    """Return a redacted summary of connection and request counts/states across an AsyncClient's pools."""
    if client is None:
        return "pool=unavailable"
    pools = _iter_client_pools(client)
    if not pools:
        return "pool=unavailable"
    return "; ".join(_format_single_pool_diagnostics(pool) for pool in pools)


def _find_missing_pool_attrs(pool: Any, original_assign: Any) -> list[str]:
    missing_attrs: list[str] = []
    if not callable(original_assign):
        missing_attrs.append("_assign_requests_to_connections")
    if not isinstance(getattr(pool, "_connections", None), list):
        missing_attrs.append("_connections")
    if not isinstance(getattr(pool, "_requests", None), list):
        missing_attrs.append("_requests")
    return missing_attrs


def install_pool_orphan_guard(client: httpx.AsyncClient) -> httpx.AsyncClient:
    """Attach orphaned connection pruning to every httpcore pool on an httpx.AsyncClient."""
    pools = _iter_client_pools(client)
    if not pools:
        logger.warning(
            "Unable to install httpcore pool orphan guard: no transport '_pool' found on %s (httpx=%s, httpcore=%s)",
            type(client).__name__,
            httpx.__version__,
            _httpcore_version(),
        )
        return client

    for pool in pools:
        original_assign = getattr(pool, "_assign_requests_to_connections", None)
        if getattr(original_assign, "_orphan_guard_installed", False):
            continue

        missing_attrs = _find_missing_pool_attrs(pool, original_assign)
        if missing_attrs:
            logger.warning(
                "Unable to install httpcore pool orphan guard on %s: missing/incompatible attribute(s) %s "
                "(httpx=%s, httpcore=%s)",
                type(pool).__name__,
                ", ".join(missing_attrs),
                httpx.__version__,
                _httpcore_version(),
            )
            continue

        def _guarded_assign(_pool: Any = pool, _orig: Any = original_assign) -> Any:
            pruned = _prune_orphaned_connections(_pool)
            if pruned:
                logger.warning(
                    "Pruned %d orphaned httpcore connection(s) from pool (states=%s)",
                    len(pruned),
                    _format_connection_state_counts(pruned),
                )
            closing = _orig()
            if pruned:
                if isinstance(closing, list):
                    closing.extend(pruned)
                else:
                    return [*list(closing or ()), *pruned]
            return closing

        guarded_any: Any = _guarded_assign
        guarded_any._orphan_guard_installed = True
        pool._assign_requests_to_connections = _guarded_assign
    return client
