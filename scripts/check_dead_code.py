#!/usr/bin/env python3
"""AST-based dead-code checker for production modules under app/.

Detects top-level functions (sync and async) defined under app/ that are never
referenced anywhere else in app/ (excluding their own definition and __all__
re-exports), while allowlisting framework entrypoints (FastAPI/MCP decorated
handlers, lifecycle hooks, Pydantic validators, and dunder helpers).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "app"

# Explicit allowlist for runtime/ASGI/CLI entrypoints and public API/library helpers
# that may be invoked externally or only by tests/tooling.
ALLOWLISTED_FUNCTIONS: set[tuple[str, str]] = {
    ("app/main.py", "main"),
    ("app/api/__init__.py", "create_app"),
    ("app/api/indexers.py", "reset_refresh_cooldown"),
    ("app/api/indexers_http.py", "reset_indexers_http_cache"),
    ("app/api/middleware/mcp_guard_helpers.py", "extract_host_without_port"),
    ("app/config.py", "reset_settings_cache"),
    ("app/services/auth/coordination.py", "reset_auth_failure_cooldown"),
    ("app/services/cache/cookies.py", "clear_jackett_cookie_cache"),
    ("app/services/cache/negative.py", "clear_browse_negative_cache"),
    ("app/services/cache/negative.py", "clear_torznab_negative_cache"),
    ("app/services/cache/search.py", "clear_search_result_cache"),
    ("app/services/cache/state.py", "get_detailed_indexers_cache_generation"),
    ("app/services/cache/state.py", "reset_cache_state"),
    ("app/services/download_clients/http.py", "reset_download_client_state"),
    ("app/services/download_clients/mutations.py", "list_download_torrent_files"),
    ("app/services/download_clients/qbittorrent/files.py", "qb_list_torrent_files"),
    ("app/services/download_clients/service.py", "list_download_torrents"),
    ("app/services/download_clients/service.py", "list_download_torrents_json"),
    ("app/services/download_clients/transmission/files.py", "transmission_list_torrent_files"),
    ("app/services/http_client.py", "reset_http_client_state"),
    ("app/services/jackett_client/pool.py", "get_torznab_xml_pool"),
    ("app/services/jackett_client/pool.py", "reset_jackett_client_state"),
    ("app/services/mcp_search/inspect.py", "reset_mcp_inspect_state"),
    ("app/services/mcp_search/search.py", "reset_in_flight_searches"),
    ("app/services/mcp_serializer.py", "reset_inspect_token_store"),
    ("app/services/resilience.py", "reset_indexer_semaphore"),
    ("app/services/utils.py", "create_magnet_link"),
}

FRAMEWORK_DECORATOR_ATTRS = frozenset(
    {
        "get",
        "post",
        "put",
        "delete",
        "patch",
        "options",
        "head",
        "api_route",
        "route",
        "middleware",
        "exception_handler",
        "on_event",
        "tool",
        "resource",
        "prompt",
        "field_validator",
        "model_validator",
        "validator",
    }
)


def _has_framework_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute) and target.attr in FRAMEWORK_DECORATOR_ATTRS:
            return True
        if isinstance(target, ast.Name) and target.id in FRAMEWORK_DECORATOR_ATTRS:
            return True
    return False


def _collect_references(tree: ast.Module, *, include_imports: bool = True) -> set[str]:
    """Collect all identifier names referenced in a module (excluding __all__ string literals)."""
    refs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            refs.add(node.id)
        elif isinstance(node, ast.Attribute):
            refs.add(node.attr)
        elif include_imports and isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    refs.add(alias.name)
    return refs


def _is_referenced_in_same_file(tree: ast.Module, target_stmt: ast.stmt, name: str) -> bool:
    for other_stmt in tree.body:
        if other_stmt is target_stmt:
            continue
        for sub in ast.walk(other_stmt):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id == name:
                return True
            if isinstance(sub, ast.Attribute) and sub.attr == name:
                return True
    return False


def find_dead_functions() -> list[str]:
    py_files = sorted(APP_DIR.rglob("*.py"))
    trees = {f: ast.parse(f.read_text(encoding="utf-8"), filename=str(f)) for f in py_files}

    # Build global reference counts across all production files.
    # Pure re-exports (`from ... import foo` + `__all__`) in __init__.py do not count as usage,
    # while real calls/references in __init__.py (such as app/api/__init__.py lifespan) do.
    global_refs: dict[str, set[Path]] = {}
    for py_file, tree in trees.items():
        include_imports = py_file.name != "__init__.py"
        for name in _collect_references(tree, include_imports=include_imports):
            global_refs.setdefault(name, set()).add(py_file)

    dead: list[str] = []
    for py_file, tree in trees.items():
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        for stmt in tree.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            name = stmt.name
            if (name.startswith("__") and name.endswith("__")) or (rel, name) in ALLOWLISTED_FUNCTIONS:
                continue
            if _has_framework_decorator(stmt):
                continue
            if any(f != py_file for f in global_refs.get(name, set())):
                continue
            if not _is_referenced_in_same_file(tree, stmt, name):
                dead.append(f"{rel}:{stmt.lineno}: unused function {name!r}")

    return dead


def main() -> int:
    dead = find_dead_functions()
    if dead:
        print("Dead-code check failed — unreferenced production functions found:", file=sys.stderr)
        for item in dead:
            print(f"  {item}", file=sys.stderr)
        return 1
    print("Dead-code check passed: 0 unreferenced production functions under app/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
