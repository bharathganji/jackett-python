"""Repository-wide AST guardrails preventing regression of Code Health Wave 3 invariants."""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "app"
TESTS_DIR = REPO_ROOT / "tests"


def test_no_production_compat_shims_or_default_sentinels() -> None:
    """Reject reintroduction of app/services/compat.py, _accepts_kwarg, or _default_* monkeypatch sentinels."""
    assert not (APP_DIR / "services" / "compat.py").exists(), "app/services/compat.py must remain deleted"

    violations: list[str] = []
    for py_file in sorted(APP_DIR.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(rel))

        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "_accepts_kwarg":
                violations.append(f"{rel}:{node.lineno}: forbidden reference to _accepts_kwarg")
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.endswith(".compat"):
                violations.append(f"{rel}:{node.lineno}: forbidden import from {node.module}")

        # Module-level _default_* sentinel bindings (e.g. _default_foo = foo)
        for stmt in tree.body:
            targets: list[ast.expr] = []
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
            elif isinstance(stmt, ast.AnnAssign):
                targets = [stmt.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id.startswith("_default_"):
                    violations.append(f"{rel}:{stmt.lineno}: forbidden _default_* monkeypatch sentinel {target.id!r}")

    assert not violations, "Production compat shims detected:\n" + "\n".join(violations)


def _is_monotonic_diff(node: ast.expr) -> bool:
    """Return True if an expression is a subtraction involving time.monotonic() or perf_counter()."""
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Sub):
        return False
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute) and child.attr in {"monotonic", "perf_counter"}:
            return True
    return False


def test_no_wall_clock_elapsed_assertions_in_tests() -> None:
    """Reject flaky wall-clock `assert <*elapsed*> < ...` or `assert (time.monotonic() - ...) < ...` in tests/."""
    violations: list[str] = []
    for py_file in sorted(TESTS_DIR.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(rel))

        for node in ast.walk(tree):
            if not isinstance(node, ast.Assert) or not isinstance(node.test, ast.Compare):
                continue
            lhs = node.test.left
            has_lt = any(isinstance(op, (ast.Lt, ast.LtE)) for op in node.test.ops)
            if not has_lt:
                continue
            if isinstance(lhs, ast.Name) and "elapsed" in lhs.id.lower():
                violations.append(f"{rel}:{node.lineno}: forbidden wall-clock assertion on {lhs.id!r}")
            elif _is_monotonic_diff(lhs):
                violations.append(f"{rel}:{node.lineno}: forbidden wall-clock monotonic subtraction assertion")

    assert not violations, "Wall-clock timing assertions detected in tests/:\n" + "\n".join(violations)


MAX_APP_MODULE_LINES = 350


def test_all_app_modules_within_350_line_cap() -> None:
    """Enforce a global <= 350-line cap across every Python module under app/."""
    violations: list[str] = []
    for py_file in sorted(APP_DIR.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        line_count = len(py_file.read_text(encoding="utf-8").splitlines())
        if line_count > MAX_APP_MODULE_LINES:
            violations.append(f"{rel}: {line_count} lines (limit {MAX_APP_MODULE_LINES})")

    assert not violations, "Modules exceeding 350-line cap:\n" + "\n".join(violations)


def _extract_dunder_all(tree: ast.Module) -> list[str] | None:
    for stmt in tree.body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            targets = [stmt.target]
            value = stmt.value
        if value is None:
            continue
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            if isinstance(value, (ast.List, ast.Tuple)):
                return [elt.value for elt in value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)]
            return []
    return None


def test_package_all_exports_public_and_non_empty() -> None:
    """Ensure no __all__ exports underscore-prefixed symbols and all app/api & app/services packages declare __all__."""
    violations: list[str] = []
    for py_file in sorted(APP_DIR.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
        dunder_all = _extract_dunder_all(tree)
        if dunder_all is not None:
            private_exports = [name for name in dunder_all if name.startswith("_")]
            if private_exports:
                violations.append(f"{rel}: private symbols in __all__: {private_exports}")

        # Every subpackage under app/api/ and app/services/ (plus app/api/__init__.py) must define a non-empty __all__
        is_facade_pkg = (
            py_file.name == "__init__.py"
            and rel.parts[1] in {"api", "services"}
            and (len(rel.parts) >= 4 or rel.parts == ("app", "api", "__init__.py"))
        )
        if is_facade_pkg and not dunder_all:
            violations.append(f"{rel}: package __init__.py must define a non-empty __all__")

    assert not violations, "Package __all__ export violations:\n" + "\n".join(violations)


def _package_name_for_file(py_file: Path) -> str:
    rel = py_file.relative_to(REPO_ROOT)
    parts = list(rel.with_suffix("").parts)[:-1]
    return ".".join(parts)


def test_no_cross_package_private_imports_in_app() -> None:
    """Disallow `from app... import _...` across package boundaries in production code."""
    violations: list[str] = []
    for py_file in sorted(APP_DIR.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        caller_pkg = _package_name_for_file(py_file)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))

        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module or not node.module.startswith("app."):
                continue
            target_module = node.module
            # Same-package imports (target is inside caller_pkg or equals caller_pkg) are allowed
            if target_module == caller_pkg or target_module.startswith(f"{caller_pkg}."):
                continue
            # Also allow sibling imports within the same subpackage (e.g. caller is app.services.foo.a -> app.services.foo.b)
            private_names = [alias.name for alias in node.names if alias.name.startswith("_")]
            if private_names:
                violations.append(
                    f"{rel}:{node.lineno}: cross-package private import from {target_module}: {private_names}"
                )

    assert not violations, "Cross-package private imports detected in app/:\n" + "\n".join(violations)
