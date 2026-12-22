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
