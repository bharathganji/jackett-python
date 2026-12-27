#!/usr/bin/env python3
"""Enforce a per-module minimum line coverage floor from pytest coverage.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Tiny package entry shims (e.g. app/__init__.py) are excluded when they have <= MIN_STATEMENTS.
DEFAULT_MIN_STATEMENTS = 10


def check_module_coverage(
    coverage_json: Path,
    *,
    min_coverage: float = 85.0,
    min_statements: int = DEFAULT_MIN_STATEMENTS,
) -> list[str]:
    if not coverage_json.exists():
        raise FileNotFoundError(f"Coverage report not found: {coverage_json}")

    data = json.loads(coverage_json.read_text(encoding="utf-8"))
    failures: list[str] = []
    for file_path, info in sorted(data.get("files", {}).items()):
        normalized = file_path.replace("\\", "/")
        if not normalized.startswith("app/"):
            continue
        summary = info.get("summary", {})
        num_statements = int(summary.get("num_statements", 0))
        if num_statements <= min_statements and normalized.endswith("__init__.py"):
            continue
        if num_statements == 0:
            continue
        pct = float(summary.get("percent_covered", 0.0))
        if pct < min_coverage:
            missing = int(summary.get("missing_lines", 0))
            failures.append(f"{normalized}: {pct:.1f}% ({num_statements} stmts, {missing} miss) < {min_coverage:.1f}%")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify per-module line coverage floor from coverage.json")
    parser.add_argument(
        "--coverage-file",
        type=Path,
        default=Path("coverage.json"),
        help="Path to pytest-cov JSON report (default: coverage.json)",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=85.0,
        help="Minimum required line coverage percentage per module (default: 85.0)",
    )
    args = parser.parse_args(argv)

    failures = check_module_coverage(args.coverage_file, min_coverage=args.min_coverage)
    if failures:
        print(
            f"Per-module coverage check failed (floor={args.min_coverage:.1f}%):",
            file=sys.stderr,
        )
        for item in failures:
            print(f"  {item}", file=sys.stderr)
        return 1

    print(f"Per-module coverage check passed: all app/ modules >= {args.min_coverage:.1f}%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
