#!/usr/bin/env python3
"""Validate the dashboard data bundle before it is committed (run in CI).

The bundle in ``dashboard/data/`` is the only generated output allowed in Git. This check
enforces the approved rules:

* total size <= ``--max-total-mb`` (default 20 MiB) and each file <= ``--max-file-mb``;
* only lightweight analytical formats (.parquet, .json, .md);
* no raw dataset, archives, pickled/serialised models, Spark model folders or secret files;
* no credential-like keys inside JSON files.

Standard library only, so it runs in the lightweight dashboard environment.
Exit code 0 = bundle valid, 1 = violations found, 2 = usage error.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "dashboard" / "data"
DEFAULT_MAX_TOTAL_MB = 20.0  # keep in sync with config/config.yaml (enforced by a unit test)
DEFAULT_MAX_FILE_MB = 10.0
MIB = 1024 * 1024

ALLOWED_SUFFIXES = {".parquet", ".json", ".md"}
IGNORED_NAMES = {".gitkeep"}
FORBIDDEN_NAME_PATTERNS = (
    "*.env",
    ".env*",
    "*secret*",
    "*credential*",
    "*token*",
    "*.pem",
    "*.key",
    "*metro_interstate_traffic_volume*",  # the raw UCI file, under any extension
)
FORBIDDEN_DIR_NAMES = {"stages", "metadata", "checkpoints", ".dvc", "mlruns"}  # Spark/DVC/MLflow
SENSITIVE_JSON_KEYS = ("password", "token", "secret", "access_key", "api_key", "authorization")


def _json_sensitive_keys(payload: object, found: set[str]) -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            lowered = str(key).lower()
            if any(marker in lowered for marker in SENSITIVE_JSON_KEYS):
                found.add(str(key))
            _json_sensitive_keys(value, found)
    elif isinstance(payload, list):
        for item in payload:
            _json_sensitive_keys(item, found)


def check_bundle(
    root: Path,
    max_total_mb: float = DEFAULT_MAX_TOTAL_MB,
    max_file_mb: float = DEFAULT_MAX_FILE_MB,
) -> tuple[list[str], int]:
    """Return ``(violations, total_bytes)`` for the bundle under ``root``."""
    violations: list[str] = []
    total = 0
    if not root.exists():
        return violations, total

    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if path.name in IGNORED_NAMES:
            continue
        size = path.stat().st_size
        total += size
        lowered = path.name.lower()

        if any(part in FORBIDDEN_DIR_NAMES for part in path.relative_to(root).parts[:-1]):
            violations.append(f"{rel}: inside a forbidden folder (model/checkpoint/tracking)")
        if any(fnmatch.fnmatch(lowered, pattern) for pattern in FORBIDDEN_NAME_PATTERNS):
            violations.append(f"{rel}: forbidden file name (raw data or secret-like)")
        if path.suffix.lower() not in ALLOWED_SUFFIXES:
            violations.append(f"{rel}: extension not allowed (allowed: {sorted(ALLOWED_SUFFIXES)})")
        if size > max_file_mb * MIB:
            violations.append(
                f"{rel}: {size / MIB:.2f} MiB exceeds per-file limit {max_file_mb} MiB"
            )
        if path.suffix.lower() == ".json":
            try:
                found: set[str] = set()
                _json_sensitive_keys(json.loads(path.read_text(encoding="utf-8")), found)
                if found:
                    violations.append(f"{rel}: credential-like keys {sorted(found)}")
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                violations.append(f"{rel}: invalid JSON ({exc.__class__.__name__})")

    if total > max_total_mb * MIB:
        violations.append(f"bundle total {total / MIB:.2f} MiB exceeds limit {max_total_mb} MiB")
    return violations, total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--max-total-mb", type=float, default=DEFAULT_MAX_TOTAL_MB)
    parser.add_argument("--max-file-mb", type=float, default=DEFAULT_MAX_FILE_MB)
    args = parser.parse_args(argv)
    if args.max_total_mb <= 0 or args.max_file_mb <= 0:
        parser.error("limits must be positive")

    violations, total = check_bundle(args.root, args.max_total_mb, args.max_file_mb)
    print(f"Dashboard bundle: {args.root} | {total / MIB:.3f} MiB of {args.max_total_mb} MiB")
    if violations:
        print("FAILED:")
        for item in violations:
            print(f"  - {item}")
        return 1
    print("OK: bundle respects size and content rules.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
