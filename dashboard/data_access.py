"""Read-only access to the pre-computed dashboard bundle (``dashboard/data``).

The dashboard never runs Spark. Everything it shows is produced in Colab, exported into
``dashboard/data`` and validated by ``scripts/check_dashboard_bundle.py`` in CI.
This module must only import the standard library, pandas or pyarrow.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_NAME = "manifest.json"
REQUIRED_MANIFEST_KEYS = ("generated_at", "source_commit", "files")


class BundleError(ValueError):
    """Raised when the bundle manifest exists but is invalid."""


def load_manifest(data_dir: Path = DATA_DIR) -> dict[str, Any] | None:
    """Return the bundle manifest, or None when no bundle has been exported yet."""
    manifest_path = data_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleError(f"{manifest_path} is not valid JSON") from exc
    missing = [key for key in REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise BundleError(f"{manifest_path} is missing keys: {missing}")
    return manifest
