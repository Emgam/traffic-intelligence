"""Configuration loading.

Loads ``config/config.yaml``, merges the active profile over the base values and resolves
every entry of ``paths`` to an absolute path under the project root.

Profile selection order:
    1. explicit ``profile`` argument
    2. ``TRAFFIC_PROFILE`` environment variable
    3. auto-detection: ``colab`` inside Google Colab, ``ci`` when ``CI=true``, otherwise ``local``
"""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_RELATIVE_PATH = Path("config") / "config.yaml"
VALID_PROFILES = ("local", "colab", "ci")


class ConfigError(ValueError):
    """Raised when the configuration file is missing or invalid."""


def find_project_root(start: Path | None = None) -> Path:
    """Return the project root (the directory that contains ``config/config.yaml``).

    ``TRAFFIC_PROJECT_ROOT`` overrides the search. Otherwise the search walks up from
    ``start`` (default: this file's directory).
    """
    override = os.environ.get("TRAFFIC_PROJECT_ROOT")
    if override:
        root = Path(override).expanduser().resolve()
        if not (root / CONFIG_RELATIVE_PATH).is_file():
            raise ConfigError(
                f"TRAFFIC_PROJECT_ROOT={root} does not contain {CONFIG_RELATIVE_PATH}"
            )
        return root

    current = (start or Path(__file__)).resolve()
    for candidate in (current, *current.parents):
        if (candidate / CONFIG_RELATIVE_PATH).is_file():
            return candidate
    raise ConfigError(f"Could not find {CONFIG_RELATIVE_PATH} above {current}")


def detect_profile() -> str:
    """Pick a profile from the environment when none is given explicitly."""
    explicit = os.environ.get("TRAFFIC_PROFILE")
    if explicit:
        return explicit
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    if os.environ.get("CI", "").lower() == "true":
        return "ci"
    return "local"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict where ``override`` is merged recursively into ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


@dataclass(frozen=True)
class ProjectConfig:
    """Typed view over the merged configuration."""

    root: Path
    profile: str
    raw: dict[str, Any] = field(repr=False)
    paths: dict[str, Path] = field(repr=False)

    def section(self, name: str) -> dict[str, Any]:
        """Return a copy of a top-level section (empty dict if absent)."""
        return copy.deepcopy(self.raw.get(name, {}))

    def path(self, key: str) -> Path:
        """Return an absolute path declared under ``paths``."""
        try:
            return self.paths[key]
        except KeyError as exc:
            raise ConfigError(f"Unknown path key '{key}'. Known: {sorted(self.paths)}") from exc


def _resolve_paths(root: Path, declared: dict[str, Any]) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    for key, value in declared.items():
        if not isinstance(value, str) or not value:
            raise ConfigError(f"paths.{key} must be a non-empty string")
        candidate = Path(value)
        if candidate.is_absolute() or value.startswith("~"):
            raise ConfigError(f"paths.{key}='{value}' must be relative to the project root")
        absolute = (root / candidate).resolve()
        if root not in (absolute, *absolute.parents):
            raise ConfigError(f"paths.{key}='{value}' escapes the project root")
        resolved[key] = absolute
    return resolved


def load_config(profile: str | None = None, root: Path | None = None) -> ProjectConfig:
    """Load and validate the project configuration for the given (or detected) profile."""
    project_root = (root or find_project_root()).resolve()
    config_file = project_root / CONFIG_RELATIVE_PATH
    try:
        with config_file.open(encoding="utf-8") as handle:
            base = yaml.safe_load(handle) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"Missing configuration file: {config_file}") from exc

    if not isinstance(base, dict):
        raise ConfigError(f"{config_file} must contain a mapping at the top level")

    selected = profile or detect_profile()
    if selected not in VALID_PROFILES:
        raise ConfigError(f"Unknown profile '{selected}'. Valid: {VALID_PROFILES}")

    profiles = base.pop("profiles", {}) or {}
    merged = deep_merge(base, profiles.get(selected) or {})
    paths = _resolve_paths(project_root, merged.get("paths", {}))
    return ProjectConfig(root=project_root, profile=selected, raw=merged, paths=paths)
