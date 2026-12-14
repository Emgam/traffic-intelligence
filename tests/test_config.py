"""Configuration loading, profile merging and path safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common.config import ConfigError, deep_merge, detect_profile, load_config


def _write_config(root: Path, text: str) -> Path:
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config" / "config.yaml").write_text(text, encoding="utf-8")
    return root


def test_real_config_loads_for_every_profile():
    for profile in ("local", "colab", "ci"):
        cfg = load_config(profile)
        assert cfg.profile == profile
        assert cfg.path("raw_dir") == cfg.root / "data" / "raw"
        assert all(p.is_absolute() for p in cfg.paths.values())


def test_profiles_override_only_what_they_declare():
    base = load_config("local").section("spark")
    ci = load_config("ci").section("spark")
    assert ci["master"] == "local[2]"
    assert ci["conf"]["spark.sql.shuffle.partitions"] == "2"
    # Settings not overridden by the ci profile are inherited from the base section.
    assert ci["conf"]["spark.sql.session.timeZone"] == base["conf"]["spark.sql.session.timeZone"]


def test_confirmed_methodology_decisions_are_recorded():
    cfg = load_config("local")
    assert cfg.section("forecasting") == {"horizon_hours": 1, "weather_policy": "last_observed"}


def test_bundle_limit_matches_ci_check_script():
    from scripts.check_dashboard_bundle import DEFAULT_MAX_FILE_MB, DEFAULT_MAX_TOTAL_MB

    limits = load_config("local").section("dashboard_bundle")
    assert limits["max_total_mb"] == DEFAULT_MAX_TOTAL_MB == 20
    assert limits["max_file_mb"] == DEFAULT_MAX_FILE_MB


def test_config_contains_no_credentials():
    text = (load_config("local").root / "config" / "config.yaml").read_text(encoding="utf-8")
    lowered = text.lower()
    for marker in ("password:", "token:", "secret:", "access_key"):
        assert marker not in lowered


@pytest.mark.parametrize("bad_path", ["/absolute/data", "~/data", "../outside"])
def test_paths_must_stay_inside_project(tmp_path, bad_path):
    root = _write_config(tmp_path, f"paths:\n  raw_dir: {bad_path}\n")
    with pytest.raises(ConfigError):
        load_config("local", root=root)


def test_unknown_profile_is_rejected(tmp_path):
    root = _write_config(tmp_path, "paths: {}\n")
    with pytest.raises(ConfigError, match="Unknown profile"):
        load_config("production", root=root)


def test_profile_detection(monkeypatch):
    monkeypatch.delenv("TRAFFIC_PROFILE", raising=False)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.setenv("CI", "true")
    assert detect_profile() == "ci"
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab_20261201")
    assert detect_profile() == "colab"
    monkeypatch.setenv("TRAFFIC_PROFILE", "local")
    assert detect_profile() == "local"


def test_deep_merge_does_not_mutate_inputs():
    base = {"a": {"b": 1, "c": 2}}
    merged = deep_merge(base, {"a": {"c": 3}})
    assert merged == {"a": {"b": 1, "c": 3}}
    assert base == {"a": {"b": 1, "c": 2}}
