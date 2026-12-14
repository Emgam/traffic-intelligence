"""Runs the Streamlit app headlessly. Executed in the dashboard CI job (no Spark installed)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
sys.path.insert(0, str(APP.parent))
from data_access import BundleError, load_manifest  # noqa: E402


def test_app_renders_without_bundle_and_shows_simulation_notice():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("not live traffic" in info.value for info in at.info)


def test_dashboard_environment_has_no_spark():
    assert importlib.util.find_spec("pyspark") is None


def test_load_manifest(tmp_path):
    assert load_manifest(tmp_path) is None
    (tmp_path / "manifest.json").write_text(
        json.dumps({"generated_at": "2026-12-14", "source_commit": "abc", "files": []})
    )
    assert load_manifest(tmp_path)["source_commit"] == "abc"
    (tmp_path / "manifest.json").write_text(json.dumps({"files": []}))
    with pytest.raises(BundleError, match="missing keys"):
        load_manifest(tmp_path)
