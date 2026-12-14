"""Dashboard bundle rules (standard library only; runs in both CI jobs)."""

from __future__ import annotations

import json

from scripts.check_dashboard_bundle import MIB, check_bundle, main


def _write(path, data: bytes | str = b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


def test_valid_bundle_passes(tmp_path):
    _write(tmp_path / "manifest.json", json.dumps({"generated_at": "x", "files": []}))
    _write(tmp_path / "metrics" / "forecast.json", json.dumps({"mae": 1.0}))
    _write(tmp_path / "hourly.parquet", b"PAR1")
    _write(tmp_path / ".gitkeep", b"")
    violations, total = check_bundle(tmp_path)
    assert violations == []
    assert total > 0


def test_missing_folder_is_valid(tmp_path):
    assert check_bundle(tmp_path / "absent") == ([], 0)


def test_total_size_limit(tmp_path):
    _write(tmp_path / "a.parquet", b"0" * int(0.6 * MIB))
    _write(tmp_path / "b.parquet", b"0" * int(0.6 * MIB))
    violations, _ = check_bundle(tmp_path, max_total_mb=1, max_file_mb=1)
    assert any("bundle total" in v for v in violations)


def test_per_file_size_limit(tmp_path):
    _write(tmp_path / "big.parquet", b"0" * int(1.5 * MIB))
    violations, _ = check_bundle(tmp_path, max_total_mb=20, max_file_mb=1)
    assert any("per-file limit" in v for v in violations)


def test_raw_dataset_and_secrets_are_rejected(tmp_path):
    _write(tmp_path / "Metro_Interstate_Traffic_Volume.csv.gz")
    _write(tmp_path / ".env")
    _write(tmp_path / "dagshub_token.json", "{}")
    violations, _ = check_bundle(tmp_path)
    joined = "\n".join(violations)
    assert "Metro_Interstate_Traffic_Volume.csv.gz" in joined
    assert ".env" in joined
    assert "dagshub_token.json" in joined


def test_model_folders_and_binaries_are_rejected(tmp_path):
    _write(tmp_path / "forecast_model" / "metadata" / "part-00000")
    _write(tmp_path / "forecast_model" / "stages" / "0_gbt" / "data.parquet", b"PAR1")
    _write(tmp_path / "model.pkl")
    violations, _ = check_bundle(tmp_path)
    assert sum("forbidden folder" in v for v in violations) == 2
    assert any("model.pkl" in v for v in violations)


def test_credential_keys_inside_json_are_rejected(tmp_path):
    _write(tmp_path / "status.json", json.dumps({"run": {"MLFLOW_TRACKING_PASSWORD": "x"}}))
    violations, _ = check_bundle(tmp_path)
    assert any("credential-like keys" in v for v in violations)


def test_cli_exit_codes(tmp_path, capsys):
    _write(tmp_path / "ok.json", "{}")
    assert main(["--root", str(tmp_path)]) == 0
    _write(tmp_path / "raw.csv", "a,b")
    assert main(["--root", str(tmp_path)]) == 1
    assert "FAILED" in capsys.readouterr().out
