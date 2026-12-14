"""Colab bootstrap logic that can be verified outside Colab."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

from scripts import colab_bootstrap as boot

ROOT = Path(__file__).resolve().parents[1]


def test_every_requirement_file_uses_exact_pins():
    for path in [
        ROOT / "requirements" / "colab.txt",
        ROOT / "requirements" / "dev.txt",
        ROOT / "dashboard" / "requirements.txt",
    ]:
        pins = boot.parse_pins(path)
        assert pins, path


def test_colab_pins_include_base_and_respect_pyspark_constraints():
    pins = boot.parse_pins(ROOT / "requirements" / "colab.txt")
    assert pins["pyspark"].startswith("4.2.")
    major, minor = (int(x) for x in pins["pandas"].split(".")[:2])
    assert (2, 2) <= (major, minor) < (3, 0)  # PySpark 4.2 documentation: pandas >=2.2,<3
    assert int(pins["pyarrow"].split(".")[0]) >= 18
    assert {"mlflow-skinny", "dvc", "dvc-s3"} <= pins.keys()


def test_parse_pins_rejects_ranges(tmp_path):
    req = tmp_path / "r.txt"
    req.write_text("pandas>=2.2\n")
    with pytest.raises(ValueError, match="exact"):
        boot.parse_pins(req)


def test_pin_mismatches():
    pins = {"a": "1.0", "b": "2.0", "c": "3.0"}
    installed = {"a": "1.0", "b": "2.1"}
    assert boot.pin_mismatches(pins, installed.get) == {"b": ("2.0", "2.1"), "c": ("3.0", None)}


@pytest.mark.parametrize(
    ("version", "ok"), [((3, 10), False), ((3, 11), True), ((3, 12), True), ((3, 14), True)]
)
def test_python_supported(version, ok):
    assert boot.python_supported(version) is ok


def test_redact_hides_every_secret():
    text = "push failed for user alice with token s3cr3t-token at https://x/s3cr3t-token"
    redacted = boot.redact(text, ["s3cr3t-token", None, ""])
    assert "s3cr3t-token" not in redacted
    assert redacted.count("***") == 2


def test_stale_modules_detects_version_change():
    fake = {"pandas": types.SimpleNamespace(__version__="2.2.2"), "numpy": object()}
    lookup = {"pandas": "2.3.3", "numpy": "2.3.5"}.get
    assert boot.stale_modules(("pandas", "numpy", "pyarrow"), fake, lookup) == [
        "pandas (loaded 2.2.2, installed 2.3.3)"
    ]


def test_get_secret_order():
    def colab_missing(name):
        raise LookupError("SecretNotFoundError")

    assert boot.get_secret("T", lambda n: "from-colab", env={"T": "env"}) == (
        "from-colab",
        "Colab Secrets",
    )
    assert boot.get_secret("T", colab_missing, env={"T": "env"}) == ("env", "environment")
    value, source = boot.get_secret("T", colab_missing, env={}, prompt=lambda _: " typed ")
    assert (value, source) == ("typed", "prompt")
    value, source = boot.get_secret("T", colab_missing, env={})
    assert value is None and "LookupError" in source


def test_dagshub_target_urls_and_validation():
    target = boot.DagsHubTarget("alice", "traffic-intelligence")
    target.validate()
    assert target.mlflow_uri == "https://dagshub.com/alice/traffic-intelligence.mlflow"
    assert target.dvc_endpoint == "https://dagshub.com/alice/traffic-intelligence.s3"
    assert target.api_repo == "https://dagshub.com/api/v1/repos/alice/traffic-intelligence"
    with pytest.raises(boot.BootstrapError, match="repo_owner"):
        boot.DagsHubTarget("CHANGE_ME", "traffic-intelligence").validate()
    with pytest.raises(boot.BootstrapError, match="Invalid"):
        boot.DagsHubTarget("alice", "bad/name").validate()


def test_run_redacts_secret_in_failure_message():
    secret = "tok-123456"
    with pytest.raises(boot.BootstrapError) as info:
        boot.run([sys.executable, "-c", f"import sys; sys.exit('denied for {secret}')"], [secret])
    assert secret not in str(info.value)
    assert "***" in str(info.value)


def test_configure_dvc_remote_keeps_token_out_of_tracked_config(tmp_path):
    pytest.importorskip("dvc")
    subprocess.run(
        [sys.executable, "-m", "dvc", "init", "--no-scm", "-q"], cwd=tmp_path, check=True
    )
    token = "fake-token-0123456789"
    boot.configure_dvc_remote(boot.DagsHubTarget("alice", "repo"), "dagshub", token, cwd=tmp_path)
    tracked = (tmp_path / ".dvc" / "config").read_text()
    local = (tmp_path / ".dvc" / "config.local").read_text()
    assert token not in tracked
    assert token in local
    assert "https://dagshub.com/alice/repo.s3" in local
    assert "remote = dagshub" in local


def test_repository_gitignore_covers_dvc_local_config():
    if not (ROOT / ".git").exists():
        pytest.skip("not a Git checkout")
    result = subprocess.run(
        ["git", "check-ignore", "-q", ".dvc/config.local"], cwd=ROOT, check=False
    )
    assert result.returncode == 0
