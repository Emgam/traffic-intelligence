#!/usr/bin/env python3
"""Initialise a Google Colab session for this project.

Run it INSIDE the notebook kernel so the environment variables it sets reach later cells::

    %run scripts/colab_bootstrap.py                # install, verify, read-only connectivity
    %run scripts/colab_bootstrap.py --write-test   # also log 1 MLflow run + push 1 tiny DVC object

Steps
    1. Python version check (range verified in Phase 1).
    2. Install the exact pins in requirements/colab.txt (skipped when already satisfied).
    3. Detect libraries imported before the install with another version -> ask for a restart.
    4. Ensure Java 17 (apt-get on Colab) and set JAVA_HOME.
    5. Version report against the pins.
    6. Credentials: Colab Secrets -> environment variables -> interactive prompt.
    7. Configure MLflow (process environment) and the DVC remote (.dvc/config.local only).
    8. Connectivity: DagsHub API (token + repository access) and MLflow (read-only).
       ``--write-test`` additionally logs one MLflow run and pushes one tiny DVC object.
    9. Spark smoke test with a Parquet round-trip on the VM's local disk.

Security: the token is never printed, never written to a Git-tracked file, and is redacted
from every error message. The script refuses to configure DVC if ``.dvc/config.local`` would
not be ignored by Git.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import glob
import importlib
import importlib.metadata as metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))  # makes `import src...` work in later notebook cells
# The repository disables DVC telemetry in .dvc/config; this also covers temporary DVC
# projects (connectivity probe) and every dvc subprocess started from this kernel.
os.environ.setdefault("DVC_NO_ANALYTICS", "1")

COLAB_REQUIREMENTS = PROJECT_ROOT / "requirements" / "colab.txt"
SUPPORTED_PYTHON = ((3, 11), (3, 14))  # inclusive; dependency set resolved for 3.11-3.14
JAVA_MAJOR = 17
JAVA_APT_PACKAGE = "openjdk-17-jdk-headless"
JVM_GLOB = "/usr/lib/jvm/java-17-openjdk-*"
SECRET_USER = "DAGSHUB_USER"  # noqa: S105 - name of the Colab secret, not its value
SECRET_TOKEN = "DAGSHUB_TOKEN"  # noqa: S105 - name of the Colab secret, not its value
STALE_CANDIDATES = ("pandas", "numpy", "pyarrow")
DAGSHUB_HOST = "https://dagshub.com"
PLACEHOLDER_OWNER = "CHANGE_ME"
_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class BootstrapError(RuntimeError):
    """A step failed; the message is already redacted."""


@dataclass
class Check:
    name: str
    status: str  # PASS | FAIL | SKIP | WARN
    detail: str
    required: bool = True

    @property
    def failed(self) -> bool:
        return self.required and self.status == "FAIL"


# --------------------------------------------------------------------------------------
# Pure helpers (unit-tested in tests/test_bootstrap.py)
# --------------------------------------------------------------------------------------
def canonical(name: str) -> str:
    """PEP 503 normalised distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_pins(path: Path) -> dict[str, str]:
    """Read ``name==version`` pins, following ``-r`` includes. Anything else is rejected."""
    pins: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(("-r ", "--requirement ")):
            pins.update(parse_pins((path.parent / line.split(maxsplit=1)[1]).resolve()))
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*==\s*([A-Za-z0-9_.+!\-]+)", line)
        if not match:
            raise ValueError(f"{path.name}: only exact '==' pins are allowed, got '{line}'")
        pins[canonical(match.group(1))] = match.group(2)
    return pins


def installed_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def pin_mismatches(
    pins: Mapping[str, str],
    lookup: Callable[[str], str | None] = installed_version,
) -> dict[str, tuple[str, str | None]]:
    """Return ``{package: (expected, installed)}`` for every unsatisfied pin."""
    result = {}
    for name, expected in pins.items():
        found = lookup(name)
        if found != expected:
            result[name] = (expected, found)
    return result


def python_supported(version: tuple[int, int], supported=SUPPORTED_PYTHON) -> bool:
    return supported[0] <= version <= supported[1]


def redact(text: str, secrets: Iterable[str | None]) -> str:
    """Replace every non-empty secret (and its Basic-auth encodings) with ***."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text


def stale_modules(
    candidates: Iterable[str] = STALE_CANDIDATES,
    modules: Mapping[str, object] | None = None,
    lookup: Callable[[str], str | None] = installed_version,
) -> list[str]:
    """Modules already imported with a version different from the one now installed."""
    loaded_modules = sys.modules if modules is None else modules
    stale = []
    for name in candidates:
        module = loaded_modules.get(name)
        loaded = getattr(module, "__version__", None) if module is not None else None
        installed = lookup(name)
        if loaded and installed and loaded != installed:
            stale.append(f"{name} (loaded {loaded}, installed {installed})")
    return stale


def get_secret(
    name: str,
    colab_lookup: Callable[[str], str | None] | None = None,
    env: Mapping[str, str] | None = None,
    prompt: Callable[[str], str] | None = None,
) -> tuple[str | None, str]:
    """Return ``(value, source)`` trying Colab Secrets, then the environment, then a prompt."""
    notes = []
    if colab_lookup is not None:
        try:
            value = colab_lookup(name)
            if value:
                return value, "Colab Secrets"
            notes.append("empty in Colab Secrets")
        except Exception as exc:  # SecretNotFoundError / NotebookAccessError  # noqa: BLE001
            notes.append(f"Colab Secrets: {type(exc).__name__}")
    value = (os.environ if env is None else env).get(name)
    if value:
        return value, "environment"
    if prompt is not None:
        value = prompt(f"{name}: ").strip()
        if value:
            return value, "prompt"
    return None, "; ".join(notes) or "not found"


@dataclass(frozen=True)
class DagsHubTarget:
    owner: str
    repo: str

    def validate(self) -> None:
        if not self.owner or self.owner == PLACEHOLDER_OWNER:
            raise BootstrapError("Set dagshub.repo_owner in config/config.yaml (it is not secret).")
        for value in (self.owner, self.repo):
            if not _NAME_RE.match(value):
                raise BootstrapError(f"Invalid DagsHub owner/repository name: '{value}'")

    @property
    def mlflow_uri(self) -> str:
        return f"{DAGSHUB_HOST}/{self.owner}/{self.repo}.mlflow"

    @property
    def dvc_endpoint(self) -> str:
        return f"{DAGSHUB_HOST}/{self.owner}/{self.repo}.s3"

    @property
    def api_repo(self) -> str:
        return f"{DAGSHUB_HOST}/api/v1/repos/{self.owner}/{self.repo}"

    @property
    def api_user(self) -> str:
        return f"{DAGSHUB_HOST}/api/v1/user"


# --------------------------------------------------------------------------------------
# Side-effecting helpers
# --------------------------------------------------------------------------------------
def run(
    cmd: list[str],
    secrets: Iterable[str | None] = (),
    cwd: Path | str = PROJECT_ROOT,
    timeout: int = 900,
) -> subprocess.CompletedProcess:
    """Run a command without a shell; raise a redacted BootstrapError on failure."""
    secrets = list(secrets)
    try:
        result = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BootstrapError(redact(f"'{cmd[0]}' could not complete: {exc}", secrets)) from None
    if result.returncode != 0:
        output = (result.stderr or result.stdout or "")[-2000:]
        message = f"Command failed ({result.returncode}): {' '.join(cmd)}\n{output}"
        raise BootstrapError(redact(message, secrets))
    return result


def is_colab() -> bool:
    try:
        importlib.import_module("google.colab")
    except ImportError:
        return False
    return True


def colab_secret_lookup() -> Callable[[str], str | None] | None:
    if not is_colab():
        return None
    from google.colab import userdata  # type: ignore[import-not-found]

    return userdata.get


def http_get_json(url: str, user: str, token: str, timeout: int = 20) -> tuple[int, object]:
    """GET with HTTP Basic auth. Returns ``(status, parsed JSON or None)``."""
    credentials = base64.b64encode(f"{user}:{token}".encode()).decode()
    request = urllib.request.Request(  # noqa: S310 - fixed https URL built from config
        url,
        headers={
            "Authorization": f"Basic {credentials}",
            "Accept": "application/json",
            "User-Agent": "traffic-intelligence-bootstrap",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = response.read()
            return response.status, json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except urllib.error.URLError as exc:
        raise BootstrapError(f"Network error reaching {url}: {exc.reason}") from None


# --------------------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------------------
def step_python() -> Check:
    version = sys.version_info[:2]
    low, high = SUPPORTED_PYTHON
    detail = f"Python {sys.version.split()[0]} (supported {low[0]}.{low[1]}-{high[0]}.{high[1]})"
    return Check("Python version", "PASS" if python_supported(version) else "FAIL", detail)


def step_install(skip: bool) -> Check:
    pins = parse_pins(COLAB_REQUIREMENTS)
    missing = pin_mismatches(pins)
    if not missing:
        return Check("Pinned packages", "PASS", f"all {len(pins)} pins already satisfied")
    if skip:
        listing = ", ".join(f"{k}=={v[0]}" for k, v in missing.items())
        return Check("Pinned packages", "FAIL", f"--skip-install given; unsatisfied: {listing}")
    print(f"Installing {len(missing)} package(s) from requirements/colab.txt (a few minutes)...")
    result = run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
        + ["-r", str(COLAB_REQUIREMENTS)],
        timeout=1800,
    )
    importlib.invalidate_caches()
    if "dependency resolver" in (result.stderr or ""):
        print(
            "Note: pip reported conflicts with packages preinstalled by Colab. They do not affect "
            "this project; the version report below shows what is actually installed."
        )
    still = pin_mismatches(pins)
    if still:
        listing = ", ".join(f"{k}: want {v[0]}, have {v[1]}" for k, v in still.items())
        return Check("Pinned packages", "FAIL", listing)
    return Check("Pinned packages", "PASS", f"installed {len(missing)}; all {len(pins)} satisfied")


def step_stale_imports() -> Check:
    stale = stale_modules()
    if stale:
        return Check(
            "Restart needed",
            "FAIL",
            "Already-imported libraries changed version: "
            + ", ".join(stale)
            + ". Use Runtime > Restart session, then run the notebook cells again.",
        )
    return Check("Restart needed", "PASS", "no stale imports")


def find_jdk17() -> Path | None:
    for candidate in sorted(glob.glob(JVM_GLOB)):
        if (Path(candidate) / "bin" / "java").is_file():
            return Path(candidate)
    return None


def step_java(allow_install: bool) -> Check:
    from src.common.spark_session import detect_java_major

    home = find_jdk17()
    if home is None and allow_install:
        can_install = shutil.which("apt-get") and hasattr(os, "geteuid") and os.geteuid() == 0
        if can_install:
            print("Installing OpenJDK 17 with apt-get (about a minute)...")
            run(["apt-get", "update", "-qq"], timeout=600)
            run(["apt-get", "install", "-y", "-qq", JAVA_APT_PACKAGE], timeout=900)
            home = find_jdk17()
    if home is not None:
        os.environ["JAVA_HOME"] = str(home)
        os.environ["PATH"] = f"{home / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    major = detect_java_major()
    if major == JAVA_MAJOR:
        return Check("Java", "PASS", f"Java {major} (JAVA_HOME={os.environ.get('JAVA_HOME')})")
    if major and major >= JAVA_MAJOR:
        return Check("Java", "WARN", f"Java {major} works with Spark 4.2, but 17 is the pinned JDK")
    return Check("Java", "FAIL", f"Java {JAVA_MAJOR} not available (found: {major})")


def version_report(pins: Mapping[str, str]) -> list[tuple[str, str, str, str]]:
    rows = [("python", "3.11-3.14", sys.version.split()[0], "")]
    for name, expected in pins.items():
        found = installed_version(name) or "missing"
        rows.append((name, expected, found, "OK" if found == expected else "MISMATCH"))
    return rows


def print_table(rows: list[tuple[str, ...]], headers: tuple[str, ...]) -> None:
    widths = [max(len(str(r[i])) for r in [headers, *rows]) for i in range(len(headers))]
    for row in [headers, tuple("-" * w for w in widths), *rows]:
        cells = (str(cell).ljust(width) for cell, width in zip(row, widths, strict=True))
        print("  " + "  ".join(cells))


def ensure_local_config_ignored() -> None:
    """Fail closed: never write credentials unless Git ignores .dvc/config.local."""
    if shutil.which("git") is None or not (PROJECT_ROOT / ".git").exists():
        return  # not a Git checkout (e.g. a downloaded archive): nothing can be committed
    result = subprocess.run(
        ["git", "check-ignore", "-q", ".dvc/config.local"], cwd=PROJECT_ROOT, check=False
    )
    if result.returncode != 0:
        raise BootstrapError(".dvc/config.local is not ignored by Git; refusing to store a token.")


def configure_dvc_remote(
    target: DagsHubTarget, remote: str, token: str, cwd: Path = PROJECT_ROOT
) -> None:
    """Configure DagsHub storage as the default DVC remote in .dvc/config.local (untracked)."""
    if cwd == PROJECT_ROOT:
        ensure_local_config_ignored()
    dvc = [sys.executable, "-m", "dvc"]
    run([*dvc, "remote", "add", "--local", "--force", "--default", remote, "s3://dvc"], cwd=cwd)
    run([*dvc, "remote", "modify", "--local", remote, "endpointurl", target.dvc_endpoint], cwd=cwd)
    for key in ("access_key_id", "secret_access_key"):
        run([*dvc, "remote", "modify", "--local", remote, key, token], secrets=[token], cwd=cwd)


def configure_mlflow(target: DagsHubTarget, user: str, token: str) -> None:
    os.environ["MLFLOW_TRACKING_URI"] = target.mlflow_uri
    os.environ["MLFLOW_TRACKING_USERNAME"] = user
    os.environ["MLFLOW_TRACKING_PASSWORD"] = token


def check_dagshub_api(target: DagsHubTarget, user: str, token: str) -> list[Check]:
    checks = []
    status, body = http_get_json(target.api_user, user, token)
    if status == 200:
        login = body.get("login") if isinstance(body, dict) else None
        checks.append(Check("DagsHub token", "PASS", f"authenticated as {login or user}"))
    else:
        hint = "token rejected" if status in (401, 403) else f"HTTP {status}"
        checks.append(Check("DagsHub token", "FAIL", hint))
        return checks
    status, body = http_get_json(target.api_repo, user, token)
    if status == 200:
        private = body.get("private") if isinstance(body, dict) else None
        visibility = {True: "private", False: "public"}.get(private, "visibility unknown")
        checks.append(
            Check("DagsHub repository", "PASS", f"{target.owner}/{target.repo} ({visibility})")
        )
    else:
        checks.append(
            Check("DagsHub repository", "FAIL", f"HTTP {status}: check owner/name or access")
        )
    return checks


def check_mlflow_read(target: DagsHubTarget, token: str) -> Check:
    try:
        from mlflow import MlflowClient

        MlflowClient(tracking_uri=target.mlflow_uri).search_experiments(max_results=1)
    except Exception as exc:  # noqa: BLE001
        return Check("MLflow (read)", "FAIL", redact(f"{type(exc).__name__}: {exc}", [token])[:300])
    return Check("MLflow (read)", "PASS", target.mlflow_uri)


def mlflow_write_test(cfg, target: DagsHubTarget, token: str, report: dict) -> Check:
    try:
        import mlflow

        mlflow.set_tracking_uri(target.mlflow_uri)
        mlflow.set_experiment(
            f"{cfg.section('mlflow').get('experiment_prefix', 'traffic')}-connectivity"
        )
        with mlflow.start_run(run_name="bootstrap-write-test") as active:
            mlflow.log_param("purpose", "phase1-connectivity")
            mlflow.log_metric("connectivity_ok", 1.0)
            mlflow.log_dict(report, "environment/versions.json")
    except Exception as exc:  # noqa: BLE001
        return Check(
            "MLflow (write)", "FAIL", redact(f"{type(exc).__name__}: {exc}", [token])[:300]
        )
    return Check("MLflow (write)", "PASS", f"run {active.info.run_id} (uses 1 tracked run)")


def dvc_write_test(target: DagsHubTarget, token: str) -> Check:
    """Push one fixed-content probe file from a throw-away DVC project (repo untouched)."""
    dvc = [sys.executable, "-m", "dvc"]
    try:
        with tempfile.TemporaryDirectory(prefix="dvc-probe-") as tmp:
            run([*dvc, "init", "--no-scm", "-q"], cwd=tmp)
            configure_dvc_remote(target, "probe", token, cwd=Path(tmp))
            Path(tmp, "connectivity_probe.txt").write_text("traffic-intelligence DVC probe\n")
            run([*dvc, "add", "-q", "connectivity_probe.txt"], cwd=tmp)
            run([*dvc, "push", "-q"], secrets=[token], cwd=tmp, timeout=300)
    except BootstrapError as exc:
        return Check("DVC push (write)", "FAIL", str(exc)[:300])
    return Check("DVC push (write)", "PASS", "probe object pushed (same content every time)")


def spark_smoke_test(cfg) -> Check:
    from src.common.spark_session import build_spark

    spark = build_spark(cfg, app_name="bootstrap-smoke")
    try:
        with tempfile.TemporaryDirectory(prefix="spark-smoke-") as tmp:
            path = str(Path(tmp) / "hours.parquet")
            spark.range(0, 48).selectExpr("id", "id % 24 AS hour").write.parquet(path)
            frame = spark.read.parquet(path)
            ok = frame.count() == 48 and frame.where("hour = 5").count() == 2
            version = spark.version
    finally:
        spark.stop()
    detail = f"Spark {version}: Parquet write/read on local disk"
    return Check("Spark smoke test", "PASS" if ok else "FAIL", detail)


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialise a Colab session for the project.")
    parser.add_argument("--skip-install", action="store_true", help="never run pip")
    parser.add_argument("--no-java-install", action="store_true", help="never run apt-get")
    parser.add_argument("--no-connectivity", action="store_true", help="skip DagsHub/MLflow/DVC")
    parser.add_argument(
        "--write-test", action="store_true", help="log 1 MLflow run, push 1 DVC probe"
    )
    parser.add_argument("--no-prompt", action="store_true", help="never prompt for credentials")
    parser.add_argument("--skip-spark", action="store_true", help="skip the Spark smoke test")
    return parser.parse_args(argv)


def summarise(checks: list[Check]) -> int:
    print("\nSummary")
    print_table([(c.status, c.name, c.detail) for c in checks], ("STATUS", "CHECK", "DETAIL"))
    failed = [c for c in checks if c.failed]
    print("\nResult:", "FAILED - fix the items above and re-run." if failed else "READY.")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:  # noqa: C901 - linear sequence of steps
    args = parse_args(argv)
    in_colab = is_colab()
    if in_colab:
        os.environ.setdefault("TRAFFIC_PROFILE", "colab")
    print(f"Project root: {PROJECT_ROOT} | Colab: {in_colab}")
    checks: list[Check] = [step_python()]
    if checks[-1].failed:
        return summarise(checks)

    try:
        checks.append(step_install(args.skip_install))
    except BootstrapError as exc:
        checks.append(Check("Pinned packages", "FAIL", str(exc)[:500]))
    checks.append(step_stale_imports())
    if any(c.failed for c in checks):
        return summarise(checks)

    try:
        checks.append(step_java(allow_install=in_colab and not args.no_java_install))
    except BootstrapError as exc:
        checks.append(Check("Java", "FAIL", str(exc)[:500]))

    pins = parse_pins(COLAB_REQUIREMENTS)
    rows = version_report(pins)
    print("\nVersions")
    print_table(rows, ("PACKAGE", "PINNED", "INSTALLED", "STATUS"))

    from src.common.config import load_config
    from src.common.logging_setup import setup_logging

    cfg = load_config()
    setup_logging(cfg.section("logging").get("level", "INFO"))

    if args.no_connectivity:
        checks.append(Check("DagsHub connectivity", "SKIP", "--no-connectivity", required=False))
    else:
        dags = cfg.section("dagshub")
        target = DagsHubTarget(dags.get("repo_owner", ""), dags.get("repo_name", ""))
        prompt_allowed = not args.no_prompt and (in_colab or sys.stdin.isatty())
        user, user_src = get_secret(
            SECRET_USER, colab_secret_lookup(), prompt=input if prompt_allowed else None
        )
        token, token_src = get_secret(
            SECRET_TOKEN, colab_secret_lookup(), prompt=getpass.getpass if prompt_allowed else None
        )
        try:
            target.validate()
            if not user or not token:
                raise BootstrapError(
                    f"Missing credentials ({SECRET_USER}: {user_src}; "
                    f"{SECRET_TOKEN}: {token_src}). "
                    "Add both in Colab Secrets and enable notebook access."
                )
            checks.append(
                Check("Credentials", "PASS", f"user from {user_src}, token from {token_src}")
            )
            configure_mlflow(target, user, token)
            configure_dvc_remote(
                target, cfg.section("dagshub").get("dvc_remote_name", "dagshub"), token
            )
            checks.append(
                Check("DVC remote", "PASS", f"{target.dvc_endpoint} (in .dvc/config.local)")
            )
            checks.extend(check_dagshub_api(target, user, token))
            checks.append(check_mlflow_read(target, token))
            if args.write_test:
                report = {r[0]: r[2] for r in rows}
                checks.append(mlflow_write_test(cfg, target, token, report))
                checks.append(dvc_write_test(target, token))
        except BootstrapError as exc:
            checks.append(Check("DagsHub setup", "FAIL", redact(str(exc), [token])[:500]))

    if args.skip_spark:
        checks.append(Check("Spark smoke test", "SKIP", "--skip-spark", required=False))
    elif any(c.name == "Java" and c.status in ("PASS", "WARN") for c in checks):
        try:
            checks.append(spark_smoke_test(cfg))
        except Exception as exc:  # noqa: BLE001
            checks.append(Check("Spark smoke test", "FAIL", f"{type(exc).__name__}: {exc}"[:500]))
    return summarise(checks)


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
