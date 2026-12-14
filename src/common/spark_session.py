"""SparkSession factory shared by Colab notebooks, pipelines and tests.

Every job builds its session here so that time zone, partitioning and memory settings
come from ``config/config.yaml`` instead of being repeated (and drifting) across files.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.common.config import ProjectConfig, load_config
from src.common.logging_setup import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from pyspark.sql import SparkSession

LOGGER = get_logger(__name__)
MIN_JAVA_MAJOR = 17  # PySpark 4.x requirement


class JavaVersionError(RuntimeError):
    """Raised when no suitable Java runtime is available."""


def parse_java_major(version_output: str) -> int | None:
    """Extract the Java major version from ``java -version`` output.

    Handles both modern (``"17.0.12"``) and legacy (``"1.8.0_392"``) version strings.
    """
    match = re.search(r'version "(\d+)(?:\.(\d+))?', version_output)
    if not match:
        return None
    major = int(match.group(1))
    if major == 1 and match.group(2):  # legacy scheme: 1.8 -> 8
        return int(match.group(2))
    return major


def java_executable() -> str | None:
    """Return the java binary Spark will use (JAVA_HOME first, then PATH)."""
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        candidate = Path(java_home) / "bin" / "java"
        if candidate.is_file():
            return str(candidate)
    return shutil.which("java")


def detect_java_major() -> int | None:
    """Return the major version of the Java runtime Spark would launch, or None."""
    binary = java_executable()
    if binary is None:
        return None
    result = subprocess.run(  # noqa: S603 - fixed argument list, no shell
        [binary, "-version"], capture_output=True, text=True, check=False
    )
    return parse_java_major(result.stderr + result.stdout)


def ensure_java(min_major: int = MIN_JAVA_MAJOR) -> int:
    """Fail fast with a readable message instead of an obscure JVM error."""
    major = detect_java_major()
    if major is None:
        raise JavaVersionError(
            "No Java runtime found. PySpark 4.x needs Java 17+. "
            "In Colab run scripts/colab_bootstrap.py; elsewhere install a JDK and set JAVA_HOME."
        )
    if major < min_major:
        raise JavaVersionError(
            f"Java {major} found but PySpark 4.x needs Java {min_major}+. "
            "Point JAVA_HOME to a JDK 17."
        )
    return major


def build_spark(
    config: ProjectConfig | None = None,
    app_name: str | None = None,
    extra_conf: dict[str, Any] | None = None,
) -> SparkSession:
    """Create (or return the active) SparkSession configured from the project config."""
    from pyspark.sql import SparkSession  # imported lazily so config-only code needs no Spark

    cfg = config or load_config()
    spark_cfg = cfg.section("spark")
    ensure_java()
    # Python workers must run the same interpreter as the driver. Without this, Spark starts
    # whatever "python3" is first on PATH, which fails with PYTHON_VERSION_MISMATCH inside
    # virtual environments (found while validating Phase 1).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

    builder = SparkSession.builder.appName(app_name or spark_cfg.get("app_name", "traffic"))
    builder = builder.master(spark_cfg.get("master", "local[*]"))
    settings = {**spark_cfg.get("conf", {}), **(extra_conf or {})}
    for key, value in settings.items():
        builder = builder.config(key, str(value))

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    LOGGER.info(
        "Spark %s started (profile=%s, master=%s, tz=%s)",
        spark.version,
        cfg.profile,
        spark.sparkContext.master,
        spark.conf.get("spark.sql.session.timeZone"),
    )
    return spark
