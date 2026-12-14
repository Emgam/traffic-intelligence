"""The dashboard must stay deployable on Streamlit Community Cloud without Spark or Java.

Static check (standard library ``ast``), so it runs in every CI job.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "dashboard"
FORBIDDEN_TOP_LEVEL = {"pyspark", "py4j", "src", "mlflow", "dvc", "scripts"}
FORBIDDEN_REQUIREMENTS = ("pyspark", "py4j", "mlflow", "dvc")


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_dashboard_code_never_imports_pipeline_packages():
    offenders = {
        str(path.relative_to(ROOT)): sorted(_imported_roots(path) & FORBIDDEN_TOP_LEVEL)
        for path in DASHBOARD.rglob("*.py")
    }
    offenders = {k: v for k, v in offenders.items() if v}
    assert offenders == {}


def test_dashboard_requirements_exclude_spark_stack():
    lines = (DASHBOARD / "requirements.txt").read_text(encoding="utf-8").lower().splitlines()
    packages = [line.split("==")[0].strip() for line in lines if line and not line.startswith("#")]
    assert not [p for p in packages if p.startswith(FORBIDDEN_REQUIREMENTS)]
    assert "streamlit" in packages
