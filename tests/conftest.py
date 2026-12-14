"""Shared pytest fixtures.

pyspark is imported lazily inside the fixtures so that the dashboard CI job, which has no
Spark installed, can still collect and run the non-Spark tests.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("TRAFFIC_PROFILE", "ci")
os.environ.setdefault("DVC_NO_ANALYTICS", "1")  # no telemetry from DVC calls made by tests


@pytest.fixture(scope="session")
def project_config():
    from src.common.config import load_config

    return load_config("ci")


@pytest.fixture(scope="session")
def spark(project_config):
    pytest.importorskip("pyspark")
    from src.common.spark_session import build_spark

    session = build_spark(project_config, app_name="traffic-tests")
    yield session
    session.stop()


@pytest.fixture()
def raw_df(spark):
    """Factory: build a raw-schema DataFrame and parse ``date_time`` into ``ts``."""
    from src.common.schemas import raw_traffic_schema
    from src.processing.quality import parse_timestamp

    def _make(rows):
        df = spark.createDataFrame(rows, schema=raw_traffic_schema())
        return parse_timestamp(df, "date_time", "ts", "yyyy-MM-dd HH:mm:ss")

    return _make
