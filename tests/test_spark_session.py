"""SparkSession settings that later phases rely on."""

from __future__ import annotations

import pytest

from src.common.spark_session import JavaVersionError, parse_java_major

FMT = "yyyy-MM-dd HH:mm:ss"


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ('openjdk version "17.0.12" 2024-07-16', 17),
        ('openjdk version "21.0.4" 2024-07-16 LTS', 21),
        ('java version "1.8.0_392"', 8),
        ('openjdk version "11" 2018-09-25', 11),
        ("no version here", None),
    ],
)
def test_parse_java_major(output, expected):
    assert parse_java_major(output) == expected


def test_ensure_java_rejects_old_java(monkeypatch):
    import src.common.spark_session as module

    monkeypatch.setattr(module, "detect_java_major", lambda: 11)
    with pytest.raises(JavaVersionError, match="needs Java 17"):
        module.ensure_java()


@pytest.mark.spark
def test_session_uses_project_settings(spark):
    assert spark.version.startswith("4.2.")
    assert spark.conf.get("spark.sql.session.timeZone") == "UTC"
    assert spark.conf.get("spark.sql.shuffle.partitions") == "2"  # ci profile


@pytest.mark.spark
def test_ansi_mode_is_on_so_we_use_try_to_timestamp(spark):
    """Spark 4 enables ANSI mode: to_timestamp raises on bad input, try_to_timestamp gives null."""
    from pyspark.sql import functions as F

    assert spark.conf.get("spark.sql.ansi.enabled") == "true"
    df = spark.createDataFrame([("not a date",)], "s string")
    with pytest.raises(Exception, match="(?i)parse|datetime|timestamp"):
        df.select(F.to_timestamp("s", FMT)).collect()
    assert df.select(F.try_to_timestamp("s", F.lit(FMT)).alias("t")).first()["t"] is None


@pytest.mark.spark
def test_naive_local_times_are_not_shifted_around_dst(spark):
    """2016-03-13 02:00 does not exist in US Central time; with a UTC session it stays unchanged."""
    from pyspark.sql import functions as F

    values = ["2016-03-13 01:00:00", "2016-03-13 02:00:00", "2016-11-06 01:00:00"]
    df = spark.createDataFrame([(v,) for v in values], "s string")
    out = df.select(F.date_format(F.try_to_timestamp("s", F.lit(FMT)), FMT).alias("t")).collect()
    assert [r["t"] for r in out] == values
