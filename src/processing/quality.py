"""Timestamp data-quality checks (PySpark).

These functions only *measure* problems; they never drop or modify observations.
Phase 2 uses them to profile the real dataset; Phase 3 decides how to clean it.

Design notes
------------
* Timestamps are parsed with ``try_to_timestamp``. Spark 4 enables ANSI mode by default,
  where ``to_timestamp`` raises on a malformed value; ``try_to_timestamp`` returns null so
  bad values can be *counted* instead of crashing the job or disappearing.
* All hour arithmetic happens inside Spark (``date_trunc``, ``sequence``, ``unix_timestamp``).
  Collecting timestamps into Python would convert them with the driver's local time zone
  and could shift values around daylight-saving transitions.
* Gap detection uses a window ordered over the whole (small) series without partitioning.
  Spark warns that this moves all rows to one partition; for ~50k hourly rows that is
  cheap and keeps the logic simple. Revisit if the data grows by orders of magnitude.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from pyspark.sql import Window
from pyspark.sql import functions as F

if TYPE_CHECKING:  # pragma: no cover
    from pyspark.sql import DataFrame

_HOUR_SECONDS = 3600
_DISPLAY_FORMAT = "yyyy-MM-dd HH:mm:ss"


def parse_timestamp(df: DataFrame, source_col: str, target_col: str, fmt: str) -> DataFrame:
    """Add ``target_col`` parsed from the string ``source_col``; malformed values become null."""
    return df.withColumn(target_col, F.try_to_timestamp(F.col(source_col), F.lit(fmt)))


def _observed_hours(df: DataFrame, ts_col: str) -> DataFrame:
    """Distinct non-null timestamps truncated to the hour, in a column named ``hour``."""
    return (
        df.where(F.col(ts_col).isNotNull())
        .select(F.date_trunc("hour", F.col(ts_col)).alias("hour"))
        .distinct()
    )


def duplicate_timestamps(df: DataFrame, ts_col: str) -> DataFrame:
    """Return ``[ts_col, n_rows]`` for every non-null timestamp that occurs more than once."""
    return (
        df.where(F.col(ts_col).isNotNull())
        .groupBy(ts_col)
        .agg(F.count(F.lit(1)).alias("n_rows"))
        .where(F.col("n_rows") > 1)
        .orderBy(ts_col)
    )


def non_hourly_timestamps(df: DataFrame, ts_col: str) -> DataFrame:
    """Return rows whose timestamp is not exactly on the hour (minutes or seconds != 0)."""
    return df.where(F.col(ts_col).isNotNull() & ((F.minute(ts_col) != 0) | (F.second(ts_col) != 0)))


def missing_hours(df: DataFrame, ts_col: str) -> DataFrame:
    """Return ``[missing_hour]``: every hour between the first and last observation with no row."""
    observed = _observed_hours(df, ts_col)
    bounds = observed.agg(F.min("hour").alias("start"), F.max("hour").alias("end"))
    expected = bounds.select(
        F.explode(F.sequence(F.col("start"), F.col("end"), F.expr("INTERVAL 1 HOUR"))).alias("hour")
    )
    return (
        expected.join(observed, on="hour", how="left_anti")
        .withColumnRenamed("hour", "missing_hour")
        .orderBy("missing_hour")
    )


def gap_segments(df: DataFrame, ts_col: str) -> DataFrame:
    """Return one row per run of consecutive missing hours.

    Columns: ``gap_start`` and ``gap_end`` (first and last missing hour, inclusive) and
    ``missing_hours`` (length of the run).
    """
    observed = _observed_hours(df, ts_col).withColumn("epoch", F.unix_timestamp("hour"))
    ordered = Window.orderBy("epoch")
    with_prev = observed.withColumn("prev_epoch", F.lag("epoch").over(ordered))
    gaps = with_prev.where(F.col("prev_epoch").isNotNull()).withColumn(
        "missing_hours",
        ((F.col("epoch") - F.col("prev_epoch")) / _HOUR_SECONDS - 1).cast("long"),
    )
    return (
        gaps.where(F.col("missing_hours") >= 1)
        .select(
            F.timestamp_seconds(F.col("prev_epoch") + _HOUR_SECONDS).alias("gap_start"),
            F.timestamp_seconds(F.col("epoch") - _HOUR_SECONDS).alias("gap_end"),
            "missing_hours",
        )
        .orderBy("gap_start")
    )


@dataclass(frozen=True)
class CoverageSummary:
    """Headline timestamp-quality figures for a dataset."""

    n_rows: int
    n_null_timestamps: int
    n_distinct_timestamps: int
    n_duplicate_rows: int
    n_timestamps_with_duplicates: int
    n_non_hourly: int
    first_timestamp: str | None
    last_timestamp: str | None
    expected_hours: int
    n_missing_hours: int
    n_gaps: int
    longest_gap_hours: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def coverage_summary(df: DataFrame, ts_col: str) -> CoverageSummary:
    """Compute the timestamp coverage summary. Nothing is filtered out of ``df``."""
    totals = df.agg(
        F.count(F.lit(1)).alias("n_rows"),
        F.sum(F.col(ts_col).isNull().cast("long")).alias("n_null"),
        F.countDistinct(ts_col).alias("n_distinct"),
        F.date_format(F.min(ts_col), _DISPLAY_FORMAT).alias("first"),
        F.date_format(F.max(ts_col), _DISPLAY_FORMAT).alias("last"),
        F.min(F.unix_timestamp(F.date_trunc("hour", F.col(ts_col)))).alias("first_epoch"),
        F.max(F.unix_timestamp(F.date_trunc("hour", F.col(ts_col)))).alias("last_epoch"),
    ).first()

    n_rows = int(totals["n_rows"])
    n_null = int(totals["n_null"] or 0)
    n_distinct = int(totals["n_distinct"])
    expected = 0
    if totals["first_epoch"] is not None:
        expected = int((totals["last_epoch"] - totals["first_epoch"]) // _HOUR_SECONDS) + 1

    gaps = (
        gap_segments(df, ts_col)
        .agg(F.count(F.lit(1)).alias("n_gaps"), F.max("missing_hours").alias("longest"))
        .first()
    )

    return CoverageSummary(
        n_rows=n_rows,
        n_null_timestamps=n_null,
        n_distinct_timestamps=n_distinct,
        n_duplicate_rows=n_rows - n_null - n_distinct,
        n_timestamps_with_duplicates=duplicate_timestamps(df, ts_col).count(),
        n_non_hourly=non_hourly_timestamps(df, ts_col).count(),
        first_timestamp=totals["first"],
        last_timestamp=totals["last"],
        expected_hours=expected,
        n_missing_hours=missing_hours(df, ts_col).count(),
        n_gaps=int(gaps["n_gaps"]),
        longest_gap_hours=int(gaps["longest"] or 0),
    )
