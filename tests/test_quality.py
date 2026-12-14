"""Timestamp quality checks on synthetic data: duplicates, missing hours, malformed values."""

from __future__ import annotations

import pytest

from src.processing.quality import (
    coverage_summary,
    duplicate_timestamps,
    gap_segments,
    missing_hours,
    non_hourly_timestamps,
)
from tests.synthetic import hourly_rows, raw_row

pytestmark = pytest.mark.spark
FMT = "yyyy-MM-dd HH:mm:ss"


def _fmt(df, *cols):
    """Format timestamp columns inside Spark (avoids driver time-zone conversion)."""
    from pyspark.sql import functions as F

    return df.select(*[F.date_format(c, FMT).alias(c) if c in cols else c for c in df.columns])


def test_clean_series_has_no_issues(raw_df):
    summary = coverage_summary(raw_df(hourly_rows(48)), "ts")
    assert summary.n_rows == 48
    assert summary.n_duplicate_rows == 0
    assert summary.n_missing_hours == 0
    assert summary.n_gaps == 0
    assert summary.expected_hours == 48
    assert summary.first_timestamp == "2016-01-01 00:00:00"
    assert summary.last_timestamp == "2016-01-02 23:00:00"


def test_duplicate_timestamps_are_counted_not_dropped(raw_df):
    # Slot 5 has two extra weather rows, slot 10 has one: 3 duplicate rows on 2 timestamps.
    df = raw_df(hourly_rows(48, duplicates={5: ["Rain", "Mist"], 10: ["Snow"]}))

    dups = _fmt(duplicate_timestamps(df, "ts"), "ts").collect()
    assert [(r["ts"], r["n_rows"]) for r in dups] == [
        ("2016-01-01 05:00:00", 3),
        ("2016-01-01 10:00:00", 2),
    ]

    summary = coverage_summary(df, "ts")
    assert summary.n_rows == 51  # nothing removed
    assert summary.n_distinct_timestamps == 48
    assert summary.n_duplicate_rows == 3
    assert summary.n_timestamps_with_duplicates == 2
    assert summary.n_missing_hours == 0  # duplicates must not be mistaken for coverage gaps


def test_duplicates_keep_identical_volume_but_differ_in_weather(raw_df):
    from pyspark.sql import functions as F

    df = raw_df(hourly_rows(12, duplicates={3: ["Rain"]}))
    group = (
        df.groupBy("ts")
        .agg(F.countDistinct("traffic_volume").alias("volumes"), F.count("*").alias("rows"))
        .where(F.col("rows") > 1)
        .first()
    )
    assert group["rows"] == 2 and group["volumes"] == 1


def test_single_and_multi_hour_gaps(raw_df):
    # Slot 7 missing (1 hour) and slots 20..29 missing (10 consecutive hours).
    df = raw_df(hourly_rows(48, skip=[7, *range(20, 30)]))

    missing = [r["missing_hour"] for r in _fmt(missing_hours(df, "ts"), "missing_hour").collect()]
    assert len(missing) == 11
    assert missing[0] == "2016-01-01 07:00:00"
    assert missing[-1] == "2016-01-02 05:00:00"

    gaps = _fmt(gap_segments(df, "ts"), "gap_start", "gap_end").collect()
    assert [(g["gap_start"], g["gap_end"], g["missing_hours"]) for g in gaps] == [
        ("2016-01-01 07:00:00", "2016-01-01 07:00:00", 1),
        ("2016-01-01 20:00:00", "2016-01-02 05:00:00", 10),
    ]

    summary = coverage_summary(df, "ts")
    assert summary.n_rows == 37
    assert summary.expected_hours == 48
    assert summary.n_missing_hours == 11
    assert summary.n_gaps == 2
    assert summary.longest_gap_hours == 10


def test_duplicates_and_gaps_together(raw_df):
    df = raw_df(hourly_rows(24, skip=[12, 13], duplicates={11: ["Rain"], 14: ["Fog"]}))
    summary = coverage_summary(df, "ts")
    assert summary.n_rows == 24  # 22 hourly rows + 2 duplicates
    assert summary.n_duplicate_rows == 2
    assert summary.n_missing_hours == 2
    assert summary.longest_gap_hours == 2


def test_malformed_and_null_timestamps_are_kept_and_counted(raw_df):
    rows = hourly_rows(6) + [
        raw_row("2016-13-01 00:00:00"),  # impossible month
        raw_row("not a date"),
        raw_row(None),
    ]
    df = raw_df(rows)
    assert df.count() == 9  # parsing never drops rows
    summary = coverage_summary(df, "ts")
    assert summary.n_null_timestamps == 3
    assert summary.n_distinct_timestamps == 6
    assert summary.n_duplicate_rows == 0


def test_non_hourly_timestamps_are_flagged(raw_df):
    df = raw_df(hourly_rows(4) + [raw_row("2016-01-01 01:30:00")])
    flagged = _fmt(non_hourly_timestamps(df, "ts"), "ts").collect()
    assert [r["ts"] for r in flagged] == ["2016-01-01 01:30:00"]
    # The half-hour row falls inside hour 01:00, which is already observed: no false gap.
    assert coverage_summary(df, "ts").n_missing_hours == 0


def test_empty_dataframe(raw_df):
    summary = coverage_summary(raw_df([]), "ts")
    assert summary.n_rows == 0
    assert summary.first_timestamp is None
    assert summary.expected_hours == 0
    assert summary.n_missing_hours == 0
    assert summary.n_gaps == 0
