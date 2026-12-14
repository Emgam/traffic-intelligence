"""Synthetic raw observations shaped like the UCI dataset (no real data needed in CI).

Each row follows ``src.common.schemas.RAW_COLUMNS``. Values are deterministic so tests can
assert exact counts. Duplicate rows reproduce the structure reported for the real file:
same ``date_time`` and ``traffic_volume`` but a different weather condition.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta

START = datetime(2016, 1, 1, 0, 0, 0)
FMT = "%Y-%m-%d %H:%M:%S"


def hourly_rows(
    hours: int,
    start: datetime = START,
    skip: Iterable[int] = (),
    duplicates: dict[int, list[str]] | None = None,
) -> list[tuple]:
    """Build ``hours`` hourly rows starting at ``start``.

    Args:
        hours: number of hourly slots in the period.
        skip: slot indices to leave out (simulates missing hours).
        duplicates: slot index -> extra weather conditions; each adds one duplicate row.
    """
    skipped = set(skip)
    extra = duplicates or {}
    rows: list[tuple] = []
    for i in range(hours):
        if i in skipped:
            continue
        stamp = (start + timedelta(hours=i)).strftime(FMT)
        volume = 1000 + 10 * i
        rows.append(_row(stamp, volume, "Clear", "sky is clear"))
        for weather in extra.get(i, []):
            rows.append(_row(stamp, volume, weather, weather.lower()))
    return rows


def raw_row(date_time: str | None, volume: int = 500, weather: str = "Clear") -> tuple:
    """A single row with an arbitrary (possibly malformed or null) ``date_time``."""
    return _row(date_time, volume, weather, weather.lower())


def _row(date_time: str | None, volume: int, weather: str, description: str) -> tuple:
    return ("None", 270.0, 0.0, 0.0, 40, weather, description, date_time, volume)
