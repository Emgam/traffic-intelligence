"""Expected schemas.

``RAW_TRAFFIC_SCHEMA`` reflects the UCI documentation for dataset 492. It is an *expectation*:
Phase 2 compares it with the downloaded file before any pipeline relies on it.
``date_time`` is read as a string on purpose so that malformed values can be counted
instead of silently becoming nulls during CSV parsing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from pyspark.sql.types import StructType

RAW_COLUMNS: tuple[str, ...] = (
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume",
)


def raw_traffic_schema() -> StructType:
    """Return the expected raw CSV schema (built lazily so importing needs no Spark)."""
    from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

    return StructType(
        [
            StructField("holiday", StringType(), True),
            StructField("temp", DoubleType(), True),
            StructField("rain_1h", DoubleType(), True),
            StructField("snow_1h", DoubleType(), True),
            StructField("clouds_all", IntegerType(), True),
            StructField("weather_main", StringType(), True),
            StructField("weather_description", StringType(), True),
            StructField("date_time", StringType(), True),
            StructField("traffic_volume", IntegerType(), True),
        ]
    )
