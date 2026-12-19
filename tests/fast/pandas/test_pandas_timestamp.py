from datetime import datetime

import pytest
from conftest import pandas_2_or_higher

import duckdb
import pandas


@pytest.mark.parametrize("timezone", ["UTC", "CET", "Asia/Kathmandu"])
@pytest.mark.skipif(not pandas_2_or_higher(), reason="Pandas <2.0.0 does not support timezones in the metadata string")
def test_run_pandas_with_tz(timezone):
    con = duckdb.connect()
    con.execute(f"SET TimeZone = '{timezone}'")
    df = pandas.DataFrame(
        {
            "timestamp": pandas.Series(
                data=[pandas.Timestamp(year=2022, month=1, day=1, hour=10, minute=15, tz=timezone, unit="us")],
                dtype=f"datetime64[us, {timezone}]",
            )
        }
    )
    duck_df = con.from_df(df).df()
    assert duck_df["timestamp"][0] == df["timestamp"][0]


@pytest.mark.parametrize("timezone", ["UTC", "Asia/Kathmandu"])
def test_timezone_aware_nanosecond_timestamps(duckdb_cursor, timezone):
    timestamps = pandas.to_datetime([-1, 100, 900, None], unit="ns", utc=True).tz_convert(timezone)
    frame = pandas.DataFrame({"ts": timestamps})
    duckdb_cursor.execute(f"SET TimeZone = '{timezone}'")
    duckdb_cursor.register("timestamps", frame)

    rows = duckdb_cursor.execute("SELECT typeof(ts), epoch_ns(ts) FROM timestamps ORDER BY ts NULLS LAST").fetchall()

    assert rows == [("TIMESTAMPTZ_NS", -1), ("TIMESTAMPTZ_NS", 100), ("TIMESTAMPTZ_NS", 900), ("TIMESTAMPTZ_NS", None)]
    result = duckdb_cursor.sql("SELECT ts FROM timestamps ORDER BY ts NULLS LAST").df()
    pandas.testing.assert_frame_equal(result, frame)


def test_timestamp_conversion(duckdb_cursor):
    tzinfo = pandas.Timestamp("2024-01-01 00:00:00+0100", tz="Europe/Copenhagen").tzinfo
    ts_df = pandas.DataFrame(  # noqa: F841
        {
            "ts": [
                pandas.Timestamp("2024-01-01 00:00:00+0100", tz=tzinfo),
                pandas.Timestamp("2024-01-02 00:00:00+0100", tz=tzinfo),
            ]
        }
    )

    query = """
        select
            *
        from ts_df
        where ts = $notationtime
    """
    params_zoneinfo = {"notationtime": datetime(2024, 1, 1, tzinfo=tzinfo)}
    duckdb_cursor.execute("set TimeZone = 'Europe/Copenhagen'")
    rel = duckdb_cursor.execute(query, parameters=params_zoneinfo)
    res = rel.fetchall()
    assert res[0][0] == datetime(2024, 1, 1, tzinfo=tzinfo)
