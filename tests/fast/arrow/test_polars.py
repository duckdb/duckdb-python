import datetime
import json
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest
from packaging.version import parse as parse_version

import duckdb

pl = pytest.importorskip("polars")
arrow = pytest.importorskip("pyarrow")
pl_testing = pytest.importorskip("polars.testing")

from duckdb import polars_io  # noqa: E402
from duckdb.polars_io import _pl_tree_to_sql, _predicate_to_expression  # noqa: E402

pl_pre_1_35_0 = parse_version(pl.__version__) < parse_version("1.35.0")
pl_pre_1_36_0 = parse_version(pl.__version__) < parse_version("1.36.0")


def valid_filter(filter):
    sql_expression = _predicate_to_expression(filter)
    assert sql_expression is not None


def invalid_filter(filter):
    sql_expression = _predicate_to_expression(filter)
    assert sql_expression is None


class TestPolars:
    def test_polars(self, duckdb_cursor):
        df = pl.DataFrame(
            {
                "A": [1, 2, 3, 4, 5],
                "fruits": ["banana", "banana", "apple", "apple", "banana"],
                "B": [5, 4, 3, 2, 1],
                "cars": ["beetle", "audi", "beetle", "beetle", "beetle"],
            }
        )
        # scan plus return a polars dataframe
        polars_result = duckdb_cursor.sql("SELECT * FROM df").pl()
        pl_testing.assert_frame_equal(df, polars_result)

        # now do the same for a lazy dataframe
        lazy_df = df.lazy()  # noqa: F841
        lazy_result = duckdb_cursor.sql("SELECT * FROM lazy_df").pl()
        pl_testing.assert_frame_equal(df, lazy_result)

        con = duckdb.connect()
        con_result = con.sql("SELECT * FROM df").pl()
        pl_testing.assert_frame_equal(df, con_result)

    def test_execute_polars(self, duckdb_cursor):
        res1 = duckdb_cursor.sql("SELECT 1 AS a, 2 AS a").pl()
        assert res1.columns == ["a", "a_1"]

    def test_register_polars(self, duckdb_cursor):
        con = duckdb.connect()
        df = pl.DataFrame(
            {
                "A": [1, 2, 3, 4, 5],
                "fruits": ["banana", "banana", "apple", "apple", "banana"],
                "B": [5, 4, 3, 2, 1],
                "cars": ["beetle", "audi", "beetle", "beetle", "beetle"],
            }
        )
        # scan plus return a polars dataframe
        con.register("polars_df", df)
        polars_result = con.sql("select * from polars_df").pl()
        pl_testing.assert_frame_equal(df, polars_result)
        con.unregister("polars_df")
        with pytest.raises(duckdb.CatalogException, match="Table with name polars_df does not exist"):
            con.sql("SELECT * FROM polars_df;").pl()

        con.register("polars_df", df.lazy())
        polars_result = con.sql("select * from polars_df").pl()
        pl_testing.assert_frame_equal(df, polars_result)

    def test_empty_polars_dataframe(self, duckdb_cursor):
        polars_empty_df = pl.DataFrame()  # noqa: F841
        with pytest.raises(
            duckdb.InvalidInputException, match="Provided table/dataframe must have at least one column"
        ):
            duckdb_cursor.sql("from polars_empty_df")

    def test_polars_from_json(self, duckdb_cursor):
        from io import StringIO

        duckdb_cursor.sql("set arrow_lossless_conversion=false")
        string = StringIO("""{"entry":[{"content":{"ManagedSystem":{"test":null}}}]}""")
        res = duckdb_cursor.read_json(string).pl()
        assert str(res["entry"][0][0]) == "{'content': {'ManagedSystem': {'test': None}}}"

    @pytest.mark.skipif(pl_pre_1_36_0, reason="Polars < 1.36.0 doesn't support arrow extensions")
    def test_polars_from_json_post_pl_1_36_0(self, duckdb_cursor):
        from io import StringIO

        duckdb_cursor.sql("set arrow_lossless_conversion=true")
        string = StringIO("""{"entry":[{"content":{"ManagedSystem":{"test":null}}}]}""")
        pl.register_extension_type("arrow.json", pl.Extension)
        res = duckdb_cursor.read_json(string).pl()
        assert str(res["entry"][0][0]) == "{'content': {'ManagedSystem': {'test': None}}}"

    @pytest.mark.skipif(not pl_pre_1_36_0, reason="Polars >= 1.36.0 supports arrow extensions")
    def test_polars_from_json_pre_pl_1_36_0(self, duckdb_cursor):
        from io import StringIO

        duckdb_cursor.sql("set arrow_lossless_conversion=true")
        string = StringIO("""{"entry":[{"content":{"ManagedSystem":{"test":null}}}]}""")
        with pytest.raises(pl.exceptions.PanicException, match=r"Arrow datatype Extension\(.*\) not supported"):
            duckdb_cursor.read_json(string).pl()

    def test_polars_from_json_error_2(self, duckdb_cursor):
        conn = duckdb.connect()
        my_table = conn.query("select 'x' my_str").pl()  # noqa: F841
        my_res = duckdb.query("select my_str from my_table where my_str != 'y'")
        assert my_res.fetchall() == [("x",)]

    def test_polars_lazy_from_conn(self, duckdb_cursor):
        duckdb_conn = duckdb.connect()

        result = duckdb_conn.sql("SELECT 42 as bla")

        lazy_df = result.pl(lazy=True)
        assert lazy_df.collect().to_dicts() == [{"bla": 42}]

    def test_polars_lazy(self, duckdb_cursor):
        con = duckdb.connect()
        con.execute("Create table names (a varchar, b integer)")
        con.execute("insert into names values ('Pedro',32),  ('Mark',31), ('Thijs', 29)")
        rel = con.sql("FROM names")
        lazy_df = rel.pl(lazy=True)

        assert isinstance(lazy_df, pl.LazyFrame)
        assert lazy_df.collect().to_dicts() == [
            {"a": "Pedro", "b": 32},
            {"a": "Mark", "b": 31},
            {"a": "Thijs", "b": 29},
        ]

        assert lazy_df.select("a").collect().to_dicts() == [{"a": "Pedro"}, {"a": "Mark"}, {"a": "Thijs"}]
        assert lazy_df.limit(1).collect().to_dicts() == [{"a": "Pedro", "b": 32}]
        assert lazy_df.filter(pl.col("b") < 32).collect().to_dicts() == [
            {"a": "Mark", "b": 31},
            {"a": "Thijs", "b": 29},
        ]
        assert lazy_df.filter(pl.col("b") < 32).select("a").collect().to_dicts() == [{"a": "Mark"}, {"a": "Thijs"}]

    def test_polars_column_with_tricky_name(self, duckdb_cursor):
        # Test that a polars DataFrame with a column name that is non standard still works
        df_colon = pl.DataFrame({"x:y": [1, 2]})  # noqa: F841
        lf = duckdb_cursor.sql("from df_colon").pl(lazy=True)
        result = lf.select(pl.all()).collect()
        assert result.to_dicts() == [{"x:y": 1}, {"x:y": 2}]
        result = lf.select(pl.all()).filter(pl.col("x:y") == 1).collect()
        assert result.to_dicts() == [{"x:y": 1}]

        df_space = pl.DataFrame({"x y": [1, 2]})  # noqa: F841
        lf = duckdb_cursor.sql("from df_space").pl(lazy=True)
        result = lf.select(pl.all()).collect()
        assert result.to_dicts() == [{"x y": 1}, {"x y": 2}]
        result = lf.select(pl.all()).filter(pl.col("x y") == 1).collect()
        assert result.to_dicts() == [{"x y": 1}]

        df_dot = pl.DataFrame({"x.y": [1, 2]})  # noqa: F841
        lf = duckdb_cursor.sql("from df_dot").pl(lazy=True)
        result = lf.select(pl.all()).collect()
        assert result.to_dicts() == [{"x.y": 1}, {"x.y": 2}]
        result = lf.select(pl.all()).filter(pl.col("x.y") == 1).collect()
        assert result.to_dicts() == [{"x.y": 1}]

        df_quote = pl.DataFrame({'"xy"': [1, 2]})  # noqa: F841
        lf = duckdb_cursor.sql("from df_quote").pl(lazy=True)
        result = lf.select(pl.all()).collect()
        assert result.to_dicts() == [{'"xy"': 1}, {'"xy"': 2}]
        result = lf.select(pl.all()).filter(pl.col('"xy"') == 1).collect()
        assert result.to_dicts() == [{'"xy"': 1}]

    @pytest.mark.parametrize(
        "data_type",
        [
            "TINYINT",
            "SMALLINT",
            "INTEGER",
            "BIGINT",
            "UTINYINT",
            "USMALLINT",
            "UINTEGER",
            "UBIGINT",
            "FLOAT",
            "DOUBLE",
            "HUGEINT",
            "DECIMAL(4,1)",
            "DECIMAL(9,1)",
            "DECIMAL(18,4)",
            "DECIMAL(30,12)",
        ],
    )
    def test_polars_lazy_pushdown_numeric(self, data_type, duckdb_cursor):
        con = duckdb.connect()
        tbl_name = "test"
        con.execute(
            f"""
        CREATE TABLE {tbl_name} (
            a {data_type},
            b {data_type},
            c {data_type}
        )
        """
        )
        con.execute(
            f"""
            INSERT INTO {tbl_name} VALUES
                (1,1,1),
                (10,10,10),
                (100,10,100),
                (NULL,NULL,NULL)
        """
        )
        rel = con.sql(f"FROM {tbl_name}")
        lazy_df = rel.pl(lazy=True)

        # Equality
        assert lazy_df.filter(pl.col("a") == 1).select("a").collect().to_dicts() == [{"a": 1}]

        # Greater than
        assert lazy_df.filter(pl.col("a") > 1).select("a").collect().to_dicts() == [{"a": 10}, {"a": 100}]
        # Greater than or equal
        assert lazy_df.filter(pl.col("a") >= 10).select("a").collect().to_dicts() == [{"a": 10}, {"a": 100}]
        # Less than
        assert lazy_df.filter(pl.col("a") < 10).select("a").collect().to_dicts() == [{"a": 1}]
        # Less than or equal
        assert lazy_df.filter(pl.col("a") <= 10).select("a").collect().to_dicts() == [{"a": 1}, {"a": 10}]

        # IS NULL
        assert lazy_df.filter(pl.col("a").is_null()).select("a").collect().to_dicts() == [{"a": None}]
        # IS NOT NULL
        assert lazy_df.filter(pl.col("a").is_not_null()).select("a").collect().to_dicts() == [
            {"a": 1},
            {"a": 10},
            {"a": 100},
        ]

        # AND
        assert lazy_df.filter((pl.col("a") == 10) & (pl.col("b") == 1)).collect().to_dicts() == []
        assert lazy_df.filter(
            (pl.col("a") == 100) & (pl.col("b") == 10) & (pl.col("c") == 100)
        ).collect().to_dicts() == [{"a": 100, "b": 10, "c": 100}]

        # OR
        assert lazy_df.filter((pl.col("a") == 100) | (pl.col("b") == 1)).select("a", "b").collect().to_dicts() == [
            {"a": 1, "b": 1},
            {"a": 100, "b": 10},
        ]

        # Validate Filters
        valid_filter(pl.col("a") == 1)
        valid_filter(pl.col("a") > 1)
        valid_filter(pl.col("a") >= 10)
        valid_filter(pl.col("a") < 10)
        valid_filter(pl.col("a") <= 10)
        valid_filter(pl.col("a").is_null())
        valid_filter(pl.col("a").is_not_null())
        valid_filter((pl.col("a") == 10) & (pl.col("b") == 1))
        valid_filter((pl.col("a") == 100) & (pl.col("b") == 10) & (pl.col("c") == 100))
        valid_filter((pl.col("a") == 100) | (pl.col("b") == 1))

    @pytest.mark.parametrize("data_type", ["FLOAT", "DOUBLE"])
    def test_polars_lazy_pushdown_non_finite_float(self, data_type, duckdb_cursor):
        duckdb_cursor.execute(f"CREATE TABLE test_non_finite (a {data_type})")
        duckdb_cursor.execute("INSERT INTO test_non_finite VALUES (1), ('inf'), ('-inf'), ('nan'), (NULL)")
        lazy_df = duckdb_cursor.table("test_non_finite").pl(lazy=True)
        eager_df = lazy_df.collect()

        # polars serializes inf/nan literals as JSON null, so they cannot be pushed down
        for predicate in (
            pl.col("a") < float("inf"),
            pl.col("a") > float("-inf"),
            pl.col("a") == float("inf"),
            pl.col("a") >= float("nan"),
        ):
            invalid_filter(predicate)
            pl_testing.assert_frame_equal(lazy_df.filter(predicate).collect(), eager_df.filter(predicate))

    def test_polars_lazy_pushdown_bool(self, duckdb_cursor):
        duckdb_cursor.execute(
            """
            CREATE TABLE test_bool (
                a BOOL,
                b BOOL
            )
        """
        )
        duckdb_cursor.execute(
            """
            INSERT INTO test_bool VALUES
                (TRUE,TRUE),
                (TRUE,FALSE),
                (FALSE,TRUE),
                (NULL,NULL)
        """
        )
        duck_tbl = duckdb_cursor.table("test_bool")

        lazy_df = duck_tbl.pl(lazy=True)
        # == True
        assert lazy_df.filter(pl.col("a")).select(pl.len()).collect().item() == 2

        # IS NULL
        assert lazy_df.filter(pl.col("a").is_null()).select(pl.len()).collect().item() == 1

        # IS NOT NULL
        assert lazy_df.filter(pl.col("a").is_not_null()).select(pl.len()).collect().item() == 3

        # AND
        assert lazy_df.filter((pl.col("a")) & (pl.col("b"))).select(pl.len()).collect().item() == 1

        # OR
        assert lazy_df.filter((pl.col("a")) | (pl.col("b"))).select(pl.len()).collect().item() == 3

        # Validate Filters
        valid_filter(pl.col("a"))
        valid_filter(pl.col("a").is_null())
        valid_filter(pl.col("a").is_not_null())
        valid_filter((pl.col("a")) & (pl.col("b")))
        valid_filter((pl.col("a")) | (pl.col("b")))

    def test_polars_lazy_pushdown_time(self, duckdb_cursor):
        duckdb_cursor.execute(
            """
            CREATE TABLE test_time (
                a TIME,
                b TIME,
                c TIME
            )
        """
        )
        duckdb_cursor.execute(
            """
            INSERT INTO test_time VALUES
                ('00:01:00','00:01:00','00:01:00'),
                ('00:10:00','00:10:00','00:10:00'),
                ('01:00:00','00:10:00','01:00:00'),
                (NULL,NULL,NULL)
        """
        )
        duck_tbl = duckdb_cursor.table("test_time")
        lazy_df = duck_tbl.pl(lazy=True)

        # Comparison time values
        t_001 = datetime.time(0, 1)
        t_010 = datetime.time(0, 10)
        t_100 = datetime.time(1, 0)

        # ==
        assert lazy_df.filter(pl.col("a") == t_001).select(pl.len()).collect().item() == 1
        # >
        assert lazy_df.filter(pl.col("a") > t_001).select(pl.len()).collect().item() == 2
        # >=
        assert lazy_df.filter(pl.col("a") >= t_010).select(pl.len()).collect().item() == 2
        # <
        assert lazy_df.filter(pl.col("a") < t_010).select(pl.len()).collect().item() == 1
        # <=
        assert lazy_df.filter(pl.col("a") <= t_010).select(pl.len()).collect().item() == 2

        # IS NULL
        assert lazy_df.filter(pl.col("a").is_null()).select(pl.len()).collect().item() == 1
        # IS NOT NULL
        assert lazy_df.filter(pl.col("a").is_not_null()).select(pl.len()).collect().item() == 3

        # AND conditions
        assert lazy_df.filter((pl.col("a") == t_010) & (pl.col("b") == t_001)).select(pl.len()).collect().item() == 0
        assert (
            lazy_df.filter((pl.col("a") == t_100) & (pl.col("b") == t_010) & (pl.col("c") == t_100))
            .select(pl.len())
            .collect()
            .item()
            == 1
        )

        # OR condition
        assert lazy_df.filter((pl.col("a") == t_100) | (pl.col("b") == t_001)).select(pl.len()).collect().item() == 2

        # Validate Filter
        valid_filter(pl.col("a") == t_001)
        valid_filter(pl.col("a") > t_001)
        valid_filter(pl.col("a") >= t_010)
        valid_filter(pl.col("a") < t_010)
        valid_filter(pl.col("a") <= t_010)
        valid_filter(pl.col("a").is_null())
        valid_filter(pl.col("a").is_not_null())
        valid_filter((pl.col("a") == t_010) & (pl.col("b") == t_001))
        valid_filter((pl.col("a") == t_100) & (pl.col("b") == t_010) & (pl.col("c") == t_100))
        valid_filter((pl.col("a") == t_100) | (pl.col("b") == t_001))

    def test_polars_lazy_pushdown_timestamp(self, duckdb_cursor):
        duckdb_cursor.execute(
            """
            CREATE TABLE test_timestamp (
                a TIMESTAMP,
                b TIMESTAMP,
                c TIMESTAMP
            )
        """
        )
        duckdb_cursor.execute(
            """
            INSERT INTO test_timestamp VALUES
                ('2008-01-01 00:00:01','2008-01-01 00:00:01','2008-01-01 00:00:01'),
                ('2010-01-01 10:00:01','2010-01-01 10:00:01','2010-01-01 10:00:01'),
                ('2020-03-01 10:00:01','2010-01-01 10:00:01','2020-03-01 10:00:01'),
                (NULL,NULL,NULL)
        """
        )
        duck_tbl = duckdb_cursor.table("test_timestamp")
        lazy_df = duck_tbl.pl(lazy=True)

        # Define timestamps
        ts_2008 = datetime.datetime(2008, 1, 1, 0, 0, 1)
        ts_2010 = datetime.datetime(2010, 1, 1, 10, 0, 1)
        ts_2020 = datetime.datetime(2020, 3, 1, 10, 0, 1)

        # These will require a cast, which we currently do not support, hence the filter won't be pushed down, but
        # the results should still be correct, and we check we can't really pushdown the filter yet.

        # ==
        assert lazy_df.filter(pl.col("a") == ts_2008).select(pl.len()).collect().item() == 1
        # >
        assert lazy_df.filter(pl.col("a") > ts_2008).select(pl.len()).collect().item() == 2
        # >=
        assert lazy_df.filter(pl.col("a") >= ts_2010).select(pl.len()).collect().item() == 2
        # <
        assert lazy_df.filter(pl.col("a") < ts_2010).select(pl.len()).collect().item() == 1
        # <=
        assert lazy_df.filter(pl.col("a") <= ts_2010).select(pl.len()).collect().item() == 2

        # IS NULL
        assert lazy_df.filter(pl.col("a").is_null()).select(pl.len()).collect().item() == 1
        # IS NOT NULL
        assert lazy_df.filter(pl.col("a").is_not_null()).select(pl.len()).collect().item() == 3

        # AND
        assert (
            lazy_df.filter((pl.col("a") == ts_2010) & (pl.col("b") == ts_2008)).select(pl.len()).collect().item() == 0
        )
        assert (
            lazy_df.filter((pl.col("a") == ts_2020) & (pl.col("b") == ts_2010) & (pl.col("c") == ts_2020))
            .select(pl.len())
            .collect()
            .item()
            == 1
        )

        # OR
        assert (
            lazy_df.filter((pl.col("a") == ts_2020) | (pl.col("b") == ts_2008)).select(pl.len()).collect().item() == 2
        )

    @pytest.mark.parametrize("data_type", ["TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP", "TIMESTAMP_NS"])
    def test_polars_lazy_pushdown_timestamp_units(self, data_type, duckdb_cursor):
        duckdb_cursor.execute(f"CREATE TABLE test_timestamp_units (a {data_type})")
        duckdb_cursor.execute(
            """
            INSERT INTO test_timestamp_units VALUES
                ('2008-01-01 00:00:01'), ('2010-01-01 10:00:01'), ('2020-03-01 10:00:01'), (NULL)
            """
        )
        lazy_df = duckdb_cursor.table("test_timestamp_units").pl(lazy=True)
        ts_2010 = datetime.datetime(2010, 1, 1, 10, 0, 1)

        assert lazy_df.filter(pl.col("a") == ts_2010).select(pl.len()).collect().item() == 1
        assert lazy_df.filter(pl.col("a") > ts_2010).select(pl.len()).collect().item() == 1
        assert lazy_df.filter(pl.col("a") >= ts_2010).select(pl.len()).collect().item() == 2
        assert lazy_df.filter(pl.col("a") < ts_2010).select(pl.len()).collect().item() == 1

    def test_polars_lazy_pushdown_timestamptz(self, duckdb_cursor):
        duckdb_cursor.execute("SET TimeZone = 'America/New_York'")
        duckdb_cursor.execute("CREATE TABLE test_timestamptz (a TIMESTAMPTZ)")
        duckdb_cursor.execute(
            "INSERT INTO test_timestamptz VALUES ('2024-01-01 10:00:00+00'), ('2024-01-01 14:00:00+00'), (NULL)"
        )
        lazy_df = duckdb_cursor.table("test_timestamptz").pl(lazy=True)
        # 12:00 UTC
        noon_utc = datetime.datetime(2024, 1, 1, 7, 0, tzinfo=ZoneInfo("America/New_York"))

        assert lazy_df.filter(pl.col("a") < noon_utc).select(pl.len()).collect().item() == 1
        assert lazy_df.filter(pl.col("a") > noon_utc).select(pl.len()).collect().item() == 1

    @pytest.mark.skipif(pl_pre_1_35_0, reason="Polars < 1.36.0 expressions on dates produce casts in predicates")
    def test_polars_predicate_to_expression_post_1_36_0(self):
        ts_2008 = datetime.datetime(2008, 1, 1, 0, 0, 1)
        ts_2010 = datetime.datetime(2010, 1, 1, 10, 0, 1)
        ts_2020 = datetime.datetime(2020, 3, 1, 10, 0, 1)
        # Validate filters - none of these produce casts in polars >= 1.36.0
        valid_filter(pl.col("a") == ts_2008)
        valid_filter(pl.col("a") > ts_2008)
        valid_filter(pl.col("a") >= ts_2010)
        valid_filter(pl.col("a") < ts_2010)
        valid_filter(pl.col("a") <= ts_2010)
        valid_filter(pl.col("a").is_null())
        valid_filter(pl.col("a").is_not_null())
        valid_filter((pl.col("a") == ts_2010) & (pl.col("b") == ts_2008))
        valid_filter((pl.col("a") == ts_2020) & (pl.col("b") == ts_2010) & (pl.col("c") == ts_2020))
        valid_filter((pl.col("a") == ts_2020) | (pl.col("b") == ts_2008))

    @pytest.mark.skipif(not pl_pre_1_35_0, reason="Polars >= 1.36.0 expressions on dates don't produce casts")
    def test_polars_predicate_to_expression_pre_1_36_0(self):
        ts_2008 = datetime.datetime(2008, 1, 1, 0, 0, 1)
        ts_2010 = datetime.datetime(2010, 1, 1, 10, 0, 1)
        ts_2020 = datetime.datetime(2020, 3, 1, 10, 0, 1)
        # Validate filters
        invalid_filter(pl.col("a") == ts_2008)
        invalid_filter(pl.col("a") > ts_2008)
        invalid_filter(pl.col("a") >= ts_2010)
        invalid_filter(pl.col("a") < ts_2010)
        invalid_filter(pl.col("a") <= ts_2010)
        valid_filter(pl.col("a").is_null())
        valid_filter(pl.col("a").is_not_null())
        invalid_filter((pl.col("a") == ts_2010) & (pl.col("b") == ts_2008))
        invalid_filter((pl.col("a") == ts_2020) & (pl.col("b") == ts_2010) & (pl.col("c") == ts_2020))
        invalid_filter((pl.col("a") == ts_2020) | (pl.col("b") == ts_2008))

    def test_polars_lazy_pushdown_date(self, duckdb_cursor):
        duckdb_cursor.execute(
            """
            CREATE TABLE test_date (
                a DATE,
                b DATE,
                c DATE
            )
        """
        )
        duckdb_cursor.execute(
            """
            INSERT INTO test_date VALUES
                ('2000-01-01','2000-01-01','2000-01-01'),
                ('2000-10-01','2000-10-01','2000-10-01'),
                ('2010-01-01','2000-10-01','2010-01-01'),
                (NULL,NULL,NULL)
        """
        )
        duck_tbl = duckdb_cursor.table("test_date")
        lazy_df = duck_tbl.pl(lazy=True)

        # Reference dates
        d_2000_01_01 = datetime.date(2000, 1, 1)
        d_2000_10_01 = datetime.date(2000, 10, 1)
        d_2010_01_01 = datetime.date(2010, 1, 1)

        # ==
        assert lazy_df.filter(pl.col("a") == d_2000_01_01).select(pl.len()).collect().item() == 1
        # >
        assert lazy_df.filter(pl.col("a") > d_2000_01_01).select(pl.len()).collect().item() == 2
        # >=
        assert lazy_df.filter(pl.col("a") >= d_2000_10_01).select(pl.len()).collect().item() == 2
        # <
        assert lazy_df.filter(pl.col("a") < d_2000_10_01).select(pl.len()).collect().item() == 1
        # <=
        assert lazy_df.filter(pl.col("a") <= d_2000_10_01).select(pl.len()).collect().item() == 2

        # IS NULL
        assert lazy_df.filter(pl.col("a").is_null()).select(pl.len()).collect().item() == 1
        # IS NOT NULL
        assert lazy_df.filter(pl.col("a").is_not_null()).select(pl.len()).collect().item() == 3

        # AND
        assert (
            lazy_df.filter((pl.col("a") == d_2000_10_01) & (pl.col("b") == d_2000_01_01))
            .select(pl.len())
            .collect()
            .item()
            == 0
        )
        assert (
            lazy_df.filter(
                (pl.col("a") == d_2010_01_01) & (pl.col("b") == d_2000_10_01) & (pl.col("c") == d_2010_01_01)
            )
            .select(pl.len())
            .collect()
            .item()
            == 1
        )

        # OR
        assert (
            lazy_df.filter((pl.col("a") == d_2010_01_01) | (pl.col("b") == d_2000_01_01))
            .select(pl.len())
            .collect()
            .item()
            == 2
        )

        # Validate Filter
        valid_filter(pl.col("a") == d_2000_01_01)
        valid_filter(pl.col("a") > d_2000_01_01)
        valid_filter(pl.col("a") >= d_2000_10_01)
        valid_filter(pl.col("a") < d_2000_10_01)
        valid_filter(pl.col("a") <= d_2000_10_01)
        valid_filter(pl.col("a").is_null())
        valid_filter(pl.col("a").is_not_null())
        valid_filter((pl.col("a") == d_2000_10_01) & (pl.col("b") == d_2000_01_01))
        valid_filter((pl.col("a") == d_2010_01_01) & (pl.col("b") == d_2000_10_01) & (pl.col("c") == d_2010_01_01))
        valid_filter((pl.col("a") == d_2010_01_01) | (pl.col("b") == d_2000_01_01))

    def test_polars_lazy_pushdown_blob(self, duckdb_cursor):
        import pandas

        df = pandas.DataFrame(
            {
                "a": [bytes([1]), bytes([2]), bytes([3]), None],
                "b": [bytes([1]), bytes([2]), bytes([3]), None],
                "c": [bytes([1]), bytes([2]), bytes([3]), None],
            }
        )
        duck_tbl = duckdb.from_df(df)
        lazy_df = duck_tbl.pl(lazy=True)

        # Reference bytes
        b1 = b"\x01"
        b2 = b"\x02"

        # ==
        assert lazy_df.filter(pl.col("a") == b1).select(pl.len()).collect().item() == 1
        # >
        assert lazy_df.filter(pl.col("a") > b1).select(pl.len()).collect().item() == 2
        # >=
        assert lazy_df.filter(pl.col("a") >= b2).select(pl.len()).collect().item() == 2
        # <
        assert lazy_df.filter(pl.col("a") < b2).select(pl.len()).collect().item() == 1
        # <=
        assert lazy_df.filter(pl.col("a") <= b2).select(pl.len()).collect().item() == 2

        # IS NULL
        assert lazy_df.filter(pl.col("a").is_null()).select(pl.len()).collect().item() == 1
        # IS NOT NULL
        assert lazy_df.filter(pl.col("a").is_not_null()).select(pl.len()).collect().item() == 3

        # AND
        assert lazy_df.filter((pl.col("a") == b2) & (pl.col("b") == b1)).select(pl.len()).collect().item() == 0
        assert (
            lazy_df.filter((pl.col("a") == b2) & (pl.col("b") == b2) & (pl.col("c") == b2))
            .select(pl.len())
            .collect()
            .item()
            == 1
        )

        # OR
        assert lazy_df.filter((pl.col("a") == b1) | (pl.col("b") == b2)).select(pl.len()).collect().item() == 2

        # Validate Filter
        valid_filter(pl.col("a") == b1)
        valid_filter(pl.col("a") > b1)
        valid_filter(pl.col("a") >= b2)
        valid_filter(pl.col("a") < b2)
        valid_filter(pl.col("a") <= b2)
        valid_filter(pl.col("a").is_null())
        valid_filter(pl.col("a").is_not_null())
        valid_filter((pl.col("a") == b2) & (pl.col("b") == b1))
        valid_filter((pl.col("a") == b2) & (pl.col("b") == b2) & (pl.col("c") == b2))
        valid_filter((pl.col("a") == b1) | (pl.col("b") == b2))

    def test_polars_lazy_many_batches(self, duckdb_cursor):
        duckdb_cursor = duckdb.connect()
        duckdb_cursor.execute("CREATE table t as select range a from range(3000);")
        duck_tbl = duckdb_cursor.table("t")

        lazy_df = duck_tbl.pl(1024, lazy=True)

        streamed_result = lazy_df.collect(engine="streaming")

        batches = streamed_result.iter_slices(1024)

        chunk1 = next(batches)
        assert len(chunk1) == 1024

        chunk2 = next(batches)
        assert len(chunk2) == 1024

        chunk3 = next(batches)
        assert len(chunk3) == 952

        with pytest.raises(StopIteration):
            next(batches)

        res = duckdb_cursor.execute("FROM streamed_result").fetchall()
        correct = duckdb_cursor.execute("FROM t").fetchall()

        assert res == correct

    @pytest.mark.parametrize(
        "input_str", ["A'dam", 'answer = "42"', "'; DROP TABLE users; --", "line1\nline2\ttab", "", None]
    )
    def test_expr_with_sql_in_string_node(self, input_str):
        """SQL in a String node in an expression is treated as a constant expression."""
        expected = str(duckdb.ConstantExpression(input_str))

        # Regular string
        tree = {"Scalar": {"String": input_str}}
        result = _pl_tree_to_sql(tree)
        assert result == expected

        # StringOwned
        tree = {"Scalar": {"StringOwned": input_str}}
        result = _pl_tree_to_sql(tree)
        assert result == expected

    def test_invalid_expr_json(self):
        bad_key_expr = """
        {
            "BinaryExpr": {
                "left": { "Column": "foo" },
                "middle": "Gt",
                "right": { "Literal": { "Int": 5 } }
            }
        }
        """
        with pytest.raises(KeyError, match="'op'"):
            _pl_tree_to_sql(json.loads(bad_key_expr))

        bad_type_expr = """
        {
            "BinaryExpr": {
                "left": { "Column": [ "foo" ]  },
                "op": "Gt",
                "right": { "Literal": { "Int": 5 } }
            }
        }
        """
        with pytest.raises(AssertionError, match="The col name of a Column should be a str but got"):
            _pl_tree_to_sql(json.loads(bad_type_expr))

    @pytest.mark.parametrize(
        ("dtype", "test_value"),
        [
            (pl.Int8, 1),
            (pl.Int16, 1),
            (pl.Int32, 1),
            (pl.Int64, 1),
            (pl.Int128, 1),
            (pl.UInt8, 1),
            (pl.UInt16, 1),
            (pl.UInt32, 1),
            (pl.UInt64, 1),
            (pl.UInt128, 1),
            (pl.Float32, 1.0),
            (pl.Float64, 1.0),
            (pl.Boolean, True),
        ],
    )
    def test_scalar_type_pushdown(self, dtype, test_value):
        """Verify that literals of each scalar type can be pushed down."""
        expr = pl.col("a") == pl.lit(test_value, dtype=dtype)
        sql_expression = _predicate_to_expression(expr)
        assert sql_expression is not None, f"Pushdown failed for {dtype}"

    def test_decimal_scale(self):
        scalar_decimal_no_scale = """
          { "Scalar": {
            "Decimal": [
              1,
              0
            ]
          } }
        """
        assert _pl_tree_to_sql(json.loads(scalar_decimal_no_scale)) == "1"

        scalar_decimal_scale = """
          { "Scalar": {
            "Decimal": [
              1,
              38,
              0
            ]
          } }
        """
        assert _pl_tree_to_sql(json.loads(scalar_decimal_scale)) == "1"

    @pytest.mark.parametrize("lazy", [False, True])
    def test_uhugeint_reaches_polars_from_arrow_format_version_1_0(self, duckdb_cursor, lazy):
        rel = duckdb_cursor.sql("SELECT 5::UHUGEINT AS u, row(6::UHUGEINT) AS r")
        # The default exports a UHUGEINT as decimal256(39, 0), which polars does not import.
        assert rel.to_arrow_table().schema.field("u").type == arrow.decimal256(39, 0)
        duckdb_cursor.execute("SET arrow_output_version = '1.0'")
        frame = rel.pl(lazy=lazy)
        frame = frame.collect() if lazy else frame
        assert frame.schema == pl.Schema({"u": pl.Decimal(38, 0), "r": pl.Struct({"element1": pl.Decimal(38, 0)})})
        assert frame.to_dicts() == [{"u": Decimal(5), "r": {"element1": Decimal(6)}}]

    def test_a_uhugeint_from_2_to_the_127_does_not_fit_arrow_format_version_1_0(self, duckdb_cursor):
        duckdb_cursor.execute("SET arrow_output_version = '1.0'")
        with pytest.raises(duckdb.InvalidInputException, match="does not fit in a decimal128"):
            duckdb_cursor.sql(f"SELECT {2**127}::UHUGEINT AS u").pl()

    def test_cast_node_unwraps_a_literal_and_refuses_a_column(self):
        """A cast of a literal goes, the literal renders with its own type; a cast of a column keeps its semantics."""
        cast_literal = json.loads(
            '{"Cast": {"expr": {"Literal": {"Int": 1}}, "dtype": {"Decimal": [20, 0]}, "options": "NonStrict"}}'
        )
        assert _pl_tree_to_sql(cast_literal) == "1"

        # Without the source schema a cast that widens cannot be told from one that truncates, turns an overflow into
        # NULL or changes the type the comparison runs in, so the predicate stays with polars
        cast_column = json.loads(
            '{"Cast": {"expr": {"Column": "a"}, "dtype": {"Decimal": [20, 0]}, "options": "NonStrict"}}'
        )
        with pytest.raises(NotImplementedError, match="cast of a column"):
            _pl_tree_to_sql(cast_column)

    def test_cast_node_predicate_pushdown(self):
        """A comparison with a decimal literal of a precision other than 38 translates."""
        # polars 2 serializes the literal as a typed decimal scalar, polars 1 as a cast of the literal
        expr = pl.col("a") == pl.lit(1, dtype=pl.Decimal(precision=20, scale=0))
        valid_filter(expr)

    def test_polars_lazy_pushdown_decimal_with_cast(self, monkeypatch):
        """A DECIMAL(20,0) column compared with an integer is filtered by the engine."""
        pushed = []
        to_sql_expression = polars_io._tree_to_sql_expression

        def recording(*args):
            expression = to_sql_expression(*args)
            pushed.append(expression is not None)
            return expression

        monkeypatch.setattr(polars_io, "_tree_to_sql_expression", recording)
        con = duckdb.connect()
        con.execute("CREATE TABLE test_cast (a DECIMAL(20,0))")
        con.execute("INSERT INTO test_cast VALUES (1), (10), (100), (NULL)")
        rel = con.sql("FROM test_cast")
        lazy_df = rel.pl(lazy=True)

        assert lazy_df.filter(pl.col("a") == 1).collect().to_dicts() == [{"a": 1}]
        assert lazy_df.filter(pl.col("a") > 1).collect().to_dicts() == [{"a": 10}, {"a": 100}]
        assert pushed == [True, True]

    def test_explicit_cast_not_pushed_down(self):
        """Explicit user .cast() (Strict) should not be pushed down - falls back to Polars."""
        # pl.col("a").cast(pl.Int64) produces a Strict Cast node
        expr = pl.col("a").cast(pl.Int64) > 5
        invalid_filter(expr)

    def test_polars_lazy_cursor_lifetime(self):
        """Cursor should stay alive while a lazy polars frame derived from it exists (GH #161)."""
        con = duckdb.connect(":memory:")

        def get_lazy_frame(con):
            cur = con.cursor()
            return cur.sql("SELECT 1 AS foo, 2 AS bar").pl(lazy=True)

        lf = get_lazy_frame(con)
        # Cursor went out of scope, but the lazy frame should keep it alive
        result = lf.collect()
        assert result.to_dicts() == [{"foo": 1, "bar": 2}]
