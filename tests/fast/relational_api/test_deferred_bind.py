"""With python_defer_relation_binds, a relation step binds when its columns are first read."""

import sys
import threading

import pytest

import duckdb
from duckdb import ColumnExpression as col
from duckdb import ConstantExpression as lit
from duckdb import FunctionExpression, SQLExpression, _seam

pd = pytest.importorskip("pandas")


def deferring():
    connection = duckdb.connect()
    connection.execute("SET python_enable_replacements = false")
    connection.execute("SET python_defer_relation_binds = true")
    return connection


@pytest.fixture
def con():
    connection = deferring()
    yield connection
    connection.close()


@pytest.fixture
def base(con):
    return con.sql("SELECT 1 AS a UNION ALL SELECT 2")


@pytest.fixture
def binds(monkeypatch):
    statements = []
    original = _seam.bind

    def counted(connection, sql, *args, **kwargs):
        statements.append(sql)
        return original(connection, sql, *args, **kwargs)

    monkeypatch.setattr(_seam, "bind", counted)
    return statements


def test_a_step_binds_where_it_is_built_by_default(binds):
    rel = duckdb.connect().sql("SELECT 1 AS a")
    binds.clear()
    rel.filter(col("a") > lit(0))
    assert len(binds) == 1


@pytest.mark.parametrize("scope", ["", "GLOBAL "])
def test_deferring_with_replacement_scans_on_is_refused(scope):
    with pytest.raises(duckdb.InvalidInputException, match="python_enable_replacements = false"):
        duckdb.connect().execute(f"SET {scope}python_defer_relation_binds = true")


def test_a_connection_configured_to_defer_with_replacement_scans_on_is_refused():
    with pytest.raises(duckdb.InvalidInputException, match="python_enable_replacements = false"):
        duckdb.connect(config={"python_defer_relation_binds": True})


def test_a_connection_configured_to_defer_without_replacement_scans_defers(binds):
    connection = duckdb.connect(config={"python_enable_replacements": False, "python_defer_relation_binds": True})
    rel = connection.sql("SELECT 1 AS a")
    binds.clear()
    rel.filter(col("a") > lit(0))
    assert binds == []


DEFERRED = {
    "filter": lambda r: r.filter(col("a") > lit(0)),
    "filter text": lambda r: r.filter("a > 0"),
    "filter subquery": lambda r: r.filter("a IN (SELECT 2)"),
    "filter sql_expr": lambda r: r.filter(col("a") == SQLExpression("(SELECT 2)")),
    "project": lambda r: r.project(col("a"), (col("a") + 1).alias("b")),
    "project names": lambda r: r.project("a", "a"),
    "select groups": lambda r: r.select("a, count(*) AS n", groups="a"),
    "aggregate": lambda r: r.aggregate([FunctionExpression("sum", col("a"))], col("a")),
    "aggregate text": lambda r: r.aggregate("sum(a)", "a"),
    "group_by agg": lambda r: r.group_by(col("a")).agg(FunctionExpression("sum", col("a"))),
    "order": lambda r: r.order(col("a").desc()),
    "sort": lambda r: r.sort("a DESC", col("a")),
    "distinct on": lambda r: r.distinct(on=col("a")),
    "limit": lambda r: r.limit(1),
    "head": lambda r: r.head(1),
    "offset": lambda r: r.offset(1),
    "set_alias": lambda r: r.set_alias("x"),
    "union": lambda r: r.union(r),
    "except_": lambda r: r.except_(r),
    "join": lambda r: r.set_alias("l").join(r.set_alias("r"), col("l", "a") == col("r", "a")),
    "join text": lambda r: r.set_alias("l").join(r.set_alias("r"), "l.a = r.a"),
    "join using": lambda r: r.join(r.set_alias("r"), ["a"]),
    "join function": lambda r: r.set_alias("l").join(r.set_alias("r"), lambda left, right: left.a == right.a),
    "cross": lambda r: r.set_alias("l").cross(r.set_alias("r")),
    "column by name": lambda r: r["a"],
    "with_columns": lambda r: r.with_columns(b=col("a") + 1),
    "drop": lambda r: r.with_columns(b=col("a")).drop("b"),
    "unnest": lambda r: r.project("[a, a] AS a").unnest("a"),
    "sample": lambda r: r.sample(percent=100.0, seed=1),
}


@pytest.mark.parametrize("build", DEFERRED.values(), ids=DEFERRED.keys())
def test_a_step_binds_when_first_read(con, base, binds, build):
    rel = build(base)
    assert binds == []
    expected = con.sql(rel.sql_query())
    assert (rel.columns, sorted(rel.fetchall())) == (expected.columns, sorted(expected.fetchall()))


def test_a_query_over_the_relation_binds_where_it_is_built(base, binds):
    base.query("v", "SELECT a FROM v")
    assert '"__duckdb_in0"' in binds[-1]


def test_a_step_over_a_dataframe_given_by_value_reads_it(con, binds):
    source = con.from_df(pd.DataFrame({"a": [1, 2, 3]}))
    binds.clear()
    rel = source.filter(col("a") > lit(1)).order(col("a"))
    assert binds == []
    assert rel.fetchall() == [(2,), (3,)]


@pytest.mark.parametrize("statement", ["SET python_enable_replacements = true", "RESET python_enable_replacements"])
def test_turning_replacement_scans_on_while_deferring_is_refused(con, statement):
    with pytest.raises(duckdb.InvalidInputException, match="turn python_defer_relation_binds off first"):
        con.execute(statement)


def test_replacement_scans_come_back_once_deferral_is_off(con):
    con.execute("SET python_defer_relation_binds = false")
    con.execute("SET python_enable_replacements = true")
    assert not _seam.bool_setting(con, "python_defer_relation_binds")


def test_a_misspelled_column_raises_at_the_first_read(base):
    rel = base.filter(col("b") > lit(0))
    with pytest.raises(duckdb.BinderException, match='"b" not found'):
        rel.columns  # noqa: B018


def test_a_warning_about_a_string_value_reads_the_columns_only_when_it_has_one(base, binds):
    base.filter(col("a") == lit("a"))
    assert binds == []
    with pytest.warns(UserWarning, match="'a' is used as a string value"):
        base.filter(col("a") == "a")


def test_reading_every_step_from_the_top_binds_each_once_more_at_most(base, binds):
    steps = [base]
    for i in range(20):
        steps.append(steps[-1].filter(col("a") > lit(i - 100)))
    for step in reversed(steps[1:]):
        assert step.columns == ["a"]
    assert len(binds) <= len(steps)


def test_a_chain_deeper_than_the_binder_takes_whole_binds_a_step_at_a_time(base):
    rel = base
    for _ in range(1100):
        rel = rel.filter(col("a") > lit(0))
    assert rel.columns == ["a"]


def test_a_deferred_step_sees_a_table_altered_after_it_was_read(con):
    con.execute("CREATE TABLE t AS SELECT 1 AS a")
    step = con.table("t").filter(col("a") > lit(0))
    assert step.columns == ["a"]
    con.execute("DROP TABLE t; CREATE TABLE t AS SELECT 1 AS a, 'x' AS b")
    top = step.union(step)
    assert (top.columns, step.columns, top.fetchall()) == (["a", "b"], ["a", "b"], [(1, "x"), (1, "x")])


def test_a_chain_read_after_a_table_changed_binds_once(con, binds):
    con.execute("CREATE TABLE t AS SELECT 1 AS a")
    top = con.table("t").filter(col("a") > lit(0)).order(col("a")).limit(5)
    assert top.columns == ["a"]
    con.execute("ALTER TABLE t ADD COLUMN b INTEGER")
    binds.clear()
    assert top.columns == ["a", "b"]
    assert len(binds) == 1


def test_a_step_below_a_whole_bind_binds_whole_again_after_a_table_changed(con, binds):
    con.execute("CREATE TABLE t AS SELECT 1 AS a")
    middle = con.table("t").filter(col("a") > lit(0)).order(col("a"))
    top = middle.limit(5).offset(0)
    assert (top.columns, middle.columns) == (["a"], ["a"])
    con.execute("ALTER TABLE t ADD COLUMN b INTEGER")
    binds.clear()
    assert middle.columns == ["a", "b"]
    assert len(binds) == 1


def built_over_a_frame_variable(connection):
    df = pd.DataFrame({"a": [1, 2, 3]})  # noqa: F841
    return connection.sql("SELECT a, a * 10 AS b FROM df").filter(col("a") > lit(1))


def test_a_scan_of_a_frame_variable_reads_what_it_captured_after_a_refresh_while_deferring():
    connection = duckdb.connect()
    top = built_over_a_frame_variable(connection)
    connection.execute("SET python_enable_replacements = false")
    connection.execute("SET python_defer_relation_binds = true")
    connection.execute("CREATE TABLE df AS SELECT 'x' AS other")
    assert top.columns == ["a", "b"]
    assert top.fetchall() == [(2, 20), (3, 30)]


def test_a_deferred_step_returns_a_query_result(base):
    assert base.filter(col("a") > lit(0)).set_alias("x")._return_type == "query_result"


def test_threads_reading_one_deferred_relation_find_its_columns_or_a_busy_connection(con):
    rel = con.sql("SELECT 1 AS a, 'x' AS b")
    for _ in range(50):
        rel = rel.filter(col("a") > lit(0))
    found = []
    barrier = threading.Barrier(4)

    def read():
        barrier.wait()
        try:
            found.append(rel.columns)
        except duckdb.ResourceInUseException:
            found.append("busy")

    threads = [threading.Thread(target=read) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(found) == 4
    assert {repr(columns) for columns in found} <= {repr(["a", "b"]), repr("busy")}
    assert rel.columns == ["a", "b"]


def test_a_step_built_while_another_thread_defers_has_its_own_columns():
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    stop = threading.Event()
    wrong = []

    def deferring_steps():
        rel = deferring().sql("SELECT 1 AS a")
        while not stop.is_set():
            rel.filter(col("a") > lit(0)).limit(1)

    def eager_steps():
        base = duckdb.connect().sql("SELECT 1 AS a")
        try:
            for _ in range(300):
                columns = base.project("a, (SELECT 2 FROM range(1)) AS y").columns
                if columns != ["a", "y"]:
                    wrong.append(columns)
        finally:
            stop.set()

    try:
        threads = [threading.Thread(target=deferring_steps) for _ in range(2)] + [threading.Thread(target=eager_steps)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(interval)
    assert wrong == []
