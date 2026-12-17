"""Relational-API expression construction. Informational, out of the binding gate. See benchmarks/README.md.

This is expression *construction* (ColumnExpression / ConstantExpression / operator overloads), not the
binding-pressure surface the rest of the suite targets. Kept because it carries a real signal (a measured ~35%
construction delta at the cutover), but never part of the gate.

The relation chain builds 61 steps with `python_defer_relation_binds` off and on, alone and with a read of its columns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pytest

import duckdb
from duckdb import ColumnExpression as col
from duckdb import ConstantExpression as lit
from duckdb import FunctionExpression as fn

if TYPE_CHECKING:
    from pytest_codspeed import BenchmarkFixture

pytestmark = pytest.mark.informational


def test_expr_many(benchmark: BenchmarkFixture) -> None:
    def run() -> int:
        out = []
        for i in range(2000):
            col = duckdb.ColumnExpression(f"col_{i}")
            const = duckdb.ConstantExpression(i)
            out.append(((col + const) * duckdb.ConstantExpression(2)).alias(f"a{i}"))
        return len(out)

    benchmark(run)


def _chain(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
    rel = con.sql("SELECT range AS a, range % 7 AS g FROM range(1000)")
    for i in range(20):
        rel = rel.filter(col("a") > lit(i)).project(col("a"), col("g"), (col("a") + lit(i)).alias(f"c{i}"))
        rel = rel.project(col("a"), col("g"))
    return rel.aggregate([col("g"), fn("sum", col("a")).alias("s")], col("g"))


@pytest.mark.parametrize("defer", ["false", "true"], ids=["bind_at_build", "bind_at_read"])
@pytest.mark.parametrize("read", ["build", "columns"])
def test_relation_chain(
    benchmark: BenchmarkFixture, con: duckdb.DuckDBPyConnection, defer: str, read: Literal["build", "columns"]
) -> None:
    con.execute("SET python_enable_replacements = false")
    con.execute(f"SET python_defer_relation_binds = {defer}")

    def run() -> object:
        rel = _chain(con)
        return rel.columns if read == "columns" else rel

    run()
    benchmark(run)
