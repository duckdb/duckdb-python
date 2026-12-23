import os

import pytest

import duckdb


@pytest.mark.skipif(
    not os.getenv("DUCKDB_PYTHON_TEST_EXTENSION_REQUIRED"),
    reason="DUCKDB_PYTHON_TEST_EXTENSION_REQUIRED is not set",
)
def test_sqltype_while_connected(require):
    # Both extensions are loaded in the same database.
    with require("httpfs", ":memory:quack_sqltype") as server, require("quack", ":memory:quack_sqltype") as con:
        uri = server.execute("SELECT listen_uri FROM quack_serve('quack:localhost:0', token => 'test')").fetchone()[0]
        con.execute(f"ATTACH '{uri}' AS remote_db (TYPE quack, TOKEN 'test')")
        con.execute("CREATE TYPE local_enum AS ENUM ('a', 'b')")
        local_type = con.sqltype("local_enum")
        names = ["INTEGER", "  INTEGER ", "DECIMAL(18,6)", "STRUCT(a INTEGER)", "INTEGER[]", "NULL"]
        expected = [con.sqltype(name) for name in names]

        con.execute("CONNECT remote_db")
        assert [con.sqltype(name) for name in names] == expected
        with pytest.raises(duckdb.InvalidInputException, match="not a built-in type"):
            con.sqltype("local_enum")
        with pytest.raises(duckdb.InvalidInputException):
            con.sqltype("  ")
        con.execute("DISCONNECT")
        assert con.sqltype("local_enum") == local_type
