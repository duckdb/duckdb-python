import importlib.util
import subprocess
import sys
from textwrap import dedent

import pytest


def test_mypy_relation_pl_and_show(tmp_path):
    if importlib.util.find_spec("mypy") is None or importlib.util.find_spec("polars") is None:
        pytest.skip("needs mypy and polars")

    snippet = tmp_path / "calls.py"
    snippet.write_text(
        dedent(
            """\
            from typing import SupportsIndex, assert_type

            import polars as pl
            from duckdb import DuckDBPyRelation

            class IntOnly:
                def __int__(self) -> int:
                    return 10

            def check(rel: DuckDBPyRelation, lazy: bool, limit: SupportsIndex) -> None:
                assert_type(rel.pl(), pl.DataFrame)
                assert_type(rel.pl(1024, lazy=False), pl.DataFrame)
                assert_type(rel.pl(batch_size=1024, lazy=True), pl.LazyFrame)
                assert_type(rel.pl(lazy=lazy), pl.DataFrame | pl.LazyFrame)

                rel.show(max_width=limit, max_rows=limit, max_col_width=limit)
                rel.show(max_width=None, max_rows=None, max_col_width=None)
                rel.show(max_rows=IntOnly())  # type: ignore[arg-type]
            """
        )
    )
    flags = ["--strict", "--no-incremental", "--follow-imports=silent", "--cache-dir", str(tmp_path / "cache")]
    checked = subprocess.run(
        [sys.executable, "-I", "-m", "mypy", str(snippet), *flags],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
