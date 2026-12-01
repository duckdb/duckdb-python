import sys

import pytest

from duckdb.query_graph import __main__ as query_graph


@pytest.mark.parametrize("options", [[], ["--out", "report.html"]])
def test_query_graph_requires_profile_input(monkeypatch, capsys, options):
    monkeypatch.setattr(sys, "argv", ["query_graph", *options])

    with pytest.raises(SystemExit) as error:
        query_graph.main()

    assert error.value.code == 2
    assert "the following arguments are required: --profile_input" in capsys.readouterr().err
