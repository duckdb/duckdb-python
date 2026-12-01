import sys
from unittest.mock import Mock

import pytest

from duckdb.query_graph import __main__ as query_graph


@pytest.mark.parametrize(
    ("options", "opens_browser"),
    [((), True), (("--open",), True), (("--no-open",), False)],
)
def test_query_graph_browser_option(monkeypatch, tmp_path, options, opens_browser):
    source = str(tmp_path / "profile.json")
    output = tmp_path / "profile.html"
    profile = Mock()
    profiling_info = Mock(return_value=profile)
    open_browser = Mock()
    monkeypatch.setattr(query_graph, "ProfilingInfo", profiling_info)
    monkeypatch.setattr(query_graph.webbrowser, "open", open_browser)
    monkeypatch.setattr(sys, "argv", ["query_graph", "--profile_input", source, *options])

    query_graph.main()

    profiling_info.assert_called_once_with(from_file=source)
    profile.to_html.assert_called_once_with(output_file=str(output))
    if opens_browser:
        open_browser.assert_called_once_with(output.as_uri(), new=2)
    else:
        open_browser.assert_not_called()
