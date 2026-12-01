import json

import pytest

import duckdb
from duckdb.query_graph import ProfilingInfo


@pytest.fixture(scope="session")
def profiling_connection():
    con = duckdb.connect()
    con.enable_profiling()
    con.execute("SELECT 42;").fetchall()
    yield con
    con.close()


class TestProfiler:
    def test_profiler_matches_expected_format(self, profiling_connection, tmp_path_factory):
        # Test String returned
        profiling_info = ProfilingInfo(profiling_connection)
        profiling_info_json = profiling_info.to_json()
        assert isinstance(profiling_info_json, str)

        # Test expected metrics are there and profiling is json loadable. The profiling output is now grouped
        # into top-level sections (the flat per-metric keys moved underneath these, e.g. latency -> query.total_time,
        # total_bytes_read -> io.total_bytes_read, system_peak_buffer_memory -> system.peak_buffer_memory).
        profiling_dict = profiling_info.to_pydict()
        expected_keys = {
            "query",
            "system",
            "io",
            "operator",
            "optimizer",
            "physical_planner",
            "planner",
            # `parser` was dropped as a top-level profiling section in duckdb >= v1.6.0-dev10062.
        }
        assert expected_keys.issubset(profiling_dict.keys())

    def test_profiler_html_output(self, profiling_connection, tmp_path):
        profiling_info = ProfilingInfo(profiling_connection)
        output = tmp_path / "profiler_output.html"
        profiling_info.to_html(output_file=str(output))

        html = output.read_text(encoding="utf8")
        assert "SELECT 42" in html
        assert "<b>PROJECTION</b>" in html
        assert "Execution Time (s)" in html
        total_time = profiling_info.to_pydict()["query"]["total_time"]
        assert f'<div class="metric-value">{total_time:.4f}</div>' in html

    def test_saved_flat_profile_html_output(self, tmp_path):
        source = tmp_path / "profile.json"
        source.write_text(
            json.dumps(
                {
                    "query_name": "SELECT 1",
                    "latency": 0.0,
                    "cpu_time": 0.0,
                    "children": [
                        {
                            "operator_type": "PROJECTION",
                            "operator_timing": 0.0,
                            "operator_cardinality": 1,
                            "result_set_size": 4,
                            "extra_info": {},
                            "children": [],
                        }
                    ],
                }
            ),
            encoding="utf8",
        )
        output = tmp_path / "profile.html"
        ProfilingInfo(from_file=str(source)).to_html(output_file=str(output))

        html = output.read_text(encoding="utf8")
        assert "SELECT 1" in html
        assert "<b>PROJECTION</b>" in html
