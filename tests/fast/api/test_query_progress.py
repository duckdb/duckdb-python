import contextlib
import platform
import subprocess
import sys
import threading
import time

import pytest

import duckdb


class TestQueryProgress:
    @pytest.mark.xfail(
        condition=platform.system() == "Emscripten",
        reason="threads not allowed on Emscripten",
    )
    def test_query_progress(self, reraise):
        conn = duckdb.connect()
        conn.sql("set enable_progress_bar_print=false")
        conn.sql("set progress_bar_time=0")
        conn.sql("create table t as (select range as n from range(10000000))")

        def thread_target() -> None:
            # run a very slow query which hopefully isn't too memory intensive.
            with reraise, contextlib.suppress(duckdb.InterruptException):
                conn.execute("select max(sha1(n::varchar)) from t").fetchall()

        thread = threading.Thread(target=thread_target)
        thread.start()

        # monitor the query running in the thread, wait for progress > 0
        # the 'for/else' is just so the test times out after 5 seconds if the
        # query never progresses.  This will also fail if the query is too
        # quick as it will be back at -1 as soon as the query is finished.

        for _ in range(500):
            assert thread.is_alive(), "query finished too quick"
            if (qp1 := conn.query_progress()) > 0:
                break
            time.sleep(0.01)
        else:
            pytest.fail("query start timeout")

        # keep monitoring and wait for the progress to increase
        for _ in range(500):
            assert thread.is_alive(), "query finished too quick"
            if (qp2 := conn.query_progress()) > qp1:
                break
            time.sleep(0.01)
        else:
            pytest.fail("query progress timeout")

        # check that progress numbers are sensible
        assert 100 >= qp2 > qp1 > 0

        # kill the query to reduce CPU usage.
        conn.interrupt()
        thread.join()

    def test_query_progress_closed_connection(self):
        conn = duckdb.connect()
        conn.close()
        with pytest.raises(duckdb.ConnectionException):
            conn.query_progress()


_MAIN_STATE = """
import sys
import types

state = sys.argv[1]
if state == "none":
    sys.modules["__main__"] = None
elif state == "without_file":
    sys.modules["__main__"] = types.ModuleType("__main__")
else:
    del sys.modules["__main__"]
sys.path[:0] = sys.argv[2:]
import duckdb

print("enabled", duckdb.connect().execute("SELECT current_setting('enable_progress_bar')").fetchone()[0])
print("main", "__main__" in sys.modules)
"""


@pytest.mark.parametrize(
    ("state", "stray_main_on_path", "expected"),
    [
        ("removed", False, ["enabled False", "main False"]),
        ("removed", True, ["enabled False", "main False"]),
        ("none", False, ["enabled False", "main True"]),
        ("without_file", False, ["enabled True", "main True"]),
    ],
)
def test_main_module_state_at_import(tmp_path, state, stray_main_on_path, expected):
    # Some hosts, such as the Azure Functions worker, remove __main__ from sys.modules; the client must neither fail
    # to import nor run a __main__.py found on sys.path, and treats a missing or None entry as not interactive.
    (tmp_path / "__main__.py").write_text("print('stray main ran')\n")
    path = [str(tmp_path)] if stray_main_on_path else []
    child = subprocess.run(
        [sys.executable, "-c", _MAIN_STATE, state, *path], capture_output=True, text=True, timeout=60, check=False
    )
    assert child.returncode == 0, child.stderr
    reported = [line for line in child.stdout.splitlines() if line.startswith(("enabled", "main", "stray"))]
    assert reported == expected
