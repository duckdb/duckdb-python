import contextlib
import itertools
import platform
import subprocess
import sys
import threading

import pytest

import duckdb


class TestQueryProgress:
    @pytest.mark.xfail(
        condition=platform.system() == "Emscripten",
        reason="threads not allowed on Emscripten",
    )
    @pytest.mark.timeout(60)
    def test_query_progress(self, reraise):
        conn = duckdb.connect()
        # One thread runs the whole query, so the query stands still while paced() waits for the test.
        conn.sql("set threads=1")
        conn.sql("set enable_progress_bar_print=false")
        conn.sql("set progress_bar_time=0")
        conn.sql("create table t as (select range as n from range(1000000))")
        paused = threading.Semaphore(0)
        resume = threading.Semaphore(0)
        released = threading.Event()
        calls = itertools.count(1)

        def paced(n: int) -> int:
            if next(calls) % 2048 == 0 and not released.is_set():
                paused.release()
                resume.acquire()
            return n

        conn.create_function("paced", paced, ["BIGINT"], "BIGINT")

        def thread_target() -> None:
            with reraise, contextlib.suppress(duckdb.InterruptException):
                conn.execute("select max(paced(n)) from t").fetchall()

        def progress_at_next_pause() -> float:
            while not paused.acquire(timeout=0.1):
                assert thread.is_alive(), "the query ended before its progress rose twice"
            progress = conn.query_progress()
            resume.release()
            return progress

        thread = threading.Thread(target=thread_target)
        thread.start()
        try:
            while (qp1 := progress_at_next_pause()) <= 0:
                pass
            while (qp2 := progress_at_next_pause()) <= qp1:
                pass
            assert 100 >= qp2 > qp1 > 0
        finally:
            conn.interrupt()
            released.set()
            resume.release()
            thread.join()
            conn.close()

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
