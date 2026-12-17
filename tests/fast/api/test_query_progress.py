import contextlib
import itertools
import subprocess
import sys
import threading

import pytest

import duckdb


class TestQueryProgress:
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


_JUPYTER_KERNEL = """
import sys
import types

shown = []
ipython = types.ModuleType("IPython")


class Shell:
    config = {"IPKernelApp": {}}


ipython.get_ipython = Shell
display = types.ModuleType("IPython.display")
# Stands in for the ipywidgets registry, which keeps every widget until it is closed, so none is freed by the engine.
display.display = shown.append
ipython.display = display
widgets = types.ModuleType("ipywidgets")


class FloatProgress:
    def __init__(self, **kwargs):
        self.layout = types.SimpleNamespace(width=None)
        self.value = None


widgets.FloatProgress = FloatProgress
sys.modules.update({"IPython": ipython, "IPython.display": display, "ipywidgets": widgets})
import duckdb

con = duckdb.connect()
print("enabled", con.execute("SELECT current_setting('enable_progress_bar')").fetchone()[0])
con.execute("SET progress_bar_time = 0")
con.execute("SELECT sum(a.range * b.range) FROM range(1000000) a, range(4) b").fetchall()
print("shown", [type(widget).__name__ for widget in shown])
"""


def _reported(stdout: str) -> list[str]:
    # The editable build prints its own lines in a child process
    return [
        line
        for line in stdout.splitlines()
        if line.startswith(("enabled", "cursor", "after set", "after reset", "refused"))
    ]


_READ_AND_SET = """
import duckdb

con = duckdb.connect()
print("enabled", con.execute("SELECT current_setting('enable_progress_bar')").fetchone()[0])
print("cursor", con.cursor().execute("SELECT current_setting('enable_progress_bar')").fetchone()[0])
con.execute("SET enable_progress_bar = false")
print("after set", con.execute("SELECT current_setting('enable_progress_bar')").fetchone()[0])
con.execute("RESET enable_progress_bar")
print("after reset", con.execute("SELECT current_setting('enable_progress_bar')").fetchone()[0])
"""


def test_an_interactive_session_enables_the_progress_bar(tmp_path):
    # The client treats a __main__ without __file__ as an interactive session, so a child run from -c is one and a
    # child run from a script is not. The value is the session's own: a cursor, which gets no default, reads the
    # engine's default, and a RESET returns to it.
    interactive = subprocess.run(
        [sys.executable, "-c", _READ_AND_SET], capture_output=True, text=True, timeout=60, check=False
    )
    assert interactive.returncode == 0, interactive.stderr
    assert _reported(interactive.stdout) == ["enabled True", "cursor False", "after set False", "after reset False"]

    script = tmp_path / "script.py"
    script.write_text(_READ_AND_SET)
    plain = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60, check=False)
    assert plain.returncode == 0, plain.stderr
    assert _reported(plain.stdout) == ["enabled False", "cursor False", "after set False", "after reset False"]


_KERNEL_WITHOUT_IPYWIDGETS = """
import sys
import types

ipython = types.ModuleType("IPython")


class Shell:
    config = {"IPKernelApp": {}}


ipython.get_ipython = Shell
sys.modules.update({"IPython": ipython, "ipywidgets": None})
import duckdb

con = duckdb.connect()
print("enabled", con.execute("SELECT current_setting('enable_progress_bar')").fetchone()[0])
try:
    con.execute("SET enable_progress_bar = true")
except duckdb.InvalidInputException as error:
    print("refused", str(error))
"""


def test_a_jupyter_kernel_without_ipywidgets_refuses_the_progress_bar():
    child = subprocess.run(
        [sys.executable, "-c", _KERNEL_WITHOUT_IPYWIDGETS], capture_output=True, text=True, timeout=60, check=False
    )
    assert child.returncode == 0, child.stderr
    lines = _reported(child.stdout)
    assert len(lines) == 2
    assert lines[0] == "enabled False"
    assert lines[1].startswith("refused")
    assert "required package 'ipywidgets' is missing" in lines[1]


def test_a_jupyter_kernel_shows_the_progress_bar_as_a_widget():
    # The client detects a kernel at import, from a __main__ without __file__ and the shell's config.
    child = subprocess.run(
        [sys.executable, "-c", _JUPYTER_KERNEL], capture_output=True, text=True, timeout=60, check=False
    )
    assert child.returncode == 0, child.stderr
    # Read before the SET of progress_bar_time, which switches the bar on by itself
    assert "enabled True" in child.stdout.splitlines(), child.stdout
    assert "shown ['FloatProgress']" in child.stdout.splitlines(), child.stdout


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
