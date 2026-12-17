import gzip
import http.server
import math
import threading
import time

import pytest

import duckdb

read_csv = pytest.importorskip("pyarrow.csv").read_csv
requests = pytest.importorskip("requests")
requests_adapters = pytest.importorskip("requests.adapters")
urllib3_util = pytest.importorskip("urllib3.util")
np = pytest.importorskip("numpy")


def group_by_q1(con):
    con.execute("CREATE TABLE ans AS SELECT id1, sum(v1) AS v1 FROM x GROUP BY id1")
    res = con.execute("SELECT COUNT(*), sum(v1)::varchar AS v1 FROM ans").fetchall()
    assert res == [(96, "28498857")]
    con.execute("DROP TABLE ans")


def group_by_q2(con):
    con.execute("CREATE TABLE ans AS SELECT id1, id2, sum(v1) AS v1 FROM x GROUP BY id1, id2;")
    res = con.execute("SELECT count(*), sum(v1) AS v1 FROM ans;").fetchall()
    assert res == [(9216, 28498857)]
    con.execute("DROP TABLE ans")


def group_by_q3(con):
    con.execute("CREATE TABLE ans AS SELECT id3, sum(v1) AS v1, avg(v3) AS v3 FROM x GROUP BY id3;")
    res = con.execute("SELECT COUNT(*), sum(v1) AS v1, sum(v3) AS v3 FROM ans;").fetchall()
    assert res[0][0] == 95001
    assert res[0][1] == 28498857
    assert math.floor(res[0][2]) == 4749467
    con.execute("DROP TABLE ans")


def group_by_q4(con):
    con.execute("CREATE TABLE ans AS SELECT id4, avg(v1) AS v1, avg(v2) AS v2, avg(v3) AS v3 FROM x GROUP BY id4;")
    res = con.execute("SELECT COUNT(*), sum(v1) AS v1, sum(v2) AS v2, sum(v3) AS v3 FROM ans").fetchall()
    assert res[0][0] == 96
    assert math.floor(res[0][1]) == 287
    assert math.floor(res[0][2]) == 767
    assert math.floor(res[0][3]) == 4799
    con.execute("DROP TABLE ans")


def group_by_q5(con):
    con.execute("CREATE TABLE ans AS SELECT id6, sum(v1) AS v1, sum(v2) AS v2, sum(v3) AS v3 FROM x GROUP BY id6;")
    res = con.execute("SELECT COUNT(*), sum(v1) AS v1, sum(v2) AS v2, sum(v3) AS v3 FROM ans").fetchall()
    assert res[0][0] == 95001
    assert res[0][1] == 28498857
    assert res[0][2] == 75988394
    assert math.floor(res[0][3]) == 474969574
    con.execute("DROP TABLE ans")


def group_by_q6(con):
    con.execute(
        "CREATE TABLE ans AS SELECT id4, id5, quantile_cont(v3, 0.5) AS median_v3, stddev(v3) AS sd_v3 FROM x GROUP BY id4, id5;"  # noqa: E501
    )
    res = con.execute("SELECT COUNT(*), sum(median_v3) AS median_v3, sum(sd_v3) AS sd_v3 FROM ans").fetchall()
    assert res[0][0] == 9216
    assert math.floor(res[0][1]) == 460771
    assert math.floor(res[0][2]) == 266006
    con.execute("DROP TABLE ans")


def group_by_q7(con):
    con.execute("CREATE TABLE ans AS SELECT id3, max(v1)-min(v2) AS range_v1_v2 FROM x GROUP BY id3;")
    res = con.execute("SELECT count(*), sum(range_v1_v2) AS range_v1_v2 FROM ans;").fetchall()
    assert res[0][0] == 95001
    assert res[0][1] == 379850
    con.execute("DROP TABLE ans")


def group_by_q8(con):
    con.execute(
        "CREATE TABLE ans AS SELECT id6, v3 AS largest2_v3 FROM (SELECT id6, v3, row_number() OVER (PARTITION BY id6 ORDER BY v3 DESC) AS order_v3 FROM x WHERE v3 IS NOT NULL) sub_query WHERE order_v3 <= 2"  # noqa: E501
    )
    res = con.execute("SELECT count(*), sum(largest2_v3) AS largest2_v3 FROM ans").fetchall()
    assert res[0][0] == 190002
    assert math.floor(res[0][1]) == 18700554
    con.execute("DROP TABLE ans")


def group_by_q9(con):
    con.execute("CREATE TABLE ans AS SELECT id2, id4, pow(corr(v1, v2), 2) AS r2 FROM x GROUP BY id2, id4;")
    res = con.execute("SELECT count(*), sum(r2) AS r2 FROM ans").fetchall()
    assert res[0][0] == 9216
    assert math.floor(res[0][1]) == 9
    con.execute("DROP TABLE ans")


def group_by_q10(con):
    con.execute(
        "CREATE TABLE ans AS SELECT id1, id2, id3, id4, id5, id6, sum(v3) AS v3, count(*) AS count FROM x GROUP BY id1, id2, id3, id4, id5, id6;"  # noqa: E501
    )
    res = con.execute("SELECT sum(v3) AS v3, sum(count) AS count FROM ans;").fetchall()
    assert math.floor(res[0][0]) == 474969574
    assert res[0][1] == 10000000
    con.execute("DROP TABLE ans")


def join_by_q1(con):
    con.execute("CREATE TABLE ans AS SELECT x.*, small.id4 AS small_id4, v2 FROM x JOIN small USING (id1);")
    res = con.execute("SELECT COUNT(*), SUM(v1) AS v1, SUM(v2) AS v2 FROM ans;").fetchall()
    assert res[0][0] == 8998860
    assert math.floor(res[0][1]) == 450015153
    assert math.floor(res[0][2]) == 347720187
    con.execute("DROP TABLE ans")


def join_by_q2(con):
    con.execute(
        "CREATE TABLE ans AS SELECT x.*, medium.id1 AS medium_id1, medium.id4 AS medium_id4, medium.id5 AS medium_id5, v2 FROM x JOIN medium USING (id2);"  # noqa: E501
    )
    res = con.execute("SELECT COUNT(*), SUM(v1) AS v1, SUM(v2) AS v2 FROM ans;").fetchall()
    assert res[0][0] == 8998412
    assert math.floor(res[0][1]) == 449954076
    assert math.floor(res[0][2]) == 449999844
    con.execute("DROP TABLE ans")


def join_by_q3(con):
    con.execute(
        "CREATE TABLE ans AS SELECT x.*, medium.id1 AS medium_id1, medium.id4 AS medium_id4, medium.id5 AS medium_id5, v2 FROM x LEFT JOIN medium USING (id2);"  # noqa: E501
    )
    res = con.execute("SELECT COUNT(*), SUM(v1) AS v1, SUM(v2) AS v2 FROM ans;").fetchall()
    assert res[0][0] == 10000000
    assert math.floor(res[0][1]) == 500043740
    assert math.floor(res[0][2]) == 449999844
    con.execute("DROP TABLE ans")


def join_by_q4(con):
    con.execute(
        "CREATE TABLE ans AS SELECT x.*, medium.id1 AS medium_id1, medium.id2 AS medium_id2, medium.id4 AS medium_id4, v2 FROM x JOIN medium USING (id5);"  # noqa: E501
    )
    res = con.execute("SELECT COUNT(*), SUM(v1) AS v1, SUM(v2) AS v2 FROM ans;").fetchall()
    assert res[0][0] == 8998412
    assert math.floor(res[0][1]) == 449954076
    assert math.floor(res[0][2]) == 449999844
    con.execute("DROP TABLE ans")


def join_by_q5(con):
    con.execute(
        "CREATE TABLE ans AS SELECT x.*, big.id1 AS big_id1, big.id2 AS big_id2, big.id4 AS big_id4, big.id5 AS big_id5, big.id6 AS big_id6, v2 FROM x JOIN big USING (id3);"  # noqa: E501
    )
    res = con.execute("SELECT COUNT(*), SUM(v1) AS v1, SUM(v2) AS v2 FROM ans;").fetchall()
    assert res[0][0] == 9000000
    assert math.floor(res[0][1]) == 450032091
    assert math.floor(res[0][2]) == 449860428
    con.execute("DROP TABLE ans")


class TestH2OAIArrow:
    @pytest.mark.parametrize(
        "function",
        [
            group_by_q1,
            group_by_q2,
            group_by_q3,
            group_by_q4,
            group_by_q5,
            group_by_q6,
            group_by_q7,
            group_by_q8,
            group_by_q9,
            group_by_q10,
        ],
    )
    @pytest.mark.parametrize("threads", [1, 4])
    @pytest.mark.usefixtures("group_by_data")
    def test_group_by(self, threads, function, group_by_data):
        group_by_data.execute(f"PRAGMA threads={threads}")
        function(group_by_data)

    @pytest.mark.parametrize("threads", [1, 4])
    @pytest.mark.parametrize(
        "function",
        [
            join_by_q1,
            join_by_q2,
            join_by_q3,
            join_by_q4,
            join_by_q5,
        ],
    )
    @pytest.mark.usefixtures("large_data")
    def test_join(self, threads, function, large_data):
        large_data.execute(f"PRAGMA threads={threads}")

        function(large_data)


DOWNLOAD_ATTEMPTS = 3


def _download(session, url, filepath, *, report, sleep=time.sleep) -> None:
    """Save the gzip file at `url` as `filepath`, byte for byte, fetching it again when what arrives is not gzip.

    `report` is told what arrived each time it was not the file, so a run that recovers still shows it.
    """
    for attempt in range(DOWNLOAD_ATTEMPTS):
        with session.get(url, stream=True, timeout=(30, 60)) as r:
            r.raise_for_status()
            with filepath.open("wb") as f:
                # Undecoded: under a Content-Encoding of gzip, requests would unpack the file into its CSV text.
                for chunk in r.raw.stream(1 << 20, decode_content=False):
                    f.write(chunk)
            with filepath.open("rb") as f:
                start = f.read(64)
            if start.startswith(b"\x1f\x8b"):
                return
            arrived = (
                f"status {r.status_code}, {filepath.stat().st_size} bytes starting with {start!r}, "
                f"headers {dict(r.headers)}"
            )
        report(f"{url} did not arrive as a gzip file (attempt {attempt + 1} of {DOWNLOAD_ATTEMPTS}): {arrived}")
        if attempt + 1 < DOWNLOAD_ATTEMPTS:
            sleep(2**attempt)
    msg = f"{url} did not arrive as a gzip file in {DOWNLOAD_ATTEMPTS} attempts; the last one: {arrived}"
    raise RuntimeError(msg)


@pytest.fixture(scope="module")
def arrow_dataset_register(request, tmp_path_factory):
    """Single fixture to download files and register them on the given connection."""
    session = requests.Session()
    retries = urllib3_util.Retry(
        allowed_methods={"GET"},  # only retry on GETs (all we do)
        total=None,  # disable to make the below take effect
        redirect=10,  # Don't follow more than 10 redirects in a row
        connect=6,  # retry up to 6 times on connection errors
        read=6,  # retry up to 6 times on read errors
        status=6,  # retry up to 6 times on status errors (see forcelist below)
        status_forcelist=[429, *list(range(500, 512))],
        other=0,  # whatever else may cause an error should break
        backoff_factor=2,  # [0s, 4s, 8s, 16s, 32s, 64s] outlasts a CI runner losing DNS for a minute
        raise_on_redirect=True,  # raise exception when redirect error retries are exhausted
        raise_on_status=True,  # raise exception when status error retries are exhausted
        respect_retry_after_header=True,  # respect Retry-After headers
    )
    session.mount("https://", requests_adapters.HTTPAdapter(max_retries=retries))
    # Per worker under xdist, so parallel workers never read each other's partial downloads.
    data_dir = tmp_path_factory.mktemp("h2oai")
    saved_filepaths = set()

    capture = request.config.pluginmanager.getplugin("capturemanager")

    def _report(message) -> None:
        # Past pytest's capture, which would show the line only if the test then fails.
        with capture.global_and_fixture_disabled():
            print(f"\n{message}", flush=True)

    def _register(url, filename, con, tablename) -> None:
        filepath = data_dir / filename
        # Recorded before the body streams, so a download that breaks halfway is still removed at teardown.
        saved_filepaths.add(filepath)
        _download(session, url, filepath, report=_report)
        con.register(tablename, read_csv(filepath))

    yield _register

    for filepath in saved_filepaths:
        filepath.unlink(missing_ok=True)
    session.close()


@pytest.fixture(scope="module")
def large_data(arrow_dataset_register):
    con = duckdb.connect()
    arrow_dataset_register(
        "https://github.com/duckdb/duckdb-data/releases/download/v1.0/J1_1e7_NA_0_0.csv.gz",
        "J1_1e7_NA_0_0.csv.gz",
        con,
        "x",
    )
    arrow_dataset_register(
        "https://github.com/duckdb/duckdb-data/releases/download/v1.0/J1_1e7_1e1_0_0.csv.gz",
        "J1_1e7_1e1_0_0.csv.gz",
        con,
        "small",
    )
    arrow_dataset_register(
        "https://github.com/duckdb/duckdb-data/releases/download/v1.0/J1_1e7_1e4_0_0.csv.gz",
        "J1_1e7_1e4_0_0.csv.gz",
        con,
        "medium",
    )
    arrow_dataset_register(
        "https://github.com/duckdb/duckdb-data/releases/download/v1.0/J1_1e7_1e7_0_0.csv.gz",
        "J1_1e7_1e7_0_0.csv.gz",
        con,
        "big",
    )
    yield con
    con.close()


@pytest.fixture(scope="module")
def group_by_data(arrow_dataset_register):
    con = duckdb.connect()
    arrow_dataset_register(
        "https://github.com/duckdb/duckdb-data/releases/download/v1.0/G1_1e7_1e2_5_0.csv.gz",
        "G1_1e7_1e2_5_0.csv.gz",
        con,
        "x",
    )
    yield con
    con.close()


@pytest.fixture
def serve_bodies():
    """A local server that answers each GET with the next of the given bodies, the last one from then on."""
    servers = []

    def _serve(bodies, headers=()):
        requested = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = bodies[min(len(requested), len(bodies) - 1)]
                requested.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                for name, value in headers:
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/data.csv.gz", requested

    yield _serve

    for server in servers:
        server.shutdown()
        server.server_close()


class TestDownload:
    def test_a_body_that_is_not_gzip_is_fetched_again(self, serve_bodies, tmp_path):
        data = gzip.compress(b"a\n1\n")
        url, requested = serve_bodies([b"<html>busy</html>", data])
        reports, sleeps = [], []
        with requests.Session() as session:
            _download(session, url, tmp_path / "data.csv.gz", report=reports.append, sleep=sleeps.append)
        assert (tmp_path / "data.csv.gz").read_bytes() == data
        assert len(requested) == 2
        assert sleeps == [1]
        assert len(reports) == 1
        assert "status 200, 17 bytes starting with b'<html>busy</html>'" in reports[0]

    def test_a_body_that_never_arrives_as_gzip_raises_what_arrived(self, serve_bodies, tmp_path):
        url, requested = serve_bodies([b"a,b\n1,2\n"])
        reports, sleeps = [], []
        with requests.Session() as session, pytest.raises(RuntimeError) as error:
            _download(session, url, tmp_path / "data.csv.gz", report=reports.append, sleep=sleeps.append)
        assert len(requested) == DOWNLOAD_ATTEMPTS
        assert sleeps == [1, 2]
        assert len(reports) == DOWNLOAD_ATTEMPTS
        message = str(error.value)
        assert message.startswith(f"{url} did not arrive as a gzip file in {DOWNLOAD_ATTEMPTS} attempts")
        assert "status 200, 8 bytes starting with b'a,b\\n1,2\\n'" in message
        assert "Content-Length" in message

    @pytest.mark.parametrize("headers", [(), (("Content-Encoding", "gzip"),)], ids=["plain", "content_encoding_gzip"])
    def test_a_gzip_body_is_saved_byte_for_byte(self, serve_bodies, tmp_path, headers):
        data = gzip.compress(b"a\n1\n")
        url, requested = serve_bodies([data], headers)
        reports, sleeps = [], []
        with requests.Session() as session:
            _download(session, url, tmp_path / "data.csv.gz", report=reports.append, sleep=sleeps.append)
        assert (tmp_path / "data.csv.gz").read_bytes() == data
        assert read_csv(tmp_path / "data.csv.gz").to_pydict() == {"a": [1]}
        assert (len(requested), reports, sleeps) == (1, [], [])
