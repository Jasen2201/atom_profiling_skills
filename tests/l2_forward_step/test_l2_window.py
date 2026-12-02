import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import atomprof
import l2_window

SCRIPT = Path(l2_window.__file__)
GZ = "gpt-oss_ts_20261202_101500_123.pt.trace.json.gz"


@pytest.fixture
def server(tmp_path):
    """A stub of ATOM's profile endpoints and a process with an API server's command line.

    Set `server.on_stop` to a function returning the stop response's `traces`;
    it runs when `/stop_profile` arrives, so it can write the rank traces.
    """
    root = tmp_path / "torch_profiler"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = {"status": "success"}
            if self.path == "/stop_profile":
                body["traces"] = srv.on_stop()
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)", "atom.entrypoints.openai.api_server",
         "--model", "/data/m", "-tp", "2", "--torch-profiler-dir", str(root), "--server-port", "1"],
        env={**os.environ, "ATOM_PROFILER_TIMEOUT": "3", "HF_TOKEN": "hf_secret"})
    srv.root, srv.pid = root, proc.pid
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}"
    srv.run_dir = tmp_path / "run"
    yield srv
    proc.kill()
    srv.shutdown()


def write(path, text, mtime_ns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if mtime_ns:
        os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def run_window(srv):
    out = subprocess.run([sys.executable, str(SCRIPT), srv.url, "--run-dir", str(srv.run_dir),
                          "--seconds", "3", "--pid", str(srv.pid)], capture_output=True, text=True)
    window = srv.run_dir / "artifacts" / "l2_window.json"
    return out, json.loads(window.read_text()) if window.exists() else None


def test_stop_response_without_trace_dir_fails(server):
    server.on_stop = lambda: [{"elapsed": 0.0}]
    out, window = run_window(server)
    assert out.returncode == 1
    assert "without a trace_dir" in out.stderr
    assert window["intrusion"]["kind"] == "window"  # the window was opened all the same


def test_a_gz_with_its_json_beside_it_is_waited_on(server):
    rank1 = server.root / "rank_1" / GZ

    def on_stop():
        write(server.root / "rank_0" / GZ, "rank 0 trace")
        write(rank1, "half written")
        write(rank1.with_suffix(""), "{}")

        def finish():
            rank1.write_text("rank 1 trace")
            rank1.with_suffix("").unlink()
        threading.Timer(1.5, finish).start()
        return [{"trace_dir": str(server.root / "rank_0"), "elapsed": 0.1}]

    server.on_stop = on_stop
    out, window = run_window(server)
    assert out.returncode == 0, out.stderr
    instance = server.url.split("//")[1]
    gathered = server.run_dir / "inputs" / instance.replace(":", "_")
    assert window["ranks"] == [{"rank": f"rank_{r}", "trace": str(
        (gathered / f"rank_{r}" / GZ).relative_to(server.run_dir))} for r in (0, 1)]
    assert (gathered / "rank_1" / GZ).read_text() == "rank 1 trace"

    cap = window["capture"]
    problems = []
    atomprof._check(cap, atomprof.REQUIRED["l2"]["capture"], "capture", problems)
    assert problems == []
    assert cap["instance"] == instance and cap["server_pid"] == server.pid
    assert cap["server_env"]["HF_TOKEN"] == "<redacted>"
    assert cap["server_profiler_flags"] == {"ATOM_PROFILER_TIMEOUT": "3"}
    start, end = cap["polluted_interval"]
    assert cap["window"]["end_us"] == start < end == window["intrusion"]["end_us"]


def test_a_trace_older_than_the_start_request_is_never_taken(server):
    old = time.time_ns() - 3600 * 10**9
    write(server.root / "rank_0" / "m_ts_20261202_090000_000.pt.trace.json.gz", "old 0", old)
    write(server.root / "rank_1" / "m_ts_20261202_090000_000.pt.trace.json.gz", "old 1", old)

    def on_stop():
        write(server.root / "rank_0" / GZ, "new 0")
        return [{"trace_dir": str(server.root / "rank_0"), "elapsed": 0.1}]

    server.on_stop = on_stop
    out, window = run_window(server)
    assert out.returncode == 1
    assert "for: rank_1" in out.stderr
    assert [r["rank"] for r in window["ranks"]] == ["rank_0"]
    assert (server.run_dir / window["ranks"][0]["trace"]).read_text() == "new 0"


@pytest.mark.parametrize("flags, names", [
    (["-tp", "4"], ["rank_0", "rank_1", "rank_2", "rank_3"]),
    (["-tp", "2", "-dp", "2"], ["dp0_tp0", "dp0_tp1", "dp1_tp0", "dp1_tp1"]),
    (["--tensor-parallel-size", "2", "--pipeline_parallel_size", "2"],
     ["pp0_rank_0", "pp0_rank_1", "pp1_rank_0", "pp1_rank_1"]),
    (["-tp", "4", "--enable-dp-attention"], ["dp0_tp0", "dp1_tp0", "dp2_tp0", "dp3_tp0"]),
    (["-tp", "2", "-dp", "2", "--enable-dp-attention"], [f"dp{d}_tp0" for d in range(4)]),
])
def test_rank_dirs_from_the_server_command_line(flags, names):
    cmdline = ["python3", "-m", "atom.entrypoints.openai.api_server", "--model", "/data/m",
               "--host", "0.0.0.0", "--server-port", "8000", *flags,
               "--torch-profiler-dir", "/tmp/tp"]
    assert l2_window.rank_dirs(l2_window.server_args(cmdline)) == names
