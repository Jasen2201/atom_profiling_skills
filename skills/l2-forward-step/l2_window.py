#!/usr/bin/env python3
"""Open one torch-profiler window on a local ATOM server and gather each rank's trace.

    l2_window.py <base_url> --run-dir DIR [--seconds N] [--pid PID]

POSTs `/start_profile`, sleeps N seconds (3-5), POSTs `/stop_profile`, and
writes `<run_dir>/artifacts/l2_window.json`: the Unix-ns time each request
was sent and answered, both bodies, and the findings pieces the window
gives (`capture`, `ranks`, `intrusion`). The polluted interval is
[stop sent, stop answered]. It fails when the stop response names no
`trace_dir`.

The server is the process listening on the URL's port (or `--pid`). Its
`/proc/<pid>/cmdline` is parsed with ATOM's `EngineArgs.add_cli_args`, as
`api_server.py` builds its parser, for TP, DP and PP; those give the rank
directories `ModelRunner.__init__` creates under the profiler root (the
parent of a returned `trace_dir`); under `--enable-dp-attention` each TP
rank is its own DP rank, with TP 1. The script then waits, up to the
server's `ATOM_PROFILER_TIMEOUT` (300 s by default), until each rank
directory holds a `*_ts_*.pt.trace.json.gz` written after the start
request with no `.json` of the same stem beside it (ATOM gzips the
`.json` and only then removes it), and copies the newest such file into
`<run_dir>/inputs/<instance>/<rank_dir>/`.
"""

import argparse
import json
import os
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from atomprof import redact_env  # noqa: E402

TRACE = "*_ts_*.pt.trace.json.gz"


def listener_pid(port):
    """Lowest pid holding a TCP socket that listens on `port`, or None."""
    inodes = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        for line in Path(table).read_text().splitlines()[1:]:
            cols = line.split()
            if cols[3] == "0A" and int(cols[1].rsplit(":", 1)[1], 16) == port:
                inodes.add(f"socket:[{cols[9]}]")
    pids = set()
    for fd in Path("/proc").glob("[0-9]*/fd/*"):
        try:
            if os.readlink(fd) in inodes:
                pids.add(int(fd.parts[2]))
        except OSError:
            pass
    return min(pids, default=None)


def server_args(cmdline):
    """ATOM's engine arguments from an API server's argv."""
    from atom.model_engine.arg_utils import EngineArgs
    from atom.utils.arg_parser import FlexibleArgumentParser

    start = next((i + 1 for i, a in enumerate(cmdline) if "api_server" in a), None)
    if start is None:
        raise SystemExit(f"not an ATOM API server command line: {' '.join(cmdline)}")
    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    return parser.parse_known_args(cmdline[start:])[0]


def rank_dirs(args):
    """The per-rank profiler directory names `ModelRunner.__init__` builds."""
    tp, pp = args.tensor_parallel_size, args.pipeline_parallel_size
    dp, dp_local = args.data_parallel_size, args.data_parallel_size_local or args.data_parallel_size
    if args.enable_dp_attention:  # CoreManager makes every TP rank its own DP rank
        dp, dp_local, tp = dp * tp, dp_local * tp, 1
    return [(f"pp{p}_" if pp > 1 else "") + (f"dp{d}_tp{t}" if dp > 1 else f"rank_{t}")
            for d in range(dp_local) for p in range(pp) for t in range(tp)]


def post(url, timeout):
    """(sent ns, answered ns, HTTP status, JSON body) of an empty POST."""
    sent = time.time_ns()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="POST"),
                                    timeout=timeout) as r:
            status, body = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, body = e.code, e.read()
    except (urllib.error.URLError, TimeoutError) as e:
        status, body = None, str(e).encode()
    answered = time.time_ns()
    try:
        body = json.loads(body)
    except ValueError:
        body = body.decode(errors="replace")
    return {"sent_ns": sent, "answered_ns": answered, "status": status, "body": body}


def finished_trace(rank_dir, since_ns):
    """Newest finished trace in `rank_dir` written after `since_ns`, or None."""
    new = [p for p in rank_dir.glob(TRACE)
           if p.stat().st_mtime_ns > since_ns and not p.with_suffix("").exists()]
    return max(new, key=lambda p: p.stat().st_mtime_ns, default=None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("base_url", help="the server's HTTP address, e.g. http://127.0.0.1:8000")
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--seconds", type=float, default=4, help="window length, 3-5 s (default 4)")
    p.add_argument("--pid", type=int, help="server pid (default: the process on the URL's port)")
    a = p.parse_args(argv)
    if not 3 <= a.seconds <= 5:
        p.error("--seconds must be 3 to 5")
    url = urlsplit(a.base_url)
    # ponytail: local servers only; a remote server's traces take the existing-traces path.
    addr = socket.gethostbyname(url.hostname)
    if not (addr.startswith("127.") or addr == socket.gethostbyname(socket.gethostname())):
        p.error(f"{url.hostname} is not this host; gather a remote server's traces by hand")
    pid = a.pid or listener_pid(url.port or 80)
    if pid is None:
        p.error(f"no process listens on port {url.port}; pass --pid")
    proc = Path(f"/proc/{pid}")
    args = server_args((proc / "cmdline").read_bytes().decode().split("\0")[:-1])
    if args.torch_profiler_dir is None:
        p.error(f"pid {pid} runs without --torch-profiler-dir; its window would write no trace")
    env = dict(kv.split("=", 1) for kv in (proc / "environ").read_bytes().decode().split("\0") if "=" in kv)
    timeout = float(env.get("ATOM_PROFILER_TIMEOUT", 300))
    names = rank_dirs(args)

    instance = url.netloc
    out = a.run_dir / "artifacts" / "l2_window.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {"base_url": a.base_url, "server_pid": pid, "seconds": a.seconds,
              "tp": args.tensor_parallel_size, "dp": args.data_parallel_size,
              "pp": args.pipeline_parallel_size, "dcp": args.decode_context_parallel_size,
              "rank_dirs": names}

    def save():
        out.write_text(json.dumps(record, indent=1) + "\n")

    base = a.base_url.rstrip("/")
    record["start"] = start = post(f"{base}/start_profile", 60)
    if start["status"] != 200:
        save()
        raise SystemExit(f"/start_profile answered {start['status']}: {start['body']}")
    time.sleep(a.seconds)
    record["stop"] = stop = post(f"{base}/stop_profile", timeout + 60)
    record["capture"] = {
        "instance": instance,
        "window": {"start_us": start["answered_ns"] // 1000, "end_us": stop["sent_ns"] // 1000,
                   "seconds": a.seconds},
        "polluted_interval": [stop["sent_ns"] // 1000, stop["answered_ns"] // 1000],
        "server_profiler_flags": {k: v for k, v in env.items() if k.startswith("ATOM_PROFILER_")},
        "server_pid": pid, "server_env": redact_env(env),
        "inflation": None, "l1_baseline_forward_ms": None}  # the skill fills these from L1
    record["intrusion"] = {"kind": "window", "start_us": start["sent_ns"] // 1000,
                           "end_us": stop["answered_ns"] // 1000,
                           "what": f"torch profiler window of {a.seconds:g} s on {instance}"}
    save()
    traces = stop["body"].get("traces") if isinstance(stop["body"], dict) else None
    dirs = [t.get("trace_dir") if isinstance(t, dict) else None for t in traces or [None]]
    if stop["status"] != 200 or None in dirs:
        raise SystemExit(f"/stop_profile answered {stop['status']} without a trace_dir: {stop['body']}")
    roots = {(proc / "cwd").resolve() / Path(d).parent for d in dirs}
    if len(roots) > 1:
        raise SystemExit(f"engine cores name different profiler roots: {sorted(map(str, roots))}")
    root = roots.pop()

    deadline, found = time.monotonic() + timeout, {}
    while True:
        for n in names:
            trace = found.get(n) or finished_trace(root / n, start["sent_ns"])
            if trace:
                found[n] = trace
        if len(found) == len(names) or time.monotonic() > deadline:
            break
        time.sleep(1)
    record["ranks"] = []
    for n in (n for n in names if n in found):
        src = found[n]
        dest = a.run_dir / "inputs" / instance.replace(":", "_") / n / src.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        record["ranks"].append({"rank": n, "trace": str(dest.relative_to(a.run_dir))})
    save()
    missing = [n for n in names if n not in found]
    if missing:
        raise SystemExit(f"no finished trace newer than the window after {timeout:g} s "
                         f"under {root} for: {', '.join(missing)}")
    print(out)


if __name__ == "__main__":
    main()
