#!/usr/bin/env python3
"""Spike #46: serve the A3 AIPerf load through a single-node 1P1D (TP2+TP2, Mooncake over TCP).

Each run starts prefill, decode and the router fresh, runs the A3 command under
collect_metrics.py, appends one line to <out>/results.jsonl, and stops what it
started by process group.

  pd_load.py --name V --gpus 4,5,6,7 --runs 3 --out DIR [--env K=V ...] [-- server args]
  pd_load.py --table DIR
"""
import argparse, json, os, re, signal, socket, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

MODEL = "/data/gpt-oss-120b"
ATOMESH = "/workspace/.cache/atom-profiling/atomesh/src-b7b5ec3f2/atom/mesh/target/release/atomesh"
PROMETHEUS = "/workspace/.cache/atom-profiling/prometheus/3.5.0/prometheus"  # else the collector downloads it per run
COLLECT = "/workspace/ATOM/.github/scripts/atomesh/observability/collect_metrics.py"
PYPATH = "/workspace/aiter:/workspace/dsl_study/FlyDSL/build-fly/python_packages:/workspace/.cache/atom-profiling/pydeps/jsonschema-4.26.0"
# role: (kv_role, http port, engine port, handshake port, DP master port, DP base port)
ROLES = {"prefill": ("kv_producer", 18110, 18111, 16301, 29510, 29610),
         "decode": ("kv_consumer", 18120, 18121, 16303, 29710, 29810)}
A3 = ["aiperf", "profile", "--model", MODEL, "--url", "http://127.0.0.1:18100", "--endpoint-type", "chat",
      "--streaming", "--tokenizer", MODEL, "--concurrency", "32", "--concurrency-ramp-duration", "60",
      "--benchmark-duration", "150", "--isl", "1024", "--osl", "256", "--warmup-request-count", "8",
      "--random-seed", "42", "--no-gpu-telemetry", "--ui-type", "none"]


def vram(gpus):
    use = json.loads(subprocess.check_output(["rocm-smi", "--showmemuse", "--json"]))
    return {g: int(use[f"card{g}"]["GPU Memory Allocated (VRAM%)"]) for g in gpus}


def wait(check, what, timeout, procs=()):
    end = time.time() + timeout
    while time.time() < end:
        if any(p.poll() is not None for p in procs):
            sys.exit(f"{what}: a process exited")
        try:
            if check():
                return
        except OSError:
            pass
        time.sleep(5)
    sys.exit(f"{what}: not ready after {timeout}s")


def start(cmd, log, env=None):
    return subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)


def stop(procs):
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for p in procs:
        try:
            p.wait(90)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    # TP workers outlive their leader and keep its ports bound; wait until each group is empty.
    for p in procs:
        for _ in range(90):
            try:
                os.killpg(p.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(1)
        else:
            os.killpg(p.pid, signal.SIGKILL)


def launch(a, run_dir, extra, procs):
    """Start prefill, decode and the router on :18100, appending each to procs."""
    gpus = a.gpus.split(",")
    for i, (role, (kv, port, eng, hs, master, base)) in enumerate(ROLES.items()):
        env = dict(os.environ, PYTHONPATH=PYPATH, ATOM_USE_TRITON_MOE="1", ATOM_ENABLE_METRICS_DEVICE_TIMER="1",
                   ATOM_HOST_IP="127.0.0.1", HIP_VISIBLE_DEVICES=",".join(gpus[2 * i:2 * i + 2]),
                   ATOM_DP_MASTER_PORT=str(master), ATOM_DP_BASE_PORT=str(base), **dict(e.split("=", 1) for e in a.env))
        kvc = json.dumps({"kv_role": kv, "kv_connector": "mooncake", "protocol": "tcp", "handshake_port": hs})
        procs.append(start([sys.executable, "-m", "atom.entrypoints.openai_server", "--model", MODEL, "-tp", "2",
                            "--host", "127.0.0.1", "--server-port", str(port), "--port", str(eng),
                            "--kv-transfer-config", kvc, *extra], run_dir / f"{role}.log", env))
    for _, port, *_ in ROLES.values():
        wait(lambda: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).status == 200,
             f"server :{port}", 1200, procs)
    procs.append(start([ATOMESH, "launch", "--host", "127.0.0.1", "--port", "18100", "--pd-disaggregation",
                        "--prefill", "http://127.0.0.1:18110", "--decode", "http://127.0.0.1:18120",
                        "--policy", "random", "--backend", "atom", "--prometheus-port", "29010",
                        "--disable-health-check", "--disable-circuit-breaker"], run_dir / "router.log"))
    for port in (18100, 29010):
        wait(lambda: socket.create_connection(("127.0.0.1", port), 2).close() is None, f"router :{port}", 120, procs)


def listen_overflows():
    """TcpExt ListenOverflows of this network namespace: SYNs dropped because a listener's accept queue was full."""
    keys, vals = [l.split() for l in open("/proc/net/netstat") if l.startswith("TcpExt")]
    return int(dict(zip(keys, vals))["ListenOverflows"])


def run_once(a, run_dir, extra):
    run_dir.mkdir(parents=True)
    procs = []
    try:
        launch(a, run_dir, extra, procs)
        overflows = listen_overflows()
        with open(run_dir / "bench.log", "w") as log:
            subprocess.run([sys.executable, COLLECT, "--output", str(run_dir / "metrics"), "--model", MODEL,
                            "--prefill", "127.0.0.1:18110", "--decode", "127.0.0.1:18120", "--mesh", "127.0.0.1:29010",
                            "--", *A3, "--output-artifact-dir", str(run_dir / "aiperf")], stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, ATOMESH_PROMETHEUS_BIN=PROMETHEUS))
        overflows = listen_overflows() - overflows
    finally:
        stop(procs)
    ai = json.loads((run_dir / "aiperf/profile_export_aiperf.json").read_text())
    panels = {p["id"]: p for p in json.loads((run_dir / "metrics/report-data.json").read_text())["panels"]}
    mean = lambda pid: [v for _, v in panels.get(pid, {}).get("series", {}).get("mean") or [] if v is not None]
    pts = lambda pid: len(mean(pid))
    # AIPerf cancels requests still in flight 30 s after the duration ends and counts them in neither figure.
    cancelled = re.search(r"Phase profiling complete \| completed=\d+, cancelled=(\d+)", (run_dir / "bench.log").read_text())
    return {"requests": ai["request_count"]["avg"], "errors": ai.get("error_request_count", {}).get("avg", 0),
            "cancelled": int(cancelled[1]), "ttft_ms": ai["time_to_first_token"]["avg"],
            "chunk_errors": len(re.findall(r"RDMA chunk (error|FAILED)", (run_dir / "prefill.log").read_text())),
            "mesh_ttft_points": pts("mesh_ttft"), "pd_kv_transfer_points": pts("pd_kv_transfer"),
            # The run's end state: whether decode drained its KV queue (well under 1 s) or not (seconds).
            "kv_transfer_end_ms": statistics.median(mean("pd_kv_transfer")[-5:]), "listen_overflows": overflows}


def table(out):
    rows = [json.loads(l) for l in (Path(out) / "results.jsonl").read_text().splitlines()]
    print("| variant | runs | runs with 0 errors and 0 cancelled | requests | errors | cancelled | mean TTFT ms | chunk errors |\n|---|---|---|---|---|---|---|---|")
    for name in dict.fromkeys(r["variant"] for r in rows):
        rs = [r for r in rows if r["variant"] == name]
        med = lambda k: statistics.median(r[k] for r in rs)
        print(f"| {name} | {len(rs)} | {sum(r['errors'] + r['cancelled'] == 0 for r in rs)} | {med('requests'):g} | {med('errors'):g} | {med('cancelled'):g} "
              f"| {med('ttft_ms'):.0f} | {med('chunk_errors'):g} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name"), ap.add_argument("--gpus"), ap.add_argument("--out")
    ap.add_argument("--runs", type=int, default=1), ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--table")
    a, extra = ap.parse_known_args()
    if a.table:
        return table(a.table)
    extra = [x for x in extra if x != "--"]
    out = Path(a.out)
    for _ in range(a.runs):
        busy = {g: v for g, v in vram(a.gpus.split(",")).items() if v}
        if busy:
            sys.exit(f"GPUs not idle (VRAM %): {busy}")
        k = sum(1 for d in out.glob(f"{a.name}.*"))
        row = {"variant": a.name, "run": k, "env": a.env, "args": extra, **run_once(a, out / f"{a.name}.{k}", extra)}
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        time.sleep(30)  # let the GPUs release their memory before the idle check


if __name__ == "__main__":
    main()
