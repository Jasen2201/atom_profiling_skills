# Runs ATOM's one-step engine under each rocprofv3 candidate and prints one JSON
# outcome row: exit status, wall time, processes left alive, and for rank 0 the
# target kernel's (kernel_id, grid) groups in order of first dispatch, each with
# its dispatch count and the dispatches ATT or PMC covered: whether it has a
# decoded stats CSV, its pmc_events rows, and its duration over the median of
# the group's uncovered dispatches.
#
# A candidate name joins parts with "+":
#   none          no rocprofv3            default        spike #7's command
#   range<N>      --kernel-iteration-range [N]
#   consecutive<N> --att-consecutive-kernels N
#   regions       --selected-regions --marker-trace, runners resume/pause around their first prefill
#   mnbt<N>       engine --max-num-batched-tokens N (warmup tokens follow it)
#   noatt, nopmc  drop --att or --pmc
import argparse
import glob
import json
import os
import re
import signal
import sqlite3
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PMC = ["SQ_WAVES", "SQ_INSTS_VALU", "GRBM_GUI_ACTIVE"]


def command(name, a, out):
    parts = name.split("+")
    gpus = a.gpus.split(",")
    app = [sys.executable, os.path.join(HERE, "one_step.py"), "--model", a.model, "-tp", str(len(gpus)),
           "--enforce-eager", "--bs", "8", "--input-length", "1024", "--output-length", "2"]
    env = dict(os.environ, HIP_VISIBLE_DEVICES=a.gpus, ATOM_SHUTDOWN_TIMEOUT_S="600")
    tool = ["--kernel-trace", "--kernel-include-regex", a.kernel, "-d", out, "-o", "run_%pid%"]
    if "noatt" not in parts:
        tool += ["--att", "--att-library-path", a.decoder, "--att-gpu-index", gpus[0]]
    if "nopmc" not in parts:
        tool += ["--pmc", *PMC]
    for p in parts:
        if m := re.fullmatch(r"range(\d+)", p):
            tool += ["--kernel-iteration-range", f"[{m.group(1)}]"]
        elif m := re.fullmatch(r"consecutive(\d+)", p):
            tool += ["--att-consecutive-kernels", m.group(1)]
        elif p == "regions":
            # rocprofv3 7.2.4 registers the pause/resume callback only under --marker-trace
            tool += ["--selected-regions", "--marker-trace"]
            env["ONE_STEP_REGION"] = "1"
        elif m := re.fullmatch(r"mnbt(\d+)", p):
            app += ["--max-num-batched-tokens", m.group(1)]
        elif p not in ("none", "default", "noatt", "nopmc"):
            sys.exit(f"unknown candidate part {p}")
    return (app if name == "none" else ["rocprofv3", *tool, "--", *app]), env


def run(name, a):
    out = os.path.abspath(os.path.join(a.out, f"{name}-{time.strftime('%H%M%S')}"))
    os.makedirs(out)
    cmd, env = command(name, a, out)
    log = open(os.path.join(out, "app.log"), "w")
    t0 = time.time()
    # cwd is the run directory: rocprofv3 writes its .rocprofv3/ scratch there.
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=out)
    try:
        rc = p.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        rc = "timeout"
    wall = time.time() - t0
    time.sleep(2)
    alive = [ln[:90] for ln in subprocess.run(["pgrep", "-a", "-g", str(p.pid)], capture_output=True,
                                               text=True).stdout.splitlines() if "<defunct>" not in ln]
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
    aborts = sorted(set(re.findall(r"Memory access fault[^\n]*|what\(\):[^\n]*|SQLite3 error \d+[^\n]*",
                                    open(log.name).read())))
    return {"candidate": name, "exit": rc, "wall_s": round(wall, 1), "left_alive": alive, "errors": aborts,
            "rank0": rank0(out, a)}


def rank0(out, a):
    """Rank 0's target dispatch groups in time order, each covered dispatch with its outcome."""
    gpu0 = int(a.gpus.split(",")[0])
    for db in glob.glob(os.path.join(out, "run_*_results.db")):
        c = sqlite3.connect(db)
        if c.execute("select 1 from kernels where agent_type_index = ? limit 1", (gpu0,)).fetchone():
            break
    else:
        return None
    rows = c.execute("select dispatch_id, kernel_id, grid_x, duration from kernels where name like ?"
                     " and agent_type_index = ? order by start", (f"%{a.kernel}%", gpu0)).fetchall()
    pmc = dict(c.execute("select dispatch_id, count(*) from pmc_events group by 1").fetchall())
    csv = {int(re.search(r"dispatch_(\d+)\.csv$", f).group(1)) for f in glob.glob(
        os.path.join(out, "stats_ui_output_agent_*_dispatch_*.csv"))}
    groups = {}  # (kernel_id, grid) -> {dispatch: duration}, in order of first dispatch
    for d, kid, grid, dur in rows:
        groups.setdefault((kid, grid), {})[d] = dur
    result = []
    for (kid, grid), durs in groups.items():
        rest = [v for k, v in durs.items() if k not in pmc and k not in csv]
        covered = [{"dispatch": d, "csv": d in csv, "pmc_rows": pmc.get(d, 0),
                    "x_median": round(dur / statistics.median(rest), 2) if rest else None}
                   for d, dur in durs.items() if d in pmc or d in csv]
        result.append({"kernel_id": kid, "grid": grid, "n": len(durs), "covered": covered})
    # PMC or CSV dispatches with no kernel-trace row on rank 0 (traced while kernel tracing was off)
    seen = {r[0] for r in rows}
    orphans = sorted((set(pmc) | csv) - seen)
    return {"db": os.path.basename(db), "groups": result, "unmatched_covered_dispatches": orphans}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder", required=True, help="directory holding librocprof-trace-decoder.so")
    ap.add_argument("--model", default="/data/gpt-oss-120b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="0,1,3,4", help="HIP_VISIBLE_DEVICES; the first is rank 0's rocm-smi index")
    ap.add_argument("--kernel", default="_moe_gemm_a16w4")
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("candidates", nargs="+")
    a = ap.parse_args()
    for name in a.candidates:
        print(json.dumps(run(name, a)), flush=True)
