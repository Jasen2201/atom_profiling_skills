# Runs each rocprofv3 mechanism once on the spawn stand-in (or ATOM's one-step
# engine) and prints one outcome row: exit status, wall time, decoded stats CSVs
# with the GPU agent of their dispatch, pmc_events rows (and the dispatches they
# cover) per GPU agent, and the processes of the tree left alive afterwards.
import argparse
import glob
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
PMC = ["SQ_WAVES", "SQ_INSTS_VALU", "GRBM_GUI_ACTIVE"]


def tool_flags(a, out, name="run_%pid%"):
    return (["--kernel-trace", "--pmc", *PMC, "--att", "--att-library-path", a.decoder,
             "--kernel-include-regex", a.kernel, "-d", out, "-o", name])


def app(a):
    if a.atom:
        return [PY, os.path.join(HERE, "one_step.py"), "--model", a.atom, "-tp", str(len(a.gpus.split(","))),
                "--enforce-eager"]
    return [PY, os.path.join(HERE, "standin.py"), "--n", str(len(a.gpus.split(",")))]


def start(cmd, log, env=None):
    # cwd is the run directory: rocprofv3 writes its .rocprofv3/ scratch into the working directory.
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
                            cwd=os.path.dirname(log.name))


def wait(p, deadline):
    """Exit status (or "timeout") and the live (not zombie) processes of its group 2 s later, which it then kills."""
    try:
        rc = p.wait(timeout=max(1, deadline - time.time()))
    except subprocess.TimeoutExpired:
        rc = "timeout"
    time.sleep(2)
    alive = [ln[:90] for ln in subprocess.run(["pgrep", "-a", "-g", str(p.pid)], capture_output=True,
                                               text=True).stdout.splitlines() if "<defunct>" not in ln]
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
    return rc, alive


def run(name, a, out):
    os.makedirs(out)
    log = open(os.path.join(out, "app.log"), "w")
    deadline = time.time() + a.timeout
    t0 = time.time()
    if name == "none":
        rc, alive = wait(start(app(a), log), deadline)
    elif name.startswith("tree"):  # tree, tree-gpu<N> (--att-gpu-index N), tree-one-name (no %pid% in -o)
        flags = tool_flags(a, out, "run") if name == "tree-one-name" else tool_flags(a, out)
        gpu = re.fullmatch(r"tree-gpu(\d+)", name)
        flags += ["--att-gpu-index", gpu.group(1)] if gpu else []
        rc, alive = wait(start(["rocprofv3", *flags, "--", *app(a)], log), deadline)
    elif name == "rank0-env":
        dump = "import json, os; print(json.dumps(dict(os.environ)))"
        got = json.loads(subprocess.run(["rocprofv3", *tool_flags(a, out), "--", PY, "-c", dump], cwd=out,
                                        capture_output=True, text=True).stdout.splitlines()[-1])
        add = {k: v for k, v in got.items() if os.environ.get(k) != v}
        for db in glob.glob(os.path.join(out, "*.db")):  # the dump process's own, empty, tool output
            os.remove(db)
        json.dump(add, open(os.path.join(out, "tool_env.json"), "w"))
        env = dict(os.environ, RANK0_TOOL_ENV=os.path.join(out, "tool_env.json"),
                   PYTHONPATH=os.pathsep.join(filter(None, [os.path.join(HERE, "rank0"), os.environ.get("PYTHONPATH")])))
        t0 = time.time()
        rc, alive = wait(start(app(a), log, env), deadline)
    else:  # attach: runners wait for go; "attach" keeps them alive until rocprofv3 detaches
        go, release = os.path.join(out, "go"), os.path.join(out, "release")
        p = start([*app(a), "--go", go, "--release", go if name == "attach-exit" else release], log,
                  dict(os.environ, ROCP_TOOL_ATTACH="1"))
        while time.time() < deadline and not re.search(r"rank 0 pid (\d+)", open(log.name).read()):
            time.sleep(0.5)
        pid = re.search(r"rank 0 pid (\d+)", open(log.name).read()).group(1)
        tlog = open(os.path.join(out, "attach.log"), "w")
        t = start(["rocprofv3", "--attach", pid, "--attach-duration-msec", "20000", *tool_flags(a, out)], tlog)
        time.sleep(8)
        open(go, "w").close()
        trc = wait(t, deadline)[0]
        open(release, "w").close()
        rc, alive = wait(p, deadline)
        rc = f"{rc} (rocprofv3 {trc})"
    wall = time.time() - t0
    return {"mechanism": name, "exit": rc, "wall_s": round(wall, 1), "stats_csv": stats(out),
            "pmc_rows_by_agent": pmc_rows(out), "left_alive": alive}


def query(out, sql, args=(), db_glob="*.db"):
    rows = []
    for db in glob.glob(os.path.join(out, "**", db_glob), recursive=True):
        try:
            rows += sqlite3.connect(db).execute(sql, args).fetchall()
        except sqlite3.Error as e:
            rows.append(("error", f"{os.path.basename(db)}: {e}"))
    return rows


def stats(out):
    found = {}
    for f in glob.glob(os.path.join(out, "**", "stats_ui_output_agent_*_dispatch_*.csv"), recursive=True):
        h, d = re.search(r"agent_(\d+)_dispatch_(\d+)\.csv$", f).groups()
        # The raw trace run_<pid>_<agent>_shader_engine_*_<dispatch>.att names the process, hence its db.
        att = glob.glob(os.path.join(out, "**", f"run_*_{h}_shader_engine_*_{d}.att"), recursive=True)
        pid = re.search(rf"run_(\d+)_{h}_", att[0]).group(1) if att else "*"
        agents = query(out, "select distinct A.absolute_index from rocpd_kernel_dispatch K join rocpd_info_agent A"
                       " on A.id = K.agent_id and A.guid = K.guid where K.dispatch_id = ?", (int(d),),
                       f"run_{pid}_results.db")
        found[os.path.basename(f)] = sorted({r[0] for r in agents})
    return found


def pmc_rows(out):
    """{GPU agent: [pmc_events rows, dispatches they cover]}."""
    by = {}
    for agent, *v in query(out, "select A.absolute_index, count(*), count(distinct K.id) from rocpd_pmc_event E"
                           " join rocpd_kernel_dispatch K on K.event_id = E.event_id and K.guid = E.guid"
                           " join rocpd_info_agent A on A.id = K.agent_id and A.guid = K.guid group by 1"):
        by[agent] = v if agent == "error" else [x + y for x, y in zip(by.get(agent, [0, 0]), v)]
    return by


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder", required=True, help="directory holding librocprof-trace-decoder.so")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="6,7")
    ap.add_argument("--kernel", default="Cijk")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--atom", help="model path: run ATOM's one-step engine instead of the stand-in")
    ap.add_argument("mechanisms", nargs="*", default=["none", "tree-one-name", "tree", "tree-gpu0", "tree-gpu6",
                                                      "attach", "attach-exit", "rank0-env"])
    a = ap.parse_args()
    os.environ["HIP_VISIBLE_DEVICES"] = a.gpus
    for m in a.mechanisms:
        out = os.path.abspath(os.path.join(a.out, f"{m}-{time.strftime('%H%M%S')}"))
        print(json.dumps(run(m, a, out)), flush=True)
