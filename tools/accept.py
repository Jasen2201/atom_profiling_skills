#!/usr/bin/env python3
"""Check a profiling run directory: `accept.py <layer> <run_dir>`.

Reads `<run_dir>/findings.md` with `read_findings`, which checks the
layer's required keys and types, then checks the artifacts the block names
and the rules each layer must keep. Prints one line per failed check and
exits 1; exits 0 when every check passes. A file the block names that does
not exist is one line, however many keys name it.
"""

import gzip
import json
import os
import re
import sys
from collections import Counter
from fnmatch import fnmatch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from atomprof import read_findings, redact_env  # noqa: E402

# Rank directory names `ModelRunner.__init__` builds from TP, DP and PP.
RANK_DIR = re.compile(r"(pp\d+_)?(rank_\d+|dp\d+_tp\d+)")
TRACE = "*_ts_*.pt.trace.json.gz"
EPOCH_US = (1e15, 1e17)


class Run:
    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.fails = []
        self.missing = {}  # path as the block names it -> keys naming it

    def fail(self, line):
        self.fails.append(line)

    def file(self, rel, where):
        """`<run_dir>/<rel>`, or None, recording it as missing, when it does not exist."""
        if not isinstance(rel, str) or not rel:
            self.fail(f"{where}: expected a path, got {rel!r}")
            return None
        path = self.dir / rel
        if path.exists():
            return path
        self.missing.setdefault(rel, []).append(where)
        return None

    def lines(self):
        return [f"{rel}: missing (named by {', '.join(keys)})"
                for rel, keys in self.missing.items()] + self.fails


def no_window(run, block, why):
    if any(i["kind"] == "window" for i in block["intrusions"]):
        run.fail(f"intrusions: holds a window entry; {why}")


def check_l1(run, b):
    path = run.file(b["timeline"], "timeline")
    if path:
        try:
            with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
                trace = json.load(f)
        except (OSError, EOFError, ValueError) as e:
            run.fail(f"timeline: {b['timeline']} does not parse: {e}")
        else:
            events = trace.get("traceEvents") if isinstance(trace, dict) else trace
            events = [e for e in events or [] if isinstance(e, dict)]
            phases = {e.get("ph") for e in events}
            if "X" not in phases:
                run.fail("timeline: no AIPerf request spans (ph X events)")
            if "C" not in phases:
                run.fail("timeline: no counter tracks (ph C events)")
            bad = [e["ts"] for e in events if "ts" in e and not (
                isinstance(e["ts"], (int, float)) and EPOCH_US[0] <= e["ts"] <= EPOCH_US[1])]
            if bad:
                run.fail(f"timeline: {len(bad)} ts outside Unix-epoch microseconds "
                         f"(1e15-1e17), first {bad[0]!r}")
    no_window(run, b, "L1 opens no profiler window")
    for i, row in enumerate(b["clock_offsets"]):
        if not row["method"]:
            run.fail(f"clock_offsets[{i}].method: empty")


def check_l2(run, b):
    cap = b["capture"]
    for where, env in (("capture.server_env", cap["server_env"]),
                       ("capture.server_profiler_flags", cap["server_profiler_flags"])):
        if isinstance(env, dict):
            on = sorted(k for k, v in env.items() if k.startswith("ATOM_PROFILER_")
                        and k != "ATOM_PROFILER_TIMEOUT" and v in ("1", 1))
            if on:
                run.fail(f"{where}: profiler flag set to 1: {', '.join(on)}")
    if cap["window"] is not None:
        pi = cap["polluted_interval"]
        if not (isinstance(pi, list) and len(pi) == 2
                and all(isinstance(x, (int, float)) for x in pi) and pi[0] < pi[1]):
            run.fail(f"capture.polluted_interval: {pi!r}, expected [start, end] with start "
                     "before end when capture.window is set")
    else:
        no_window(run, b, "capture.window is null")

    if not b["ranks"]:
        run.fail("ranks: empty")
    inputs = Path(os.path.abspath(run.dir / "inputs"))
    by_dir, gone = {}, set()
    for i, r in enumerate(b["ranks"]):
        where = f"ranks[{i}].trace"
        path = Path(os.path.abspath(run.dir / r["trace"]))
        if (inputs not in path.parents or not RANK_DIR.fullmatch(path.parent.name)
                or not fnmatch(path.name, TRACE)):
            run.fail(f"{where}: {r['trace']} is not a {TRACE} in a rank directory under inputs/")
            continue
        by_dir.setdefault(path.parent, []).append(i)
        if not run.file(r["trace"], where):
            gone.add(path.parent)
    found = {d for d in inputs.rglob("*") if d.is_dir() and RANK_DIR.fullmatch(d.name)}
    for d in sorted(found | set(by_dir)):
        rel = d.relative_to(os.path.abspath(run.dir))
        if d not in by_dir:
            run.fail(f"{rel}: rank directory has no ranks entry")
        elif len(by_dir[d]) > 1:
            run.fail(f"{rel}: {len(by_dir[d])} ranks entries, expected one")
        n = len(list(d.glob(TRACE)))
        if n != 1 and d not in gone:
            run.fail(f"{rel}: {n} {TRACE} files, expected one")
    want = Counter(r["rank"] for r in b["ranks"])
    rows = Counter(row["rank"] for row in b["rank_steps"])
    for rank in set(want) | set(rows):
        if rows[rank] != want[rank]:
            run.fail(f"rank_steps: {rows[rank]} rows for rank {rank!r}, "
                     f"{want[rank]} ranks entries")

    h = b["l3_handoff"]
    if not h["kernel"]:
        run.fail("l3_handoff.kernel: empty")
    for key in ("grid", "block"):  # null where kineto lacks it; L3's counting run fills it
        v = h[key]
        if v is not None and not (v and all(isinstance(x, int) and x > 0 for x in v)):
            run.fail(f"l3_handoff.{key}: {v!r}, expected positive integers")
    if h["shapes"] in (None, "", [], {}):
        run.fail("l3_handoff.shapes: empty")
    for where, env in (("capture.server_env", cap["server_env"]),
                       ("l3_handoff.server_env", h["server_env"])):
        if env:
            clear = sorted(k for k, v in redact_env(env).items() if v != env[k])
            if clear:
                run.fail(f"{where}: not <redacted>: {', '.join(clear)}")


def check_l3(run, b):
    venue, pipe = b["run"]["venue"], b["pipeline"]
    if venue == "standalone":
        if not b["run"]["command"].strip():
            run.fail("run.command: empty; a standalone run needs its repro command")
        ktrace = pipe.get("ktrace")
        if ktrace and not isinstance(ktrace, list):
            run.fail(f"pipeline.ktrace: {ktrace!r}, expected a list of .pftrace.gz paths")
        elif ktrace:
            for i, rel in enumerate(ktrace):
                where = f"pipeline.ktrace[{i}]"
                if isinstance(rel, str) and not rel.endswith(".pftrace.gz"):
                    run.fail(f"{where}: {rel} is not a .pftrace.gz")
                    continue
                path = run.file(rel, where)
                if path:
                    try:
                        with gzip.open(path) as f:
                            while f.read(1 << 20):
                                pass
                    except (OSError, EOFError) as e:
                        run.fail(f"{where}: {rel} does not gunzip: {e}")
        return
    att = pipe.get("att")
    if not isinstance(att, dict):
        run.fail(f"pipeline.att: missing; the {venue} venue needs ATT")
        att = {}
    if "stats_csv" in att:
        run.file(att["stats_csv"], "pipeline.att.stats_csv")
    elif att:
        run.fail("pipeline.att.stats_csv: missing")
    if att and not (isinstance(att.get("hotspots"), list) and att["hotspots"]):
        run.fail("pipeline.att.hotspots: expected a non-empty list")
    if not (isinstance(pipe.get("counters"), dict) and pipe["counters"]):
        run.fail("pipeline.counters: expected a non-empty object")
    if b["run"]["consistency"] is None:
        run.fail(f"run.consistency: null; the {venue} venue needs the consistency result")


CHECKS = {"l1": check_l1, "l2": check_l2, "l3": check_l3}


def check(layer, run_dir) -> list:
    """One line per failed check of `run_dir` as a `layer` run; empty when all pass."""
    findings = Path(run_dir) / "findings.md"
    try:
        block = read_findings(findings)
    except OSError as e:
        return [f"{findings}: {e.strerror}"]
    except ValueError as e:
        return str(e).splitlines()
    if block["layer"] != layer:
        return [f"layer: {block['layer']!r}, expected {layer!r}"]
    run = Run(run_dir)
    CHECKS[layer](run, block)
    for i, v in enumerate(block["viewers"]):
        run.file(v["path"], f"viewers[{i}].path")
    return run.lines()


def main(argv) -> int:
    if len(argv) != 2 or argv[0] not in CHECKS:
        print(f"usage: accept.py {{{','.join(CHECKS)}}} <run_dir>", file=sys.stderr)
        return 2
    lines = check(*argv)
    for line in lines:
        print(line)
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
