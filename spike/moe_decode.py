"""Spike: why L3's one-step run dispatches the decode MoE GEMM faster than the served instance.

  run     one generate() call for an L2 step label, as l3_one_step.py makes it, but
          with prompts of real text (contiguous slices of AIPerf's corpus, as its
          synthetic prompts are) and a chosen output length
  report  rank 0's decode `_moe_gemm_a16w4` and non-MoE kernel time per rocprofv3
          --kernel-trace output directory, one JSON line each, then a table per variant

  spike/run.sh <variant> <out_dir> <gpus>   one traced run (variants listed there)
  python3 spike/moe_decode.py report <out_dir>...
"""
import json
import random
import sqlite3
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CORPUS = Path("/opt/aiperf/src/aiperf/dataset/generator/assets/shakespeare.txt")
MOE = "_moe_gemm_a16w4"
CALLS = 72  # per forward: 36 layers, gate-up and down
L2_US = 197.3  # L2's per-call time of MOE in the served decode step


def run(argv):
    sys.path.insert(0, str(REPO / "skills/l3-kernel-pipeline"))
    from l3_one_step import step_plan
    from atom import SamplingParams
    from atom.model_engine.arg_utils import EngineArgs
    from atom.utils.arg_parser import FlexibleArgumentParser

    p = FlexibleArgumentParser()
    EngineArgs.add_cli_args(p)
    p.add_argument("--from-label", required=True)
    p.add_argument("--output-length", type=int)
    a = p.parse_args(argv)
    lengths, out_len = step_plan(a.from_label)
    out_len = a.output_length or out_len
    llm = EngineArgs.from_cli_args(a).create_engine()
    ids = llm.tokenizer.encode(CORPUS.read_text(), add_special_tokens=False)
    rng = random.Random(0)
    prompts = []
    for n in lengths:
        o = rng.randrange(len(ids) - n)
        prompts.append(ids[o:o + n])
    print(f"moe_decode: {len(prompts)} text prompts of {lengths[0]} tokens, output length {out_len}",
          flush=True)
    out = llm.generate(prompts, SamplingParams(max_tokens=out_len, ignore_eos=True))
    print("moe_decode: done,", len(out), "outputs", flush=True)


def forwards(con):
    """(MoE dispatches, other kernels) per forward on one rank, by start.

    A forward runs from its first MoE dispatch to the next forward's first; rows
    are (name, start, end, duration ns, workgroups, block).
    """
    rows = con.execute("SELECT name, start, end, duration, grid_x / workgroup_x, workgroup_x"
                       " FROM kernels ORDER BY start").fetchall()
    moe = [r for r in rows if r[0] == MOE]
    assert moe and len(moe) % CALLS == 0, f"{len(moe)} {MOE} dispatches, not a multiple of {CALLS}"
    groups = [moe[i:i + CALLS] for i in range(0, len(moe), CALLS)]
    bounds = [g[0][1] for g in groups] + [rows[-1][1] + 1]
    return [(g, [r for r in rows if r[0] != MOE and bounds[i] <= r[1] < bounds[i + 1]])
            for i, g in enumerate(groups)]


def grids(moe):
    return sorted({(r[4], r[5]) for r in moe})


def run_report(d):
    ranks = []
    for db in sorted(Path(d).glob("*.db")):
        con = sqlite3.connect(db)
        agent = con.execute("SELECT MIN(agent_type_index) FROM kernels WHERE name = ?", (MOE,)).fetchone()[0]
        if agent is not None:
            ranks.append((agent, forwards(con)))
    ranks.sort()
    fw = ranks[0][1]
    # The decodes are the trailing forwards at the last forward's grids; the last
    # one is the deferred-output decode, which L3 does not read.
    n = next((i for i, (m, _) in enumerate(reversed(fw)) if grids(m) != grids(fw[-1][0])), len(fw))
    read = fw[len(fw) - n:-1]
    per_call = [sum(r[3] for r in m) / CALLS / 1e3 for m, _ in read]
    by_grid = {}
    for m, _ in read:
        for r in m:
            by_grid.setdefault(f"{r[4]}x{r[5]}", []).append(r[3] / 1e3)
    non_moe = [sum(r[3] for r in o) / 1e6 for _, o in read]

    def deferred(f):
        # Kernel time outside MoE (all-reduce waits included) and idle gaps between kernels.
        m, o = f[-1]
        k = sorted(m + o, key=lambda r: r[1])
        return [round(sum(r[3] for r in o) / 1e6, 1),
                round(sum(max(0, b[1] - a[2]) for a, b in zip(k, k[1:])) / 1e6, 1)]

    pc = statistics.median(per_call)
    return {"run": Path(d).name, "ranks": len(ranks), "forwards": len(fw), "decodes": n,
            "per_call_us": round(pc, 1), "ratio": round(pc / L2_US, 3),
            "by_grid_us": {g: round(statistics.median(v), 1) for g, v in sorted(by_grid.items())},
            "non_moe_ms": [round(statistics.median(non_moe), 2), round(max(non_moe), 2)],
            "deferred_non_moe_and_gap_ms_by_rank": [deferred(f) for _, f in ranks]}


def report(dirs):
    """One JSON line per run directory, then per variant (the name before the
    last '-') the median over runs of the per-call time and its ratio to L2's."""
    by_variant = {}
    for d in dirs:
        r = run_report(d)
        print(json.dumps(r))
        by_variant.setdefault(r["run"].rsplit("-", 1)[0], []).append(r["per_call_us"])
    print("| variant | runs | per-call median (us) | range | ratio to 197.3 us |")
    print("|---|---|---|---|---|")
    for v, xs in by_variant.items():
        m = statistics.median(xs)
        print(f"| {v} | {len(xs)} | {m:.1f} | {min(xs):.1f}-{max(xs):.1f} | {m / L2_US:.2f} |")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](sys.argv[2:])
