#!/usr/bin/env python3
"""Read the rocprofv3 output of an L3 run: which dispatch to trace, and what it shows.

count <rocprof dir>: on the counting run (kernel trace only), print the
  `--kernel-iteration-range` N that traces rank 0's last dispatch with the
  given kernel name, grid and block: its 1-based position among the
  dispatches of its kernel_id, ordered by start. Without --grid and
  --block, it first takes the grid and block holding the largest share of
  the name's time on rank 0 (in the step, with --step-regime), and prints JSON: that launch, its registers
  and LDS, and N as `iteration`.
summary <rocprof dir>: on the ATT and PMC run, summarise each
  `stats_ui_output_agent_*_dispatch_*.csv` (top instructions by stall and by
  latency, stall share per instruction class). Given a kernel, grid and
  block, also pick rank 0's traced dispatch of it and add its counters, the
  consistency with L2's per-call time and the perturbation. Writes JSON to
  --out.

With --step-regime, the L2 step label `l3_one_step.py --from-label` ran,
both modes consider only rank 0's dispatches of the name in the step L3
reads: for a decode, every decode forward but the last, which only surfaces
the final token (ATOM's deferred output); for a prefill, the prefill forward,
never the engine's warmup forward before it.

Rank 0's rocpd db is the one whose kernels ran on the GPU passed to
rocprofv3 as `--att-gpu-index` (rocpd's `agent_type_index`). `--grid` is in
workgroups, as kineto and so L2's handoff give it; rocpd stores work-items.
"""

import argparse
import csv
import json
import re
import sqlite3
import statistics
import sys
from pathlib import Path

TOP = 10
BAND = (0.5, 2.0)
# Instruction class by mnemonic prefix; the first matching prefix wins.
CLASSES = (("v_mfma", "mfma"), ("v_smfmac", "mfma"), ("s_waitcnt", "waitcnt"),
           ("s_barrier", "barrier"), ("s_load", "smem"), ("s_buffer_load", "smem"),
           ("s_", "salu"), ("v_", "valu"), ("ds_", "lds"), ("buffer_", "vmem"),
           ("global_", "vmem"), ("flat_", "vmem"), ("scratch_", "scratch"))
INSTS = ("SQ_INSTS_VALU", "SQ_INSTS_MFMA", "SQ_INSTS_LDS", "SQ_INSTS_VMEM_RD")
_STATS_CSV = re.compile(r"stats_ui_output_agent_\d+_dispatch_(\d+)\.csv$")
# Launched by every decode forward of ATOM as it stages its input ids, before the
# model's kernels: it reads the previous forward's sampled ids on device.
DECODE_MARKER = "_fill_deferred_decode_ids_kernel"


def fail(msg):
    sys.exit(f"l3_att_summary: {msg}")


def instruction_class(instruction: str) -> str:
    mnemonic = instruction.split(maxsplit=1)[0] if instruction.strip() else ""
    return next((cls for prefix, cls in CLASSES if mnemonic.startswith(prefix)), "other")


def att_summary(path: Path) -> dict:
    """Hotspots and stall share per instruction class of one stats CSV."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [{"vaddr": int(r["Vaddr"]), "instruction": r["Instruction"], "source": r["Source"],
             **{k.lower(): int(r[k]) for k in ("Hitcount", "Latency", "Stall", "Idle")}}
            for r in rows if not r["Instruction"].startswith(";")]  # "; <symbol>" label rows
    stall = {}
    for r in rows:
        cls = instruction_class(r["instruction"])
        stall[cls] = stall.get(cls, 0) + r["stall"]
    total = sum(stall.values())
    return {"csv": path.name,
            "top_stall": sorted(rows, key=lambda r: -r["stall"])[:TOP],
            "top_latency": sorted(rows, key=lambda r: -r["latency"])[:TOP],
            "stall_share": {c: s / total for c, s in sorted(stall.items(), key=lambda i: -i[1])}
                           if total else {}}


def rank0_db(rocprof_dir: Path, gpu: int) -> Path:
    hits = []
    for db in sorted(rocprof_dir.glob("*.db")):
        con = sqlite3.connect(db)
        if con.execute("SELECT 1 FROM kernels WHERE agent_type_index = ? LIMIT 1", (gpu,)).fetchone():
            hits.append(db)
        con.close()
    if len(hits) != 1:
        fail(f"expected one rocpd db with kernels on GPU {gpu} in {rocprof_dir}, found "
             f"{[h.name for h in hits] or 'none'}")
    return hits[0]


def step_dispatches(con, kernel, gpu, step):
    """dispatch_ids of `kernel` on `gpu` in the step L3 reads of a one-step run of label `step`."""
    marks = [s for (s,) in con.execute("SELECT start FROM kernels WHERE name = ? AND agent_type_index = ?"
                                       " ORDER BY start", (DECODE_MARKER, gpu))]
    rows = con.execute("SELECT dispatch_id, start FROM kernels WHERE name = ? AND agent_type_index = ?"
                       " ORDER BY start, dispatch_id", (kernel, gpu)).fetchall()
    if step.startswith("prefill"):
        # The forwards before the first decode are the warmup and the prefill, one chunk each,
        # both prefill-path forwards over every layer.
        # ponytail: assumes the name dispatches equally often in both; a marker per forward if not.
        before = [d for d, s in rows if not marks or s < marks[0]]
        if len(before) % 2:
            fail(f"{len(before)} dispatches of {kernel!r} before the first decode on GPU {gpu};"
                 " expected the warmup's and the prefill's, as many each")
        return set(before[len(before) // 2:])
    if len(marks) < 2:
        fail(f"{len(marks)} decode forwards ({DECODE_MARKER}) on GPU {gpu}; a decode step needs at least 2")
    return {d for d, s in rows if marks[0] <= s < marks[-1]}


def matching(con, kernel, grid, block, gpu, step=None) -> list:
    """(dispatch_id, kernel_id, duration ns) of the matching dispatches on `gpu`, by start;
    with `step`, only those in the step L3 reads."""
    work = [g * b for g, b in zip(grid, block)]
    rows = con.execute(
        "SELECT dispatch_id, kernel_id, duration FROM kernels WHERE name = ? AND agent_type_index = ?"
        " AND grid_x = ? AND grid_y = ? AND grid_z = ?"
        " AND workgroup_x = ? AND workgroup_y = ? AND workgroup_z = ? ORDER BY start, dispatch_id",
        (kernel, gpu, *work, *block)).fetchall()
    if step is None:
        return rows
    ids = step_dispatches(con, kernel, gpu, step)
    return [r for r in rows if r[0] in ids]


def iteration(con, dispatch_id, kernel_id) -> int:
    """1-based position of a dispatch among its kernel_id's dispatches, by start."""
    ids = [r[0] for r in con.execute(
        "SELECT dispatch_id FROM kernels WHERE kernel_id = ? ORDER BY start, dispatch_id", (kernel_id,))]
    return ids.index(dispatch_id) + 1


def describe(args) -> str:
    return f"{args.kernel!r} with grid {args.grid} and block {args.block} on GPU {args.att_gpu_index}"


def largest_launch(con, kernel, gpu, step=None):
    """(grid in workgroups, block, its share of the name's time) holding most of `kernel`'s time
    on `gpu`, within the step L3 reads when `step` is given."""
    ids = step_dispatches(con, kernel, gpu, step) if step else None
    time = {}
    for d, *launch, duration in con.execute(
            "SELECT dispatch_id, grid_x, grid_y, grid_z, workgroup_x, workgroup_y, workgroup_z, duration"
            " FROM kernels WHERE name = ? AND agent_type_index = ?", (kernel, gpu)):
        if ids is None or d in ids:
            time[tuple(launch)] = time.get(tuple(launch), 0) + duration
    if not time:
        fail(f"no dispatch of {kernel!r} on GPU {gpu}" + (f" in the step {step}" if step else ""))
    work = max(time, key=time.get)
    block = list(work[3:])
    return [w // b for w, b in zip(work[:3], block)], block, time[work] / sum(time.values())


def count(args):
    """N for the given launch; without one, the chosen launch with its registers, LDS and N."""
    con = sqlite3.connect(rank0_db(Path(args.rocprof_dir), args.att_gpu_index))
    chosen = args.grid is None
    if chosen:
        args.grid, args.block, share = largest_launch(con, args.kernel, args.att_gpu_index, args.step_regime)
    rows = matching(con, args.kernel, args.grid, args.block, args.att_gpu_index, args.step_regime)
    if not rows:
        fail(f"no dispatch of {describe(args)}")
    dispatch_id, kernel_id, _ = rows[-1]
    n = iteration(con, dispatch_id, kernel_id)
    if not chosen:
        return n
    vgpr, agpr, sgpr, lds = con.execute(
        "SELECT vgpr_count, accum_vgpr_count, sgpr_count, lds_size FROM kernels WHERE dispatch_id = ?",
        (dispatch_id,)).fetchone()
    return json.dumps({"kernel": args.kernel, "grid": args.grid, "block": args.block, "time_share": share,
                       "dispatches": len(rows), "vgpr_count": vgpr, "accum_vgpr_count": agpr,
                       "sgpr_count": sgpr, "lds_bytes": lds, "iteration": n})


def counters(con, dispatch_id) -> dict:
    """Counter sums over their instances (as rocpd's counters_collection view) and derived ratios."""
    raw = {name: (total, n) for name, total, n in con.execute(
        "SELECT counter_name, SUM(counter_value), COUNT(*) FROM pmc_events WHERE dispatch_id = ?"
        " GROUP BY counter_name", (dispatch_id,))}
    sums = {name: total for name, (total, _) in raw.items()}
    derived = {}
    if "TCC_HIT_sum" in sums and "TCC_MISS_sum" in sums and sums["TCC_HIT_sum"] + sums["TCC_MISS_sum"]:
        derived["l2_hit_rate"] = sums["TCC_HIT_sum"] / (sums["TCC_HIT_sum"] + sums["TCC_MISS_sum"])
    if "SQ_BUSY_CYCLES" in raw and raw.get("GRBM_GUI_ACTIVE", (0,))[0]:
        # Per-instance means: SQ_BUSY_CYCLES and GRBM_GUI_ACTIVE come from different numbers of blocks.
        derived["sq_busy_share"] = ((raw["SQ_BUSY_CYCLES"][0] / raw["SQ_BUSY_CYCLES"][1])
                                    / (raw["GRBM_GUI_ACTIVE"][0] / raw["GRBM_GUI_ACTIVE"][1]))
    insts = {k: sums[k] for k in INSTS if k in sums}
    if sum(insts.values()):
        derived["inst_mix"] = {k: v / sum(insts.values()) for k, v in insts.items()}
    return {"sums": sums, "derived": derived}


def summary(args) -> dict:
    rocprof = Path(args.rocprof_dir)
    csvs = {int(m.group(1)): p for p in sorted(rocprof.glob("stats_ui_output_agent_*_dispatch_*.csv"))
            if (m := _STATS_CSV.search(p.name))}
    out = {"rocprof_dir": str(rocprof), "att": [att_summary(p) for p in csvs.values()]}
    if not args.kernel:
        return out
    db = rank0_db(rocprof, args.att_gpu_index)
    con = sqlite3.connect(db)
    rows = matching(con, args.kernel, args.grid, args.block, args.att_gpu_index, args.step_regime)
    if not rows:
        fail(f"no dispatch of {describe(args)} in {db.name}")
    traced = [r for r in rows if r[0] in csvs]
    if not traced:
        fail(f"no traced dispatch (stats CSV) of {describe(args)}; traced dispatch ids: {sorted(csvs)}")
    dispatch_id, kernel_id, duration = traced[-1]
    selected = set(csvs) | {r[0] for r in con.execute("SELECT DISTINCT dispatch_id FROM pmc_events")}
    untraced = [r[2] for r in rows if r[0] not in selected]
    median_us = statistics.median(untraced) / 1000 if untraced else None
    ratio = median_us / args.per_call_us if median_us is not None and args.per_call_us else None
    in_band = None if ratio is None else BAND[0] <= ratio <= BAND[1]
    out.update({
        "dispatch": {"db": db.name, "dispatch_id": dispatch_id, "kernel_id": kernel_id,
                     "iteration": iteration(con, dispatch_id, kernel_id),
                     "stats_csv": csvs[dispatch_id].name, "duration_us": duration / 1000},
        "counters": counters(con, dispatch_id),
        "consistency": {"kernel": args.kernel, "grid": args.grid, "block": args.block,
                        "untraced_dispatches": len(untraced), "untraced_median_us": median_us,
                        "l2_per_call_us": args.per_call_us, "ratio": ratio, "band": list(BAND),
                        "in_band": in_band, "verdict": "confirmed" if in_band else "unconfirmed"},
        "perturbation": {"traced_over_untraced_median":
                         duration / 1000 / median_us if median_us else None,
                         "wall_s": args.wall_s},
    })
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("count", "summary"))
    p.add_argument("rocprof_dir")
    p.add_argument("--kernel", help="kernel name as rocpd's kernels view shows it")
    p.add_argument("--grid", type=lambda s: [int(x) for x in s.split(",")],
                   help="x,y,z in workgroups; count without --grid and --block picks the launch")
    p.add_argument("--block", type=lambda s: [int(x) for x in s.split(",")], help="x,y,z")
    p.add_argument("--att-gpu-index", type=int, help="the GPU rocprofv3 was given as --att-gpu-index")
    p.add_argument("--step-regime", help="the step label l3_one_step.py --from-label ran; reads only that step")
    p.add_argument("--per-call-us", type=float, help="L2's per-call time of the kernel")
    p.add_argument("--wall-s", type=float, help="wall time of the traced run")
    p.add_argument("--out", default="artifacts/l3_att_summary.json")
    args = p.parse_args(argv)
    if (args.grid is None) != (args.block is None):
        p.error("--grid and --block go together")
    if args.mode == "count" and None in (args.kernel, args.att_gpu_index):
        p.error("count needs --kernel and --att-gpu-index")
    if args.mode == "summary" and args.kernel and None in (args.grid, args.att_gpu_index):
        p.error("summary with --kernel needs --grid, --block and --att-gpu-index")
    if args.mode == "count":
        print(count(args))
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary(args), indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
