---
name: atom-system-profile
description: "Find system-level (CPU, host, transfer) bottlenecks of an ATOM serving deployment on AMD GPUs: one Perfetto trace per run that shows where every server process's CPU time goes (PP head, PP stage EngineCores, TP workers, pd-send, decode), with per-phase spans from an in-process hook, austin call stacks, per-thread CPU, GC, GPU clocks and node telemetry, plus SQL views, a bottleneck card, run-vs-run compare and a per-point verdict (is the point bound by GPU compute alone). Use for 'stuck in dispatch', head / stage / pd-send hotspots, GIL, GC or off-CPU waits, which PP stage paces the pipeline, P->D hand-off trouble, slow nodes, or comparing two runs. Kernel-level questions belong to the L2 / L3 skills."
---

# atom-system-profile (sysprof)

System level of the ATOM profiling skills: what the host side of a serving
deployment does while the GPUs compute. It sits between L1 serving (latency
split from AIPerf and Prometheus) and L2 forward step (one step across ranks):
it answers whether the GPUs are kept busy, and when not, which process,
thread, phase or transfer holds them up.

`<skill-dir>` is this skill's own directory: `${CLAUDE_PLUGIN_ROOT}/skills/sysprof`
if that exists, otherwise the directory this file was read from.

## Parts

| Part | Where | Runs |
|---|---|---|
| Start-up hook | `runtime/sitecustomize.py`, `runtime/atom_sysprof_spans.py`, `runtime/atom_sysprof_catalog.py` | inside every ATOM server process (stdlib only, CPython 3.12 `sys.monitoring`, local events only) |
| Node collector | `runtime/atom_sysprof_collector.py`, `runtime/austin_tap.py`, `runtime/gpuclk_sampler.py` | one per node, inside the server container (SCHED_IDLE, nice 19) |
| Exporter, SQL, card, compare, verdict | `src/atom/sysprof` (`python -m atom.sysprof`) | anywhere with the run directory; no GPU |

The hook arms a role on the first loop a process runs (`pp_head`, `pp_stage`,
`runner`, `pd_send`, `engine_core`) and records per-phase spans into an mmap
ring, drained once a second to `spans-<host>-<pid>-<start_ticks>.bin`. Measured
cost: about 1-2.5 us a span on the hot roles; on a CPU head bench A/B the
request rate did not move (+0.12% +-0.49) and the head main thread spent
+0.8% +-0.7 CPU per request.

## Setup

- Python 3.12 for the hook (it refuses older interpreters and the server
  starts without spans).
- Analysis: the `perfetto` Python package and `trace_processor_shell`, both
  v59.1:
  ```
  export SP_SRC=<skill-dir>/src
  export PYTHONPATH=$SP_SRC:<perfetto-v59.1>/py
  export ATOM_SYSPROF_TP_BIN=<perfetto-v59.1>/bin/trace_processor_shell
  SP="python3.12 -m atom.sysprof"     # run from any directory but an ATOM checkout
  ```
  `src/atom/__init__.py` is empty on purpose: the analysis never imports ATOM.
- Stack samples: austin 4.x (GPL; download it, never vendor it). Without it the
  trace has spans and /proc CPU only.

## (i) Record

In the server's environment (every process inherits it through spawn):

```
export PYTHONPATH=<skill-dir>/runtime:$PYTHONPATH
export ATOM_SYSPROF_SPANS=1 ATOM_SYSPROF_SPANS_DIR=<run>/sysprof/$(hostname)/spans
# optional: ATOM_SYSPROF_ROLES=pp_head,pp_stage,runner,pd_send (default: all roles in the catalog)
```

Per node, inside the server container, for the measured window:

```
python3 -I <skill-dir>/runtime/atom_sysprof_collector.py --out <run>/sysprof/$(hostname) \
    --austin <austin> --tap <skill-dir>/runtime/austin_tap.py --spans-dir <run>/sysprof/$(hostname)/spans \
    [--rates pp_head=100,pp_stage=20,runner=20,pd_send=5,engine_core=50] --stop-file <path>
```

The collector samples only processes whose drain file proves they are armed.
Check a recording: every armed process has a drain file, the export log lists
no missing or refused targets, and `records lost` is 0.

Engine tracepoints (per request, per transfer, per PP pass) need the small
`tp` patch in the engine tree (`atom/sysprof/tp.py` plus call sites); the hook
arms it when the tree has it.

## (ii) Export one trace

```
$SP export-run <run> --point <P> -o run.pftrace.gz \
    --cut <a>:<b>          # seconds after the window start kept in detail (spans, samples, thread CPU)
$SP export-run <run> --window-from <epoch> --window-to <epoch> --pad 5 --no-aggregate -o detail.pftrace.gz
$SP import-headbench <bench out dir> out.pftrace    # a CPU head bench run
```

All nodes go into ONE trace (pids namespaced per node), so cross-node flows
work. The trace takes its name only when complete: an export that lost data
(export problems) exits non-zero and leaves `<out>.partial`, a failed one
leaves nothing. Keep detail cuts at about 120 s: export plus card then takes
about 4-5 minutes at 8 cores.

## (iii) Read it

- Agents: `$SP card <trace>` (the bottleneck card: sections and findings, each
  row with its number and a note), `$SP query <trace> --include atom.<module> "<SQL>"`.
- People: open the `.pftrace.gz` at https://ui.perfetto.dev (the file stays in
  the browser). Process names are `<node> · <role>`. Each span carries
  `cpu_ms` / `offcpu_ms`; the `Callstacks` track of a thread gives a flame graph
  for any selected range; `<off-CPU>` and `<GC>` leaves mark waits and GC.
- `$SP serve <trace>` serves it over trace_processor's RPC for the UI.

Useful modules: `atom.spans` (span ledger), `atom.cpuprof` (hot functions),
`atom.stages` (which PP stage paces the pipeline: compute vs waiting for its
GPU vs upstream), `atom.pdsend` / `atom.pdsend_detail` (P->D send phases and
stall events with a likely cause), `atom.gc`, `atom.gpu` (clocks / power per
stage GPU), `atom.health` (KFD evictions, node memory), `atom.router`
(5xx / GoAway / retries per second), `atom.agentx` (multi-turn hand-off:
decode prefix hit, bytes per request, collapse detector), `atom.tp` (with the
engine patch: per-request TTFT chain, exact send queue / write, PP pass).

## (iv) Compare two runs

```
$SP compare A.pftrace B.pftrace [--stage-ref ref.json --decode-ref ref.json]
```

Joins every metric on (metric, scope), prints what moved past a noise band,
the node behind each role, and one verdict line that separates node changed,
concurrency changed, load composition changed and a real gain or regression.

## (v) Verdict: is the point bound by GPU compute alone?

```
$SP verdict run.pftrace -o <dir> [--spans <detail trace>] [--register <levers.md>] \
    [--stage-ref <T1 ref.json>] [--decode-ref <T10 ref.json>] [--ceiling <tok/s>]
```

Writes `verdict.md` / `verdict.json`: the limiting role (producer, decode or
the P->D hand-off), every criterion (producer P*, decode D*, system S*,
validity V*) with its value, target, pass / fail and an estimated tok/s gain,
failing criteria ranked by gain, and the TTFT split. The producer ceiling is
read from the run itself unless `--ceiling` is given. A point whose GPU
queues were evicted by the KFD driver for more than 1% of the window is
marked INVALID. `--register` maps failing criteria to rows of a Markdown
register of levers.

The hand-off is the limiting role only when finished requests hold over a
quarter of the producer's KV pool while its kv gate is closed (that gate
dominant at least a quarter of the window), or a decode parks over 5% of its
resident seats on P->D loads. Requests parked on a Store load take seats but
are not hand-off requests: they are their own criterion (S10, Store-load
seats); the hand-off's part of the kv gate is S11, with its hold per finished
request split on the page. The floor (P4) and each gate's loss below it (S5,
S10, S11) are counted once. V3 (usable Store, the plan x the smallest pool's
fill ratio, below 0.95 of the plan) and V4 (stranded Store objects) are
validity flags: they mark a confound, never a lever. A trace whose import
lacks the producer or decode metrics its point.json has is not judged
(re-import), nor one whose kv gate dominates without the held-KV tracks the
hand-off rule reads. Each page records the verdict version and a digest of
the package source.

## Rules

- Never measure on a node that is running someone else's benchmark; the hook
  and the collector are light, the export and the card are not: run them on a
  host with spare cores (`systemd-run --user --scope -p MemoryMax=8G -p CPUQuota=800%`).
- A number from a trace whose export log reports problems is not a result.
- Do not edit the code under `src/` between the recording and the analysis
  of one run: one version of the hook, the exporter and the SQL per run.
