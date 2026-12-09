---
name: atom-system-profile
description: "Find system-level (CPU, host, transfer) bottlenecks of an ATOM serving deployment on AMD GPUs: one Perfetto trace per run that shows where every server process's CPU time goes (PP head, PP stage EngineCores, TP workers, pd-send, decode), with per-phase spans from an in-process hook, austin call stacks, per-thread CPU, GC, GPU clocks and node telemetry, plus SQL views, a bottleneck card, run-vs-run compare, a per-point verdict (is the point bound by GPU compute alone) and point analyses (capacity ledger and closed loop, session turns and avoidable prefill, Store load path, hand-off hold, PP head cost). Use for 'stuck in dispatch', head / stage / pd-send hotspots, GIL, GC or off-CPU waits, which PP stage paces the pipeline, P->D hand-off trouble, slow nodes, or comparing two runs. Kernel-level questions belong to the L2 / L3 skills."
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

Engine tracepoints (per request, per transfer, per PP pass) need the engine's
tracepoint module and its call sites: ATOM carries them as
`atom.utils.tracepoints`; an older tree needs the small `tp` patch
(`atom/sysprof/tp.py` plus call sites). The hook arms the first of the two the
tree has (same API and kind numbers); `src/atom/sysprof/tp.py` stays the
decoder's source of kind names.

## (ii) Export one trace

```
$SP export-run <run> --point <P> -o run.pftrace.gz \
    --cut <a>:<b>          # seconds after the window start kept in detail (spans, samples, thread CPU)
$SP export-run <run> --window-from <epoch> --window-to <epoch> --pad 5 --no-aggregate -o detail.pftrace.gz
$SP import-headbench <bench out dir> out.pftrace    # a CPU head bench run
```

All nodes go into ONE trace (pids namespaced per node), so cross-node flows
work. With `--point` (and `import-kit <run> <point> out.pftrace`) the trace
also carries what the point analyses below read from the run directory: the
session instance of each client request (`x_correlation_id`,
`parent_correlation_id`), a `store load summary` instant from the producer's
Store load log lines, and an `atom.store_start` instant per Store start log;
re-import a trace written before them. The trace takes its name only when complete: an export that lost data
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
engine patch: per-request TTFT chain, exact send queue / write, PP pass),
`atom.capacity`, `atom.sessions`, `atom.storeload`, `atom.hold`,
`atom.headreplay` (the point analyses below). The card has a section for each
of the last five; a part without its inputs says "not measured" and why.

## (iv) Compare two runs

```
$SP compare A.pftrace B.pftrace [--stage-ref ref.json --decode-ref ref.json]
```

Joins every metric on (metric, scope), prints what moved past a noise band,
the node behind each role, and one verdict line that separates node changed,
concurrency changed, load composition changed and a real gain or regression.

## (iv b) Point analyses

```
$SP capacity <trace> [--run <run dir>] [--json out.json] [--md out.md] [--hop-us X]
$SP sessions <trace> [<trace B>] [--records profile_export.jsonl] [--json]
$SP storeload <run dir> --point <P> [--skip-s S] [--json]
```

(the same as `python -m atom.sysprof.<name>`).

- **Capacity ledger** (`atom.capacity`): how far the point is from being bound
  by GPU compute alone. Per PP stage the pass time t = a + b x new tokens + c x
  context, fitted on the 10 s engine metrics with the producer's per-pass log
  (passes in FIFO order; the 30 s interval fit without the log), with R2,
  standard errors, a split-half check and its validity range; a stage under R2
  0.8 is a poor fit and nothing is derived from it. Ceilings in new tok/s: A
  (the binding stage at F = 1 at the window's pass mix; measured / A is its F),
  C (full steps at F = 1, the slowest stage), B1 (A x the F the stage reaches
  when fed), B2 (a pipeline model fed the window's passes back to back; a PP
  hop's transfer only with --hop-us, else an upper bound). The binding stage's
  wall in points; the closed loop (time out of service Z, the bound with the
  producer queue gone, the knee N* and whether a higher concurrency can still
  help); when the Store came up below its plan, the free memory and page cache
  per NUMA node before it started.
- **Sessions** (`atom.sessions`): client requests paired into session turns
  (aiperf `x_correlation_id`, turn - 1); per turn computed = ISL - cached, and
  the avoidable part: big prefix losses (>= 4,096 tokens of the previous prompt
  recomputed after it ended; an upper bound) and draft window rebuilds; shares,
  by idle age and gap, by whose turn, per minute, the closed loop; two traces:
  the computed-per-request split and the same turns side by side. A trace
  without session ids reads the run's `profile_export.jsonl`, else pairs by
  conversation (replays of one conversation mix; flagged).
- **Store load** (`atom.storeload`): a PP producer's Store loads from queued to
  data ready: per request from the importer's summary of the Store's
  `[OFFLOAD-LOAD-PROF]` lines (max over ranks of the wait for a load thread and
  the load, the critical rank's split), the load threads' busy split from stack
  samples (fence on the forward stream, slot wait, get, host work off CPU),
  host fences and the head's dispatch from spans.
- **Hand-off hold** (`atom.hold`): a finished request's KV hold until the P->D
  hand-off releases it, by two definitions of one set: the deferred-free
  request-seconds by leg / finished per s (the primary one) and Little on the
  `requests_deferred_free` gauge, which runs high because the gauge is read
  right after a pass's collect added its finished requests (the phase check
  measures it); with spans, its steps: write request -> release, release ->
  report, report -> applied at the head (through the stage runner's poll, or
  pushed to the head). Write request -> release pairs each request's first
  write request with its last release by the transfer key the hook records on
  both; it is measured when the fully keyed requests hold at least 90% of the
  window's write request and release spans (the coverage is printed), and not
  measured on a trace recorded without the key (the rest of the hold is then
  shown as A + C, never as A). The report path is read from the push spans
  (`pd.report.push`); with stack samples its line also says on which send
  processes the push call shows in the stacks ("push seen in stacks on stage N
  (k samples)"), evidence beside the spans, not the path: a trace whose spans
  read the poll path while the stacks show a push says so, and its hold steps
  still read the poll path.
- **PP head** (`atom.headreplay`, spans): the stage-0 GPU timeline replayed per
  forward; each gap split by who held the next launch, giving the head's share
  of the stage-0 wall: measured on the gaps an exact anchor pinned, an upper
  bound on all of them (a gap capped by an upper-bound anchor is not measured);
  judged only when enough gaps have an exact anchor, the replay hits its
  anchors within the 5 ms gap threshold and its idle correlates with the
  engine's (else not judged, with the reason); its carry to every stage (an
  estimate; the verdict reads its own binding stage's); GIL overlap of the
  head's threads from stack samples; block accounting per pass by caller over
  the full window. Over a detail cut the share is that cut's.

## (v) Verdict: is the point bound by GPU compute alone?

```
$SP verdict run.pftrace -o <dir> [--spans <detail trace>] [--register <levers.md>] \
    [--stage-ref <T1 ref.json>] [--decode-ref <T10 ref.json>] [--ceiling <tok/s>]
```

Writes `verdict.md` / `verdict.json`: the limiting role (producer, decode or
the P->D hand-off), every criterion (producer P*, decode D*, system S*,
validity V*) with its value, target, pass / fail and an estimated tok/s gain,
failing criteria ranked by gain, and the TTFT split. The producer ceiling is
read from the run itself unless `--ceiling` is given: the capacity ledger's C
when every stage's pass-time fit is good, else its full-feed rate at F = 1;
the page prints both and which one it used, and appends the capacity ledger.
A loss row never goes negative: a part computed above the ceiling shows 0
with a note. A criterion reads pass, FAIL, not judged (its note says why, e.g.
device time not compute: V2), not decided (it has a value but its bound
straddles the target, e.g. an upper bound above it) or not measured.
P3 (partial-step fixed cost) uses the run's own fitted per-pass cost when that
fit is good; P8 (avoidable prefill) pairs turns by session instance and says
which source it read; the hand-off hold shows both definitions, the leg
request-seconds first. With `--spans`, P10-P12 judge the PP head (holding the
stage-0 GPU, GIL contention, block accounting; causes inside P4 / the gates,
not added to them), S10 carries the Store load threads' split and the hold its
steps. An item estimated (E) ranks at half its gain. A point whose GPU
queues were evicted by the KFD driver for more than 1% of the window is
marked INVALID. `--register` maps failing criteria to rows of a Markdown
register of levers.

The decode side reads each decode's launch config from the run dir
(`d<i>/env.txt`, its ARGS line): its seats (max_num_seqs) and CUDA-graph sizes
(padding, D3), the engine's defaults where the ARGS line omits the flag;
without that line the page falls back to 192 seats and the campaign's graph
sizes. D6 (node speed) compares each decode's step time at matched batch N
with the run's other decodes (8-row N cells, the median of at least two peers,
moved along the slope inside each node); a second pass leaves out the peers
the first read slow, and a node left with fewer than two peers keeps a first
failure, else is not judged ("a peer is slow"). With a `--decode-ref`
reference D6 also compares against it, only when the reference's recorded
decode config (model, compilation level, CUDA-graph mode and sizes or eager,
quantization, speculative method and tokens per step, forced acceptance
length, block size, TP / DCP, KV and index cache dtypes; parsed values)
equals the run's; else that part says "not judged: reference config differs
(...)". A reference without a recorded config (built before it) is never
applied: rebuild it with `decode_index.build_reference`. verdict.json carries
both sides (`decode_peers`, `decode_index`) and why the reference was not
applied (`decode_ref_why`).
Only a D6 failure against the peers lets a decode tier under 0.6 of its seats
be the limiting role; one against the reference alone is listed, with no role
of its own. D4 (host gap) with decode spans in `--spans`: per step, the
EngineCore's step wall, the TP workers' wait for the GPU and for the next step,
and the EngineCore's own host phases (its workers wait meanwhile); the
criterion is the workers' wait for the next step, at most 1% of the step: that
gap adds to the step 1:1, and an EngineCore that overlaps its scheduling and
postprocessing with the forward leaves only the step's hand-off, well under 1%
of a decode step. Its gain is capped by the engine's non-forward gap (wall -
forward). Without decode spans D4 is the non-forward gap, not split.

The hand-off is the limiting role only when finished requests hold over a
quarter of the producer's KV pool while its kv gate is closed (that gate
dominant at least a quarter of the window), or a decode parks over 5% of its
resident seats on P->D loads. Requests parked on a Store load take seats but
are not hand-off requests: they are their own criterion (S10, Store-load
seats); the hand-off's part of the kv gate is S11, with its hold per finished
request split on the page. The floor (P4) and each gate's loss below it (S5,
S10, S11) are counted once. V3 (usable Store, the plan x the smallest pool's
fill ratio, below 0.95 of the plan) and V4 (stranded Store objects) are
validity flags: they mark a confound, never a lever; V3's note gives the cause
of a short Store when the Store start logs are in the trace or the run dir. A trace whose import
lacks the producer or decode metrics its point.json has is not judged
(re-import), nor one whose kv gate dominates without the held-KV tracks the
hand-off rule reads. Each page records the verdict version and a digest of
the package source.

## Site overlay

A site whose engine build logs or names things the public engine does not can
keep those names out of this package: `ATOM_SYSPROF_OVERLAY=<dir>` (read only
when set) holds

- `logs.json`: log fields and line patterns per module, e.g.
  `{"storeload": {"fields": {"<field>": ["d2g" | "slot_wait", "float"]}}}` (the
  dispatch stamp -> first get, the slot waits inside a load; without them the
  per-request part of the Store load is not measured and says so), or
  `{"capacity": {"owners_autosized": "<regex with named groups>", ...}}` (a Store
  launcher's owner autosize lines; without them a short Store's NUMA nodes are
  found from free memory against the owners' pin);
- `atom_overlay/patterns.sql`: an SQL package that replaces the shipped empty
  `atom_overlay.patterns` with rows (module, kind, GLOB pattern), e.g.
  ('storeload', 'slot wait', '<host wait helper>') or ('storeload', 'ahead
  thread', '<thread name>*');
- extra hook targets for recording go into `ATOM_SYSPROF_SPANS_EXTRA` as usual.

The overlay is checked once a process (logs.json parses, every value has the
type its module reads, each pattern compiles with the named groups its module
reads, each field type is int / float / str; `atom_overlay/patterns.sql` loads
in a throwaway trace processor on an empty trace, gives the columns module,
kind, pattern, and the modules that read it load with it); a bad part is
dropped as if unset, with a warning on stderr and in the page, card or import
sources. No command fails on a bad overlay.

## Rules

- Never measure on a node that is running someone else's benchmark; the hook
  and the collector are light, the export and the card are not: run them on a
  host with spare cores (`systemd-run --user --scope -p MemoryMax=8G -p CPUQuota=800%`).
- A number from a trace whose export log reports problems is not a result.
- Do not edit the code under `src/` between the recording and the analysis
  of one run: one version of the hook, the exporter and the SQL per run.
