---
name: atom-system-profile
description: "Find system-level (CPU, host, transfer) bottlenecks of an ATOM serving deployment on AMD GPUs, from ROCm/ATOM main, AIPerf and this skill alone: a harness that records a run (observe, attach or launch mode, behind a plan and a resource gate), then one Perfetto trace per point showing where every server process's CPU time goes (PP head, PP stage EngineCores, TP workers, pd-send, decode), with per-phase spans from an in-process hook, optional austin call stacks, per-thread CPU, GC, GPU clocks, node telemetry and the engine's /metrics, plus SQL views, a bottleneck card, run-vs-run compare, a per-point verdict (is the point bound by GPU compute alone) and point analyses (capacity ledger, session turns, Store load, hand-off hold, PP head). Every absent input reads 'not measured', 'not applicable' or 'not judged' with its cause, never a 0 or a pass. Use for 'stuck in dispatch', head / stage / pd-send hotspots, GIL, GC or off-CPU waits, which PP stage paces the pipeline, P->D hand-off trouble, slow nodes, a concurrency sweep with stop rules, or comparing two runs. Kernel-level questions belong to the L2 / L3 skills."
---

# atom-system-profile (sysprof)

The system level of the ATOM profiling skills: what the host side of a
serving deployment does while the GPUs compute. It sits between L1 serving
(latency split from AIPerf and Prometheus) and L2 forward step (one step
across ranks): it answers whether the GPUs are kept busy and, when not,
which process, thread, phase or transfer holds them up.

A user needs three things: ROCm/ATOM main, AIPerf, and these skills.

`<skill-dir>` is this skill's own directory: `${CLAUDE_PLUGIN_ROOT}/skills/sysprof`
if that exists, otherwise the directory this file was read from. Read
`<skill-dir>/../../shared/conventions.md` first; sysprof's exceptions to it
are marked there. `<recipes>` is `<skill-dir>/recipes.md`: the spec, exec
prefixes, run directory, statuses, costs and how to read every output.

## Parts

| Part | Where | Runs |
|---|---|---|
| hook | `runtime/sitecustomize.py`, `atom_sysprof_spans.py`, `atom_sysprof_catalog.py` | inside every armed ATOM server process: stdlib, CPython 3.12 `sys.monitoring` local events; per-phase spans into an mmap ring, drained once a second; arms ATOM's tracepoint module when the tree has it |
| collector | `runtime/atom_sysprof_collector.py`, `austin_tap.py` | one per node (pid namespace), SCHED_IDLE, nice 19: per-thread CPU, optional austin stacks |
| node sampler | `runtime/atom_sysprof_node.py`, `gpuclk_sampler.py` | one per host, outside containers, nice 19: GPU busy, clocks, power, KFD evictions, NIC, memory, run queue |
| scraper | `runtime/atom_sysprof_metrics.py` | on the load node: each server's and the router's `/metrics` every 10 s |
| agent | `runtime/atom_sysprof_agent.py` | behind each exec prefix, on demand: discover, check, launch, snapshot, clocks, log slices, teardown |
| harness | `src/atom/sysprof/harness/` (`$SP profile ...`) | the driver: plan, gate, observers, AIPerf points, stop rules, teardown, analysis; stdlib only except `analyze` |
| analysis | `src/atom/sysprof` (`$SP export-run`, `card`, `verdict`, `compare`, ...) | anywhere with the run directory; no GPU, never imports ATOM |

## Setup

`$SP` is `python3.12 -m atom.sysprof`, run from any directory but an ATOM
checkout, with

```
export PYTHONPATH=<skill-dir>/src:<perfetto dir>
export ATOM_SYSPROF_TP_BIN=<trace_processor_shell>
SP="python3.12 -m atom.sysprof"
```

This PYTHONPATH is for `$SP` only: `<skill-dir>/src` holds an empty `atom`
package that would hide ATOM's. The hook and the harness's launches drop it
from a server's path; start servers without the hook from another shell.

`profile check` reports each tool below. Install nothing without the
user's consent; record each download and install in the findings
(`intrusions`). `<cache>` is `/workspace/.cache/atom-profiling`.

| Tool | Needed for | Check | Offer, then install after consent |
|---|---|---|---|
| Python 3.12 | the servers recorded (below it the hook records nothing in that process) and the driver (`tomllib`) | `profile check`: `<server> Python`; `python3.12 -V` | none for a server: relaunch it on 3.12 or accept it unrecorded |
| Python >= 3.10 | node sampler and agent on each host | `profile check`: `host <h> Python` | `[[host]] python = "<path>"`, or `[record] node_telemetry = "container"` |
| AIPerf | the load (attach, launch) or the user's own (observe) | `<[load] aiperf> --version` on the load node | the user's AIPerf install |
| `perfetto` 0.59.1 | analysis | `profile check`: `analysis: perfetto` | `pip install --target <cache>/perfetto/0.59.1 perfetto==0.59.1`; then `<perfetto dir>` is that target |
| `trace_processor_shell` v59.1 | analysis | `"$ATOM_SYSPROF_TP_BIN" --version` | `PYTHONPATH=<cache>/perfetto/0.59.1 python3.12 -c "from perfetto.prebuilts.manifests.trace_processor_shell import TRACE_PROCESSOR_SHELL_MANIFEST as M; from perfetto.prebuilts.perfetto_prebuilts import get_perfetto_prebuilt as g; print(g(M))"` downloads the SHA-pinned binary and prints its path (a download) |
| austin 4.x (optional, GPL; never vendored) | stack samples; without it: `not measured: no stack samples` | `profile check`: `austin on <node>` (`austin -V` in the server's namespace, ptrace permission from CapEff and yama, no attach) | `pip install --target <cache>/austin/4.1.0 austin-dist==4.1.0` inside the server's image; `[record] austin = "<cache>/austin/4.1.0/bin/austin"`; a container needs `--cap-add SYS_PTRACE`; the 4.1.0 binary needs glibc >= 2.38 |
| systemd user scope | the analysis memory cap | `profile check`: `analysis: memory cap` | none: without one, `profile analyze --uncapped`, only on a host that serves no ATOM server |

`src/atom/__init__.py` is empty on purpose: the analysis never imports ATOM.

## Procedure

Ask for what the task has not named: the deployment (aggregated, or P/D
with its router), each server's URL and host, how each host and container
is reached (the exec prefixes, `<recipes>` section 2), the AIPerf workload
flags and concurrencies, and whether the task already authorises the GPU
use. Then:

1. **Discover.** Attach mode records servers started with the hook env:
   print it with `$SP profile env --node <node> --spans-root <dir>`
   (`<recipes>` section 3) and start the servers with it first. With servers
   running: `$SP profile init --discover <host>[=<exec words>] ... -o spec.toml`
   finds ATOM servers by `ATOM::` titles or the server argv (ports, roles,
   hook env, spans dir, log on fd 1) and drafts an attach spec. With nothing
   running: `$SP profile init --launch [--node N] [--url U] -o spec.toml --
   <the user's server command>` (launch) or `$SP profile init --observe -o
   spec.toml` (observe). Edit `[load] args` (the workload) and `[sweep]
   concurrency`, and `[load] url` when no router was found (P/D without a
   router: the server AIPerf loads); a multi-node deployment adds `[[host]]`
   / `[[node]]` prefixes, a server on part of a host's GPUs its `gpus`
   (`<recipes>` section 1).
2. **Plan.** `$SP profile plan spec.toml` prints the run dir, every process
   it will start (observers, AIPerf, in launch mode the servers), the GPUs
   each server takes (tp x pp x dp, without dp under
   `--enable-dp-attention`, once per server), the time and disk budgets
   (the spans' growth over 10 s), the intrusions and the installs. It exits
   3 until the gate is satisfied.
3. **Check.** `$SP profile check spec.toml`: read-only, signals no process.
   Each server's Python, hook state, role against its argv (a mismatch is
   refused), ATOM root and `interactivity.py`, log; the run dir writable
   from each node; austin and ptrace; GPU telemetry; in launch mode free
   ports and idle GPUs; the gate commands; the analysis host. Exit 1 on a
   refusal: fix each before the gate, since `profile run` does not repeat
   these checks (in launch mode it starts the servers on the spec's GPUs,
   busy or not).
4. **Gate.** Show the plan and ask, unless the task already authorised the
   GPU use; then record that authority (`[gate] confirm = "given"`,
   `authority = "<the task text>"`). A site's leasing plugs in as
   `[gate] acquire / check / release` commands; the skill ships none.
5. **Run**, per mode:
   - **attach** (servers already run with the hook env from
     `$SP profile env --node <node> --spans-root <dir>`, `<recipes>` section
     3): `$SP profile run spec.toml --confirm --detach`. Observers, then per
     concurrency an AIPerf point (warm-up, then the measured phase), the
     collectors over it, the point record and the stop rules. It never
     starts, restarts or signals a server. A server without the hook keeps
     metrics, logs, node telemetry and AIPerf; its process sections read
     `not launched with the sysprof hook env`.
   - **launch**: the same command. It starts the user's launch commands
     with the hook env and the run marker `ATOM_SYSPROF_RUN`, waits until
     ready (health, a completion, no fatal log line, VRAM above 0),
     snapshots each server, runs the points, then tears down: router,
     decodes, prefill, launchers, services last; SIGTERM to each recorded
     group, then SIGKILL to the marked members still alive; detached marked
     processes and ATOM's weight-cache daemons are reported, never killed.
     VRAM still held afterwards holds `gate.release` (`on_held_vram`).
   - **observe** (the user runs the servers and AIPerf):
     `$SP profile observe spec.toml --point C64 --aiperf-dir <the dir given to
     AIPerf's --output-artifact-dir> --confirm`. The harness starts the
     observers, waits for AIPerf's profiling phase in its log, runs the
     collectors over it and writes the point record. Ask the user to run
     AIPerf with `AIPERF_SERVER_METRICS_COLLECTION_INTERVAL=10`.

   Stop rules after each point: a failed point; an error rate above
   `max_error_rate` (0.10: a point above 10% failed requests measures a
   failing deployment; `on_errors = "continue"` keeps going); P90 TPOT above
   `tpot_p90_limit_ms`; total tok/s not above the best x 1.03 for two points
   (ATOM's `interactivity.py` InferenceX method when the servers' tree has
   it, else AIPerf's own, fixed for the sweep); before a point: a server
   down, the time budget, `gate.check` non-zero. Follow with
   `$SP profile status <run>`; `$SP profile down <run>` stops it and tears
   down; `$SP profile resume <run>` continues a run whose driver died (or
   finishes its teardown).
6. **Analyze.** `$SP profile analyze <run> [--point P] [--cut auto|full|A:B]`
   (after the teardown by default, so no GPU waits): per point, export-run,
   the card and the verdict into `artifacts/<P>/` under
   `systemd-run --user --scope -p MemoryMax=8G`, then `findings.md`. The
   trace is the verdict's own `--spans` (its window is the detail cut). Without
   a user systemd manager it runs only with `--uncapped`, and only on a host
   that serves no ATOM server (recorded as an `uncapped analysis`
   intrusion). Then `python3 <skill-dir>/../../tools/accept.py sysprof <run>`.
7. **Report.** Read each point's `card.md` and `verdict.md` and `sweep.md`.
   Repeat every `not measured`, `not applicable` and `not judged` line with
   its cause, and every clock warning; name the limiting role and the
   failing criteria ranked by gain. Open `artifacts/<P>/run.pftrace.gz` at
   <https://ui.perfetto.dev> for people. When two or more layers ran in this
   session, tell the user `atom-profiling-overview` can put L1-L3 runs on
   one page.

## Statuses

Every absent input prints its exact status with its cause, never a 0 or a
pass: `not measured: <why>`, `not applicable: <why>`, `not judged: <terms>
not measured`, `not recorded: <why>`, `not comparable: <series> absent on
A|B`. The keys (M-PR, M-SCR, M-NODE, M-GPU, M-HOOK, M-AUS, M-REC, M-LOG,
M-DT, M-OFF, M-IA, M-CEIL, M-PUB, M-NA) and their texts are in `<recipes>`
section 5. A criterion with any unmeasured term is not judged.

## What the analyses need

ROCm/ATOM main alone gives the hook's spans and stacks, node telemetry,
AIPerf, the router, the decode views (decode steps from
`atom:decode_batch_size_count{dp_rank="0"}`, labelled a stand-in for
`atom:forward_steps_total`), sessions and the PP head. ROCm/ATOM#4348
(open) adds the engine tracepoints: the per-request TTFT chain, the decode
prefix hit per request, the exact P->D send queue and write (also for the
runner's sends, which have no queue span), the PP pass; without them the card
and the verdict read `not measured: needs atom.utils.tracepoints
(ROCm/ATOM#4348 (open)); ...` with the cause.
ROCm/ATOM#4369 (open) adds the producer stage metrics (P1-P4, P6, P7, the
ceiling, capacity, stage fit), the P/D send phase quantiles, the hold's leg
seconds, the admission gates (S5, S10, S11) and the engine GC pauses; until
then each of those rows reads `not measured: needs <metric> (ROCm/ATOM#4369
(open)); this ATOM build does not export it`. With the device timer on, the
producer reads its busy share per stage in the meantime, labelled `F
includes upstream wait`: an upper bound of F with R not measured, so P1 and
P4 fail only below their floor and the rows that need F or R exactly are not
judged. Two run settings, not ATOM
changes: `ATOM_ENABLE_METRICS_DEVICE_TIMER=1` (forward, padding, gap) and
`OFFLOAD_PROFILE=1` (Store load lines). The full table is `<recipes>`
section 6.

Seats, CUDA-graph sizes and the producer's token budget come from each
server's launch argv, then the defaults the agent's `atom-root` read from
the servers' own tree, then the fallback summary of ATOM main f8b83d0805
(`atom/model_engine/arg_utils.py`): `max_num_seqs` 512,
`cudagraph_capture_sizes` `[1,2,3,4,5,6,7,8,16,32,48,64,128,256,512]`,
`max_num_batched_tokens` 16384. The verdict names the source of each.

## Cost

The hook costs about 1.3 us a span on a VM (+2.3 us with thread CPU; about
half on bare metal), at most once per pass, step, RPC, request or send; the
spans per unit of work per role are in `runtime/atom_sysprof_catalog.py`.
The collector, node sampler and scraper run at idle priority and record
their own CPU in the run; the analysis is the heavy part (minutes and GB per
point) and runs after the teardown. The table is `<recipes>` section 7.

## Reading the results

- `$SP card <trace>`: the bottleneck card, every row with its number and a
  note; its last section lists every input not measured.
- `$SP verdict <trace> -o <dir> [--spans <detail trace>] [--ceiling <tok/s>]
  [--held-ok <share>]`: the limiting role, every criterion with its status
  and estimated gain, the TTFT split. D7's held threshold 0.73 is a labelled
  default calibrated on one workload, not derived; `--held-ok` overrides it.
- `$SP compare A.pftrace B.pftrace`: what moved past a noise band and why.
- `$SP query <trace> --include atom.<module> "<SQL>"`, `$SP serve <trace>`,
  and the point analyses (`capacity`, `sessions`, `storeload`): `<recipes>`
  sections 8-12.

## Rules

- Nothing that occupies a GPU or loads a server starts before the plan is
  shown and the gate passed. Never stop, restart or signal a server the
  harness did not launch.
- Never measure on a node that runs someone else's benchmark. The hook and
  the observers are light; the export and the card are not: analyse after
  the teardown, or on a host with spare cores and no ATOM server.
- A number from a trace whose export log reports problems is not a result.
- Do not edit the code under `src/` or `runtime/` between the recording and
  the analysis of one run: one version of the hook, the exporter and the SQL
  per run (`profile run` copies the runtime into the run).
- Recording stops only by relaunching the servers without the hook env:
  drains have no size cap and no runtime off switch. Watch the disk budget
  `profile plan` prints.
