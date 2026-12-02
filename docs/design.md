# Design: layered performance profiling skills for ROCm/ATOM

This document designs the plugin that [#1](https://github.com/jgong5/atom_profiling_skills/issues/1)
specifies: three Claude Code skills that profile ATOM at the serving (L1),
forward-step (L2) and kernel-pipeline (L3) layers, their shared conventions,
their scripts, and the acceptance checker. The requirement, its goals and its
acceptance items A1-A7 live in #1 and are not restated here. The principles
in force are the agent-team default list plus [principles.md](principles.md).

Code facts below were checked at ATOM `adc8f9d8e4` (`/workspace/ATOM`, what
`import atom` loads), FlyDSL `61acf05` (`/workspace/dsl_study/FlyDSL`) and
ROCm 7.2.4 in the `gpu_docker` container on node-39 (8x MI308X, gfx942).
"Measured" marks a probe run on that machine while writing this design.

## Scenarios

### S1. L1 explains where serving time goes (Goal 2, A3)

```mermaid
flowchart TD
  U[user or task names the deployment and inputs] --> F[fetch: local copy or rsync host:path into inputs/]
  F --> P{Prometheus source}
  P -->|collector output| R[report-data.json]
  P -->|running Prometheus URL| E[ATOM export_report.py --save-data] --> R
  P -->|neither| C[ask, then ATOM collect_metrics.py -- sleep N] --> R
  F --> A[AIPerf profile_export.jsonl]
  A --> T[l1_timeline.py: ATOM build_trace, shift to epoch us, add counter tracks]
  R --> T
  T --> TL[artifacts/l1_timeline.json.gz]
  R --> B[TTFT split, ITL vs batch, forward verdict, anomaly windows]
  F --> K[clock_offset per host]
  B --> FD[findings.md with l1 JSON block and L2 handoff]
  K --> FD
  TL --> FD
  FD --> ACC[tools/accept.py l1 run_dir]
```

L1 never opens a profiler window; its `intrusions` list stays empty unless the
fallback collection ran, which scrapes `/metrics` only and opens no profiler
window.

### S2. L2 breaks down one forward step (Goal 3, A4)

```mermaid
flowchart TD
  H[L1 handoff or user instruction: instance, regime, baseline] --> X{user names existing traces?}
  X -->|yes, local or host:path as S6| EX[newest trace per rank dir into inputs/, window and polluted interval null]
  EX --> S
  X -->|no| Q{task authorises a window?}
  Q -->|no| ASK[ask the user] --> W
  Q -->|yes| W[l2_window.py: POST /start_profile, 3-5 s, POST /stop_profile]
  W --> WJ[artifacts/l2_window.json: times, polluted interval, each engine core's rank 0 trace_dir]
  WJ --> RD[rank directories from the server's TP, DP and PP]
  RD --> WT[wait until each holds a new finished trace]
  WT --> G[gather each rank's new trace into inputs/]
  G --> S[l2_steps.py: rank x step table over all ranks]
  S --> RR{straggler?}
  RR -->|no| B0[breakdown of rank 0]
  RR -->|yes| B1[breakdown of straggler and one normal rank]
  B0 --> V[kernel vs between-kernels verdict, L3 handoff with derived shapes]
  B1 --> V
  V --> FD[findings.md with l2 JSON block]
  FD --> ACC[tools/accept.py l2 run_dir]
```

### S3. L3 in-situ: ATT and PMC on a one-step engine run (Goal 4, A5)

```mermaid
flowchart TD
  H[L2 handoff: kernel, grid, shapes, TP, step label, server env] --> MA[l3_one_step.py maps the step label to token-id prompts, summing to its tok for a prefill, corpus text for a decode, and the output length]
  MA --> D{ATT decoder present?}
  D -->|no| ASK[ask, then download 0.1.6 into /workspace/.cache] --> GP
  D -->|yes| GP{TP idle GPUs in rocm-smi?}
  GP -->|no| STOP[stop and ask the user]
  GP -->|yes, g0 is rank 0| CNT[counting run: rocprofv3 --kernel-trace only, same tree and env]
  CNT --> N[in the step L3 reads on rank 0: a null grid and block from the launch with the most time; N = index of the last dispatch with the name, grid and block, within its kernel_id]
  N --> RUN[whole tree: rocprofv3 --kernel-trace --att --att-gpu-index g0 --pmc --kernel-iteration-range N, kernel regex, -o run_%pid%, shutdown timeout 600 s, -- l3_one_step.py with the server's env]
  RUN --> TO{exit 0 within 900 s, rank 0 CSV written?}
  TO -->|no, first time| RUN
  TO -->|no, again| FAIL[stop: findings name the failed runs and their logs]
  TO -->|yes| O[artifacts/rocprof: rank 0 stats CSVs and ui_output dirs, one rocpd db per process]
  O --> PK[pick rank 0's traced dispatch with the handoff's name, grid and block]
  PK --> AS[l3_att_summary.py: hotspots and stall classes]
  O --> CC[consistency with L2: name, grid, untraced median in band]
  PK --> PM[counters from rocpd pmc_events]
  AS --> VD[bottleneck verdict with evidence, directions]
  CC --> VD
  PM --> VD
  VD --> FD[findings.md with l3 JSON block and viewers]
  FD --> ACC[tools/accept.py l3 run_dir]
```

### S4. L3 auxiliary: standalone FlyDSL repro with KTRACE (A6)

```mermaid
flowchart TD
  I[user instruction or L2 handoff naming a kernel] --> RT[routing table in SKILL.md: family and repro entry]
  RT --> FL{FlyDSL kernel?}
  FL -->|no| REP[aiter op_tests or torch script repro, no KTRACE]
  FL -->|yes| SN[git archive FlyDSL HEAD into inputs/flydsl_src]
  SN --> AN[add coarse ktrace.range phases to the kernel copy]
  AN --> RUNK[run routed test with checkout build on PYTHONPATH, KTRACE env, one GPU]
  RUNK --> PF[artifacts/*.pftrace.gz and summary]
  REP --> FD[findings.md venue standalone]
  PF --> FD
  FD --> ACC[tools/accept.py l3 run_dir_aux]
```

### S5. Mono timeline conversion and L3 in-service (Goal 4, A7, backlog #4)

```mermaid
flowchart TD
  SV[server already runs with ATOM_MONO_TIMELINE and --enforce-eager] --> PT[prefix_rRANK_sS_I.pt files]
  OS[or an in-situ run L3 launches with those flags] --> PT
  PT --> MC[l3_mono_timeline.py with point names from the kernel source]
  MC --> J[artifacts/l3_mono_*.json.gz: pid per rank and layer, tid per CTA]
  J --> PU[Perfetto UI]
  J --> FD[findings: per-CTA phases, wait phases]
  MC -.-> TS[pytest -k mono on a synthetic tensor]
```

A server already under rocprofv3 ATT and PMC:

```mermaid
flowchart TD
  E[server_env holds ROCPROF_ADVANCED_THREAD_TRACE and ROCPROF_COUNTERS] --> R[resolve a relative ROCPROF_OUTPUT_PATH against /proc/server_pid/cwd] --> X[ask the user to stop the server, L3 never stops it]
  X --> O[after exit: that directory holds rank 0 stats CSVs and one rocpd db per process]
  O --> PK{rank 0 traced a dispatch with the handoff's name, grid and block?}
  PK -->|no| IS[findings: which dispatches were traced, run in situ, S3]
  PK -->|yes| AS[l3_att_summary.py: hotspots, counters, consistency]
  AS --> FD2[findings.md with l3 JSON block, venue in_service]
  FD2 --> ACC[tools/accept.py l3 run_dir]
```

### S6. Offline and remote inputs (Goal 2, backlog #3)

```mermaid
flowchart LR
  IN[host:path inputs] --> SSH{ssh BatchMode works?}
  SSH -->|yes| RS[rsync into inputs/host/] --> CO[clock_offset host: 3 round trips, min RTT midpoint]
  SSH -->|no| LIST[stop and list scp commands for a human]
  CO --> WARN{offset + uncertainty > 1 ms?}
  WARN -->|yes| FW[warning in findings]
  WARN -->|no| OK[recorded in clock_offsets]
```

L1 and L2 run unchanged on fetched files; nothing is launched.

### S7. Plugin and tests (A1, A2)

```mermaid
flowchart LR
  M[.claude-plugin/marketplace.json: plugin atom-profiling, three skills] --> V[claude plugin validate . on the host]
  T[tests/ synthetic fixtures, ATOM helpers loaded from ATOM_ROOT] --> PY[python3 -m pytest tests -q in the container]
```

## Decisions

Each names its basis (`code:`, `reference:`, `principle:`, or `measured`)
and its strongest rejected alternative.

### Layout

**D1. Plugin and marketplace.** One `.claude-plugin/marketplace.json`, one
plugin `atom-profiling` with `source: "./"` and a `skills` list of
`./skills/l1-serving`, `./skills/l2-forward-step`, `./skills/l3-kernel-pipeline`;
no `plugin.json`. Skill names: `atom-serving-profile`, `atom-step-profile`,
`atom-kernel-pipeline`. Basis: reference: jgong5/skills
`.claude-plugin/marketplace.json` serves its plugins this way. Rejected: a
`plugins/atom-profiling/.claude-plugin/plugin.json` subtree, one more manifest
and path level for one plugin.

**D2. Shared conventions document.** `shared/conventions.md`, read by each
SKILL.md as `<skill-dir>/../../shared/conventions.md`. With `source: "./"` the
whole repository is installed, so the relative path holds in the plugin cache.
Basis: reference: jgong5/skills `skills/agent-team/design.md` reads
`<skill-dir>/../auto-grilling/SKILL.md`. Rejected: a copy per skill, three
copies that drift (principle: Reuse existing code and dependencies first).

**D3. Shared code.** One module `shared/atomprof.py` with `atom_root()`,
`fetch()`, `clock_offset()`, `read_findings()`, `redact_env()` (D21) and
`REQUIRED`, the per-layer handoff keys and types. Skill scripts and
`tools/accept.py` import it by path.
Once built, `REQUIRED` is the source of truth for the keys listed under D6 and
`conventions.md` points to it. Basis: principle: Reuse existing code and
dependencies first; rules.md asks for a fact that must stay in step with code
to live in code. Rejected: a pip-installable package, an install step for one
module.

**D4. Scripts, recipes, tests.** Scripts and a per-format reading recipe
(`recipes.md`) sit in each skill directory; tests in `tests/<skill_dir>/`
with a `conftest.py` that puts the skill directory, and `shared/`, on
`sys.path`. Basis: reference: jgong5/skills keeps `skills/kernel-perf/*.py`
beside its SKILL.md and `tests/kernel_perf/conftest.py` inserts the skill
directory; principle: Follow the project's existing conventions. No native
format is read by two layers, so no recipe is shared. Rejected: a top-level
`scripts/` and `shared/recipes/`, which split a skill's material across trees.

### Conventions

**D5. Run directory.** `<run_dir>` given by the user, else
`./atomprof_runs/<layer>-<UTC %Y%m%dT%H%M%SZ>/`, holding `findings.md`,
`inputs/` (native outputs copied or fetched; remote ones under
`inputs/<host>/`) and `artifacts/` (everything a skill or tool wrote). Paths
in the JSON block are relative to `<run_dir>`. Basis: principle: The simplest
solution that meets acceptance; `accept.py` takes one directory. Rejected:
runs under `/tmp`, lost on a shared machine and outside `/workspace`.

**D6. Findings and handoff block.** `findings.md` is Markdown in the user's
language ending in a fenced `json` block, the last one in the file, with
`"layer"` and the keys below; `read_findings()` returns it and checks
`REQUIRED[layer]` by plain Python. Basis: the requirement fixes the format
(Goal 5); code: `import jsonschema` fails in the container. Rejected: JSON
Schema plus `jsonschema`, a new dependency for key and type checks.

| Layer | Required keys (nested keys after the colon) |
|---|---|
| l1 | `inputs`; `e2e`: `ttft_split_ms` (routing, prefill_queue, prefill_forward, kv_transfer_wait, first_decode; null where the topology has none), `itl_vs_batch`, `throughput`; `anomalies` (start_us, end_us, role, instance, series, regime); `forward_verdict`: `verdict` inside or outside, `itl_forward_share`, `ttft_forward_share`, `ttft_queue_share`; `clock_offsets` (host, offset_us, uncertainty_us, method); `intrusions`; `timeline`; `l2_handoff`: role, instance, suggested_window_s, step_regime, baseline_forward_ms; `viewers` |
| l2 | `capture`: instance, window, polluted_interval, server_profiler_flags, server_pid, server_env, inflation, l1_baseline_forward_ms; `ranks` (rank, trace); `rank_steps` (rank, steps, step_ms, compute_ms, collective_ms, wait_ms, straggler, dummy_share); `breakdown`: rank, categories, top_kernels, overlap_ms, graph_mode, launch_gap_share; `kernel_verdict`; `l3_handoff`: kernel, grid, block, registers, lds_bytes, time_share, shapes, shapes_source, step_regime, tp, dcp, family, server_env; `intrusions`; `viewers` |
| l3 | `run`: venue (in_situ, in_service, standalone), command, tool_flags, arch, consistency, perturbation; `pipeline`: any of att, counters, roofline, mono, ktrace; `verdict`: class, evidence; `directions` (text, confidence); `intrusions`; `viewers` |

`intrusions` records each profiler window, fallback collection, download
and install as `{kind, start_us, end_us, what}`, `kind` one of `window`,
`collection`, `download`, `install` (principle: Ask before touching shared
state).
`viewers` lists `{path, open_with}`.

**D7. ATOM_ROOT.** `Path(importlib.util.find_spec("atom").origin).parents[1]`,
never `/app/ATOM`, no override. Basis: the requirement and the owner fix
"from `import atom`"; code: `find_spec` locates the package without running
`atom/__init__.py`, which imports `atom.plugin.sglang`; in the container
`atom.__file__` is `/workspace/ATOM/atom/__init__.py`. Rejected: an
`ATOM_ROOT` override variable, which no requirement case needs (principle:
No generality for speculative needs). `conventions.md` lists each ATOM file
the skills read, with a one-line fallback summary in case it moves.

**D8. Remote inputs.** `fetch()` runs `rsync -a -e "ssh -o BatchMode=yes"`
into `inputs/<host>/`; a local path is copied; on ssh failure it raises with
one `scp` command per file, which the skill lists for a human. Basis: the
owner fixed rsync over ssh and the human fallback; code: `/usr/bin/rsync` and
`/usr/bin/ssh` exist in the container; `BatchMode=yes` turns a password prompt
into an error instead of a hang. Rejected: paramiko, a new dependency.

**D9. Clock offsets.** Per remote host, three
`ssh -o BatchMode=yes <host> python3 -c 'import time;print(time.time_ns())'`
round trips; offset = remote minus the local midpoint of the smallest-RTT
round trip, uncertainty = RTT/2. The local host is recorded as offset 0,
method `local`. Warn when |offset| + uncertainty exceeds 1 ms. Basis:
reference: the NTP offset estimate,
[RFC 5905 section 8](https://www.rfc-editor.org/rfc/rfc5905#section-8);
1 ms is a tenth of a decode inter-token interval on the order of 10 ms, the
shortest interval L1 compares across hosts (code: ATOM
`.github/scripts/atomesh/observability/export_report.py` panel `decode_itl`,
in milliseconds). Rejected: a 10 ms threshold, the size of one ITL, so a skew
that reorders one token's spans across hosts would pass.

**D10. Dependencies.** Each SKILL.md names the check, the offer and the
install command for its own tools; `conventions.md` states the rule and the
cache root `/workspace/.cache/atom-profiling/<tool>/<version>/`. No installer
code. Basis: each install is one download and unpack the agent runs after
consent; principle: The simplest solution that meets acceptance. Rejected: a
shared `ensure_tool()` helper for three short commands. Tools: Prometheus for
L1's fallback (D12), the ATT decoder (D21), and the optional `perfetto`
package (`pip install --target` into the cache).

**D11. Timelines.** Every converter writes gzipped Chrome trace JSON on
Unix-epoch microseconds, named `artifacts/<layer>_<what>[_<host or rank>].json.gz`,
opened in Perfetto UI. Basis: principle: Native outputs, converters only for
human eyes; code: ATOM `aiperf_to_chrome_trace.py: build_trace` already writes
Chrome JSON. Rejected: Perfetto protobuf, which needs the `perfetto` package
(`import perfetto` fails in the container).

### L1

**D12. Prometheus input.** One format, report-data.json, from (1) the
collector's `--output` directory; else (2) a running Prometheus, exported with
ATOM's `export_report.py --prometheus-url ... --save-data`; else (3) after
asking, ATOM's `collect_metrics.py --standalone <addr>` (or `--prefill`/`--decode`)
`-- sleep <N>`, N 60 s by default, with `ATOMESH_PROMETHEUS_BIN` pointing at a
Prometheus 3.5.0 cached under D10. Basis: code: `collect_metrics.py:
publish_report` writes `report-data.json`; its TSDB lives in a
`tempfile.TemporaryDirectory` removed at exit, so (1) leaves only that file;
`collect_metrics.py: ensure_prometheus` honours `ATOMESH_PROMETHEUS_BIN` and
otherwise downloads into the temporary directory each run. Rejected: an own
`/metrics` scraper for (3), new code and a second input format.

Case (3) starts a Prometheus process from L1, which principle: Observe; only
L3 launches reserves for L3. Goal 2 settles it: L1 "collects a bounded
interval itself only as a fallback", and the principle cites Goal 2 as its
source. The settlement stays narrow: (3) runs only after the user agrees, for
a bounded N, starts no ATOM process, only reads `/metrics`, and is recorded in
`intrusions`.

**D13. Timeline builder.** `l1_timeline.py` loads ATOM's
`.github/scripts/aiperf_to_chrome_trace.py` from ATOM_ROOT with `importlib`,
as `generate_aiperf_traces.py: load_converter` does, calls `build_trace`, adds
`metadata.origin_ns / 1000` to every `ts`, and appends one `"ph": "C"` counter
track per report-data panel series and instance (Unix seconds times 1e6).
Basis: code: `build_trace` writes `ts` relative to `origin_ns =
min(request_start_ns)` and returns `metadata.origin_ns`; AIPerf 0.8.0
`aiperf/common/models/record_models.py` defines `request_start_ns` as
`time.time_ns()`; report-data series are
`[unix_s, value]` pairs (`report-data.example.json`). principle: Reference
ATOM, never copy it. Rejected: an own AIPerf converter, a second copy of
ATOM's lane packing.

**D14. OpenTelemetry spans.** Read natively by L1's recipe when the user
names an OTLP JSON export, and used for the TTFT split; not added to the
timeline. Basis: code: ATOM `docs/observability/README.md` sends spans over
OTLP/HTTP to a collector the user runs, with spans `prefill_waiting`,
`prefill_forward`, `decode_forward`; A3 asks for AIPerf spans and Prometheus
counters only. principle: Native outputs, converters only for human eyes.
Rejected: converting spans into the timeline, for an input the acceptance
deployment does not enable.

**D15. TTFT split and forward verdict.** Per role and instance from
report-data panels: routing = `mesh_ttft` minus `prefill_ttft` (PD only);
prefill queue = `<role>_queue_time`; prefill forward =
`<role>_request_gpu_forward`; PD KV wait = `pd_kv_transfer`; first decode =
`decode_ttft` minus the KV wait (PD only); ITL against `decode_batch_size`.
Verdict: forward share of ITL = decode `<role>_gpu_forward` mean over
`decode_itl` mean, and of TTFT = prefill forward over TTFT, with the queue
share = queue over TTFT reported apart; TTFT is `api_ttft` when aggregated
and `mesh_ttft` under PD; "inside" when forward time is the larger part, all
three ratios reported. Basis: code: `export_report.py: latency_panels_for`
defines `api_ttft` for a standalone deployment and `mesh_ttft` otherwise;
`export_report.py: panels_for` defines the role panels, with roles
`("standalone",)` when aggregated; `atom/metrics/gpu.py: GPUForwardMetrics` keeps histograms
only. Rejected: a busy fraction from `rate(atom:gpu_forward_seconds_sum)`,
which needs the live TSDB that D12 (1) no longer has.

**D16. Anomaly windows.** `l1_timeline.py --anomalies` flags each 5 s report
step where a TTFT, ITL or queue-time p90 exceeds twice that series' run
median, merges adjacent steps, and tags each window with role, instance and
the batch-size and context panels in it. Basis: code: report-data.json uses
5 s steps (`meta.step`). Rejected: a z-score over the run, which assumes a
stationary baseline that an AIPerf run with warmup and drain lacks. Low
confidence (see below).

### L2

**D17. Window.** `l2_window.py <base_url> --seconds N` (default 4, 3-5
allowed) POSTs `/start_profile`, sleeps, POSTs `/stop_profile`, and writes
`artifacts/l2_window.json` with the Unix-ns time of each request and response
and both bodies; the polluted interval is [stop sent, stop answered]. It fails
when the stop response carries no `trace_dir`. The skill confirms first unless
the task authorises the window, and opens one instance at a time. Basis:
code: ATOM `atom/entrypoints/openai/api_server.py: start_profile, stop_profile`;
`ModelRunner.start_profiler` does nothing and still returns True when
`profiler_dir` is None, so a 200 from `/start_profile` proves nothing;
`ModelRunner.stop_profiler` returns `{"trace_dir", "elapsed"}` after the
synchronous export, but `LLMEngine.stop_profile` returns one result per
engine core, rank 0's alone: `engine_utility.py: _handle_stop_profile`
waits on `call_func("stop_profiler", wait_out=True)`, which reads the
primary output channel, and only rank 0 gets that channel's address
(`async_proc.py`, where the runner processes start). The owner
fixed 3-5 s, confirm first, one instance. Rejected: curl lines in SKILL.md,
with the polluted interval timed by hand.

**D18. Gathering traces.** The profiler root is the parent of a returned
`trace_dir`. The rank directories under it are the names
`ModelRunner.__init__` builds from the server's TP, DP and PP: `rank_<t>`
when DP is 1, else `dp<d>_tp<t>`, each prefixed `pp<p>_` when PP exceeds
1. Under `--enable-dp-attention`, `CoreManager.__init__` first multiplies
DP (and the local DP count) by TP and sets TP to 1, so `-tp 4` gives
`dp0_tp0` to `dp3_tp0`. TP, DP and PP come from the server's
`/proc/<pid>/cmdline` when local, parsed with ATOM's
`EngineArgs.add_cli_args` as `api_server.py` builds its parser, and are
asked for otherwise.
`l2_window.py` then waits, up to `ATOM_PROFILER_TIMEOUT` (300 s by
default), until every rank directory holds one
`*_ts_*.pt.trace.json.gz` with mtime after the start request and no
`.pt.trace.json` of the same stem beside it, and copies or fetches each
into `inputs/<instance>/<rank_dir>/`; a rank still missing at the limit
fails the window, named in findings. Basis: code:
`ModelRunner.start_profiler` names files
`<worker>_ts_<YYYYmmdd_HHMMSS>_<ms>.pt.trace.json.gz` under
`<torch_profiler_dir>/<rank_name>`; its `_on_trace_ready` exports to the
`.json` path, gzips it into the final name and only then removes the
`.json`, so a `.gz` with its `.json` beside it is still being written;
no response names a rank other than 0 (D17); `ATOM_PROFILER_TIMEOUT`
in `atom/utils/envs.py` is how long `LLMEngine.stop_profile` waits; ATOM's
`capture-trace` SKILL.md warns the directory keeps earlier traces.
Rejected: every rank directory found under the root, which picks up
directories of an earlier launch at another TP; copying the whole profiler
directory, which picks up earlier windows and capture traces.

When the user names existing traces, a local profiler directory or
`host:path` fetched as D8 does, L2 opens no window: it takes the newest
`*_ts_*.pt.trace.json.gz` per rank directory, or the files the user names.
Then `capture.window`, `polluted_interval` and `server_pid` are null,
`server_profiler_flags` come from the `Input Dims` check alone (D21),
`inflation` is null unless an L1 baseline is given, and `intrusions` lists no
window. Basis: Goal 3 allows reading existing traces; S6 fetches them.
Rejected: every trace in each rank directory, which mixes windows.

**D19. Rank x step table.** `l2_steps.py` loads, from ATOM_ROOT by path,
`tools/analyze_trace_summary.py` (`load_trace_events`, `parse_label`) and
`tools/parse_trace.py` (`decode_gpu_window`, `replay_kernels_in_window`,
`union_duration`). Per rank it selects steps whose label matches
`^(dummy_)?(eager_)?(prefill|decode)\[`; per step it takes the kernels inside
the label's GPU window and reports step time, compute (union of
non-collective kernels), collective (kernels matching a collective name
pattern), and pre-collective wait = this rank's collective time minus the
minimum across ranks at the same step index. `dummy_*` steps give the DP
dummy share. Basis: code: `atom/model_engine/run_labels.py` documents the
label kinds and the `bs`, `tok`, `ctx`, `dp` fields;
`analyze_trace_summary.extract_labeled_events` keeps only `prefill[`,
`decode[`, `propose_`, so it would drop eager and dummy steps;
`parse_trace.decode_gpu_window` finds a label's `gpu_user_annotation` by
`External id`, which also spans CUDAGraph replays whose kernels have no
per-kernel launch, and none of the three helpers depends on the step being a
decode. principle: Reference ATOM, never copy it. The min-excess wait needs
no clock alignment across ranks, which the owner reserved for cross-host
comparisons. Rejected: wait from collective start-time skew, which needs
aligned clocks.

**D20. Representative breakdown and verdict.** Rank 0, or the worst
straggler (step time over the cross-rank median by more than 10%) plus one
normal rank. `l2_steps.py --breakdown <rank>` groups kernels by a name-pattern
table (GEMM, attention, MoE, collective, norm/elementwise, copy, other); lists
top kernels with grid, block, registers and shared memory from the kineto
kernel args, each null where the trace lacks it, for L3 to fill (D25a);
overlap = compute time intersected with collective time; graph
versus eager from the label kind; launch gaps = GPU window minus the union of
its kernels. Verdict: "between kernels" when gaps exceed 20% of step time,
else "few kernels" when the top 5 hold over half of kernel time, else
"spread". Basis: the owner fixed the rank choice, and ruled the nulls on
PR #27; code: on CUDA, kineto kernel events carry `grid`, `block`,
`registers per thread` and `shared memory`; measured on gfx942 with the
container's torch 2.10.0+rocm7.2.4: kernels launched by `hipLaunchKernel`
or `hipExtModuleLaunchKernel` carry `grid` and `block` only, and
`hipGraphLaunch` replays carry neither; in a Kimi-K3 trace from gfx1250 on
HIP 7.16, `hipDrvLaunchKernelEx` launches lack both too;
`run_labels.py` separates `decode` (CUDAGraph) from `eager_decode`.
Rejected: Perfetto `trace_processor` SQL, which the owner made an optional
accelerator for large traces only. Low confidence (see below).

**D21. Capture context and derived shapes.** Server profiler flags and the
server environment from `/proc/<server pid>/environ` when local (asked
otherwise), cross-checked by the absence of `Input Dims` on `cpu_op` events;
the environment passes through `atomprof.redact_env()`, which replaces the
value of every name matching `TOKEN`, `KEY`, `SECRET` or `PASSWORD`
(case-insensitive) with `<redacted>`, and `server_pid` keeps the pid for
L3 (D23); `step_regime` in the L3 handoff is the label of the step the
kernel was timed in, verbatim;
inflation = window mean step time of the matching kind over L1's
`baseline_forward_ms`; shapes derived from the label's `bs`, `tok`, `ctx`
with the model's `config.json` and TP, marked `shapes_source: derived`, or
taken from `--mark-trace` capture traces when they exist. Basis: code:
`ModelRunner.start_profiler` reads `ATOM_PROFILER_RECORD_SHAPES`,
`_WITH_STACK`, `_PROFILE_MEMORY`, `_MORE` from the server environment;
`ModelRunner.start_capture_profiler` writes
`capture_traces/bs_<bs>_q_<q>_rank<r>.json.gz` only with `--mark-trace`;
ATOM `atom/config.py` reads `HF_TOKEN` from the environment, and findings are
written for humans to share (Goal 5). principle: No host-side cost by default.
Rejected: asking for a relaunch with `ATOM_PROFILER_RECORD_SHAPES=1`, which
L2 may not do (Goal 3); recording only `ATOM_*` names, which drops what L3
replays (D23).

### L3

**D22. One-step runner.** `l3_one_step.py` adds ATOM's
`EngineArgs.add_cli_args` plus `--bs`, `--input-length`, `--output-length`
and `--from-label <step_regime>`, which sets the prompts and the output
length from the handoff's step label. Prompts are token-id lists, not
text, so the run schedules exactly the label's tokens:
`prefill[bs=B tok=T ...]`, or `tok=T/R` when padded, gives B prompts
summing to T: the lengths in `ctx` when all are shown and sum to T (no
cached prefix), else T split evenly, the first T mod B one longer; output
length 1, and `--max-num-batched-tokens T` when T exceeds the engine's
default, so the prefill runs as one chunk. `eager_decode[bs=B ... ctx=C]` gives B prompts of C's values
less one when all are shown, else of the mean of the shown values less
one; output length 16. CUDAGraph `decode[bs=R/G ...]` or `decode[bs=G ...]`
gives G prompts, the graph's rows its kernels ran at, of the user's input
length or else 1024; output length 16. Without `--from-label`, `--bs` prompts
of `--input-length` tokens. A decode label's prompts are contiguous slices,
at random offsets, of AIPerf's corpus (`aiperf/dataset/generator/assets/shakespeare.txt`)
tokenized by the model's tokenizer; other prompts' token ids are drawn from
the model's vocabulary and differ per prompt. The step L3 reads is the run's
only prefill, or every decode but the last, which only surfaces the final
token (ATOM's deferred output). It builds the engine with
`EngineArgs.from_cli_args(...).create_engine()`, calls `generate` once with
`SamplingParams(max_tokens=<output length>, ignore_eos=True)` under a
`__main__` guard, and starts no profiler. It runs with `--enforce-eager` and
the handoff's TP. Basis: measured in spike #7: this runner (its
`one_step.py`) ran gpt-oss-120b TP4 on node-39 under rocprofv3 to a clean
exit, 5 of 5 runs; code: `atom/examples/profile_offline.py: main` always
calls `llm.start_profile()` and defaults `--torch-profiler-dir`, so it would
run kineto inside rocprofv3; measured: a runner without the `__main__` guard
died in `multiprocessing.spawn._check_not_importing_main` when the engine
spawned workers. Eager mode keeps CUDAGraph capture at engine start from
dispatching the target kernel once per captured batch size under ATT.
Measured in spike #39 (PR #40 at `f954c8a`, gpt-oss-120b TP4 on node-39,
`decode[bs=32 tok=32 d=32]`, five runs per variant by the developer and five
on idle GPUs in review): with random token ids and output length 2, the
decode `_moe_gemm_a16w4` down grid ran below 0.5x of L2's 0.197 ms in 10 of
10 runs; with corpus-text prompts and output length 16, reading the decodes
before the last, both decode grids fell within 0.5x-2x in 10 of 10 runs,
eager or CUDAGraph (gate-up 0.71-1.03x, down 0.55-0.75x); corpus text at
output length 2 left the down grid below the band in 4 of 10. Grids move
between two levels from run to run, so a grid near a band edge can flip.
code: `atom/model_engine/run_labels.py: build_run_label` writes `bs=<real>/<graph>`
on the CUDAGraph path when the graph is padded, `tok=<scheduled>/<running>`
when the forward runs padded rows, the eager path's scheduled `bs` and
`ctx` (the first three values and a count past five sequences), and no
`ctx` on the CUDAGraph path; an eager run at the real
batch would dispatch another grid than the graph replay did; `ScheduledBatch.context_lens`
(`atom/model_engine/scheduler.py`) is a prefill's cached plus scheduled
tokens and a decode's `seq.num_tokens`, the prompt plus the one generated
token; `LLMEngine.generate` hands its prompts to `LLMEngine.add_request`,
which takes `list[str | list[int]]` and encodes only a `str`; aiter
`RoutingData.n_blocks(n_rows, block_m)` sizes the MoE grid from the token
rows, so a token count off by one can change the prefill grid; measured in
spike #11: spike #7's text prompt of 1024 words ran 8200 tokens for 8
sequences, one more per sequence than asked, and `--max-num-batched-tokens
8192` chunked that prefill off its grid; `EngineArgs.max_num_batched_tokens`
defaults to 16384; `BlockManager.allocate` defers
hash registration to after the forward, so prompts in one batch share no
cached prefix. Rejected:
`profile_offline.py` as is, a second profiler in the process; the agent
choosing `--bs` and `--input-length` per run, a mapping retyped each time
and untested; text prompts, whose token count the tokenizer
decides and `T/B` rounding misses; random token ids at output length 2 for
a decode, which ran the decode MoE GEMM's down grid below the band (spike #39).

**D23. Environment and GPUs of the in-situ run.** L3 replays the served
instance's whole environment that L2 recorded (`server_env`), minus
`ATOM_PROFILER_*`, `ATOM_MONO_TIMELINE` (unless the mono venue asks for it)
and the device-visibility variables (`HIP_VISIBLE_DEVICES`,
`ROCR_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`), and asks for it when no L2
findings exist. A value L2 redacted is re-read from
`/proc/<server_pid>/environ` when that process still runs on this host, and
asked for otherwise; `run.command` records the environment through
`redact_env()`. It sets `HIP_VISIBLE_DEVICES` to TP GPUs that `rocm-smi`
shows idle, never the served instance's, which still hold its weights, and
records them in `run.command`; with fewer than TP idle GPUs it stops and asks
the user, never picking a busy one. Basis: measured: the container's default
environment failed to start `/workspace/ATOM`, each time for another reason:
the installed aiter lacks `aiter.ops.topk._FLYDSL_HERD_MAX_M`; the installed
flydsl is 0.3.1 against ATOM's required 0.5.0 or later; and gpt-oss MXFP4 on
gfx942 asserts `ATOM_USE_TRITON_GEMM or ATOM_USE_TRITON_MOE`
(`atom/model_ops/fused_moe_triton.py: _swizzle_mxfp4`); measured in spike #7:
the engine also needed `CK_DIR` (#8, since fixed in `/workspace/aiter`),
which no `ATOM_*`/`AITER_*` allow-list would carry, and ran on the GPUs
another user left free. Rejected: an
allow-list of `PYTHONPATH`, `ATOM_*` and `AITER_*`, which drops `CK_DIR` and
any variable the next environment problem adds.

**D24. rocprofv3 launch.** One rocprofv3 wrapping the whole process tree,
run with `artifacts/rocprof/` as its working directory:

```
ATOM_SHUTDOWN_TIMEOUT_S=600 HIP_VISIBLE_DEVICES=<g0,g1,...> \
rocprofv3 --kernel-trace --kernel-include-regex <target> \
  --kernel-iteration-range [<N>] \
  --att --att-gpu-index <g0> --att-library-path <decoder dir> \
  --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_MFMA SQ_INSTS_LDS SQ_INSTS_VMEM_RD \
        SQ_BUSY_CYCLES TCC_HIT_sum TCC_MISS_sum GRBM_GUI_ACTIVE \
  -d . -o run_%pid% -- python3 l3_one_step.py ...
```

Each process writes `run_<pid>_results.db` (rocpd SQLite, views `kernels`,
`pmc_events`); rank 0's process also writes
`stats_ui_output_agent_<a>_dispatch_<d>.csv` and `ui_output_agent_<a>_dispatch_<d>/`
per traced dispatch. `--kernel-include-regex` limits ATT and PMC to the
target; the kernel trace keeps every kernel, which D28 uses. The counting
run before it (D25a) is the same command without `--kernel-iteration-range`,
`--att*` and `--pmc`. `ATOM_SHUTDOWN_TIMEOUT_S` defaults to 600 s and is the
skill's knob for a longer decode. L3 starts the tree in its own process
group and kills that group when the run passes 900 s; a run that times
out, exits non-zero or leaves rank 0 without a stats CSV is retried once,
and a second failure stops the run with both logs named in findings.
Basis: measured in spike #7 (PR #9 at `c6a2af2`, gpt-oss-120b
TP4 on node-39, 5 of 5 runs, reproduced in review): this launch with three of
the counters exits 0 with rank 0's decoded CSVs in about 229 s against 69 s
unprofiled; with a shared `-o run` every process writes the same code-object
file names and the exit-time decode faults and hangs; rank 0 runs on the first
entry of `HIP_VISIBLE_DEVICES`, and `--att-gpu-index` takes that entry's
`rocm-smi` index, not the ordinal 0; rank 0's exit-time ATT decode takes 147 to 159 s, and ATOM
kills a worker after `ATOM_SHUTDOWN_TIMEOUT_S` (default 5 s,
`atom/utils/envs.py`; `atom/model_engine/engine_core.py`), which loses the
CSVs; rocprofv3's working directory receives its `.rocprofv3/` scratch.
Measured on gfx942 while drafting: the nine-counter set collects in one pass
together with ATT; code: `rocprofv3 --help` says a set needing two passes
fails the job. Rejected: `rocprof-compute profile`, which replays the
application per counter pass, each pass reloading a 120B engine; a
`sitecustomize` hook giving the tool environment only to `ModelRunner0`,
which spike #7 also ran cleanly, at the same wall time but with an import
hook to maintain; `rocprofv3 --attach`, under which rank 0 or rocprofv3
died with SIGSEGV in every spike run. The timeout and retry: measured in
spike #11 (PR #13 at `6e3be5f`): with `--pmc`, rank 0 intermittently aborts
with `HSA Err: 4118` and the tree hangs until killed (#12, root cause open
upstream), while each clean run of this launch in spikes #7 and #11 took
about 175 to 230 s, so
900 s leaves room for a slower dispatch without waiting out a hang for
long. Rejected: dropping `--pmc` to avoid the abort, which loses the
counters A5 asks for.

**D25. ATT decoder.** Detected as `librocprof-trace-decoder.so` on
`ROCPROF_ATT_LIBRARY_PATH`, in `/opt/rocm/lib`, or in
`/workspace/.cache/atom-profiling/rocprof-trace-decoder/0.1.6/`; when absent,
after consent, `rocprof-trace-decoder-manylinux-2.28-0.1.6-Linux.tar.gz` is
downloaded there and its `opt/rocm/lib` passed as `--att-library-path`.
Basis: code: `/opt/rocm/bin/rocprofv3: check_att_capability` searches
`--att-library-path` and `ROCPROF_ATT_LIBRARY_PATH` for that library;
reference: [release 0.1.6](https://github.com/ROCm/rocprof-trace-decoder/releases/tag/0.1.6)
ships the tarball and the repository README says ROCm 7.13 and later bundle
the library; measured: that tarball decoded ATT on gfx942 here. Rejected:
installing the .deb into `/opt/rocm`, which changes the image and is lost
when the container is recreated.

**D25a. Which dispatch L3 reads.** rocprofv3 picks the dispatches it
traces with ATT and PMC by a per-process count of each `kernel_id`'s
dispatches: iteration 1 by default, iteration N under
`--kernel-iteration-range [N]`. L3 reads, on rank 0, the last dispatch of
the handoff's kernel name with the handoff's grid and block in the step L3
reads (D22). A counting run (D24's command with kernel trace only) finds
it: in rank 0's `kernels` view, N is that dispatch's 1-based position among
the dispatches of its `kernel_id`, ordered by start. The ATT and PMC run
then passes `--kernel-iteration-range [N]`, and `l3_att_summary.py` takes
rank 0's traced dispatch with the handoff's name, grid and block in that
step, failing when there is none.
The step's forwards are found on rank 0 by ATOM's
`_fill_deferred_decode_ids_kernel`, which every decode forward launches
as it stages its input ids, before the model's kernels: a decode step's dispatches start at or after its first dispatch
and before its last, which opens the decode that only surfaces the final
token; a prefill step's are the later half of the name's dispatches before
the first decode, the earlier half being the warmup's, since the warmup and
the one-chunk prefill are both prefill-path forwards over every layer.
When the handoff's grid or block is null, the counting run supplies both:
among rank 0's dispatches of the handoff's kernel name in the step L3
reads, the grid and block holding the largest share of their total
duration, which every later step uses and findings record as chosen; null
registers and LDS come from the same trace's `vgpr_count`,
`accum_vgpr_count`, `sgpr_count` and `lds_size` of the picked dispatch.
Basis: the owner ruled on PR #27 and, on #23, that the run reads neither
the warmup, a prefill nor the deferred decode; code: the rocpd `kernels`
view carries grid, workgroup, register counts and LDS size for every
dispatch, where kineto records none on a graph replay (D20);
`atom/model_engine/model_runner.py: _stage_input_ids` calls
`fill_deferred_decode_ids` (`atom/model_ops/decode_input_ids.py`) on every
decode forward when output is deferred, to read the previous forward's
sampled ids on device; `atom/model_engine/scheduler.py: defers_output` holds
outside PP and a recurrent-state P/D producer; measured on spike #39's 20
runs: the dispatches between the first and the last such kernel reprint
its per-grid medians, 1080 `_moe_gemm_a16w4` dispatches (15 decodes) at
output length 16; on spike #11's bs 8 run, the halves before the first
decode hold 72 dispatches each, the warmup's at its 16384-token grids and
the prefill's at its own.
The last dispatch in the step, not the first, because the engine's warmup
runs first: `ModelRunner.warmup_model` runs one forward on `[0] * seq_len`
dummy tokens before any request, and a kernel whose grid does not depend on
the token count dispatches there at the handoff's grid too. Basis: measured
in spike #11 (PR #13 at `6e3be5f`, gpt-oss-120b TP4, bs 8, input 1024,
output 2, on node-39, 5 of 5 runs, reproduced in review):
`--kernel-iteration-range [37]` traced the 8200-token prefill's first
`_moe_gemm_a16w4` dispatch after the warmup's 36, with a decoded stats CSV
and 36 `pmc_events` rows, at 0.91-0.92x the untraced median; code:
`is_targeted_kernel` in rocprofiler-sdk `tool.cpp` at the 7.2.4 revision
`97f5574fe2` counts each `kernel_id`'s dispatches per process from 1;
measured while revising this design, on GPUs 0-3 without `CK_DIR`: the
counting run exited 0 in 73 s with the same `kernel_id`s, grids and
per-grid counts on rank 0 as the spike's ATT runs, giving N = 72 for the
prefill grid; `--kernel-iteration-range [72]` then exited 0 in 201 s and
traced that dispatch with a decoded stats CSV and 36 `pmc_events` rows, at
0.97x the untraced median, one run.
Rejected: `--max-num-batched-tokens` sized to the step, which traces the
warmup's dispatch on dummy tokens; `--selected-regions` with roctx around
the step, which in 7.2.4 fails every rank's db write once `--pmc` is set;
`--att-consecutive-kernels`, which still starts at each symbol's first
dispatch (all measured in spike #11); the first dispatch at the handoff's
grid, which is the warmup's when the warmup ran at that grid.

**D25b. In-service rocprofv3.** L3 takes the in-service venue for ATT and
PMC when L2's `server_env` holds `ROCPROF_ADVANCED_THREAD_TRACE` and
`ROCPROF_COUNTERS`. It reads the output only after the server exits, which
the user does: L3 asks and never stops it. The output directory is
`ROCPROF_OUTPUT_PATH` from that environment, else asked; a relative one,
such as the `.` that `-d .` exports, is resolved against
`/proc/<server_pid>/cwd` before L3 asks, while the process still runs, and
recorded in `run.tool_flags`. L3 copies rank 0's
stats CSVs and every rocpd db into `inputs/rocprof/` and reads them with
D26-D28. The dispatch it reads is the traced one on rank 0 with the
handoff's name, grid and block; with none, findings list the traced
dispatches and point to the in-situ run. `run.tool_flags` records the
server's `ROCPROF_KERNEL_FILTER_RANGE`, but L3 never proposes one for a
server: the server's count before a given request depends on its load, and
with no range set its iteration 1 falls in the warmup's dummy forward
(D25a), which D28's band then judges. Basis: code: `/opt/rocm/bin/rocprofv3`
exports `ROCPROF_ADVANCED_THREAD_TRACE`, `ROCPROF_COUNTERS`,
`ROCPROF_OUTPUT_PATH` and `ROCPROF_KERNEL_FILTER_RANGE` into the
application's environment, `ROCPROF_OUTPUT_PATH` as `-d` gave it, else its
own working directory; measured in spike #7: rank 0's ATT decode runs
at process exit, and ATOM kills a worker after `ATOM_SHUTDOWN_TIMEOUT_S`, so
findings warn when the server's value is below D24's 600 s. principle: Ask
before touching shared state. Rejected: `rocprofv3 --attach` to a running
server, which died in every spike #7 run.

**D26. ATT summary.** `l3_att_summary.py <rocprof dir>` reads each
`stats_ui_output_agent_*_dispatch_*.csv` (`CodeObj, Vaddr, Instruction,
Hitcount, Latency, Stall, Idle, Source`) and writes
`artifacts/l3_att_summary.json`: top instructions by `Stall` and by
`Latency`, and stall share per instruction class by mnemonic prefix. Given
the handoff's kernel, grid, block and per-call time, it also reads rank 0's
rocpd db with the standard `sqlite3` module, picks the dispatch (D25a), and
writes its counters (D27), the consistency result and the perturbation
(D28), so these rules are code with tests rather than queries an agent
retypes each run. Basis:
reference: [rocprofiler-sdk thread trace](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-thread-trace.html)
defines the columns; measured: the header on gfx942 matched. Rejected:
parsing the per-wave JSON files in `ui_output_*`, an undocumented layout,
when the CSV already aggregates per instruction; that directory stays for
ROCprof Compute Viewer.

**D27. Roofline and counters.** FLOPs and bytes come analytically from L2's
shapes and the kernel family, over the untraced median duration D28
takes, against gfx942 peaks the SKILL.md cites. D24's counters
give the instruction mix, occupancy (`SQ_BUSY_CYCLES` over `GRBM_GUI_ACTIVE`,
`SQ_WAVES`) and L2 hit rate, read from `pmc_events` of rank 0's db for the
dispatch D25a picks. Basis: D24's set fits one pass, and the shapes are
already in the handoff; measured in spike #7: with `--att`, `pmc_events`
holds rows only for the dispatches ATT selects, on every GPU. Rejected:
counter-measured FLOPs and bytes, a second engine launch or a larger single
pass nobody has shown to fit.

**D28. Consistency and perturbation.** In rank 0's `kernels` view, the
target's dispatches with the handoff's name, grid and block must exist, and
their median duration over the dispatches ATT did not select, in the step
L3 reads (D25a) for an in-situ run, must fall
within 0.5x-2x of L2's per-call time; otherwise findings show both values and
mark the verdict unconfirmed. Perturbation = the duration of the dispatch
D25a picks over that untraced median, plus the run's wall time. Basis: the
owner fixed the check against "kernel name, grid and time"; code: the rocpd
`kernels` view carries `kernel_id`, `grid_x/y/z`, `workgroup_x/y/z`,
`duration`; measured on spike #7's output (rank 0 db, run 1 of each
mechanism) and on D25a's decode probe: outside the engine's warmup
pass, each traced dispatch took 0.77x to 1.08x the untraced median of its
symbol and grid; in the warmup pass one run's first dispatch took 4.8x.
The same-device comparison holds at TP 1, where no untraced rank exists. Rejected: an exact duration match, which eager mode and ATT
serialisation never meet; the traced rank against the other ranks, which
also carry PMC on the same dispatches and so are not untraced. Low
confidence (see below).

**D29. Routing table.** A Markdown table in the L3 SKILL.md: kernel-name
pattern, family, repro entry (aiter `op_tests` and `op_tests/op_benchmarks`,
FlyDSL `tests/kernels`, else a minimal torch script on
ATOM's call path), KTRACE applicable (FlyDSL only). A repro's numbers count
only after its kernel name and grid match L2's. Basis: the owner fixed the
sources and the check; code: FlyDSL `tests/kernels/test_layernorm.py` imports
`kernels.norm.layernorm_kernel`. Rejected: a Python routing module, for a
judgement only the agent makes.

**D30. KTRACE on a standalone FlyDSL kernel.** Extract
`git -C <FlyDSL checkout> archive HEAD` into `inputs/flydsl_src/`, add coarse
`ktrace.range` phases to the kernel there, and run the routed test from that
tree with `PYTHONPATH=<checkout>/build-fly/python_packages:<tree>`,
`FLYDSL_KTRACE_ENABLE=1`, `FLYDSL_KTRACE_BLOCKS=0,0,0`,
`FLYDSL_KTRACE_DUMP_DIR=<run_dir>/artifacts` and one free GPU. The skill asks
for the checkout when the importable `flydsl` lacks `flydsl.expr.ktrace`.
Basis: code: FlyDSL `docs/ktrace_guide.md` records events only at
`ktrace.range` or `mark` annotations, allows one traced device per process,
and lists the `FLYDSL_KTRACE_*` settings; no module under FlyDSL `kernels/`
uses `ktrace`; measured: `/opt/venv` flydsl 0.3.1 has no `flydsl.expr.ktrace`,
while the checkout's `build-fly/python_packages` ran
`examples/07-ktrace_wave_timeline.py` on gfx942 and wrote `.pftrace.gz`
files. rules.md: a tree is a worktree or a `git archive` snapshot. Rejected:
annotating the checkout in place, which edits a shared tree (principle: Ask
before touching shared state).

**D31. Mono timeline converter.** `l3_mono_timeline.py <file.pt>...
[--points n0,n1,...]` loads each int64 `[layer][CTA][point]` tensor and, per
layer and CTA, emits an `X` slice from each reached (non-zero) point to the
next reached one, named from `--points` or `p<k>`; pid `r<rank> L<layer>`,
tid = CTA; ticks to microseconds at 100 MHz; each file anchored at its own
minimum stamp plus the file's mtime in epoch microseconds. Basis: code:
`atom/mono/runtime/timeline.py` documents the `<prefix>_r<rank>_s<S>_<i>.pt`
name, the tensor layout, `s_memrealtime` at 100 MHz and unreached points
left 0; point meanings are comments in each kernel (Kimi-K3: the comments
around `TL_POINTS` in `atom/models/kimi_k3/mono/kernels/layer.py`), so names
are an argument. A cross-rank wait shows as the duration of the phase that
waits, inside each CTA, with no assumption about clocks across devices.
Rejected: one anchor shared by all ranks, which assumes `s_memrealtime` is
synchronised across devices.

**D32. Bottleneck verdict.** One of memory, compute, latency/occupancy,
synchronisation, launch/tail, chosen from the roofline side (D27), the top
stall class in the ATT summary, occupancy from the counters, and wait phases
from a mono or KTRACE timeline when present; each verdict cites at least two,
and each direction carries high or low confidence. Basis: the requirement's
L3 findings contents. Rejected: a scoring script, since inputs differ per
venue and a formula hides which evidence decided.

### Checker, tests, gate

**D33. `tools/accept.py <layer> <run_dir>`.** Checks `REQUIRED[layer]`, then
the artifacts the block names: l1, the timeline parses, holds AIPerf `X`
events and `C` counter events, every `ts` lies in 1e15-1e17 (epoch
microseconds), `intrusions` holds no `window` entry, each clock offset has a
method; l2, one trace per rank directory D18 derives under `inputs/`, no `ATOM_PROFILER_*` flag set to 1,
when `capture.window` is set a polluted interval with start before end, else
no `window` entry in `intrusions`, a rank x step row per rank, an L3 handoff with
kernel and shapes, its grid and block positive integers unless null, and
every `server_env` value under a name `redact_env()` matches equal to `<redacted>`; l3, by venue, in-situ and
in-service need the stats CSV of the picked dispatch, non-empty hotspots and counters and a
consistency result,
standalone needs a repro command and, when `ktrace` is set, a `.pftrace.gz`
that gunzips; every layer needs viewers whose paths exist. It prints one line
per failed check and exits 1. Basis: A3-A6 list what the findings hold.
Rejected: key presence only, which passes a findings file naming a timeline
that does not exist.

**D34. Tests and gate.** pytest under `tests/` (`tests/shared/`,
`tests/tools/`, one directory per skill) on small synthetic fixtures the tests
write: AIPerf records, a report-data.json, a two-rank kineto trace with step
labels, a mono `.pt`, a stats CSV, a SQLite db with the rocpd `kernels` and `pmc_events` columns L3 reads, good and broken run directories for
`accept.py`. Tests of `l1_timeline.py` and `l2_steps.py` run ATOM's
converter and trace helpers from ATOM_ROOT, so they exercise code the PRs do
not add. No test needs a GPU. `gate_task` becomes `python3 -m pytest tests -q`
(A2), set in `.claude/agent-team.md` by T1. Basis: A2 fixes the command;
rules.md bars tests on prose; code: the container's `python3` is
`/opt/venv/bin/python3` with torch. Rejected: committed real traces as
fixtures; `_on_trace_ready` chunks its gzip because a trace JSON can reach
about 30 GB.

## Simpler alternative

Skills as prose only: three SKILL.md files and recipes, with the agent writing
throwaway code per run and no scripts beyond `tools/accept.py`. It fails A7,
which needs a converter that `pytest -k mono` selects, and A2 can then test
nothing but the checker; A3's epoch-aligned timeline would be rebuilt by hand
each run, against principle: Reuse existing code and dependencies first. A
single skill with three sections fails Goal 1 and A1 (exactly three skills,
no router).

## Low confidence

- **D16 anomaly factor 2x over the run median.** A reporting heuristic: no
  ground truth labels which windows are anomalous, so no measurement settles
  it. The agent reviews each window before it enters findings.
- **D20 cut-offs (10% straggler, 20% gaps, top 5 over half).** Heuristics
  for verdict words; the findings carry the underlying numbers, so a wrong
  word is visible and the numbers stay right. No measurement defines a
  correct cut-off.
- **D28 duration band 0.5x-2x.** The band compares an eager one-step run
  with the served instance (often CUDAGraph, under load), whose gap varies
  per kernel and regime; no measurement fixes a band for kernels not yet
  profiled. It only decides whether the verdict is marked unconfirmed, and
  both durations are always reported.

## Dependencies

Spike [#7](https://github.com/jgong5/atom_profiling_skills/issues/7),
closed by spike PR [#9](https://github.com/jgong5/atom_profiling_skills/pull/9)
at `c6a2af2`, unmerged (`refs/pull/9/head` keeps the scripts). Result:
whole-tree `rocprofv3 --kernel-trace --pmc --att` with `-o run_%pid%`, the
`rocm-smi` index for `--att-gpu-index` and `ATOM_SHUTDOWN_TIMEOUT_S=600`
collects rank 0's decoded ATT and PMC from the gpt-oss-120b TP4 one-step
engine with a clean exit, 5 of 5 runs; `--attach` failed. D22, D23, D24,
D25a, D27 and D28 rest on it.

Spike [#11](https://github.com/jgong5/atom_profiling_skills/issues/11),
closed by spike PR [#13](https://github.com/jgong5/atom_profiling_skills/pull/13)
at `6e3be5f`, unmerged (`refs/pull/13/head` keeps the scripts). Result:
`--kernel-iteration-range [N]` traces a later dispatch with ATT and PMC on
rank 0, N the 1-based per-process count of that `kernel_id`'s dispatches;
`[37]` caught the prefill's `_moe_gemm_a16w4` after the warmup's 36, 5 of 5
runs. `--max-num-batched-tokens` traces the warmup's dummy dispatch,
`--selected-regions` loses PMC, `--att-consecutive-kernels` never reaches a
later dispatch. With `--pmc`, rank 0 intermittently aborts and the tree
hangs ([#12](https://github.com/jgong5/atom_profiling_skills/issues/12),
backlog). D24's range, timeout and retry and D25a rest on it.

Spike [#39](https://github.com/jgong5/atom_profiling_skills/issues/39),
closed by spike PR [#40](https://github.com/jgong5/atom_profiling_skills/pull/40)
at `f954c8a`, unmerged (`refs/pull/40/head` keeps the scripts). Result:
corpus-text prompts and output length 16, reading the decodes before the
last, put both decode `_moe_gemm_a16w4` grids within D28's band in 10 of 10
runs, eager or CUDAGraph; random token ids at output length 2 did not. D22,
D25a and D28 rest on it.

No sync issue: this repository forks no upstream, and every ATOM interface
used exists at `adc8f9d8e4`.

## Summary

**Deliverable.** One plugin, `atom-profiling`, served from this repository as
its own marketplace: three independent skills, a shared conventions document,
the shared module, the scripts of each layer, `tools/accept.py`, README and
tests.

**Scope and non-goals.** As #1. In addition: no installer code (D10), no
OTLP converter (D14), no counter-measured roofline (D27), no change to
ATOM or FlyDSL checkouts (D22, D30).

**Change per file.**

| File | Content | Task |
|---|---|---|
| `.claude-plugin/marketplace.json` | D1 | T1 |
| `README.md` | install, the three skills, where runs go | T1 |
| `shared/conventions.md` | D5-D11: run dir, findings, `REQUIRED` pointer, ATOM_ROOT and the ATOM files read with fallbacks, `host:path`, clocks, dependencies, timeline naming | T1 |
| `shared/atomprof.py` | `atom_root`, `fetch`, `clock_offset`, `read_findings`, `REQUIRED` | T1 |
| `tools/accept.py` | D33 | T1 |
| `skills/*/SKILL.md` | frontmatter (name, description); body pointing at the conventions | T1 |
| `.claude/agent-team.md` | `gate_task: python3 -m pytest tests -q` | T1 |
| `tests/shared/`, `tests/tools/` | atomprof and accept.py | T1 |
| `skills/l1-serving/` SKILL.md body, `recipes.md`, `l1_timeline.py` | D12-D16 | T2 |
| `tests/l1_serving/` | builder and anomalies on fixtures, through ATOM's `build_trace` | T2 |
| `skills/l2-forward-step/` SKILL.md body, `recipes.md`, `l2_window.py`, `l2_steps.py` | D17-D21 | T3 |
| `tests/l2_forward_step/` | window against a stub HTTP server; steps and breakdown through ATOM's trace helpers | T3 |
| `skills/l3-kernel-pipeline/l3_mono_timeline.py`, `tests/l3_kernel_pipeline/test_mono_timeline.py` | D31 | T4 |
| `skills/l3-kernel-pipeline/` SKILL.md body, `recipes.md`, `l3_one_step.py`, `l3_att_summary.py`; `tests/l3_kernel_pipeline/` | D22-D30, D32 | T5 |

**Tasks.** Each is one PR; estimates are weighted lines (rules.md).

| Task | Depends on | Named result | Code | Tests |
|---|---|---|---|---|
| T1 scaffold | none | A1 lists the three skills; A2 green | 650 | 250 |
| T2 L1 | T1 | A3: `accept.py l1` exits 0 on the local deployment | 450 | 150 |
| T3 L2 | T2 (A4 needs A3's baseline) | A4: `accept.py l2` exits 0 | 550 | 200 |
| T4 mono converter | T1 | A7: `pytest tests -q -k mono` selects and passes | 90 | 70 |
| T5 L3 | T3 (A4's handoff), T4 | A5 and A6: `accept.py l3` exits 0 on both run dirs | 550 | 200 |

**Acceptance trace.**

| Item | Design part |
|---|---|
| A1 | D1, T1 |
| A2 | D34, every task's tests |
| A3 | S1; D5-D9, D12-D16, D33; T2 |
| A4 | S2; D17-D21, D33; T3 |
| A5 | S3; D22-D28, D32, D33; T5 |
| A6 | S4; D29, D30, D33; T5 |
| A7 | S5; D31, D34; T4 |
| Goal 2 remote inputs, backlog #3 | S6; D8, D9 |
| Goal 4 in-service, backlog #4 and #5 | S5; D31, D24-D26, D25b |
