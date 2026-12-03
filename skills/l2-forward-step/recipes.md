# L2 reading recipes

How to read each format the forward-step layer meets. Read files with
`python3`, `gzip` and `json`; none needs a package beyond the standard
library. ATOM paths are relative to `atom_root()`.

## `artifacts/l2_window.json`

What `l2_window.py` writes, first when the window closes, again after
gathering.

- `start`, `stop`: each request's `sent_ns` and `answered_ns` (Unix
  nanoseconds), HTTP `status` and JSON `body`. The stop body's `traces`
  holds one `{trace_dir, elapsed}` per engine core (DP times PP of them,
  or DP times TP under `--enable-dp-attention`), each naming that core's
  rank 0 directory only; `elapsed` is rank 0's export time in seconds.
- `server_pid` (null in remote mode), `tp`, `dp`, `pp`, `dcp`: from the
  server's command line; `rank_dirs`: the rank directories waited on.
- `capture`: the findings block's `capture`, with `inflation` and
  `l1_baseline_forward_ms` null for the skill to fill. Times are Unix
  microseconds on this host's clock: `window` from the start answer to the
  stop request, `polluted_interval` from the stop request to its answer.
  `host` is the server's ssh host, or this host's name; `clock_offset` is
  `atomprof.clock_offset` of that host, taken before the window.
- `intrusion`: the `intrusions` entry, from the start request to the stop
  answer.
- `ranks`: `{rank, trace}` per gathered trace, paths relative to
  `<run_dir>`; a rank missing at the timeout is absent.

## Kineto trace `*_ts_*.pt.trace.json.gz`

One per rank and window, under `<torch_profiler_dir>/<rank_dir>/`, named
`<model>_ts_<YYYYmmdd_HHMMSS>_<ms>.pt.trace.json.gz` (local time of the
export). Load it with ATOM's `tools/analyze_trace_summary.py:
load_trace_events`, or `json.load(gzip.open(path, "rt"))`; a trace of a
few seconds is tens of MB unzipped, one with shapes or stacks several
times that.

- Top level: `traceEvents`, `baseTimeNanoseconds`, `distributedInfo`
  (`rank`, `world_size`), `deviceProperties`, `traceName`.
- Time: `ts` and `dur` are microseconds; `ts + baseTimeNanoseconds / 1000`
  is Unix-epoch microseconds, so a step can be placed against the window
  and the polluted interval in `l2_window.json`.
- `cat` values: `user_annotation` (CPU ranges: step labels, `ATOM::*`
  phases), `gpu_user_annotation` (the same labels projected onto the GPU
  stream, matched to the CPU label by `args["External id"]`), `kernel`,
  `gpu_memcpy`, `cuda_runtime` (HIP API calls: `hipLaunchKernel`,
  `hipModuleLaunchKernel`, `hipExtModuleLaunchKernel`, `hipGraphLaunch`),
  `cpu_op` (aten ops), `ac2g` (flow arrows).
- Kernel `args`: `device`, `stream`, `correlation`; `grid` and `block`
  only on kernels launched one by one (eager steps); a CUDAGraph replay's
  kernels carry neither, and no ROCm kernel carries `registers per thread`
  or `shared memory`. Collective kernels launched through
  `torch.distributed` add `Collective name`, `Group size`, `In msg nelems`
  and `dtype`.
- Shapes: a `cpu_op`'s `args["Input Dims"]` exists only when the server
  ran with `ATOM_PROFILER_RECORD_SHAPES=1` (or `ATOM_PROFILER_MORE=1`).

## Step labels

The `record_function` labels of `atom/model_engine/run_labels.py:
build_run_label`, one per forward on every rank: kinds `prefill`,
`decode` (CUDAGraph), `eager_decode`, and `dummy_` versions for an idle DP
rank. Fields: `bs` (`<real>/<graph>` when a graph is padded), `tok`
(`<scheduled>/<running>` when padded), `ctx` (prefill and eager paths;
the first values and a count when long), `p`/`d` (graph decode), `spec`,
`dp` (every DP rank's tokens and phase, this rank's marked `*`), `tbo=1`.
`tools/analyze_trace_summary.py: parse_label` reads the fields. A prefill
whose `tok` is far below its `ctx` hit the prefix cache.

## `l2_steps.py` output

- `rank_steps[]`: per rank, one entry per step in time order: `steps`
  (labels), `step_ms` (the label's GPU window), `compute_ms` (union of
  non-collective kernels), `collective_ms` (union of collective kernels),
  `wait_ms` (collective time minus the smallest across ranks at the same
  step index; the rank with the smallest arrived last), and
  `mean_step_ms`, `straggler`, `dummy_share`. Ranks are compared step by
  step by index, so they must hold the same steps; check the labels when
  their counts differ.
- `input_dims`: whether any `cpu_op` carries `Input Dims`.
- `breakdown`: over the chosen rank's steps of one kind: `categories`
  (kernel ms by name pattern, `l2_steps.py: CATEGORIES`), `top_kernels`
  (per name, grid and block: `calls`, `total_ms`, `per_call_ms`,
  `time_share` of the summed step time, the first `step_regime` it ran in,
  and `grid`, `block`, `registers`, `shared_memory`, null where the trace
  lacks them), `overlap_ms`, `graph_mode` (`graph`, `eager` or `mixed`),
  `launch_gap_share`.

## Capture traces

With `--mark-trace` and `--torch-profiler-dir` on the server,
`ModelRunner.start_capture_profiler` writes
`<torch_profiler_dir>/<rank_dir>/capture_traces/bs_<bs>_q_<q>_rank<r>.json.gz`
while CUDAGraphs are captured at startup, one per batch size. Read it like
a window trace. It holds `Input Dims` only under the same
`ATOM_PROFILER_RECORD_SHAPES` setting as a window trace; then the shapes of
each op are there for the graph of that batch size.
