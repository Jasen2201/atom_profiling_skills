---
name: atom-kernel-pipeline
description: "Explain why one GPU kernel in an ATOM model is slow on AMD Instinct (L3): rocprofv3 ATT and PMC counters on a one-step engine run, an in-service rocprofv3 capture, a standalone repro with FlyDSL KTRACE, or ATOM's mono timeline, ending in a bottleneck verdict with evidence. Use when asked to profile or explain a specific kernel's pipeline, stalls, occupancy or roofline position."
---

# atom-kernel-pipeline

Layer 3 of the ATOM profiling skills: kernel-pipeline analysis, the only layer that launches processes.

`<skill-dir>` is this skill's own directory: `${CLAUDE_PLUGIN_ROOT}/skills/l3-kernel-pipeline`
if that exists, otherwise the directory this file was read from. Read
`<skill-dir>/../../shared/conventions.md` first: it fixes the run directory,
the findings file and its handoff block, how ATOM is located, remote inputs,
clocks, dependencies and timeline naming for every layer.

## Routing table

Route a kernel named by the user or by L2's `l3_handoff` to a repro entry.
Find where its name is defined: `grep -rn "<name without a trailing _<n>>"`
under the FlyDSL checkout's `kernels/` and the aiter the server imports
(`server_env` `PYTHONPATH`, else `import aiter`). A FlyDSL `@flyc.kernel`
`def <stem>` appears in a trace as `<stem>_<n>`, for example
`layernorm_kernel_0`.

The first row that matches wins.

| Kernel name | Family | Repro entry | KTRACE |
|---|---|---|---|
| `<stem>_<n>`, `def <stem>` under FlyDSL `kernels/<family>/` | the `kernels/` subdirectory: `norm`, `gemm`, `moe`, `attention`, ... | FlyDSL `tests/kernels/test_*.py` that imports that module, else a `tests/kernels/bench_*.py` that does, else a minimal script that builds and launches the kernel from that module | yes |
| defined under aiter `aiter/ops/flydsl/` (`topk_per_row_argmax_*`) | the aiter op | the aiter `op_tests/` file that imports the `aiter/ops/*.py` entry calling the kernel's wrapper (`topk_per_row_argmax_*`: `aiter/ops/topk_select.py`, so `python3 op_tests/test_topk_select.py -k 1`) | no |
| `Cijk_*` | GEMM (hipBLASLt) | aiter `op_tests/test_gemm_a16w16.py` | no |
| `_moe_gemm_*`, `_reduce_grouped_*`, `_ep_*` | MoE (aiter Triton) | aiter `op_tests/triton_tests/moe/`, `op_tests/op_benchmarks/triton/` | no |
| `aiter::*rmsnorm*`, `*layernorm*` | norm | aiter `op_tests/test_rmsnorm2d*.py`, `test_layernorm2d*.py` | no |
| `ck_tile::FmhaFwdKernel*`, `*fmha*`, `*mha*` | attention prefill | aiter `op_tests/test_mha*.py` | no |
| `paged_attention_*`, `aiter::pa_*` | attention decode | aiter `op_tests/test_pa*.py` | no |
| `*rope*cache*`, `*topk*` | rope and KV cache, top-k | aiter `op_tests/test_rope.py`, `triton_tests/rope/`, `test_topk*.py` | no |
| `ncclDevKernel_*`, `aiter::*allreduce*`, `*reduce_scatter*`, `*allgather*` | collective | aiter `op_tests/multigpu_tests/` | no |
| anything else (`triton_poi_*`, `at::native::*`, `vllm::*`) | torch glue | a minimal torch script calling the op the way ATOM's model code does | no |

A repro's numbers count only once its kernel name and grid match L2's:
rocprofv3 reports `Grid_Size_*` in work-items, so divide by `Workgroup_Size_*`
before comparing with the kineto grid, which counts workgroups. Pick the
test case or shape that matches the handoff's `shapes`.

## Standalone venue

Use it when the user asks for a repro outside ATOM, or for a FlyDSL kernel's
phases. Run on one GPU that `rocm-smi` shows idle (`HIP_VISIBLE_DEVICES=<g>`).

1. Route the kernel. Without a FlyDSL row, run its repro entry with the
   `PYTHONPATH` from the handoff's `server_env`, so it imports the aiter and
   FlyDSL the server did (ask the user for it without a handoff), under
   `rocprofv3 --kernel-trace --stats -d <run_dir>/artifacts/rocprof -o repro
   --output-format csv -- <repro>`, check name and grid, and skip to step 6;
   `run.perturbation` is null there.
2. FlyDSL checkout: the user's, or the root of an importable `flydsl` that
   lives in `<checkout>/build-fly/python_packages`. Check
   `PYTHONPATH=<checkout>/build-fly/python_packages python3 -c "import flydsl.expr.ktrace"`;
   ask for a checkout with a ktrace build when it fails.
3. Snapshot it; never edit the checkout:
   `mkdir -p <run_dir>/inputs/flydsl_src && git -C <checkout> archive HEAD | tar -x -C <run_dir>/inputs/flydsl_src`.
   Record `git -C <checkout> rev-parse HEAD` in `run.tool_flags`.
4. In the snapshot's copy of the kernel, import `ktrace` from `flydsl.expr`
   and wrap three to five coarse phases (loads, the main loop, a reduction,
   the epilogue) in `with ktrace.range("<phase>"):`, as
   `recipes.md` (KTRACE) shows. Save `diff -u <checkout>/<file> <snapshot>/<file>`
   as `artifacts/ktrace_phases.diff`.
5. From the snapshot's root, with `PYTHONPATH=<checkout>/build-fly/python_packages`
   and the shape the test is told to run (`-k`, or a variable it reads such as
   `ROCDSL_LAYERNORM_SHAPES=64,8192,bf16`), run the routed test twice under rocprofv3:
   untraced with `FLYDSL_KTRACE_ENABLE=0 ... -o untraced -- python3 -m pytest
   <test>::<case> -p no:cacheprovider`, then traced with
   `FLYDSL_KTRACE_ENABLE=1 FLYDSL_KTRACE_BLOCKS=0,0,0
   FLYDSL_KTRACE_DUMP_DIR=<run_dir>/artifacts ... -o ktrace --` and the
   collecting wrapper in `recipes.md` (KTRACE), which writes
   `artifacts/<kernel>_ktrace.pftrace.gz` and `artifacts/ktrace_summary.json`.
6. Write findings with venue `standalone`: `run.command` the traced command
   line, `run.tool_flags` the KTRACE and rocprofv3 settings,
   `run.consistency` the name and grid check against L2 (null without a
   handoff), `run.perturbation` the kernel's median duration traced and
   untraced, from the two `*_kernel_trace.csv`, and their ratio; `pipeline.ktrace` the
   `.pftrace.gz` paths and `pipeline.ktrace_summary` the summary path. Base
   the verdict on the per-wave phase times and the stats, and list each
   `.pftrace.gz` in `viewers` with Perfetto UI.
7. `python3 <repo>/tools/accept.py l3 <run_dir>`.
