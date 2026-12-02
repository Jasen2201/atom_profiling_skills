---
name: atom-step-profile
description: "Break down one ATOM forward step across ranks on AMD GPUs (L2): a short torch-profiler window on a running server, or existing kineto traces, giving a rank x step table, stragglers, compute versus collective time and the top kernels. Use when asked what a prefill or decode step spends its time on, which rank is slow, or which kernel to look at next. Opens a profiler window only after the user agrees."
---

# atom-step-profile

Layer 2 of the ATOM profiling skills: forward-step analysis over per-rank kineto traces, handing the kernel-pipeline layer one kernel with its grid, block and shapes.

`<skill-dir>` is this skill's own directory: `${CLAUDE_PLUGIN_ROOT}/skills/l2-forward-step`
if that exists, otherwise the directory this file was read from. Read
`<skill-dir>/../../shared/conventions.md` first: it fixes the run directory,
the findings file and its handoff block, how ATOM is located, remote inputs,
clocks, dependencies and timeline naming for every layer.
