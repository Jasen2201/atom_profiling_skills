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
