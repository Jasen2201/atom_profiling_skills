---
name: atom-serving-profile
description: "Explain where serving time goes in an ATOM deployment on AMD GPUs (L1): TTFT split, ITL against batch size, throughput, anomaly windows and whether the forward pass dominates, from AIPerf records and ATOM's Prometheus metrics, with an epoch-aligned Perfetto timeline. Use when asked why an ATOM server is slow, where latency goes, or to profile serving end to end. Observes only; starts no service."
---

# atom-serving-profile

Layer 1 of the ATOM profiling skills: serving-level analysis that reads what a running deployment already emits and hands the forward-step layer a window to profile.

`<skill-dir>` is this skill's own directory: `${CLAUDE_PLUGIN_ROOT}/skills/l1-serving`
if that exists, otherwise the directory this file was read from. Read
`<skill-dir>/../../shared/conventions.md` first: it fixes the run directory,
the findings file and its handoff block, how ATOM is located, remote inputs,
clocks, dependencies and timeline naming for every layer.
