# ATOM profiling skills

A Claude Code plugin, `atom-profiling`, with three skills that profile an
[ATOM](https://github.com/ROCm/ATOM) deployment on AMD GPUs one layer at a
time. Each layer reads native tool outputs and writes findings whose closing
JSON block is what the next layer reads.

| Skill | Layer | Answers |
|---|---|---|
| `atom-serving-profile` (`skills/l1-serving`) | L1 serving | Where serving time goes: TTFT split, ITL against batch size, anomaly windows, whether the forward pass dominates. |
| `atom-step-profile` (`skills/l2-forward-step`) | L2 forward step | What one forward step does across ranks: stragglers, compute versus collective, top kernels. |
| `atom-kernel-pipeline` (`skills/l3-kernel-pipeline`) | L3 kernel pipeline | Why one kernel is slow: rocprofv3 ATT and PMC, KTRACE or the mono timeline, and a bottleneck verdict. |

## Install

This repository is its own marketplace:

```
claude plugin marketplace add jgong5/atom_profiling_skills
claude plugin install atom-profiling@atom-profiling-skills
```

The skills run their tools (ATOM, AIPerf, rocprofv3, FlyDSL) wherever ATOM
runs, usually a ROCm container; they find ATOM through `import atom`.

## Runs

Each run writes `./atomprof_runs/<layer>-<UTC timestamp>/` unless you name a
directory: `findings.md`, `inputs/` and `artifacts/`.
[shared/conventions.md](shared/conventions.md) describes the layout and the
findings block.

## Development

The design is in [docs/](docs/README.md). Tests run with
`python3 -m pytest tests -q`.
