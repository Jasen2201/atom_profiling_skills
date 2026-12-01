---
repo: jgong5/atom_profiling_skills
integration_branch: main
# Trivially green until the first scaffold task replaces it with the test suite.
gate_task: true
design_entry: docs/README.md
remote: origin
---
The skills profile ROCm/ATOM; everything they run (ATOM servers, AIPerf,
rocprofv3, FlyDSL) runs in the ROCm container. Validation that needs MI355
(gfx950, multi-host) is out of local acceptance and lives in owner-driven
issues labeled `agent-team/backlog`.

Run commands the way `.claude/agent-team.local.md` says when it exists.
