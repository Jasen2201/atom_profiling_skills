# Project principles

These add to the agent-team default principles; nothing here overrides one of them.

## Observe by default; L3 and sysprof launch, each behind its gate
L1 and L2 never start or restart a service: they read what a running deployment already emits, and L2 only toggles the profiler the server was launched with. L3 launches processes, because its tools (ATT, PMC, mono timeline) can only be set at launch.
sysprof is the second exception, for the same reason: its in-process hook can be armed only at interpreter start. It starts its observers (node sampler, `/metrics` scraper, collectors), which are its measurement, in every mode; AIPerf in a sweep (attach and launch modes); and ATOM servers only in launch mode, from the user's own launch commands. Nothing that occupies a GPU or loads a server starts before `profile plan` has been shown and its gate passed: the user's confirmation or the task's recorded authority, then the site's optional `gate.acquire`. Each start is recorded as an intrusion.
Source: requirement Goals 2-4 and Non-goals; the owner's approval of sysprof's launch mode behind the resource gate.

## No host-side cost by default
Nothing a skill turns on by default adds op-level or host-side recording to a service: no per-step boxes in L1, no shape/stack/memory recording in L2. Such data is used when the deployment already has it, derived when it can be, and otherwise asked for.
sysprof is the exception: system-level profiling is what the user asked for, and its hook (per-phase spans, optional stack samples) is the requested measurement. `profile plan` lists the hook as an intrusion before anything runs, the skill states its per-span cost, and no other skill ever turns it on.
Source: requirement Goals 2-3 and Non-goals; for sysprof, the user's request for system-level profiling.

## Native outputs, converters only for human eyes
Agents read each tool's own output format through a reading recipe. A converter is written only when humans would otherwise have no timeline to open, and what it writes follows the shared naming convention on Unix-epoch microseconds.
Source: requirement Goal 5 and Non-goals.

## Reference ATOM, never copy it
Facts about ATOM -- launch flags, record_function labels, CI scripts, the capture-trace skill -- are read from the ATOM checkout `import atom` loads, at run time, with a short fallback summary in case a file moves.
Source: requirement Goal 5.

## Ask before touching shared state
Opening a profiler window on a shared service, downloading a binary or installing a package happens only after the user agrees, unless the task already authorises it; every intrusion is recorded in findings with the interval it disturbed.
Source: requirement Goals 3-4.

## Upstream defects are measured, not blocking
Defects in ATOM or its dependencies (Mooncake, aiter, rocprofv3) do not block this project's work: the skills measure and report them, a run's findings count them, and each gets an upstream issue labeled `agent-team/backlog` for the owner to raise. A profiling skill's job is to show what the deployment does, failures included, and this project cannot fix upstream code. Precedents: #12, #48, #49.
Source: [owner Ruling on #46](https://github.com/jgong5/atom_profiling_skills/issues/46#issuecomment-7360367240).
