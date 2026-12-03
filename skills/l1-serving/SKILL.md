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

L1 observes. It never starts, restarts or reconfigures a service and never
opens a profiler window: everything it reads is already emitted by ATOM and
AIPerf. Its one exception is the fallback collection in step 3, which only
scrapes `/metrics`, and only after the user agrees.

## Inputs

Ask for whatever the user or the task has not named:

- the deployment: aggregated (one server, role `standalone`) or PD
  (prefill, decode and the mesh router), and each server's address;
- AIPerf's `profile_export.jsonl` from the run to explain (in AIPerf's
  `--output-artifact-dir`);
- the Prometheus source: a collector `--output` directory holding
  `report-data.json`, a running Prometheus URL, or neither;
- an OpenTelemetry OTLP JSON export, when the deployment sends spans;
- for each input on another host, `host:path`.

`<recipes>` is `<skill-dir>/recipes.md`: how to read each of these formats.
Read the section of a format before reading a file in it.

## Steps

1. **Run directory.** Create `<run_dir>` with `inputs/` and `artifacts/`
   as the conventions say (`l1-<UTC stamp>` by default).
2. **Fetch and clocks.** Copy or fetch every input with
   `fetch([...], <run_dir>)` from `<repo>/shared/atomprof.py`. Record
   `clock_offset(<host>)` for this host and for every host an input came
   from, in `clock_offsets`; repeat any `warning` in the prose. If `fetch`
   raises, list its `scp` commands for the user and stop.
3. **report-data.json.** One of, in this order:
   1. the collector's output: `<output>/report-data.json`;
   2. a running Prometheus: run ATOM's
      `python3 <atom_root>/.github/scripts/atomesh/observability/export_report.py
      --prometheus-url <url> --deployment standalone|pd --start <t0> --end <t1>
      --output <run_dir>/artifacts/report.html --save-data <run_dir>/inputs/report-data.json`
      with `<t0>`, `<t1>` the AIPerf run's first request start and last end
      (Unix seconds, from the records);
   3. neither: ask the user before collecting. On consent run ATOM's
      `python3 <atom_root>/.github/scripts/atomesh/observability/collect_metrics.py
      --output <run_dir>/inputs/metrics --model <model> --standalone <addr>`
      (PD: `--prefill <addr> --decode <addr> --mesh <addr>`, each repeatable)
      `-- sleep <N>`, N 60 s unless the user says otherwise, while the
      traffic to explain runs. It needs Prometheus 3.5.0: when
      `ATOMESH_PROMETHEUS_BIN` and `prometheus` on `PATH` are both unset,
      offer to install it into the cache, and on consent run
      `mkdir -p /workspace/.cache/atom-profiling/prometheus/3.5.0 && curl -sSL https://github.com/prometheus/prometheus/releases/download/v3.5.0/prometheus-3.5.0.linux-amd64.tar.gz | tar -xz --strip-components=1 -C /workspace/.cache/atom-profiling/prometheus/3.5.0`
      and export `ATOMESH_PROMETHEUS_BIN` as the `prometheus` binary there.
      Record the collection as an `intrusions` entry of kind `collection`
      over the `sleep`, and the download as kind `download`.
   `<atom_root>` is `atom_root()` from `atomprof.py`.
4. **Timeline and breakdown.** Run
   `python3 <skill-dir>/l1_timeline.py --aiperf <run_dir>/inputs/.../profile_export.jsonl
   --report <run_dir>/inputs/.../report-data.json --out <run_dir>/artifacts --anomalies`.
   When AIPerf or report-data came from another host, pass that host's
   `offset_us` from `clock_offsets` as `--aiperf-offset-us` or
   `--report-offset-us`: each is subtracted from that input's times as it
   loads, so both sit on this host's clock. Under PD, pass
   `--chunked-transfer` when the prefill uses Mooncake chunked transfer,
   which its command line or `GET /kv_transfer_info` shows (`<recipes>`,
   PD transfer path). It loads ATOM's
   `aiperf_to_chrome_trace.py: build_trace`, moves its timestamps to
   Unix-epoch microseconds, adds one counter track per report-data panel
   and instance, and writes
   `artifacts/l1_timeline.json.gz` and `artifacts/l1_breakdown.json`. Pass
   `--phase all` to keep AIPerf's warmup records. It fails when
   report-data lacks the ITL, TTFT or forward panels the verdict needs:
   say which panel is missing and why (most often the server ran without
   `ATOM_ENABLE_METRICS_DEVICE_TIMER=1`, which the `gpu_forward` panels
   need).
5. **Read the breakdown.** In `l1_breakdown.json`:
   - `e2e.ttft_split_ms`: routing (relay path: mesh TTFT minus prefill
     and decode TTFT, since the router sends decode only after prefill
     answers; chunked transfer: mesh minus decode TTFT, since both leave
     together and prefill queue and forward overlap the KV wait), prefill
     queue, prefill forward, KV-transfer wait, first decode (decode TTFT
     minus the KV wait); null where the topology has none. Means of the
     report's 5 s points in `e2e.means_window_s`: from the AIPerf phase's
     first request plus the report's rate window to its last response, so
     no point's rate window reaches into warmup or the time before the
     phase. When the phase is shorter than the rate window the start is the
     phase's first request and the means include earlier traffic; say so.
     Routing is a difference of means of separate histograms, so it can
     come out slightly negative; report it as computed.
   - `e2e.itl_vs_batch`: ITL mean and p90 per rounded decode batch size,
     over every report point;
     `e2e.per_instance`: each instance's millisecond panels, to compare
     instances of one role.
   - `forward_verdict`: `itl_forward_share` (GPU forward step over ITL),
     `ttft_forward_share` (prefill GPU forward over TTFT) and
     `ttft_queue_share` (queue over TTFT); `inside` when the forward is
     more than half of both ITL and TTFT, else `outside`. Say which share
     decides it, and where the rest goes (queue, routing, KV wait, or the
     host gap between steps).
   - `anomalies`: report steps whose p90 TTFT, ITL or queue time exceeds
     twice the run median, merged when adjacent, with the instance's batch
     size and context tokens over the window. Review each window against
     the timeline and the AIPerf records inside it (warmup, drain, a burst
     of long prompts) before it enters findings; drop or annotate a
     window you can explain as load-pattern rather than server behaviour.
   - `l2_handoff`: the decode role's instance with the longest mean
     forward step, a 4 s window, its median batch size and context, and
     its mean forward step as `baseline_forward_ms`, all over
     `e2e.means_window_s`. Change the instance or regime when the
     findings point elsewhere, and say why.
   When the user gave OTLP spans, read them by `<recipes>` and use their
   `prefill_waiting`, `prefill_forward` and `decode_forward` durations to
   confirm or correct the split; spans stay out of the timeline.
6. **Findings.** Write `<run_dir>/findings.md` in the user's language:
   where serving time goes, the TTFT split and, under PD, which transfer
   path (relay or chunked) it assumed and how that was established, ITL
   against batch size, throughput, each anomaly window and what explains
   it, the verdict and what it means for the next step, clocks, and how to
   open the timeline. End with the json block: `"layer": "l1"`, `inputs` (the
   paths under `inputs/`), `clock_offsets`, `intrusions`, and from
   `l1_breakdown.json` `timeline`, `e2e`, `forward_verdict`, `anomalies`,
   `l2_handoff` and `viewers`. Add `artifacts/report.html` to `viewers`
   (open with a browser) when ATOM wrote one.
7. **Check.** Run `python3 <repo>/tools/accept.py l1 <run_dir>` and fix
   every line it prints before reporting.
