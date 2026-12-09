# L1 reading recipes

How to read each native input of the serving layer. Read files with
`python3` and `json`; none needs a package beyond the standard library.
ATOM paths are relative to `atom_root()`.

## AIPerf `profile_export.jsonl`

One JSON object per request, written by AIPerf into its
`--output-artifact-dir` (`profile_export_aiperf.json` beside it is the
run summary).

- `metadata`: `request_start_ns` and `request_end_ns` (Unix nanoseconds,
  `time.time_ns()`), `benchmark_phase` (`warmup` or `profiling`; only
  `profiling` counts by default), `x_request_id`, `conversation_id`,
  `turn_index`, `session_num`, and correlation ids.
- `metrics`: each value wrapped as `{"value": ..., "unit": ...}`; read it
  with ATOM's `aiperf_to_chrome_trace.py: metric_value`. Useful ones:
  `time_to_first_token` and `inter_token_latency` (ms),
  `full_decode_duration` (ms), `request_latency` (ms),
  `input_sequence_length` and `output_sequence_length` (tokens),
  `http_req_waiting` and `http_req_sending` (ms).
- `error`: null, or the failure as `{type, message, cause_chain}`; a
  failed request still has its times.

To find the requests inside a window `[start_us, end_us]`, compare
`request_start_ns / 1000` and `request_end_ns / 1000` with it.

## `report-data.json`

What ATOM's collector (`collect_metrics.py`) or `export_report.py
--save-data` writes; the panel definitions are
`export_report.py: panels_for` and `latency_panels_for`, and
`report-data.example.json` shows the layout.

- `meta`: `start`, `end` (Unix seconds), `step` (5 s), `window` (the PromQL
  rate window, 60 s or more), `instances` (`{role, instance}` scraped),
  `notes` and, from the collector, `benchmark_end` and `collection_end`
  (points after `benchmark_end` include post-run traffic).
- `panels[]`: `id`, `title`, `role` (`standalone` when aggregated,
  `prefill` or `decode` under PD, `overall` for the mesh), `unit`
  (`ms`, `requests`, `tokens`, `%`), `series` (aggregate over instances)
  and `instances` (`{address: {"series": ...}}`).
- `series`: `{statistic: [[unix_s, value_or_null], ...]}`. Latency and
  workload panels have `mean`, `p50`, `p90`, `p95`, `p99`; each point
  summarizes the preceding `window` seconds, so a short burst spreads over
  that many seconds. Queue panels have `running`, `waiting`,
  `waiting_kv`; KV-block panels `used`, `evictable`, `vacant` (%); cache
  panels `reuse`, `gpu`, `lmcache` (%). `null` is no observation in the
  window, not zero.
- Panels with `kind: "requests"` (`*_request_context_tokens`) hold
  `records` of `{timestamp, request_id, sequence_id, context_tokens,
  instance}` instead of series, and only when the server ran with
  `--enable-request-context-metrics`.

Panels the breakdown uses, with `<p>` the prefill role and `<d>` the
decode role (both `standalone` when aggregated):

| Panel | What it is |
|---|---|
| `api_ttft` / `mesh_ttft` | user-visible TTFT, aggregated / PD |
| `prefill_ttft`, `decode_ttft` | each PD server's local TTFT |
| `decode_itl` | inter-token latency |
| `<p>_queue_time` | engine receipt to first forward dispatch |
| `<p>_request_gpu_forward` | sum of a request's prefill-chunk batch times |
| `<d>_gpu_forward`, `<p>_gpu_forward` | one GPU forward step; needs `ATOM_ENABLE_METRICS_DEVICE_TIMER=1` |
| `pd_kv_transfer` | PD KV-transfer wait on decode |
| `decode_batch_size` | real decode rows per forward |
| `prefill_context_tokens`, `decode_context_tokens` | batch context tokens |

## PD transfer path

No report-data series tells the relay path from chunked transfer; the
prefill server's configuration does. Chunked transfer is on when the
prefill's `--kv-transfer-config` JSON (its `cmdline`, NUL-separated as in
`/proc`) has a Mooncake producer entry with `"enable_chunked_transfer":
true`, or when `curl -s <prefill>/kv_transfer_info` returns a
`chunked_transfer` key (ATOM `atom/entrypoints/openai/api_server.py:
kv_transfer_info`). Otherwise the router takes the relay path.

## Failure counts

`l1_timeline.py` reads these lines; the ATOM and AIPerf code that writes
them is listed in `shared/conventions.md` (Locating ATOM).

- Decode server log (the console output of `atom.entrypoints.openai_server`,
  as the launch redirected it): a failed KV receive logs `[CONSUMER] req
  <id> failed; ...` and, once the failure is reported, `[CONSUMER] Producer
  reported transfer failure for req <id>`. Each TP rank logs its own copy,
  so one request can appear several times; count distinct ids per log. Ids
  belong to the decode server, so two servers can reuse one. Lines are
  stamped `%H:%M:%S` with no date or zone, so they cannot be placed in a
  run: the whole log is counted. The prefill's `[PRODUCER] transfer failed`
  lines are not read: they miss a failure the consumer declares after its
  producer goes silent.
- AIPerf `logs/aiperf.log`: at the end of each phase, `Phase <phase>
  (<kind>) complete | completed=<n>, cancelled=<n>, errors=<n> | ...`
  (AIPerf 0.12; 0.8.0 has no `(<kind>)`), numbers with thousands
  separators. A `Phase <phase> timed out ... cancelled=0`
  warning comes before it when the grace period expires; its count is not
  the phase's. A cancelled request leaves no record in
  `profile_export.jsonl`.
- AIPerf records: an empty reply is a record whose `error.type` is
  `InvalidInferenceResultError`; it keeps its times.

## OpenTelemetry spans (OTLP JSON)

Only when the deployment exports spans (`ATOM_ENABLE_OTEL_TRACE=1`, see
ATOM `docs/observability/README.md`). Each line of a JSON export
(`otlp_sink.py` or a collector's file exporter) is an OTLP object:
`resourceSpans[].scopeSpans[].spans[]` with `name`, `traceId`, `spanId`,
`parentSpanId`, `startTimeUnixNano`, `endTimeUnixNano` (strings) and
`attributes` as `[{key, value: {stringValue|intValue|doubleValue}}]`.

The tree is `atom.request` > `engine.request` > `prefill_waiting`,
`prefill_forward`, `decode_forward`. `prefill_waiting` is the queue,
`prefill_forward` the prefill; both are wall time including scheduling and
chunk interleaving, not device time, so they bound the report-data split
from above.

## `artifacts/l1_timeline.json.gz`

Chrome trace JSON for Perfetto UI. Process 1 is ATOM's AIPerf request
timeline (one lane per session: `request #<n>` spans with `prefill`,
`decode`, `HTTP send` and milestone events, from AIPerf's per-request
times); process 2 holds one counter track per report-data panel and
instance, named `<panel id> [<instance or all>] (<unit>)`, with one
counter per statistic. Every `ts` is Unix-epoch microseconds, so a
window from `anomalies` can be found by its `start_us`.
