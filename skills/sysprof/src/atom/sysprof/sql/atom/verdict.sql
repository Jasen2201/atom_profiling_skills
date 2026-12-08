-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.verdict: the 10 s scrape intervals the verdict page (`python -m
-- atom.sysprof verdict`) classifies, one row per interval, the same way as the
-- campaign's producer / decode ledgers. An interval is (previous scrape, this
-- scrape] with both ends inside the profiling window; a rate track holds the
-- interval's mean at its end stamp. Producer: per PP stage F (device compute
-- share), R (device upstream wait share), steps/s; feed: computed tok/s, passes/s,
-- requests waiting at the end, the share of passes under 16,320 new tokens
-- (server.log), and the nearest 'Engine 000' summary (within 6 s, the earlier on
-- a tie) with its closed seconds per gate. Decode: per node steps/s, forward
-- share and forwards/s (TP rank 0), rows / batches per s, running / waiting /
-- waiting_kv at the end.

INCLUDE PERFETTO MODULE atom.base;

CREATE PERFETTO TABLE _atom_v_raw(
  process STRING, node STRING, role STRING, track STRING, ts LONG, ts_prev LONG, value DOUBLE
) AS
SELECT p.name AS process,
  substr(p.name, 1, instr(p.name, ' · ') - 1) AS node,
  substr(p.name, instr(p.name, ' · ') + 3) AS role,
  t.name AS track, c.ts, LAG(c.ts) OVER (PARTITION BY c.track_id ORDER BY c.ts) AS ts_prev, c.value
FROM counter c
JOIN process_counter_track t ON c.track_id = t.id
JOIN process p USING (upid)
WHERE p.name GLOB '* · *(engine metrics)';

-- Producer per stage and interval.
CREATE PERFETTO TABLE atom_v_stage_iv(stage LONG, ts LONG, ts_prev LONG, dt DOUBLE, f DOUBLE, r DOUBLE, steps_per_s DOUBLE) AS
WITH s AS (
  SELECT CAST(substr(role, 10, instr(role, ' (') - 10) AS INT) AS stage, r.*
  FROM _atom_v_raw r, atom_window w
  WHERE r.role GLOB 'PP stage * (engine metrics)'
    AND r.track IN ('device: compute share', 'device: upstream wait share', 'steps/s')
    AND r.ts_prev >= w.ts AND r.ts <= w.ts_end
)
SELECT stage, ts, max(ts_prev) AS ts_prev, (ts - max(ts_prev)) / 1e9 AS dt,
  max(iif(track = 'device: compute share', value, NULL)) AS f,
  max(iif(track = 'device: upstream wait share', value, NULL)) AS r,
  max(iif(track = 'steps/s', value, NULL)) AS steps_per_s
FROM s GROUP BY stage, ts ORDER BY stage, ts;

-- 'Engine 000' summaries: closed seconds per gate (0 where absent).
CREATE PERFETTO TABLE atom_v_gate_summary(ts LONG, gate STRING, secs DOUBLE) AS
SELECT ts, substr(track, length('gate closed s per summary gate=') + 1) AS gate, value AS secs
FROM _atom_v_raw WHERE track GLOB 'gate closed s per summary gate=*';

-- The producer's feed per interval (the intervals of stage 0), the nearest summary, context tok/s,
-- the KV gauges (mean of the interval's two ends) and the kv_blocks gate's closed share.
CREATE PERFETTO TABLE atom_v_feed_iv(
  ts LONG, dt DOUBLE, tok_per_s DOUBLE, passes_per_s DOUBLE, waiting_end DOUBLE, small DOUBLE, summary_ts LONG,
  ctx_per_s DOUBLE, kv_held DOUBLE, kv_used DOUBLE, deferred_free DOUBLE, parked_load DOUBLE, kv_closed DOUBLE,
  finished_per_s DOUBLE
) AS
WITH iv AS (SELECT ts, ts_prev, dt FROM atom_v_stage_iv WHERE stage = 0),
sch AS (SELECT * FROM _atom_v_raw WHERE role = 'scheduler (engine metrics)'),
st AS (SELECT DISTINCT ts FROM atom_v_gate_summary),
near AS (
  SELECT iv.ts, st.ts AS sts,
    row_number() OVER (PARTITION BY iv.ts ORDER BY abs(st.ts - iv.ts), st.ts) AS k
  FROM iv JOIN st ON abs(st.ts - iv.ts) <= 6000000000
)
SELECT iv.ts, iv.dt,
  (SELECT value FROM sch WHERE sch.track = 'prefill computed tok/s' AND sch.ts = iv.ts) AS tok_per_s,
  (SELECT value FROM sch WHERE sch.track = 'prefill passes/s' AND sch.ts = iv.ts) AS passes_per_s,
  (SELECT value FROM sch WHERE sch.track = 'requests_waiting' AND sch.ts <= iv.ts ORDER BY sch.ts DESC LIMIT 1) AS waiting_end,
  (SELECT value FROM sch WHERE sch.track GLOB 'prefill small-pass share*' AND sch.ts = iv.ts) AS small,
  (SELECT sts FROM near WHERE near.ts = iv.ts AND near.k = 1) AS summary_ts,
  (SELECT value FROM sch WHERE sch.track = 'prefill context tok/s' AND sch.ts = iv.ts) AS ctx_per_s,
  (SELECT avg(value) FROM sch WHERE sch.track = 'kv blocks held by finished requests (share)'
     AND sch.ts IN (iv.ts_prev, iv.ts)) AS kv_held,
  (SELECT avg(value) FROM sch WHERE sch.track = 'kv_cache_usage_ratio' AND sch.ts IN (iv.ts_prev, iv.ts)) AS kv_used,
  (SELECT avg(value) FROM sch WHERE sch.track = 'requests_deferred_free' AND sch.ts IN (iv.ts_prev, iv.ts)) AS deferred_free,
  (SELECT avg(value) FROM sch WHERE sch.track = 'requests_parked_kv_load' AND sch.ts IN (iv.ts_prev, iv.ts)) AS parked_load,
  (SELECT value FROM sch WHERE sch.track = 'admission gate closed share gate=kv_blocks' AND sch.ts = iv.ts) AS kv_closed,
  (SELECT value FROM sch WHERE sch.track = 'requests finished/s' AND sch.ts = iv.ts) AS finished_per_s
FROM iv ORDER BY iv.ts;

-- Gates the ledger ranks (pp_inflight is the pipeline being full, not a starving gate);
-- ord breaks ties as the ledger's tuple order does.
CREATE PERFETTO TABLE atom_v_gate_rank(gate STRING, ord LONG) AS
SELECT 'token_budget' AS gate, 1 AS ord UNION ALL SELECT 'tier_lookup', 2 UNION ALL SELECT 'state_slots', 3
UNION ALL SELECT 'kv_blocks', 4 UNION ALL SELECT 'load_parked_cap', 5 UNION ALL SELECT 'max_num_seqs', 6;

-- Per interval: the summary's closed seconds of each ranked gate and of pp_inflight,
-- the dominant ranked gate ('none' when none was closed or no summary is near),
-- and the two segmentations: ledger (§1d: demand / unjoined / floor / gate <g>)
-- and readout §5 (ramp / full / partial / starved; skipped without a summary).
CREATE PERFETTO TABLE atom_v_feed_seg(
  ts LONG, dt DOUBLE, tok_per_s DOUBLE, passes_per_s DOUBLE, waiting_end DOUBLE, small DOUBLE,
  dominant STRING, dominant_s DOUBLE, pp_inflight_s DOUBLE, seg_ledger STRING, seg_readout STRING,
  ctx_per_s DOUBLE, kv_held DOUBLE, kv_used DOUBLE, deferred_free DOUBLE, parked_load DOUBLE, kv_closed DOUBLE,
  finished_per_s DOUBLE
) AS
WITH g AS (
  SELECT f.ts, s.gate, s.secs, r.ord
  FROM atom_v_feed_iv f JOIN atom_v_gate_summary s ON s.ts = f.summary_ts
  LEFT JOIN atom_v_gate_rank r USING (gate)
),
d AS (
  SELECT ts, gate, secs, row_number() OVER (PARTITION BY ts ORDER BY secs DESC, ord) AS k
  FROM g WHERE ord IS NOT NULL
),
x AS (
  SELECT f.*,
    (SELECT iif(secs > 0, gate, 'none') FROM d WHERE d.ts = f.ts AND d.k = 1) AS dom,
    (SELECT secs FROM d WHERE d.ts = f.ts AND d.k = 1) AS dom_s,
    (SELECT secs FROM g WHERE g.ts = f.ts AND g.gate = 'pp_inflight') AS ppi
  FROM atom_v_feed_iv f
)
SELECT ts, dt, tok_per_s, passes_per_s, waiting_end, small,
  coalesce(dom, 'none') AS dominant, dom_s AS dominant_s, ppi AS pp_inflight_s,
  CASE WHEN waiting_end < 50 THEN 'demand'
       WHEN small IS NULL THEN 'unjoined'
       WHEN small < 0.05 THEN 'floor'
       ELSE 'gate ' || coalesce(dom, 'none') END AS seg_ledger,
  CASE WHEN summary_ts IS NULL THEN NULL
       WHEN waiting_end < 50 THEN 'ramp'
       WHEN small IS NULL THEN NULL
       WHEN small < 0.05 THEN 'full'
       WHEN small < 0.30 THEN 'partial'
       ELSE 'starved' END AS seg_readout,
  ctx_per_s, kv_held, kv_used, deferred_free, parked_load, kv_closed, finished_per_s
FROM x ORDER BY ts;

-- Decode per node and interval.
CREATE PERFETTO TABLE atom_v_decode_iv(
  node STRING, ts LONG, dt DOUBLE, steps_per_s DOUBLE, fwd_share DOUBLE, fwds_per_s DOUBLE, rows_per_s DOUBLE,
  batches_per_s DOUBLE, running DOUBLE, waiting DOUBLE, waiting_kv DOUBLE
) AS
WITH r AS (
  SELECT x.* FROM _atom_v_raw x, atom_window w
  WHERE x.role = 'decode engine (engine metrics)' AND x.ts_prev >= w.ts AND x.ts <= w.ts_end
)
SELECT node, ts, (ts - max(iif(track = 'decode steps/s', ts_prev, NULL))) / 1e9 AS dt,
  max(iif(track = 'decode steps/s', value, NULL)) AS steps_per_s,
  max(iif(track = 'gpu forward share (tp_rank 0)', value, NULL)) AS fwd_share,
  max(iif(track = 'gpu forwards/s (tp_rank 0)', value, NULL)) AS fwds_per_s,
  max(iif(track = 'decode batch rows/s (dp_rank 0)', value, NULL)) AS rows_per_s,
  max(iif(track = 'decode batches/s (dp_rank 0)', value, NULL)) AS batches_per_s,
  max(iif(track = 'requests running', value, NULL)) AS running,
  max(iif(track = 'requests waiting', value, NULL)) AS waiting,
  max(iif(track = 'requests waiting_kv', value, NULL)) AS waiting_kv
FROM r GROUP BY node, ts HAVING steps_per_s IS NOT NULL ORDER BY node, ts;

-- GPU busy % per node GPU (rocm-smi, 1 Hz), time-weighted over the window. gpu_index is
-- the GPU's rank in PCI order; on the producer it is taken as the PP stage (VRAM by layer
-- count matched it on the campaign's nodes; gpuclk's location_id mapping supersedes it).
CREATE PERFETTO TABLE atom_v_gpu_busy(node STRING, gpu_index LONG, gpu STRING, busy_pct DOUBLE) AS
SELECT node,
  CAST(substr(track, 4, instr(track, ' busy') - 4) AS INT) AS gpu_index,
  substr(track, instr(track, '(') + 1, length(track) - instr(track, '(') - 1) AS gpu,
  mean AS busy_pct
FROM atom_proc_counter_mean WHERE track GLOB 'gpu* busy % (*)' ORDER BY node, gpu_index;

-- Off-decode time of each turn (the campaign's aiperf_phases definition): consecutive
-- requests of one conversation by start time (warm-up included as the earlier one), the
-- later one a profiling request inside the window: gap = its start - the earlier end,
-- off = gap + its TTFT, the time a decode must keep the conversation's KV for it to land.
CREATE PERFETTO TABLE atom_v_turn_gap(ts LONG, gap_s DOUBLE, off_s DOUBLE) AS
WITH a AS (
  SELECT s.ts, s.dur, s.name,
    EXTRACT_ARG(s.arg_set_id, 'debug.conversation') AS conv,
    EXTRACT_ARG(s.arg_set_id, 'debug.ttft_ms') AS ttft_ms
  FROM slice s WHERE s.name IN ('request', 'request (warm-up)')
),
l AS (SELECT a.*, LAG(ts + dur) OVER (PARTITION BY conv ORDER BY ts) AS p_end FROM a)
SELECT l.ts, (l.ts - l.p_end) / 1e9 AS gap_s, (l.ts - l.p_end) / 1e9 + l.ttft_ms / 1000.0 AS off_s
FROM l, atom_window w
WHERE l.name = 'request' AND l.p_end IS NOT NULL AND l.ttft_ms IS NOT NULL AND l.conv IS NOT NULL
  AND l.ts >= w.ts AND l.ts + l.dur <= w.ts_end;

-- P8 (the campaign's replay_floor.py / big_loss_idle.py): each request beside its conversation's previous one;
-- computed = ISL - cached, growth = ISL - previous ISL, lost = previous ISL - cached.
CREATE PERFETTO VIEW atom_v_turn_compute(
  ts LONG, profiling BOOL, isl LONG, cached LONG, computed LONG, growth LONG, lost LONG, after_prev BOOL
) AS
WITH a AS (
  SELECT s.ts, s.dur, s.name = 'request' AS profiling,
    EXTRACT_ARG(s.arg_set_id, 'debug.conversation') AS conv,
    EXTRACT_ARG(s.arg_set_id, 'debug.isl') AS isl,
    EXTRACT_ARG(s.arg_set_id, 'debug.cached_tokens') AS cached
  FROM slice s WHERE s.name IN ('request', 'request (warm-up)')
),
b AS (
  SELECT a.*,
    LAG(isl) OVER (PARTITION BY conv ORDER BY ts, isl) AS prev_isl,
    LAG(ts + dur) OVER (PARTITION BY conv ORDER BY ts, isl) AS prev_end
  FROM a WHERE isl > 0 AND conv IS NOT NULL
)
SELECT ts, profiling, isl, cached, isl - cached AS computed, isl - prev_isl AS growth, prev_isl - cached AS lost,
  ts >= prev_end AS after_prev
FROM b;

-- Window's profiling requests: growth < 2,070 yet computed 2,070..2,134 paid the DSpark window rebuild;
-- grown, started after its predecessor ended, lost >= 4,096: a big prefix loss (upper bound of avoidable).
CREATE PERFETTO VIEW atom_v_avoidable(
  requests LONG, computed DOUBLE, small_growth LONG, at_floor LONG, rebuild_tok DOUBLE, big_n LONG, big_tok DOUBLE
) AS
SELECT count(*) AS requests, sum(t.computed) AS computed,
  sum(iif(t.growth BETWEEN 0 AND 2069, 1, 0)) AS small_growth,
  sum(iif(t.growth BETWEEN 0 AND 2069 AND t.computed BETWEEN 2070 AND 2134, 1, 0)) AS at_floor,
  sum(iif(t.growth BETWEEN 0 AND 2069 AND t.computed BETWEEN 2070 AND 2134, t.computed - t.growth, 0)) AS rebuild_tok,
  sum(iif(t.growth >= 0 AND t.after_prev AND t.lost >= 4096, 1, 0)) AS big_n,
  sum(iif(t.growth >= 0 AND t.after_prev AND t.lost >= 4096, t.lost, 0)) AS big_tok
FROM atom_v_turn_compute t, atom_window w
WHERE t.profiling AND t.ts >= w.ts AND t.ts <= w.ts_end;
