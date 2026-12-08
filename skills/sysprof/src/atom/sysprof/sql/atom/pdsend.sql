-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.pdsend: the P/D send subprocesses (role pd_send, "pd-send pp<k>") from
-- their spans (attach catalog PD_SEND). A send is one "pd.xfer" on a worker
-- thread; its sub-steps are the spans under it (pd.ready_wait, pd.staged,
-- pd.slot, pd.slot_wait, pd.credit_wait, cuda.stream_sync, pd.build, pd.rdma,
-- pd.notify ...). Its queue wait (listener submit -> worker start, paired in
-- FIFO order by the exporter) is the xfer's queue_ms arg. Views aggregate the
-- workers of a process. Empty on a trace without pd-send spans.

INCLUDE PERFETTO MODULE atom.spans;

-- The sends: one row per pd.xfer wholly in the window (per-send times are
-- not cut at its edges).
CREATE PERFETTO TABLE atom_pd_xfer(
  id LONG, upid LONG, process STRING, stage LONG, utid LONG, ts LONG, dur LONG, cpu_ms DOUBLE, queue_ms DOUBLE
) AS
SELECT s.id, s.upid, s.process, s.stage, s.utid, s.ts, s.dur, s.cpu_ms,
  EXTRACT_ARG(sl.arg_set_id, 'debug.queue_ms') AS queue_ms
FROM atom_span s JOIN slice sl USING (id)
WHERE s.role = 'pd_send' AND s.name = 'pd.xfer' AND NOT s.clipped;

-- Per pd-send process and span name: calls, threads, time and percentiles (a view: the card
-- does not read it).
CREATE PERFETTO VIEW atom_pd_send_ledger(
  upid LONG, process STRING, node STRING, stage LONG, name STRING, depth LONG, calls LONG, threads LONG,
  total_s DOUBLE, mean_ms DOUBLE, p50_ms DOUBLE, p90_ms DOUBLE, max_ms DOUBLE, self_mean_ms DOUBLE,
  offcpu_share_of_wall DOUBLE
) AS
-- a percentile: the row at its rank in the (upid, name) part of one sort by (upid, name, dur)
WITH pos AS MATERIALIZED (
  SELECT row_number() OVER (ORDER BY upid, name, dur) AS pos, dur FROM atom_span WHERE role = 'pd_send'
),
g AS MATERIALIZED (
  SELECT upid, process, node, stage, name, min(depth) AS depth, count(*) AS calls, count(DISTINCT utid) AS threads,
    sum(dur) AS total, avg(dur) AS mean, max(dur) AS max_dur, avg(self_dur) AS self_mean,
    sum(offcpu_ms) * 1e6 / nullif(sum(iif(offcpu_ms IS NOT NULL, dur, NULL)), 0) AS offcpu_share
  FROM atom_span WHERE role = 'pd_send' GROUP BY upid, name
),
o AS (SELECT upid, name, sum(calls) OVER (ORDER BY upid, name ROWS UNBOUNDED PRECEDING) - calls AS p0 FROM g)
SELECT g.upid, g.process, g.node, g.stage, g.name, g.depth, g.calls, g.threads,
  g.total / 1e9 AS total_s, g.mean / 1e6 AS mean_ms,
  (SELECT dur FROM pos WHERE pos = o.p0 + max(1, CAST(ceil(0.5 * g.calls) AS INT))) / 1e6 AS p50_ms,
  (SELECT dur FROM pos WHERE pos = o.p0 + max(1, CAST(ceil(0.9 * g.calls) AS INT))) / 1e6 AS p90_ms,
  g.max_dur / 1e6 AS max_ms, g.self_mean / 1e6 AS self_mean_ms, g.offcpu_share AS offcpu_share_of_wall
FROM g JOIN o USING (upid, name)
ORDER BY g.stage, g.upid, total_s DESC;

-- The send's sub-step ledger, per pd-send process: every span name under a
-- pd.xfer, plus "pd.xfer (untimed)" (send time no sub-step covers).
-- self_share sums to 1 over a process's rows (self times partition the
-- sends); wall_share counts a step with its children.
CREATE PERFETTO TABLE atom_pd_xfer_steps(
  upid LONG, process STRING, stage LONG, step STRING, depth LONG, calls LONG, per_send LONG,
  ms_per_send DOUBLE, mean_ms DOUBLE, self_share DOUBLE, wall_share DOUBLE, rn LONG
) AS
WITH x AS (SELECT upid, count(*) AS sends, sum(dur) AS d FROM atom_pd_xfer GROUP BY upid),
st AS (
  SELECT s.upid, s.process, s.stage, s.name AS step, min(s.depth) AS depth, count(*) AS calls,
    sum(s.dur) AS dur, sum(s.self_dur) AS self_dur
  FROM atom_span s
  WHERE s.depth > 0 AND s.root_id IN (SELECT id FROM atom_pd_xfer)  -- a semi-join: no nested scan
  GROUP BY s.upid, s.name
  UNION ALL
  SELECT upid, process, stage, 'pd.xfer (untimed)', 0, count(*), sum(s.dur), sum(s.self_dur)
  FROM atom_span s WHERE s.role = 'pd_send' AND s.name = 'pd.xfer' AND NOT s.clipped GROUP BY upid
)
SELECT st.upid, st.process, st.stage, st.step, st.depth, st.calls, CAST(round(st.calls * 1.0 / x.sends) AS INT) AS per_send,
  st.self_dur / 1e6 / x.sends AS ms_per_send,
  iif(st.step = 'pd.xfer (untimed)', st.self_dur, st.dur) / 1e6 / st.calls AS mean_ms,
  st.self_dur * 1.0 / x.d AS self_share,
  iif(st.step = 'pd.xfer (untimed)', st.self_dur, st.dur) * 1.0 / x.d AS wall_share,
  row_number() OVER (PARTITION BY st.upid ORDER BY st.self_dur DESC) AS rn
FROM st JOIN x USING (upid)
ORDER BY st.stage, st.upid, rn;

-- Per pd-send process: sends, their time and queue wait, and how busy the workers are.
CREATE PERFETTO TABLE atom_pd_send_summary(
  upid LONG, process STRING, stage LONG, sends LONG, sends_per_s DOUBLE, xfer_mean_ms DOUBLE, xfer_p90_ms DOUBLE,
  queue_mean_ms DOUBLE, queue_p90_ms DOUBLE, queued_sends LONG, workers LONG, busy_workers_mean DOUBLE,
  xfer_offcpu_share DOUBLE
) AS
WITH r AS (
  SELECT *, row_number() OVER (PARTITION BY upid ORDER BY dur) AS rd,
    row_number() OVER (PARTITION BY upid ORDER BY queue_ms) AS rq,
    count(*) OVER (PARTITION BY upid) AS n,
    count(queue_ms) OVER (PARTITION BY upid) AS nq
  FROM atom_pd_xfer
)
SELECT upid, process, stage, count(*) AS sends, count(*) * 1e9 / (SELECT dur FROM atom_window) AS sends_per_s,
  avg(dur) / 1e6 AS xfer_mean_ms,
  max(iif(rd = max(1, CAST(ceil(0.9 * n) AS INT)), dur, NULL)) / 1e6 AS xfer_p90_ms,
  avg(queue_ms) AS queue_mean_ms,
  max(iif(queue_ms IS NOT NULL AND rq = (n - nq) + max(1, CAST(ceil(0.9 * nq) AS INT)), queue_ms, NULL)) AS queue_p90_ms,
  count(queue_ms) AS queued_sends,
  count(DISTINCT utid) AS workers,
  sum(dur) * 1.0 / (SELECT dur FROM atom_window) AS busy_workers_mean,
  1 - sum(cpu_ms) * 1e6 / nullif(sum(iif(cpu_ms IS NOT NULL, dur, NULL)), 0) AS xfer_offcpu_share
FROM r GROUP BY upid ORDER BY stage;
