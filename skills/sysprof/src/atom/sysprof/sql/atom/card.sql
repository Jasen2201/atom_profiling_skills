-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.card: the bottleneck card, one row per line. The CLI only formats it.
-- Columns: ord (sort key), section, item, value, note. Findings are rule
-- rows (section 'finding'); every threshold is written here, next to its rule.
-- A row whose value is NULL (an aggregate over nothing) is dropped.

INCLUDE PERFETTO MODULE atom.cpu;
INCLUDE PERFETTO MODULE atom.pp;
INCLUDE PERFETTO MODULE atom.requests;
INCLUDE PERFETTO MODULE atom.decode;
INCLUDE PERFETTO MODULE atom.scheduler;
INCLUDE PERFETTO MODULE atom.spans;
INCLUDE PERFETTO MODULE atom.cpuprof;
INCLUDE PERFETTO MODULE atom.stages;
INCLUDE PERFETTO MODULE atom.pdsend;
INCLUDE PERFETTO MODULE atom.pdsend_detail;
INCLUDE PERFETTO MODULE atom.gc;
INCLUDE PERFETTO MODULE atom.router;
INCLUDE PERFETTO MODULE atom.gpu;
INCLUDE PERFETTO MODULE atom.health;
INCLUDE PERFETTO MODULE atom.agentx;
INCLUDE PERFETTO MODULE atom.tp_summary;
INCLUDE PERFETTO MODULE atom.capacity;
INCLUDE PERFETTO MODULE atom.sessions;
INCLUDE PERFETTO MODULE atom.storeload;
INCLUDE PERFETTO MODULE atom.hold;
INCLUDE PERFETTO MODULE atom.headreplay;

-- The PP head's main thread (role pp_head): the head sections below read it only.
CREATE PERFETTO TABLE _atom_head_main(utid LONG) AS
SELECT t.utid FROM thread t JOIN atom_process p USING (upid)
WHERE p.role = 'pp_head' AND t.name = 'MainThread';

CREATE PERFETTO TABLE atom_card(ord LONG, section STRING, item STRING, value STRING, note STRING) AS
SELECT ord, section, item, value, coalesce(note, '') AS note FROM (
-- export problems: what the trace is missing
SELECT 1 + row_number() OVER (ORDER BY process, file) AS ord, 'export problems' AS section,
  coalesce(process, '?') AS item, problem AS value, file AS note
FROM (SELECT * FROM atom_export_problem ORDER BY process, file LIMIT 8)
UNION ALL
SELECT 9, 'export problems', printf('%d more', count(*) - 8), 'see atom_export_problem', ''
FROM atom_export_problem HAVING count(*) > 8
-- run
UNION ALL
SELECT 100, 'run', 'requests / span',
  printf('%d / %.0f s', requests, span_s) AS value, 'client records, profiling phase' AS note
FROM atom_request_summary WHERE requests > 0
UNION ALL SELECT 101, 'run', 'req/s', printf('%.3f', req_per_s), '' FROM atom_request_summary WHERE requests > 0
UNION ALL SELECT 102, 'run', 'TTFT p50 / p90', printf('%.2f / %.2f s', ttft_p50_s, ttft_p90_s), 'client side' FROM atom_request_summary WHERE requests > 0
UNION ALL SELECT 103, 'run', 'ISL / OSL mean', printf('%.0f / %.1f', isl_mean, osl_mean), '' FROM atom_request_summary WHERE requests > 0
-- producer PP stages
UNION ALL
SELECT 200 + stage, 'producer PP stage', printf('stage %d', stage),
  printf('compute %.3f · upstream wait %.3f · idle %.3f', compute, upstream_wait, idle)
    || coalesce((SELECT printf(' · GPU %.1f ms/step at %.2f steps/s', l.gpu_ms_per_step, l.steps_per_s)
                 FROM atom_pp_stage_loop l WHERE l.stage = atom_pp_stage.stage AND l.gpu_ms_per_step IS NOT NULL), ''),
  printf('device busy (compute + upstream wait) %.3f; prepare (incl. staging-gate wait for its GPU) %.2f, launch %.2f, '
    || 'send (incl. downstream wait) %.2f', busy, host_prepare, host_launch, host_send)
FROM atom_pp_stage WHERE compute IS NOT NULL
-- downstream EngineCore loops (engine metrics): where their wall time goes
UNION ALL
SELECT 250 + stage, 'producer PP stage loop (engine metrics)', printf('stage %d EngineCore', stage),
  (SELECT group_concat(printf('%s %.0f%%', part, 100 * v), ' · ') FROM (
     SELECT 'rpc' AS part, loop_rpc AS v UNION ALL SELECT 'idle', loop_idle UNION ALL SELECT 'meta', loop_meta
     UNION ALL SELECT 'kv', loop_kv UNION ALL SELECT 'report', loop_report UNION ALL SELECT 'util', loop_util
     UNION ALL SELECT 'held', loop_held UNION ALL SELECT 'connector', loop_connector
     ORDER BY v DESC LIMIT 4) WHERE v >= 0.005),
  'share of the loop''s wall; rpc = waiting for its own runner'
    || iif(coalesce(host_post, 0) < 0.005, '', printf('; post %.2f', host_post))
    || iif(coalesce(reporter_out_wait, 0) + coalesce(reporter_ack_wait, 0) < 0.005, '',
           printf('; reporter thread: out_wait %.2f, ack_wait %.2f', coalesce(reporter_out_wait, 0), coalesce(reporter_ack_wait, 0)))
FROM atom_pp_stage_loop WHERE loop_sum IS NOT NULL
-- PP stage GPU clocks / power (gpuclk sampler): the clock or the kernel path?
UNION ALL
SELECT 269, 'PP stage GPU (clock/power)', 'clocks / power', 'not recorded',
  'no gpuclk telemetry in this trace (a kit before the gpuclk sampler): a slower stage cannot be told apart as down-clock or kernel path'
WHERE NOT EXISTS (SELECT 1 FROM _atom_gpu_track WHERE metric = 'sclk MHz') AND EXISTS (SELECT 1 FROM atom_pp_stage)
UNION ALL
SELECT 269, 'PP stage GPU (clock/power)', 'stages', 'not mapped to a GPU',
  'gpuclk recorded, but no kfdvram + gpumap rows tie a stage''s runner to its GPU: see node GPU (clock/power)'
WHERE EXISTS (SELECT 1 FROM _atom_gpu_track WHERE metric = 'sclk MHz') AND NOT EXISTS (SELECT 1 FROM atom_stage_gpu)
  AND EXISTS (SELECT 1 FROM atom_pp_stage)
UNION ALL
SELECT 270 + g.stage, 'PP stage GPU (clock/power)', printf('stage %d', g.stage),
  iif(g.sclk_active IS NULL,
    printf('idle all window (no second at >= 500 MHz) · mean %.0f MHz · power %.0f / %.0f W · junction %.0f C · busy %.0f%%',
      g.sclk_mean, g.power_mean, g.power_cap, g.junction_mean, g.busy_mean),
    printf('sclk %.0f MHz running (p10 %.0f; %.0f%% of the median stage''s) · mean %.0f MHz · power %.0f / %.0f W (within 3%% of the cap %.0f%% of the time) · junction %.0f C · busy %.0f%%',
    g.sclk_active, g.sclk_active_p10, 100 * g.sclk_active / v.median_sclk_active, g.sclk_mean, g.power_mean, g.power_cap,
    100 * coalesce(g.cap_share, 0), g.junction_mean, g.busy_mean)),
  printf('GPU %s; running (>= half its p90 sclk, >= 500 MHz) %.0f%% of the window', g.gpu, 100 * g.active_share)
FROM atom_stage_gpu g JOIN atom_stage_gpu_vs_median v USING (stage)
UNION ALL
SELECT 290 + row_number() OVER (ORDER BY node), 'node GPU (clock/power)', node,
  iif(count(sclk_active) = 0,
    printf('%d GPUs idle all window (no second at >= 500 MHz) · sclk mean %.0f MHz · power %.0f / %.0f W · busy %.0f%%',
      count(*), avg(sclk_mean), avg(power_mean), avg(power_cap), avg(busy_mean)),
    printf('%d GPUs: sclk %.0f MHz running (lowest GPU %.0f, lowest p10 %.0f) · power %.0f / %.0f W (worst GPU within 3%% of the cap %.0f%% of the time) · junction %.0f C (hottest %.0f) · busy %.0f%%',
    count(*), avg(sclk_active), min(sclk_active), min(sclk_active_p10), avg(power_mean), avg(power_cap),
    100 * coalesce(max(cap_share), 0), avg(junction_mean), max(junction_mean), avg(busy_mean))),
  'means over the node''s GPUs; each GPU: atom_node_gpu'
FROM atom_node_gpu WHERE sclk_mean IS NOT NULL GROUP BY node
-- GPU active (rocm-smi busy %) per node, with or without the gpuclk sampler
UNION ALL
SELECT 280 + row_number() OVER (ORDER BY node), 'node GPU active', node,
  printf('%d GPUs: active %.2f%% mean (lowest GPU %.2f%%)', count(*), avg(mean), min(mean)),
  'a kernel was running (rocm-smi busy %): includes collective waits, padding rows and draft; proves the host did not '
    || 'leave the GPU idle, not that the time was useful compute'
FROM atom_proc_counter_mean WHERE track GLOB 'gpu* busy % (*)' GROUP BY node
-- producer CPU
UNION ALL
SELECT 300, 'producer CPU', 'node busy cores', printf('%.1f', cores_mean), 'all sampled processes on the node'
FROM atom_node_cpu WHERE node GLOB 'P-*'
UNION ALL
SELECT 301, 'producer CPU', role,
  printf('%.2f cores, >= 0.95 core %.1f%% of the time', cores_mean, 100 * sat_share),
  printf('run queue %s ms/s, %d threads', iif(runq_ms_per_s IS NULL, 'n/a', printf('%.1f', runq_ms_per_s)), threads_max)
FROM (SELECT * FROM atom_proc_cpu WHERE node GLOB 'P-*' AND role GLOB 'EngineCore*' AND role NOT GLOB '*·*'
      ORDER BY cores_mean DESC LIMIT 1)
UNION ALL
SELECT 302, 'producer CPU', 'pd-send processes',
  printf('%d x %.2f cores (mean)', count(*), avg(cores_mean)),
  printf('run queue %s ms/s each, %d threads each', iif(avg(runq_ms_per_s) IS NULL, 'n/a', printf('%.0f', avg(runq_ms_per_s))), max(threads_max))
FROM atom_proc_cpu WHERE node GLOB 'P-*' AND (role GLOB '*pd-send' OR role GLOB 'pd-send*') HAVING count(*) > 0
UNION ALL
SELECT 303, 'producer CPU', 'TP workers',
  printf('%d x %.2f cores (mean)', count(*), avg(cores_mean)),
  printf('run queue %s ms/s each', iif(avg(runq_ms_per_s) IS NULL, 'n/a', printf('%.0f', avg(runq_ms_per_s))))
FROM atom_proc_cpu WHERE node GLOB 'P-*' AND (role GLOB '*TP[0-9]' OR role GLOB 'TP[0-9]*') HAVING count(*) > 0
-- P->D send
UNION ALL
SELECT 400 + stage, 'P->D send', printf('stage %d', stage),
  printf('queue %.0f ms · write %.1f ms · notify %.1f ms', pd_queue_ms, pd_write_ms, pd_notify_ms),
  printf('%.0f sends/s', pd_sends_per_s)
FROM atom_pp_stage WHERE pd_sends_per_s IS NOT NULL
-- admission: by closed time when the kit recorded it, else stops per pass
UNION ALL
SELECT 500 + row_number() OVER (ORDER BY coalesce(closed_share, -1) DESC, stops_per_s DESC),
  iif(closed_share IS NOT NULL, 'admission gates (closed time)', 'admission stops (per pass)'), gate,
  iif(closed_share IS NOT NULL,
      printf('closed %.1f%% of the time · %.1f stops/s (%.0f%% of stops)', 100 * closed_share, coalesce(stops_per_s, 0), 100 * coalesce(share_of_stops, 0)),
      printf('%.1f /s (%.0f%% of stops)', stops_per_s, 100 * share_of_stops)),
  iif(gate = 'pp_inflight', 'pipeline full (the in-flight PP steps are all taken): the GPUs are fed, NOT a loss',
    iif(closed_share IS NOT NULL, 'ranked by closed time; gates closed together each count',
      'counted per scheduling pass, NOT closed time'))
FROM atom_admission_gates WHERE coalesce(closed_share, 0) > 0 OR coalesce(stops_per_s, 0) > 0
UNION ALL
SELECT 540, 'deferred free (engine metrics)', 'finished requests still holding blocks',
  group_concat(printf('%s %.1f', leg, mean_held), ' · '), 'mean held, by connector leg (send = P/D send, save = offload)'
FROM (SELECT * FROM atom_deferred_free_legs ORDER BY mean_held DESC) HAVING count(*) > 0
-- GC pauses (the engine's GC metrics)
UNION ALL
SELECT 560 + row_number() OVER (ORDER BY share DESC), 'GC pauses (engine metrics)', substr(process, instr(process, ' · ') + 3),
  printf('%.2f%% of wall in GC', 100 * share),
  printf('gen0 %.1f ms/s at %.2f/s · gen1 %.1f ms/s · gen2 %.1f ms/s at %.3f/s',
    coalesce(gen0_ms_per_s, 0), coalesce(gen0_per_s, 0), coalesce(gen1_ms_per_s, 0), coalesce(gen2_ms_per_s, 0), coalesce(gen2_per_s, 0))
FROM (SELECT * FROM atom_gc_pause WHERE share IS NOT NULL ORDER BY share DESC LIMIT 8)
-- router routing
UNION ALL
SELECT 580 + row_number() OVER (ORDER BY pool, per_s DESC), 'router', printf('%s / %s', pool, branch),
  printf('%.2f routes/s (%.0f%%)', per_s, 100 * coalesce(share, 0)),
  printf('selected worker active %s; %s prefix match %s',
    iif(worker_active_requests IS NULL, 'n/a', printf('%.1f', worker_active_requests)), pool,
    iif(prefix_match_ratio IS NULL, 'n/a', printf('%.2f', prefix_match_ratio)))
FROM (SELECT * FROM atom_router_routes WHERE per_s > 0 ORDER BY pool, per_s DESC LIMIT 19)
-- router / client health (router.log, aiperf.log, client records, sched csv): per phase, then the
-- event kinds of severity >= 2, then the window's client errors one by one
UNION ALL
SELECT 1480 + CASE phase WHEN 'warm-up' THEN 0 WHEN 'window' THEN 1 WHEN 'client start-up' THEN 2 WHEN 'before window' THEN 3
  ELSE 4 END,
  'router / client health', printf('%s (%d s)', phase, seconds),
  iif(started IS NULL, 'router.log not recorded', printf('%d requests · %d 5xx · %d 4xx', started, c5xx, c4xx))
    || iif(client_errors IS NULL, '', printf(' · %d client errors', client_errors))
    || iif(errors_per_request IS NULL, '', printf(' (%.1e per request)', errors_per_request))
    || iif(attempt_failures IS NULL, '', printf(' · %d failed upstream attempts (%d GoAway, %d re-attempted)', attempt_failures, goaway, retried))
    || iif(coalesce(attempt_failures, 0) = 0, '', printf('; their requests answered 2xx %d, 4xx/5xx %d, no answer %d',
         coalesce(attempts_outcome_2xx, 0), coalesce(attempts_outcome_error, 0),
         attempt_failures - coalesce(attempts_outcome_2xx, 0) - coalesce(attempts_outcome_error, 0))),
  printf('Session failures %s; aiperf ERROR lines %s; event loop late max %s; send delay max %s; run-queue max router / API server / client %s / %s / %s ms (%d burst s); %d flagged seconds%s',
    coalesce(session_failures, 'n/a'), coalesce(aiperf_errors, 'n/a'),
    iif(loop_late_max_ms IS NULL, 'n/a', printf('%.0f ms (%d s >= 350 ms)', loop_late_max_ms, loop_late_seconds)),
    iif(send_delay_max_ms IS NULL, 'n/a', printf('%.0f ms', send_delay_max_ms)),
    coalesce(printf('%.0f', router_runq_max_ms), 'n/a'), coalesce(printf('%.0f', api_runq_max_ms), 'n/a'),
    coalesce(printf('%.0f', client_runq_max_ms), 'n/a'), coalesce(burst_seconds, 0), flagged_seconds,
    iif(worst_utc IS NULL, '', printf(', worst %s (%s)', worst_utc, worst_flags)))
FROM atom_router_health_summary
WHERE phase IN ('warm-up', 'window') OR flagged_seconds > 0
UNION ALL
SELECT 1484 + row_number() OVER (ORDER BY sev DESC, n DESC), 'router / client health', printf('%s · %s', phase, kind),
  printf('%d in %d s, %s-%s', n, secs, first_utc, last_utc), detail
FROM (
  SELECT phase, iif(kind GLOB 'aiperf: event loop late *', 'aiperf: event loop late', kind) AS kind,
    max(severity) AS sev, sum(count) AS n, count(DISTINCT ts / 1000000000) AS secs, min(utc) AS first_utc, max(utc) AS last_utc,
    (SELECT substr(e2.detail, 1, 300) FROM atom_router_events e2 WHERE e2.phase = e.phase AND e2.kind = e.kind
     ORDER BY e2.count DESC, e2.ts LIMIT 1) AS detail
  FROM atom_router_events e WHERE severity >= 2
  GROUP BY 1, 2 ORDER BY sev DESC, n DESC LIMIT 10)
UNION ALL
SELECT 1494 + row_number() OVER (ORDER BY ts), 'router / client health', printf('window client error %s', utc),
  request_id, substr(detail, 1, 300)
FROM (SELECT * FROM atom_router_events WHERE phase = 'window' AND kind = 'client: request error' ORDER BY ts LIMIT 4)
UNION ALL
SELECT 1499, 'router / client health', printf('%d more window client errors', count(*) - 4), 'atom_router_events', ''
FROM atom_router_events WHERE phase = 'window' AND kind = 'client: request error' HAVING count(*) > 4
-- findings: router / client (spec S7, P2-10)
UNION ALL
SELECT 16, 'finding', 'router / client errors in the window',
  printf('%d 5xx and %d client errors of %d requests (%.1e per request)', coalesce(c5xx, 0), coalesce(client_errors, 0),
    started, errors_per_request),
  'rule: (client records with an error + 5xx without a client record) > 1e-4 per request started in the window, '
    || 'or any 5xx (S7); the requests: atom_router_events WHERE phase = ''window'''
FROM atom_router_health_summary WHERE phase = 'window' AND (c5xx > 0 OR errors_per_request > 1e-4)
UNION ALL
SELECT 17, 'finding', 'router upstream burst',
  printf('%s %s: %d failed upstream attempts (%s), %d re-attempted; their requests answered 2xx %d, 4xx/5xx %d, no answer %d; '
    || '%d 5xx in the second; %d requests started; run-queue max router / API server / client %s / %s / %s ms',
    utc, phase, coalesce(attempt_failures, 0), coalesce(a.kinds, 'none'), coalesce(retried, 0), coalesce(a.then_2xx, 0),
    coalesce(a.then_error, 0), coalesce(a.n, 0) - coalesce(a.then_2xx, 0) - coalesce(a.then_error, 0), coalesce(c5xx, 0),
    coalesce(started, 0), coalesce(printf('%.0f', router_runq_ms), 'n/a'),
    coalesce(printf('%.0f', api_runq_ms), 'n/a'), coalesce(printf('%.0f', client_runq_ms), 'n/a')),
  'rule: a second with a GoAway, a 5xx or >= 10 failed upstream attempts, any phase (atom_router_health_second); '
    || 'a failed root warm-up request aborts aiperf, a re-attempted one reaches the client as latency'
FROM (SELECT * FROM atom_router_health_second WHERE goaway > 0 OR c5xx > 0 OR attempt_failures >= 10 ORDER BY ts LIMIT 4) b
LEFT JOIN (SELECT ts, group_concat(substr(kind, 9) || ' ' || attempts, ', ') AS kinds, sum(attempts) AS n,
             sum(outcome_2xx) AS then_2xx, sum(outcome_error) AS then_error
           FROM atom_router_events WHERE attempts > 0 GROUP BY ts) a USING (ts)
UNION ALL
SELECT 17, 'finding', 'router upstream burst', printf('%d more burst seconds, up to %d failed attempts', count(*) - 4, max(attempt_failures)),
  'atom_router_health_second'
FROM atom_router_health_second WHERE goaway > 0 OR c5xx > 0 OR attempt_failures >= 10 HAVING count(*) > 4
UNION ALL
SELECT 18, 'finding', 'router / client waited for a CPU',
  printf('%s: %d seconds past the rule; max router %s / API server %s / client %s ms',
    phase, burst_seconds, coalesce(printf('%.0f', router_runq_max_ms), 'n/a'), coalesce(printf('%.0f', api_runq_max_ms), 'n/a'),
    coalesce(printf('%.0f', client_runq_max_ms), 'n/a')),
  'rule: a second whose largest thread run-queue wait is >= 100 ms in the router or aiperf (not in aiperf''s start-up, '
    || 'before its first request), >= 250 ms in the API server (sched csv); 16 healthy points peak at 60 / 58 / 200 ms '
    || '(aiperf start-up up to 138 ms), B2 at 256 / 333 / 287 ms (client 333 at its warm-up start, 178 in the 19:43:27 '
    || 'burst, 806 in its start-up; router-rca-1205)'
FROM atom_router_health_summary WHERE burst_seconds > 0
UNION ALL
SELECT 19, 'finding', 'client stalls',
  printf('%s: event loop late up to %.0f ms (%d s >= 350 ms); send delay max %.0f ms', phase, coalesce(loop_late_max_ms, 0),
    coalesce(loop_late_seconds, 0), coalesce(send_delay_max_ms, 0)),
  'rule: aiperf''s event loop >= 350 ms late or a request sent >= 1 s after its credit (aiperf.log, client records); '
    || '16 healthy points reach 252 ms (at a phase start) and 0.69 s (the warm-up start at C720, ~1 ms per lane), B2 464 ms and 1.02 s'
FROM atom_router_health_summary WHERE loop_late_seconds > 0 OR send_delay_max_ms >= 1000
-- decode
UNION ALL
SELECT 600 + row_number() OVER (ORDER BY node), 'decode', node,
  printf('%.1f steps/s · wall %.1f ms · forward %s ms · batch %s', steps_per_s, wall_ms,
    iif(forward_ms IS NULL, 'n/a', printf('%.1f', forward_ms)), iif(batch IS NULL, 'n/a', printf('%.1f', batch))),
  printf('gap <= %s ms (incl. draft/verify GPU); kv %s; P->D transfer %s s; %s',
    iif(gap_ms_upper IS NULL, 'n/a', printf('%.1f', gap_ms_upper)), iif(kv_usage IS NULL, 'n/a', printf('%.2f', kv_usage)),
    iif(pd_transfer_s IS NULL, 'n/a', printf('%.2f', pd_transfer_s)), means)
FROM atom_decode WHERE steps_per_s IS NOT NULL
-- findings (rules); the validity gate first (ord 9: the cli puts it after the export problems)
UNION ALL
SELECT 9, 'finding', 'GPU queues evicted by KFD: point invalid',
  printf('%s · %s: evicted %.1f%% of the window (%.0f s)%s%s', node, substr(process, instr(process, ' · ') + 3),
    100 * share, evicted_s,
    iif(onset_utc IS NULL, '', printf('; eviction run since %s UTC%s', onset_utc,
      iif(onset_before_window, ' (before the window)', ''))),
    iif(first_minute IS NULL, '', printf('; first minute above 1%%: %d (%s)', first_minute, first_minute_utc))),
  'rule: a GPU process''s queues evicted > 1% of the window (atom_health_eviction): its forwards wait for the restore, so the device time, clock and busy rows below do not describe the point'
FROM (SELECT * FROM atom_health_eviction WHERE share > 0.01 ORDER BY share DESC LIMIT 4)
UNION ALL
SELECT 9, 'finding', 'GPU queues evicted by KFD: point invalid',
  printf('%d more GPU processes evicted > 1%% of the window (up to %.1f%%)', count(*) - 4, 100 * min(share_4th)),
  'atom_health_eviction'
FROM (SELECT share, (SELECT share FROM atom_health_eviction ORDER BY share DESC LIMIT 1 OFFSET 4) AS share_4th
      FROM atom_health_eviction WHERE share > 0.01) HAVING count(*) > 4
UNION ALL
SELECT 15, 'finding', 'admission gate closed longest (pp_inflight excluded)',
  printf('%s closed %.0f%% of the time; next %s %.0f%%', gate, 100 * closed_share,
    (SELECT o.gate FROM atom_admission_gates o WHERE o.gate NOT IN (g.gate, 'pp_inflight') ORDER BY o.closed_share DESC LIMIT 1),
    100 * (SELECT max(o.closed_share) FROM atom_admission_gates o WHERE o.gate NOT IN (g.gate, 'pp_inflight'))),
  'rule: closed > 20% of the window (closed time, not stops per pass); pp_inflight = pipeline full, not a loss; '
    || 'the loss per gate in tok/s: python -m atom.sysprof verdict'
FROM (SELECT * FROM atom_admission_gates WHERE closed_share IS NOT NULL AND gate != 'pp_inflight'
      ORDER BY closed_share DESC LIMIT 1) g
WHERE closed_share > 0.2
UNION ALL
SELECT 10, 'finding', 'busy is not compute',
  printf('busiest stage %d: busy %.3f = compute %.3f + upstream wait %.3f', stage, busy, compute, upstream_wait),
  'rank stages by compute, not busy'
FROM (SELECT * FROM atom_pp_stage ORDER BY busy DESC LIMIT 1)
UNION ALL
SELECT 11, 'finding', 'stage send outlier, host work (spans)',
  printf('stage %d host send share %.2f, other stages <= %.2f', s.stage, s.host_send,
         (SELECT max(host_send) FROM atom_pp_stage o WHERE o.stage != s.stage)),
  'rule: > 3x the next highest stage'
FROM (SELECT * FROM atom_pp_stage ORDER BY host_send DESC LIMIT 1) s
WHERE s.host_send > 3 * (SELECT max(host_send) FROM atom_pp_stage o WHERE o.stage != s.stage)
  -- engine metrics count the wait for the next stage's ring slot as send: only spans can show host work
  AND EXISTS (SELECT 1 FROM atom_pp_stage_split sp WHERE sp.stage = s.stage AND sp.host > sp.downstream_wait)
UNION ALL
SELECT 12, 'finding', 'head loop saturated',
  printf('head main thread at >= 0.95 core %.0f%% of the time (mean %.2f cores)', 100 * sat_share, cores_mean),
  'rule: > 20% of the window; a single-threaded loop cannot go faster'
FROM (SELECT * FROM atom_thread_cpu_proc WHERE utid IN (SELECT utid FROM _atom_head_main) ORDER BY cores_mean DESC LIMIT 1)
WHERE sat_share > 0.2
UNION ALL
SELECT 12, 'finding', 'head process near one core (no thread data)',
  printf('%s at >= 0.95 core %.0f%% of the time (mean %.2f cores)', role, 100 * sat_share, cores_mean),
  'rule: > 20% of the window; whole-process CPU, so the loop thread''s own share is unknown'
FROM (SELECT * FROM atom_proc_cpu WHERE node GLOB 'P-*' AND (role GLOB 'EngineCore_PP0*' OR role = 'EngineCore')
      ORDER BY cores_mean DESC LIMIT 1)
WHERE sat_share > 0.2 AND NOT EXISTS (SELECT 1 FROM atom_thread_cpu_proc WHERE utid IN (SELECT utid FROM _atom_head_main))
UNION ALL
SELECT 13, 'finding', 'P->D sends queue longer than they write',
  printf('queue %.0f-%.0f ms vs write %.0f-%.0f ms per send', min(pd_queue_ms), max(pd_queue_ms), min(pd_write_ms), max(pd_write_ms)),
  'rule: queue > 2x write'
FROM atom_pp_stage HAVING avg(pd_queue_ms) > 2 * avg(pd_write_ms)
UNION ALL
SELECT 14, 'finding', 'pd-send threads wait for a CPU',
  printf('run queue %.0f ms/s per process with %d threads', avg(runq_ms_per_s), max(threads_max)),
  'rule: > 100 ms/s'
FROM atom_proc_cpu WHERE node GLOB 'P-*' AND (role GLOB '*pd-send' OR role GLOB 'pd-send*') HAVING avg(runq_ms_per_s) > 100
-- head loop: spans on the main thread (phase level)
UNION ALL
SELECT 700, 'head loop (spans, main thread)', 'covered by spans',
  printf('%.1f%% of the window', 100 * in_spans_share), 'the rest is outside the instrumented loop'
FROM atom_span_coverage WHERE utid IN (SELECT utid FROM _atom_head_main)
UNION ALL
SELECT 700 + row_number() OVER (ORDER BY self_share DESC), 'head loop (spans, main thread)', name,
  printf('self %.1f%% of wall (incl. children %.1f%%)', 100 * self_share, 100 * wall_share),
  printf('%d calls, mean %.2f ms, max %.1f ms%s', calls, mean_ms, max_ms,
         iif(offcpu_share_of_wall IS NULL, '', printf('; off-CPU %.0f%% of its wall', 100 * offcpu_share_of_wall)))
FROM (SELECT * FROM atom_span_ledger WHERE utid IN (SELECT utid FROM _atom_head_main) ORDER BY self_share DESC LIMIT 12)
-- dispatch: on-CPU hot functions and where it waits
UNION ALL
SELECT 800, 'dispatch (main thread samples)', 'time split',
  printf('on-CPU %.0f%% · off-CPU %.0f%% · GC %.1f%% · unreadable %.1f%%',
    100 * sum(iif(function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>'), self_s, 0)) / sum(self_s),
    100 * sum(iif(function = '<off-CPU>', self_s, 0)) / sum(self_s),
    100 * sum(iif(function = '<GC>', self_s, 0)) / sum(self_s),
    100 * sum(iif(function = '<stack not readable>', self_s, 0)) / sum(self_s)),
  printf('%.1f s sampled in dispatch* spans', sum(self_s))
FROM atom_hot_functions WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' HAVING sum(self_s) > 0
UNION ALL
SELECT 800 + row_number() OVER (ORDER BY self_s DESC), 'dispatch (main thread samples)', function,
  printf('self %.1f%% of on-CPU dispatch time', 100 * self_s / (SELECT sum(self_s) FROM atom_hot_functions WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>'))),
  printf('in %s', phases)
FROM (
  SELECT function, sum(self_s) AS self_s, group_concat(DISTINCT phase) AS phases FROM atom_hot_functions
  WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' AND self_s > 0 AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>')
  GROUP BY function ORDER BY self_s DESC LIMIT 8
)
UNION ALL
SELECT 830 + row_number() OVER (ORDER BY wait_s DESC), 'dispatch (main thread samples)', printf('waiting in %s', waiting_in),
  printf('%.2f s', wait_s), printf('in %s', span)
FROM (SELECT * FROM atom_wait_sites WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' ORDER BY wait_s DESC LIMIT 5)
-- main thread: where it waits (all phases)
UNION ALL
SELECT 870 + row_number() OVER (ORDER BY share_of_thread DESC), 'main thread: where it waits (off-CPU samples)', waiting_in,
  printf('%.1f%% of sampled time', 100 * share_of_thread), printf('mostly in %s (%.1f%%)', top_span, 100 * top_span_share)
FROM (SELECT * FROM atom_wait_summary WHERE utid IN (SELECT utid FROM _atom_head_main) ORDER BY share_of_thread DESC LIMIT 8)
-- whole main thread: hot functions
UNION ALL
SELECT 850 + row_number() OVER (ORDER BY s DESC), 'main thread: on-CPU hot functions (all phases)', function,
  printf('self %.1f%% of sampled time', 100 * s / (SELECT sum(weight) / 1e9 FROM atom_sample WHERE utid IN (SELECT utid FROM _atom_head_main))),
  ''
FROM (SELECT function, sum(self_s) AS s FROM atom_hot_functions WHERE utid IN (SELECT utid FROM _atom_head_main) AND self_s > 0 AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>') GROUP BY function ORDER BY s DESC LIMIT 10)
-- thread states and CPU
UNION ALL
SELECT 900 + row_number() OVER (ORDER BY 1 - offcpu_share DESC, sampled_s DESC), 'head threads (samples)', thread,
  printf('running %.0f%% · GC %.1f%% · off-CPU %.0f%% · unreadable %.0f%%', 100 * running_share, 100 * gc_share, 100 * offcpu_share, 100 * unreadable_share),
  printf('%.0f s sampled', sampled_s)
FROM (SELECT * FROM atom_thread_states WHERE role = 'pp_head' ORDER BY 1 - offcpu_share DESC, sampled_s DESC LIMIT 8)
UNION ALL
SELECT 950 + row_number() OVER (ORDER BY cores_mean DESC, real_tid), 'head threads (CPU)', thread,
  printf('%.2f cores', cores_mean), printf('tid %d', real_tid)
FROM (SELECT * FROM atom_thread_cpu_proc WHERE role = 'pp_head' AND cores_mean >= 0.01 ORDER BY cores_mean DESC, real_tid LIMIT 10)
-- head findings
UNION ALL
SELECT 20, 'finding', 'where the head main thread goes',
  group_concat(printf('%s %.0f%%', name, 100 * wall_share), ' · '),
  'depth-1 spans under head.step, share of wall'
FROM (SELECT l.name, l.wall_share FROM atom_span_ledger l
      WHERE l.utid IN (SELECT utid FROM _atom_head_main)
        AND l.name IN (SELECT DISTINCT name FROM atom_span WHERE depth = 1 AND utid IN (SELECT utid FROM _atom_head_main))
      ORDER BY l.wall_share DESC LIMIT 6)
HAVING count(*) > 0
UNION ALL
SELECT 21, 'finding', 'dispatch: busiest on-CPU function',
  printf('%s: %.0f%% of on-CPU dispatch time', function, 100 * s / (SELECT sum(self_s) FROM atom_hot_functions WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>'))),
  'from stack samples inside dispatch* spans'
FROM (SELECT function, sum(self_s) AS s FROM atom_hot_functions WHERE utid IN (SELECT utid FROM _atom_head_main) AND phase GLOB 'dispatch*' AND function NOT IN ('<off-CPU>', '<GC>', '<stack not readable>') GROUP BY function ORDER BY s DESC LIMIT 1)
UNION ALL
SELECT 23, 'finding', 'main thread: biggest wait',
  printf('waiting in %s: %.1f%% of sampled time, mostly in %s', waiting_in, 100 * share_of_thread, top_span),
  'off-CPU samples by the function they wait in'
FROM (SELECT * FROM atom_wait_summary WHERE utid IN (SELECT utid FROM _atom_head_main) ORDER BY share_of_thread DESC LIMIT 1)
UNION ALL
SELECT 22, 'finding', 'main thread GC',
  printf('%.1f%% of sampled time in GC', 100 * gc_share), 'tagged by gc.callbacks intervals, not by the frame py-spy would show'
FROM atom_thread_states WHERE utid IN (SELECT utid FROM _atom_head_main) AND gc_share > 0.005
-- PP stage loops (spans): one row per loop process of a stage
UNION ALL
SELECT 1000 + row_number() OVER (ORDER BY stage, role = 'runner', rank), 'PP stage loops (spans, share of the window)',
  printf('stage %d · %s', stage, substr(process, instr(process, ' · ') + 3)),
  printf('upstream wait %.0f%% · downstream wait %.0f%% · compute wait %.0f%% · other waits %.0f%% · host %.0f%% · idle %.0f%% · GC %.1f%% · outside spans %.0f%%',
    100 * upstream_wait, 100 * downstream_wait, 100 * compute_wait, 100 * other_wait, 100 * (host + step_untracked), 100 * idle, 100 * gc, 100 * outside_spans),
  iif(steps > 0, printf('%d steps, mean %.1f ms, max %.0f ms; ', steps, step_mean_ms, step_max_ms), '')
    || coalesce((SELECT 'top: ' || group_concat(printf('%s %.0f%%', name, 100 * (class_share + host_share)), ' · ')
                 FROM (SELECT * FROM atom_loop_parts lp WHERE lp.utid = sp.utid ORDER BY rn LIMIT 4)), '')
FROM atom_pp_stage_split sp
-- decode loops (spans): a decode EngineCore and its runners
UNION ALL
SELECT 1050 + row_number() OVER (ORDER BY node, role = 'runner', rank), 'decode loops (spans, share of the window)',
  printf('%s · %s', node, substr(process, instr(process, ' · ') + 3)),
  printf('upstream wait %.0f%% · compute wait %.0f%% · other waits %.0f%% · host %.0f%% · idle %.0f%% · GC %.1f%% · outside spans %.0f%%',
    100 * upstream_wait, 100 * compute_wait, 100 * other_wait, 100 * (host + step_untracked), 100 * idle, 100 * gc, 100 * outside_spans),
  iif(steps > 0, printf('%d steps, mean %.1f ms, max %.0f ms; ', steps, step_mean_ms, step_max_ms), '')
    || coalesce((SELECT 'top: ' || group_concat(printf('%s %.0f%%', name, 100 * (class_share + host_share)), ' · ')
                 FROM (SELECT * FROM atom_loop_parts lp WHERE lp.utid = ls.utid ORDER BY rn LIMIT 4)), '')
FROM atom_loop_split ls WHERE role = 'engine_core' OR (role = 'runner' AND stage IS NULL)
-- PP stage ranking
UNION ALL
SELECT 1100 + stage, 'PP stages: own host work (not waiting)',
  printf('stage %d%s', stage, CASE WHEN paces THEN ' (paces)' WHEN most_host THEN ' (most host work)' ELSE '' END),
  printf('own work %.0f%% of the window%s · upstream wait %.0f%% · downstream wait %.0f%%',
    100 * own_share, iif(own_ms_per_step IS NULL, '', printf(' (%.1f ms per step)', own_ms_per_step)),
    100 * upstream_wait, 100 * downstream_wait)
    || iif(device_compute IS NULL, '', printf(' · device compute %.0f%%%s', 100 * device_compute,
         iif(device_ms_per_step IS NULL, '', printf(' (%.1f ms per step)', device_ms_per_step)))),
  printf('from %s', substr(process, instr(process, ' · ') + 3))
FROM atom_pp_stage_rank
-- PP stage hot functions and waits (samples of each loop thread)
UNION ALL
SELECT 1200 + row_number() OVER (ORDER BY stage, role = 'runner', process), 'PP stage loops: on-CPU hot functions (samples)',
  printf('stage %d · %s', stage, substr(process, instr(process, ' · ') + 3)),
  group_concat(printf('%s %.0f%%', function, 100 * share_of_running), ' · '),
  'self time, share of the loop thread''s on-CPU samples'
FROM (SELECT * FROM atom_pp_stage_hot WHERE rn <= 4 ORDER BY stage, process, rn)
GROUP BY stage, process
UNION ALL
SELECT 1300 + row_number() OVER (ORDER BY stage, role = 'runner', process), 'PP stage loops: where they wait (samples)',
  printf('stage %d · %s', stage, substr(process, instr(process, ' · ') + 3)),
  group_concat(printf('%s %.0f%% (in %s)', waiting_in, 100 * share_of_thread, top_span), ' · '),
  'off-CPU samples of the loop thread'
FROM (SELECT * FROM atom_pp_stage_waits WHERE rn <= 3 ORDER BY stage, process, rn)
GROUP BY stage, process
-- pd-send
UNION ALL
SELECT 1400 + 10 * (SELECT count(*) FROM atom_pd_send_summary o WHERE o.stage < x.stage OR (o.stage = x.stage AND o.upid < x.upid)),
  'pd-send (spans)', substr(process, instr(process, ' · ') + 3),
  printf('%.1f sends/s · send %.1f ms (p90 %.1f) · queue wait %s · %d workers, %.1f busy',
    sends_per_s, xfer_mean_ms, xfer_p90_ms,
    iif(queue_mean_ms IS NULL, 'n/a', printf('%.1f ms (p90 %.1f)', queue_mean_ms, queue_p90_ms)),
    workers, busy_workers_mean),
  printf('send off-CPU %.0f%% of its wall', 100 * xfer_offcpu_share)
FROM atom_pd_send_summary x
UNION ALL
SELECT 1401 + 10 * (SELECT count(*) FROM atom_pd_send_summary o WHERE o.stage < x.stage OR (o.stage = x.stage AND o.upid < x.upid)),
  'pd-send (spans)', printf('%s: send sub-steps', substr(x.process, instr(x.process, ' · ') + 3)),
  group_concat(printf('%s %.0f%%', x.step, 100 * x.self_share), ' · '),
  'self time, share of the send (pd.xfer) wall'
FROM (SELECT * FROM atom_pd_xfer_steps WHERE rn <= 6 ORDER BY stage, upid, rn) x
GROUP BY x.upid
-- PP / pd-send findings (rules)
UNION ALL
SELECT 30, 'finding',
  CASE pacer WHEN 'host' THEN 'PP stage paced by its host (CPU)' WHEN 'device' THEN 'PP stage paced by its device (GPU)'
             WHEN 'neither' THEN 'PP pipeline not paced by a stage resource'
             ELSE 'PP stage device time is not compute (GPU idle inside the forward)' END,
  printf('stage %d: host own work %.0f%% · device compute %.0f%% of the window%s; next stage %d %.0f%%; most host work: stage %d %.0f%%',
    stage, 100 * own_share, 100 * device_compute,
    iif(pacer IN ('host', 'device', 'neither'), '', printf(' but its GPU active %.0f%%', 100 * gpu_active)),
    next_stage, 100 * next_demand, most_host_stage, 100 * most_host_share),
  CASE pacer WHEN 'host' THEN 'rule: the busiest stage resource is host own work >= 80% and >= its device compute: the CPU paces the pipeline'
             WHEN 'device' THEN 'rule: the busiest stage resource is device compute >= 80%: the GPU, not the CPU, paces the pipeline'
             WHEN 'neither' THEN 'rule: no stage resource >= 80% of the window: the feed (head, admission gates) limits the pipeline'
             ELSE 'rule: device compute >= 80% but its GPU active (rocm-smi busy, else gpuclk running) < 0.7 x that: the forward waits inside (evictions, a sync), it does not compute; not a GPU-paced pipeline' END
FROM atom_pp_pacing
UNION ALL
SELECT 30, 'finding', 'most host work per PP stage (host-only, cannot judge pacing)',
  printf('stage %d: own work %.0f%% of the window; next %.0f%%', stage, 100 * own_share,
    (SELECT max(own_share) FROM atom_pp_stage_rank o WHERE o.stage != r.stage) * 100),
  'no device compute for every stage in this trace (engine metrics absent): host spans cannot see device time'
FROM atom_pp_stage_rank r WHERE most_host AND NOT EXISTS (SELECT 1 FROM atom_pp_pacing)
UNION ALL
SELECT 31, 'finding', iif(sp.compute IS NULL, 'PP stage host-heavy (host-only, cannot judge pacing)', 'PP stage host-bound'),
  printf('stage %d · %s: host %.0f%%, waits (idle + upstream + downstream) %.0f%%%s', sp.stage, substr(sp.process, instr(sp.process, ' · ') + 3),
    100 * (sp.host + sp.step_untracked), 100 * (sp.idle + sp.upstream_wait + sp.downstream_wait),
    iif(sp.compute IS NULL, '', printf(', device compute %.0f%%', 100 * sp.compute))),
  iif(sp.compute IS NULL, 'rule: host >= 80% and waits < 10% of the window; no device compute in this trace',
      'rule: host >= 80%, waits < 10% of the window and device compute below the host share: the CPU, not the GPU, paces it')
FROM (SELECT x.*, d.compute FROM atom_pp_stage_split x LEFT JOIN atom_pp_stage d USING (stage)) sp
WHERE sp.role = 'runner' AND sp.host + sp.step_untracked >= 0.8 AND sp.idle + sp.upstream_wait + sp.downstream_wait < 0.1
  AND (sp.compute IS NULL OR sp.compute < sp.host + sp.step_untracked)
UNION ALL
SELECT 32, 'finding', 'head: dispatch (下发) share',
  printf('dispatch* spans %.0f%% of the head main thread (%s)', 100 * sum(wall_share), group_concat(printf('%s %.0f%%', name, 100 * wall_share), ' · ')),
  'rule: depth-1 dispatch* spans > 15% of the window'
FROM atom_span_ledger l
WHERE l.utid IN (SELECT utid FROM _atom_head_main) AND l.name GLOB 'dispatch*'
  AND l.name IN (SELECT DISTINCT name FROM atom_span WHERE depth = 1 AND utid IN (SELECT utid FROM _atom_head_main))
HAVING sum(wall_share) > 0.15
UNION ALL
SELECT 33, 'finding', 'stage EngineCore relay is busy',
  printf('stage %d · %s: host %.0f%% of the window', stage, substr(process, instr(process, ' · ') + 3), 100 * (host + step_untracked)),
  'rule: a downstream EngineCore (it only relays) > 30% host'
FROM atom_pp_stage_split WHERE role = 'pp_stage' AND host + step_untracked > 0.3
UNION ALL
SELECT 34, 'finding', 'loop GC',
  printf('%s: GC %.1f%% of the window', substr(process, instr(process, ' · ') + 3), 100 * gc),
  'rule: a loop thread > 3% in GC'
FROM atom_loop_split WHERE gc > 0.03
UNION ALL
SELECT 35, 'finding', 'loop outside spans',
  printf('%s: %.0f%% of the window outside top-level spans', substr(process, instr(process, ' · ') + 3), 100 * outside_spans),
  'rule: > 20%: the catalog misses part of this loop, or the process started / stopped in the window'
FROM atom_loop_split WHERE outside_spans > 0.2
UNION ALL
SELECT 36, 'finding', printf('possible down-clock / power cap on stage %d', stage),
  printf('stage %d (GPU %s): sclk %.0f MHz running = %.0f%% of the median stage''s %.0f MHz; power within 3%% of its %.0f W cap %.0f%% of the window%s',
    stage, gpus, sclk_active, 100 * sclk_vs_median, median_sclk_active, power_cap, 100 * coalesce(cap_share, 0),
    iif(busy_vs_median < 0.9, printf('; busy %.0f%% vs the median stage''s %.0f%%: idle gaps inside a second lower its sampled clock too', busy_mean, median_busy), '')),
  'rule: running sclk < 95% of the median stage''s, or power within 3% of the cap > 20% of the window: the node''s clock, not the kernel path, can make this stage slower'
FROM atom_stage_gpu_vs_median WHERE sclk_vs_median < 0.95 OR cap_share > 0.2
UNION ALL
SELECT 40, 'finding', 'pd-send send dominated by one step',
  printf('%s: %s %.0f%% of the send', substr(process, instr(process, ' · ') + 3), step, 100 * self_share),
  'rule: one sub-step > 40% of the send''s wall (self time)'
FROM atom_pd_xfer_steps WHERE rn = 1 AND self_share > 0.4 AND step != 'pd.xfer (untimed)'
UNION ALL
SELECT 41, 'finding', 'pd-send sends queue longer than they run',
  printf('%s: queue %.1f ms vs send %.1f ms', substr(process, instr(process, ' · ') + 3), queue_mean_ms, xfer_mean_ms),
  'rule: mean queue wait > 2x mean send'
FROM atom_pd_send_summary WHERE queue_mean_ms > 2 * xfer_mean_ms
UNION ALL
SELECT 42, 'finding', 'pd-send send time untimed',
  printf('%s: %.0f%% of the send outside every sub-step', substr(process, instr(process, ' · ') + 3), 100 * self_share),
  'rule: > 10%: a step the catalog does not time'
FROM atom_pd_xfer_steps WHERE step = 'pd.xfer (untimed)' AND self_share > 0.1
-- pd-send detail (atom.pdsend_detail): pd.build per stage and minute, its fits, where the send
-- wall goes, stalls, samples inside pd.build and who holds the GIL while it waits
UNION ALL
SELECT 1600 + 10 * coalesce(b.stage, 0) AS ord, 'pd-send detail' AS section,
  printf('%s: pd.build', substr(b.process, instr(b.process, ' · ') + 3)) AS item,
  printf('p50 %.2f · p90 %.2f · p99 %.2f ms a send (%.0f calls) · %.0f%% of the send%s%s',
    b.build_p50_ms, b.build_p90_ms, b.build_p99_ms, b.build_calls_per_send, 100 * b.build_share,
    iif(b.pages_mean IS NULL, '', printf(' · %.0f pages', b.pages_mean)),
    coalesce((SELECT printf(' · %.3f ms + %.3f us %s (R^2 %.2f)', f.a_ms, f.b_us,
        CASE f.x WHEN 'items' THEN 'an item' WHEN 'pages' THEN 'a page' WHEN 'desc' THEN 'a descriptor'
          ELSE 'a dst block' END, f.r2)
      FROM atom_pd_build_fit f WHERE f.grp = b.grp AND f.x IN ('items', 'pages', 'desc', 'dst_blocks')
      ORDER BY round(f.r2, 2) DESC, CASE f.x WHEN 'pages' THEN 0 WHEN 'items' THEN 1 WHEN 'desc' THEN 2 ELSE 3 END
      LIMIT 1), '')) AS value,
  coalesce((SELECT printf('on CPU at most %.0f%%%s: %s%.1f ms a send waiting (GIL, run queue or a block)', 100 * c.build_cpu_max,
      iif(c.build_cpu_fit IS NULL, '', printf(' (fit %.0f%%, R^2 %.2f)', 100 * c.build_cpu_fit, c.fit_r2)),
      iif(c.build_wait_src = 'bound', 'at least ', ''), c.build_wait_ms)
    FROM atom_pd_build_cpu c WHERE c.grp = b.grp), 'no span CPU clock: on-CPU share unknown') AS note
FROM atom_pd_build_minute b WHERE b.minute IS NULL AND b.grp != -1
UNION ALL
SELECT 1690, 'pd-send detail', 'pd.build per minute (all pd-send)',
  group_concat(printf('m%d %.2f/%.2f ms @%.0f/s%s%s', minute, build_p50_ms, build_p90_ms, sends_per_s,
    iif(client_inflight IS NULL, '', printf(' · %.0f in flight', client_inflight)),
    iif(nic_mb_per_request IS NULL, '', printf(' · %.0f MB/req', nic_mb_per_request))), ' · '),
  'p50/p90 a send @ sends/s; client requests in flight and producer NIC MB a request when recorded'
FROM (SELECT * FROM atom_pd_build_minute WHERE grp = -1 AND minute IS NOT NULL ORDER BY minute)
HAVING count(*) > 0
UNION ALL
SELECT 1691, 'pd-send detail', 'pd.build vs its size (all)',
  group_concat(printf('%s: %.3f ms + %.3f us each, R^2 %.2f', x, a_ms, b_us, r2), ' · '),
  printf('best: %s (T9 args; per stage in the pd.build rows); rule: R^2 >= 0.5 and >= 0.1 us a page (1 us an item) = per-element work at Python speed',
    (SELECT f.x || ' ' || f.verdict FROM atom_pd_build_fit f WHERE f.grp = -1 AND f.x IN ('items', 'pages', 'desc', 'dst_blocks')
     ORDER BY f.r2 DESC LIMIT 1))
FROM (SELECT * FROM atom_pd_build_fit WHERE grp = -1 AND x IN ('items', 'pages', 'desc', 'dst_blocks') ORDER BY r2 DESC)
HAVING count(*) > 0
UNION ALL
SELECT 1691, 'pd-send detail', 'pd.build vs its size', 'not recorded',
  'no T9 args on pd.build / pd.xfer (ATOM_SYSPROF_ARGS=0 or a drain from before T9)'
WHERE NOT EXISTS (SELECT 1 FROM atom_pd_build_fit WHERE x IN ('items', 'pages', 'desc', 'dst_blocks'))
  AND EXISTS (SELECT 1 FROM atom_pd_send_one)
UNION ALL
SELECT 1692, 'pd-send detail', 'pd.build vs what runs beside it (all)',
  group_concat(printf('%s: %+.2f ms each, R^2 %.2f', x, b_ms, r2), ' · '),
  'time-weighted counts over each build; a weak test (the batch schedule moves them together; a count is a poor proxy for the GIL holder): R^2 < 0.2 = no linear relation, read the wait-holders row'
FROM atom_pd_build_fit WHERE grp = -1 AND x IN ('sends in flight', 'others in pd.rdma', 'others in pd.build')
HAVING count(*) > 0
UNION ALL
SELECT 1700 + 10 * coalesce(t.stage, 0), 'pd-send detail',
  printf('%s: send wall', substr(t.process, instr(t.process, ' · ') + 3)),
  printf('on CPU %s · run queue %s · other off-CPU %s (cuda sync %.0f%%)',
    iif(t.cpu_share IS NULL, 'n/a', printf('%.0f%%', 100 * t.cpu_share)),
    iif(t.runq_share IS NULL, 'n/a', printf('%s%.0f%%', iif(t.runq_src GLOB 'process*', '<= ', ''), 100 * t.runq_share)),
    iif(t.other_offcpu_share IS NULL, 'n/a', printf('%.0f%%', 100 * t.other_offcpu_share)), 100 * t.sync_share),
  printf('other off-CPU = %s; %d senders, %.2f busy; cpu: %s; run queue: %s%s; queue wait %.2fx the send wall',
    coalesce(t.other_offcpu_kind, 'n/a'),
    (SELECT count(*) FROM atom_pd_send_thread_split u WHERE u.grp = t.grp AND u.utid IS NOT NULL), t.busy_share,
    coalesce(t.cpu_src, 'not recorded'), coalesce(t.runq_src, 'not recorded'),
    iif(t.sampled_s > 0, printf('; samples: running %.0f%%, off-CPU %.0f%%, run queue from samples %.0f%% (+-%.0f), most in %s',
      100 * t.sampled_running_share, 100 * t.sampled_offcpu_share, 100 * coalesce(t.runq_from_samples, 0),
      100 * coalesce(t.runq_from_samples_se, 0), coalesce(t.offcpu_top_site, '?')), ''),
    coalesce(t.queue_vs_send, 0))
FROM atom_pd_send_thread_split t WHERE t.utid IS NULL
UNION ALL
SELECT 1789, 'pd-send detail', 'stalls by likely cause',
  group_concat(printf('%s %d (%.1f s)', CASE cause_key WHEN 'landing' THEN 'big transfers ran out of landing credits'
    WHEN 'gc' THEN 'GC pause' WHEN 'big' THEN 'big transfers' WHEN 'staged' THEN 'big transfers, staged path'
    WHEN 'kfd' THEN 'KFD eviction' WHEN 'cold' THEN 'cold path' WHEN 'nic' THEN 'NIC tx drop'
    WHEN 'memory' THEN 'node memory stalls' ELSE 'unexplained' END, n, ms / 1e3), ' · '),
  'events of atom_pd_send_stalls by cause_key, the first rule that holds: a GC pass >= 100 ms in the process of half the stuck sends; KFD evictions on the pd-send or decode nodes; >= 5 s idle before (cold path); big transfers (>= 2 staging slots) staged >= 30% and 2x the window with landing on; big transfers with no landing (staged path); big transfers; NIC tx < half the window; memory stalls on the pd-send or decode nodes; seconds = summed event length'
FROM (SELECT cause_key, count(*) AS n, sum(dur_ms) AS ms FROM atom_pd_send_stalls GROUP BY cause_key ORDER BY ms DESC)
HAVING count(*) > 0
UNION ALL  -- ord 1791-1795 = rank (ms x stuck sends, then time), so no two events tie
SELECT 1790 + s.rn, 'pd-send detail', printf('stall at +%.1f s', s.from_s),
  printf('%.0f ms, %s (%d/%d), %d/%d sender threads stuck, %s %.0f%% of their wall, on CPU %s: queue max %.0f ms, %d sends queued >= 100 ms%s%s; cause: %s%s',
    s.dur_ms, s.scope, s.processes, s.pd_sends, s.threads_stuck, s.sender_threads, s.top_step, 100 * s.top_step_share,
    iif(s.cpu_share IS NULL, 'n/a', printf('%.0f%%', 100 * s.cpu_share)), coalesce(s.queue_max_ms, 0), coalesce(s.queued_100ms, 0),
    iif(s.idle_before_s >= 5, printf('; first sends after %.0f s idle', s.idle_before_s), ''),
    iif(s.nic_tx_gb_per_s IS NULL, '', printf('; node NIC tx %.2f GB/s (window %.2f)', s.nic_tx_gb_per_s, s.nic_tx_window_gb_per_s)),
    s.cause, iif(s.also IS NULL, '', '; also: ' || s.also)),
  printf('the 5 largest by length x stuck sends, largest first; sends >= 50 ms and >= 5x their process p90, grouped by time; big = >= 2 staging slots (%.0f%% of the stuck sends, %.1f slots a send; the window''s big sends %.1f); staged = slots written page run by page run after a landing credit wait ran out (%d sends); on CPU near 100%% = spinning (busy poll), near 0 = blocked; after >= 5 s idle = a cold path',
    100 * coalesce(s.big_share, 0), coalesce(s.slots_per_send, 0), coalesce(s.window_big_slots_per_send, 0),
    coalesce(s.credit_timeouts, 0))
FROM (SELECT *, row_number() OVER (ORDER BY dur_ms * sends DESC, event) AS rn FROM atom_pd_send_stalls ORDER BY rn LIMIT 5) s
UNION ALL
SELECT 1796, 'pd-send detail', 'pd.build hot functions (all, samples)',
  group_concat(printf('%s %.0f%%%s', function, 100 * self_share, iif(kind = 'loop frame', ' (loop frame)', '')), ' · '),
  printf('%d samples in pd.build; %.0f%% under a comprehension / generator frame', max(build_samples), 100 * max(loop_share_of_build))
FROM (SELECT * FROM atom_pd_build_hot WHERE grp = -1 AND self_s > 0 ORDER BY rn LIMIT 5)
HAVING count(*) > 0
UNION ALL
SELECT 1797, 'pd-send detail', 'while pd.build waits, running (all, samples)',
  group_concat(printf('%s %.0f%%', running_in, 100 * share), ' · '),
  printf('%d off-CPU samples in pd.build; same-pass samples of the process''s other threads', max(waits))
FROM (SELECT * FROM atom_pd_build_blockers WHERE grp = -1 ORDER BY rn LIMIT 4)
HAVING count(*) > 0
UNION ALL
SELECT 1798, 'pd-send detail', 'who holds the GIL while pd.build waits (all, samples)',
  printf('another sender runs Python %.0f%% · another pd.build %.0f%% · only pd.rdma %.0f%% · anything %.0f%%',
    100 * other_send_python, 100 * other_build, 100 * only_rdma, 100 * other_running),
  printf('%d off-CPU samples in pd.build; same-pass samples of the process''s other threads (atom_pd_build_wait_holders)', waits)
FROM atom_pd_build_wait_holders WHERE grp = -1 AND waits > 0
-- pd-send detail findings
UNION ALL
SELECT 43, 'finding', 'pd-send stall: sends stuck together',
  printf('+%.1f s: %.0f ms, %s (%d/%d), %d/%d sender threads, in %s (on CPU %s); queue max %.0f ms; likely cause: %s%s', s.from_s,
    s.dur_ms, s.scope, s.processes, s.pd_sends, s.threads_stuck, s.sender_threads, s.top_step,
    iif(s.cpu_share IS NULL, 'n/a', printf('%.0f%%', 100 * s.cpu_share)), coalesce(s.queue_max_ms, 0), s.cause,
    iif(s.also IS NULL, '', '; also: ' || s.also)),
  'rule: a stall event (atom_pd_send_stalls) that left >= 10 sends queued >= 100 ms or stuck every sender thread; cause = the first that holds: a GC pass >= 100 ms in the process of half the stuck sends; KFD evictions on the pd-send or decode nodes; >= 5 s idle before (cold path); big transfers (>= 2 staging slots) staged >= 30% and 2x the window with landing on; big transfers with no landing (staged path); big transfers; NIC tx < half the window; memory stalls on the pd-send or decode nodes'
FROM (SELECT * FROM atom_pd_send_stalls WHERE queued_100ms >= 10 OR threads_stuck >= sender_threads
      ORDER BY dur_ms * sends DESC LIMIT 3) s
UNION ALL
SELECT 47, 'finding', 'pd-send stalls: big transfers outgrow the landing partition',
  printf('%d of %d stall events (%.1f of %.1f s): bursts of big transfers (%.1f slots a send; the window''s big sends %.1f) staged %.0f%% of their slots at %.1f ms a slot vs %.1f landed (window); the staged slots cost %.0f%% of the stuck wall, the rest is the burst itself',
    count(*), (SELECT count(*) FROM atom_pd_send_stalls), sum(dur_ms) / 1e3,
    (SELECT sum(dur_ms) FROM atom_pd_send_stalls) / 1e3, avg(slots_per_send), max(window_big_slots_per_send),
    100 * avg(staged_share), max(window_rdma_staged_ms), max(window_rdma_landed_ms), 100 * avg(staged_cost_share)),
  'rule: >= 3 events with cause landing. A PP stage gets pool / PP-size landing slots of each decode rank; a credit wait that runs out (LANDING_CREDIT_WAIT_S) sends the rest of that transfer staged, so a burst on every stage at once lengthens itself. The decode credit round trip is not timed: a small partition and slow credit return are not told apart. Levers (engine, not measured): more landing slots per stage, or a credit retry per slot'
FROM atom_pd_send_stalls WHERE cause_key = 'landing'
HAVING count(*) >= 3
UNION ALL
SELECT 44, 'finding', 'pd.build waits more than it runs',
  printf('%s: pd.build %.2f ms a send, on CPU at most %.0f%%%s: %s%.1f ms waiting%s', iif(c.grp = -1, 'all pd-send',
    substr(c.process, instr(c.process, ' · ') + 3)), c.build_ms, 100 * c.build_cpu_max,
    iif(c.build_cpu_fit IS NULL, '', printf(' (fit %.0f%%)', 100 * c.build_cpu_fit)),
    iif(c.build_wait_src = 'bound', 'at least ', ''), c.build_wait_ms,
    coalesce((SELECT printf('; a GIL wait: %.0f%% of it while another sender of this process runs Python (atom_pd_build_wait_holders)',
      100 * h.other_send_python) FROM atom_pd_build_wait_holders h WHERE h.grp = -1 AND h.waits > 0), '')),
  'rule: span CPU clocks bound pd.build''s on-CPU share < 60% (atom_pd_build_cpu); making it cheaper saves at least its own CPU, and under load also part of the others'' wait'
FROM atom_pd_build_cpu c WHERE c.grp = -1 AND c.build_cpu_max < 0.6
UNION ALL
SELECT 45, 'finding', 'pd.build: per-element Python work',
  printf('%s: %.3f us %s over %.0f a send (R^2 %.2f) = %.0f%% of its %.2f ms', iif(grp = -1, 'all pd-send',
    substr(process, instr(process, ' · ') + 3)), b_us, CASE x WHEN 'items' THEN 'an item' WHEN 'pages' THEN 'a page'
      WHEN 'desc' THEN 'a descriptor' ELSE 'a dst block' END, x_mean, r2, 100 * scaling_share, y_mean_ms),
  'rule: atom_pd_build_fit verdict per-element work at Python speed (R^2 >= 0.5, >= 0.1 us a page, 1 us an item)'
FROM (SELECT * FROM atom_pd_build_fit WHERE x IN ('items', 'pages', 'desc', 'dst_blocks')
      AND verdict = 'per-element work at Python speed' ORDER BY grp = -1 DESC, r2 DESC LIMIT 1)
UNION ALL
SELECT 46, 'finding', 'pd-send senders wait for a CPU',
  printf('%s: run queue %.0f%% of the send wall', substr(process, instr(process, ' · ') + 3), 100 * runq_share),
  'rule: the senders'' thread run-queue counters > 10% of their send wall (atom_pd_send_thread_split)'
FROM atom_pd_send_thread_split WHERE utid IS NULL AND runq_src = 'thread counter' AND runq_share > 0.1
-- AgentX handoff (atom.agentx): the P/D hand-off loop over the window (ratios of
-- window means) and the collapse detector (rules in atom_agentx_rule)
UNION ALL
SELECT 50, 'finding', 'AgentX hand-off collapse',
  printf('from minute %d for %d min%s: decode prefix hit %.2f, worst-stage pd-send queue %.1f s, in-flight %.0f (C%.0f)',
    c.start_minute, c.run_minutes, iif(c.to_window_end, ' (never recovered)', ''),
    (SELECT avg(d_hit) FROM atom_agentx_collapse_minute WHERE wrong_way),
    (SELECT avg(pd_queue_ms_max) FROM atom_agentx_collapse_minute WHERE wrong_way) / 1000.0,
    (SELECT avg(inflight) FROM atom_agentx_collapse_minute WHERE wrong_way), r.conc),
  printf('rule: >= %d consecutive minutes with in-flight >= %.2f x C, decode prefix hit < %.1f and the worst pd-send queue >= max(%.0f ms, %.0f x write); chain: %s',
    r.run_min, r.inflight_of_conc, r.hit_floor, r.queue_ms, r.queue_x_write,
    (SELECT group_concat(printf('%s +%.0f s', signal, offset_s), ' -> ') FROM (SELECT * FROM atom_agentx_chain ORDER BY first_s, signal)))
FROM atom_agentx_collapse c, atom_agentx_rule r
UNION ALL
SELECT 1500, 'AgentX handoff', 'collapse detector',
  CASE WHEN c.start_minute IS NOT NULL
    THEN printf('collapse from minute %d (%d of %d minutes wrong way%s)', c.start_minute, c.minutes_in_collapse, c.window_minutes,
      iif(c.to_window_end, ', to the window end', ''))
    WHEN EXISTS (SELECT 1 FROM atom_agentx_chain) THEN printf('no collapse; transient at minute %d recovered',
      (SELECT anchor_minute FROM atom_agentx_chain LIMIT 1))
    ELSE 'no collapse' END,
  printf('rule: >= %d consecutive minutes of in-flight >= %.2f x C%.0f, decode prefix hit < %.1f, worst pd-send queue >= max(%.0f ms, %.0f x write); per minute: atom_agentx_collapse_minute',
    r.run_min, r.inflight_of_conc, r.conc, r.hit_floor, r.queue_ms, r.queue_x_write)
FROM atom_agentx_rule r LEFT JOIN atom_agentx_collapse c
WHERE EXISTS (SELECT 1 FROM atom_agentx_minute WHERE d_hit IS NOT NULL)
UNION ALL
SELECT 1500, 'AgentX handoff', 'collapse detector', 'cannot judge',
  'no decode prefix-hit series in this trace (imported before the AgentX tracks): re-run import-kit'
WHERE EXISTS (SELECT 1 FROM atom_agentx_minute WHERE inflight IS NOT NULL)
  AND NOT EXISTS (SELECT 1 FROM atom_agentx_minute WHERE d_hit IS NOT NULL)
  AND EXISTS (SELECT 1 FROM process WHERE name GLOB '*decode engine (engine metrics)*')
UNION ALL
SELECT 1501, 'AgentX handoff', printf('chain (%s at minute %d)', (SELECT anchor FROM atom_agentx_chain LIMIT 1), (SELECT anchor_minute FROM atom_agentx_chain LIMIT 1)),
  group_concat(printf('%s +%.0f s', signal, offset_s), ' -> '),
  'first 10 s bin each signal stays past its threshold (atom_agentx_chain.rule); scrape signals lag client ones by <= 10 s'
FROM (SELECT * FROM atom_agentx_chain ORDER BY first_s, signal) HAVING count(*) > 0
UNION ALL
SELECT 1502, 'AgentX handoff', 'in-flight / mean latency', printf('%.0f / %.1f s', inflight, latency_mean_s),
  printf('client requests in service (time-weighted); Little: %.2f req/s x %.1f s = %.0f; TTFT mean %.1f s', finished_per_s, latency_mean_s,
    inflight_little, ttft_mean_s)
FROM atom_agentx_summary WHERE inflight IS NOT NULL
UNION ALL
SELECT 1503, 'AgentX handoff', 'decode prefix hit', printf('%.2f', s.d_hit),
  printf('prefix-cached / prompt tokens over the decodes%s', iif(x.retention_s IS NULL, '; decode LRU retention not in the trace (no [Cache Pool] lines)',
    printf('; LRU retention %.1f s (min node %.1f s) vs follow-up decode gap (think + TTFT) p50 %.1f s: %.0f%% of follow-ups land after eviction',
      x.retention_s, s.d_retention_min_s, x.decode_gap_p50_s, 100 * x.gaps_over_retention)))
FROM atom_agentx_summary s, atom_agentx_session x WHERE s.d_hit IS NOT NULL
UNION ALL
SELECT 1504, 'AgentX handoff', 'P->D bytes per request', printf('%.2f GB', pd_gb_per_req),
  iif(pd_new_ktok_per_req IS NULL, '', printf('%.1fK prompt tokens per request the decodes did not hold; ', pd_new_ktok_per_req))
    || printf('GB = the decodes'' NIC rx / requests finished in the window, '
    || 'incl. Store puts into segments the decodes host (not separable); decode rx %.1f GB/s, tx %.1f GB/s, producer tx %.1f GB/s',
    d_rx_gbs, d_tx_gbs, p_tx_gbs)
FROM atom_agentx_summary WHERE pd_gb_per_req IS NOT NULL
UNION ALL
SELECT 1505, 'AgentX handoff', 'pd-send stage 0 utilization / queue',
  printf('%.2f / %.0f ms (write %.0f ms)', pd0_util, pd0_queue_ms, pd0_write_ms),
  printf('worst stage %d: queue %.0f ms; utilization = (lookup + write + notify) s/s / %d workers, worst stage %.2f',
    pd_queue_stage, pd_queue_ms_max, atom_agentx_pd_send_workers(), pd_util_max)
FROM atom_agentx_summary WHERE pd0_util IS NOT NULL
UNION ALL
SELECT 1506, 'AgentX handoff', 'producer KV held by finished requests',
  printf('%.0f%% of blocks · kv_blocks gate closed %s', 100 * p_kv_held_share,
    iif(gate_kv_blocks IS NULL, 'n/a', printf('%.1f%%', 100 * gate_kv_blocks))),
  printf('deferred-free requests %.1f%s; pp_inflight gate closed %s', p_deferred_free,
    iif(p_held_send IS NULL, '', printf(' (send leg %.1f)', p_held_send)),
    iif(gate_pp_inflight IS NULL, 'n/a', printf('%.0f%%', 100 * gate_pp_inflight)))
FROM atom_agentx_summary WHERE p_kv_held_share IS NOT NULL
UNION ALL
SELECT 1507, 'AgentX handoff', 'producer computed tok/s', printf('%,d', CAST(round(p_computed_tok_s) AS INT)),
  printf('prompt hit HBM %.1f%% · Store %.1f%%; producer queue %.1f s; starved %.2f (the busiest stage not computing)',
    100 * p_hbm_share, 100 * p_store_share, p_queue_s, p_starved)
FROM atom_agentx_summary WHERE p_computed_tok_s IS NOT NULL
UNION ALL
SELECT 1508, 'AgentX handoff', 'result tok/s/GPU', printf('%,d', CAST(round(tok_s_gpu) AS INT)), 'point.json (InferenceX)'
FROM atom_agentx_summary WHERE tok_s_gpu IS NOT NULL
UNION ALL
SELECT 1509, 'AgentX handoff', 'decode seats',
  printf('running %.0f + waiting for KV %.0f · KV transfer %.1f s', d_running, d_waiting_kv, d_xfer_s),
  'summed over the decodes; per node and minute: atom_agentx_decode_minute'
FROM atom_agentx_summary WHERE d_running IS NOT NULL
UNION ALL
SELECT 1510, 'AgentX handoff', 'sessions',
  printf('%d follow-up turns of %d requests · think p50 %.1f s (p90 %.0f) · decode gap p50 %.1f s (p90 %.0f)',
    follow_ups, requests, think_p50_s, think_p90_s, decode_gap_p50_s, decode_gap_p90_s),
  'follow-up = turn k-1 ended before turn k started; decode gap = think + TTFT; by gap: atom_agentx_gap_buckets'
FROM atom_agentx_session WHERE follow_ups > 0
UNION ALL
SELECT 1511, 'AgentX handoff', 'router', printf('%.0f%% of decode routes relocated', 100 * r_relocate_share),
  'a relocated turn lands on a decode without its prefix'
FROM atom_agentx_summary WHERE r_relocate_share IS NOT NULL
UNION ALL
SELECT 1520 + row_number() OVER (ORDER BY gap_ms DESC), 'AgentX handoff', printf('slow decode node %s', node),
  printf('+%.1f ms per step vs the fastest node at equal batch', gap_ms),
  printf('%d batch bands of 16 rows (%d-%d), %d 10 s bins; rule: >= 3 ms; per band: atom_agentx_decode_bands', bands, band_from, band_to, bins)
FROM atom_agentx_decode_node_gap WHERE gap_ms >= 3
-- tracepoints (atom.tp, the engine's notes; atom.tp_summary): per request, per send, per PP
-- pass over the window. Every row reads a tp table, so none shows on a trace without notes.
UNION ALL
SELECT 1540, 'request chain (tracepoints)', 'chains in the window',
  iif(chains > 0, printf('%d whole, %d complete (%.0f%%)', chains, complete, 100 * complete_share), 'no whole chain')
    || iif(unplaced > 0, printf(' · %d unplaced', unplaced), ''),
  'atom_req_chain; whole = P arrive and D first token both in the window; the segments read the complete ones'
    || iif(readmitted > 0, printf(' except the %d re-admitted on D (their sends and landing mix two admissions)', readmitted), '')
    || iif(missing IS NULL, '', '; whole, not complete, missing: ' || missing)
    || iif(unplaced > 0, '; unplaced = no P arrive or D first token, only counted: cut at the notes'' edge (export-run '
      || 'keeps them 2 s past its cut), lost, or no pd.handoff (chunked / early handoff); missing: ' || unplaced_missing, '')
FROM atom_tp_chain_cover
UNION ALL
SELECT 1540 + seg_ord, 'request chain (tracepoints)',
  iif(segment = 'decode queue', 'decode queue (inside pd wait)', segment),
  printf('p50 %.1f · p90 %.1f · mean %.1f ms · %.0f%% of the mean e2e', p50_ms, p90_ms, mean_ms, 100 * share_of_e2e),
  CASE segment
    WHEN 'producer queue' THEN 'P: Scheduler.extend -> admit'
    WHEN 'prefill' THEN 'P: admit -> the prefill''s token (its PP passes, Store loads)'
    WHEN 'pd wait' THEN 'P''s token -> the critical stage''s pd.submit: handoff, router, D admission (P clock)'
    WHEN 'send queue' THEN 'the critical send (the last one done): pd.submit -> pd.exec'
    WHEN 'send ready wait' THEN 'the critical send waits for its stage''s READY'
    WHEN 'send write' THEN 'the critical send: build, staging, RDMA, completion'
    WHEN 'notify landing' THEN 'last pd.done -> D takes the KV (notifier, network, D poll, seat wait); carries the P-D clock error'
    WHEN 'first decode' THEN 'D: KV landed -> first token'
    WHEN 'e2e' THEN coalesce((SELECT printf('P arrive -> D first token; client TTFT p50 %.1f · p90 %.1f · mean %.1f ms over %d '
        || 'requests sent and answered in the window: API ingress, router and D''s response path are outside e2e',
        1e3 * p50_s, 1e3 * p90_s, 1e3 * mean_s, requests) FROM atom_tp_client_ttft),
      'P arrive -> D first token; no client request was sent and answered in the window')
    ELSE 'D: arrive -> receive (D clock)' END
FROM atom_tp_chain_split
UNION ALL
SELECT 1550 + row_number() OVER (ORDER BY node), 'decode prefix hit per request (tracepoints)', node,
  printf('%d landed · hit < 0.5: %d (%.0f%%) · warm on P, missed here: %d (%.0f%%) · token hit %s', requests, low_hit,
    100 * low_hit_share, missed, 100 * missed_share, iif(hit_share_tok IS NULL, 'n/a', printf('%.2f', hit_share_tok))),
  printf('hit = this decode''s own prefix hit at landing; missed = P hit >= 0.5 and this decode >= 0.25 less (%d with P''s hit); '
    || 'per minute: atom_route_miss', with_p)
FROM atom_tp_route_node
UNION ALL
SELECT 1560 + coalesce(stage, 9), 'P->D send exact (tracepoints)', printf('%s stage %s', node, coalesce(stage, '?')),
  iif(paired = 0, 'no send paired',
    printf('queue p50 %.1f · p90 %.1f ms · write p50 %s · p90 %s ms · ready wait mean %s ms', queue_p50_ms, queue_p90_ms,
      iif(write_p50_ms IS NULL, 'n/a', printf('%.1f', write_p50_ms)), iif(write_p90_ms IS NULL, 'n/a', printf('%.1f', write_p90_ms)),
      iif(ready_wait_mean_ms IS NULL, 'n/a', printf('%.1f', ready_wait_mean_ms)))),
  printf('%d sends (%d paired, %d failed), %.1f dst blocks each; queue = pd.submit -> pd.exec, write = exec -> done minus the '
    || 'ready wait, of the ok sends (atom_pd_send_exact); the kit''s means: P->D send', sends, paired, failed, blocks_mean)
FROM atom_tp_pd_send_stage
UNION ALL
SELECT 1570, 'PP pass (tracepoints)', printf('%s passes', node),
  printf('%d · head send -> last stage done p50 %s · p90 %s ms', passes,
    iif(pass_p50_ms IS NULL, 'n/a', printf('%.1f', pass_p50_ms)), iif(pass_p90_ms IS NULL, 'n/a', printf('%.1f', pass_p90_ms))),
  'atom_pp_pass: a pass by its metadata batch seq; a stage on another node than the head has none'
FROM atom_tp_pp_node
UNION ALL
SELECT 1571 + coalesce(stage, 0), 'PP pass (tracepoints)', printf('%s stage %s', node, coalesce(stage, '?')),
  printf('forward p50 %s · p90 %s ms · meta wait p50 %s · p90 %s ms · transit p50 %s ms',
    iif(fwd_p50_ms IS NULL, 'n/a', printf('%.1f', fwd_p50_ms)), iif(fwd_p90_ms IS NULL, 'n/a', printf('%.1f', fwd_p90_ms)),
    iif(meta_wait_p50_ms IS NULL, 'n/a', printf('%.1f', meta_wait_p50_ms)),
    iif(meta_wait_p90_ms IS NULL, 'n/a', printf('%.1f', meta_wait_p90_ms)),
    iif(transit_p50_ms IS NULL, 'n/a', printf('%.2f', transit_p50_ms))),
  printf('%d passes; forward = recv -> done (upstream wait + compute + launch), upstream recv mean %s ms of it; meta wait = '
    || 'previous done -> recv (the head''s next metadata: head dispatch, not the PP bubble)', passes,
    iif(upstream_recv_mean_ms IS NULL, 'n/a', printf('%.1f', upstream_recv_mean_ms)))
FROM atom_tp_pp_stage
-- tracepoint findings
UNION ALL
SELECT 51, 'finding', 'TTFT: one segment dominates (tracepoints)',
  printf('%s: %.0f%% of the mean P arrive -> D first token (mean %.1f of %.1f ms; p50 %.1f · p90 %.1f ms) over %d complete chains',
    s.segment, 100 * s.share_of_e2e, s.mean_ms, e.mean_ms, s.p50_ms, s.p90_ms, s.chains),
  'rule: one segment''s mean >= 50% of the mean e2e over >= 20 complete chains (atom_req_chain), prefill (the expected '
    || 'work) left out; e2e leaves out API ingress, router and D''s response path'
    || iif(s.segment = 'notify landing', '; notify landing also holds the P-D clock error (a p50 below 0 = skew, not time)', '')
FROM atom_tp_chain_split s JOIN atom_tp_chain_split e ON e.segment = 'e2e'
WHERE s.seg_ord <= 8 AND s.segment != 'prefill' AND s.share_of_e2e >= 0.5 AND s.chains >= 20
UNION ALL
SELECT 52, 'finding', 'decode missed warm prefixes (tracepoints)',
  printf('%s: %d of %d landed requests (%.0f%%) were warm on P (hit >= 0.5) but held >= 0.25 less here; hit < 0.5 on %.0f%%',
    node, missed, requests, 100 * missed_share, 100 * low_hit_share),
  'rule: missed > 20% of a decode''s landed requests, >= 20 landed (atom_route_miss): routed where the prefix was not held, '
    || 'or evicted before the turn came back'
FROM atom_tp_route_node WHERE requests >= 20 AND missed_share > 0.2
UNION ALL
SELECT 53, 'finding', 'P->D sends queue longer than they write (tracepoints, exact)',
  printf('%s stage %s: queue p50 %.1f ms vs write p50 %.1f ms (p90 %.1f vs %.1f) over %d paired sends, %d failed', node,
    coalesce(stage, '?'), queue_p50_ms, write_p50_ms, queue_p90_ms, write_p90_ms, paired, failed),
  'rule: exact queue p50 > 2x write p50 (of the ok sends), >= 20 paired sends (atom_pd_send_exact); finding 13 reads '
    || 'the kit''s means'
FROM atom_tp_pd_send_stage WHERE paired >= 20 AND queue_p50_ms > 2 * write_p50_ms
-- capacity (atom.capacity): A, the binding stage's 30 s pass-time fit, the closed loop (ord 1800-1819)
UNION ALL
SELECT ord, section, item, value, note FROM atom_capacity_card
-- sessions (atom.sessions): the window's turns paired into sessions, avoidable prefill (ord 1820)
UNION ALL
SELECT 1820, 'sessions', 'avoidable prefill',
  printf('%.1f%% of computed (big prefix losses %.1f%%, draft window rebuild %.1f%%); %d turns lost >= %,d tokens',
    100 * avoidable_share, 100 * big_share, 100 * rebuild_share, big_n, (SELECT big_loss_tok FROM atom_sess_param)),
  printf('pairing by %s (match %.1f%%), %,d window requests, %,d computed tok/request', pairing, 100 * coalesce(match_rate, 0),
    requests, CAST(round(computed_per_req) AS INT))
    || iif(pairing = 'instance', '', '; no session ids on the request slices: replays of one conversation pair with each '
      || 'other (re-import, or python -m atom.sysprof sessions TRACE reads the records)')
FROM atom_sess_summary
UNION ALL
SELECT 1820, 'sessions', 'avoidable prefill', 'not measured',
  iif(EXISTS (SELECT 1 FROM atom_sess_window), 'no client request with a prompt started in the window (no request slices)',
      'no profiling window in the trace')
WHERE NOT EXISTS (SELECT 1 FROM atom_sess_summary)
-- Store load (atom.storeload): per request from the importer's summary of the Store's load log, the load
-- threads from samples, the head's dispatch from spans (ord 1830-1859)
UNION ALL
SELECT 1830 + ord, 'Store load', item,
  CASE unit WHEN 'ms' THEN printf('%.0f ms', value) WHEN 'share' THEN printf('%.1f%%', 100 * value)
    WHEN 'share of busy' THEN printf('%.1f%% of busy', 100 * value) WHEN 'threads' THEN printf('%.2f threads', value)
    ELSE printf('%.2f', value) END,
  coalesce(note, '')
FROM atom_storeload_summary WHERE value IS NOT NULL
UNION ALL
SELECT 1855 + row_number() OVER (ORDER BY part), 'Store load', part, 'not measured', coalesce(reason, '')
FROM atom_storeload_status
WHERE status != 'measured'
-- hand-off hold (atom.hold): both definitions per producer process, the gauge's read phase, the steps per node,
-- what is not measured (ord 2000 + 3 x process + definition; 2100 + 100 x node + the split's ord; then status)
UNION ALL
SELECT 2000 + 3 * (dense_rank() OVER (ORDER BY process) - 1)
    + CASE definition WHEN 'leg request-seconds, all legs' THEN 0 WHEN 'leg request-seconds, P->D send legs' THEN 1 ELSE 2 END,
  'hand-off hold',
  iif((SELECT count(DISTINCT process) FROM atom_hold_metrics) > 1, substr(process, 1, instr(process, ' · ') - 1) || ': ', '')
    || 'held per finished request: ' || definition || iif(definition = 'leg request-seconds, all legs', ' (primary)', '')
    || iif(definition = 'Little on the gauge', ' (biased high)', ''),
  printf('%.0f ms (%.1f held / %.2f finished per s)', hold_ms, held_requests, finished_per_s),
  window || ': ' || note
    || iif(definition = 'Little on the gauge', '; read at each metrics push at the top of the head loop, mostly right after '
      || 'a pass''s collect added its finished requests and before their frees', '')
FROM atom_hold_metrics
WHERE definition != 'gauge - all legs' AND window = iif(EXISTS (SELECT 1 FROM atom_hold_metrics WHERE window = 'full window'),
  'full window', 'profiling window')
UNION ALL
SELECT 2040, 'hand-off hold', 'gauge read phase (spans)',
  printf('%.0f%% of %d metrics pushes within 20 ms of a collect vs %.0f%% of random instants', 100 * push_within_20ms, pushes,
    100 * random_within_20ms),
  printf('a push %.0f ms after the last collect on average vs %.0f ms at random', push_since_collect_ms, random_since_collect_ms)
FROM atom_hold_gauge_phase WHERE pushes > 0
UNION ALL
SELECT 2041, 'hand-off hold', 'report path', group_concat(node || ': ' || path, ', '), group_concat(note, '; ')
FROM atom_hold_path HAVING count(*) > 0
UNION ALL
SELECT 2100 + 100 * coalesce(n.k - 1, 0) + x.ord, 'hand-off hold',
  iif(x.node IS NULL OR (SELECT count(*) FROM atom_hold_path) < 2, '', x.node || ': ') || trim(x.part),
  iif(x.ms IS NULL, 'not measured', printf('%.0f ms', x.ms)),
  x.source || coalesce('; ' || x.note, '')
FROM atom_hold_split x LEFT JOIN (SELECT node, row_number() OVER (ORDER BY node) AS k FROM atom_hold_path) n USING (node)
WHERE x.ord >= 10 AND (x.ms IS NOT NULL OR x.note GLOB 'not measured*')
UNION ALL
SELECT 2100 + 100 * (SELECT count(*) FROM atom_hold_path) + row_number() OVER (ORDER BY part), 'hand-off hold', part,
  'not measured', coalesce(reason, '')
FROM atom_hold_status
WHERE status = 'not measured' AND part != 'send done per request (spans)'
-- PP head (atom.headreplay, spans): the stage-0 GPU held by the head, its GIL, block accounting (ord 3000-3029)
UNION ALL
SELECT 3000, 'PP head (replay)', 'head holds the stage-0 GPU',
  iif(quality = 'ok', '', 'not judged: ' || quality_why || '; ')
    || printf('anchored gaps %.2f pts of stage-0 wall (%d of %d gaps > 5 ms at an exact anchor), all gaps %.2f (an upper '
    || 'bound; scaled to the engine''s idle %.2f); carried to stage %d ~%.2f-%.2f pts', coalesce(head_share_anchored_pts, 0),
    anchored_gaps5, gaps5, head_share_pts, coalesce(head_share_scaled_pts, 0), bind_stage, coalesce(bind_pts_lo, 0),
    coalesce(bind_pts_hi, 0)),
  printf('%.0f s; %d stage-0 gaps > 5 ms (%.1f s): downstream %.0f%%, runner host %.0f%%, waiting for the head %.0f%%; '
    || 'G from %s; the carry is an estimate (c 0.5-0.7) to the stage with the highest F over this trace''s window '
    || '(the verdict uses its own binding stage)', window_s, gaps5, gaps5_s, 100 * coalesce(downstream, 0),
    100 * coalesce(runner_host, 0), 100 * coalesce(waits_head, 0), g_source)
FROM atom_head_share
UNION ALL
SELECT 3000 + row_number() OVER (ORDER BY share_s DESC), 'PP head (replay)', printf('head busy in %s · %s', phase, span),
  printf('%.0f%% of the head share', 100 * of_share), printf('%.1f s', share_s)
FROM (SELECT * FROM atom_head_share_by_span ORDER BY share_s DESC LIMIT 3)
UNION ALL
SELECT 3005, 'PP head (replay)', 'head GIL',
  printf('busy off-CPU %.1f%% of the main thread; another head thread on CPU %.0f%% of it (base %.0f%% when on CPU)',
    100 * o.of_main, 100 * coalesce(o.other_on_cpu, 0), 100 * coalesce(n.other_on_cpu, 0)),
  'stack samples, threads of the head process only (a helper process shares no GIL)'
FROM atom_head_gil o JOIN atom_head_gil n ON n.cls = 'busy, on-CPU' WHERE o.cls = 'busy, off-CPU'
UNION ALL
SELECT 3005 + row_number() OVER (ORDER BY at_busy_off_threads DESC), 'PP head (replay)', printf('on CPU while it waits: %s', grp),
  printf('%.2f threads', at_busy_off_threads), printf('%d threads; %.0f%% of the window on CPU', threads, 100 * on_cpu_share)
FROM (SELECT * FROM atom_head_gil_thread ORDER BY at_busy_off_threads DESC LIMIT 3)
UNION ALL
SELECT 3010, 'PP head (replay)', printf('head block accounting (%s)', b.scope),
  printf('%.1f ms/pass (%.0f%% of the main thread''s wall): allocate %.1f, publish %.1f, free %.1f', b.ms_per_pass, 100 * b.of_wall,
    coalesce((SELECT ms_per_pass FROM atom_head_blocks x WHERE x.scope = b.scope AND x.kind = 'allocate' AND x.caller = '(all)'), 0),
    coalesce((SELECT ms_per_pass FROM atom_head_blocks x WHERE x.scope = b.scope AND x.kind = 'publish' AND x.caller = '(all)'), 0),
    coalesce((SELECT ms_per_pass FROM atom_head_blocks x WHERE x.scope = b.scope AND x.kind = 'free' AND x.caller = '(all)'), 0)),
  printf('%d passes; self time of admit.allocate, schedule.publish_store_hit, poll.free per batch.build', b.passes)
FROM atom_head_blocks b WHERE b.kind = '(all)' AND b.caller = '(all)'
  AND b.scope = iif(EXISTS (SELECT 1 FROM atom_head_blocks WHERE scope = 'full window'), 'full window', 'profiling window')
UNION ALL
SELECT 3012, 'PP head (replay)', printf('head process >= 1 core (%s)', scope),
  printf('%.0f%% of 3 s means (%.0f%% of seconds); mean %.2f, p99 %.2f cores', 100 * coalesce(ge_100_3s, 0), 100 * ge_100,
    cores_mean, cores_p99),
  'one GIL: a process near one core has no CPU left for its other threads'
FROM atom_head_cpu WHERE EXISTS (SELECT 1 FROM atom_hr_head)
UNION ALL
SELECT 3015 + row_number() OVER (ORDER BY item), 'PP head (replay)', item, status, coalesce(detail, '')
FROM atom_head_replay_status
WHERE status NOT IN ('measured', 'n/a') AND EXISTS (SELECT 1 FROM atom_hr_head)
UNION ALL
SELECT 3015, 'PP head (replay)', 'head', 'not measured', detail
FROM atom_head_replay_status WHERE item = 'head' AND NOT EXISTS (SELECT 1 FROM atom_hr_head)
-- findings of the modules above
UNION ALL
SELECT 54, 'finding', 'Store load threads wait for the forward stream',
  group_concat(printf('stage %d: %.2f of %d threads busy, %.0f%% of it fence + slot wait', stage, busy_threads, threads,
    100 * forward_stream_waits), ' · '),
  'rule: fence + slot wait > 50% of the load threads'' busy time and > 70% of them busy (atom_storeload_busy): '
    || 'loads queue behind the forward'
FROM atom_storeload_busy WHERE stage IS NOT NULL AND forward_stream_waits > 0.5 AND busy_threads > 0.7 * threads
HAVING count(*) > 0
UNION ALL
SELECT 55, 'finding', 'hold gauge phase-locked',
  printf('%.0f%% of the metrics pushes within 20 ms of a collect vs %.0f%% of random instants', 100 * push_within_20ms,
    100 * random_within_20ms),
  'rule: > 3x random over >= 20 pushes: Little on requests_deferred_free runs high; read the leg request-seconds'
FROM atom_hold_gauge_phase WHERE pushes >= 20 AND push_within_20ms > 3 * random_within_20ms
UNION ALL
SELECT 56, 'finding', 'PP head holds the stage-0 GPU',
  printf('%.2f pts of stage-0 wall (anchored gaps); ~%.2f-%.2f pts of stage %d', head_share_anchored_pts,
    coalesce(bind_pts_lo, 0), coalesce(bind_pts_hi, 0), bind_stage),
  'rule: anchored gaps >= 1.5 pts and the replay judged (quality ok): the stage-0 runner waits for the head''s next RPC '
    || 'while the head is busy (atom_head_share)'
FROM atom_head_share WHERE quality = 'ok' AND head_share_anchored_pts >= 1.5
UNION ALL
SELECT 57, 'finding', 'head GIL contention',
  printf('busy off-CPU %.1f%% of the main thread, another head thread on CPU %.0f%% of it (base %.0f%%)', 100 * o.of_main,
    100 * o.other_on_cpu, 100 * n.other_on_cpu),
  'rule: busy off-CPU >= 10% of the main thread''s samples and another head thread on CPU >= 30 points above the base rate'
FROM atom_head_gil o JOIN atom_head_gil n ON n.cls = 'busy, on-CPU'
WHERE o.cls = 'busy, off-CPU' AND o.of_main >= 0.10 AND o.other_on_cpu - n.other_on_cpu >= 0.3
UNION ALL
SELECT 58, 'finding', 'head block bookkeeping',
  printf('%.1f ms/pass, %.0f%% of the head main thread''s wall (%s)', ms_per_pass, 100 * of_wall, scope),
  'rule: block accounting (allocate, publish, free) >= 25% of the head main thread''s wall (atom_head_blocks)'
FROM atom_head_blocks WHERE kind = '(all)' AND caller = '(all)' AND of_wall >= 0.25
  AND scope = iif(EXISTS (SELECT 1 FROM atom_head_blocks WHERE scope = 'full window'), 'full window', 'profiling window')
) WHERE value IS NOT NULL;
