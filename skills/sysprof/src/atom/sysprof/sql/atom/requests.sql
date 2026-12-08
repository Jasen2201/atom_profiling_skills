-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.requests: client-side request records (slices named 'request').

CREATE PERFETTO TABLE atom_request(
  id LONG, ts LONG, dur LONG, ttft_ms DOUBLE, isl LONG, osl LONG, cached_tokens LONG,
  x_request_id STRING, conversation STRING
) AS
SELECT id, ts, dur,
  EXTRACT_ARG(arg_set_id, 'debug.ttft_ms') AS ttft_ms,
  EXTRACT_ARG(arg_set_id, 'debug.isl') AS isl,
  EXTRACT_ARG(arg_set_id, 'debug.osl') AS osl,
  EXTRACT_ARG(arg_set_id, 'debug.cached_tokens') AS cached_tokens,
  EXTRACT_ARG(arg_set_id, 'debug.x_request_id') AS x_request_id,
  EXTRACT_ARG(arg_set_id, 'debug.conversation') AS conversation
FROM slice WHERE name = 'request';

-- Nearest-rank percentile of TTFT in seconds.
CREATE PERFETTO FUNCTION atom_ttft_pct(p DOUBLE) RETURNS DOUBLE AS
SELECT ttft_ms / 1000.0 FROM atom_request ORDER BY ttft_ms
LIMIT 1 OFFSET (SELECT max(CAST(ceil($p * count(*)) AS INT) - 1, 0) FROM atom_request);

CREATE PERFETTO TABLE atom_request_summary(
  requests LONG, span_s DOUBLE, req_per_s DOUBLE, ttft_p50_s DOUBLE, ttft_p90_s DOUBLE,
  isl_mean DOUBLE, osl_mean DOUBLE
) AS
SELECT count(*) AS requests,
  (max(ts + dur) - min(ts)) / 1e9 AS span_s,
  count(*) / ((max(ts + dur) - min(ts)) / 1e9) AS req_per_s,
  atom_ttft_pct(0.5) AS ttft_p50_s,
  atom_ttft_pct(0.9) AS ttft_p90_s,
  avg(isl) AS isl_mean, avg(osl) AS osl_mean
FROM atom_request;
