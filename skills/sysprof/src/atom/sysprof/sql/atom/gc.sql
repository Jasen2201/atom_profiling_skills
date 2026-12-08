-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom.gc: GC pauses per engine process from the engine's own GC metrics
-- (atom:gc_pause_seconds in the scrape, or the campaign's GC probe
-- snapshots), on the OS process when the importer matched it, else on
-- "<engine label> (GC metrics)". sysprof's own gc.gen<N> slices are spans:
-- atom_loop_split.gc and atom_thread_states.gc_share read those.

INCLUDE PERFETTO MODULE atom.base;

CREATE PERFETTO TABLE atom_gc_pause(
  process STRING, node STRING, role STRING, share DOUBLE,
  gen0_ms_per_s DOUBLE, gen1_ms_per_s DOUBLE, gen2_ms_per_s DOUBLE,
  gen0_per_s DOUBLE, gen1_per_s DOUBLE, gen2_per_s DOUBLE
) AS
SELECT process, node, role,
  max(iif(track = 'gc pause share', mean, NULL)) AS share,
  max(iif(track = 'gc pause ms/s gen0', mean, NULL)) AS gen0_ms_per_s,
  max(iif(track = 'gc pause ms/s gen1', mean, NULL)) AS gen1_ms_per_s,
  max(iif(track = 'gc pause ms/s gen2', mean, NULL)) AS gen2_ms_per_s,
  max(iif(track = 'gc collections/s gen0', mean, NULL)) AS gen0_per_s,
  max(iif(track = 'gc collections/s gen1', mean, NULL)) AS gen1_per_s,
  max(iif(track = 'gc collections/s gen2', mean, NULL)) AS gen2_per_s
FROM atom_proc_counter_mean WHERE track GLOB 'gc *'
GROUP BY process ORDER BY share DESC;
