-- SPDX-License-Identifier: MIT
-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
-- Copyright (c) 2026 ATOM Project Contributors
--
-- atom_overlay.patterns: name patterns a site's engine build adds to a module's rules (empty here).
-- A private overlay ($ATOM_SYSPROF_OVERLAY/atom_overlay/patterns.sql) replaces this package with rows
-- (module, kind, GLOB pattern); the modules read them as extra matches, e.g. ('storeload', 'slot wait',
-- '<a host wait helper>').

CREATE PERFETTO TABLE atom_overlay_pattern(module STRING, kind STRING, pattern STRING) AS
SELECT NULL AS module, NULL AS kind, NULL AS pattern WHERE 0;
