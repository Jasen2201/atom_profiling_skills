# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Service-level profiling for ATOM: one Perfetto trace per run.

Humans open the trace in the Perfetto UI; agents query the same file with
trace processor SQL (the ``atom`` PerfettoSQL package under ``sql/``).
Importing this package must stay cheap: no torch, no ``atom.utils``.
"""

CONTRACT = "atom.sysprof.v0"
