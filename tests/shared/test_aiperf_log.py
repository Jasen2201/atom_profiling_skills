# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import aiperf_log as L

V12 = "Phase profiling (profiling) complete | completed=67,300, cancelled=79, errors=0 | sessions: completed=1, cancelled=2"
V08 = "Phase warmup complete | completed=8, cancelled=2, errors=0 | elapsed=9.00s"


def test_both_line_formats_parse_and_others_do_not():
    assert L.parse("2026-12-09 02:33:33.571 - aiperf.cli_runner - INFO - Starting AIPerf System\n") == (
        "2026-12-09", 2 * 3600 + 33 * 60 + 33.571, "INFO", "Starting AIPerf System")
    assert L.parse("02:33:33.571 NOTICE   Phase warmup (warmup) started | target: 7,085 requests (runner.py:593)") == (
        None, 2 * 3600 + 33 * 60 + 33.571, "NOTICE", "Phase warmup (warmup) started | target: 7,085 requests")
    assert L.parse("Traceback (most recent call last):") is None


def test_phase_events_in_both_wordings():
    assert L.phase_event("Phase warmup (warmup) started | target: 6 requests") == ("warmup", "warmup", "started")
    assert L.phase_event("Phase profiling (profiling) sending complete | sent=3") == (
        "profiling", "profiling", "sending complete")
    assert L.phase_event(V08) == ("warmup", None, "complete")
    assert L.phase_event("Credit phase start: profiling") == ("profiling", None, "credit start")
    assert L.phase_event("Phase profiling progress | returned=3/4") is None
    assert L.phase_event("Phase profiling timed out, cancelling all credits. Stats: sent=1,300, cancelled=0") is None


def test_phase_done_strips_separators_and_matches_name_or_kind():
    text = f"x - {V08}\ny - Phase profiling timed out ... cancelled=0, in_flight=1,234\nz - {V12}\n"
    assert L.phase_done(text, "profiling") == [
        {"phase": "profiling", "kind": "profiling", "completed": 67300, "cancelled": 79, "errors": 0}]
    assert [d["phase"] for d in L.phase_done(text)] == ["warmup", "profiling"]
    named = "Phase run1 (profiling) complete | completed=1, cancelled=1,001"
    assert L.phase_done(named, "profiling") == [
        {"phase": "run1", "kind": "profiling", "completed": 1, "cancelled": 1001, "errors": None}]
    assert L.count("1,234") == 1234 and L.count(None) is None
