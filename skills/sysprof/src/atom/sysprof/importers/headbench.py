# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A CPU head bench run (sysprof copy) -> one Perfetto trace.

Inputs under the run's output dir:
- ``result.json``: the bench result, with ``sysprof`` (head pid, window times).
- ``sysprof/spans/spans-*.bin``: the head's phase spans, GC and thread registry
  (``atom.sysprof.attach.spans`` drain format).
- ``sysprof/head.mojo`` (+ ``.idx``): austin stack samples of the head.
- ``sysprof/threads_cpu.csv``: per-thread CPU ticks of the head at 1 Hz.

Spans become nested slices on the thread that ran them, GC collections slices
named ``gc.gen<N>``, samples ``stack_sample`` packets on the same threads (a
sample inside that thread's GC gets a ``<GC>`` leaf, an off-CPU sample an
``<off-CPU>`` leaf), CPU ticks a ``cpu cores`` counter per thread. Tracepoint
notes (``atom.sysprof.tp``) become ``tp`` instants with flows, as export-run
writes them (``export.tpnotes``).
"""

from __future__ import annotations

import bisect
import csv
import glob
import itertools
import json
import os
from collections import defaultdict

from atom.sysprof import CONTRACT
from atom.sysprof.attach.spans import decode
from atom.sysprof.export.process import complete_lines
from atom.sysprof.export.tpnotes import TpNotes
from atom.sysprof.sampling.mojo import parse as parse_mojo
from atom.sysprof.trace.stack_samples import GC_FRAME, OFFCPU_FRAME, StackSampleStream
from atom.sysprof.trace.writer import TraceWriter, discard, node_pid

S = 1_000_000_000


def _short(path: str) -> str:
    for mark in ("/site-packages/", "/dist-packages/", "/w/", "/hb/"):
        if mark in path:
            return path.split(mark, 1)[1]
    return path


def import_head_bench(out_dir: str, trace_path: str) -> list[str]:
    try:
        return _import_head_bench(out_dir, trace_path)
    except BaseException:
        discard(trace_path)  # a failed import leaves no trace, under any name
        raise


def _import_head_bench(out_dir: str, trace_path: str) -> list[str]:
    notes: list[str] = []
    with open(os.path.join(out_dir, "result.json")) as f:
        res = json.load(f)
    sp = res["sysprof"]
    head_pid = int(sp["head_pid"])
    t0, t1 = float(sp["t_meas0"]), float(sp["t_meas1"])

    spans = None
    files = sorted(glob.glob(os.path.join(out_dir, "sysprof", "spans", "spans-*.bin")))
    if files:
        spans = decode(files[-1])  # never raises: what it could not read is stats["error"]
        notes.append(f"spans: {len(spans['slices'])} slices, {len(spans['gc'])} gc, stats {spans['stats']}")
        if spans["meta"].get("missing"):
            notes.append("span targets not found: " + ", ".join(m["label"] for m in spans["meta"]["missing"]))
        if spans.get("mono_to_epoch") is None:  # no clock anchor: its spans cannot be placed
            notes.append(f"spans: {files[-1]} has no readable clock anchor; spans not exported")
            spans = None
        else:
            mono_to_epoch = spans["mono_to_epoch"]
    threads: dict[int, str] = {}  # native tid -> name
    if spans:
        for nat, name in spans["threads"].values():
            threads[nat] = name

    cpu_rows: dict[int, list[tuple[float, int]]] = defaultdict(list)
    clk = 100
    p = os.path.join(out_dir, "sysprof", "threads_cpu.csv")
    if os.path.exists(p):
        f = complete_lines(p)  # a torn last row is dropped
        first = f.readline()
        if "clk_tck=" in first:
            clk = int(first.strip().split("=")[1])
        for r in csv.DictReader(f):
            try:
                tid = int(r["tid"])
                cpu_rows[tid].append((float(r["epoch"]), int(r["ticks"])))
            except (KeyError, TypeError, ValueError):
                continue
            threads.setdefault(tid, r["comm"])

    samples = []
    mojo = os.path.join(out_dir, "sysprof", "head.mojo")
    if os.path.exists(mojo):
        tmap = {str(head_pid): {name: tid for tid, name in threads.items()}}
        info: dict = {}
        _, samples, _ = parse_mojo(mojo, mojo + ".idx", threads_map=tmap, info=info)
        notes.append(f"austin: {len(samples)} samples" + (f" (stream cut: {info['cut']})" if info.get("cut") else ""))

    w = TraceWriter(trace_path)
    starts = [t0 * S]
    if spans and spans["slices"]:
        starts.append(min(s[2] for s in spans["slices"]) + mono_to_epoch)
    w.clock_identity(int(min(starts)))
    run = w.process(node_pid(511, 1), "run", ["role=run"], rank=0)
    lane = w.track(run, "run phases")
    w.instant(lane, int(t0 * S), "atom.contract", {"contract": CONTRACT, "source": "cpu head bench", "run": out_dir})
    w.slice(lane, int(t0 * S), int((t1 - t0) * S), "profiling window", {"what": "bench measurement window"})

    pid = node_pid(0, head_pid)
    proc = w.process(pid, "bench · PP head (EngineCore_PP0, production head code)", ["node=bench", "role=pp_head"], rank=1)
    ttrack: dict[int, int] = {}

    def thread_track(tid: int) -> int:
        u = ttrack.get(tid)
        if u is None:
            name = threads.get(tid, f"tid {tid}")
            u = ttrack[tid] = w.thread(proc, pid, node_pid(0, tid), name)
        return u

    # main thread first, then the rest by tid
    main_tid = next((t for t, n in threads.items() if n == "MainThread"), head_pid)
    thread_track(main_tid)
    for tid in sorted(threads):
        thread_track(tid)

    gc_iv: dict[int, list[tuple[int, int]]] = defaultdict(list)
    if spans:
        slot_tid = {slot: nat for slot, (nat, _n) in spans["threads"].items()}
        for slot, label, ts, dur, _depth, flags, cpu in sorted(spans["slices"], key=lambda s: (s[0], s[2], -s[3])):
            tid = slot_tid.get(slot)
            if tid is None:
                continue
            args: dict = {}
            if cpu is not None:
                args["cpu_ms"] = round(cpu / 1e6, 3)
                args["offcpu_ms"] = round((dur - cpu) / 1e6, 3)
            if flags:
                args["flags"] = flags
            w.slice(thread_track(tid), ts + mono_to_epoch, dur, str(label), args or None)
        for slot, name, ts, dur, collected in spans["gc"]:
            tid = slot_tid.get(slot)
            if tid is None:
                continue
            e0 = ts + mono_to_epoch
            w.slice(thread_track(tid), e0, dur, name, {"collected": collected})
            gc_iv[tid].append((e0, e0 + dur))
        for iv in gc_iv.values():
            iv.sort()
        if len(spans["notes"]):  # every note, as every slice: the bench trace keeps the whole file
            tpn = TpNotes()
            note = tpn.add(spans, files[-1], 0, f"bench pid {head_pid}", (0, (1 << 63) - 1), slot_tid, thread_track)
            if note:
                notes.append(note)
            notes.extend(tpn.write(w))

    for tid, rows in cpu_rows.items():
        tr = w.counter_track(thread_track(tid), "cpu cores", "cores")
        rows.sort()
        for (ta, ka), (tb, kb) in itertools.pairwise(rows):
            if tb > ta:
                w.counter(tr, int(tb * S), round((kb - ka) / clk / (tb - ta), 3))

    if samples:
        ss = StackSampleStream(w)
        n_gc = n_idle = n_drop = 0
        synthetic: dict[str, int] = {}
        for ts, _spid, tid, tname, frames, flags, weight in samples:
            if ts is None:
                n_drop += 1
                continue
            if tid is None:  # a thread the registry missed: keep it, under its Python name
                tid = synthetic.get(tname)
                if tid is None:
                    tid = synthetic[tname] = 4_100_000 + len(synthetic)
                    threads[tid] = f"{tname} (tid unknown)"
            fr = [(fn, _short(path)) for fn, path, _line in frames] or [("<stack not readable>", "")]
            leaf = None
            iv = gc_iv.get(tid)
            if iv:
                j = bisect.bisect_right(iv, (ts, 1 << 62)) - 1
                if j >= 0 and iv[j][0] <= ts < iv[j][1]:
                    leaf = GC_FRAME
                    n_gc += 1
            if leaf is None and "idle" in flags:
                leaf = OFFCPU_FRAME
                n_idle += 1
            ss.sample(ts, pid, node_pid(0, tid), fr, weight or 10_000_000, leaf)
            thread_track(tid)
        notes.append(f"samples written {ss.samples} (gc {n_gc}, off-CPU {n_idle}, dropped {n_drop})")
    w.close()
    notes.append(f"packets: {w.packets}")
    return notes
