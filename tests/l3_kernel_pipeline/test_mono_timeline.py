import gzip
import json
import os

from atom.mono.runtime.timeline import WARMUP_STEPS, LayerTimeline

import l3_mono_timeline

MTIME_NS = 1_700_000_000_000_000_000  # epoch ns the files are stamped with


def write_pt(tmp_path, rank):
    """One timeline file saved by ATOM's own LayerTimeline on CPU."""
    tl = LayerTimeline(str(tmp_path / "tl_k1"), 2, 4, rank, "cpu")
    tl.stamps[0, 0] = tl.stamps.new_tensor([900, 1000, 1100, 1200])
    tl.stamps[0, 2] = tl.stamps.new_tensor([1000, 1300, 1100, 1200])  # stamped 0,2,3,1
    tl.stamps[1, 3] = tl.stamps.new_tensor([1000, 1500, 0, 2500])  # point 2 unreached
    for _ in range(WARMUP_STEPS + 1):
        tl.step_done(4)
    [pt] = tmp_path.glob("*.pt")
    os.utime(pt, ns=(MTIME_NS, MTIME_NS))
    return pt


def test_mono_slices(tmp_path):
    trace = l3_mono_timeline.convert(write_pt(tmp_path, 0), ["start", "a", "b", "c"])
    slices = {(e["pid"], e["tid"], e["name"], e["ts"], e["dur"])
              for e in trace["traceEvents"] if e["ph"] == "X"}
    base = MTIME_NS / 1000  # the smallest stamp, 900, lands here
    assert slices == {
        (0, 0, "a", base + 0.0, 1.0),
        (0, 0, "b", base + 1.0, 1.0),
        (0, 0, "c", base + 2.0, 1.0),
        (0, 2, "b", base + 1.0, 1.0),
        (0, 2, "c", base + 2.0, 1.0),
        (0, 2, "a", base + 3.0, 1.0),
        (1, 3, "a", base + 1.0, 5.0),
        (1, 3, "c", base + 6.0, 10.0),
    }
    assert all(1e15 <= ts < 1e17 for _, _, _, ts, _ in slices)


def test_mono_cli(tmp_path, monkeypatch):
    pt = write_pt(tmp_path, 1)
    monkeypatch.chdir(tmp_path)
    assert l3_mono_timeline.main([str(pt)]) == 0
    with gzip.open(tmp_path / "artifacts" / f"l3_mono_{pt.stem}.json.gz", "rt") as fh:
        events = json.load(fh)["traceEvents"]
    names = {e["pid"]: e["args"]["name"] for e in events if e["ph"] == "M"}
    assert names == {0: "r1 L0", 1: "r1 L1"}
    assert sorted(e["name"] for e in events if e["ph"] == "X" and e["pid"] == 1) == ["p1", "p3"]
