import json
import sys

import pytest

# A stand-in for `ssh [options] host command...`: drops the options and the
# host and runs the command locally. The clock-offset stamp loop's output gets
# the skew in ns (argv[1]) added to each stamp; any other command's stdio
# passes through unchanged, so rsync's protocol runs over it. Each stamp is
# taken inside its round trip, whose length grows with host load, so a test
# bounds the measured offset's error by `uncertainty_us` (half that trip), not
# by a fixed tolerance.
FAKE_SSH = """\
import os, subprocess, sys
skew, args = int(sys.argv[1]), sys.argv[2:]
while args[0].startswith("-"):
    args = args[2:] if args[0] in ("-o", "-l", "-p") else args[1:]
command = " ".join(args[1:])
if "time.time()" not in command:
    os.execvp("sh", ["sh", "-c", command])
loop = subprocess.Popen(["sh", "-c", command], stdout=subprocess.PIPE)
for line in loop.stdout:
    sys.stdout.write(f"{int(line) + skew}\\n")
    sys.stdout.flush()
"""


@pytest.fixture
def fake_ssh(monkeypatch, tmp_path_factory):
    """Call with a skew in ns to point `atomprof.SSH` at the local fake."""
    script = tmp_path_factory.mktemp("fake_ssh") / "ssh.py"
    script.write_text(FAKE_SSH)

    def use(skew_ns=0):
        monkeypatch.setattr("atomprof.SSH", [sys.executable, str(script), str(skew_ns)])

    return use


T0 = 1_796_208_449.5  # report-data start, Unix seconds
BASELINE = 20.903859027413233


def _overview_blocks():
    viewer = [{"path": "artifacts/l1_timeline.json.gz", "open_with": "Perfetto UI (https://ui.perfetto.dev)"}]
    l1 = {"layer": "l1", "inputs": ["inputs/report-data.json"],
          "e2e": {"ttft_split_ms": {"routing": None, "prefill_queue": 10.9, "prefill_forward": 62.9,
                                    "kv_transfer_wait": None, "first_decode": None},
                  "itl_vs_batch": [{"batch_size": b, "steps": 1, "itl_mean_ms": 7.0 + b / 2,
                                    "itl_p90_ms": 8.0 + b / 2} for b in (1, 8, 32)],
                  "throughput": {"requests": 675, "requests_per_s": 4.39},
                  "failures": {"kv_transfer": None, "cancelled": 0, "empty_replies": 0},
                  "per_instance": [{"role": "standalone", "instance": "i0",
                                    "means_ms": {"decode_itl": 22.8}}]},
          "anomalies": [{"start_us": (T0 + 10) * 1e6, "end_us": (T0 + 20) * 1e6, "role": "standalone",
                         "instance": "i0", "series": "decode_itl.p90", "regime": {}}],
          "forward_verdict": {"verdict": "inside", "itl_forward_share": 0.92,
                              "ttft_forward_share": 0.52, "ttft_queue_share": 0.09},
          "clock_offsets": [{"host": "node-39", "offset_us": 0.0, "uncertainty_us": 0.0,
                             "method": "local"}],
          "intrusions": [], "timeline": viewer[0]["path"],
          "l2_handoff": {"role": "standalone", "instance": "i0", "suggested_window_s": 4,
                         "step_regime": {"kind": "decode"}, "baseline_forward_ms": BASELINE},
          "viewers": viewer}
    l2 = {"layer": "l2",
          "capture": {"instance": "i0", "host": "node-39", "window": {"seconds": 4.0},
                      "inflation": 1.17, "l1_baseline_forward_ms": BASELINE},
          "rank_steps": [{"rank": f"rank_{r}", "steps": ["decode[bs=32]"] * 2, "step_ms": [19.0, 21.0],
                          "compute_ms": [18.0, 19.0], "collective_ms": [1.0, 1.5],
                          "wait_ms": [0.0, 0.5], "mean_step_ms": 20.0003, "straggler": False,
                          "dummy_share": 0.0}
                         for r in (0, 1)],
          "breakdown": {"rank": "rank_0", "categories": {"moe": 75.0, "gemm": 25.0},
                        "top_kernels": [{"name": "_moe_gemm_a16w4", "time_share": 0.72}],
                        "launch_gap_share": 0.0009},
          "kernel_verdict": "few kernels",
          "l3_handoff": {"kernel": "_moe_gemm_a16w4", "tp": 4, "shapes": {"M": 128}},
          "intrusions": [{"kind": "window", "start_us": (T0 + 200) * 1e6, "end_us": (T0 + 205) * 1e6,
                          "what": "torch profiler window of 4 s on i0"}],
          "viewers": [{"path": "inputs/i0/rank_0/a_ts_1.pt.trace.json.gz", "open_with": "Perfetto UI"}]}
    l3 = {"layer": "l3",
          "run": {"venue": "in_situ", "arch": "gfx942", "consistency": {"ratio": 0.86, "in_band": True},
                  "perturbation": {"traced_over_untraced_median": 1.17}},
          "pipeline": {"att": {"stall_share": {"valu": 0.41, "waitcnt": 0.29},
                               "hotspots": [{"instruction": "s_waitcnt vmcnt(4)", "stall": 207592}]},
                       "counters": {"sums": {"SQ_WAVES": 6144.0}},
                       "roofline": {"intensity": 3.75, "side": "memory"}},
          "verdict": {"class": "latency/occupancy", "evidence": ["sq_busy_share 0.29"]},
          "directions": [{"text": "cut VGPR use below 128", "confidence": "low"}],
          "intrusions": [], "viewers": [{"path": "artifacts/l3_att_summary.json",
                                         "open_with": "a text editor"}]}
    return l1, l2, l3


def _write_findings(run, block, prose="Prose <script>alert(1)</script> & more.\n"):
    run.mkdir(parents=True, exist_ok=True)
    (run / "findings.md").write_text(
        f"# {block['layer']} findings\n\n{prose}\n```json\n{json.dumps(block, indent=1)}\n```\n")


def _report():
    ts = [T0 + 5 * i for i in range(13)]

    def series(scale):
        return {"mean": [[t, scale * (1 + i % 3)] for i, t in enumerate(ts)]}

    return {"meta": {"model": "/data/gpt-oss-120b", "start": T0, "end": T0 + 60, "step": 5,
                     "instances": [{"role": "standalone", "instance": "i0"}]},
            "panels": [{"id": "decode_itl", "unit": "ms", "role": "standalone",
                        "instances": {"i0": {"series": series(20.0)}}},
                       {"id": "decode_batch_size", "unit": "requests", "role": "standalone",
                        "instances": {"i0": {"series": series(10.0)}}},
                       {"id": "standalone_gpu_forward", "unit": "ms", "role": "standalone",
                        "instances": {"i0": {"series": series(19.0)}, "i1": {"series": series(18.0)}}},
                       {"id": "api_ttft", "unit": "ms", "role": "standalone",
                        "series": series(120.0)}]}


@pytest.fixture
def overview_runs(tmp_path):
    """Synthetic runs for the overview, layer to run dirs: an L1 with report-data and an
    anomaly; two L2 windows, the first handed the L1 baseline, the second none; an L3
    whose `inputs/l2_findings.md` copies the first L2's findings."""
    l1, l2, l3 = _overview_blocks()
    root = tmp_path / "atomprof_runs"
    runs = {"l1": [root / "l1-a"], "l2": [root / "l2-a", root / "l2-b"], "l3": [root / "l3-a"]}
    _write_findings(runs["l1"][0], l1)
    (runs["l1"][0] / "inputs").mkdir()
    (runs["l1"][0] / "inputs" / "report-data.json").write_text(json.dumps(_report()))
    _write_findings(runs["l2"][0], l2)
    l2["capture"].update(instance="i1", l1_baseline_forward_ms=None)
    _write_findings(runs["l2"][1], l2)
    _write_findings(runs["l3"][0], l3)
    (runs["l3"][0] / "inputs").mkdir()
    (runs["l3"][0] / "inputs" / "l2_findings.md").write_bytes(
        (runs["l2"][0] / "findings.md").read_bytes())
    return runs
