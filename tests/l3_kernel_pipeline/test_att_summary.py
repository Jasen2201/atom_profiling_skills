import json
import sqlite3
from pathlib import Path

import pytest

import l3_att_summary

SCHEMA = Path("/opt/rocm/share/rocprofiler-sdk-rocpd")
UUID = "_00000000_0000_0000_0000_000000000000"
GUID = "00000000-0000-0000-0000-000000000000"
HEADER = '"CodeObj","Vaddr","Instruction","Hitcount","Latency","Stall","Idle","Source"\n'
NAME = "_moe_gemm_a16w4"
GRID, BLOCK = [1149, 1, 1], [512, 1, 1]
KA = ["--kernel", NAME, "--grid", "1149,1,1", "--block", "512,1,1"]


def make_db(path, gpu, dispatches, pmc=()):
    """A rocpd db from ROCm's own schema files: one process on `gpu`.

    `dispatches` are (dispatch_id, kernel_id, name, grid in workgroups,
    duration us), started in order; `pmc` is (dispatch_id, counter, value).
    Agents are numbered as on node-39: two CPUs, then GPUs 0-7.
    """
    con = sqlite3.connect(path)
    for f in ("rocpd_tables.sql", "rocpd_views.sql", "data_views.sql"):
        con.executescript((SCHEMA / f).read_text().replace("{{uuid}}", UUID).replace("{{guid}}", GUID))

    def put(table, **row):
        con.execute(f"INSERT INTO rocpd_{table}{UUID} ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                    tuple(row.values()))

    put("string", id=1, string="")
    put("info_node", id=1, hash=1, machine_id="node")
    put("info_process", id=1, nid=1, pid=100)
    put("info_thread", id=1, nid=1, pid=1, tid=100)
    put("info_queue", id=1, nid=1, pid=1)
    put("info_stream", id=1, nid=1, pid=1)
    put("info_code_object", id=1, nid=1, pid=1)
    for a in range(10):
        put("info_agent", id=a, nid=1, pid=1, type="CPU" if a < 2 else "GPU", absolute_index=a,
            logical_index=a, type_index=a if a < 2 else a - 2)
    for kernel_id, name in {(d[1], d[2]) for d in dispatches}:
        put("info_kernel_symbol", id=kernel_id, nid=1, pid=1, code_object_id=1, display_name=name)
    for i, (dispatch_id, kernel_id, _, grid, dur) in enumerate(dispatches):
        start = 10_000_000 * (i + 1)
        put("event", id=dispatch_id)
        put("kernel_dispatch", nid=1, pid=1, tid=1, agent_id=gpu + 2, kernel_id=kernel_id,
            dispatch_id=dispatch_id, queue_id=1, stream_id=1, start=start, end=start + int(dur * 1000),
            workgroup_size_x=BLOCK[0], workgroup_size_y=1, workgroup_size_z=1,
            grid_size_x=grid[0] * BLOCK[0], grid_size_y=grid[1], grid_size_z=grid[2],
            region_name_id=1, event_id=dispatch_id)
    for i, (dispatch_id, counter, value) in enumerate(pmc):
        put("info_pmc", id=i, nid=1, pid=1, agent_id=gpu + 2, name=counter, symbol=counter)
        put("pmc_event", event_id=dispatch_id, pmc_id=i, value=value)
    con.commit()
    con.close()


def stats_csv(path, rows):
    path.write_text(HEADER + f'94,6656,"; {NAME}",0,0,0,0,""\n' + "".join(
        f'94,{6660 + 4 * i},"{ins}",{hit},{lat},{stall},0,"moe.py:{i}"\n'
        for i, (ins, hit, lat, stall) in enumerate(rows)))


def other_rank(path):
    """A rank on GPU 5 whose agent absolute_index is 7; GPU 3's is 5."""
    make_db(path, 5, [(d, 1, NAME, GRID, 50.0) for d in range(1, 9)])


def test_count_is_position_within_kernel_id_on_rank0(tmp_path, capsys):
    other_rank(tmp_path / "run_2_results.db")
    # Warmup at the grid, a prefill at another grid, a second kernel_id of the same
    # name between, then the step's dispatch at the grid: 4th of kernel_id 7.
    make_db(tmp_path / "run_1_results.db", 3, [
        (10, 7, NAME, GRID, 100.0), (11, 7, NAME, [9, 1, 1], 5.0), (12, 8, NAME, GRID, 100.0),
        (13, 7, NAME, GRID, 100.0), (14, 8, NAME, [9, 1, 1], 5.0), (15, 7, NAME, GRID, 100.0),
        (16, 7, NAME, [9, 1, 1], 5.0)])
    l3_att_summary.main(["count", str(tmp_path), *KA, "--att-gpu-index", "3"])
    assert capsys.readouterr().out == "4\n"


def test_count_fails_without_a_matching_dispatch(tmp_path):
    make_db(tmp_path / "run_1_results.db", 3, [(10, 7, NAME, [9, 1, 1], 5.0)])
    with pytest.raises(SystemExit, match="no dispatch of"):
        l3_att_summary.main(["count", str(tmp_path), *KA, "--att-gpu-index", "3"])


def test_count_without_grid_takes_the_launch_with_most_time(tmp_path, capsys):
    other_rank(tmp_path / "run_2_results.db")  # 8 x 50 us at GRID on another GPU: not rank 0
    # Rank 0: GRID holds 3 x 100 us under kernel_id 7 and 8, [9,1,1] 12 x 20 us, so 0.56 of the time;
    # dispatch 12 is the 14th of kernel_id 7.
    small = [(d, 7, NAME, [9, 1, 1], 20.0) for d in range(20, 32)]
    make_db(tmp_path / "run_1_results.db", 3, [
        (10, 7, NAME, GRID, 100.0), *small[:6], (11, 8, NAME, GRID, 100.0), *small[6:],
        (12, 7, NAME, GRID, 100.0), (13, 9, "other", [9, 1, 1], 900.0)])
    con = sqlite3.connect(tmp_path / "run_1_results.db")
    con.execute(f"UPDATE rocpd_info_kernel_symbol{UUID} SET arch_vgpr_count = 128, accum_vgpr_count = 64,"
                " sgpr_count = 96 WHERE id = 7")
    con.execute(f"UPDATE rocpd_kernel_dispatch{UUID} SET group_segment_size = 4096 WHERE kernel_id = 7")
    con.commit()
    con.close()
    l3_att_summary.main(["count", str(tmp_path), "--kernel", NAME, "--att-gpu-index", "3"])
    got = json.loads(capsys.readouterr().out)
    assert got == {"kernel": NAME, "grid": GRID, "block": BLOCK, "time_share": 300 / 540, "dispatches": 3,
                   "vgpr_count": 128, "accum_vgpr_count": 64, "sgpr_count": 96, "lds_bytes": 4096,
                   "iteration": 14}


MARK = "_fill_deferred_decode_ids_kernel"  # ATOM's per-decode-forward kernel


def one_step_run(path):
    """Rank 0 of a decode-step run: warmup and prefill at [9,1,1], two read decodes, the deferred one."""
    decode = lambda d, us: [(d, 9, MARK, [1, 1, 1], 1.0), (d + 1, 7, NAME, GRID, us), (d + 2, 8, NAME, [5, 1, 1], 80.0)]
    make_db(path, 3, [(10, 7, NAME, [9, 1, 1], 500.0), (11, 7, NAME, [9, 1, 1], 500.0),
                      *decode(20, 100.0), *decode(23, 120.0), *decode(26, 900.0)])


def test_count_without_grid_reads_the_decodes_before_the_last(tmp_path, capsys):
    one_step_run(tmp_path / "run_1_results.db")
    l3_att_summary.main(["count", str(tmp_path), "--kernel", NAME, "--att-gpu-index", "3",
                         "--step-regime", "decode[bs=32 tok=32 d=32]"])
    got = json.loads(capsys.readouterr().out)
    # GRID holds 220 of the read decodes' 380 us; dispatch 24 is the 4th of kernel_id 7, the deferred 27 the 5th.
    assert (got["grid"], got["time_share"], got["dispatches"], got["iteration"]) == (GRID, 220 / 380, 2, 4)


def test_count_without_grid_reads_the_prefill_after_the_warmup(tmp_path, capsys):
    make_db(tmp_path / "run_1_results.db", 3, [
        (10, 7, NAME, [9, 1, 1], 900.0), (11, 8, NAME, [5, 1, 1], 10.0),  # warmup
        (12, 7, NAME, GRID, 100.0), (13, 8, NAME, [5, 1, 1], 10.0),  # prefill
        (20, 9, MARK, [1, 1, 1], 1.0), (14, 7, NAME, GRID, 50.0), (15, 8, NAME, [5, 1, 1], 10.0)])
    l3_att_summary.main(["count", str(tmp_path), "--kernel", NAME, "--att-gpu-index", "3",
                         "--step-regime", "prefill[bs=2 tok=6 ctx=[3, 3]]"])
    got = json.loads(capsys.readouterr().out)
    assert (got["grid"], got["time_share"], got["iteration"]) == (GRID, 100 / 110, 2)


def test_summary_consistency_reads_only_the_step(tmp_path):
    one_step_run(tmp_path / "run_1_results.db")
    stats_csv(tmp_path / "stats_ui_output_agent_14114_dispatch_24.csv", [("s_nop 0", 1, 4, 4)])
    c = summarise(tmp_path, "--per-call-us", "100", "--step-regime", "decode[bs=32 tok=32 d=32]")["consistency"]
    assert (c["untraced_dispatches"], c["untraced_median_us"]) == (1, 100.0)


def att_run(tmp_path, traced=13):
    other_rank(tmp_path / "run_2_results.db")
    make_db(tmp_path / "run_1_results.db", 3, [
        (10, 7, NAME, GRID, 100.0), (11, 7, NAME, GRID, 120.0), (12, 7, NAME, [9, 1, 1], 5.0),
        (13, 7, NAME, GRID, 99.0), (14, 7, NAME, GRID, 110.0)],
        pmc=[(13, "SQ_WAVES", 600.0), (13, "SQ_WAVES", 600.0), (13, "TCC_HIT_sum", 30.0),
             (13, "TCC_MISS_sum", 10.0), (13, "GRBM_GUI_ACTIVE", 1000.0), (13, "SQ_BUSY_CYCLES", 900.0),
             (13, "SQ_BUSY_CYCLES", 700.0), (13, "SQ_INSTS_VALU", 75.0), (13, "SQ_INSTS_MFMA", 25.0)])
    stats_csv(tmp_path / f"stats_ui_output_agent_14114_dispatch_{traced}.csv", [
        ("s_waitcnt vmcnt(4)", 48, 500, 480), ("v_mfma_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], 0", 48, 300, 20),
        ("buffer_load_dwordx4 v[0:3], v8, s[0:3], 0 offen", 48, 900, 100), ("s_barrier", 48, 400, 400)])
    return tmp_path


def summarise(tmp_path, *extra):
    out = tmp_path / "artifacts" / "l3_att_summary.json"
    l3_att_summary.main(["summary", str(tmp_path), *KA, "--att-gpu-index", "3", "--out", str(out), *extra])
    return json.loads(out.read_text())


def test_summary_in_band(tmp_path):
    s = summarise(att_run(tmp_path), "--per-call-us", "100", "--wall-s", "201")
    (att,) = s["att"]
    assert [r["instruction"] for r in att["top_stall"]][:2] == ["s_waitcnt vmcnt(4)", "s_barrier"]
    assert att["top_latency"][0]["instruction"].startswith("buffer_load_dwordx4")
    assert att["stall_share"] == {"waitcnt": 0.48, "barrier": 0.4, "vmem": 0.1, "mfma": 0.02}
    assert s["dispatch"] == {"db": "run_1_results.db", "dispatch_id": 13, "kernel_id": 7, "iteration": 4,
                             "stats_csv": "stats_ui_output_agent_14114_dispatch_13.csv", "duration_us": 99.0}
    assert s["counters"]["sums"]["SQ_WAVES"] == 1200.0
    assert s["counters"]["derived"] == {"l2_hit_rate": 0.75, "sq_busy_share": 0.8,
                                        "inst_mix": {"SQ_INSTS_VALU": 0.75, "SQ_INSTS_MFMA": 0.25}}
    c = s["consistency"]
    assert (c["untraced_dispatches"], c["untraced_median_us"], c["ratio"]) == (3, 110.0, 1.1)
    assert (c["in_band"], c["verdict"]) == (True, "confirmed")
    assert s["perturbation"] == {"traced_over_untraced_median": 0.9, "wall_s": 201.0}


@pytest.mark.parametrize("per_call, in_band", [("54", False), ("56", True), ("219", True), ("221", False)])
def test_summary_band_edges(tmp_path, per_call, in_band):
    c = summarise(att_run(tmp_path), "--per-call-us", per_call)["consistency"]
    assert c["in_band"] is in_band
    assert c["verdict"] == ("confirmed" if in_band else "unconfirmed")


def test_summary_without_l2_time_is_unconfirmed(tmp_path):
    c = summarise(att_run(tmp_path))["consistency"]
    assert (c["untraced_median_us"], c["l2_per_call_us"], c["in_band"], c["verdict"]) == (
        110.0, None, None, "unconfirmed")


def test_summary_fails_without_a_traced_matching_dispatch(tmp_path):
    with pytest.raises(SystemExit, match="no traced dispatch"):
        summarise(att_run(tmp_path, traced=12))


def test_summary_without_kernel_summarises_every_csv(tmp_path):
    att_run(tmp_path)
    stats_csv(tmp_path / "stats_ui_output_agent_14114_dispatch_99.csv", [("s_nop 0", 1, 4, 4)])
    out = tmp_path / "plain.json"
    l3_att_summary.main(["summary", str(tmp_path), "--out", str(out)])
    s = json.loads(out.read_text())
    assert set(s) == {"rocprof_dir", "att"}
    assert [a["stall_share"] for a in s["att"]][1] == {"salu": 1.0}
