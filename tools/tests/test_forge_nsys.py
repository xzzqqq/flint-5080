import json
import sqlite3
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

from tools.common.output import RunResult
from tools.forge_cli import _nsys, commands
from tools.forge_cli.__main__ import build_parser


def fake_stats(cmd, **kwargs):
    base = Path(cmd[cmd.index("--output") + 1])
    base.with_name("stats_cuda_gpu_kern_sum.csv").write_text(
        "Time (%),Total Time (ns),Instances,Avg (ns),Min (ns),Max (ns),Name\n"
        "25,1000000,1,1000000,1000000,1000000,small\n"
        '75,3000000,2,1500000,1000000,2000000,"gemm<float, 2>"\n'
    )
    base.with_name("stats_cuda_api_sum.csv").write_text(
        "Time (%),Total Time (ns),Num Calls,Avg (ns),Name\n100,2000,2,1000,launch\n"
    )
    return CompletedProcess(cmd, 0)


@pytest.mark.parametrize(
    "wall,gap,ratio,overlap", [(None, None, None, False), (10, 6, 40, False), (2, 0, 200, True)]
)
def test_stats(wall, gap, ratio, overlap):
    with patch.object(_nsys.subprocess, "run", side_effect=fake_stats) as run:
        data = _nsys.analyze_report(Path("capture.nsys-rep"), wall, 1)
    run.assert_called_once()
    assert data["summary"] == dict(
        total_gpu_kernel_ms=4,
        kernel_instances=3,
        wall_ms=wall,
        cpu_launch_gap_ms=gap,
        gpu_active_ratio_pct=ratio,
        overlap_detected=overlap,
    )
    assert data["top_kernels"] == [
        dict(
            name="gemm<float, 2>",
            instances=2,
            total_ms=3,
            avg_ms=1.5,
            min_ms=1,
            max_ms=2,
            pct_gpu=75,
        )
    ]
    assert data["top_cuda_api"] == [
        dict(name="launch", calls=2, total_ms=0.002, avg_ms=0.001, pct_api=100)
    ]
    output = commands.human_format(RunResult("forge profile", True, {"nsys_summary": data}))
    assert "GPU kernels" in output and "CUDA API" in output


def test_compare_is_local(tmp_path):
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for path, totals in zip(paths, [{"k": 8, "removed": 1}, {"k": 2, "new": 4}], strict=True):
        profile = dict(
            top_kernels=[], kernel_totals_ms=totals, summary={"wall_ms": sum(totals.values())}
        )
        path.write_text(json.dumps({"data": {"nsys_summary": profile}}))
    args = build_parser().parse_args(["profile", "--compare", *map(str, paths)])
    result = RunResult("forge profile", True, {})
    with patch.object(commands, "Executor", side_effect=AssertionError):
        commands.execute(None, args, result)
    compare = result.data["nsys_compare"]
    rows = compare["kernel_diffs"]
    assert rows[0] == dict(name="k", a_ms=8, b_ms=2, delta_ms=-6, speedup=4)
    assert rows[1]["name"] == "new" and rows[2]["speedup"] is None
    assert compare["summary"]["wall_ms"]["delta"] == -3
    assert "B − A" in commands.human_format(result)
    paths[0].write_text("{}")
    with pytest.raises(ValueError, match="nsys data"):
        _nsys.compare_profiles(*paths)


@pytest.mark.parametrize("finish", ["FinishAccum", "FinishConv"])
def test_moe_attribution_includes_gaps_and_uses_measured_routes(tmp_path, finish):
    calls = [
        ("cutlass::Kernel2", 10, 12),
        ("cublasLt::splitKreduce", 13, 14),
        ("flint::Route(RouterParams)", 15, 20),
        ("flint::Accum(AccumParams)", 22, 24),
        ("flint::Norm()", 30, 35),
        ("flint::RouterDot()", 40, 45),
        ("flint::Route<true>(RouterParams)", 46, 49),
        (f"flint::{finish}()", 55, 57),
    ]

    def export(cmd, **kwargs):
        with sqlite3.connect(cmd[cmd.index("-o") + 1]) as db:
            db.executescript(
                "CREATE TABLE StringIds(id,value);"
                "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId,contextId,streamId,"
                "demangledName,start,end);"
            )
            for i, (name, start, end) in enumerate(calls):
                db.execute("INSERT INTO StringIds VALUES (?,?)", (i, name))
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,1,2,?,?,?)",
                    (i, start * 1000, end * 1000),
                )
        return CompletedProcess(cmd, 0)

    census = dict(
        visits=2, unique_even=3, unique_odd=2, logical_bytes=24000000, peak_bandwidth_gbs=960
    )
    with patch.object(_nsys.subprocess, "run", side_effect=export):
        result = _nsys.analyze_moe(tmp_path / "capture.nsys-rep", census)
        assert result["wall_ms"] == pytest.approx(0.031)
        assert result["sol_pct"] == pytest.approx(100 * 0.025 / 0.031)
        with pytest.raises(ValueError, match="2 MoE intervals for 3"):
            _nsys.analyze_moe(tmp_path / "capture.nsys-rep", dict(census, visits=3))
    with pytest.raises(ValueError, match="router projection"):
        _nsys._moe_windows(calls[2:])
    with pytest.raises(ValueError, match="weighted output"):
        _nsys._moe_windows(calls[:-1])


@pytest.mark.parametrize(
    "name",
    ["cutlass::Kernel", "nvjet_gemm", "cublasLt::gemm", "ampere_bf16_gemm", "sm90_xmma_gemm"],
)
def test_router_projection_names(name):
    kernels = [(name, 1, 3), ("model::Route<false>()", 5, 6), ("model::Accum()", 8, 9)]
    assert _nsys._moe_windows(kernels) == [(1, 9)]


@pytest.mark.parametrize("key", ["so_path", "so_a", "so_b", "so_ref", "so_cand"])
def test_dispatch_uses_active_packed_baseline(tmp_path, monkeypatch, key):
    from tools.forge_cli import host

    monkeypatch.chdir(tmp_path)
    host.STATE.mkdir()
    packed = ".forge/candidates/baseline-moe-k12k6.so"
    host.INFO.write_text(json.dumps({"baseline": packed}))
    with patch.object(host, "ipc", return_value={}) as ipc:
        host.dispatch("run", {key: ".forge/candidates/baseline.so", "other": "current"})
    ipc.assert_called_once_with({key: packed, "other": "current"})
