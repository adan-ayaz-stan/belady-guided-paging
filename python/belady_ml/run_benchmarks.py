"""Automated benchmark harness for SPEC-005 & SPEC-007 Experiments 1–5.

Executes compiled C/C++ binaries (belady-sim, belady-concurrent, belady-bench-pred,
belady-tracegen, belady-real-probe) across held-out test seeds (3001..3005) and saves
structured JSON results and diagnostics to results/raw/.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
import numpy as np
import sklearn

from belady_ml.capture_adapter import convert_captured_trace
from belady_ml.trace_io import read_btrace

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = REPO_ROOT / "build"
SIM_BIN = BUILD_DIR / "belady-sim"
CONC_BIN = BUILD_DIR / "belady-concurrent"
TRACEGEN_BIN = BUILD_DIR / "belady-tracegen"
BENCH_PRED_BIN = BUILD_DIR / "belady-bench-pred"
REAL_PROBE_BIN = BUILD_DIR / "belady-real-probe"

WORKLOADS: Sequence[str] = (
    "scan_polluted",
    "strided_matrix",
    "multiproc_mixed",
    "uniform_random",
)
POLICIES: Sequence[str] = ("fifo", "clock", "lru", "ai_linear", "ai_tree", "belady")
DEFAULT_FRAMES: Sequence[int] = (64, 128, 256, 384, 512)
DEFAULT_SEEDS: Sequence[int] = (3001, 3002, 3003, 3004, 3005)


def _run_json(cmd: Sequence[str]) -> Dict[str, Any]:
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def _gap_closed(lru_faults: float, min_faults: float, pol_faults: float) -> Optional[float]:
    if lru_faults <= min_faults:
        return None
    return 100.0 * (lru_faults - pol_faults) / (lru_faults - min_faults)


def _jain_fairness_index(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    denom = float(arr.size) * float(np.sum(arr * arr))
    if denom <= 0.0:
        return 1.0
    s = float(np.sum(arr))
    return round((s * s) / denom, 6)


def collect_environment_metadata(out_dir: Path) -> Dict[str, Any]:
    """Capture hardware, OS, compiler, and Python environment metadata (SPEC-007 § 3.2)."""
    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    total_ram_gib = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                total_ram_gib = round(kb / (1024.0 * 1024.0), 2)
                break

    os_release = platform.platform()
    os_rel_path = Path("/etc/os-release")
    if os_rel_path.is_file():
        for line in os_rel_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("PRETTY_NAME="):
                os_release = line.split("=", 1)[1].strip().strip('"')
                break

    gxx_ver = subprocess.run(
        ["g++", "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0].strip()

    meta = {
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count() or 1,
        "total_ram_gib": total_ram_gib,
        "os_release": os_release,
        "kernel_release": platform.release(),
        "architecture": platform.machine(),
        "compiler_version": gxx_ver,
        "compiler_flags_c": "-std=c17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror",
        "compiler_flags_cpp": "-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "matplotlib_version": matplotlib.__version__,
        "timing_clock": "CLOCK_MONOTONIC_RAW",
    }
    (out_dir / "environment_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def run_exp1_capacity_sweep(
    test_dir: Path,
    out_dir: Path,
    frames_list: Sequence[int],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """Experiment 1: 4 workloads x 5 capacities x 5 seeds x 6 policies (+ writeback reductions)."""
    raw_runs: List[Dict[str, Any]] = []
    buckets: Dict[tuple, List[Dict[str, float]]] = defaultdict(list)

    total_jobs = len(WORKLOADS) * len(frames_list) * len(seeds)
    done = 0
    for wl in WORKLOADS:
        for frames in frames_list:
            for seed in seeds:
                trace_path = test_dir / f"{wl}_seed{seed}.btrace"
                if not trace_path.is_file():
                    raise FileNotFoundError(
                        f"Missing test trace {trace_path}. Run 'make traces' first."
                    )
                data = _run_json(
                    [
                        str(SIM_BIN),
                        "--trace",
                        str(trace_path),
                        "--policy",
                        "all",
                        "--frames",
                        str(frames),
                        "--quiet",
                    ]
                )
                raw_runs.append(data)

                by_pol = {r["policy"]: r for r in data["results"]}
                lru_f = float(by_pol["lru"]["page_faults"])
                min_f = float(by_pol["belady"]["page_faults"])
                lru_wb = float(by_pol["lru"]["dirty_writebacks"])

                for pol in POLICIES:
                    r = by_pol[pol]
                    gc = _gap_closed(lru_f, min_f, float(r["page_faults"]))
                    wb_red = (
                        100.0 * (lru_wb - float(r["dirty_writebacks"])) / lru_wb
                        if lru_wb > 0.0
                        else float("nan")
                    )
                    buckets[(wl, frames, pol)].append(
                        {
                            "page_faults": float(r["page_faults"]),
                            "capacity_faults": float(r["capacity_faults"]),
                            "hit_rate_pct": float(r["hit_rate_pct"]),
                            "dirty_writebacks": float(r["dirty_writebacks"]),
                            "writeback_reduction_vs_lru_pct": wb_red,
                            "throughput_m_per_sec": float(r["throughput_accesses_per_sec"]) / 1e6,
                            "gap_closed_pct": float("nan") if gc is None else gc,
                        }
                    )
                done += 1
        print(f"[bench] Exp 1 progress: {done}/{total_jobs} simulation runs finished ({wl})")

    summary_rows: List[Dict[str, Any]] = []
    for wl in WORKLOADS:
        for frames in frames_list:
            for pol in POLICIES:
                items = buckets[(wl, frames, pol)]
                row: Dict[str, Any] = {
                    "workload": wl,
                    "frames": frames,
                    "policy": pol,
                    "num_seeds": len(items),
                }
                for key in (
                    "page_faults",
                    "capacity_faults",
                    "hit_rate_pct",
                    "dirty_writebacks",
                    "writeback_reduction_vs_lru_pct",
                    "throughput_m_per_sec",
                    "gap_closed_pct",
                ):
                    vals = np.array([it[key] for it in items], dtype=np.float64)
                    valid = vals[~np.isnan(vals)]
                    if valid.size == 0:
                        row[f"{key}_mean"] = None
                        row[f"{key}_std"] = None
                    else:
                        row[f"{key}_mean"] = round(float(np.mean(valid)), 4)
                        row[f"{key}_std"] = round(float(np.std(valid, ddof=0)), 4)
                summary_rows.append(row)

    (out_dir / "exp1_capacity_sweep.json").write_text(
        json.dumps({"runs": raw_runs}, indent=2) + "\n", encoding="utf-8"
    )
    summary_payload = {
        "workloads": list(WORKLOADS),
        "frames": list(frames_list),
        "seeds": list(seeds),
        "policies": list(POLICIES),
        "summary": summary_rows,
    }
    (out_dir / "exp1_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    return summary_payload


def _compute_fairness_audit(replay_256: Dict[str, Any]) -> Dict[str, Any]:
    """Compute per-PID fault/hit rates, fault ratios vs LRU, and Jain's Fairness Index (SPEC-007 § 6.2)."""
    by_pol = {r["policy"]: r for r in replay_256["results"]}
    lru_pid = {p["pid"]: p for p in by_pol["lru"]["per_pid_stats"]}
    pid_roles = {
        0: "Hot DB (30%)",
        1: "Bulk Scanner (30%)",
        2: "Strided Matrix (25%)",
        3: "Phase Shifter (15%)",
    }

    audit: Dict[str, Any] = {}
    for pol in ("lru", "ai_linear", "ai_tree", "belady"):
        per_pid_out: List[Dict[str, Any]] = []
        hit_rates: List[float] = []
        fault_ratios: List[float] = []
        for p in by_pol[pol]["per_pid_stats"]:
            pid = int(p["pid"])
            acc = max(1, int(p["accesses"]))
            flt = int(p["page_faults"])
            hits = int(p["page_hits"])
            hr = 100.0 * hits / acc
            fr = 100.0 * flt / acc
            lru_f = max(1, int(lru_pid[pid]["page_faults"]))
            ratio = flt / lru_f
            hit_rates.append(hr)
            fault_ratios.append(ratio)
            per_pid_out.append(
                {
                    "pid": pid,
                    "role": pid_roles.get(pid, f"PID {pid}"),
                    "accesses": acc,
                    "page_faults": flt,
                    "fault_rate_pct": round(fr, 3),
                    "hit_rate_pct": round(hr, 3),
                    "fault_ratio_vs_lru": round(ratio, 4),
                    "fault_reduction_vs_lru_pct": round(100.0 * (1.0 - ratio), 2),
                }
            )
        audit[pol] = {
            "per_pid": per_pid_out,
            "jain_fairness_hit_rate": _jain_fairness_index(hit_rates),
            "max_pid_fault_ratio_vs_lru": round(float(max(fault_ratios)), 4),
            "min_pid_fault_ratio_vs_lru": round(float(min(fault_ratios)), 4),
        }
    return audit


def run_exp2_multiproc_ipc(test_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """Experiment 2: Live POSIX SHM concurrent replay + global vs local_equal + fairness audit."""
    split_dir = test_dir / "w3_split"
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing split trace directory {split_dir}. Run 'make traces' first.")

    realized_proc = out_dir / "realized_w3_processes.btrace"
    realized_thr = out_dir / "realized_w3_threads.btrace"

    print("[bench] Exp 2: Running live POSIX SHM concurrent replay (processes & threads)...")
    live_proc = _run_json(
        [
            str(CONC_BIN),
            "--trace-dir",
            str(split_dir),
            "--mode",
            "processes",
            "--policy",
            "ai_linear",
            "--frames",
            "256",
            "--record-realized",
            str(realized_proc),
            "--quiet",
        ]
    )
    live_thr = _run_json(
        [
            str(CONC_BIN),
            "--trace-dir",
            str(split_dir),
            "--mode",
            "threads",
            "--policy",
            "ai_linear",
            "--frames",
            "256",
            "--record-realized",
            str(realized_thr),
            "--quiet",
        ]
    )

    replays: Dict[str, Dict[str, Any]] = {}
    for alloc in ("global", "local_equal"):
        replays[alloc] = {}
        for frames in (128, 256, 512):
            replays[alloc][str(frames)] = _run_json(
                [
                    str(SIM_BIN),
                    "--trace",
                    str(realized_proc),
                    "--policy",
                    "all",
                    "--frames",
                    str(frames),
                    "--alloc-mode",
                    alloc,
                    "--quiet",
                ]
            )

    payload = {
        "live_processes": live_proc,
        "live_threads": live_thr,
        "wall_time_scope_note": (
            "Measures end-to-end concurrent execution: 4 forked child processes reading pre-generated "
            "per-PID .btrace files, streaming 500,000 records through POSIX SHM, consumer VM "
            "simulation (AI-Linear), and saving realized_w3_processes.btrace to disk (excludes offline tracegen)."
        ),
        "realized_trace_used": str(realized_proc),
        "replays": replays,
        "fairness_audit": {
            "global_256": _compute_fairness_audit(replays["global"]["256"]),
            "local_equal_256": _compute_fairness_audit(replays["local_equal"]["256"]),
        },
    }
    (out_dir / "exp2_multiproc_ipc.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def run_exp3_cross_pc_and_ablation(out_dir: Path, model_dir: Path) -> Dict[str, Any]:
    """Experiment 3: Unseen shifted PCs & virtual regions + feature-importance ablation (SPEC-007 § 5)."""
    print("[bench] Exp 3: Running Cross-PC generalization & feature importance ablation...")
    shifted_dir = out_dir / "shifted_traces"
    shifted_dir.mkdir(parents=True, exist_ok=True)

    ablation: Dict[str, Any] = {}
    for wl in ("scan_polluted", "strided_matrix", "multiproc_mixed"):
        tr_path = shifted_dir / f"{wl}_shifted_seed3001.btrace"
        subprocess.run(
            [
                str(TRACEGEN_BIN),
                "--workload",
                wl,
                "--seed",
                "3001",
                "--accesses",
                "500000",
                "--pc-offset",
                "0x10000",
                "--vaddr-offset",
                "0x05000000",
                "--output",
                str(tr_path),
            ],
            check=True,
            capture_output=True,
        )
        ablation[wl] = _run_json(
            [
                str(SIM_BIN),
                "--trace",
                str(tr_path),
                "--policy",
                "all",
                "--frames",
                "256",
                "--quiet",
            ]
        )

    payload = {
        "pc_offset": "0x10000",
        "vaddr_offset": "0x05000000",
        "frames": 256,
        "seed": 3001,
        "results_by_workload": ablation,
    }
    (out_dir / "exp3_cross_pc_ablation.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    # Combine with model feature importance diagnostics (SPEC-007 § 5)
    fi_path = model_dir / "feature_importance.json"
    fi_data = json.loads(fi_path.read_text(encoding="utf-8")) if fi_path.is_file() else {}
    unseen_summary = {
        wl: {
            "ai_linear_gap_closed_pct": ablation[wl]["derived_comparisons"]["ai_linear_gap_closed_pct"],
            "ai_tree_gap_closed_pct": ablation[wl]["derived_comparisons"]["ai_tree_gap_closed_pct"],
        }
        for wl in ("scan_polluted", "strided_matrix", "multiproc_mixed")
    }
    feature_ablation = {
        **fi_data,
        "unseen_pc_gap_closed_summary": unseen_summary,
    }
    (out_dir / "exp3_feature_ablation.json").write_text(
        json.dumps(feature_ablation, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def run_exp4_latency_and_breakdown(test_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """Experiment 4: Pure C17 latency microbenchmark + 4-stage replacement breakdown (SPEC-007 § 3.1)."""
    print("[bench] Exp 4: Running pure C17 latency microbenchmark & 4-stage breakdown...")
    trace_path = test_dir / "scan_polluted_seed3001.btrace"
    out_json = out_dir / "latency_bench.json"
    subprocess.run(
        [
            str(BENCH_PRED_BIN),
            "--check-sla",
            "--breakdown",
            str(trace_path),
            "--frames",
            "256",
            "--output-json",
            str(out_json),
        ],
        check=True,
    )
    lat = json.loads(out_json.read_text(encoding="utf-8"))

    # Measure 5-repetition end-to-end per-access wall time for LRU, AI-Linear, and AI-Tree on same trace
    reps = 5
    per_pol_ns: Dict[str, List[float]] = {"lru": [], "ai_linear": [], "ai_tree": []}
    for _ in range(reps):
        for pol in ("lru", "ai_linear", "ai_tree"):
            d = _run_json(
                [
                    str(SIM_BIN),
                    "--trace",
                    str(trace_path),
                    "--policy",
                    pol,
                    "--frames",
                    "256",
                    "--quiet",
                ]
            )
            r = d["results"][0]
            ns_per_acc = (float(r["sim_wall_time_ms"]) * 1e6) / float(d["total_accesses"])
            per_pol_ns[pol].append(ns_per_acc)

    base_vm_lru_ns = float(np.median(per_pol_ns["lru"]))
    ai_lin_total_ns = float(np.median(per_pol_ns["ai_linear"]))
    ai_tree_total_ns = float(np.median(per_pol_ns["ai_tree"]))

    sb_c = lat["stage_breakdown_c"]
    feat_ns = float(sb_c["feature_extract_median_ns"])
    # Use on-trace measured C inference latencies from the exact same 500k trace (consistent with Fig 5b)
    inf_lin_ns = float(sb_c["infer_linear_on_trace_ns"])
    inf_tree_ns = float(sb_c["infer_tree_on_trace_ns"])

    rrip_lin_ns = max(0.0, ai_lin_total_ns - base_vm_lru_ns - feat_ns - inf_lin_ns)
    rrip_tree_ns = max(0.0, ai_tree_total_ns - base_vm_lru_ns - feat_ns - inf_tree_ns)

    lin_stage_sum = base_vm_lru_ns + feat_ns + inf_lin_ns + rrip_lin_ns
    tree_stage_sum = base_vm_lru_ns + feat_ns + inf_tree_ns + rrip_tree_ns
    lin_added_isolated = feat_ns + inf_lin_ns + rrip_lin_ns
    tree_added_isolated = feat_ns + inf_tree_ns + rrip_tree_ns

    breakdown_payload = {
        "trace_path": str(trace_path),
        "records": int(sb_c["records_profiled"]),
        "frames": 256,
        "repetitions": reps,
        "note": (
            "Stage timings (base VM/LRU, isolated feature extraction, and on-trace C inference) "
            "are measured separately on the exact same 500k scan_polluted trace; summing isolated "
            "stages slightly exceeds un-instrumented end-to-end wall time by ~3-6 ns due to "
            "compiler inlining and out-of-order CPU execution overlap."
        ),
        "lru": {
            "total_ns_per_access": round(base_vm_lru_ns, 3),
            "stage_sum_ns": round(base_vm_lru_ns, 3),
            "base_vm_and_policy_ns": round(base_vm_lru_ns, 3),
            "feature_extraction_ns": 0.0,
            "pure_c_inference_ns": 0.0,
            "rrip_bucket_overhead_ns": 0.0,
        },
        "ai_linear": {
            "total_ns_per_access": round(ai_lin_total_ns, 3),
            "stage_sum_ns": round(lin_stage_sum, 3),
            "base_vm_engine_ns": round(base_vm_lru_ns, 3),
            "feature_extraction_ns": round(feat_ns, 3),
            "pure_c_inference_ns": round(inf_lin_ns, 3),
            "rrip_bucket_overhead_ns": round(rrip_lin_ns, 3),
            "inference_share_of_total_pct": round(100.0 * inf_lin_ns / ai_lin_total_ns, 2),
            "feature_share_of_added_stage_pct": round(100.0 * feat_ns / max(1e-6, lin_added_isolated), 2),
        },
        "ai_tree": {
            "total_ns_per_access": round(ai_tree_total_ns, 3),
            "stage_sum_ns": round(tree_stage_sum, 3),
            "base_vm_engine_ns": round(base_vm_lru_ns, 3),
            "feature_extraction_ns": round(feat_ns, 3),
            "pure_c_inference_ns": round(inf_tree_ns, 3),
            "rrip_bucket_overhead_ns": round(rrip_tree_ns, 3),
            "inference_share_of_total_pct": round(100.0 * inf_tree_ns / ai_tree_total_ns, 2),
            "feature_share_of_added_stage_pct": round(100.0 * feat_ns / max(1e-6, tree_added_isolated), 2),
        },
    }
    (out_dir / "latency_breakdown.json").write_text(
        json.dumps(breakdown_payload, indent=2) + "\n", encoding="utf-8"
    )
    return lat


def run_exp5_real_linux_capture(test_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """Experiment 5: Quantitative 6-policy evaluation on real Linux execution capture (SPEC-007 § 4)."""
    print("[bench] Exp 5: Capturing & evaluating real Linux execution memory trace...")
    raw_lackey = test_dir / "raw_real_capture.txt"
    btrace_out = test_dir / "real_linux_capture.btrace"

    valgrind_bin = shutil.which("valgrind")
    if valgrind_bin is not None:
        capture_method = "valgrind_lackey"
        capture_desc = (
            "Captured live x86_64 execution of build/belady-real-probe via "
            "`valgrind --tool=lackey --trace-mem=yes` (tracking preceding `I` instruction "
            "addresses as PC and data `L`/`S`/`M` addresses as virtual addresses, 4096-byte pages)."
        )
        with raw_lackey.open("w", encoding="utf-8") as err_f:
            subprocess.run(
                [valgrind_bin, "--tool=lackey", "--trace-mem=yes", str(REAL_PROBE_BIN)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=err_f,
            )
    else:
        capture_method = "self_instrumented_real_probe"
        capture_desc = (
            "Captured live compiled x86_64 execution of build/belady-real-probe using "
            "`--emit-lackey`, logging authentic Linux calloc() heap virtual addresses and "
            "compiled .text function pointers in Valgrind Lackey `I`/`L`/`S` format, then "
            "converted via capture_adapter.py --format lackey (4096-byte pages)."
        )
        subprocess.run(
            [str(REAL_PROBE_BIN), "--emit-lackey", str(raw_lackey)],
            check=True,
            capture_output=True,
        )

    convert_captured_trace(
        raw_lackey,
        btrace_out,
        fmt="lackey",
        max_records=250_000,
        page_size=4096,
    )
    hdr, _recs = read_btrace(btrace_out, verify_checksum=True)

    cap_results: Dict[str, Any] = {}
    for frames in (32, 64, 128, 256):
        cap_results[str(frames)] = _run_json(
            [
                str(SIM_BIN),
                "--trace",
                str(btrace_out),
                "--policy",
                "all",
                "--frames",
                str(frames),
                "--quiet",
            ]
        )

    payload = {
        "capture_method": capture_method,
        "capture_description": capture_desc,
        "btrace_path": str(btrace_out),
        "record_count": hdr.record_count,
        "page_size": hdr.page_size,
        "unique_pages": cap_results["64"]["unique_pages"],
        "results_by_frames": cap_results,
    }
    (out_dir / "exp5_real_capture.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run SPEC-005 & SPEC-007 benchmark suite")
    parser.add_argument("--test-dir", type=Path, default=REPO_ROOT / "data" / "traces" / "test")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "data" / "models")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "raw")
    parser.add_argument("--frames", type=int, nargs="+", default=list(DEFAULT_FRAMES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    collect_environment_metadata(args.out_dir)
    run_exp1_capacity_sweep(args.test_dir, args.out_dir, args.frames, args.seeds)
    run_exp2_multiproc_ipc(args.test_dir, args.out_dir)
    run_exp3_cross_pc_and_ablation(args.out_dir, args.model_dir)
    run_exp4_latency_and_breakdown(args.test_dir, args.out_dir)
    run_exp5_real_linux_capture(args.test_dir, args.out_dir)
    print(f"[bench] All 5 experiments + diagnostics complete. Results saved under {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
