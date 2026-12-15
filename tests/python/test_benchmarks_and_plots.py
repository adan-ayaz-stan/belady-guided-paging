"""Verification tests for SPEC-005 benchmarks, SLAs, 4-way plots, and embedded report figures."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "results" / "raw"
FIG_DIR = REPO_ROOT / "results" / "figures"
REPORT_DOCX = REPO_ROOT / "output" / "OS_Project_241407_241447_241479.docx"


def test_latency_and_effectiveness_slas() -> None:
    lat_path = RAW_DIR / "latency_bench.json"
    exp1_path = RAW_DIR / "exp1_summary.json"
    assert lat_path.is_file(), "Run 'make bench' before running SPEC-005 SLA tests"
    assert exp1_path.is_file(), "Run 'make bench' before running SPEC-005 SLA tests"

    lat = json.loads(lat_path.read_text(encoding="utf-8"))
    assert lat["sla_passed"] is True
    for backend in ("ai_linear", "ai_tree"):
        b = lat["backends"][backend]
        assert b["p50_us"] <= 0.50
        assert b["p99_us"] <= 1.50
        assert b["footprint_bytes"] <= 16384

    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    lookup = {(r["workload"], r["frames"], r["policy"]): r for r in exp1["summary"]}

    # EFF-01..03: AI-Linear gap closed thresholds at F=256 (5-seed mean)
    assert lookup[("scan_polluted", 256, "ai_linear")]["gap_closed_pct_mean"] >= 40.0
    assert lookup[("strided_matrix", 256, "ai_linear")]["gap_closed_pct_mean"] >= 30.0
    assert lookup[("multiproc_mixed", 256, "ai_linear")]["gap_closed_pct_mean"] >= 30.0

    # EFF-04: Neutral control regime bounded within <= 3% of LRU
    lru_rand = lookup[("uniform_random", 256, "lru")]["page_faults_mean"]
    ai_rand = lookup[("uniform_random", 256, "ai_linear")]["page_faults_mean"]
    assert ai_rand <= 1.03 * lru_rand

    # PERF-03: Simulator throughput >= 1.0 M accesses/sec
    assert lookup[("scan_polluted", 256, "ai_linear")]["throughput_m_per_sec_mean"] >= 1.0


def test_four_publication_figures_and_embedded_in_docx() -> None:
    stems = (
        "fig1_faults_capacity_sweep",
        "fig2_gap_closed_summary",
        "fig3_multiproc_ipc_breakdown",
        "fig4_latency_and_overhead",
    )
    for stem in stems:
        assert (FIG_DIR / f"{stem}.png").stat().st_size > 10_000
        assert (FIG_DIR / f"{stem}.pdf").stat().st_size > 5_000

    if REPORT_DOCX.is_file():
        with zipfile.ZipFile(REPORT_DOCX) as z:
            media = [n for n in z.namelist() if n.startswith("word/media/")]
        # 1 cover logo + 6 embedded evaluation/architecture PNG figures = 7 images
        assert len(media) == 7
