"""Automated verification of all 11 critique remediation items (SPEC-007 & SPEC-008)."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

from docx import Document
import pytest

from belady_ml.build_report import DEFAULT_TEMPLATE

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "results" / "raw"
MODEL_DIR = REPO_ROOT / "data" / "models"
FIG_DIR = REPO_ROOT / "results" / "figures"
REPORT_DOCX = REPO_ROOT / "output" / "OS_Project_241407_241447_241479.docx"


def test_spec007_diagnostic_artifacts_exist_and_valid() -> None:
    # 1. Classification report (CRIT-01)
    cls_p = MODEL_DIR / "classification_report.json"
    assert cls_p.is_file()
    cls = json.loads(cls_p.read_text(encoding="utf-8"))
    assert cls["majority_class_baseline"]["val_accuracy"] > 0.5
    for m in ("ai_linear_q16", "ai_tree"):
        cm = cls["models"][m]["confusion_matrix"]
        assert cm["tn"] > 0 and cm["tp"] > 0
        assert cls["models"][m]["per_class"]["cache_averse"]["f1"] >= 0.80
        assert cls["models"][m]["per_class"]["cache_friendly"]["f1"] >= 0.90
    assert cls["leakage_audit"]["uses_region_hint"] is False
    assert cls["leakage_audit"]["features_strictly_causal"] is True

    # 2. 4-Stage latency breakdown + environment metadata (CRIT-02)
    bd = json.loads((RAW_DIR / "latency_breakdown.json").read_text(encoding="utf-8"))
    assert bd["lru"]["total_ns_per_access"] > 0
    assert bd["ai_linear"]["feature_extraction_ns"] > bd["ai_linear"]["pure_c_inference_ns"]
    assert bd["ai_linear"]["pure_c_inference_ns"] < 50.0
    assert 0.0 < bd["ai_linear"]["feature_share_of_added_stage_pct"] <= 100.0
    assert 0.0 < bd["ai_tree"]["feature_share_of_added_stage_pct"] <= 100.0

    env = json.loads((RAW_DIR / "environment_meta.json").read_text(encoding="utf-8"))
    assert env["cpu_cores"] >= 1
    assert "g++" in env["compiler_version"] or "gcc" in env["compiler_version"].lower()

    # 3. Quantitative real Linux capture (CRIT-03)
    exp5 = json.loads((RAW_DIR / "exp5_real_capture.json").read_text(encoding="utf-8"))
    assert exp5["record_count"] >= 50_000
    assert exp5["unique_pages"] >= 100
    assert set(exp5["results_by_frames"].keys()) >= {"32", "64", "128", "256"}
    assert exp5["results_by_frames"]["256"]["derived_comparisons"]["ai_linear_gap_closed_pct"] > 20.0

    # 4. Feature importance & unseen-PC ablation (CRIT-04)
    ab = json.loads((RAW_DIR / "exp3_feature_ablation.json").read_text(encoding="utf-8"))
    assert ab["ai_linear_weight_groups"]["identity_hash_l1_share_pct"] > 50.0
    assert len(ab["ai_tree_gini_importance"]) == 7

    # 5. Dirty writebacks & multi-process fairness (CRIT-05)
    exp2 = json.loads((RAW_DIR / "exp2_multiproc_ipc.json").read_text(encoding="utf-8"))
    fa = exp2["fairness_audit"]["global_256"]
    assert fa["ai_linear"]["max_pid_fault_ratio_vs_lru"] <= 1.01
    assert fa["ai_linear"]["jain_fairness_hit_rate"] >= fa["lru"]["jain_fairness_hit_rate"]


@pytest.mark.skipif(
    not DEFAULT_TEMPLATE.is_file() or not REPORT_DOCX.is_file(),
    reason="Local Word report and cover template are gitignored on fresh clones",
)
def test_spec008_all_11_critique_items_in_docx_and_cover_intact() -> None:
    assert REPORT_DOCX.is_file()

    # All 6 figures generated and embedded (1 cover logo + 6 figures = 7 media items)
    for stem in (
        "fig0_architecture",
        "fig1_faults_capacity_sweep",
        "fig2_gap_closed_summary",
        "fig3_multiproc_ipc_breakdown",
        "fig4_latency_and_overhead",
        "fig5_overhead_and_ablation",
    ):
        assert (FIG_DIR / f"{stem}.png").stat().st_size > 10_000
        assert (FIG_DIR / f"{stem}.pdf").stat().st_size > 5_000

    with zipfile.ZipFile(REPORT_DOCX) as z:
        media = [n for n in z.namelist() if n.startswith("word/media/")]
    assert len(media) == 7

    doc = Document(str(REPORT_DOCX))
    # Page 1 cover table MUST still retain title and all member roll numbers
    cover_xml_text = " ".join(doc.tables[0]._tbl.itertext())
    for marker in ("Belady Guided Paging", "241407", "241447", "241479"):
        assert marker in cover_xml_text

    # Collect all text (paragraphs + tables including pseudocode boxes)
    all_text_parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables[1:]:
        all_text_parts.append(" ".join(tbl._tbl.itertext()))
    full_text = "\n".join(all_text_parts)

    # Required checklist markers (R-01 .. R-11)
    required_snippets = (
        "Abstract",
        "1.1 Project Objectives",
        "user-space",
        "not a Linux kernel modification",
        "conflict faults",
        "RRIP-Inspired",
        "Algorithm 1",
        "Algorithm 2",
        "Majority Baseline",
        "Confusion Matrix",
        "Cache-Averse",
        "5.2 Real Linux Capture Quantitative Results",
        "Dirty Page Writebacks",
        "6.1 Analysis of Model Behaviour and Performance Trade-offs",
        "6.2 Limitations and Future Work",
        "Jain's Fairness Index",
        "Appendix A",
        "producer batching",
        "flushes both 128- and 256-frame caches",
        "outweighed F = 512 by 2:1",
        "[1]",
        "[2]",
        "[3]",
        "[4]",
        "[5]",
        "[6]",
        "[7]",
    )
    for snippet in required_snippets:
        assert snippet in full_text, f"Missing required SPEC-008 snippet: {snippet!r}"

    # Negative assertions: no leftover placeholders or overstrong claims
    forbidden_snippets = (
        "Start writing here..",
        "[To be ",
        "no online algorithm can predict",
        "Capture method used:",
        "59–61%",
        "101.2%",
    )
    for bad in forbidden_snippets:
        assert bad not in full_text, f"Forbidden snippet found in report: {bad!r}"
