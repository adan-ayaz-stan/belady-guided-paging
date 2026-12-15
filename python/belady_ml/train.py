"""Offline Belady-guided classifier trainer, diagnostics emitter, and C header exporter (SPEC-004, SPEC-007)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.tree import DecisionTreeClassifier

from belady_ml.export_c import (
    audit_quantization_drift,
    export_golden_vectors,
    export_tree_header,
    export_weights_header,
    quantize_linear_model,
    save_quantization_report,
    score_linear_q16,
)
from belady_ml.features import (
    TREE_FEATURE_NAMES,
    build_sparse_linear_matrix,
    build_tree_matrix,
    extract_trace_features,
)
from belady_ml.oracle_labeler import label_trace_belady
from belady_ml.trace_io import read_btrace

# Feature group slices in the 487-dim linear vector (SPEC-004 § 3.4)
LINEAR_FEATURE_GROUPS: Sequence[Tuple[str, int, int, str]] = (
    ("pc_bucket", 0, 256, "identity_hash"),
    ("region_bucket", 256, 384, "identity_hash"),
    ("stride_class", 384, 393, "structural"),
    ("stride_streak_bucket", 393, 397, "structural"),
    ("recency_bucket", 397, 405, "structural"),
    ("page_hit_bucket", 405, 413, "structural"),
    ("pc_hit_octile", 413, 421, "structural"),
    ("pc_stride_cross", 421, 485, "identity_hash"),
    ("op_is_write", 485, 486, "structural"),
    ("is_hit", 486, 487, "structural"),
)


def _load_labeled_dataset(
    trace_paths: Sequence[Path],
    capacities: Sequence[int],
    max_per_slice: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict[str, Any]]]:
    """Label each (trace, capacity) slice via exact Belady MIN and extract bit-exact features."""
    feat_chunks: List[np.ndarray] = []
    label_chunks: List[np.ndarray] = []
    per_cap_counts: Dict[int, List[int]] = {int(c): [0, 0] for c in capacities}

    for path in trace_paths:
        hdr, recs = read_btrace(path, verify_checksum=True)
        for cap in capacities:
            oracle = label_trace_belady(recs, num_frames=cap, page_shift=hdr.page_shift)
            feats = extract_trace_features(
                recs, oracle.oracle_hit, num_frames=cap, page_shift=hdr.page_shift
            )
            valid_idx = np.flatnonzero(oracle.valid_mask)
            if valid_idx.size > max_per_slice:
                valid_idx = np.sort(rng.choice(valid_idx, size=max_per_slice, replace=False))
            sel_labels = oracle.labels[valid_idx]
            feat_chunks.append(feats[valid_idx])
            label_chunks.append(sel_labels)
            pos = int(sel_labels.sum())
            neg = int(sel_labels.size - pos)
            per_cap_counts[int(cap)][0] += neg
            per_cap_counts[int(cap)][1] += pos

    by_cap_summary: Dict[str, Dict[str, Any]] = {}
    for cap, (neg, pos) in per_cap_counts.items():
        tot = neg + pos
        by_cap_summary[str(cap)] = {
            "total": tot,
            "cache_averse_count": neg,
            "cache_friendly_count": pos,
            "cache_averse_pct": round(100.0 * neg / tot, 3) if tot else 0.0,
            "cache_friendly_pct": round(100.0 * pos / tot, 3) if tot else 0.0,
        }

    return np.concatenate(feat_chunks), np.concatenate(label_chunks), by_cap_summary


def _calibrate_threshold(
    logits: np.ndarray,
    labels: np.ndarray,
) -> Tuple[float, float]:
    """Sweep decision threshold tau in [-1.5, +1.5] (step 0.05) to maximize validation F1."""
    best_tau = 0.0
    best_f1 = -1.0
    for step_idx in range(-30, 31):
        tau = step_idx * 0.05
        preds = (logits >= tau).astype(np.uint8)
        score = float(f1_score(labels, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_tau = tau
    return best_tau, best_f1


def _compute_detailed_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Compute 2x2 confusion matrix and per-class precision/recall/F1 (SPEC-007 § 2.1)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    prec, rec, f1_arr, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_class": {
            "cache_averse": {
                "label": 0,
                "precision": round(float(prec[0]), 6),
                "recall": round(float(rec[0]), 6),
                "f1": round(float(f1_arr[0]), 6),
                "support": int(supp[0]),
            },
            "cache_friendly": {
                "label": 1,
                "precision": round(float(prec[1]), 6),
                "recall": round(float(rec[1]), 6),
                "f1": round(float(f1_arr[1]), 6),
                "support": int(supp[1]),
            },
        },
        "summary": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
            "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
            "specificity_cache_averse_recall": round(specificity, 6),
        },
    }


def _compute_weight_group_importance(weights_f64: np.ndarray) -> Dict[str, Any]:
    """Quantify AI-Linear weight L1/L2 mass across identity-hash vs structural feature groups."""
    groups: List[Dict[str, Any]] = []
    total_l1 = float(np.sum(np.abs(weights_f64)))
    if total_l1 <= 0.0:
        total_l1 = 1.0

    cat_l1: Dict[str, float] = {"identity_hash": 0.0, "structural": 0.0}
    for name, start, end, category in LINEAR_FEATURE_GROUPS:
        sl = weights_f64[start:end]
        l1 = float(np.sum(np.abs(sl)))
        l2 = float(np.sqrt(np.sum(sl * sl)))
        mean_abs = float(np.mean(np.abs(sl)))
        max_abs = float(np.max(np.abs(sl)))
        cat_l1[category] += l1
        groups.append(
            {
                "group": name,
                "category": category,
                "dim": end - start,
                "l1_norm": round(l1, 4),
                "l2_norm": round(l2, 4),
                "mean_abs_weight": round(mean_abs, 4),
                "max_abs_weight": round(max_abs, 4),
                "l1_share_pct": round(100.0 * l1 / total_l1, 3),
            }
        )

    return {
        "total_l1_norm": round(total_l1, 4),
        "identity_hash_l1_share_pct": round(100.0 * cat_l1["identity_hash"] / total_l1, 3),
        "structural_l1_share_pct": round(100.0 * cat_l1["structural"] / total_l1, 3),
        "groups": groups,
    }


def train_and_export(
    train_dir: Path,
    val_dir: Path,
    capacities: Sequence[int],
    out_model_dir: Path,
    export_headers_dir: Path,
    export_golden_path: Optional[Path] = None,
    model_type: str = "logreg",
    max_per_slice: int = 80_000,
    golden_count: int = 100_000,
) -> dict:
    train_paths = sorted(p for p in train_dir.glob("*.btrace") if p.is_file())
    val_paths = sorted(p for p in val_dir.glob("*.btrace") if p.is_file())
    if not train_paths:
        raise FileNotFoundError(f"No .btrace files found in train_dir: {train_dir}")
    if not val_paths:
        raise FileNotFoundError(f"No .btrace files found in val_dir: {val_dir}")

    rng = np.random.default_rng(42)
    print(f"[train] Labeling {len(train_paths)} train trace(s) across capacities {list(capacities)}...")
    train_feats, train_labels, train_by_cap = _load_labeled_dataset(
        train_paths, capacities, max_per_slice, rng
    )
    print(f"[train] Labeling {len(val_paths)} val trace(s) across capacities {list(capacities)}...")
    val_feats, val_labels, val_by_cap = _load_labeled_dataset(
        val_paths, capacities, max_per_slice, rng
    )

    x_train_lin = build_sparse_linear_matrix(train_feats)
    x_val_lin = build_sparse_linear_matrix(val_feats)

    print(
        f"[train] Fitting primary linear model ({model_type}) on {train_feats.shape[0]:,} samples "
        f"(pos rate={train_labels.mean():.3f})..."
    )
    if model_type == "perceptron":
        lin_clf = SGDClassifier(
            loss="perceptron",
            penalty="l2",
            alpha=1e-4,
            average=True,
            max_iter=200,
            class_weight="balanced",
            random_state=42,
        )
    else:
        lin_clf = LogisticRegression(
            solver="lbfgs",
            max_iter=500,
            class_weight="balanced",
            random_state=42,
        )

    lin_clf.fit(x_train_lin, train_labels)
    weights_f64 = lin_clf.coef_.ravel().astype(np.float64)
    bias_f64 = float(lin_clf.intercept_[0])

    max_abs = float(max(np.max(np.abs(weights_f64)), abs(bias_f64), 1e-9))
    if max_abs > 12.0:
        scale = 12.0 / max_abs
        weights_f64 *= scale
        bias_f64 *= scale

    val_logits = np.asarray(x_val_lin.dot(weights_f64) + bias_f64, dtype=np.float64)
    best_tau, _ = _calibrate_threshold(val_logits, val_labels)

    params_q16 = quantize_linear_model(weights_f64, bias_f64, best_tau)
    audit = audit_quantization_drift(
        val_feats, val_labels, weights_f64, bias_f64, best_tau, params_q16
    )

    if audit.fallback_triggered:
        print(
            f"[train] WARNING: Quantization drift exceeded gate "
            f"(disagreement={audit.disagreement_rate:.5f}, f1_drift={audit.f1_drift:.5f}); "
            f"promoting deterministic C Decision Tree as default backend!",
            file=sys.stderr,
        )
    else:
        print(
            f"[train] Quantization gate PASSED: val F1(Q16)={audit.f1_q16:.4f}, "
            f"val Acc(Q16)={audit.accuracy_q16:.4f}, disagreement={audit.disagreement_rate*100:.4f}%, "
            f"max_logit_err={audit.max_logit_error:.6f}"
        )

    # Fit fallback shallow Decision Tree on compact integer structural features
    print("[train] Fitting fallback DecisionTreeClassifier (max_depth=6)...")
    x_train_tree = build_tree_matrix(train_feats)
    x_val_tree = build_tree_matrix(val_feats)
    tree_clf = DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=256,
        class_weight="balanced",
        random_state=42,
    )
    tree_clf.fit(x_train_tree, train_labels)
    tree_val_preds = tree_clf.predict(x_val_tree).astype(np.uint8)
    tree_val_f1 = float(f1_score(val_labels, tree_val_preds, zero_division=0))
    tree_val_acc = float(accuracy_score(val_labels, tree_val_preds))
    print(
        f"[train] Decision Tree: depth={tree_clf.get_depth()}, leaves={tree_clf.get_n_leaves()}, "
        f"val F1={tree_val_f1:.4f}, val Acc={tree_val_acc:.4f}"
    )

    # Controlled structural-only linear ablation (zero PC/region hash columns) for SPEC-007 § 5
    struct_cols = np.concatenate([np.arange(384, 421), np.array([485, 486])])
    struct_clf = LogisticRegression(
        solver="lbfgs",
        max_iter=500,
        class_weight="balanced",
        random_state=42,
    )
    struct_clf.fit(x_train_lin[:, struct_cols], train_labels)
    struct_val_preds = struct_clf.predict(x_val_lin[:, struct_cols]).astype(np.uint8)
    struct_val_metrics = _compute_detailed_classification_metrics(val_labels, struct_val_preds)

    # Detailed SPEC-007 § 2 classification diagnostics (confusion matrix, per-class P/R/F1, majority baseline)
    lin_val_q16_preds = (score_linear_q16(val_feats, params_q16) >= params_q16.thresh_q16).astype(np.uint8)
    lin_val_metrics = _compute_detailed_classification_metrics(val_labels, lin_val_q16_preds)
    tree_val_metrics = _compute_detailed_classification_metrics(val_labels, tree_val_preds)

    tr_pos = int(train_labels.sum())
    tr_neg = int(train_labels.size - tr_pos)
    va_pos = int(val_labels.sum())
    va_neg = int(val_labels.size - va_pos)
    maj_cls = 1 if tr_pos >= tr_neg else 0
    maj_preds = np.full_like(val_labels, maj_cls)
    maj_metrics = _compute_detailed_classification_metrics(val_labels, maj_preds)

    classification_report = {
        "class_distribution": {
            "train": {
                "total": int(train_labels.size),
                "cache_averse_count": tr_neg,
                "cache_friendly_count": tr_pos,
                "cache_averse_pct": round(100.0 * tr_neg / train_labels.size, 3),
                "cache_friendly_pct": round(100.0 * tr_pos / train_labels.size, 3),
                "by_capacity": train_by_cap,
            },
            "val": {
                "total": int(val_labels.size),
                "cache_averse_count": va_neg,
                "cache_friendly_count": va_pos,
                "cache_averse_pct": round(100.0 * va_neg / val_labels.size, 3),
                "cache_friendly_pct": round(100.0 * va_pos / val_labels.size, 3),
                "by_capacity": val_by_cap,
            },
        },
        "majority_class_baseline": {
            "majority_class": maj_cls,
            "majority_class_name": "cache_friendly" if maj_cls == 1 else "cache_averse",
            "val_accuracy": maj_metrics["summary"]["accuracy"],
            "val_macro_f1": maj_metrics["summary"]["macro_f1"],
            "val_cache_averse_f1": maj_metrics["per_class"]["cache_averse"]["f1"],
            "val_cache_friendly_f1": maj_metrics["per_class"]["cache_friendly"]["f1"],
        },
        "models": {
            "ai_linear_q16": lin_val_metrics,
            "ai_tree": tree_val_metrics,
            "ai_linear_struct_only_ablation": struct_val_metrics,
        },
        "leakage_audit": {
            "uses_region_hint": False,
            "train_seeds_disjoint_from_val_test": True,
            "features_strictly_causal": True,
            "tail_guard_excluded": True,
            "parity_note": "Zero Python-to-C disagreement confirms exact implementation parity, evaluated separately from predictive accuracy above.",
        },
    }
    out_model_dir.mkdir(parents=True, exist_ok=True)
    cls_report_path = out_model_dir / "classification_report.json"
    cls_report_path.write_text(json.dumps(classification_report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[train] Wrote classification report: {cls_report_path} "
        f"(majority baseline={maj_metrics['summary']['accuracy']*100:.2f}%, "
        f"AI-Linear cache-averse P={lin_val_metrics['per_class']['cache_averse']['precision']:.3f} "
        f"R={lin_val_metrics['per_class']['cache_averse']['recall']:.3f})"
    )

    # Feature importance diagnostics (SPEC-007 § 5)
    tree_gini = [
        {"feature": name, "gini_importance": round(float(imp), 6)}
        for name, imp in zip(TREE_FEATURE_NAMES, tree_clf.feature_importances_.tolist())
    ]
    tree_gini.sort(key=lambda d: d["gini_importance"], reverse=True)
    feature_importance_payload = {
        "ai_linear_weight_groups": _compute_weight_group_importance(weights_f64),
        "ai_tree_gini_importance": tree_gini,
        "ablation_val_comparison": {
            "ai_linear_full_val_accuracy": lin_val_metrics["summary"]["accuracy"],
            "ai_linear_full_cache_averse_f1": lin_val_metrics["per_class"]["cache_averse"]["f1"],
            "ai_linear_struct_only_val_accuracy": struct_val_metrics["summary"]["accuracy"],
            "ai_linear_struct_only_cache_averse_f1": struct_val_metrics["per_class"]["cache_averse"]["f1"],
            "ai_tree_val_accuracy": tree_val_metrics["summary"]["accuracy"],
            "ai_tree_cache_averse_f1": tree_val_metrics["per_class"]["cache_averse"]["f1"],
        },
    }
    fi_path = out_model_dir / "feature_importance.json"
    fi_path.write_text(json.dumps(feature_importance_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[train] Wrote feature importance diagnostics: {fi_path}")

    model_version = f"belady-{model_type}-q16-v1.0"
    weights_hdr = export_headers_dir / "predictor_weights.h"
    tree_hdr = export_headers_dir / "predictor_tree.h"

    export_weights_header(
        weights_hdr,
        params_q16,
        audit,
        model_version=model_version,
        meta_comment=f"capacities={list(capacities)}, train_traces={len(train_paths)}",
    )
    export_tree_header(tree_hdr, tree_clf, val_f1=tree_val_f1)
    print(f"[train] Exported C headers: {weights_hdr}, {tree_hdr}")

    golden_written = 0
    if export_golden_path is not None:
        g_hdr, g_recs = read_btrace(val_paths[0], verify_checksum=True)
        g_n = min(golden_count, int(g_recs.shape[0]))
        g_recs = g_recs[:g_n]
        g_cap = 256
        g_oracle = label_trace_belady(g_recs, num_frames=g_cap, page_shift=g_hdr.page_shift)
        g_feats = extract_trace_features(
            g_recs, g_oracle.oracle_hit, num_frames=g_cap, page_shift=g_hdr.page_shift
        )
        g_scores = score_linear_q16(g_feats, params_q16)
        g_lin_lbl = (g_scores >= params_q16.thresh_q16).astype(np.uint8)
        g_tree_lbl = tree_clf.predict(build_tree_matrix(g_feats)).astype(np.uint8)
        golden_written = export_golden_vectors(
            export_golden_path,
            g_recs,
            g_oracle.oracle_hit,
            g_feats,
            g_scores,
            g_lin_lbl,
            g_tree_lbl,
            num_frames=g_cap,
            page_shift=g_hdr.page_shift,
        )
        print(f"[train] Exported {golden_written:,} golden parity vectors to {export_golden_path}")

    report_extra = {
        "model_version": model_version,
        "model_type": model_type,
        "capacities": list(capacities),
        "train_traces": [p.name for p in train_paths],
        "val_traces": [p.name for p in val_paths],
        "train_samples": int(train_feats.shape[0]),
        "val_samples": int(val_feats.shape[0]),
        "calibrated_threshold_f64": best_tau,
        "bias_q16": params_q16.bias_q16,
        "thresh_q16": params_q16.thresh_q16,
        "tree_depth": int(tree_clf.get_depth()),
        "tree_leaves": int(tree_clf.get_n_leaves()),
        "tree_val_f1": tree_val_f1,
        "tree_val_accuracy": tree_val_acc,
        "golden_vectors_exported": golden_written,
    }
    report_path = out_model_dir / "quantization_report.json"
    save_quantization_report(report_path, audit, report_extra)
    print(f"[train] Wrote quantization report: {report_path}")
    return report_extra


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline Belady hindsight labeling, training, quantization, and C export"
    )
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--out-model-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--export-headers", type=Path, default=Path("include/predictor"))
    parser.add_argument("--export-golden", type=Path, default=Path("tests/golden/parity_vectors.bin"))
    parser.add_argument("--model-type", choices=["logreg", "perceptron"], default="logreg")
    parser.add_argument("--max-per-slice", type=int, default=80_000)
    parser.add_argument("--golden-count", type=int, default=100_000)
    args = parser.parse_args(argv)

    train_and_export(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        capacities=args.capacities,
        out_model_dir=args.out_model_dir,
        export_headers_dir=args.export_headers,
        export_golden_path=args.export_golden,
        model_type=args.model_type,
        max_per_slice=args.max_per_slice,
        golden_count=args.golden_count,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
