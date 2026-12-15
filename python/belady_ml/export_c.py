"""Deterministic C17 header code generator, quantization drift auditor, and golden vector exporter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from belady_ml.features import (
    FEATURE_DTYPE,
    LINEAR_FEATURE_DIM,
    TREE_FEATURE_NAMES,
    build_sparse_linear_matrix,
)
from belady_ml.trace_io import TRACE_RECORD_DTYPE

Q_SCALE = 65536.0
WEIGHT_CLIP_LIMIT = 16.0
PARITY_MAGIC = 0x50525459  # "PRTY"

# Quantization drift acceptance thresholds (SPEC-004 § 6)
MAX_DISAGREEMENT_RATE = 0.005
MAX_F1_DRIFT = 0.010
MAX_LOGIT_ERROR = 0.001


@dataclass(frozen=True)
class QuantizedLinearParams:
    weights_q16: np.ndarray  # int32 [487]
    bias_q16: int
    thresh_q16: int


@dataclass(frozen=True)
class QuantizationAudit:
    val_samples: int
    accuracy_float64: float
    accuracy_q16: float
    f1_float64: float
    f1_q16: float
    f1_drift: float
    disagreement_rate: float
    max_logit_error: float
    gate_passed: bool
    fallback_triggered: bool
    default_backend_id: int  # 0 = LINEAR, 1 = TREE


def quantize_linear_model(
    weights_f64: np.ndarray,
    bias_f64: float,
    thresh_f64: float = 0.0,
) -> QuantizedLinearParams:
    """Quantize linear weights/bias/threshold to Q16.16 signed 32-bit integers."""
    if weights_f64.shape != (LINEAR_FEATURE_DIM,):
        raise ValueError(f"Expected weights of shape ({LINEAR_FEATURE_DIM},), got {weights_f64.shape}")
    w_clipped = np.clip(weights_f64.astype(np.float64), -WEIGHT_CLIP_LIMIT, WEIGHT_CLIP_LIMIT)
    b_clipped = float(np.clip(bias_f64, -WEIGHT_CLIP_LIMIT, WEIGHT_CLIP_LIMIT))
    t_clipped = float(np.clip(thresh_f64, -WEIGHT_CLIP_LIMIT, WEIGHT_CLIP_LIMIT))

    w_q16 = np.rint(w_clipped * Q_SCALE).astype(np.int32)
    bias_q16 = int(np.rint(b_clipped * Q_SCALE))
    thresh_q16 = int(np.rint(t_clipped * Q_SCALE))
    return QuantizedLinearParams(weights_q16=w_q16, bias_q16=bias_q16, thresh_q16=thresh_q16)


def score_linear_q16(features: np.ndarray, params: QuantizedLinearParams) -> np.ndarray:
    """Exact int32 mirror of C predictor_score_linear_q16()."""
    w = params.weights_q16
    acc = np.full(features.shape[0], params.bias_q16, dtype=np.int32)
    acc += w[features["pc_bucket"].astype(np.int32)]
    acc += w[256 + features["region_bucket"].astype(np.int32)]
    acc += w[384 + features["stride_class"].astype(np.int32)]
    acc += w[393 + features["stride_streak_bucket"].astype(np.int32)]
    acc += w[397 + features["recency_bucket"].astype(np.int32)]
    acc += w[405 + features["page_hit_bucket"].astype(np.int32)]
    acc += w[413 + features["pc_hit_octile"].astype(np.int32)]
    acc += w[421 + features["pc_stride_cross"].astype(np.int32)]
    acc += np.where(features["op_is_write"] == 1, w[485], np.int32(0))
    acc += np.where(features["is_hit"] == 1, w[486], np.int32(0))
    return acc


def audit_quantization_drift(
    val_features: np.ndarray,
    val_labels: np.ndarray,
    weights_f64: np.ndarray,
    bias_f64: float,
    thresh_f64: float,
    params_q16: QuantizedLinearParams,
) -> QuantizationAudit:
    """Run SPEC-004 § 6 quantization drift audit comparing float64 vs Q16.16 integer inference."""
    x_sparse = build_sparse_linear_matrix(val_features)
    logits_f64 = np.asarray(x_sparse.dot(weights_f64.astype(np.float64)) + float(bias_f64), dtype=np.float64)
    y_pred_f64 = (logits_f64 >= float(thresh_f64)).astype(np.uint8)

    scores_q16 = score_linear_q16(val_features, params_q16)
    y_pred_q16 = (scores_q16 >= params_q16.thresh_q16).astype(np.uint8)

    disagreement_rate = float(np.mean(y_pred_f64 != y_pred_q16))
    acc_f64 = float(accuracy_score(val_labels, y_pred_f64))
    acc_q16 = float(accuracy_score(val_labels, y_pred_q16))
    f1_f64 = float(f1_score(val_labels, y_pred_f64, zero_division=0))
    f1_q16 = float(f1_score(val_labels, y_pred_q16, zero_division=0))
    f1_drift = abs(f1_f64 - f1_q16)
    max_logit_err = float(np.max(np.abs(logits_f64 - (scores_q16.astype(np.float64) / Q_SCALE))))

    gate_passed = (
        disagreement_rate <= MAX_DISAGREEMENT_RATE
        and f1_drift <= MAX_F1_DRIFT
        and max_logit_err <= MAX_LOGIT_ERROR
    )
    fallback = not gate_passed
    return QuantizationAudit(
        val_samples=int(val_labels.shape[0]),
        accuracy_float64=acc_f64,
        accuracy_q16=acc_q16,
        f1_float64=f1_f64,
        f1_q16=f1_q16,
        f1_drift=f1_drift,
        disagreement_rate=disagreement_rate,
        max_logit_error=max_logit_err,
        gate_passed=gate_passed,
        fallback_triggered=fallback,
        default_backend_id=1 if fallback else 0,
    )


def export_weights_header(
    out_path: Path,
    params: QuantizedLinearParams,
    audit: QuantizationAudit,
    model_version: str,
    meta_comment: str = "",
) -> None:
    """Emit pure ISO C17/C++17 include/predictor/predictor_weights.h."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines: List[str] = [
        "#pragma once",
        "",
        "/*",
        " * AUTO-GENERATED by python/belady_ml/export_c.py (SPEC-004 § 5.2) — DO NOT EDIT BY HAND.",
        f" * Generated UTC:        {ts}",
        f" * Model Version:        {model_version}",
        f" * Validation Samples:   {audit.val_samples}",
        f" * Validation F1 (Q16):  {audit.f1_q16:.6f} (float64: {audit.f1_float64:.6f}, drift: {audit.f1_drift:.6f})",
        f" * Quant Disagreement:   {audit.disagreement_rate * 100.0:.4f}% (max logit err: {audit.max_logit_error:.6f})",
        f" * Fallback Triggered:   {'YES (TREE)' if audit.fallback_triggered else 'NO (LINEAR)'}",
    ]
    if meta_comment:
        lines.append(f" * Notes:                {meta_comment}")
    lines += [
        " */",
        "",
        "#include <stdint.h>",
        "",
        f'#define PREDICTOR_MODEL_VERSION_STR   "{model_version}"',
        f"#define PREDICTOR_LINEAR_DIM          {LINEAR_FEATURE_DIM}u",
        f"#define PREDICTOR_DEFAULT_BACKEND_ID  {audit.default_backend_id}u",
        "",
        f"static const int32_t PREDICTOR_BIAS_Q16   = {params.bias_q16};",
        f"static const int32_t PREDICTOR_THRESH_Q16 = {params.thresh_q16};",
        "",
        "static const int32_t PREDICTOR_WEIGHTS_Q16[PREDICTOR_LINEAR_DIM] = {",
    ]

    w = params.weights_q16.tolist()
    for start in range(0, len(w), 8):
        chunk = w[start : start + 8]
        comma = "," if (start + 8 < len(w)) else ""
        row_str = ", ".join(f"{val:8d}" for val in chunk)
        lines.append(f"    {row_str}{comma}")

    lines += ["};", ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def export_tree_header(
    out_path: Path,
    tree_clf: DecisionTreeClassifier,
    feature_names: Sequence[str] = TREE_FEATURE_NAMES,
    val_f1: float = 0.0,
) -> None:
    """Emit deterministic integer-only C if-else decision tree in predictor_tree.h (SPEC-004 § 5.3)."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tree = tree_clf.tree_
    classes = tree_clf.classes_.tolist()

    lines: List[str] = [
        "#pragma once",
        "",
        "/*",
        " * AUTO-GENERATED by python/belady_ml/export_c.py (SPEC-004 § 5.3) — DO NOT EDIT BY HAND.",
        f" * Generated UTC:    {ts}",
        f" * Max Depth:        {tree_clf.get_depth()} | Leaves: {tree_clf.get_n_leaves()} | Val F1: {val_f1:.6f}",
        " * Pure integer comparisons (0.000% float-to-C drift).",
        " */",
        "",
        '#include "predictor/features.h"',
        "",
        "static inline int predictor_tree_eval(const FeatureInput* f) {",
    ]

    def emit_node(node_id: int, indent: int) -> None:
        pad = " " * indent
        feat_idx = int(tree.feature[node_id])
        if feat_idx == -2:  # Leaf node (TREE_UNDEFINED)
            counts = tree.value[node_id][0]
            pred_cls = int(classes[int(np.argmax(counts))])
            lines.append(f"{pad}return {pred_cls};")
            return

        fname = feature_names[feat_idx]
        # Exact integer equivalence: for integer x, x <= theta  <==>  x <= floor(theta)
        thresh_int = int(math.floor(float(tree.threshold[node_id])))
        lines.append(f"{pad}if (f->{fname} <= {thresh_int}u) {{")
        emit_node(int(tree.children_left[node_id]), indent + 4)
        lines.append(f"{pad}}} else {{")
        emit_node(int(tree.children_right[node_id]), indent + 4)
        lines.append(f"{pad}}}")

    emit_node(0, 4)
    lines += ["}", ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def export_golden_vectors(
    out_path: Path,
    records: np.ndarray,
    is_hit_flags: np.ndarray,
    features: np.ndarray,
    scores_q16: np.ndarray,
    linear_labels: np.ndarray,
    tree_labels: np.ndarray,
    num_frames: int,
    page_shift: int,
) -> int:
    """Write binary golden parity vectors verified by tests/cpp/test_parity_golden.cpp."""
    n = int(records.shape[0])
    assert features.shape[0] == n
    assert is_hit_flags.shape[0] == n
    assert scores_q16.shape[0] == n
    assert linear_labels.shape[0] == n
    assert tree_labels.shape[0] == n

    golden_dtype = np.dtype(
        [
            ("rec", TRACE_RECORD_DTYPE),
            ("feat", FEATURE_DTYPE),
            ("score_q16", "<i4"),
            ("is_hit", "<u1"),
            ("linear_label", "<u1"),
            ("tree_label", "<u1"),
            ("pad", "<u1"),
            ("step", "<u4"),
        ],
        align=False,
    )
    assert golden_dtype.itemsize == 56

    arr = np.empty(n, dtype=golden_dtype)
    arr["rec"] = records
    arr["feat"] = features
    arr["score_q16"] = scores_q16.astype(np.int32)
    arr["is_hit"] = is_hit_flags.astype(np.uint8)
    arr["linear_label"] = linear_labels.astype(np.uint8)
    arr["tree_label"] = tree_labels.astype(np.uint8)
    arr["pad"] = 0
    arr["step"] = np.arange(n, dtype=np.uint32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<IIII", PARITY_MAGIC, int(num_frames), int(page_shift), n))
        arr.tofile(f)
    return n


def save_quantization_report(
    out_path: Path,
    audit: QuantizationAudit,
    extra: Dict[str, Any],
) -> None:
    payload = {"quantization_audit": asdict(audit), **extra}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
