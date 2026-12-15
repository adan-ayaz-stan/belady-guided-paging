"""Unit & cross-language oracle/quantization tests for SPEC-004 AI pipeline."""

from __future__ import annotations

from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

from belady_ml.export_c import (
    QuantizedLinearParams,
    audit_quantization_drift,
    quantize_linear_model,
)
from belady_ml.features import LINEAR_FEATURE_DIM, extract_trace_features
from belady_ml.oracle_labeler import label_trace_belady
from belady_ml.trace_io import read_btrace

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACEGEN_BIN = REPO_ROOT / "build" / "belady-tracegen"
SIM_BIN = REPO_ROOT / "build" / "belady-sim"


@pytest.mark.parametrize("workload", ["scan_polluted", "strided_matrix", "multiproc_mixed"])
def test_python_oracle_matches_cpp_belady_bit_for_bit(tmp_path: Path, workload: str) -> None:
    """Verify Python oracle_labeler.py matches C++ PolicyBelady on every single access (0 diffs)."""
    trace_path = tmp_path / f"{workload}.btrace"
    dump_path = tmp_path / f"{workload}_oracle.bin"

    subprocess.run(
        [
            str(TRACEGEN_BIN),
            "--workload",
            workload,
            "--seed",
            "3001",
            "--accesses",
            "15000",
            "--output",
            str(trace_path),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            str(SIM_BIN),
            "--trace",
            str(trace_path),
            "--policy",
            "belady",
            "--frames",
            "128",
            "--dump-oracle",
            str(dump_path),
            "--quiet",
        ],
        check=True,
        capture_output=True,
    )

    hdr, recs = read_btrace(trace_path, verify_checksum=True)
    py_oracle = label_trace_belady(recs, num_frames=128, page_shift=hdr.page_shift)

    raw = dump_path.read_bytes()
    (n_cpp,) = struct.unpack_from("<Q", raw, 0)
    assert n_cpp == 15000
    cpp_hits = np.frombuffer(raw, dtype=np.uint8, count=n_cpp, offset=8)
    cpp_next_use = np.frombuffer(raw, dtype=np.uint64, count=n_cpp, offset=8 + n_cpp)

    assert np.array_equal(py_oracle.next_use, cpp_next_use)
    assert np.array_equal(py_oracle.oracle_hit, cpp_hits)
    assert py_oracle.page_hits == int(cpp_hits.sum())
    assert py_oracle.page_faults == int(n_cpp - cpp_hits.sum())

    # Tail guard excludes last min(4*F, N//10) = 512 samples
    assert int((~py_oracle.valid_mask).sum()) == 512


def test_quantization_drift_gate_triggers_tree_fallback(tmp_path: Path) -> None:
    """Verify audit_quantization_drift passes clean Q16 weights and triggers fallback on perturbed weights."""
    trace_path = tmp_path / "scan_drift.btrace"
    subprocess.run(
        [
            str(TRACEGEN_BIN),
            "--workload",
            "scan_polluted",
            "--seed",
            "2001",
            "--accesses",
            "5000",
            "--output",
            str(trace_path),
        ],
        check=True,
        capture_output=True,
    )
    hdr, recs = read_btrace(trace_path, verify_checksum=True)
    oracle = label_trace_belady(recs, num_frames=128, page_shift=hdr.page_shift)
    feats = extract_trace_features(recs, oracle.oracle_hit, num_frames=128, page_shift=hdr.page_shift)

    rng = np.random.default_rng(7)
    w_f64 = rng.normal(0.0, 0.5, size=LINEAR_FEATURE_DIM)
    b_f64 = 0.1
    t_f64 = 0.0

    # Clean quantization must pass gate (backend 0 = LINEAR)
    clean_q16 = quantize_linear_model(w_f64, b_f64, t_f64)
    clean_audit = audit_quantization_drift(feats, oracle.labels, w_f64, b_f64, t_f64, clean_q16)
    assert clean_audit.gate_passed is True
    assert clean_audit.fallback_triggered is False
    assert clean_audit.default_backend_id == 0
    assert clean_audit.max_logit_error <= 0.001

    # Artificially corrupted Q16 weights must trip drift gate and switch default to TREE (backend 1)
    bad_q16 = QuantizedLinearParams(
        weights_q16=clean_q16.weights_q16 + 32768,  # +0.5 drift per weight
        bias_q16=clean_q16.bias_q16,
        thresh_q16=clean_q16.thresh_q16,
    )
    bad_audit = audit_quantization_drift(feats, oracle.labels, w_f64, b_f64, t_f64, bad_q16)
    assert bad_audit.gate_passed is False
    assert bad_audit.fallback_triggered is True
    assert bad_audit.default_backend_id == 1
