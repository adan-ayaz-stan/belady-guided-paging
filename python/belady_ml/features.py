"""Bit-exact Python mirror of src/predictor/features.c (SPEC-004 § 3).

Guarantees 0-bit mismatch between offline Python training and online C inference.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import List, Tuple

import numpy as np
from scipy import sparse

from belady_ml.trace_io import MemOpType, mix64

PC_HASH_BUCKETS = 256
REGION_HASH_BUCKETS = 128
STRIDE_CLASSES = 9
STRIDE_STREAKS = 4
RECENCY_BUCKETS = 8
PAGE_HIT_BUCKETS = 8
PC_HIT_OCTILES = 8
PC_STRIDE_CROSS = 64
LINEAR_FEATURE_DIM = 487

_UINT64_MAX = (1 << 64) - 1
_INT64_MAX = (1 << 63) - 1
_MASK64 = (1 << 64) - 1

FEATURE_DTYPE = np.dtype(
    [
        ("pc_bucket", "<u2"),
        ("region_bucket", "<u2"),
        ("stride_class", "<u1"),
        ("stride_streak_bucket", "<u1"),
        ("recency_bucket", "<u1"),
        ("page_hit_bucket", "<u1"),
        ("pc_hit_octile", "<u1"),
        ("op_is_write", "<u1"),
        ("is_hit", "<u1"),
        ("pc_stride_cross", "<u1"),
    ],
    align=False,
)
assert FEATURE_DTYPE.itemsize == 12

# Compact ordered structural features used by shallow Decision Tree (generalizes across PCs)
TREE_FEATURE_NAMES: Tuple[str, ...] = (
    "stride_class",
    "stride_streak_bucket",
    "recency_bucket",
    "page_hit_bucket",
    "pc_hit_octile",
    "op_is_write",
    "is_hit",
)


def _to_int64_diff(vpn: int, last_vpn: int) -> int:
    """Exact C wraparound `(int64_t)(vpn - last_vpn)`."""
    u = (vpn - last_vpn) & _MASK64
    return u - (1 << 64) if (u & (1 << 63)) else u


def _classify_stride(d: int) -> int:
    if d == _INT64_MAX:
        return 0
    if d == 0:
        return 1
    if d == 1:
        return 2
    if d == -1:
        return 3
    if 2 <= d <= 8:
        return 4
    if 9 <= d <= 64:
        return 5
    if d > 64:
        return 6
    if -64 <= d <= -2:
        return 7
    return 8


def _bucket_stride_streak(streak: int) -> int:
    if streak == 0:
        return 0
    if streak <= 2:
        return 1
    if streak <= 7:
        return 2
    return 3


def _bucket_recency(gap: int, num_frames: int) -> int:
    f = 1 if num_frames == 0 else num_frames
    q = (gap * 4) // f
    if q == 0:
        return 0
    if q == 1:
        return 1
    if q <= 3:
        return 2
    if q <= 7:
        return 3
    if q <= 11:
        return 4
    if q <= 15:
        return 5
    return 6


def _bucket_page_hits(hits: int) -> int:
    if hits == 0:
        return 0
    if hits == 1:
        return 1
    if hits == 2:
        return 2
    if hits <= 4:
        return 3
    if hits <= 8:
        return 4
    if hits <= 16:
        return 5
    if hits <= 32:
        return 6
    return 7


class FeatureTrackerPy:
    """Bit-exact Python mirror of C FeatureTracker in src/predictor/features.c."""

    def __init__(self, num_frames: int) -> None:
        if num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        self.num_frames = int(num_frames)
        self.shadow_capacity = self.num_frames * 4
        # Per-PC state: [last_vpn, last_stride, stride_streak, pc_accesses, pc_hits]
        self.pc_table: List[List[int]] = [
            [_UINT64_MAX, _INT64_MAX, 0, 0, 0] for _ in range(PC_HASH_BUCKETS)
        ]
        # Bounded 4*F LRU-ordered shadow table: (pid, vpn) -> [last_step, page_hits]
        self.shadow: "OrderedDict[Tuple[int, int], List[int]]" = OrderedDict()

    def extract_and_update(
        self,
        vaddr: int,
        pc: int,
        pid: int,
        op: int,
        page_shift: int,
        step: int,
        is_hit: bool,
    ) -> Tuple[int, int, int, int, int, int, int, int, int, int]:
        vpn = vaddr >> page_shift
        pc_bucket = mix64(pc) & 255
        region_vpn = vpn >> 6
        region_bucket = mix64(((pid << 48) ^ region_vpn) & _MASK64) & 127

        pe = self.pc_table[pc_bucket]
        last_vpn = pe[0]
        if last_vpn == _UINT64_MAX:
            d = _INT64_MAX
        else:
            d = _to_int64_diff(vpn, last_vpn)
        stride_class = _classify_stride(d)

        if d != _INT64_MAX and d == pe[1] and d != 0:
            next_streak = pe[2] + 1 if pe[2] < 255 else 255
        else:
            next_streak = 0
        stride_streak_bucket = _bucket_stride_streak(next_streak)

        skey = (pid, vpn)
        snode = self.shadow.get(skey)
        if snode is not None:
            gap = step - snode[0] if step >= snode[0] else 0
            recency_bucket = _bucket_recency(gap, self.num_frames)
            page_hit_bucket = _bucket_page_hits(snode[1])
        else:
            recency_bucket = 7
            page_hit_bucket = 0

        pc_accesses = pe[3]
        pc_hits = pe[4]
        pc_hit_octile = 3 if pc_accesses == 0 else ((pc_hits * 7) // pc_accesses)

        op_is_write = 1 if op == int(MemOpType.WRITE) else 0
        hit_flag = 1 if is_hit else 0
        pc_stride_cross = mix64(((pc_bucket << 8) ^ stride_class) & _MASK64) & 63

        # Update per-PC state
        pe[0] = vpn
        pe[1] = d
        pe[2] = next_streak
        pc_accesses += 1
        if is_hit:
            pc_hits += 1
        if pc_accesses >= 255:
            pc_accesses >>= 1
            pc_hits >>= 1
        pe[3] = pc_accesses
        pe[4] = pc_hits

        # Update bounded 4*F shadow history table
        if snode is not None:
            snode[0] = step
            if is_hit and snode[1] < 255:
                snode[1] += 1
            self.shadow.move_to_end(skey)
        else:
            if len(self.shadow) >= self.shadow_capacity:
                self.shadow.popitem(last=False)
            self.shadow[skey] = [step, 1 if is_hit else 0]

        return (
            pc_bucket,
            region_bucket,
            stride_class,
            stride_streak_bucket,
            recency_bucket,
            page_hit_bucket,
            pc_hit_octile,
            op_is_write,
            hit_flag,
            pc_stride_cross,
        )


def extract_trace_features(
    records: np.ndarray,
    is_hit_flags: np.ndarray,
    num_frames: int,
    page_shift: int = 12,
) -> np.ndarray:
    """Extract bit-exact FeatureInput structured array across an entire trace."""
    n = int(records.shape[0])
    out = np.empty(n, dtype=FEATURE_DTYPE)
    if n == 0:
        return out

    tracker = FeatureTrackerPy(num_frames)
    vaddrs = records["vaddr"].tolist()
    pcs = records["pc"].tolist()
    pids = records["pid"].tolist()
    ops = records["op"].tolist()
    hits = is_hit_flags.tolist()

    pc_b = [0] * n
    reg_b = [0] * n
    sc_b = [0] * n
    ss_b = [0] * n
    rec_b = [0] * n
    ph_b = [0] * n
    pch_b = [0] * n
    wr_b = [0] * n
    hit_b = [0] * n
    x_b = [0] * n

    extract = tracker.extract_and_update
    for step in range(n):
        t = extract(vaddrs[step], pcs[step], pids[step], ops[step], page_shift, step, bool(hits[step]))
        pc_b[step] = t[0]
        reg_b[step] = t[1]
        sc_b[step] = t[2]
        ss_b[step] = t[3]
        rec_b[step] = t[4]
        ph_b[step] = t[5]
        pch_b[step] = t[6]
        wr_b[step] = t[7]
        hit_b[step] = t[8]
        x_b[step] = t[9]

    out["pc_bucket"] = pc_b
    out["region_bucket"] = reg_b
    out["stride_class"] = sc_b
    out["stride_streak_bucket"] = ss_b
    out["recency_bucket"] = rec_b
    out["page_hit_bucket"] = ph_b
    out["pc_hit_octile"] = pch_b
    out["op_is_write"] = wr_b
    out["is_hit"] = hit_b
    out["pc_stride_cross"] = x_b
    return out


def build_sparse_linear_matrix(features: np.ndarray) -> sparse.csr_matrix:
    """Build (M, 487) binary sparse indicator matrix matching predictor_score_linear_q16()."""
    m = int(features.shape[0])
    if m == 0:
        return sparse.csr_matrix((0, LINEAR_FEATURE_DIM), dtype=np.float32)

    row_base = np.arange(m, dtype=np.int32)
    cols_list = [
        features["pc_bucket"].astype(np.int32),
        256 + features["region_bucket"].astype(np.int32),
        384 + features["stride_class"].astype(np.int32),
        393 + features["stride_streak_bucket"].astype(np.int32),
        397 + features["recency_bucket"].astype(np.int32),
        405 + features["page_hit_bucket"].astype(np.int32),
        413 + features["pc_hit_octile"].astype(np.int32),
        421 + features["pc_stride_cross"].astype(np.int32),
    ]
    rows_list = [row_base] * 8

    wr_rows = row_base[features["op_is_write"] == 1]
    if wr_rows.size > 0:
        rows_list.append(wr_rows)
        cols_list.append(np.full(wr_rows.size, 485, dtype=np.int32))

    hit_rows = row_base[features["is_hit"] == 1]
    if hit_rows.size > 0:
        rows_list.append(hit_rows)
        cols_list.append(np.full(hit_rows.size, 486, dtype=np.int32))

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    data = np.ones(rows.size, dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(m, LINEAR_FEATURE_DIM), dtype=np.float32)


def build_tree_matrix(features: np.ndarray) -> np.ndarray:
    """Build (M, 7) compact integer matrix for shallow Decision Tree fallback."""
    return np.column_stack(
        [features[name].astype(np.int32) for name in TREE_FEATURE_NAMES]
    )
