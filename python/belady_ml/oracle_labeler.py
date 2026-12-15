"""Exact offline Belady's MIN simulator and hindsight labeler (SPEC-004 § 2).

Matches C++ PolicyBelady (include/vm/policy_belady.hpp) bit-for-bit, including
deterministic tie-breaking by smallest frame_id when next_use ties.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Dict, List, Tuple

import numpy as np

UINT64_MAX = (1 << 64) - 1


@dataclass(frozen=True)
class OracleLabelResult:
    num_frames: int
    total_accesses: int
    page_faults: int
    page_hits: int
    oracle_hit: np.ndarray     # uint8 [N]: 1 if Belady MIN hit at step t, else 0
    next_use: np.ndarray       # uint64 [N]: next reference index or UINT64_MAX
    labels: np.ndarray         # uint8 [N]: 1=CACHE_FRIENDLY, 0=CACHE_AVERSE
    valid_mask: np.ndarray     # bool  [N]: False inside right-censoring tail guard


def compute_next_use(records: np.ndarray, page_shift: int) -> np.ndarray:
    """O(N) backward scan computing next reference step index for every (pid, vpn)."""
    n = int(records.shape[0])
    next_use = np.full(n, UINT64_MAX, dtype=np.uint64)
    if n == 0:
        return next_use

    pids = records["pid"].tolist()
    vpns = (records["vaddr"] >> np.uint64(page_shift)).tolist()

    last_seen: Dict[Tuple[int, int], int] = {}
    for i in range(n - 1, -1, -1):
        key = (pids[i], vpns[i])
        nxt = last_seen.get(key)
        if nxt is not None:
            next_use[i] = nxt
        last_seen[key] = i
    return next_use


def label_trace_belady(
    records: np.ndarray,
    num_frames: int,
    page_shift: int = 12,
) -> OracleLabelResult:
    """Run exact Belady's MIN at capacity F and derive hindsight binary labels (SPEC-004 § 2.1)."""
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")

    n = int(records.shape[0])
    next_use = compute_next_use(records, page_shift)
    oracle_hit = np.zeros(n, dtype=np.uint8)

    if n == 0:
        return OracleLabelResult(
            num_frames=num_frames,
            total_accesses=0,
            page_faults=0,
            page_hits=0,
            oracle_hit=oracle_hit,
            next_use=next_use,
            labels=np.zeros(0, dtype=np.uint8),
            valid_mask=np.zeros(0, dtype=bool),
        )

    pids = records["pid"].tolist()
    vpns = (records["vaddr"] >> np.uint64(page_shift)).tolist()
    nu_list = next_use.tolist()

    # Resident page table: (pid, vpn) -> frame_id
    page_to_frame: Dict[Tuple[int, int], int] = {}
    frame_to_page: List[Tuple[int, int]] = [(-1, -1)] * num_frames
    # Current authoritative next_use for each frame_id (enables lazy heap updates)
    frame_next_use: List[int] = [-1] * num_frames
    # Min-heap on (-next_use, frame_id): pops max(next_use), breaking ties by smallest frame_id
    heap: List[Tuple[int, int]] = []

    free_cursor = 0
    hits = 0
    faults = 0

    for t in range(n):
        key = (pids[t], vpns[t])
        nu = nu_list[t]
        fid = page_to_frame.get(key)

        if fid is not None:
            hits += 1
            oracle_hit[t] = 1
            frame_next_use[fid] = nu
            heapq.heappush(heap, (-nu, fid))
            continue

        faults += 1
        if free_cursor < num_frames:
            target = free_cursor
            free_cursor += 1
        else:
            # Pop highest-priority valid victim from lazy max-heap
            while True:
                neg_nu, cand_fid = heapq.heappop(heap)
                if frame_next_use[cand_fid] == -neg_nu:
                    target = cand_fid
                    break
            old_key = frame_to_page[target]
            del page_to_frame[old_key]

        frame_to_page[target] = key
        page_to_frame[key] = target
        frame_next_use[target] = nu
        heapq.heappush(heap, (-nu, target))

    # Hindsight binary labels: y_t = 1 iff next_use[t] < N and oracle_hit[next_use[t]] == 1
    labels = np.zeros(n, dtype=np.uint8)
    has_next = next_use < np.uint64(n)
    next_indices = next_use[has_next].astype(np.int64)
    labels[has_next] = oracle_hit[next_indices]

    # Right-censoring tail guard (SPEC-004 § 2.2)
    tail_guard = min(4 * num_frames, n // 10)
    valid_mask = np.ones(n, dtype=bool)
    if tail_guard > 0:
        valid_mask[n - tail_guard :] = False

    return OracleLabelResult(
        num_frames=num_frames,
        total_accesses=n,
        page_faults=faults,
        page_hits=hits,
        oracle_hit=oracle_hit,
        next_use=next_use,
        labels=labels,
        valid_mask=valid_mask,
    )
