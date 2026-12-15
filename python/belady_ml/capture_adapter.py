"""Real Linux memory trace capture adapter (Valgrind Lackey & perf script -> .btrace)."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

from belady_ml.trace_io import (
    BTRACE_DEFAULT_PAGE_SIZE,
    BTRACE_FLAG_CAPTURED,
    BTRACE_FLAG_INTERLEAVED,
    TRACE_RECORD_DTYPE,
    MemOpType,
    RegionHint,
    TraceHeader,
    WorkloadType,
    write_btrace,
)

# Valgrind Lackey line format:
#   I  040012a0,3
#    L 1fff0003f8,8
#    S 04a2b100,4
#    M 04a2b100,4
_LACKEY_RE = re.compile(r"^\s*([ILSM])\s+([0-9a-fA-F]+),(\d+)")

# Linux perf script line format:
#   <pid> <ip_hex> <addr_hex> [optional data_src/op token]
_PERF_RE = re.compile(
    r"^\s*(\d+)\s+(?:0x)?([0-9a-fA-F]+)\s+(?:0x)?([0-9a-fA-F]+)(?:\s+(.*))?$"
)


def parse_lackey_lines(
    lines: Iterable[str],
    *,
    max_records: Optional[int] = 500_000,
    include_fetch: bool = False,
    expand_modify: bool = False,
) -> np.ndarray:
    """Parse Valgrind Lackey --trace-mem=yes lines into a TraceRecord array."""
    rows: List[Tuple[int, int, int, int, int, int, int]] = []
    current_pc = 0
    seq = 0

    for line in lines:
        if not line or line.startswith("=="):
            continue
        m = _LACKEY_RE.match(line)
        if not m:
            continue

        kind = m.group(1)
        addr = int(m.group(2), 16)

        if kind == "I":
            current_pc = addr
            if include_fetch:
                rows.append((addr, current_pc, seq, 0, int(MemOpType.FETCH), int(RegionHint.UNKNOWN), 0))
                seq += 1
        elif kind == "L":
            rows.append((addr, current_pc, seq, 0, int(MemOpType.READ), int(RegionHint.UNKNOWN), 0))
            seq += 1
        elif kind == "S":
            rows.append((addr, current_pc, seq, 0, int(MemOpType.WRITE), int(RegionHint.UNKNOWN), 0))
            seq += 1
        elif kind == "M":
            if expand_modify:
                rows.append((addr, current_pc, seq, 0, int(MemOpType.READ), int(RegionHint.UNKNOWN), 0))
                seq += 1
                if max_records is not None and seq >= max_records:
                    break
            rows.append((addr, current_pc, seq, 0, int(MemOpType.WRITE), int(RegionHint.UNKNOWN), 0))
            seq += 1

        if max_records is not None and seq >= max_records:
            break

    return np.array(rows, dtype=TRACE_RECORD_DTYPE)


def parse_perf_lines(
    lines: Iterable[str],
    *,
    max_records: Optional[int] = 500_000,
) -> Tuple[np.ndarray, int]:
    """Parse `perf script -F pid,ip,addr,data_src` lines into TraceRecord array + num_processes."""
    rows: List[Tuple[int, int, int, int, int, int, int]] = []
    pid_map: Dict[int, int] = {}
    seq = 0

    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _PERF_RE.match(s)
        if not m:
            continue

        raw_pid = int(m.group(1))
        ip = int(m.group(2), 16)
        addr = int(m.group(3), 16)
        if addr == 0:
            continue

        rest = (m.group(4) or "").upper()
        op = MemOpType.WRITE if ("STORE" in rest or "WRITE" in rest or rest == "W") else MemOpType.READ

        norm_pid = pid_map.setdefault(raw_pid, len(pid_map))
        rows.append((addr, ip, seq, norm_pid, int(op), int(RegionHint.UNKNOWN), 0))
        seq += 1

        if max_records is not None and seq >= max_records:
            break

    num_procs = max(1, len(pid_map))
    return np.array(rows, dtype=TRACE_RECORD_DTYPE), num_procs


def convert_captured_trace(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    fmt: str,
    max_records: Optional[int] = 500_000,
    page_size: int = BTRACE_DEFAULT_PAGE_SIZE,
    include_fetch: bool = False,
    expand_modify: bool = False,
    compute_checksum: bool = True,
) -> TraceHeader:
    """Convert a Valgrind Lackey or perf script file into canonical .btrace format."""
    in_p = Path(input_path)
    with in_p.open("r", encoding="utf-8", errors="replace") as f:
        if fmt == "lackey":
            records = parse_lackey_lines(
                f,
                max_records=max_records,
                include_fetch=include_fetch,
                expand_modify=expand_modify,
            )
            num_procs = 1
        elif fmt == "perf":
            records, num_procs = parse_perf_lines(f, max_records=max_records)
        else:
            raise ValueError(f"Unsupported capture format '{fmt}'. Expected 'lackey' or 'perf'.")

    flags = BTRACE_FLAG_CAPTURED | (BTRACE_FLAG_INTERLEAVED if num_procs > 1 else 0)
    return write_btrace(
        output_path,
        records,
        workload_type=WorkloadType.LINUX_CAPTURED,
        prng_seed=0,
        page_size=page_size,
        num_processes=num_procs,
        flags=flags,
        compute_checksum=compute_checksum,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert real Linux memory traces (Valgrind Lackey / perf script) to .btrace"
    )
    parser.add_argument("--format", choices=["lackey", "perf"], required=True)
    parser.add_argument("--input", required=True, help="Raw capture text file")
    parser.add_argument("--output", required=True, help="Output .btrace file")
    parser.add_argument("--max-records", type=int, default=500_000)
    parser.add_argument("--page-size", type=int, default=BTRACE_DEFAULT_PAGE_SIZE)
    parser.add_argument("--include-fetch", action="store_true", help="Include I (fetch) records for Lackey")
    parser.add_argument("--expand-modify", action="store_true", help="Split Lackey M into Read + Write")
    parser.add_argument("--no-checksum", action="store_true")
    args = parser.parse_args(argv)

    hdr = convert_captured_trace(
        args.input,
        args.output,
        fmt=args.format,
        max_records=args.max_records,
        page_size=args.page_size,
        include_fetch=args.include_fetch,
        expand_modify=args.expand_modify,
        compute_checksum=not args.no_checksum,
    )
    print(
        f'{{"output_path":"{args.output}","workload":"linux_captured",'
        f'"record_count":{hdr.record_count},"num_processes":{hdr.num_processes},'
        f'"payload_fnv1a64":"0x{hdr.payload_fnv1a64:016x}"}}'
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
