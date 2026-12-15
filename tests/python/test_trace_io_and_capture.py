"""Unit and C++<->Python interoperability tests for SPEC-001."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from belady_ml.capture_adapter import convert_captured_trace, parse_lackey_lines, parse_perf_lines
from belady_ml.trace_io import (
    BTRACE_FLAG_CAPTURED,
    BTRACE_FLAG_INTERLEAVED,
    BTRACE_MAGIC,
    TRACE_RECORD_DTYPE,
    MemOpType,
    TraceFormatError,
    WorkloadType,
    fnv1a64,
    mix64,
    read_btrace,
    write_btrace,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACEGEN_BIN = REPO_ROOT / "build" / "belady-tracegen"


def test_hash_parity_with_standard_vectors() -> None:
    assert fnv1a64(b"") == 0xCBF29CE484222325
    assert fnv1a64(b"a") == 0xAF63DC4C8601EC8C
    assert fnv1a64(b"foobar") == 0x85944171F73967E8
    assert mix64(0) == 0xE220A8397B1DCDAF


@pytest.mark.parametrize(
    "workload,expected_enum,expected_procs",
    [
        ("scan_polluted", WorkloadType.SCAN_POLLUTED, 1),
        ("strided_matrix", WorkloadType.STRIDED_MATRIX, 1),
        ("multiproc_mixed", WorkloadType.MULTIPROC_MIXED, 4),
        ("uniform_random", WorkloadType.UNIFORM_RANDOM, 1),
    ],
)
def test_cpp_tracegen_to_python_reader_parity(
    tmp_path: Path, workload: str, expected_enum: WorkloadType, expected_procs: int
) -> None:
    assert TRACEGEN_BIN.exists(), f"Build {TRACEGEN_BIN} before running Python tests"
    out_file = tmp_path / f"{workload}.btrace"

    proc = subprocess.run(
        [
            str(TRACEGEN_BIN),
            "--workload",
            workload,
            "--seed",
            "3001",
            "--accesses",
            "5000",
            "--output",
            str(out_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    meta = json.loads(proc.stdout.strip())
    assert meta["workload"] == workload
    assert meta["record_count"] == 5000
    assert meta["num_processes"] == expected_procs

    # Both standard read and mmap read must validate identical FNV-1a checksum from C++
    hdr, recs = read_btrace(out_file, verify_checksum=True, use_mmap=False)
    hdr_mmap, recs_mmap = read_btrace(out_file, verify_checksum=True, use_mmap=True)

    assert hdr == hdr_mmap
    assert hdr.magic == BTRACE_MAGIC
    assert hdr.workload_type == expected_enum
    assert hdr.record_count == 5000
    assert hdr.prng_seed == 3001
    assert hdr.page_size == 4096
    assert hdr.page_shift == 12
    assert hdr.num_processes == expected_procs
    assert f"0x{hdr.payload_fnv1a64:016x}" == meta["payload_fnv1a64"]
    assert np.array_equal(recs, recs_mmap)
    assert np.array_equal(recs["seq_id"], np.arange(5000, dtype=np.uint64))

    if expected_procs == 4:
        assert (hdr.flags & BTRACE_FLAG_INTERLEAVED) != 0
        assert set(np.unique(recs["pid"]).tolist()) == {0, 1, 2, 3}


def test_python_write_and_corruption_validation(tmp_path: Path) -> None:
    recs = np.zeros(32, dtype=TRACE_RECORD_DTYPE)
    recs["vaddr"] = 0x10000000 + np.arange(32, dtype=np.uint64) * 4096
    recs["pc"] = 0x00401000
    recs["seq_id"] = np.arange(32, dtype=np.uint64)
    recs["pid"] = 0
    recs["op"] = int(MemOpType.READ)

    path = tmp_path / "py_written.btrace"
    hdr_written = write_btrace(path, recs, workload_type=WorkloadType.SCAN_POLLUTED, prng_seed=55)
    hdr_read, recs_read = read_btrace(path, verify_checksum=True)
    assert hdr_written == hdr_read
    assert np.array_equal(recs, recs_read)

    # Corrupt single byte in payload -> must raise TraceFormatError
    corrupted = bytearray(path.read_bytes())
    corrupted[64 + 5] ^= 0x80
    bad_crc_path = tmp_path / "bad_crc.btrace"
    bad_crc_path.write_bytes(bytes(corrupted))
    with pytest.raises(TraceFormatError, match="checksum"):
        read_btrace(bad_crc_path, verify_checksum=True)

    # Corrupt magic -> must raise TraceFormatError
    bad_magic = bytearray(path.read_bytes())
    bad_magic[0] ^= 0xFF
    bad_magic_path = tmp_path / "bad_magic.btrace"
    bad_magic_path.write_bytes(bytes(bad_magic))
    with pytest.raises(TraceFormatError, match="magic"):
        read_btrace(bad_magic_path, verify_checksum=True)

    # Truncated file -> must raise TraceFormatError
    trunc_path = tmp_path / "trunc.btrace"
    trunc_path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(TraceFormatError, match="Size mismatch"):
        read_btrace(trunc_path, verify_checksum=True)


def test_lackey_capture_adapter(tmp_path: Path) -> None:
    sample_lackey = """\
==12345== Lackey, an example Valgrind tool
I  040012a0,3
 L 1fff0003f8,8
 S 04a2b100,4
I  040012b4,5
 M 04a2b140,8
==12345== Exit
"""
    raw_file = tmp_path / "sample_lackey.txt"
    raw_file.write_text(sample_lackey, encoding="utf-8")
    out_btrace = tmp_path / "lackey.btrace"

    hdr = convert_captured_trace(raw_file, out_btrace, fmt="lackey", max_records=100)
    assert hdr.workload_type == WorkloadType.LINUX_CAPTURED
    assert (hdr.flags & BTRACE_FLAG_CAPTURED) != 0
    assert hdr.record_count == 3

    hdr2, recs = read_btrace(out_btrace, verify_checksum=True)
    assert hdr == hdr2
    assert recs[0]["vaddr"] == 0x1FFF0003F8
    assert recs[0]["pc"] == 0x040012A0
    assert recs[0]["op"] == int(MemOpType.READ)
    assert recs[1]["vaddr"] == 0x04A2B100
    assert recs[1]["pc"] == 0x040012A0
    assert recs[1]["op"] == int(MemOpType.WRITE)
    assert recs[2]["vaddr"] == 0x04A2B140
    assert recs[2]["pc"] == 0x040012B4
    assert recs[2]["op"] == int(MemOpType.WRITE)

    # Test expand_modify + include_fetch options
    expanded = parse_lackey_lines(
        sample_lackey.splitlines(), include_fetch=True, expand_modify=True
    )
    assert len(expanded) == 6
    assert expanded[0]["op"] == int(MemOpType.FETCH)
    assert expanded[4]["op"] == int(MemOpType.READ)
    assert expanded[5]["op"] == int(MemOpType.WRITE)


def test_perf_capture_adapter(tmp_path: Path) -> None:
    sample_perf = """\
# perf script output
1042 0x4011a0 0x7f0000100040 LOAD L1 hit
2088 0x402200 0x7f0000204000 STORE L2 miss
1042 0x4011a4 0x0 LOAD ignored_zero_addr
2088 0x402210 0x7f0000205000 W
"""
    raw_file = tmp_path / "sample_perf.txt"
    raw_file.write_text(sample_perf, encoding="utf-8")
    out_btrace = tmp_path / "perf.btrace"

    hdr = convert_captured_trace(raw_file, out_btrace, fmt="perf")
    assert hdr.workload_type == WorkloadType.LINUX_CAPTURED
    assert hdr.num_processes == 2
    assert (hdr.flags & BTRACE_FLAG_CAPTURED) != 0
    assert (hdr.flags & BTRACE_FLAG_INTERLEAVED) != 0
    assert hdr.record_count == 3

    _, recs = read_btrace(out_btrace, verify_checksum=True)
    assert recs["pid"].tolist() == [0, 1, 1]
    assert recs["op"].tolist() == [int(MemOpType.READ), int(MemOpType.WRITE), int(MemOpType.WRITE)]
