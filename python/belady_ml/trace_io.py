"""Canonical .btrace binary trace I/O and validation matching include/common/trace_format.h."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import struct
from typing import Tuple, Union

import numpy as np

BTRACE_MAGIC: int = 0x43525442  # ASCII "BTRC" in little-endian
BTRACE_VERSION: int = 1
BTRACE_DEFAULT_PAGE_SIZE: int = 4096
BTRACE_MIN_PAGE_SIZE: int = 256
BTRACE_MAX_PAGE_SIZE: int = 65536

BTRACE_FLAG_INTERLEAVED: int = 1 << 0
BTRACE_FLAG_CAPTURED: int = 1 << 1

_FNV1A64_OFFSET_BASIS: int = 0xCBF29CE484222325
_FNV1A64_PRIME: int = 0x00000100000001B3
_MASK64: int = 0xFFFFFFFFFFFFFFFF

_HEADER_STRUCT = struct.Struct("<IHHIIQQIIQ16s")
assert _HEADER_STRUCT.size == 64

TRACE_RECORD_DTYPE = np.dtype(
    [
        ("vaddr", "<u8"),
        ("pc", "<u8"),
        ("seq_id", "<u8"),
        ("pid", "<u4"),
        ("op", "<u1"),
        ("region_hint", "<u1"),
        ("reserved", "<u2"),
    ],
    align=False,
)
assert TRACE_RECORD_DTYPE.itemsize == 32


class WorkloadType(IntEnum):
    UNKNOWN = 0
    SCAN_POLLUTED = 1
    STRIDED_MATRIX = 2
    MULTIPROC_MIXED = 3
    UNIFORM_RANDOM = 4
    LINUX_CAPTURED = 5


class MemOpType(IntEnum):
    READ = 0
    WRITE = 1
    FETCH = 2


class RegionHint(IntEnum):
    UNKNOWN = 0
    HOT_HEAP = 1
    SCAN = 2
    MATRIX = 3
    STACK = 4


class TraceFormatError(ValueError):
    """Raised when a .btrace file violates SPEC-001 validation rules."""


@dataclass(frozen=True)
class TraceHeader:
    magic: int
    version: int
    flags: int
    page_size: int
    workload_type: WorkloadType
    record_count: int
    prng_seed: int
    num_processes: int
    reserved_u32: int
    payload_fnv1a64: int

    @property
    def page_shift(self) -> int:
        return int(self.page_size).bit_length() - 1


def is_valid_page_size(page_size: int) -> bool:
    return (
        BTRACE_MIN_PAGE_SIZE <= page_size <= BTRACE_MAX_PAGE_SIZE
        and (page_size & (page_size - 1)) == 0
    )


def mix64(x: int) -> int:
    """Bit-exact SplitMix64 avalanche mixer matching include/common/hash_utils.h."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def fnv1a64(data: Union[bytes, bytearray, memoryview]) -> int:
    """Exact FNV-1a 64-bit checksum matching belady_fnv1a64() in C."""
    h = _FNV1A64_OFFSET_BASIS
    prime = _FNV1A64_PRIME
    mask = _MASK64
    for b in memoryview(data):
        h = ((h ^ b) * prime) & mask
    return h


def read_btrace(
    path: Union[str, Path],
    *,
    verify_checksum: bool = True,
    use_mmap: bool = False,
) -> Tuple[TraceHeader, np.ndarray]:
    """Read and strictly validate a canonical .btrace file (SPEC-001 § 2.3)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Trace file not found: {p}")

    file_size = p.stat().st_size
    if file_size < _HEADER_STRUCT.size:
        raise TraceFormatError(f"Invalid .btrace '{p}': file size {file_size} < 64 bytes")

    with p.open("rb") as f:
        raw_hdr = f.read(_HEADER_STRUCT.size)

    (
        magic,
        version,
        flags,
        page_size,
        workload_raw,
        record_count,
        prng_seed,
        num_processes,
        reserved_u32,
        payload_fnv1a64,
        _reserved_bytes,
    ) = _HEADER_STRUCT.unpack(raw_hdr)

    if magic != BTRACE_MAGIC:
        raise TraceFormatError(f"Invalid .btrace magic in '{p}': 0x{magic:08x}")
    if version != BTRACE_VERSION:
        raise TraceFormatError(f"Unsupported .btrace version in '{p}': {version}")
    if not is_valid_page_size(page_size):
        raise TraceFormatError(f"Invalid page_size in '{p}': {page_size}")
    if num_processes < 1:
        raise TraceFormatError(f"Invalid num_processes in '{p}': {num_processes}")

    payload_bytes = file_size - _HEADER_STRUCT.size
    expected_bytes = record_count * TRACE_RECORD_DTYPE.itemsize
    if payload_bytes != expected_bytes:
        raise TraceFormatError(
            f"Size mismatch in '{p}': payload={payload_bytes}B != record_count*32 ({expected_bytes}B)"
        )

    try:
        workload = WorkloadType(workload_raw)
    except ValueError:
        workload = WorkloadType.UNKNOWN

    header = TraceHeader(
        magic=magic,
        version=version,
        flags=flags,
        page_size=page_size,
        workload_type=workload,
        record_count=record_count,
        prng_seed=prng_seed,
        num_processes=num_processes,
        reserved_u32=reserved_u32,
        payload_fnv1a64=payload_fnv1a64,
    )

    if record_count == 0:
        records = np.empty(0, dtype=TRACE_RECORD_DTYPE)
    elif use_mmap:
        records = np.memmap(
            p,
            dtype=TRACE_RECORD_DTYPE,
            mode="r",
            offset=_HEADER_STRUCT.size,
            shape=(record_count,),
        )
    else:
        with p.open("rb") as f:
            f.seek(_HEADER_STRUCT.size)
            records = np.fromfile(f, dtype=TRACE_RECORD_DTYPE, count=record_count)

    if verify_checksum and payload_fnv1a64 != 0:
        actual = fnv1a64(memoryview(records).cast("B"))
        if actual != payload_fnv1a64:
            raise TraceFormatError(
                f"FNV-1a checksum mismatch in '{p}': expected 0x{payload_fnv1a64:016x}, got 0x{actual:016x}"
            )

    return header, records


def write_btrace(
    path: Union[str, Path],
    records: np.ndarray,
    *,
    workload_type: WorkloadType = WorkloadType.UNKNOWN,
    prng_seed: int = 0,
    page_size: int = BTRACE_DEFAULT_PAGE_SIZE,
    num_processes: int = 1,
    flags: int = 0,
    compute_checksum: bool = True,
) -> TraceHeader:
    """Write a canonical .btrace file with optional FNV-1a payload checksum."""
    if not is_valid_page_size(page_size):
        raise ValueError(f"Invalid page_size: {page_size}")
    if num_processes < 1:
        raise ValueError(f"Invalid num_processes: {num_processes}")

    arr = np.ascontiguousarray(records, dtype=TRACE_RECORD_DTYPE)
    payload_view = memoryview(arr).cast("B")
    checksum = fnv1a64(payload_view) if compute_checksum else 0

    header = TraceHeader(
        magic=BTRACE_MAGIC,
        version=BTRACE_VERSION,
        flags=flags,
        page_size=page_size,
        workload_type=WorkloadType(workload_type),
        record_count=int(arr.shape[0]),
        prng_seed=int(prng_seed),
        num_processes=int(num_processes),
        reserved_u32=0,
        payload_fnv1a64=checksum,
    )

    packed_hdr = _HEADER_STRUCT.pack(
        header.magic,
        header.version,
        header.flags,
        header.page_size,
        int(header.workload_type),
        header.record_count,
        header.prng_seed,
        header.num_processes,
        header.reserved_u32,
        header.payload_fnv1a64,
        b"\x00" * 16,
    )

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.write(packed_hdr)
        arr.tofile(f)

    return header
