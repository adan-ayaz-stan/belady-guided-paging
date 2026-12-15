#!/usr/bin/env bash
# SPEC-006 § 5.4: Automated zero-Python runtime linkage, symbol, and static footprint audit
set -euo pipefail

BINS=(
    "build/belady-tracegen"
    "build/belady-sim"
    "build/belady-concurrent"
    "build/belady-bench-pred"
    "build/belady-real-probe"
)

for bin in "${BINS[@]}"; do
    if [ ! -x "$bin" ]; then
        echo "FAIL: Missing executable '$bin'" >&2
        exit 1
    fi
    if ldd "$bin" | grep -qi python; then
        echo "FAIL: '$bin' dynamically links against Python!" >&2
        ldd "$bin" >&2
        exit 1
    fi
    if nm -u "$bin" 2>/dev/null | grep -qE ' (Py_|PyObject|Py_Initialize)'; then
        echo "FAIL: '$bin' references Python C-API symbols!" >&2
        exit 1
    fi
done

# Verify C predictor latency & static footprint <= 16 KiB SLA
./build/belady-bench-pred --check-sla >/dev/null 2>&1

echo "PASS: All 5 native C/C++ binaries have zero Python linkage/symbols and pass latency/footprint SLAs."
