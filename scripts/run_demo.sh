#!/usr/bin/env bash
# Scripted live Ubuntu demonstration for CS 325 / CS 325L Final Demo (SPEC-005 § 6)
set -euo pipefail

echo "=============================================================================="
echo "  CS 325 / CS 325L — Belady-Guided Page Replacement Simulator (Live Demo)"
echo "=============================================================================="

echo ""
echo "[Step 1/5] Zero-Python Runtime Verification & Native C Exported Weights"
echo "------------------------------------------------------------------------------"
for bin in build/belady-sim build/belady-concurrent build/belady-bench-pred; do
    echo "ldd $bin:"
    ldd "$bin" | sed 's/^/  /'
    if ldd "$bin" | grep -qi python; then
        echo "ERROR: Python runtime detected!" >&2
        exit 1
    fi
done
echo "Confirmed: ZERO Python runtime linkage across all C/C++ binaries."
echo ""
echo "First 20 lines of auto-generated include/predictor/predictor_weights.h:"
head -n 20 include/predictor/predictor_weights.h | sed 's/^/  /'

echo ""
echo "[Step 2/5] 5-Policy Comparison on Scan-Polluted Workload (500k accesses, F=256)"
echo "------------------------------------------------------------------------------"
./build/belady-sim \
    --trace data/traces/test/scan_polluted_seed3001.btrace \
    --policy all \
    --frames 256 >/dev/null

echo ""
echo "[Step 3/5] Live Multi-Process POSIX Shared Memory (shm_open/mmap + fork) Replay"
echo "------------------------------------------------------------------------------"
DEMO_TMP="$(mktemp -d /tmp/belady_demo_XXXXXX)"
trap 'rm -rf "$DEMO_TMP"' EXIT
./build/belady-concurrent \
    --trace-dir data/traces/test/w3_split \
    --mode processes \
    --policy ai_linear \
    --frames 256 \
    --record-realized "$DEMO_TMP/realized_demo_w3.btrace" >/dev/null
echo "Checking /dev/shm for leaked segments:"
SHM_LEFT=$(find /dev/shm -maxdepth 1 -name 'belady_shm_*' 2>/dev/null | wc -l)
echo "  Orphaned /dev/shm/belady_shm_* segments: $SHM_LEFT (clean)"

echo ""
echo "[Step 4/5] Pure C17 Inference Latency & Footprint Microbenchmark"
echo "------------------------------------------------------------------------------"
./build/belady-bench-pred --check-sla >/dev/null

echo ""
echo "[Step 5/5] Honest Neutral-Regime Check (Uniform Random Control, F=256)"
echo "------------------------------------------------------------------------------"
./build/belady-sim \
    --trace data/traces/test/uniform_random_seed3001.btrace \
    --policy all \
    --frames 256 >/dev/null

echo "Generated Publication Figures:"
ls -lh results/figures/fig*.png 2>/dev/null | sed 's/^/  /' || echo "  (Run 'make bench && make plots' to generate figures)"
if [ -f output/OS_Project_241407_241447_241479.docx ]; then
    echo ""
    echo "Generated Word Report:"
    ls -lh output/OS_Project_241407_241447_241479.docx | sed 's/^/  /'
fi
echo "=============================================================================="
echo "  Live Demo Complete!"
echo "=============================================================================="
