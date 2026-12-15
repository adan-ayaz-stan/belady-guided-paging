#!/usr/bin/env bash
# SPEC-006 § 5.2: Verify zero orphaned /dev/shm/belady_shm_* objects after normal and SIGTERM runs
set -euo pipefail

TMPDIR_TEST="$(mktemp -d /tmp/belady_shm_cleanup_XXXXXX)"
trap 'rm -rf "$TMPDIR_TEST"' EXIT

./build/belady-tracegen \
    --workload multiproc_mixed \
    --seed 3001 \
    --accesses 100000 \
    --split-by-pid \
    --output "$TMPDIR_TEST/w3_split" >/dev/null

check_shm_clean() {
    local count
    count=$(find /dev/shm -maxdepth 1 -name 'belady_shm_*' 2>/dev/null | wc -l)
    if [ "$count" -ne 0 ]; then
        echo "FAIL: Found $count orphaned /dev/shm/belady_shm_* segment(s)!" >&2
        ls -la /dev/shm/belady_shm_* >&2
        exit 1
    fi
}

check_shm_clean

# 1. Normal threads mode + realized trace capture
./build/belady-concurrent \
    --trace-dir "$TMPDIR_TEST/w3_split" \
    --mode threads \
    --policy ai_linear \
    --frames 256 \
    --record-realized "$TMPDIR_TEST/realized_threads.btrace" \
    --quiet >/dev/null
check_shm_clean

# 2. Normal forked processes mode + realized trace capture
./build/belady-concurrent \
    --trace-dir "$TMPDIR_TEST/w3_split" \
    --mode processes \
    --policy lru \
    --frames 256 \
    --record-realized "$TMPDIR_TEST/realized_procs.btrace" \
    --quiet >/dev/null
check_shm_clean

# 3. Interrupted mid-run with SIGTERM (must exit cleanly and leave zero /dev/shm objects)
./build/belady-concurrent \
    --trace-dir "$TMPDIR_TEST/w3_split" \
    --mode processes \
    --batch-size 1 \
    --policy ai_linear \
    --frames 256 \
    --quiet >/dev/null &
PID=$!
sleep 0.02
kill -TERM "$PID" 2>/dev/null || true
wait "$PID" 2>/dev/null || true
check_shm_clean

# 4. Zero-Python runtime linkage check on belady-concurrent
if ldd ./build/belady-concurrent | grep -qi python; then
    echo "FAIL: belady-concurrent linked against Python!" >&2
    exit 1
fi

echo "PASS: /dev/shm cleanup & zero-Python linkage verified for threads, processes, and SIGTERM."
