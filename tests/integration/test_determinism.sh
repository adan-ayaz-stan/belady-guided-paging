#!/usr/bin/env bash
# SPEC-006 § 3.3: Bit-exact determinism verification for tracegen and simulator
set -euo pipefail

TMPDIR_DET="$(mktemp -d /tmp/belady_det_XXXXXX)"
trap 'rm -rf "$TMPDIR_DET"' EXIT

# 1. Two tracegen invocations with identical seed MUST produce identical SHA-256 hashes
./build/belady-tracegen --workload scan_polluted --seed 3001 --accesses 50000 --output "$TMPDIR_DET/t1.btrace" >/dev/null
./build/belady-tracegen --workload scan_polluted --seed 3001 --accesses 50000 --output "$TMPDIR_DET/t2.btrace" >/dev/null

HASH1="$(sha256sum "$TMPDIR_DET/t1.btrace" | awk '{print $1}')"
HASH2="$(sha256sum "$TMPDIR_DET/t2.btrace" | awk '{print $1}')"
if [ "$HASH1" != "$HASH2" ]; then
    echo "FAIL: tracegen non-deterministic ($HASH1 != $HASH2)" >&2
    exit 1
fi

# 2. Two belady-sim --policy all runs MUST yield identical deterministic metrics
./build/belady-sim --trace "$TMPDIR_DET/t1.btrace" --policy all --frames 128 --quiet --output-json "$TMPDIR_DET/r1.json"
./build/belady-sim --trace "$TMPDIR_DET/t1.btrace" --policy all --frames 128 --quiet --output-json "$TMPDIR_DET/r2.json"

uv run --project python python -c '
import json, sys
r1 = json.loads(open(sys.argv[1]).read())
r2 = json.loads(open(sys.argv[2]).read())
for obj in (r1, r2):
    for item in obj["results"]:
        item.pop("sim_wall_time_ms", None)
        item.pop("throughput_accesses_per_sec", None)
assert r1 == r2, "Non-deterministic simulator output detected!"
' "$TMPDIR_DET/r1.json" "$TMPDIR_DET/r2.json"

echo "PASS: Bit-exact determinism verified for belady-tracegen (SHA-256) and belady-sim (all 6 policies)."
