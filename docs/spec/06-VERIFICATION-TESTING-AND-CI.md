# SPEC-006: Verification, Testing, Sanitizer & CI Specification

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-006` |
| **Version** | `1.0.0` |
| **Depends On** | [SPEC.md](file:///home/spitfire/University/operating-systems/group-project/docs/SPEC.md), `SPEC-001` through `SPEC-005` |
| **Implemented By** | `tests/cpp/*`, `tests/python/*`, `tests/integration/*`, `CMakeLists.txt`, `Makefile`, `.github/workflows/ci.yml` |

---

## 1. Verification Philosophy

Every architectural invariant, mathematical claim, OS concurrency guarantee, and Python-to-C parity requirement in `SPEC-000` through `SPEC-005` MUST be enforced by automated, deterministic tests. No deliverable milestone is considered complete until all applicable verification gates pass with zero warnings and zero sanitizer findings.

---

## 2. Layer 1 — C/C++ Unit & Textbook Correctness Tests (`tests/cpp/`)

Implemented using GoogleTest (`CTest` runner) covering every core subsystem:

### 2.1 Binary Trace & Hash Tests (`test_trace_format.cpp`)
- Verify `sizeof(TraceHeader) == 64` and `sizeof(TraceRecord) == 32`.
- Verify round-trip write -> read -> FNV-1a checksum validation.
- Verify rejection (non-zero error return) on: bad magic, unsupported version, truncated payload, corrupted single byte (checksum mismatch), non-power-of-two `page_size`.
- Verify `SplitMix64` / `xoshiro256**` golden output vectors match reference values across hosts.

### 2.2 Textbook Page Replacement Exactness (`test_policies_exact.cpp`)
- **Belady's Anomaly Test (FIFO):** On classic sequence `[1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]`:
  - `FIFO(F=3)` MUST yield exactly **`9` page faults**.
  - `FIFO(F=4)` MUST yield exactly **`10` page faults** (proving authentic FIFO behavior).
- **Textbook LRU:** On `[7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2]` with `F=3`, `LRU` MUST yield exactly **`9` page faults**.
- **Textbook Belady's MIN:** On `[7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2]` with `F=3`, `Belady MIN` MUST yield exactly **`7` page faults**.
- **Textbook CLOCK:** On `[2, 3, 2, 1, 5, 2, 4, 5, 3, 2, 5, 2]` with `F=3`, verify exact step-by-step reference bit clearing, hand advancement, and fault count (`8` faults).
- **Belady MIN Hit Key-Update Regression Test:** Specifically construct a trace where a resident page is HIT and its next use moves to `∞` (farther than all other resident pages), verifying Belady MIN updates its max-heap key on hit and evicts that page next.

### 2.3 Demand-Paging & Frame Allocation Invariants (`test_vm_invariants.cpp`)
For every policy on any valid trace:
- `page_hits + page_faults == total_accesses`.
- `compulsory_faults == unique_pages_in_trace` (identical across all policies!).
- `compulsory_faults + capacity_faults == page_faults`.
- In `global` mode: `evictions == (page_faults > F) ? (page_faults - F) : 0`.
- `dirty_writebacks <= evictions` (and `dirty_writebacks == 0` on read-only traces).
- In `local_equal` mode: `F < num_processes` cleanly exits with code `1`; per-process faults are completely isolated (mutating PID 1's trace cannot change PID 0's fault count!).
- In `AI-Guided` RRIP policy: internal debug assertion validates after every step that every resident `frame_id` appears in **exactly one** bucket `0..7` and bucket list lengths sum to `resident_count`.

---

## 3. Layer 2 — Mathematical Property & Generalization Tests

### 3.1 Oracle Optimality Property (`test_oracle_optimality.cpp`)
Run across `50` diverse traces (small random sequences, cyclic thrashing loops, scan-polluted traces, multi-PID traces) and capacities `F ∈ {1, 2, 4, 8, 32, 128}`:
$$\forall P \in \{\text{FIFO}, \text{LRU}, \text{CLOCK}, \text{AI-Linear}, \text{AI-Tree}\}: \quad \text{Faults}(\text{Belady MIN}) \le \text{Faults}(P)$$
Any violation is a critical P0 bug.

### 3.2 LRU Stack Inclusion Property (`test_lru_inclusion.cpp`)
Across `30` randomized traces and capacities `F = 1 .. 32`:
$$\text{Faults}_{\text{LRU}}(F + 1) \le \text{Faults}_{\text{LRU}}(F)$$

### 3.3 Bit-Exact Determinism (`test_determinism.sh`)
- Running `belady-tracegen` twice with `--seed 3001` produces identical SHA-256 file hashes.
- Running `belady-sim --policy all` twice produces identical fault counts, hit rates, evictions, dirty writebacks, and gap-closed percentages (`0` numeric drift).

---

## 4. Layer 3 — Python ↔ C Bit-Exact Cross-Language Parity (`test_parity.cpp` & `test_python_pipeline.py`)

Eliminating train/serve skew is mandatory for production ML-in-systems:

1. **Belady Oracle Cross-Verification (`pytest`):**
   - Generate a `50,000`-record trace (Workloads 1, 2, and 3).
   - Run Python `oracle_labeler.py` and C++ `belady-sim --policy belady`.
   - Assert **`faults_python == faults_cpp`** and **`hit_vector_python == hit_vector_cpp`** at every single index `0 .. 49,999`!
2. **Feature Extraction & Inference Golden Parity (`test_parity_golden`):**
   - `python/belady_ml/export_c.py` writes `tests/golden/parity_vectors.bin` containing `100,000` sequential accesses with Python-computed `FeatureInput` fields, Q16.16 linear score `acc_q16`, `linear_label`, and `tree_label`.
   - C++ test `test_parity_golden` runs the exact same trace through C `FeatureTracker` + `predictor_predict_linear` + `predictor_predict_tree`.
   - Assert **0 mismatches out of 100,000** (`100.000%` exact match on every feature field, Q16.16 accumulator, and predicted class)!
3. **Quantization Drift Gate Test (`pytest`):**
   - Inject synthetic weight perturbation in a unit test to verify `export_c.py` detects drift `> 0.5%` and automatically flips `PREDICTOR_DEFAULT_BACKEND_ID` to `1` (`PREDICTOR_BACKEND_TREE`).

---

## 5. Layer 4 — POSIX IPC, Concurrency & Memory Safety Verification

### 5.1 Ring Buffer Stress Test (`test_shm_ring.cpp`)
- Tests `ShmRingBuffer` with `P ∈ {1, 2, 4, 8}` producer threads and `fork()`ed child processes, batch sizes `{1, 7, 32, 128}`, and `100,000` total records.
- Asserts:
  - `ring->total_enqueued == ring->total_dequeued == 100000`.
  - Per-PID ordered sequence received by consumer is **100% identical** (no dropped, duplicated, corrupted, or intra-PID reordered records).
  - Clean `SIGINT`/`SIGTERM` shutdown terminates within `< 2 s` without deadlock.

### 5.2 `/dev/shm` Leak Audit (`tests/integration/test_shm_cleanup.sh`)
- Captures baseline `ls /dev/shm/belady_shm_* 2>/dev/null`.
- Runs `belady-concurrent` in both `--mode threads` and `--mode processes` (normal exit AND interrupted mid-run via `kill -TERM`).
- Asserts **zero remaining `/dev/shm/belady_shm_*` entries** afterward.

### 5.3 Sanitizer & Valgrind Matrix

| Build Preset | Compiler Flags | Target Suite | Pass Criterion |
| :--- | :--- | :--- | :--- |
| **ASan + UBSan** | `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer` | All `tests/cpp/*` + CLI smoke tests | `0` errors, `0` leaks, `0` UB |
| **TSan** | `-O1 -g -fsanitize=thread -fno-omit-frame-pointer` | `test_shm_ring` + `belady-concurrent --mode threads` | `0` data races, `0` lock-order inversions |
| **Valgrind** | `RelWithDebInfo` under `valgrind --leak-check=full --show-leak-kinds=all --error-exitcode=1` | `belady-sim --policy all`, `belady-tracegen`, `belady-bench-pred` | `0` definitely/indirectly lost bytes, `0` invalid reads/writes |

### 5.4 Zero-Python-Runtime & Footprint Audit (`tests/integration/test_binary_audit.sh`)
Automated shell verification on compiled Release binaries:
```bash
for bin in build/belady-sim build/belady-concurrent build/belady-bench-pred; do
    ! ldd "$bin" | grep -qi python
    ! nm -u "$bin" | grep -qE ' Py_|PyObject|Py_Initialize'
done
```
And verify static model footprint `<= 16,384 bytes` via `belady-bench-pred --check-sla`.

---

## 6. Layer 5 — Performance & AI Effectiveness Regression Gates

Executed on `Release` (`-O3`) build after model training and export:

| Gate ID | Command / Subject | Acceptance Threshold |
| :--- | :--- | :--- |
| `PERF-01` | `belady-bench-pred` (`AI-Linear` Q16.16) | `p50 <= 0.50 μs`, `p99 <= 1.50 μs` |
| `PERF-02` | `belady-bench-pred` (`AI-Tree` fallback) | `p50 <= 0.50 μs`, `p99 <= 1.50 μs` |
| `PERF-03` | `belady-sim --policy ai_linear` (`500k` trace) | Throughput `>= 1.0 × 10⁶ accesses/sec` |
| `EFF-01` | Workload 1 (`scan_polluted`, `F=256`, test seed `3001`) | `GapClosed(AI-Linear) >= 40.0%` |
| `EFF-02` | Workload 2 (`strided_matrix`, `F=256`, test seed `3001`) | `GapClosed(AI-Linear) >= 30.0%` |
| `EFF-03` | Workload 3 (`multiproc_mixed`, `F=256`, realized trace) | `GapClosed(AI-Linear) >= 30.0%` |
| `EFF-04` | Control (`uniform_random`, `F=256`, test seed `3001`) | `Faults(AI-Linear) <= 1.03 * Faults(LRU)` (no collapse on neutral regime) |

---

## 7. Build Automation (`Makefile`) & CI Pipeline Blueprint

### 7.1 Standard `Makefile` Targets

| Target | Action |
| :--- | :--- |
| `make build` | Configure & build `Release` CMake targets (`belady-tracegen`, `belady-sim`, `belady-concurrent`, `belady-bench-pred`) |
| `make traces` | Generate all deterministic train (`1001..1005`), val (`2001..2003`), and test (`3001..3005`) `.btrace` workloads |
| `make train` | Run Python Belady labeler, fit linear + tree models, run quantization drift gate, export C headers & golden parity vectors |
| `make test` | Run all CTest C/C++ unit/parity tests + `pytest` Python tests + binary zero-Python audit |
| `make sanitizers` | Build & run `ASan+UBSan` and `TSan` CMake presets |
| `make bench` | Execute full Experiment 1–4 benchmark matrix (`SPEC-005`) into `results/raw/` |
| `make plots` | Generate publication-grade `fig1..fig4.{png,pdf}` into `results/figures/` |
| `make demo` | Run the scripted 3-minute live Ubuntu demo (`SPEC-005` § 6) |
| `make verify-all` | Full end-to-end clean verification (`traces -> train -> build -> test -> sanitizers -> bench -> plots`) |

### 7.2 Continuous Integration Workflow (`.github/workflows/ci.yml`)

CI runs on `ubuntu-24.04` for every push and pull request with 4 parallel jobs:
1. **`build-and-unit-tests`:** CMake Release build, `ctest --output-on-failure`, `test_binary_audit.sh`, `test_shm_cleanup.sh`.
2. **`sanitizers`:** CMake `ASanUBSan` + `TSan` presets running full C++ and POSIX IPC stress suites.
3. **`python-ml-and-parity`:** `pytest`, train on lightweight CI traces, export C headers, recompile C++, and execute `test_parity_golden` (`0` mismatches required) + `PERF-01/02` & `EFF-01..04` gates.
4. **`docs-and-lint`:** `clang-format --dry-run --Werror`, `ruff`/`flake8` check on `python/belady_ml/`.
