# Belady-Guided Page Replacement Simulator — Master Specification

| Field | Value |
| :--- | :--- |
| **Project Title** | Belady-Guided Page Replacement Simulator with Lightweight C Predictor |
| **Document ID** | `SPEC-000` (Master Index) |
| **Version** | `1.0.0` |
| **Status** | Production-Grade Engineering Specification |
| **Course** | CS 325 / CS 325L Operating Systems (BS Artificial Intelligence, Fall 2026) |
| **Instructor** | Sadia Quddus |
| **Team Members** | Adan Ayaz (`241447`), Yumnah Abdul Quddous (`241407`), Ahmad Jawad (`241479`) |
| **Source Proposal** | [PROPOSAL.md](file:///home/spitfire/University/operating-systems/group-project/docs/PROPOSAL.md) |
| **Course Rubric** | [PROJECT_REQUIREMENTS.md](file:///home/spitfire/University/operating-systems/group-project/docs/PROJECT_REQUIREMENTS.md) |
| **Living Report Deliverable** | [OS_Project_241407_241447_241479.docx](file:///home/spitfire/University/operating-systems/group-project/output/OS_Project_241407_241447_241479.docx) (built from untouched cover template `docs/report/template_cover.docx`) |
| **Target Platform** | Ubuntu 22.04 LTS / 24.04 LTS (`x86_64`, Linux kernel ≥ 5.15, VMware & WSL2 compatible) |

---

## 1. Executive Summary

Fixed page-replacement heuristics (FIFO, CLOCK, LRU) rely solely on backward-looking recency or arrival order. During sequential scans or strided memory traversals whose working footprint exceeds physical RAM, LRU suffers from **cache pollution**: streaming pages displace hot working-set pages, inducing avoidable capacity page faults. Belady's Optimal algorithm (`MIN`) minimizes page faults by evicting the page referenced farthest in the future, but requires clairvoyance and cannot execute online.

Inspired by **Hawkeye** (Jain & Lin, ISCA 2016), this system bridges offline hindsight and online systems execution:

1. **Offline Oracle Labeling (Python):** Executes exact Belady's `MIN` over reproducible memory traces to derive hindsight binary labels (`CACHE_FRIENDLY = 1` vs. `CACHE_AVERSE = 0`) for each memory reference.
2. **Offline Model Training & Export (Python):** Trains a lightweight quantized linear model (L2-regularized Logistic Regression / Averaged Perceptron) — with an automated fallback to a shallow Decision Tree (`max_depth <= 6`) — and exports deterministic C17 headers containing fixed-point weights or pure `if-else` decision logic.
3. **Online Demand-Paging Simulator (C/C++17):** Simulates virtual memory, page tables, frame allocation, and five replacement policies (`FIFO`, `LRU`, `CLOCK`, `MIN`, and `AI-Guided`) with **zero Python runtime dependency** during simulation.
4. **Concurrent Multi-Stream Execution (POSIX):** Drives multi-process / multi-threaded workloads through POSIX shared memory (`shm_open`, `mmap`) and `pthreads` synchronization, capturing realized interleaved traces for apples-to-apples oracle benchmarking.

---

## 2. Specification Document Suite

This specification is organized into nine normative documents. Terms `MUST`, `MUST NOT`, `SHOULD`, and `MAY` follow RFC 2119.

| Doc ID | File | Scope & Normative Ownership |
| :--- | :--- | :--- |
| `SPEC-000` | [SPEC.md](file:///home/spitfire/University/operating-systems/group-project/docs/SPEC.md) | System overview, architecture, repository layout, build system, SLAs, milestones. |
| `SPEC-001` | [01-TRACE-FORMAT-AND-WORKLOADS.md](file:///home/spitfire/University/operating-systems/group-project/docs/spec/01-TRACE-FORMAT-AND-WORKLOADS.md) | Binary/CSV trace schemas, PRNG determinism, mathematical specs of all workloads + Linux capture adapter. |
| `SPEC-002` | [02-VM-SIMULATOR-AND-POLICIES.md](file:///home/spitfire/University/operating-systems/group-project/docs/spec/02-VM-SIMULATOR-AND-POLICIES.md) | Virtual memory model, page/frame tables, demand paging, exact algorithms for FIFO, LRU, CLOCK, Belady's MIN, and AI-Guided RRIP-inspired policy, CLI & output schemas. |
| `SPEC-003` | [03-POSIX-IPC-AND-CONCURRENCY.md](file:///home/spitfire/University/operating-systems/group-project/docs/spec/03-POSIX-IPC-AND-CONCURRENCY.md) | POSIX shared memory (`shm_open`/`mmap`) ring buffer layout, `pthreads` producer-consumer lifecycle, synchronization invariants, signal-safe cleanup, deterministic interleaving capture. |
| `SPEC-004` | [04-AI-PIPELINE-AND-C-PREDICTOR.md](file:///home/spitfire/University/operating-systems/group-project/docs/spec/04-AI-PIPELINE-AND-C-PREDICTOR.md) | Exact Belady hindsight labeler, bit-exact feature extraction spec, Q16.16 fixed-point perceptron/logistic regression training, C header codegen, decision-tree fallback & drift gates. |
| `SPEC-005` | [05-EVALUATION-METRICS-AND-VISUALIZATION.md](file:///home/spitfire/University/operating-systems/group-project/docs/spec/05-EVALUATION-METRICS-AND-VISUALIZATION.md) | Formal metric definitions, experimental sweep matrix, benchmark runner, 4-way publication-grade plotting specs, living Word report & live demo runbook. |
| `SPEC-006` | [06-VERIFICATION-TESTING-AND-CI.md](file:///home/spitfire/University/operating-systems/group-project/docs/spec/06-VERIFICATION-TESTING-AND-CI.md) | Unit, invariant, Python↔C parity, sanitizer (ASan/UBSan/TSan/Valgrind), latency, and reproducibility verification suites + CI pipeline. |
| `SPEC-007` | [07-DIAGNOSTICS-ABLATIONS-AND-REAL-CAPTURE.md](file:///home/spitfire/University/operating-systems/group-project/docs/spec/07-DIAGNOSTICS-ABLATIONS-AND-REAL-CAPTURE.md) | Critique remediation (Engineering): per-class confusion matrix & majority baseline, 4-stage replacement latency breakdown, real Linux capture evaluation, unseen-PC feature ablation, dirty writeback & Jain fairness metrics, `fig0` & `fig5`. |
| `SPEC-008` | [08-REPORT-RIGOR-AND-ACADEMIC-POLISH.md](file:///home/spitfire/University/operating-systems/group-project/docs/spec/08-REPORT-RIGOR-AND-ACADEMIC-POLISH.md) | Critique remediation (Report Rigor): user-space simulator scoping, exact label & RRIP-inspired pseudocode, Abstract/Objectives/Limitations/Appendix A, inline citations, and automated 11-item audit verification while keeping student-friendly tone. |

---

## 3. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline Pipeline (Python 3: numpy, scikit-learn, matplotlib)"]
        TG["Trace Generators /<br/>Linux Capture Adapter"] --> TRACE[("Binary Trace Files<br/>.btrace")]
        TRACE --> LABEL["Belady MIN Hindsight<br/>Labeler & Feature Extractor"]
        LABEL --> TRAIN["Model Trainer<br/>(Logistic Reg / Perceptron<br/>+ Fallback Decision Tree)"]
        TRAIN --> EXPORT["Deterministic C Codegen<br/>& Parity Verifier"]
    end

    EXPORT --> HDR["include/predictor/<br/>predictor_weights.h<br/>predictor_tree.h"]

    subgraph Online["Online Runtime (C/C++17, Zero Python Dependency)"]
        HDR --> CPRED["C-Native Predictor<br/>(Q16.16 Fixed-Point /<br/>If-Else Tree)"]
        PROD["POSIX Producers<br/>(pthreads / Multi-Process)"] --> SHM["POSIX Shared Memory<br/>(shm_open + mmap Ring Buffer)"]
        SHM --> SIM["VM Demand-Paging Simulator<br/>(Page Table + Frame Table)"]
        TRACE --> SIM
        SIM --> POL["Policy Engine<br/>FIFO | LRU | CLOCK | MIN | AI-Guided"]
        POL <--> CPRED
    end

    SIM --> OUT[("Structured Metrics<br/>JSON / CSV")]
    OUT --> PLOT["Evaluation & 4-Way<br/>Graph Generator (matplotlib)"]
    PLOT --> REPORT["5-Page Report &<br/>Live Demo Dashboard"]
```

---

## 4. Canonical Repository Layout

All implementation code, generated headers, traces, tests, and evaluation artifacts MUST adhere to the following directory layout:

```text
group-project/
├── CMakeLists.txt                     # Top-level CMake (C17/C++17, sanitizers, CTest)
├── Makefile                           # Convenience wrapper targets (build, test, bench, demo)
├── docs/
│   ├── PROPOSAL.md                    # Approved course proposal
│   ├── SPEC.md                        # This master specification
│   ├── spec/
│   │   ├── 01-TRACE-FORMAT-AND-WORKLOADS.md
│   │   ├── 02-VM-SIMULATOR-AND-POLICIES.md
│   │   ├── 03-POSIX-IPC-AND-CONCURRENCY.md
│   │   ├── 04-AI-PIPELINE-AND-C-PREDICTOR.md
│   │   ├── 05-EVALUATION-METRICS-AND-VISUALIZATION.md
│   │   ├── 06-VERIFICATION-TESTING-AND-CI.md
│   │   ├── 07-DIAGNOSTICS-ABLATIONS-AND-REAL-CAPTURE.md
│   │   └── 08-REPORT-RIGOR-AND-ACADEMIC-POLISH.md
│   └── report/
│       └── template_cover.docx        # Untouched Page-1 university cover-page template
├── output/
│   └── OS_Project_241407_241447_241479.docx  # Living final Word report (updated with every SPEC)
├── include/
│   ├── common/
│   │   ├── trace_format.h             # Packed binary trace header & record structs (C/C++ shared)
│   │   ├── hash_utils.h               # Canonical SplitMix64 / FNV-1a hashes (bit-exact with Python)
│   │   └── timing.h                   # CLOCK_MONOTONIC_RAW latency measurement helpers
│   ├── vm/
│   │   ├── simulator.hpp              # Demand-paging engine, PageTable, FrameTable, Stats
│   │   ├── policy.hpp                 # Abstract ReplacementPolicy interface
│   │   ├── policy_fifo.hpp
│   │   ├── policy_lru.hpp
│   │   ├── policy_clock.hpp
│   │   ├── policy_belady.hpp
│   │   └── policy_ai.hpp              # Hawkeye-inspired 3-bit RRIP + feature tracker
│   ├── ipc/
│   │   ├── shm_ring.h                 # POSIX shm_open/mmap shared ring buffer ABI
│   │   └── concurrent_runner.hpp      # Multi-threaded / multi-process producer-consumer driver
│   └── predictor/
│       ├── features.h                 # Bit-exact C feature extraction & bucketing struct/APIs
│       ├── predictor.h                # Unified C predictor ABI (linear + tree fallback)
│       ├── predictor_weights.h        # AUTO-GENERATED Q16.16 linear weights
│       └── predictor_tree.h           # AUTO-GENERATED shallow decision tree C rules
├── src/
│   ├── common/
│   ├── vm/
│   ├── ipc/
│   ├── predictor/
│   └── apps/
│       ├── trace_gen_main.cpp         # CLI: belady-tracegen
│       ├── sim_main.cpp               # CLI: belady-sim
│       ├── concurrent_main.cpp        # CLI: belady-concurrent
│       └── bench_predictor_main.c     # CLI: belady-bench-pred (pure C microbenchmark)
├── python/
│   ├── pyproject.toml                 # Pinned Python 3.10+ dependencies
│   ├── requirements.txt
│   └── belady_ml/
│       ├── __init__.py
│       ├── trace_io.py                # Binary .btrace reader/writer matching trace_format.h
│       ├── oracle_labeler.py          # Exact Belady MIN hindsight labeler
│       ├── features.py                # Bit-exact mirror of include/predictor/features.h
│       ├── train.py                   # Model training, cross-validation, quantization
│       ├── export_c.py                # Deterministic C header emitter + drift verification
│       ├── capture_adapter.py         # Valgrind Lackey / perf trace converter to .btrace
│       ├── run_benchmarks.py          # Full experimental sweep harness
│       ├── plot_results.py            # 4-way publication-grade matplotlib figures
│       └── build_report.py            # Reproducible living .docx report builder (preserves Page 1)
├── tests/
│   ├── cpp/                           # GoogleTest / standalone C++17 & C17 unit/invariant tests
│   ├── python/                        # pytest suite (labeling, training, codegen, parity)
│   ├── integration/                   # End-to-end shell/Python scripts (SHM, CLI, demo)
│   └── golden/                        # Canonical golden vectors for Python <-> C bit-exact parity
├── data/
│   ├── traces/                        # Generated reproducible .btrace workloads (gitignored if >10MB)
│   └── models/                        # Trained artifacts, quantization reports, parity logs
└── results/
    ├── raw/                           # Simulator JSON/CSV outputs
    └── figures/                       # Generated PNG/PDF evaluation plots
```

---

## 5. Toolchain & Dependency Requirements

### 5.1 Native C/C++ Toolchain (Online Runtime)

| Component | Requirement | Notes |
| :--- | :--- | :--- |
| Compiler | `gcc` / `g++` ≥ 11.4 (Ubuntu 22.04) or ≥ 13.2 (Ubuntu 24.04) | `-std=c17` for C modules, `-std=c++17` for C++ modules |
| Build System | CMake ≥ 3.22 + Ninja/Make | Supports `Release`, `Debug`, `ASanUBSan`, `TSan` presets |
| POSIX Libraries | `glibc` (`-lpthread`, `-lrt`) | Required for `pthread_*`, `shm_open`, `shm_unlink`, `mmap`, `clock_gettime` |
| External C++ Deps | **Zero mandatory runtime deps**; GoogleTest (fetched or system `libgtest-dev`) for tests only | Simulator binary MUST dynamically link only standard C/C++ & POSIX libs (`ldd` verified) |
| Compiler Flags | `-Wall -Wextra -Wpedantic -Werror -Wshadow -Wconversion` (dev/CI), `-O3 -march=native` (release/bench) | No undefined behavior; strict warning cleanliness |

### 5.2 Offline Python Toolchain (Training, Evaluation, Plotting Only)

| Component | Version Constraint | Purpose |
| :--- | :--- | :--- |
| Python | `>= 3.10, < 3.13` | Offline ML pipeline & plotting |
| `numpy` | `>= 1.24, < 3.0` | Vectorized trace IO, fixed-point quantization checks |
| `scikit-learn` | `>= 1.3, < 2.0` | Logistic Regression, Perceptron, DecisionTreeClassifier, metrics |
| `matplotlib` | `>= 3.7, < 4.0` | Publication-grade 4-way comparison figures |
| `python-docx` | `>= 1.1, < 2.0` | Reproducible living `.docx` report generation preserving cover page |
| `pytest` | `>= 7.4` | Python unit & cross-language parity tests |

**Local Virtual Environment Policy (`uv`):** All Python packages MUST be installed strictly inside the project-local virtual environment (`python/.venv`, managed via `uv sync --project python` and executed via `uv run --project python ...`). Packages MUST NEVER be installed globally into system Python.

**Living Word Report Policy:** The final Word document (`output/OS_Project_241407_241447_241479.docx`) MUST be maintained side-by-side with implementation via `make report` (`python/belady_ml/build_report.py`). Every completed SPEC (`SPEC-001` through `SPEC-006`) MUST update its corresponding section(s) in the report while leaving Page 1 (the university title page from `docs/report/template_cover.docx`) completely untouched.

**Hard Architectural Invariant (Zero Python Runtime):** Neither `belady-sim`, `belady-concurrent`, nor `belady-bench-pred` MAY embed, invoke, link against, or shell out to Python (`libpython`, `popen`, `system`). This is enforced by automated `ldd` and binary-symbol checks in `SPEC-006`.

---

## 6. System-Level Non-Functional Requirements (SLAs)

| ID | Category | Requirement | Target / Threshold | Verification |
| :--- | :--- | :--- | :--- | :--- |
| `NFR-01` | **Inference Latency** | Single prediction latency in C (`predictor_predict`) on x86_64 Release build | Median (p50) ≤ `0.50 μs` (500 ns); p99 ≤ `1.50 μs` | `belady-bench-pred` (`SPEC-005`) |
| `NFR-02` | **Model Footprint** | Static RAM footprint of exported C predictor weights/rules | ≤ `16 KiB` (fits in L1d cache) | `sizeof` + ELF `.rodata` check (`SPEC-006`) |
| `NFR-03` | **Simulation Throughput** | Single-threaded simulator throughput (FIFO/LRU/CLOCK/AI) | ≥ `1.0 × 10⁶` accesses/sec on Release build | Benchmark harness (`SPEC-005`) |
| `NFR-04` | **Determinism** | Identical seed + trace + CLI args MUST yield bit-identical metrics | `0` delta across repeated runs | Determinism test (`SPEC-006`) |
| `NFR-05` | **Train/Serve Parity** | Feature extraction & quantized inference between Python and C | `100.0%` exact match (`0` mismatches on ≥ 100,000 golden vectors) | Cross-language parity suite (`SPEC-006`) |
| `NFR-06` | **Oracle Optimality** | Belady's MIN fault count vs. any other policy on identical single-sequence trace | `Faults(MIN) <= Faults(P)` for all `P` | Mathematical invariant test (`SPEC-006`) |
| `NFR-07` | **Memory & Thread Safety** | Clean execution under ASan, UBSan, TSan, and Valgrind | `0` leaks, `0` data races, `0` UB, `0` orphaned `/dev/shm` objects | CI sanitizer matrix (`SPEC-006`) |
| `NFR-08` | **AI Effectiveness** | LRU-to-Oracle gap closed on scan-polluted & strided workloads | ≥ `40%` gap closed on Workload 1; ≥ `30%` on Workload 2; neutral regimes reported honestly within ≤ `3%` regression on random traces | Evaluation suite (`SPEC-005`) |

---

## 7. Proposal Traceability Matrix

Every requirement in [PROPOSAL.md](file:///home/spitfire/University/operating-systems/group-project/docs/PROPOSAL.md) maps directly to normative sections across this specification suite:

| Proposal Element | Normative Specification Section(s) |
| :--- | :--- |
| Virtual memory, demand paging, page-fault handling, frame allocation | `SPEC-002` §§ 1–4 |
| Replacement policies: FIFO, LRU, CLOCK, Belady's MIN | `SPEC-002` §§ 5.1–5.4 |
| Hawkeye-inspired AI-Guided replacement (`cache-friendly` vs. `cache-averse`) | `SPEC-002` § 5.5, `SPEC-004` §§ 2–5 |
| Quantized perceptron / logistic regression exported directly to C (zero Python runtime) | `SPEC-004` §§ 4–6, `SPEC-006` § 5 |
| Shallow scikit-learn decision tree fallback exported as deterministic C `if-else` rules | `SPEC-004` § 5.3, § 7 |
| Features: page region/PC hash, address stride, recency rank, hit count | `SPEC-004` § 3 |
| Offline Python replay of Belady's MIN on synthetic & captured memory traces | `SPEC-001` § 6, `SPEC-004` § 2 |
| Workload 1: Scan-Polluted Working Set (Zipfian + sequential scans) | `SPEC-001` § 4.1 |
| Workload 2: Strided Matrix & Loop Accesses | `SPEC-001` § 4.2 |
| Workload 3: Multi-Process Mixed Trace (`pthreads` + `shm_open`/`mmap`) | `SPEC-001` § 4.3, `SPEC-003` §§ 1–6 |
| Random/neutral trace regime risk mitigation | `SPEC-001` § 4.4, `SPEC-005` § 3.3 |
| Metrics: page faults, hit rate (%), LRU-to-Oracle gap closed (%), C inference latency (μs) | `SPEC-005` § 2 |
| 4-way evaluation graphs, 5-page Word report (incl. Ethics & Individual Contributions), 7–10 min live demo | `SPEC-005` §§ 4–6 |

---

## 8. Milestones & Workstream Breakdown

### Milestone 1 — Midpoint Deliverable (Nov 24 – Dec 02, 2026)

**Exit Criteria (All MUST pass before Milestone 1 sign-off):**
- [ ] CMake/Make build compiles cleanly with `-Wall -Wextra -Werror` on Ubuntu 22.04/24.04.
- [ ] `belady-tracegen` generates reproducible `.btrace` files for Workloads 1, 2, 3, and Random Control (`SPEC-001`).
- [ ] `belady-sim` implements demand paging + `FIFO`, `LRU`, `CLOCK`, and exact `Belady MIN` (`SPEC-002`).
- [ ] `belady-concurrent` demonstrates live `pthreads` + `shm_open`/`mmap` replay with zero leaks/races (`SPEC-003`).
- [ ] All Milestone 1 unit & invariant tests pass (`Faults(MIN) <= Faults(LRU/FIFO/CLOCK)` across all seeds).

### Milestone 2 — Final Demo Deliverable (Dec 09 – Dec 16, 2026)

**Exit Criteria (All MUST pass before Final Demo):**
- [ ] Offline Python Belady hindsight labeler, feature extractor, model trainer, and C codegen operational (`SPEC-004`).
- [ ] Python ↔ C feature & inference parity test passes with `0` mismatches (`SPEC-006`).
- [ ] Quantization drift verified; fallback Decision Tree C export tested and switchable via CLI (`SPEC-004`).
- [ ] `AI-Guided` policy integrated into `belady-sim` and `belady-concurrent` with zero Python runtime dependency.
- [ ] Full benchmark sweep executed; 4-way publication-grade graphs generated (`SPEC-005`).
- [ ] 5-page final report completed and live terminal demo rehearsed end-to-end (`SPEC-005` §§ 5–6).

### Suggested Parallel Team Ownership

| Workstream | Primary Specs | Core Deliverables |
| :--- | :--- | :--- |
| **Track A: VM Core & Policies** | `SPEC-002`, `SPEC-006` | `belady-sim`, Page/Frame tables, FIFO/LRU/CLOCK/Belady MIN, AI-Guided RRIP policy, C++ unit tests |
| **Track B: Workloads & POSIX IPC** | `SPEC-001`, `SPEC-003` | `belady-tracegen`, `.btrace` binary I/O, `shm_open`/`mmap` ring buffer, `pthreads` concurrent runner, Linux capture adapter |
| **Track C: Offline AI, C Export & Eval** | `SPEC-004`, `SPEC-005` | Python Belady labeler, feature pipeline, quantized logistic/perceptron & tree exporter, `predictor.h`, benchmark harness, plots |

*(All three team members jointly own integration testing, the 5-page report, and live demo rehearsal.)*
