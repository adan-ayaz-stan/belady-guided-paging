# Belady-Guided Page Replacement Simulator with Lightweight C Predictor

**CS 325 / CS 325L Operating Systems (BS Artificial Intelligence, Fall 2026) — Air University, Islamabad**  
**Team Members:** Yumnah Abdul Quddous (`241407`), Adan Ayaz (`241447`), Ahmad Jawad (`241479`)  
**Instructor:** Sadia Quddus

---

## Overview

Classical page replacement policies (`FIFO`, `CLOCK`, `LRU`) look only at past access history and suffer from cache pollution during sequential scans or repeating loops larger than RAM. Inspired by **Hawkeye** (Jain & Lin, ISCA 2016), this project runs **Belady's Optimal algorithm (`MIN`)** offline in Python to label memory accesses as `cache-friendly` or `cache-averse`, trains a lightweight fixed-point classifier (plus a shallow Decision Tree fallback), and exports deterministic C17 headers directly into our C/C++17 Ubuntu virtual memory simulator.

- **Zero Python runtime during simulation:** All online binaries (`belady-sim`, `belady-concurrent`, `belady-bench-pred`) link only standard C/C++ and POSIX libraries (`-lpthread -lrt`).
- **OS Core (`C/C++17` on Ubuntu):** Demand paging, page/frame tables, compulsory vs. capacity faults, dirty writebacks, global vs. local-equal frame allocation, 5 replacement policies (`FIFO`, `CLOCK`, `LRU`, `Belady MIN`, `AI-Guided RRIP`), and multi-process / multi-threaded replay over POSIX shared memory (`shm_open`, `ftruncate`, `mmap`, `shm_unlink`) and `pthreads`.
- **Lightweight C Predictor:** Q16.16 fixed-point linear model (`1,956 bytes`, `~3.1 ns` median latency, `0.000%` float-to-C disagreement, `0/100,000` Python↔C feature/inference mismatches) + deterministic C `if-else` Decision Tree fallback (`~10.2 ns`).

---

## Quickstart (Ubuntu 22.04 / 24.04 LTS)

### Prerequisites
- `gcc` / `g++` (C17/C++17), `make`
- `uv` (all Python packages install strictly into the local venv `python/.venv`)

### One-Time Local Python Setup
```bash
uv sync --project python --dev
```

### Build & Run
```bash
# 1. Build all C/C++17 Release binaries
make build

# 2. Generate reproducible train / validation / test .btrace workloads
make traces

# 3. Train offline Belady classifiers & export C headers (already pre-exported in include/predictor/)
make train && make build

# 4. Run full 4-experiment benchmark sweep & generate 4-way PNG/PDF plots
make bench && make plots

# 5. Regenerate the living Word report (preserving Page 1 cover)
make report

# 6. Run the scripted live terminal demo
make demo

# 7. Run all C++ unit tests, integration audits, Python parity tests, ASan/UBSan & TSan
make test && make sanitizers
```

---

## Key Verified Results (`F = 256` Frames, 5 Held-Out Test Seeds)

| Workload | LRU Faults | AI-Linear (Gap Closed) | AI-Tree (Gap Closed) | Belady MIN |
| :--- | :---: | :---: | :---: | :---: |
| **Scan-Polluted** (`500k`) | `71,599` | `58,667` (`+80.7%`) | `57,848` (`+85.8%`) | `55,580` |
| **Strided Matrix** (`500k`) | `277,451` | `238,770` (`+30.9%`) | `255,890` (`+17.2%`) | `152,154` |
| **Multi-Proc Mixed** (`500k`) | `263,653` | `181,885` (`+79.3%`) | `231,888` (`+30.8%`) | `160,541` |
| **Uniform Random** (`250k`, Control) | `187,559` | `187,512` (`+0.1%`, Neutral) | `187,572` (`-0.0%`, Neutral) | `98,307` |

- **C Prediction Latency:** `AI-Linear` `p50 = 0.0031 μs` (`3.1 ns`), `p99 = 0.0039 μs`, footprint `1,956 B`; `AI-Tree` `p50 = 0.0102 μs` (`10.2 ns`).
- **Simulator Throughput:** `14.4–32.9 million` accesses/sec in Release mode.

---

## Repository Structure

- `docs/` — Master [SPEC.md](docs/SPEC.md) and architecture/verification specifications (`docs/spec/01..08-*.md`).
- `include/` & `src/` — C17/C++17 trace I/O, workload generators, user-space VM simulator, 5 replacement policies, POSIX SHM ring buffer, concurrent runner, C predictor, and CLIs.
- `python/belady_ml/` — Offline Belady labeler, bit-exact features, trainer, C codegen, Linux capture adapter, benchmark harness, and plot generator.
- `tests/` — C++ unit/property/100k-parity tests, `/dev/shm` & zero-Python integration audits, and `pytest` suite.
- `scripts/` — Live Ubuntu terminal demonstration script (`scripts/run_demo.sh`).
- `results/figures/` — Generated 4-way + diagnostic PNG & PDF figures (`make bench && make plots`).
