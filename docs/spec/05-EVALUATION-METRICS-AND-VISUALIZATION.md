# SPEC-005: Evaluation Metrics, Experimental Matrix, Visualization & Demo Specification

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-005` |
| **Version** | `1.0.0` |
| **Depends On** | [SPEC.md](file:///home/spitfire/University/operating-systems/group-project/docs/SPEC.md), [SPEC-001](file:///home/spitfire/University/operating-systems/group-project/docs/spec/01-TRACE-FORMAT-AND-WORKLOADS.md), [SPEC-002](file:///home/spitfire/University/operating-systems/group-project/docs/spec/02-VM-SIMULATOR-AND-POLICIES.md), [SPEC-004](file:///home/spitfire/University/operating-systems/group-project/docs/spec/04-AI-PIPELINE-AND-C-PREDICTOR.md) |
| **Implemented By** | `python/belady_ml/run_benchmarks.py`, `python/belady_ml/plot_results.py`, `src/apps/bench_predictor_main.c`, `docs/report/` |

---

## 1. Purpose

This specification defines exact mathematical formulas for every evaluation metric, the full experimental matrix, publication-grade visualization standards, the 5-page report structure, and the reproducible live demo protocol.

---

## 2. Normative Metric Definitions

Let $N$ be the number of evaluated memory references (after optional warmup), $F_{\text{pol}}$ be the total page faults incurred by policy $\text{pol}$, and $H_{\text{pol}} = N - F_{\text{pol}}$ be total page hits.

### 2.1 Page Fault Count & Breakdown
- **Total Page Faults:** $F_{\text{pol}} = F_{\text{compulsory}} + F_{\text{capacity,pol}}$.
- **Fault Rate (%):** $\text{FaultRate}(\text{pol}) = 100 \times \frac{F_{\text{pol}}}{N}$.

### 2.2 Hit Rate (%)
$$\text{HitRate}(\text{pol}) = 100 \times \frac{H_{\text{pol}}}{N} = 100 \times \left(1 - \frac{F_{\text{pol}}}{N}\right)$$

### 2.3 LRU-to-Oracle Gap Closed (%)
Measures what percentage of the theoretically achievable fault reduction beyond LRU is captured by policy $P$ (e.g., `ai_linear` or `ai_tree`):

$$\text{GapClosed}(P) = \begin{cases} 100 \times \dfrac{F_{\text{LRU}} - F_{P}}{F_{\text{LRU}} - F_{\text{MIN}}} & \text{if } F_{\text{LRU}} > F_{\text{MIN}} \\[10pt] \texttt{null} \; (\text{N/A}) & \text{if } F_{\text{LRU}} = F_{\text{MIN}} \end{cases}$$

**Interpretation Rules:**
- `+100%` means $P$ matches Belady's Optimal `MIN`.
- `0%` means $P$ matches `LRU`.
- Negative values (`< 0%`) mean $P$ incurred more faults than `LRU` — MUST NEVER be clamped to zero; MUST be reported honestly in tables and figures (especially for the `uniform_random` neutral regime).

### 2.4 C Inference Latency ($\mu\text{s}$)

Because a single Q16.16 linear prediction executes in `~20–80 ns`, measuring individual calls naively with `clock_gettime()` suffers from syscall/vDSO timer floor overhead (`~15–25 ns`). Therefore, latency MUST be measured via **two complementary methods**:

1. **Pure C Microbenchmark (`belady-bench-pred`, `src/apps/bench_predictor_main.c`):**
   - Pre-loads `100,000` realistic `FeatureInput` structs into a contiguous array.
   - Performs `50,000` warmup predictions (discarded).
   - Measures `B = 10,000` windows of `K = 100` back-to-back predictions per `clock_gettime(CLOCK_MONOTONIC_RAW)` pair, accumulating a volatile sink (`volatile uint32_t sink`) to prevent dead-code elimination (`-O3`), dividing each window elapsed time by `K` to obtain per-prediction latency in nanoseconds / microseconds!
   - Also measures null-loop timer overhead and reports: **mean, p50 (median), p95, p99** in microseconds ($\mu\text{s}$) for both `PREDICTOR_BACKEND_LINEAR` and `PREDICTOR_BACKEND_TREE`.
2. **End-to-End In-Simulator Overhead (`belady-sim --measure-latency`):**
   - Computes exact wall-clock throughput (`accesses/sec`) and amortized per-access AI overhead:
     $$\Delta t_{\text{AI}} = \frac{T_{\text{wall}}(\text{AI}) - T_{\text{wall}}(\text{LRU})}{N} \quad (\mu\text{s/access})$$

### 2.5 Auxiliary OS & Systems Metrics
- **Dirty Writebacks:** Count of evicted dirty pages.
- **Model Static Footprint (Bytes):** `sizeof(PREDICTOR_WEIGHTS_Q16) + 8` and compiled `.text` size of `predictor_predict_tree`.
- **Simulation Throughput:** `N / wall_seconds` (`M accesses/sec`).
- **IPC Synchronization Metrics (Workload 3 Live):** `producer_wait_events`, `consumer_wait_events`, total POSIX SHM round-trip time.

---

## 3. Experimental Sweep Matrix (`run_benchmarks.py`)

All reported test numbers MUST come exclusively from **held-out test seeds** (`3001..3005`, never used in training or validation).

### 3.1 Experiment 1 — Primary Capacity Sweep (4 Workloads × 5 Capacities × 5 Seeds × 6 Policies)
- **Workloads:** `scan_polluted`, `strided_matrix`, `multiproc_mixed` (realized concurrent `.btrace`), `uniform_random` (neutral control).
- **Frame Counts:** `F ∈ {64, 128, 256, 384, 512}`.
- **Policies:** `fifo`, `lru`, `clock`, `belady`, `ai_linear`, `ai_tree`.
- **Allocation Mode:** `global`.
- **Seeds:** `3001, 3002, 3003, 3004, 3005` (report mean ± standard deviation across 5 seeds).

### 3.2 Experiment 2 — Frame Allocation & Concurrent IPC Study (Workload 3)
- Runs `belady-concurrent` in both `--mode threads` (`pthreads` + SHM) and `--mode processes` (`fork` + SHM) across `F ∈ {128, 256, 512}`.
- Captures realized interleaved traces and compares `global` vs. `local_equal` frame allocation across all policies, plus **per-PID fault breakdown** (demonstrating that AI-Guided global allocation protects PID 0 hot DB pages from PID 1 bulk scanner without statically starving PID 2 or PID 3).

### 3.3 Experiment 3 — Generalization, Ablation & Real Linux Trace
1. **Cross-PC Generalization:** Evaluate `ai_linear` and `ai_tree` on test traces generated with `--pc-offset 0x10000 --vaddr-offset 0x05000000` (unseen PCs and unseen regions), quantifying contribution of structural features (`stride`, `recency`, `hit_count`) vs. PC-indexed hashing.
2. **Honest Neutral Regime Audit:** Dedicated table row & plot panel for `uniform_random`, verifying AI degradation vs. LRU remains `<= 3%` and explaining theoretically why no causal online policy beats LRU on i.i.d. uniform references.
3. **Real Linux Captured Trace (`valgrind --tool=lackey`):** Run 6-policy evaluation on the captured `.btrace` from `real_workload_probe.c` (`SPEC-001` § 6.2).

### 3.4 Experiment 4 — Pure C Inference Latency & Footprint Microbenchmark
- Runs `belady-bench-pred` on Release (`-O3`) build (CPU frequency governor noted in metadata) and writes `results/raw/latency_bench.json`.

---

## 4. Publication-Grade Visualization Specification (`plot_results.py`)

All figures MUST be generated deterministically by `python/belady_ml/plot_results.py` reading solely from `results/raw/*.json` and saved to `results/figures/` in both **300 DPI PNG** (for slides/demo) and **vector PDF** (for 5-page LaTeX report).

### 4.1 Global Styling Rules
- **Colorblind-Safe Palette (Okabe-Ito):**
  - `FIFO`: `#999999` (slate gray, dashed `--`, marker `s`)
  - `CLOCK`: `#E69F00` (amber, dash-dot `-.`, marker `^`)
  - `LRU`: `#0072B2` (blue, solid `-`, marker `o`)
  - `AI-Linear (Q16.16)`: `#D55E00` (vermilion, solid `-`, linewidth `2.4`, marker `D`)
  - `AI-Tree (Fallback)`: `#CC79A7` (reddish-purple, dotted `:`, marker `v`)
  - `Belady MIN (Oracle)`: `#009E73` (bluish-green, solid `-`, linewidth `2.4`, marker `*`)
- **Typography:** Sans-serif (`DejaVu Sans`), title `12pt bold`, axis labels `10pt`, ticks `9pt`, legend `9pt`. Light horizontal gridlines (`alpha=0.3`), top & right spines removed.
- **Error Bars:** Shaded `± 1 SD` bands on line plots and `± 1 SD` error bars on bar charts across the 5 test seeds.

### 4.2 Required Figures (4-Way Evaluation Suite)

| Figure ID | Output File | Chart Type & Content |
| :--- | :--- | :--- |
| **Fig. 1** | `fig1_faults_capacity_sweep.{png,pdf}` | `2×2` small-multiples line plots (one per workload: Scan-Polluted, Strided Matrix, Multi-Process Mixed, Uniform Random Control). X-axis: Physical Frames `F ∈ {64..512}`. Y-axis: Hit Rate (%) (or Page Faults in thousands). All 6 policies plotted with `±1 SD` bands. |
| **Fig. 2** | `fig2_gap_closed_summary.{png,pdf}` | Grouped bar chart of **LRU-to-Oracle Gap Closed (%)** at representative capacity (`F = 256`) across all 4 workloads + Real Captured Trace, comparing `CLOCK`, `AI-Linear`, and `AI-Tree`, with horizontal `0%` (LRU baseline) and `100%` (Oracle) reference lines and value annotations on bars. |
| **Fig. 3** | `fig3_multiproc_ipc_breakdown.{png,pdf}` | Two-panel figure for Workload 3 (`F = 256`): **(a)** Stacked/grouped per-PID page fault comparison (PID 0 Hot DB, PID 1 Bulk Scanner, PID 2 Strided Matrix, PID 3 Phase Shifter) under `LRU`, `AI-Linear`, and `Belady MIN`; **(b)** Global vs. Local-Equal frame allocation comparison. |
| **Fig. 4** | `fig4_latency_and_overhead.{png,pdf}` | Two-panel systems-overhead figure: **(a)** C inference latency bar/percentile plot (`p50`, `p95`, `p99` in $\mu\text{s}$) for `AI-Linear (Q16.16)` vs. `AI-Tree (If-Else)` vs. `0.50 μs` SLA dashed line; **(b)** Simulator throughput (`M accesses/sec`) across all 6 policies + static memory footprint annotation. |

---

## 5. Living Final Word Report Specification (`output/OS_Project_241407_241447_241479.docx`)

Per [PROJECT_REQUIREMENTS.md](file:///home/spitfire/University/operating-systems/group-project/docs/PROJECT_REQUIREMENTS.md) § 6, the final written report MUST be a polished Word document (`output/OS_Project_241407_241447_241479.docx`) of approximately **5 body pages** (excluding the preserved Page 1 university title page), maintained **side-by-side** throughout implementation rather than written after the fact.

### 5.1 Cover Page Preservation, Writing Tone & Reproducible Build Rule
- **Student-Friendly Writing Tone:** Although the underlying C/C++ and Python codebase is production-grade, the Word report MUST be written in **clear, simple, undergraduate student language** — explaining *what* the project does, *why* each OS/AI part is needed, and *what the results show* using textbook OS terminology, without bogging down the reader in low-level implementation minutiae (e.g., omit PRNG math, byte-packing/cache-line details, checksum algorithms, or sanitizer jargon unless directly relevant).
- The untouched Page 1 cover template is stored at `docs/report/template_cover.docx`.
- `python/belady_ml/build_report.py` (invoked via `make report` using the local `uv` venv `python/.venv`) MUST load `docs/report/template_cover.docx`, preserve the entire cover table, university logo, page borders, page break, and footer section properties **byte/element intact**, strip only the placeholder text `"Start writing here.."`, and emit the body sections, tables, and figures starting cleanly on Page 2.
- All numeric metrics in tables MUST be pulled automatically from verified artifacts in `results/raw/*.json` once available.

### 5.2 Required Rubric Sections & Page Budget (Body Pages 2–6)

| Body Page | Section | Required Content (`PROJECT_REQUIREMENTS.md` § 6) |
| :---: | :--- | :--- |
| **Page 1 (Cover)** | **Title Page (Untouched)** | Preserved verbatim from `docs/report/template_cover.docx` (Air University header, project title, Roll Nos. `241407`, `241447`, `241479`). |
| **Page 2** | **1. Problem Statement & Motivation**<br/>**2. System Design & Workload Architecture** | Fixed heuristics vs. Belady MIN; Hawkeye inspiration; architecture overview; `.btrace` binary format, deterministic PRNG, Workloads 1–3 + Uniform Random control + Linux capture adapter. |
| **Page 3** | **3. OS Core Implementation (C/C++17)** | Demand-paging engine, Page/Frame tables, Global vs. Local-Equal allocation, `FIFO`/`LRU`/`CLOCK`/`Belady MIN` & Hawkeye 3-bit RRIP, POSIX `shm_open`/`mmap` + `pthreads` MPSC ring buffer, realized trace capture. |
| **Page 4** | **4. Lightweight AI Component & C Export** | Offline exact Belady hindsight labeler + tail guard, 4 bit-exact integer feature families, Q16.16 fixed-point linear inference (`10` additions, `< 2 KiB`), zero-Python runtime verification, quantization drift gate & deterministic C Decision Tree fallback. |
| **Page 5** | **5. Experiments & Results** | Experimental methodology (Ubuntu LTS, 5 held-out test seeds, capacity sweep `F ∈ {64..512}`, real capture), embedded **Figures 1–4**, and summary quantitative comparison table (Faults, Hit Rate %, Gap Closed %, C Latency $\mu\text{s}$). |
| **Page 6** | **6. Discussion & Limitations**<br/>**7. Ethics & Responsible Systems AI**<br/>**8. Individual Contribution Statements**<br/>**9. References** | Honest analysis of where AI helps (scan-polluted & strided workloads) vs. where it does not (Uniform Random neutral regime & Cross-PC ablation); ethics paragraph (bias/fairness in multi-process memory starvation, transparency/determinism, reproducibility); one contribution paragraph per member (Yumnah Abdul Quddous `241407`, Adan Ayaz `241447`, Ahmad Jawad `241479`); academic references (Belady 1966; Jain & Lin, Hawkeye ISCA 2016; Silberschatz OS Concepts). |

### 5.3 Spec-by-Spec Incremental Update Contract

Every SPEC implementation PR/milestone MUST update `python/belady_ml/build_report.py` and regenerate `output/OS_Project_241407_241447_241479.docx` via `make report`:

| Completed SPEC | Report Sections Populated / Finalized |
| :--- | :--- |
| **`SPEC-001`** | Initial document scaffold preserving Page 1 cover; Sections 1, 2 (Binary `.btrace`, PRNG, Workloads 1–4, Linux Capture Adapter), Sections 7–9 drafts, and verified SPEC-001 test summary. |
| **`SPEC-002`** | Section 3.1–3.2 (Demand-Paging VM Engine, Global/Local allocation, FIFO/LRU/CLOCK/Belady MIN implementation & verified textbook/optimality invariants). |
| **`SPEC-003`** | Section 3.3 (POSIX `shm_open`/`mmap` + `pthreads`/`fork` MPSC ring buffer, synchronization invariants, signal-safe cleanup, realized interleaving capture). |
| **`SPEC-004`** | Section 4 (Belady hindsight labeler, bit-exact integer features, Q16.16 linear & C Decision Tree export, quantization drift report, 100k-vector Python↔C parity). |
| **`SPEC-005`** | Section 5 & Section 6 (Auto-populated tables from `results/raw/*.json`, embedded 300 DPI `fig1..fig4.png`, neutral-regime & cross-PC discussion). |
| **`SPEC-006`** | Final verification audit table (ASan/UBSan/TSan, zero-Python `ldd` proof, latency SLA proof), polish to tight ~5 body pages, finalize individual contribution paragraphs. |

---

## 6. Live Demo & Presentation Runbook (7–10 Minutes, `make demo`)

The live demonstration (Dec 09 – Dec 16, 2026) MUST execute completely offline on an Ubuntu 22.04/24.04 VM in **under 3 minutes** via a single scripted entry point (`make demo`):

1. **Step 1 — Zero-Python Verification (10 s):** Run `ldd build/belady-sim` proving zero Python linkage, and display `include/predictor/predictor_weights.h` head showing native Q16.16 C weights.
2. **Step 2 — Reproducible Trace & 5-Policy Comparison (30 s):** Run `belady-sim --trace data/traces/test/scan_polluted_seed3001.btrace --policy all --frames 256` printing a live colorized side-by-side table (`FIFO`, `LRU`, `CLOCK`, `AI-Linear`, `AI-Tree`, `Belady MIN`) with fault counts, hit rate %, and LRU-to-Oracle gap closed %.
3. **Step 3 — Live POSIX Shared Memory & `pthreads` Replay (30 s):** Run `belady-concurrent --trace-dir data/traces/test/w3_split --mode processes --frames 256 --policy ai_linear --record-realized /tmp/demo_w3.btrace` showing real multi-process POSIX `shm_open`/`mmap` telemetry (`producer_wait_events`, zero leaked `/dev/shm` segments via `ls /dev/shm`).
4. **Step 4 — Pure C Inference Latency Microbenchmark (20 s):** Run `build/belady-bench-pred` live showing sub-microsecond p50/p95/p99 latency.
5. **Step 5 — Honest Neutral-Regime Check & Plots (30 s):** Run `belady-sim` on `uniform_random` showing bounded graceful degradation, and open generated `results/figures/fig1..fig4.png`.
