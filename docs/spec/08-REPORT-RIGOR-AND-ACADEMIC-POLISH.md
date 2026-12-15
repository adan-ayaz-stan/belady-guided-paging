# SPEC-008: Report Scientific Rigor, Terminology & Academic Polish Specification

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-008` |
| **Version** | `1.0.0` |
| **Triggered By** | [critique/1.md](file:///home/spitfire/University/operating-systems/group-project/docs/critique/1.md) (Full 11-Item Revision Checklist + Section 5 Table + Section 6–7 Recommendations) |
| **Depends On** | [SPEC-005](file:///home/spitfire/University/operating-systems/group-project/docs/spec/05-EVALUATION-METRICS-AND-VISUALIZATION.md), [SPEC-007](file:///home/spitfire/University/operating-systems/group-project/docs/spec/07-DIAGNOSTICS-ABLATIONS-AND-REAL-CAPTURE.md) |
| **Implemented By** | `python/belady_ml/build_report.py`, `tests/python/test_critique_remediation.py`, `output/OS_Project_241407_241447_241479.docx` |

---

## 1. Purpose & Writing Tone Balance

The technical audit in [docs/critique/1.md](file:///home/spitfire/University/operating-systems/group-project/docs/critique/1.md) rated our report `8/10` overall (`9/10` concept & OS implementation, `6/10` technical rigor, `7/10` experimental methodology) and listed **11 concrete fixes** required to raise the report to submission-ready academic rigor.

**Core Design Principle:** Every single technical gap MUST be resolved with full factual precision, real measurements, clear pseudocode, and honest scope boundaries — **while preserving the clear, approachable undergraduate student writing tone** (`SPEC-005` § 5.1) and **keeping Page 1 (university title page from `docs/report/template_cover.docx`) byte-for-byte untouched**.

---

## 2. Complete 11-Item Revision Checklist Traceability Matrix

| # | Priority | Critique Requirement ([critique/1.md](file:///home/spitfire/University/operating-systems/group-project/docs/critique/1.md) § 8) | Normative Resolution in `build_report.py` |
| :---: | :---: | :--- | :--- |
| `R-01` | **Critical** | Clarify that this is a **user-space OS simulator**, NOT a Linux kernel modification. | Explicitly state in Abstract, Section 1, and Section 3.1 that `belady-sim` is a **user-space C++17 virtual-memory and page-replacement simulator** modeling OS behavior; explicitly state it does NOT modify Linux kernel `kswapd`, intercept hardware MMU traps, or evict real physical kernel pages. |
| `R-02` | **Critical** | Precisely define AI training labels and demonstrate zero future-information leakage. | Section 4.1 adds exact definition of one sample (a single page-access event at step `t`), clean mathematical + pseudocode label formula, how multi-capacity labels (`F ∈ {128, 256, 512}`) are combined, causal feature guarantee (only `step <= t` history, never `region_hint`), and disjoint train/val/test seeds & shifted addresses. |
| `R-03` | **Critical** | Add confusion matrix, per-class precision/recall/F1, class distribution, and majority-class baseline. | Section 4.3 embeds **Table: Classifier Validation Quality** pulled directly from `data/models/classification_report.json` (`SPEC-007` § 2), highlighting `CACHE_AVERSE (class 0)` precision/recall alongside the ~75.3% majority-class baseline and clarifying that 0% Python↔C disagreement measures implementation parity, not accuracy. |
| `R-04` | **Critical** | Include quantitative results for Real Linux Captures (or explain exclusion). | Section 5.2 embeds **Table: Real Linux Capture Evaluation** pulled from `results/raw/exp5_real_capture.json` (`SPEC-007` § 4) across `F ∈ {32, 64, 128, 256}` and explicitly documents the exact capture method, recorded events (`I/L/S`), and virtual address reconstruction. |
| `R-05` | **High** | Investigate the throughput overhead of `AI-Linear` (`14.4M/s`) & `AI-Tree` (`14.7M/s`) vs. `LRU` (`29.5M/s`) despite `3.1 ns` inference. | Section 5.4 + Section 6.1 embed `fig5_overhead_and_ablation.png` Panel (a) and exact per-access stage breakdown (`results/raw/latency_breakdown.json`, `SPEC-007` § 3.1): Base VM (`~34 ns`), Feature Extraction (`~25–30 ns`), Pure C Inference (`3.1 ns`), and RRIP buckets, proving feature tracking (not inference) accounts for the throughput difference. |
| `R-06` | **High** | Clarify the custom **RRIP-inspired** policy and its exact eviction mechanics. | Rename throughout from "RRIP" to **"AI-Guided RRIP-Inspired Priority Policy (8-Level Aging)"**, explain adaptation from hardware CPU caches (Hawkeye/RRIP [2, 3]) to fully-associative virtual memory paging, and include clean **Algorithm 1 pseudocode** covering insertion, hit updates, periodic aging, and victim selection. |
| `R-07` | **High** | Add dirty writeback counts and percentage reductions to support the discussion. | Section 5.1 adds **Table: Dirty Page Writeback Reductions** (exact writeback counts for `LRU`, `AI-Linear`, `AI-Tree`, `Belady MIN` + exact `% reduction vs. LRU` across all workloads at `F = 256`). |
| `R-08` | **High** | Explain unseen-PC generalization results (`AI-Tree +88.7%` vs. `AI-Linear +29.3%`) and Strided Matrix divergence (`AI-Linear +30.9%` vs. `AI-Tree +17.2%`). | Section 6.1 + `fig5_overhead_and_ablation.png` Panel (b) present experimental evidence from `results/raw/exp3_feature_ablation.json` (`SPEC-007` § 5): `AI-Linear` weight-group mass, `AI-Tree` Gini feature importances, and the controlled `AI-Linear-StructOnly` ablation. |
| `R-09` | **Medium** | Add a system architecture diagram and algorithm pseudocode. | Section 2.1 embeds `fig0_architecture.png` (`SPEC-007` § 7); Section 3.1 embeds **Algorithm 1** (8-Level RRIP-Inspired Replacement); Section 4.1 embeds **Algorithm 2** (Belady Hindsight Label Generation). |
| `R-10` | **Medium** | Add an Abstract, Objectives, Limitations & Future Work. | Add **Abstract** right below the Page 2 title banner; add **1.1 Project Objectives**; add **6.1 Analysis of Model Behaviour and Performance Trade-offs** and **6.2 Limitations and Future Work**. |
| `R-11` | **Medium** | Improve inline citation placement and experimental reproducibility details. | Place explicit inline citations (`[1]` Belady, `[2]` Hawkeye, `[3]` RRIP, `[4]` Silberschatz, `[5]` POSIX, `[6]` scikit-learn, `[7]` Valgrind Lackey) next to every corresponding claim; add **Appendix A** with full 5-capacity results (`F = 64..512`) and Hardware/Compiler/Benchmark Reproducibility Table (`results/raw/environment_meta.json`). |

---

## 3. Additional Section-5 Minor Technical Corrections (All 9 Items from Critique § 5)

| Critique Item | Normative Fix Required in Report |
| :--- | :--- |
| **Workload parameters missing** | Expand Table 1 with exact working-set sizes, Zipf exponent (`α`), scan burst/period lengths, matrix strides, per-PID shares, and access counts (`500k` / `250k`). |
| **CPU cache vs. VM paging mixed** | Add an explicit 3-sentence note in Section 3.1 explaining how Hawkeye/RRIP (designed for set-associative CPU LLCs) is adapted to **fully-associative** virtual-memory page frames. |
| **3Cs fault classification (conflict faults)** | Explicitly define Compulsory, Capacity, and Conflict faults in Section 3.1, explaining that **conflict faults are 0** in our simulator because demand-paged RAM is fully associative (any virtual page maps to any physical frame). |
| **How multi-capacity labels (`128, 256, 512`) are combined** | Explicitly state in Section 4.1 that each training trace is labeled separately at `F = 128, 256, 512` (so a page's label reflects its reuse relative to that `F`), recency is normalized by `F` (`gap * 4 / F`), and capped slices are concatenated into one capacity-general training dataset. |
| **Only 256-frame averages in main table** | Keep the crisp `F = 256` summary table in Section 5.1 AND include **Appendix A (Table A1)** reporting exact mean fault counts and hit rates across **all five capacities** (`64, 128, 256, 384, 512`). |
| **Clarify `235–247 ms` concurrent runner wall time** | Explicitly specify in Section 5.3 that this wall-clock duration measures the **entire end-to-end concurrent execution** (4 forked OS child processes reading pre-generated `.btrace` files, pushing 500,000 records through the POSIX SHM ring buffer, consumer VM simulation with `AI-Linear`, and writing the realized `.btrace` file to disk—excluding offline trace generation). |
| **Clarify concurrent production vs. concurrent page replacement** | State explicitly in Section 3.2 that producer processes generate/stream memory accesses concurrently through POSIX SHM while a single synchronized simulator consumer processes them sequentially, and saving the realized interleaving enables fair offline comparison across policies. |
| **Soften Uniform Random claim** | Use exact defensible phrasing: *"Under this uniform-random workload, the learned predictor provides no meaningful improvement over LRU because the workload offers little exploitable locality (while Belady's MIN still achieves fewer faults via future knowledge)."* |
| **Quantitative fairness metric in Ethics** | Embed **Table: Multi-Process Fairness Audit** in Section 7 reporting per-PID fault rate (%), hit rate (%), fault ratio vs. LRU ($R_p$), and **Jain's Fairness Index** from `results/raw/exp2_multiproc_ipc.json` (`SPEC-007` § 6.2). |

---

## 4. Updated Report Document Structure (`output/OS_Project_241407_241447_241479.docx`)

```text
Page 1   : Untouched Air University Cover Page (byte-for-byte from docs/report/template_cover.docx)
Page 2+  :
  Banner : Title & Course Metadata
  Abstract
  1. Problem Statement & Objectives
     1.1 Project Objectives
  2. System Design and Workloads
     2.1 User-Space Architecture Overview (+ Fig. 0: Architecture Diagram)
     2.2 Memory Trace Format & Reproducible Workload Suite (+ Table 1 with exact parameters)
  3. OS Core Implementation (User-Space C/C++17 Simulator on Ubuntu)
     3.1 Demand Paging, Fault Classification (3Cs), Frame Allocation & 5 Policies
         (+ Algorithm 1: 8-Level RRIP-Inspired Priority Policy Pseudocode)
     3.2 Concurrent Trace Production & Recorded Replay (POSIX SHM + pthreads/fork)
  4. Lightweight AI Component and C Predictor
     4.1 Exact Belady Hindsight Labeling, Time Horizon & Anti-Leakage (+ Algorithm 2)
     4.2 Causal Online Features & Zero-Runtime C Export (Q16.16 Linear + Tree Fallback)
     4.3 Classifier Validation Quality (+ Table 2: Class Dist., Majority Baseline, Confusion Matrix, Per-Class P/R/F1)
  5. Experiments and Quantitative Results
     5.1 Capacity Sweep & Dirty Writeback Results (+ Table 3: F=256 Summary, Table 4: Dirty Writebacks, Fig. 1, Fig. 2)
     5.2 Real Linux Capture Results (+ Table 5: Real Linux Capture Evaluation + Capture Methodology)
     5.3 Multi-Process Concurrent Replay & Frame Allocation (+ Fig. 3)
     5.4 C Inference Latency & Stage-by-Stage Throughput Breakdown (+ Fig. 4)
  6. Discussion, Analysis and Limitations
     6.1 Analysis of Model Behaviour and Performance Trade-offs (+ Fig. 5: Overhead Breakdown & Feature Ablation)
     6.2 Limitations and Future Work
  7. Ethics, Fairness and Responsible Use of AI (+ Table 6: Multi-Process Fairness Audit & Jain's Index)
  8. Individual Contribution Statements
  9. References (Expanded with inline citations [1]–[7])
  Appendix A: Full Multi-Capacity Results (F = 64..512) & Hardware Reproducibility Environment
```

---

## 5. Automated Audit Verification (`tests/python/test_critique_remediation.py`)

A dedicated pytest suite MUST verify every single remediation automatically:
1. All new JSON diagnostic files exist and contain valid schemas:
   - `data/models/classification_report.json` (confusion matrices, `cache_averse` precision/recall, majority baseline)
   - `results/raw/latency_breakdown.json` (4-stage ns breakdown summing consistently)
   - `results/raw/environment_meta.json` (CPU, kernel, Ubuntu, GCC, Python versions)
   - `results/raw/exp5_real_capture.json` (real Linux capture across `F ∈ {32, 64, 128, 256}`)
   - `results/raw/exp3_feature_ablation.json` (Linear weight-group mass, Tree Gini importances, StructOnly ablation)
   - `results/raw/exp2_multiproc_ipc.json` (`fairness_audit` with Jain's Fairness Index & per-PID fault ratios)
2. All 6 figures (`fig0_architecture`, `fig1`..`fig5`) exist as non-empty PNG + PDF and are embedded inside `output/OS_Project_241407_241447_241479.docx` (`7` total media files: 1 cover logo + 6 figures).
3. Cover page (`doc.tables[0]._tbl.xml`) remains byte-for-byte identical to `docs/report/template_cover.docx`.
4. Text assertions confirm presence of: `Abstract`, `user-space`, `conflict faults`, `RRIP-inspired`, `Confusion Matrix` / `Cache-Averse`, `Real Linux Capture`, `Jain`, `6.1 Analysis of Model Behaviour`, `6.2 Limitations and Future Work`, `Appendix A`, and inline citations `[1]`..`[7]`.
5. Negative text assertions confirm absence of overclaims (e.g., `"no online algorithm can predict"` MUST NOT appear; `"Start writing here.."` and `"[To be "` MUST NOT appear).
