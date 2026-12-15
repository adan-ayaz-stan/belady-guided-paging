# SPEC-007: Diagnostics, Overhead Profiling, Feature Ablations & Real Capture Specification

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-007` |
| **Version** | `1.0.0` |
| **Triggered By** | [critique/1.md](file:///home/spitfire/University/operating-systems/group-project/docs/critique/1.md) (Audit Issues 2, 3, 5, § 4A, § 4C, § 5, § 6) |
| **Depends On** | [SPEC.md](file:///home/spitfire/University/operating-systems/group-project/docs/SPEC.md), `SPEC-001`, `SPEC-002`, `SPEC-004`, `SPEC-005` |
| **Implemented By** | `python/belady_ml/{train,run_benchmarks,plot_results}.py`, `src/apps/{bench_predictor_main.c,real_workload_probe.c}`, `tests/python/test_critique_remediation.py` |

---

## 1. Purpose

An independent technical audit ([docs/critique/1.md](file:///home/spitfire/University/operating-systems/group-project/docs/critique/1.md)) identified five high-impact empirical and instrumentation gaps between the strength of our C/C++ implementation and the strength of the experimental evidence reported:

1. **Incomplete Classifier Metrics:** Validation accuracy (`92.7%`) and aggregate F1 (`0.952`) alone do not show class imbalance, majority-class baseline, confusion matrix, or per-class precision/recall for the critical `CACHE_AVERSE (0)` eviction class.
2. **Unexplained Throughput vs. Inference Latency Gap:** Pure C inference takes `3.1 ns`, yet end-to-end `AI-Linear` simulator throughput (`14.4 M/s`) is roughly half that of `LRU` (`29.5 M/s`). A stage-by-stage timing breakdown (base VM engine vs. feature extraction vs. C inference vs. RRIP buckets) + full hardware/compiler environment capture is required.
3. **Missing Quantitative Real-Linux Capture Results:** Workload 5 (`Real Linux Capture`) was introduced in the workload table but omitted from quantitative evaluation tables.
4. **Unverified Hypotheses for Model Divergence & Unseen-PC Generalization:** `AI-Linear` beats `AI-Tree` on Strided Matrix (`+30.9%` vs. `+17.2%`), whereas `AI-Tree` beats `AI-Linear` on Unseen-PC Scan-Polluted (`+88.7%` vs. `+29.3%`). Quantitative weight-group importance, tree Gini importance, and a structural-only linear ablation are required to *prove* why.
5. **Missing Quantitative Writeback & Fairness Metrics:** Dirty writeback reductions and multi-process fairness were discussed qualitatively without exact counts, percentage reductions, or a formal fairness metric (Jain's Fairness Index & per-PID fault ratios).

This specification defines exact, reproducible code, data schemas, and verification tests to close all five gaps.

---

## 2. CRIT-01: Full Classifier Evaluation Diagnostics (`train.py`)

`python/belady_ml/train.py` MUST emit a comprehensive diagnostic file `data/models/classification_report.json` alongside `quantization_report.json`, covering both `AI-Linear (Q16.16)` and `AI-Tree`:

### 2.1 Mandatory Fields in `data/models/classification_report.json`

| Field | Exact Definition |
| :--- | :--- |
| `class_distribution.train` / `.val` | Exact counts & percentages of `CACHE_AVERSE (0)` and `CACHE_FRIENDLY (1)` overall and broken down by capacity `F ∈ {128, 256, 512}`. |
| `majority_class_baseline` | `majority_class` (`1` or `0`), `val_accuracy` (e.g., `~75.3%`), and `val_macro_f1` of a trivial constant predictor — anchoring `AI-Linear` and `AI-Tree` accuracy gains explicitly above baseline. |
| `models.<name>.confusion_matrix` | Exact 2×2 counts `{"tn": int, "fp": int, "fn": int, "tp": int}` where class `0 = CACHE_AVERSE` (negative) and class `1 = CACHE_FRIENDLY` (positive). |
| `models.<name>.per_class` | Separate `precision`, `recall`, `f1`, and `support` for **both** `cache_averse` (class `0`) and `cache_friendly` (class `1`). |
| `models.<name>.summary` | `accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`, and `specificity` (`TN / (TN + FP)`, i.e., true eviction-identification rate!). |
| `leakage_audit` | Machine-checked assertions recording: `uses_region_hint = false`, `train_seeds_disjoint_from_val_test = true`, `features_strictly_causal = true`, `tail_guard_excluded = true`. |

---

## 3. CRIT-02: Stage-by-Stage Replacement Latency Breakdown & Environment Capture

### 3.1 Pure C/C++ Stage Breakdown Microbenchmark (`belady-bench-pred --breakdown`)

To scientifically explain why `AI-Linear` runs at `~14.4 M accesses/sec` (`~69 ns/access`) compared to `LRU` at `~29.5 M accesses/sec` (`~34 ns/access`) despite `~3.1 ns` pure inference latency, `src/apps/bench_predictor_main.c` (or a dedicated `--breakdown` mode in `belady-sim` / `belady-bench-pred`) MUST time four isolated operations over `500,000` real trace accesses (`data/traces/test/scan_polluted_seed3001.btrace`, `F = 256`, `5` repetitions, median & mean reported in `ns/access`):

1. **`base_vm_lru_ns`**: Full `LRU` end-to-end per-access time (`T_wall(LRU) / N`) — covers page-table hash lookup, frame/dirty update, and `O(1)` LRU list touch.
2. **`feature_extraction_ns`**: Isolated `feature_tracker_extract_and_update(...)` per-access time over the exact same `500,000` trace records (measures the `4*F` shadow hash lookup, shadow LRU list relink, SplitMix64 mixing, and per-PC table update!).
3. **`inference_linear_ns` / `inference_tree_ns`**: Pure C `predictor_predict_linear` / `predictor_predict_tree` per-access time (`~3.1 ns` / `~10.2 ns`).
4. **`ai_total_ns` & `rrip_and_overhead_ns`**: Full `AI-Linear` / `AI-Tree` end-to-end per-access time (`T_wall(AI) / N`), plus derived RRIP 8-bucket management & call overhead:
   $$\text{rrip\_and\_overhead\_ns} = \max\big(0,\; \text{ai\_total\_ns} - \text{base\_vm\_lru\_ns} - \text{feature\_extraction\_ns} - \text{inference\_ns}\big)$$

Saved to `results/raw/latency_breakdown.json`.

### 3.2 Reproducibility Environment Metadata (`results/raw/environment_meta.json`)

`run_benchmarks.py` MUST automatically capture and write `results/raw/environment_meta.json`:
- `cpu_model` (parsed from `/proc/cpuinfo` `model name`)
- `cpu_cores` (`os.cpu_count()`)
- `total_ram_gib` (parsed from `/proc/meminfo`)
- `os_release` (parsed from `/etc/os-release` `PRETTY_NAME`)
- `kernel_release` (`uname -r`)
- `compiler_version` (`g++ --version | head -n 1`)
- `compiler_flags` (`-std=c++17/-std=c17 -O3 -DNDEBUG`)
- `python_version`, `numpy_version`, `sklearn_version`, `matplotlib_version`
- `bench_methodology`: warmup iterations, timing windows, calls per window, clock source (`CLOCK_MONOTONIC_RAW`), measured timer median floor (`ns`).

---

## 4. CRIT-03: Quantitative Real Linux Memory Capture Evaluation (`exp5_real_capture.json`)

To close Critique Issue 5 completely and transparently:

### 4.1 Real-Execution Capture Mechanism (`belady-real-probe` + `capture_adapter.py`)
1. **Primary Mode (when `valgrind` is installed on Ubuntu VMware):**
   ```bash
   valgrind --tool=lackey --trace-mem=yes ./build/belady-real-probe 2> data/traces/test/raw_real_capture.txt
   ```
   Converted via `python -m belady_ml.capture_adapter --format lackey --input data/traces/test/raw_real_capture.txt --output data/traces/test/real_linux_capture.btrace --max-records 250000`.
2. **Self-Contained Instrumented Execution Mode (when `valgrind` is unavailable, e.g. WSL2 / headless CI):**
   Extend `src/apps/real_workload_probe.c` with `--emit-lackey <path>` so the real compiled `x86_64` binary logs its **authentic runtime Linux heap virtual addresses** (`(uintptr_t)&hot_buf[idx]`, `(uintptr_t)&scan_buf[idx]` allocated via `calloc`) and **actual compiled `x86_64` code addresses** (via GCC label-as-value `(uintptr_t)&&site_hot_load`, `(uintptr_t)&&site_hot_store`, `(uintptr_t)&&site_scan_load`) in exact Valgrind Lackey `I / L / S` format!
   - The raw file is then converted through the exact same `capture_adapter.py --format lackey` pipeline into `data/traces/test/real_linux_capture.btrace` (`WORKLOAD_LINUX_CAPTURED`, `BTRACE_FLAG_CAPTURED`).
   - `exp5_real_capture.json` MUST explicitly record `"capture_method": "valgrind_lackey"` OR `"capture_method": "self_instrumented_real_probe"` along with exact event semantics (data loads `L`, data stores `S`, preceding instruction pointer `I`, page size `4096 B`) so the report states the exact capture method with 100% honesty!

### 4.2 Quantitative Benchmark Sweep (`exp5_real_capture.json`)
- Run `belady-sim --trace data/traces/test/real_linux_capture.btrace --policy all --frames F` for `F ∈ {32, 64, 128, 256}`.
- Report total accesses, unique virtual pages, page faults, hit rate (%), dirty writebacks, and LRU-to-Oracle gap closed (%) for all 6 policies (`FIFO`, `CLOCK`, `LRU`, `AI-Linear`, `AI-Tree`, `Belady MIN`).

---

## 5. CRIT-04: Unseen-PC Feature Importance & Model-Divergence Ablation (`exp3_feature_ablation.json`)

To provide direct experimental proof for *why* `AI-Tree` outperforms `AI-Linear` on Unseen PCs (`+88.7%` vs. `+29.3%`) while `AI-Linear` outperforms `AI-Tree` on Strided Matrix (`+30.9%` vs. `+17.2%`):

1. **Weight-Group Mass Analysis (`AI-Linear`):**
   Compute L1 norm, L2 norm, and percentage of total L1 weight mass across the 10 feature groups of `PREDICTOR_WEIGHTS_Q16`:
   - **Identity/Hash Groups:** `pc_bucket` (`[0..255]`), `region_bucket` (`[256..383]`), `pc_stride_cross` (`[421..484]`).
   - **Structural/General Groups:** `stride_class`, `stride_streak_bucket`, `recency_bucket`, `page_hit_bucket`, `pc_hit_octile`, `op_is_write`, `is_hit`.
2. **Gini Feature Importance (`AI-Tree`):**
   Extract exact `tree_clf.feature_importances_` over the 7 structural features (`stride_class`, `stride_streak_bucket`, `recency_bucket`, `page_hit_bucket`, `pc_hit_octile`, `op_is_write`, `is_hit`).
3. **Controlled Structural-Only Linear Ablation (`AI-Linear-StructOnly`):**
   Evaluate a Python-emulated / zeroed-PC-hash linear model (training Logistic Regression on **only** the 7 structural feature groups, omitting `pc_bucket`, `region_bucket`, `pc_stride_cross` — OR testing via zeroing the hash-group weights) on validation & unseen-PC traces, measuring validation F1 and simulated gap closed on `scan_polluted` (seen vs. unseen PCs) and `strided_matrix`!
   - Expected quantitative proof:
     - Adding PC-hashed weights boosts **Strided Matrix** (where different loop PCs have different strides/reuse), explaining `AI-Linear > AI-Tree` on known binaries.
     - Dropping PC-hashed weights eliminates sensitivity to shifted PC hashes, explaining why `AI-Tree` retains `~88.7%` gap closure on unseen PCs while `AI-Linear` drops from `80.7%` to `29.3%`!

Saved to `results/raw/exp3_feature_ablation.json`.

---

## 6. CRIT-05: Dirty Writebacks & Multi-Process Fairness Metrics

### 6.1 Dirty Writeback Summary
Extend `exp1_summary.json` (already collecting `dirty_writebacks_mean` / `_std`) and compute explicit `% writeback reduction vs. LRU` at `F = 256` across all workloads:
$$\text{WritebackReduction}(\text{AI}) = 100 \times \frac{\text{WB}_{\text{LRU}} - \text{WB}_{\text{AI}}}{\text{WB}_{\text{LRU}}}$$

### 6.2 Quantitative Fairness Audit (`exp2_multiproc_ipc.json`)
Add a `fairness_audit` section for Workload 3 (`F = 256`, realized POSIX SHM multi-process trace, `global` vs. `local_equal`) computing for each policy `P ∈ {LRU, AI-Linear, AI-Tree, Belady MIN}`:
1. **Per-PID Fault Rate (%) & Hit Rate (%)** for PIDs `0, 1, 2, 3`.
2. **Per-PID Fault Ratio vs. LRU:** $R_p = \text{Faults}_P(p) / \text{Faults}_{\text{LRU}}(p)$ (values `< 1.0` mean improvement; `≈ 1.0` means no starvation/degradation; `> 1.05` flags potential starvation!).
3. **Jain's Fairness Index** over per-PID relative hit-rate ratios (and raw per-PID hit rates):
   $$J(x_1, \dots, x_n) = \frac{\left(\sum_{i=1}^n x_i\right)^2}{n \sum_{i=1}^n x_i^2} \in \left[\frac{1}{n}, 1\right]$$
   showing concretely that `AI-Linear` slashes faults for PIDs `0`, `2`, and `3` (`64–90%` fewer faults!) while keeping PID `1` (the bulk scanner) at `R_1 ≈ 1.00` (zero starvation compared to LRU!).

---

## 7. New Diagnostic Figure (`fig5_overhead_and_ablation.{png,pdf}`) & Architecture Diagram (`fig0_architecture.{png,pdf}`)

Extend `python/belady_ml/plot_results.py` to generate two additional clean 300 DPI PNG + vector PDF figures:
1. **`fig0_architecture.{png,pdf}`:** Clean vector system architecture diagram showing the complete end-to-end flow: Trace Generator / Real Capture -> `.btrace` -> Offline Python Belady MIN Labeler & Trainer -> Exported C Headers (`predictor_weights.h`, `predictor_tree.h`) -> Zero-Runtime C/C++ User-Space Simulator & POSIX SHM Concurrent Runner.
2. **`fig5_overhead_and_ablation.{png,pdf}`:** Two-panel diagnostic chart:
   - **(a) Stacked Per-Access Time Breakdown (`ns/access`):** Comparing `LRU` vs. `AI-Linear` vs. `AI-Tree` split into Base VM Engine, Feature Extraction, Pure C Inference, and RRIP Bucket Overhead — visually answering Critique § 4C!
   - **(b) Feature Group Importance & Generalization:** Showing `AI-Linear` weight mass (PC/Region hashes vs. Structural features) alongside `AI-Tree` Gini importances — visually answering Critique § 5/6!
