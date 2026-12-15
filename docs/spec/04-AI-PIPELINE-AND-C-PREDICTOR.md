# SPEC-004: Offline Belady AI Pipeline & Zero-Runtime C Predictor Specification

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-004` |
| **Version** | `1.0.0` |
| **Depends On** | [SPEC.md](file:///home/spitfire/University/operating-systems/group-project/docs/SPEC.md), [SPEC-001](file:///home/spitfire/University/operating-systems/group-project/docs/spec/01-TRACE-FORMAT-AND-WORKLOADS.md), [SPEC-002](file:///home/spitfire/University/operating-systems/group-project/docs/spec/02-VM-SIMULATOR-AND-POLICIES.md) |
| **Implemented By** | `python/belady_ml/{oracle_labeler,features,train,export_c}.py`, `include/predictor/{features,predictor,predictor_weights,predictor_tree}.h`, `src/predictor/*.c` |

---

## 1. Architectural Overview & Core Guarantees

The AI pipeline converts offline Belady hindsight into a sub-microsecond, zero-dependency C17 classifier compiled directly into `belady-sim` and `belady-concurrent`:

1. **Zero Python Runtime at Inference:** All model parameters (Q16.16 linear weights and fallback decision-tree rules) are emitted as static `const` C17 headers at build/training time.
2. **100% Bit-Exact Train/Serve Parity:** Feature extraction uses strictly defined 64-bit unsigned integer hashing and integer bucketing identical in `python/belady_ml/features.py` and `src/predictor/features.c`. No floating-point feature math exists on the online path.
3. **Strict Anti-Leakage:** `region_hint` from `.btrace` MUST NEVER be read; training and validation traces use disjoint seeds and base-address shifts from test traces (`SPEC-001` § 5).
4. **Automated Quantization Drift Fallback:** If Q16.16 fixed-point quantization drifts beyond tolerance on validation data, the exporter automatically switches the default backend to the exported shallow Decision Tree (`if-else` C code).

---

## 2. Offline Belady's MIN Hindsight Labeler (`oracle_labeler.py`)

### 2.1 Exact Labeling Definition

Given a trace $T = (r_0, \dots, r_{N-1})$ and physical frame capacity $F$:

1. Precompute `next_use[t]` for every step $t \in [0, N-1]$ (`next_use[t] = ∞` if `(pid, vpn)` is never referenced again).
2. Simulate exact Belady's `MIN` at capacity $F$ (using identical victim tie-breaking to `SPEC-002` § 5.4: smallest `frame_id` among tied maximum `next_use`), recording `oracle_hit[t] ∈ {0, 1}` for each step $t$.
3. Assign hindsight binary target $y_t$ to access $t$:
   $$y_t = \begin{cases} 1 \; (\texttt{CACHE\_FRIENDLY}) & \text{if } \texttt{next\_use}[t] < N \text{ and } \texttt{oracle\_hit}[\texttt{next\_use}[t]] = 1 \\ 0 \; (\texttt{CACHE\_AVERSE}) & \text{otherwise} \end{cases}$$

**Semantic Meaning:** $y_t = 1$ if and only if retaining the page referenced at step $t$ actually yielded a page hit under Belady's Optimal algorithm at its next reference.

### 2.2 Right-Censoring Tail Guard

Accesses near the end of a finite trace artificially have `next_use[t] = ∞` even if they belong to the hot working set. To prevent label corruption:
- Samples with $t \ge N - \min(4F, \lfloor 0.10 N \rfloor)$ MUST be marked `valid_for_training = false` and excluded from model fitting and validation accuracy scoring.

### 2.3 Multi-Capacity Training Dataset

To ensure one compiled C model generalizes across frame capacities without retraining per `F`:
- Training traces (Workloads 1, 2, 3, and optional captured trace; seeds `1001..1005`) are labeled at capacities `F ∈ {128, 256, 512}`.
- Samples are balanced across workloads (capped at `200,000` labeled rows per workload-capacity slice via deterministic stratified subsampling) so no single workload dominates the loss function.

---

## 3. Bit-Exact Online Feature Specification (`features.h` ↔ `features.py`)

All four feature families mandated by `PROPOSAL.md` — **page region / PC hash**, **address stride**, **recency rank**, and **hit count** — MUST be extracted using **exact integer arithmetic** by a bounded-memory `FeatureTracker` (`O(F)` memory, `O(1)` time per access).

### 3.1 Canonical 64-Bit Hash Mixer (`include/common/hash_utils.h`)

Both C and Python MUST use the exact SplitMix64 avalanche function (masked to 64 bits in Python via `& 0xFFFFFFFFFFFFFFFF`):

```c
static inline uint64_t belady_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
```

### 3.2 Online `FeatureTracker` Bounded State

`FeatureTracker` maintains three fixed-capacity structures updated on every memory access (BEFORE eviction and AFTER feature extraction for the current access):

1. **Per-PC Table (`PC_TABLE_SIZE = 256` entries, direct-mapped by `pc_bucket`):**
   - `uint64_t last_vpn` (initialized to `UINT64_MAX`)
   - `int64_t  last_stride` (initialized to `INT64_MAX`)
   - `uint16_t stride_streak` (saturates at `255`)
   - `uint16_t pc_accesses` & `uint16_t pc_hits` (when `pc_accesses == 255`, right-shift both by `1` to maintain an exponentially decaying moving hit rate that adapts to phase shifts!)
2. **Bounded Page Shadow Table (capacity `S = 4 * F`, open-addressed or hash + FIFO/LRU eviction ring):**
   - Tracks recently seen `(pid, vpn)` entries:
     - `uint64_t last_step` (step index of previous reference)
     - `uint8_t  page_hits` (saturating hit count `[0..255]`)
   - Keeps memory overhead strictly `O(F)` (`<= 32 bytes * 4F`, e.g., `32 KiB` at `F = 256`).
3. **Capacity Parameter:** `uint32_t num_frames` (`F`).

### 3.3 Exact Feature Vector Extraction (`FeatureInput`)

Given `(rec, step, is_hit)` and current `FeatureTracker` state (prior to updating state with `rec`), compute:

| # | Field | Type / Range | Exact Formula (Bit-Exact in C & Python) |
| :--- | :--- | :--- | :--- |
| 1 | `pc_bucket` | `uint16_t` `[0..255]` | `(uint16_t)(belady_mix64(rec.pc) & 255ULL)` |
| 2 | `region_bucket` | `uint16_t` `[0..127]` | `region = vpn >> 6` (256 KiB region); `(uint16_t)(belady_mix64(((uint64_t)rec.pid << 48) ^ region) & 127ULL)` |
| 3 | `stride_class` | `uint8_t` `[0..8]` | Let `d = (entry.last_vpn == UINT64_MAX) ? INT64_MAX : (int64_t)vpn - (int64_t)entry.last_vpn`. Map: `0`: unknown (`INT64_MAX`); `1`: `d == 0`; `2`: `d == 1`; `3`: `d == -1`; `4`: `2 <= d <= 8`; `5`: `9 <= d <= 64`; `6`: `d > 64`; `7`: `-64 <= d <= -2`; `8`: `d < -64`. |
| 4 | `stride_streak_bucket` | `uint8_t` `[0..3]` | Let `next_streak = (d != INT64_MAX && d == entry.last_stride && d != 0) ? min(255, entry.stride_streak + 1) : 0`. Map: `0`: `0`; `1`: `1..2`; `2`: `3..7`; `3`: `>= 8`. |
| 5 | `recency_bucket` | `uint8_t` `[0..7]` | If `(pid, vpn)` not in Shadow Table -> `7` (cold/distant). Else let `gap = step - shadow.last_step`, `q = (gap * 4) / F`: `0`: `q == 0` (`< 0.25F`); `1`: `q == 1` (`< 0.5F`); `2`: `q in [2,3]` (`< F`); `3`: `q in [4,7]` (`< 2F`); `4`: `q in [8,11]` (`< 3F`); `5`: `q in [12,15]` (`< 4F`); `6`: `q >= 16` (`>= 4F`). |
| 6 | `page_hit_bucket` | `uint8_t` `[0..7]` | From `h = shadow_found ? shadow.page_hits : 0`: `0`: `0`; `1`: `1`; `2`: `2`; `3`: `3..4`; `4`: `5..8`; `5`: `9..16`; `6`: `17..32`; `7`: `>= 33`. |
| 7 | `pc_hit_octile` | `uint8_t` `[0..7]` | If `entry.pc_accesses == 0` -> `3` (neutral prior); else `(uint8_t)((entry.pc_hits * 7u) / entry.pc_accesses)`. |
| 8 | `op_is_write` | `uint8_t` `{0, 1}` | `(rec.op == MEM_OP_WRITE) ? 1 : 0` |
| 9 | `is_hit` | `uint8_t` `{0, 1}` | `1` if called from `on_hit`, `0` if called from `on_insert` |
| 10 | `pc_stride_cross` | `uint8_t` `[0..63]` | `(uint8_t)(belady_mix64(((uint64_t)pc_bucket << 8) ^ stride_class) & 63ULL)` |

**State Update Rule (immediately after extraction):**
- Update `PC_TABLE[pc_bucket]`: `last_vpn = vpn`, `last_stride = d`, `stride_streak = next_streak`, `pc_accesses++`, `pc_hits += is_hit` (if `pc_accesses >= 255`: `pc_accesses >>= 1; pc_hits >>= 1;`).
- Update Shadow Table for `(pid, vpn)`: `last_step = step`, `page_hits = min(255, page_hits + is_hit)` (insert if absent, evicting oldest entry if `size == 4 * F`).

### 3.4 Sparse Indicator Feature Map for Linear Model (`D = 487`)

Each `FeatureInput` activates at most **10 binary indicator indices** in a flat weight vector `W[487]`:

| Feature Group | Offset | Length | Active Index |
| :--- | :---: | :---: | :--- |
| `pc_bucket` | `0` | `256` | `0 + f.pc_bucket` |
| `region_bucket` | `256` | `128` | `256 + f.region_bucket` |
| `stride_class` | `384` | `9` | `384 + f.stride_class` |
| `stride_streak_bucket` | `393` | `4` | `393 + f.stride_streak_bucket` |
| `recency_bucket` | `397` | `8` | `397 + f.recency_bucket` |
| `page_hit_bucket` | `405` | `8` | `405 + f.page_hit_bucket` |
| `pc_hit_octile` | `413` | `8` | `413 + f.pc_hit_octile` |
| `pc_stride_cross` | `421` | `64` | `421 + f.pc_stride_cross` |
| `op_is_write` | `485` | `1` | active iff `f.op_is_write == 1` |
| `is_hit` | `486` | `1` | active iff `f.is_hit == 1` |

Total model parameter table size: `487 * 4 bytes + 8 bytes (bias & threshold) = 1,956 bytes` (`< 2 KiB`, completely L1-cache resident!).

---

## 4. Model Training & Quantization Specification (`train.py`)

### 4.1 Primary Model: Quantized Logistic Regression / Perceptron

- **Estimator:** `sklearn.linear_model.LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=500, class_weight="balanced", random_state=42)` trained over `scipy.sparse.csr_matrix` of the 487-dimensional indicator features.
  - Also supports `--model-type perceptron` (`SGDClassifier(loss="perceptron", penalty="l2", alpha=1e-4, average=True, random_state=42)`) for direct comparison in the ablation report.
- **Regularization & Weight Clipping:** After fitting, weights `w_i` and intercept `b` are clamped to `[-16.0, +16.0]` (note: L2 regularization naturally keeps weights in `[-5, +5]`).
- **Threshold Calibration:** Optimize classification decision threshold `τ` (logit threshold, default `0.0`, swept over `[-1.5, +1.5]` in steps of `0.05`) on the **validation set** to maximize simulated `LRU-to-Oracle gap closed (%)` (or validation F1 if fast sweep).
- **Q16.16 Fixed-Point Quantization:**
  - Scale factor `Q_SCALE = 65536` (`1 << 16`).
  - `w_q16[i] = (int32_t)np.rint(np.clip(w[i], -16.0, 16.0) * 65536.0)`
  - `bias_q16 = (int32_t)np.rint(np.clip(b, -16.0, 16.0) * 65536.0)`
  - `thresh_q16 = (int32_t)np.rint(np.clip(tau, -16.0, 16.0) * 65536.0)`
- **Overflow Safety Proof:**
  $$\left|\texttt{bias\_q16} + \sum_{k=1}^{10} \texttt{w\_q16}[i_k]\right| \le 11 \times (16 \times 65536) = 11{,}534{,}336 \ll 2^{31} - 1 = 2{,}147{,}483{,}647$$
  Signed 32-bit integer overflow is mathematically impossible.

### 4.2 Fallback Model: Shallow Decision Tree

Per `PROPOSAL.md` (*"If perceptron quantization drifts in C, fall back to a shallow scikit-learn decision tree exported as deterministic C if-else rules"*):

- **Estimator:** `sklearn.tree.DecisionTreeClassifier(max_depth=6, min_samples_leaf=256, class_weight="balanced", random_state=42)` trained directly on the compact integer feature vector:
  `X_tree = [stride_class, stride_streak_bucket, recency_bucket, page_hit_bucket, pc_hit_octile, op_is_write, is_hit, pc_bucket, region_bucket]` (9 integer columns).
- **Exact Integer Split Conversion:** Because every input feature $x_j$ is an integer, any `scikit-learn` float split threshold $x_j \le \theta$ is mathematically identical to the integer comparison $x_j \le \lfloor \theta \rfloor$ (`int(math.floor(threshold))`). Thus the exported C decision tree uses **100% integer comparisons** and achieves **0.000% float-to-C drift**.

---

## 5. C Predictor ABI & Exported Headers

### 5.1 Unified Public C17 API (`include/predictor/predictor.h`)

```c
#pragma once
#include <stdint.h>
#include "predictor/features.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PRED_CACHE_AVERSE   = 0,
    PRED_CACHE_FRIENDLY = 1
} PredictorLabel;

typedef enum {
    PREDICTOR_BACKEND_LINEAR = 0, /* Q16.16 quantized logistic/perceptron */
    PREDICTOR_BACKEND_TREE   = 1  /* Deterministic C if-else decision tree */
} PredictorBackend;

/* Primary quantized linear predictor: O(1), 10 integer additions, zero FP */
static inline PredictorLabel predictor_predict_linear(const FeatureInput* f);

/* Fallback shallow decision tree predictor: O(max_depth <= 6), pure integer if-else */
PredictorLabel predictor_predict_tree(const FeatureInput* f);

/* Dispatch helper selecting requested backend */
static inline PredictorLabel predictor_predict(PredictorBackend backend, const FeatureInput* f) {
    return (backend == PREDICTOR_BACKEND_TREE)
        ? predictor_predict_tree(f)
        : predictor_predict_linear(f);
}

/* Metadata inspection for JSON telemetry & verification */
const char* predictor_model_version(void);
PredictorBackend predictor_default_backend(void);
uint32_t predictor_model_footprint_bytes(PredictorBackend backend);

#ifdef __cplusplus
}
#endif
```

### 5.2 Auto-Generated `include/predictor/predictor_weights.h`

`export_c.py` MUST emit a clean, compiler-warning-free header containing:
- Auto-generation banner (timestamp, git SHA, training seeds, validation F1, quantization drift %).
- `#define PREDICTOR_LINEAR_DIM 487`
- `#define PREDICTOR_DEFAULT_BACKEND_ID 0` (or `1` if drift gate triggered fallback).
- `static const int32_t PREDICTOR_BIAS_Q16 = ...;`
- `static const int32_t PREDICTOR_THRESH_Q16 = ...;`
- `static const int32_t PREDICTOR_WEIGHTS_Q16[487] = { ... };`
- Inline implementation of `predictor_predict_linear(const FeatureInput* f)`:
  ```c
  static inline PredictorLabel predictor_predict_linear(const FeatureInput* f) {
      int32_t acc = PREDICTOR_BIAS_Q16;
      acc += PREDICTOR_WEIGHTS_Q16[0u   + f->pc_bucket];
      acc += PREDICTOR_WEIGHTS_Q16[256u + f->region_bucket];
      acc += PREDICTOR_WEIGHTS_Q16[384u + f->stride_class];
      acc += PREDICTOR_WEIGHTS_Q16[393u + f->stride_streak_bucket];
      acc += PREDICTOR_WEIGHTS_Q16[397u + f->recency_bucket];
      acc += PREDICTOR_WEIGHTS_Q16[405u + f->page_hit_bucket];
      acc += PREDICTOR_WEIGHTS_Q16[413u + f->pc_hit_octile];
      acc += PREDICTOR_WEIGHTS_Q16[421u + f->pc_stride_cross];
      if (f->op_is_write) acc += PREDICTOR_WEIGHTS_Q16[485u];
      if (f->is_hit)      acc += PREDICTOR_WEIGHTS_Q16[486u];
      return (acc >= PREDICTOR_THRESH_Q16) ? PRED_CACHE_FRIENDLY : PRED_CACHE_AVERSE;
  }
  ```

### 5.3 Auto-Generated `include/predictor/predictor_tree.h`

`export_c.py` traverses `clf.tree_` recursively and emits deterministic nested `if / else` C17 code inside `predictor_predict_tree(const FeatureInput* f)` with leaf returns `return PRED_CACHE_FRIENDLY;` or `return PRED_CACHE_AVERSE;`.

---

## 6. Quantization Drift Gate & Fallback Activation Policy

During `export_c.py`, the exporter MUST run an automated drift audit on the entire validation set (`≥ 50,000` samples):

| Metric | Formula | Acceptance Gate |
| :--- | :--- | :--- |
| **Prediction Disagreement Rate** | `mean(y_pred_float64 != y_pred_q16)` | `<= 0.005` (`0.50%`) |
| **F1 Score Drift** | `|F1(float64) - F1(q16)|` | `<= 0.010` (`1.00%`) |
| **Max Logit Quantization Error** | `max_i |logit_float64[i] - logit_q16[i] / 65536.0|` | `<= 0.001` |

**Action on Gate Failure:**
1. Set `#define PREDICTOR_DEFAULT_BACKEND_ID 1` (`PREDICTOR_BACKEND_TREE`) in `predictor_weights.h`.
2. Write `"fallback_triggered": true` and exact drift diagnostics into `data/models/quantization_report.json`.
3. Never fail silently — log a clear `WARNING` on `stderr` explaining that the deterministic C Decision Tree has been promoted to default.

---

## 7. Offline Pipeline CLI Workflow

```bash
# 1. Generate train/val/test traces
make traces

# 2. Label training & validation traces via exact Belady MIN, train linear + tree models,
#    run quantization drift gate, export C headers, and emit golden parity vectors
python3 -m belady_ml.train \
    --train-dir data/traces/train \
    --val-dir data/traces/val \
    --capacities 128 256 512 \
    --out-model-dir data/models \
    --export-headers include/predictor \
    --export-golden tests/golden/parity_vectors.bin

# 3. Rebuild C/C++ simulator with newly exported C weights & verify zero-mismatch parity
make build && ctest --test-dir build --output-on-failure
```
