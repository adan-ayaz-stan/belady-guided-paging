# SPEC-002: Virtual Memory Simulator & Page Replacement Policies

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-002` |
| **Version** | `1.0.0` |
| **Depends On** | [SPEC.md](file:///home/spitfire/University/operating-systems/group-project/docs/SPEC.md), [SPEC-001](file:///home/spitfire/University/operating-systems/group-project/docs/spec/01-TRACE-FORMAT-AND-WORKLOADS.md) |
| **Implemented By** | `include/vm/*.hpp`, `src/vm/*.cpp`, `src/apps/sim_main.cpp` |

---

## 1. Virtual Memory & Demand Paging Model

The simulator (`belady-sim`) models a demand-paged virtual memory subsystem with configurable physical frame count `F` (`F >= 1`), page size `P` (read from `.btrace` header, default `4096` bytes), and multi-process address space isolation keyed by `(pid, vpn)`.

### 1.1 Address Key & Translation

For each incoming `TraceRecord r`:
- `vpn = r.vaddr >> page_shift` (where `page_shift = ctz(page_size)`, e.g., `12` for 4 KiB).
- Canonical page identity is `PageKey{ uint32_t pid; uint64_t vpn; }`, ensuring distinct processes with identical virtual addresses map to separate virtual pages.

### 1.2 Page Table & Frame Table Data Structures

```cpp
struct PageKey {
    uint32_t pid;
    uint64_t vpn;
    bool operator==(const PageKey& o) const noexcept {
        return pid == o.pid && vpn == o.vpn;
    }
};

struct PageTableEntry {
    uint32_t frame_id   = UINT32_MAX; /* Valid iff present == true */
    bool     present    = false;      /* In physical RAM */
    bool     dirty      = false;      /* Modified since load */
    bool     referenced = false;      /* Accessed recently (used by CLOCK) */
    bool     ever_seen  = false;      /* True after first fault -> classifies compulsory vs capacity faults */
};

struct FrameEntry {
    PageKey  key{0, 0};
    uint64_t loaded_seq = 0;          /* Trace seq_id when page was paged in */
    uint32_t owner_pid  = 0;          /* Owning process for local allocation accounting */
    bool     occupied   = false;
    bool     dirty      = false;
    bool     referenced = false;
};
```

- **Page Table:** Per-process hash map (`std::unordered_map<uint64_t, PageTableEntry>` indexed by `pid`, or single flat hash map keyed by `PageKey` with custom SplitMix64 hash mixer). Pre-reserving buckets avoids rehash jitter during latency measurements.
- **Frame Table:** Contiguous `std::vector<FrameEntry>` of length `F`, indexed `0 .. F-1`. Free frames are allocated sequentially (`0, 1, ..., F-1`) via an O(1) free-list stack/counter before any replacement policy evicts a victim.

---

## 2. Demand-Paging Execution Flow

For every memory access `r` at step `t = 0 .. N-1`:

```mermaid
flowchart TD
    A["Receive TraceRecord (pid, vaddr, pc, op, seq)"] --> B["Compute vpn = vaddr >> page_shift"]
    B --> C{"PageTable[pid][vpn].present?"}
    C -- "YES (Hit)" --> D["stats.hits++<br/>Set PTE.referenced = true<br/>If WRITE: PTE.dirty = Frame.dirty = true<br/>policy.on_hit(frame_id, r, t)"]
    C -- "NO (Page Fault)" --> E["stats.faults++<br/>If !PTE.ever_seen: stats.compulsory_faults++, PTE.ever_seen = true<br/>Else: stats.capacity_faults++"]
    E --> F{"Free frame available<br/>in allocation pool?"}
    F -- "YES" --> G["Allocate free frame_id"]
    F -- "NO" --> H["victim = policy.select_victim(pool, r, t)<br/>stats.evictions++<br/>If Frame[victim].dirty: stats.dirty_writebacks++<br/>Invalidate old PTE[old_key].present = false"]
    G --> I["Load (pid, vpn) into Frame[frame_id]<br/>Set PTE.present = true, frame_id, referenced = true<br/>dirty = (op == MEM_OP_WRITE)<br/>policy.on_insert(frame_id, r, t)"]
    H --> I
```

### 2.1 Compulsory vs. Capacity Fault Accounting

- **Compulsory (Cold) Fault:** First-ever reference to `(pid, vpn)` in the trace (`ever_seen == false`). Every online and offline policy incurs the exact same number of compulsory faults on a given trace.
- **Capacity / Policy Fault:** Any fault where `ever_seen == true`. Minimizing capacity faults is the sole lever of replacement policies.
- **Dirty Writeback:** Incremented whenever an evicted victim frame has `dirty == true` (models disk/swap write cost).

---

## 3. Frame Allocation Policies

To satisfy the OS *frame allocation* requirement in `PROPOSAL.md`, `belady-sim` MUST support two allocation scopes (`--alloc-mode`):

1. **`global` (Default):** All processes share a single unified replacement pool of all `F` frames (`0 .. F-1`). Any process's fault may evict any frame chosen by the policy.
2. **`local_equal`:** The `F` frames are statically partitioned across `P = header.num_processes` active processes:
   - Process `p` receives `base = F / P` frames, plus `1` extra frame if `p < (F % P)`.
   - Requires `F >= P` (otherwise `belady-sim` MUST exit with code `1` and an informative error).
   - Each process `p` runs an independent instance of the selected `ReplacementPolicy` over its dedicated frame slice.
   - Enables direct classroom and report comparison of **global vs. local frame allocation** (showing how local allocation isolates a hot process from a background scanner at the cost of rigid partitioning, whereas AI-Guided global allocation protects hot pages *without* wasting idle frames!).

---

## 4. Abstract Policy Interface (`include/vm/policy.hpp`)

```cpp
class ReplacementPolicy {
public:
    virtual ~ReplacementPolicy() = default;

    /* Policy identifier string: "fifo", "lru", "clock", "belady", "ai_linear", "ai_tree" */
    virtual const char* name() const noexcept = 0;

    /* Called once before simulation with total frames in this pool and optional full trace (for Belady) */
    virtual void init(uint32_t num_frames, const TraceRecord* trace, size_t trace_len) = 0;

    /* Called on every page HIT in frame_id */
    virtual void on_hit(uint32_t frame_id, const TraceRecord& rec, uint64_t step) = 0;

    /* Called when pool is full and a victim frame MUST be evicted. Returns frame_id in [0, num_frames). */
    virtual uint32_t select_victim(const TraceRecord& rec, uint64_t step) = 0;

    /* Called immediately after a newly faulted page is loaded into frame_id (either free or evicted) */
    virtual void on_insert(uint32_t frame_id, const TraceRecord& rec, uint64_t step) = 0;

    /* Optional policy-specific telemetry (e.g., AI predictor latency & class counts) */
    virtual void export_policy_stats(PolicyTelemetry& out) const noexcept {}
};
```

---

## 5. Normative Policy Specifications

### 5.1 Policy 1: `FIFO` (`policy_fifo.hpp`)

- **Data Structure:** Circular ring buffer (`std::vector<uint32_t> queue`, `head`, `tail`, `size`) of capacity `F`.
- **Operations:**
  - `on_hit`: No-op (`O(1)`).
  - `select_victim`: Pop and return `queue[head]`; advance `head = (head + 1) % F` (`O(1)`).
  - `on_insert`: Push `frame_id` at `queue[tail]`; advance `tail = (tail + 1) % F` (`O(1)`).
- **Expected Property:** Exhibits Belady's Anomaly on adversarial sequences (verified in `SPEC-006`).

### 5.2 Policy 2: `LRU` (`policy_lru.hpp`)

- **Data Structure:** Intrusive doubly-linked list stored in a flat contiguous array `Node nodes[F]` (`prev[F]`, `next[F]`, `head` = MRU, `tail` = LRU). **No per-node heap allocations (`std::list` avoided for cache locality and O(1) lookup by `frame_id`).**
- **Operations:**
  - `on_hit(frame_id)`: Unlink `frame_id` and move to `head` (MRU) (`O(1)`).
  - `select_victim`: Return `tail` (LRU) and unlink it (`O(1)`).
  - `on_insert(frame_id)`: Insert `frame_id` at `head` (MRU) (`O(1)`).
- **Expected Property:** Strictly satisfies the **LRU Stack Inclusion Property**: for any trace and any `F1 < F2`, `Faults_LRU(F2) <= Faults_LRU(F1)`.

### 5.3 Policy 3: `CLOCK` / Second-Chance (`policy_clock.hpp`)

- **Data Structure:** Circular frame array `0 .. F-1`, single clock pointer `hand` initialized to `0`, bit-vector/byte-array `ref_bit[F]`.
- **Operations:**
  - `on_hit(frame_id)`: Set `ref_bit[frame_id] = 1` (`O(1)`).
  - `select_victim`:
    ```cpp
    while (true) {
        if (ref_bit[hand] == 0) {
            uint32_t victim = hand;
            hand = (hand + 1) % num_frames;
            return victim;
        }
        ref_bit[hand] = 0;
        hand = (hand + 1) % num_frames;
    }
    ```
    Guaranteed to terminate in at most `F + 1` iterations (`O(1)` amortized).
  - `on_insert(frame_id)`: Set `ref_bit[frame_id] = 1` (`O(1)`).

### 5.4 Policy 4: `Belady's MIN` — Exact Offline Oracle (`policy_belady.hpp`)

- **Preprocessing (`init`, `O(N)` time, `O(N)` memory):**
  - Requires full trace buffer (`trace`, `trace_len`). If invoked in live streaming mode without a complete trace buffer, `belady-sim` MUST refuse cleanly with exit code `1` (explaining that Belady's MIN requires offline replay of a captured trace).
  - Allocates `std::vector<uint64_t> next_use(trace_len, UINT64_MAX)`.
  - Backward scan `i = trace_len - 1` down to `0`:
    - Look up `key = {trace[i].pid, trace[i].vaddr >> page_shift}` in hash map `last_seen`.
    - If found, `next_use[i] = last_seen[key]`; else `next_use[i] = UINT64_MAX`.
    - Set `last_seen[key] = i`.
- **Online Oracle Data Structure (`O(log F)` per access):**
  - Indexed binary max-heap (or `std::set<HeapKey>` with `frame_pos[F]` handle array) storing `(next_use_step, frame_id)` for all currently resident frames.
  - **Deterministic Tie-Breaking:** If two frames both have `next_use_step == UINT64_MAX` (never referenced again), evict the one with the **smallest `frame_id`** (deterministic, independent of memory addresses).
- **Operations:**
  - `on_hit(frame_id, rec, step)`: **CRITICAL** — update resident `frame_id`'s key in the max-heap from `step` to `next_use[step]` (`O(log F)`).
  - `select_victim(rec, step)`: Extract maximum `(next_use_step, frame_id)` from the max-heap and return `frame_id` (`O(log F)`).
  - `on_insert(frame_id, rec, step)`: Insert `(next_use[step], frame_id)` into the max-heap (`O(log F)`).
- **Optimality Invariant:** On any fixed single-sequence trace, `Faults(Belady MIN) <= Faults(P)` for every possible policy `P`.

### 5.5 Policy 5: `AI-Guided Replacement` — Hawkeye-Inspired 3-Bit RRIP (`policy_ai.hpp`)

Inspired by **Hawkeye** (Jain & Lin, ISCA 2016), the AI-Guided policy combines the C-native Belady classifier (`SPEC-004`) with a **3-bit Re-Reference Prediction Value (`RRPV ∈ {0..7}`)** priority-tier eviction engine.

#### 5.5.1 Why RRIP Over Binary Queue?
A naive 2-queue split can pin stale "cache-friendly" pages forever during phase shifts (e.g., PID 3 in Workload 3). Hawkeye's 3-bit RRIP solves both problems simultaneously:
- `CACHE_AVERSE (0)` pages enter at `RRPV = 7` (immediate eviction candidate — zero cache pollution from scans).
- `CACHE_FRIENDLY (1)` pages enter at `RRPV = 0` and gently **age** (`+1`, capped at `6`) as new friendly pages arrive, ensuring that if a workload shifts phases, old hot pages naturally age to `7` and get reclaimed without starving new hot pages!

#### 5.5.2 Data Structure (`O(1)` Amortized)
- Eight intrusive doubly-linked lists `buckets[0..7]` backed by a flat array `nodes[F]` (`prev[F]`, `next[F]`, `rrpv[F]`).
- Each bucket maintains `head[b]` (MRU within bucket `b`) and `tail[b]` (LRU within bucket `b`).
- Plus an online `FeatureTracker` (`SPEC-004` § 3) tracking per-stream stride, bounded LRU shadow recency rank, and saturating hit counters.

#### 5.5.3 Exact State Transition Rules

Let `pred = predictor_predict(&features)` (`0 = CACHE_AVERSE`, `1 = CACHE_FRIENDLY`), timed via `CLOCK_MONOTONIC_RAW`.

1. **On Page Hit (`on_hit(frame_id, rec, step)`):**
   - Extract features from `FeatureTracker` (before updating state for this access), invoke `predictor_predict(&features)`, then update `FeatureTracker` for the hit.
   - If `pred == CACHE_FRIENDLY (1)`:
     - Move `frame_id` to MRU head of `buckets[0]` (`rrpv = 0`).
   - Else (`pred == CACHE_AVERSE (0)`):
     - Move `frame_id` to MRU head of `buckets[7]` (`rrpv = 7`) — prevents a single accidental re-touch of a streaming page from pinning it.

2. **On Victim Selection (`select_victim(rec, step)`):**
   - Scan `b` from `7` down to `0` for the highest non-empty bucket `b_max`.
   - If `b_max < 7`: age all frames globally by shifting buckets upward by `delta = 7 - b_max` (`O(8)` pointer swaps — moving bucket `b` list headers to `b + delta` and updating `rrpv` lazily or in one compact pass over `F` when `b_max < 7`, which happens rarely).
   - Evict `tail[7]` (the **least-recently-used** frame among all `RRPV = 7` frames!). Unlink it from `buckets[7]`.

3. **On Page Insertion (`on_insert(frame_id, rec, step)`):**
   - Extract features from `FeatureTracker`, invoke `predictor_predict(&features)`, then update `FeatureTracker` for the miss/insert.
   - If `pred == CACHE_AVERSE (0)`:
     - Insert `frame_id` at MRU head of `buckets[7]` (`rrpv = 7`).
   - Else (`pred == CACHE_FRIENDLY (1)`):
     - **Gentle Aging of Friendly Tier:** Every `K_age = max(1, F / 8)` friendly insertions, age existing frames in buckets `0..5` up by `+1` (bucket `5 -> 6`, ..., `0 -> 1`; never pushing into `7` directly so friendly pages remain strictly ahead of `CACHE_AVERSE` pages until no `7`s exist).
     - Insert `frame_id` at MRU head of `buckets[0]` (`rrpv = 0`).

> [!TIP]
> **Fallback Behavior on Random/Neutral Workloads:** If the predictor outputs mostly `CACHE_FRIENDLY` on an unpredictable random trace, `buckets[0..6]` age uniformly and `tail[7]` degenerates smoothly to **near-LRU**, guaranteeing bounded degradation (`<= 3%`) on neutral workloads!

---

## 6. `belady-sim` CLI & Output Schema

### 6.1 Command-Line Interface

```text
Usage: belady-sim [OPTIONS]

Required:
  --trace <path>           Input .btrace file
  --policy <name>          One of: fifo | lru | clock | belady | ai_linear | ai_tree | all
  --frames <F>             Number of physical RAM frames (integer >= 1)

Optional:
  --alloc-mode <mode>      global (default) | local_equal
  --output-json <path>     Write structured JSON result (default: stdout)
  --output-csv <path>      Append single summary row to CSV file
  --measure-latency        Enable per-prediction CLOCK_MONOTONIC_RAW histogram (AI policies)
  --warmup <N>             Optional warmup accesses excluded from steady-state stats (default: 0)
  --dump-oracle <path>     (belady policy only) Dump exact Belady hindsight labels + features (.npz/.bin)
  --quiet                  Suppress human-readable table on stderr
  --help                   Print usage and exit 0
```

When `--policy all` is passed, `belady-sim` MUST load the `.btrace` file once into memory (`mmap`) and run `fifo`, `lru`, `clock`, `belady`, `ai_linear`, and `ai_tree` sequentially, automatically computing `lru_to_oracle_gap_closed_pct` in the JSON output!

### 6.2 Structured JSON Output Schema

```json
{
  "schema_version": "1.0",
  "trace_path": "data/traces/scan_polluted_seed3001.btrace",
  "workload_type": "scan_polluted",
  "seed": 3001,
  "page_size": 4096,
  "num_frames": 256,
  "alloc_mode": "global",
  "total_accesses": 500000,
  "unique_pages": 2304,
  "results": [
    {
      "policy": "ai_linear",
      "page_faults": 118420,
      "compulsory_faults": 2304,
      "capacity_faults": 116116,
      "page_hits": 381580,
      "hit_rate_pct": 76.316,
      "fault_rate_pct": 23.684,
      "evictions": 118164,
      "dirty_writebacks": 9412,
      "sim_wall_time_ms": 182.4,
      "throughput_accesses_per_sec": 2741228.0,
      "ai_telemetry": {
        "predictions_total": 500000,
        "predicted_friendly": 312400,
        "predicted_averse": 187600,
        "inference_latency_p50_us": 0.042,
        "inference_latency_p95_us": 0.078,
        "inference_latency_p99_us": 0.145,
        "inference_latency_mean_us": 0.048
      }
    }
  ],
  "derived_comparisons": {
    "lru_faults": 162900,
    "oracle_faults": 98200,
    "ai_linear_gap_closed_pct": 68.748,
    "ai_tree_gap_closed_pct": 61.120
  }
}
```
