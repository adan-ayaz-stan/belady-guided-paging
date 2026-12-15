# SPEC-001: Trace Binary Format & Reproducible Workload Specification

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-001` |
| **Version** | `1.0.0` |
| **Depends On** | [SPEC.md](file:///home/spitfire/University/operating-systems/group-project/docs/SPEC.md) |
| **Implemented By** | `include/common/trace_format.h`, `src/apps/trace_gen_main.cpp`, `python/belady_ml/trace_io.py`, `python/belady_ml/capture_adapter.py` |

---

## 1. Purpose & Design Goals

To support high-throughput simulation (`≥ 10⁶` accesses/sec), bit-exact reproducibility across Ubuntu machines, zero-copy `mmap` ingestion, and seamless interoperability between C/C++17 and Python (`numpy`), all memory reference traces MUST conform to a single canonical binary format (`.btrace`).

Design requirements:
1. **Fixed-size aligned records** (`32 bytes` per record; 2 records per 64-byte CPU cache line) enabling direct `mmap` reads in C/C++ and `numpy.memmap` / `numpy.fromfile` in Python.
2. **Self-describing header** (`64 bytes`) with magic bytes, format version, page size, workload ID, PRNG seed, record count, and payload checksum.
3. **Rich OS & ML provenance per access**: carries `pid` (process/thread ID), `vaddr` (full 64-bit virtual address), `pc` (instruction pointer / access site ID), `op` (Read/Write/InstrFetch), and logical `timestamp`.
4. **Strict train/test separation**: generators MUST support disjoint seeds and configurable address-space offsets/workload parameters to prevent ML data leakage.

---

## 2. Canonical Binary Trace Format (`.btrace`)

All multi-byte integers MUST be stored in **Little-Endian** byte order (native on `x86_64` and `aarch64` Linux).

### 2.1 File Header (`TraceHeader`, 64 bytes)

```c
#pragma once
#include <stdint.h>

#define BTRACE_MAGIC      0x43525442u /* ASCII "BTRC" in little-endian */
#define BTRACE_VERSION    1u
#define BTRACE_DEFAULT_PAGE_SHIFT 12u /* 4096-byte pages */

typedef enum {
    WORKLOAD_UNKNOWN          = 0,
    WORKLOAD_SCAN_POLLUTED    = 1, /* Zipfian hot set + sequential array scans */
    WORKLOAD_STRIDED_MATRIX   = 2, /* Periodic multi-pass matrix & loop strides */
    WORKLOAD_MULTIPROC_MIXED  = 3, /* Concurrent multi-PID mixed streams */
    WORKLOAD_UNIFORM_RANDOM   = 4, /* Neutral control: uniform random pages */
    WORKLOAD_LINUX_CAPTURED   = 5  /* Real Linux capture (valgrind lackey / perf) */
} WorkloadType;

typedef struct __attribute__((packed)) {
    uint32_t magic;            /* MUST equal BTRACE_MAGIC (0x43525442) */
    uint16_t version;          /* MUST equal BTRACE_VERSION (1) */
    uint16_t flags;            /* Bit 0: 1 if interleaved multi-PID; Bit 1: 1 if real capture */
    uint32_t page_size;        /* Virtual page size in bytes (default: 4096; power of 2) */
    uint32_t workload_type;    /* WorkloadType enum value */
    uint64_t record_count;     /* Exact number of TraceRecord entries following header */
    uint64_t prng_seed;        /* Seed used to generate trace (0 for captured traces) */
    uint32_t num_processes;    /* Distinct active PIDs in trace (>= 1) */
    uint32_t reserved_u32;     /* MUST be 0 */
    uint64_t payload_fnv1a64;  /* FNV-1a 64-bit checksum of all raw record bytes (0 if unchecked) */
    uint8_t  reserved[16];     /* Zero-padded to exact 64 bytes */
} TraceHeader;

_Static_assert(sizeof(TraceHeader) == 64, "TraceHeader must be exactly 64 bytes");
```

### 2.2 Trace Record (`TraceRecord`, 32 bytes)

```c
typedef enum {
    MEM_OP_READ  = 0,
    MEM_OP_WRITE = 1,
    MEM_OP_FETCH = 2
} MemOpType;

typedef struct __attribute__((packed)) {
    uint64_t vaddr;       /* Full virtual byte address; VPN = vaddr >> page_shift */
    uint64_t pc;          /* Program Counter / synthetic access-site identifier */
    uint64_t seq_id;      /* Monotonic 0-based logical sequence number (0 .. record_count-1) */
    uint32_t pid;         /* Process / stream identifier (0 .. num_processes-1) */
    uint8_t  op;          /* MemOpType (0=READ, 1=WRITE, 2=FETCH) */
    uint8_t  region_hint; /* Optional segment tag (0=unknown, 1=hot/heap, 2=scan, 3=matrix, 4=stack) */
    uint16_t reserved;    /* MUST be 0 */
} TraceRecord;

_Static_assert(sizeof(TraceRecord) == 32, "TraceRecord must be exactly 32 bytes");
```

> [!IMPORTANT]
> **`region_hint` Non-Leakage Rule:** The `region_hint` field is strictly for **diagnostic visualization and offline error analysis**. The AI predictor and online replacement policies MUST NOT read `region_hint` as a feature. All predictions MUST derive strictly from runtime-observable architectural state (`vaddr`, `pc`, `pid`, `op`, and online history).

### 2.3 Validation Rules on Load

Any reader (C++ or Python) MUST reject a `.btrace` file with a non-zero exit code if:
1. File size `< 64` bytes or `(file_size - 64) != record_count * 32`.
2. `magic != BTRACE_MAGIC` or `version != BTRACE_VERSION`.
3. `page_size` is not a power of two in `[256, 65536]`.
4. `payload_fnv1a64 != 0` and computed FNV-1a 64-bit hash over bytes `[64, EOF)` does not match `payload_fnv1a64`.

### 2.4 Optional Text Export Format (`.csv`)

For debugging, inspection, and live demo display, `belady-tracegen --export-csv` MAY emit UTF-8 CSV:
```csv
seq_id,pid,op,vaddr_hex,vpn,pc_hex
0,0,R,0x00007f0000012040,34091302930,0x004011a0
```
CSV is NEVER used on the hot benchmarking path; `.btrace` is the sole canonical interchange format.

---

## 3. Deterministic PRNG Specification

To guarantee identical traces across compiler versions (`gcc`/`clang`), standard library implementations (`libstdc++` vs `libc++`), and hosts, trace generation MUST NOT use `std::mt19937` with `std::uniform_int_distribution` (whose distribution mapping is implementation-defined).

Instead, generators MUST implement **SplitMix64** (seeding) + **xoshiro256\*\*** (stream state) in `include/common/prng.hpp`:

- State initialization from 64-bit `seed`: four consecutive calls to `splitmix64(&seed)` populate `s[0..3]`.
- Uniform integer in `[0, n)` via Lemire's nearly-divisionless unbiased range reduction (`(__uint128_t)x * n >> 64` with rejection threshold `(-n) % n`).
- Uniform double in `[0.0, 1.0)`: `(next_u64() >> 11) * 0x1.0p-53`.
- Zipfian sampling over `1..K` with exponent `α`: precomputed exact CDF table `F[k] = sum_{i=1}^k i^{-α} / H_{K,α}` queried via binary search (`std::lower_bound`) on uniform double `u ∈ [0, 1)`.

---

## 4. Workload Specifications

All synthetic workloads default to `page_size = 4096` bytes (`page_shift = 12`). Virtual addresses are placed in realistic canonical 48-bit user-space segments (e.g., hot heap `0x1000_0000`, scan buffer `0x4000_0000`, matrix buffer `0x6000_0000`) with distinct synthetic instruction pointers (`pc`) per code path/loop site — mirroring real program binaries where hot lookup routines and bulk array-scanning loops execute from different PCs.

### 4.1 Workload 1: Scan-Polluted Working Set (`scan_polluted`)

**OS Behavior Modeled:** Database buffer pool / web cache with a Zipfian hot working set periodically interrupted by full sequential table scans or backup reads larger than physical RAM.

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| `num_accesses` | `500,000` | Total memory references |
| `hot_pages` (`W_hot`) | `256` | Number of pages in Zipfian working set |
| `zipf_alpha` (`α`) | `1.15` | Skew exponent (top ~64 pages receive ~75% of hot accesses) |
| `scan_pages` (`W_scan`) | `2,048` | Length of one sequential array scan (`>> F`, where default `F ∈ [64, 512]`) |
| `scan_period` | `8,192` | Hot accesses executed between scan bursts |
| `scan_burst_len` | `1,024` | Sequential pages touched per scan burst (advancing a persistent cursor modulo `W_scan`, or resetting per scan) |
| `interleave_prob` | `0.15` | During a scan burst, probability each step is a hot access vs. next scan page |
| `write_ratio` | `0.25` | Probability of `MEM_OP_WRITE` on hot accesses (`0.05` on scan) |

**PC & Address Generation:**
- Hot accesses draw from a pool of `8` hot-path PCs (`0x0040_1000 + 0x40 * k`, correlated with sub-regions of `hot_pages`) and touch virtual addresses `0x1000_0000 + vpn * 4096 + offset`.
- Scan accesses draw from `2` scanner loop PCs (`0x0040_2000`, `0x0040_2040`) and advance sequentially (`stride = +1 page` or `+64 bytes` / `+4096 bytes`) across `0x4000_0000 + scan_idx * 4096`.
- **Expected Regime:** When RAM frames `F` satisfy `0.5 * W_hot <= F < W_hot + W_scan` (e.g., `F = 128, 256, 384`), LRU flushes the Zipfian hot set during each scan burst. Belady's `MIN` retains the hot set and immediately discards scan pages, creating a large LRU-to-Oracle gap (`> 15–30%` fault reduction potential).

---

### 4.2 Workload 2: Strided Matrix & Loop Accesses (`strided_matrix`)

**OS Behavior Modeled:** Scientific/ML kernels performing multi-pass strided traversals over dense matrices (e.g., column-major traversal of row-major storage, stencil sweeps, cyclic loops whose working set exceeds `F`) alongside small hot accumulator/parameter pages.

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| `num_accesses` | `500,000` | Total memory references |
| `matrix_pages` (`M`) | `1,024` | Virtual pages backing primary matrix buffer (`4 MiB`) |
| `strides` | `[1, 7, 16, 32]` | Page strides cycled across outer passes (coprime & power-of-2 strides) |
| `param_pages` (`P_hot`) | `96` | Hot weight/lookup pages accessed repeatedly inside inner loop |
| `inner_param_ratio` | `0.35` | Fraction of inner-loop references targeting `param_pages` (Zipf `α = 1.0`) |
| `sub_loop_pages` (`L_thrash`) | `384` | Cyclic streaming loop array (`L_thrash > F` at `F = 128, 256` -> classic LRU thrashing!) |
| `phase_length` | `25,000` | Accesses per kernel phase (alternating strided matrix sweep and cyclic thrashing loop) |

**PC & Address Generation:**
- Parameter accesses use `4` PCs in `0x0040_3000..0x0040_30C0` targeting `0x1200_0000 + ...`.
- Strided matrix accesses use distinct PCs per stride kernel (`0x0040_4000 + stride_id * 0x40`), advancing `idx = (idx + stride) % matrix_pages`.
- Cyclic loop accesses use `0x0040_5000` with `stride = +1` over `L_thrash` pages (`0x5000_0000 + ...`).
- **Expected Regime:** Under cyclic access to `L_thrash > F` pages, LRU suffers **100% miss rate** on the cyclic array (Belady's classic thrashing pathology) and evicts hot `param_pages`. Belady's `MIN` pins `param_pages` plus `F - P_hot - 1` cyclic pages and streams the remainder through a single victim frame, cutting faults dramatically.

---

### 4.3 Workload 3: Multi-Process Mixed Trace (`multiproc_mixed`)

**OS Behavior Modeled:** Realistic Ubuntu multi-process system with `4` concurrent processes/threads sharing physical RAM frames (executed live via POSIX `pthreads` + `shm_open`/`mmap` per `SPEC-003`).

| PID | Process Role | Access Pattern | Footprint | Share of Accesses |
| :--- | :--- | :--- | :--- | :--- |
| `0` | **Hot Interactive Service** (DB/Index) | Zipfian (`α = 1.2`) hot working set | `160` pages | `30%` |
| `1` | **Background Bulk Scanner** (Backup/Grep) | Pure sequential scan (`stride = +1` page) | `4,096` pages | `30%` |
| `2` | **Strided Analytics Worker** (Matrix) | Multi-pass strided loop (`stride ∈ {8, 16}`) + `48` hot coeff pages | `768` pages | `25%` |
| `3` | **Phase-Shifting Worker** | Alternates every `20,000` accesses between hot set A (`96` pages) and hot set B (`96` pages) | `192` pages | `15%` |

**Generation Modes:**
1. **Per-PID Stream Files (`--split-by-pid`):** Produces `pid_0.btrace .. pid_3.btrace` consumed concurrently by `4` producer threads/processes in `belady-concurrent` (`SPEC-003`).
2. **Pre-Interleaved Single Trace:** Produces a deterministic round-robin/weighted-interleaved `.btrace` (`500,000` total records) for fast standalone `belady-sim` runs.
3. **Realized Live Capture:** `belady-concurrent --record-realized <path.btrace>` captures the exact OS-scheduled interleaving from the live `pthreads`/SHM run so all 5 policies (`FIFO`, `LRU`, `CLOCK`, `MIN`, `AI`) can be evaluated on the exact same realized concurrent sequence!

---

### 4.4 Workload 4 (Control): Uniform Random Trace (`uniform_random`)

**Purpose:** Directly implements the Proposal's Risk & Fallback Plan (*"Random traces may show no gain over LRU: report neutral regimes honestly and isolate scan-heavy workloads"*).

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| `num_accesses` | `250,000` | Total memory references |
| `page_pool` (`U`) | `1,024` | Uniformly sampled virtual pages (`P(page = k) = 1/U`) |
| `num_pcs` | `4` | Uniformly selected PCs (no correlation with future reuse) |

**Expected Regime:** Future reuse is memoryless and independent of past features; no causal online policy can beat random/LRU in expectation (though offline Belady `MIN` still gets a lower fault rate via clairvoyance). AI-Guided replacement MUST degrade gracefully (within `≤ 3%` of LRU fault rate) rather than collapsing.

---

## 5. Strict Train / Validation / Test Split Protocol

To ensure scientific integrity and eliminate address/seed overfitting:

| Split | Seed Base | Purpose | Parameter Perturbation vs. Train |
| :--- | :--- | :--- | :--- |
| **Train** | `1001..1005` | Offline Belady labeling & model fitting | Base parameters for Workloads 1, 2, 3 (multiple seeds + shifted virtual base addresses) |
| **Validation** | `2001..2003` | Hyperparameter tuning, quantization threshold, drift check | Distinct seeds, `+0x0100_0000` base address shift, perturbed scan period (`±20%`) and strides |
| **Test (Eval)** | `3001..3005` | Final reported numbers, 4-way plots, live demo | Never seen during training or tuning; distinct seeds, distinct PCs/base addresses for generalization tests + in-distribution test seeds |

> [!NOTE]
> The evaluation harness (`SPEC-005`) MUST evaluate **both**:
> 1. **Same-Binary / Unseen-Run Generalization** (same program PCs, unseen execution seeds & shifted input data/addresses — the exact setting of Hawkeye where a binary's loop PCs are profiled offline or online).
> 2. **Cross-Binary / Unseen-PC Generalization** (shifted PCs so the predictor relies on structural features: stride, recency rank, hit count, and page region behavior).

---

## 6. Real Linux Captured Memory Trace Adapter (`capture_adapter.py`)

To satisfy *"synthetic and captured memory traces"* from `PROPOSAL.md`, the Python toolkit MUST provide `python/belady_ml/capture_adapter.py` supporting conversion of real Ubuntu memory traces into `.btrace`:

### 6.1 Supported Capture Sources
1. **Valgrind Lackey (`--format=lackey`):**
   - Capture command on Ubuntu:
     ```bash
     valgrind --tool=lackey --trace-mem=yes ./target_workload 2> raw_lackey.txt
     ```
   - Parses `I` (Fetch), `L` (Read), `S` (Write), `M` (Modify -> emits Read + Write or Write) lines:
     ```text
     I  040012a0,3
      L 1fff0003f8,8
      S 04a2b100,4
     ```
   - Tracks the most recent `I` instruction address as the `pc` for subsequent `L`/`S`/`M` data accesses!
2. **Linux `perf script` (`--format=perf`):**
   - Converts `perf mem record` / `perf script -F pid,ip,addr,data_src` output lines into `.btrace` records.

### 6.2 Reference Micro-Benchmarks for Real Capture
A small C program (`src/apps/real_workload_probe.c`) MAY be compiled and traced under `valgrind --tool=lackey` (capped at `500,000` data accesses via `--max-records 500000`) performing a real Zipfian hash-table lookup mixed with `memchr`/sequential array summation — giving the team a genuine real-Linux captured trace alongside the three synthetic workloads.

---

## 7. `belady-tracegen` CLI Specification

```text
Usage: belady-tracegen [OPTIONS]

Required:
  --workload <name>      One of: scan_polluted | strided_matrix | multiproc_mixed | uniform_random
  --output <path>        Output .btrace file path (or directory when --split-by-pid is set)

Common Options:
  --accesses <N>         Number of records to generate (default: 500000)
  --seed <uint64>        64-bit deterministic seed (default: 3001)
  --page-size <bytes>    Page size power-of-2 in [256, 65536] (default: 4096)
  --pc-offset <hex>      Optional offset added to synthetic PCs for cross-PC eval (default: 0x0)
  --vaddr-offset <hex>   Optional offset added to virtual bases (default: 0x0)
  --split-by-pid         For multiproc_mixed, also write pid_0.btrace..pid_K.btrace
  --export-csv <path>    Additionally write first --csv-limit records as CSV for inspection
  --csv-limit <N>        Max CSV rows (default: 1000)
  --no-checksum          Skip FNV-1a payload checksum (not recommended)
  --help                 Print usage and exit 0

Exit Codes:
  0  Success
  1  Invalid CLI arguments
  2  I/O or filesystem error
```

Upon completion, `belady-tracegen` MUST print a concise one-line JSON summary to `stdout` containing `output_path`, `workload`, `seed`, `record_count`, `unique_pages`, `num_processes`, and `payload_fnv1a64`.
