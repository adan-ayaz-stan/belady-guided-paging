# SPEC-003: POSIX Shared Memory & Concurrent `pthreads` Replay Specification

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-003` |
| **Version** | `1.0.0` |
| **Depends On** | [SPEC.md](file:///home/spitfire/University/operating-systems/group-project/docs/SPEC.md), [SPEC-001](file:///home/spitfire/University/operating-systems/group-project/docs/spec/01-TRACE-FORMAT-AND-WORKLOADS.md), [SPEC-002](file:///home/spitfire/University/operating-systems/group-project/docs/spec/02-VM-SIMULATOR-AND-POLICIES.md) |
| **Implemented By** | `include/ipc/shm_ring.h`, `src/ipc/shm_ring.c`, `include/ipc/concurrent_runner.hpp`, `src/ipc/concurrent_runner.cpp`, `src/apps/concurrent_main.cpp` |

---

## 1. Purpose & OS Concepts Demonstrated

To faithfully demonstrate Linux/POSIX operating systems mechanisms specified in `PROPOSAL.md`, Workload 3 (*Multi-Process Mixed Trace*) executes through a real multi-producer, single-consumer (MPSC) IPC architecture built directly on:
- **POSIX Shared Memory:** `shm_open`, `ftruncate`, `mmap`, `munmap`, `close`, `shm_unlink`.
- **POSIX Threads & Synchronization:** `pthread_create`, `pthread_join`, `pthread_mutex_t`, `pthread_cond_t` initialized with `PTHREAD_PROCESS_SHARED` so synchronization operates seamlessly across both **multi-threaded (`--mode threads`)** and **multi-process (`--mode processes` via `fork()`)** deployments.

---

## 2. Concurrency Architecture

```mermaid
flowchart LR
    subgraph Producers["Concurrent Producers (P=4 pthreads or forked processes)"]
        P0["Producer PID 0<br/>(Hot Zipfian DB)<br/>pid_0.btrace"]
        P1["Producer PID 1<br/>(Bulk Scanner)<br/>pid_1.btrace"]
        P2["Producer PID 2<br/>(Strided Matrix)<br/>pid_2.btrace"]
        P3["Producer PID 3<br/>(Phase Shifter)<br/>pid_3.btrace"]
    end

    subgraph SHM["POSIX Shared Memory (/belady_shm_<pid>_<nonce>)"]
        HDR["Control Block<br/>PTHREAD_PROCESS_SHARED<br/>mutex + not_full + not_empty"]
        RING["Bounded Ring Buffer<br/>Capacity = 4096 TraceRecords<br/>(128 KiB payload)"]
    end

    subgraph Consumer["VM Simulator Consumer Thread / Process"]
        POP["Batch Dequeue<br/>(up to 64 records)"]
        SIM["Demand-Paging Engine<br/>(FIFO / LRU / CLOCK / AI)"]
        REC["Optional Realized Trace<br/>Recorder (.btrace)"]
    end

    P0 -->|Batch Push| RING
    P1 -->|Batch Push| RING
    P2 -->|Batch Push| RING
    P3 -->|Batch Push| RING
    HDR -.->|Synchronizes| RING
    RING -->|Batch Pop| POP
    POP --> SIM
    POP -.->|--record-realized| REC
```

### 2.1 Solving the Concurrent Oracle Paradox

Belady's `MIN` requires knowing the exact future sequence of memory accesses. Under live OS thread/process scheduling, the realized interleaving of PIDs `0..3` varies slightly across runs due to Linux CFS scheduling jitter.

Therefore, `belady-concurrent` MUST support a two-phase scientific workflow:
1. **Live Concurrent Execution + Capture:** Run `P` concurrent producer `pthreads` (or `fork()`ed processes) streaming through POSIX `shm_open`/`mmap` into the live VM simulator with `--record-realized realized_w3.btrace`. This records the **exact realized concurrent interleaving** (re-assigning monotonic `seq_id = 0 .. N-1`) alongside live concurrent metrics (throughput, mutex wait latency, per-PID faults).
2. **Apples-to-Apples Oracle Evaluation:** Replay `realized_w3.btrace` through `belady-sim --policy all` so `FIFO`, `LRU`, `CLOCK`, `Belady's MIN`, and `AI-Guided` are compared on the **exact same concurrent interleaving**!

---

## 3. Shared Memory Object & Ring Buffer Layout (`include/ipc/shm_ring.h`)

### 3.1 Naming & Permissions
- Shared memory object name MUST follow:
  `/belady_shm_<creator_pid>_<monotonic_nonce>` (length ≤ 64 bytes, valid POSIX `shm_open` name starting with `/`, no additional slashes).
- Created with `shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600)` (owner-only read/write; `O_EXCL` prevents collisions with stale objects).
- Sized via `ftruncate(fd, sizeof(ShmRingBuffer))`.
- Mapped via `mmap(NULL, sizeof(ShmRingBuffer), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)`.
- File descriptor `fd` MAY be closed immediately after successful `mmap` (mapping persists until `munmap`).

### 3.2 Cache-Line-Aligned C Struct Specification

```c
#pragma once
#include <pthread.h>
#include <stdint.h>
#include <stdalign.h>
#include "common/trace_format.h"

#define SHM_RING_MAGIC        0x524D4853u /* "SHMR" */
#define SHM_RING_VERSION      1u
#define SHM_RING_CAPACITY     4096u       /* Power of 2; 4096 * 32B = 128 KiB */
#define SHM_RING_MASK         (SHM_RING_CAPACITY - 1u)
#define SHM_DEFAULT_BATCH     32u         /* Records pushed per mutex acquisition */

typedef struct {
    alignas(64) uint32_t magic;
    uint32_t version;
    uint32_t capacity;
    uint32_t total_producers;
    uint32_t active_producers;            /* Decremented as each producer hits EOF */
    uint32_t shutdown_requested;          /* Set to 1 on error or SIGINT/SIGTERM */

    /* Process-shared synchronization primitives */
    alignas(64) pthread_mutex_t lock;
    pthread_cond_t  not_full;
    pthread_cond_t  not_empty;

    /* Ring indices (monotonic 64-bit counters; slot = idx & SHM_RING_MASK) */
    alignas(64) uint64_t write_idx;       /* Protected by lock */
    uint64_t read_idx;                    /* Protected by lock */

    /* IPC telemetry counters (protected by lock) */
    uint64_t total_enqueued;
    uint64_t total_dequeued;
    uint64_t producer_wait_events;        /* Times a producer blocked on not_full */
    uint64_t consumer_wait_events;        /* Times consumer blocked on not_empty */

    /* Ring payload */
    alignas(64) TraceRecord slots[SHM_RING_CAPACITY];
} ShmRingBuffer;
```

### 3.3 Initialization Protocol (`shm_ring_create`)
1. Zero-initialize mapped region with `memset(ring, 0, sizeof(ShmRingBuffer))`.
2. Initialize `pthread_mutexattr_t mattr`:
   - `pthread_mutexattr_init(&mattr)`
   - `pthread_mutexattr_setpshared(&mattr, PTHREAD_PROCESS_SHARED)`
   - `pthread_mutexattr_settype(&mattr, PTHREAD_MUTEX_NORMAL)` (or `PTHREAD_MUTEX_ERRORCHECK` in Debug builds!)
   - `pthread_mutex_init(&ring->lock, &mattr)`
3. Initialize `pthread_condattr_t cattr`:
   - `pthread_condattr_init(&cattr)`
   - `pthread_condattr_setpshared(&cattr, PTHREAD_PROCESS_SHARED)`
   - `pthread_cond_init(&ring->not_full, &cattr)`
   - `pthread_cond_init(&ring->not_empty, &cattr)`
4. Set `magic = SHM_RING_MAGIC`, `version = SHM_RING_VERSION`, `capacity = SHM_RING_CAPACITY`, `total_producers = P`, `active_producers = P`.

---

## 4. Producer & Consumer Synchronization Protocol

### 4.1 Producer Push (`shm_ring_push_batch`)

Each producer `p ∈ {0 .. P-1}` reads its dedicated `pid_p.btrace` file (via `mmap`) and pushes slices of up to `batch_size` (default `32`, configurable via `--batch-size` to control interleaving granularity):

```c
int shm_ring_push_batch(ShmRingBuffer* r, const TraceRecord* recs, size_t count) {
    size_t pushed = 0;
    while (pushed < count) {
        pthread_mutex_lock(&r->lock);
        while (!r->shutdown_requested && (r->write_idx - r->read_idx) >= r->capacity) {
            r->producer_wait_events++;
            pthread_cond_wait(&r->not_full, &r->lock);
        }
        if (r->shutdown_requested) {
            pthread_mutex_unlock(&r->lock);
            return -1;
        }
        size_t avail = (size_t)(r->capacity - (r->write_idx - r->read_idx));
        size_t chunk = (count - pushed < avail) ? (count - pushed) : avail;
        for (size_t i = 0; i < chunk; ++i) {
            r->slots[(r->write_idx + i) & SHM_RING_MASK] = recs[pushed + i];
        }
        r->write_idx += chunk;
        r->total_enqueued += chunk;
        pushed += chunk;
        pthread_cond_signal(&r->not_empty);
        pthread_mutex_unlock(&r->lock);
    }
    return 0;
}
```

When a producer finishes its trace file, it MUST call `shm_ring_producer_done(r)`:
- Locks `r->lock`, decrements `r->active_producers`, and calls `pthread_cond_broadcast(&r->not_empty)` (and `not_full` on error) before unlocking.

### 4.2 Consumer Pop (`shm_ring_pop_batch`)

The consumer loops calling `shm_ring_pop_batch(r, out_buf, max_count)`:
1. Locks `r->lock`.
2. Loops `while ((r->write_idx == r->read_idx) && r->active_producers > 0 && !r->shutdown_requested)`:
   - Increments `r->consumer_wait_events`.
   - Waits on `pthread_cond_wait(&r->not_empty, &r->lock)`.
3. If `r->write_idx == r->read_idx` (meaning `active_producers == 0` or `shutdown_requested == 1`):
   - Unlocks `r->lock` and returns `0` (clean EOF).
4. Copies `chunk = min(max_count, r->write_idx - r->read_idx)` records into `out_buf`, advances `r->read_idx += chunk`, increments `r->total_dequeued += chunk`.
5. Calls `pthread_cond_broadcast(&r->not_full)` (broadcast rather than signal, since multiple producers may be blocked on full buffer!).
6. Unlocks `r->lock` and returns `chunk`.

### 4.3 Safety & Liveness Invariants

| Invariant | Mechanism |
| :--- | :--- |
| **No Busy-Waiting** | All full/empty waits block inside kernel futex via `pthread_cond_wait`. |
| **No Lost Wakeups** | All predicates (`write_idx - read_idx`, `active_producers`, `shutdown_requested`) are read and mutated strictly while holding `r->lock`, always inside `while` loops (spurious-wakeup safe). |
| **No Deadlock** | Single lock hierarchy (only `r->lock` is acquired in IPC layer; simulator never acquires `r->lock` while holding any other lock). `pthread_cond_broadcast` prevents stranded producers/consumer on shutdown. |
| **No Data Races** | Every slot index `k` is owned exclusively by a producer while inside `lock` before `write_idx` advances, and exclusively by consumer before `read_idx` advances. Verified clean under ThreadSanitizer (`-fsanitize=thread`). |
| **Exact Conservation** | Upon clean completion, `total_enqueued == total_dequeued == sum_p(trace_len_p)`. |

---

## 5. Crash & Signal-Safe Shared Memory Cleanup

Orphaned POSIX shared memory segments persist in `/dev/shm` until reboot if not unlinked! Production cleanup MUST obey:

1. **Immediate Unlink Option (Threads Mode):** In `--mode threads`, the creator MAY call `shm_unlink(shm_name)` immediately after `mmap` succeeds (POSIX guarantees the backing memory remains valid until all mappings close, guaranteeing **0% leak even on `SIGKILL`**!).
2. **Fork-Then-Unlink (Processes Mode):** In `--mode processes`, after all `fork()`ed child processes have inherited or attached to `shm_name` (or inherited the `mmap` pointer directly via `MAP_SHARED` across `fork()`), the parent calls `shm_unlink(shm_name)` before producers begin streaming — again guaranteeing zero `/dev/shm` leaks even on crash!
3. **Signal Handler:** Install `sigaction` for `SIGINT` and `SIGTERM` that sets an `atomic_sig_atomic_t g_stop = 1`. A watcher or polling check sets `ring->shutdown_requested = 1` and broadcasts both condition variables, allowing clean `pthread_join` / `waitpid`, `pthread_mutex_destroy`, `munmap`, and `shm_unlink`.

---

## 6. `belady-concurrent` CLI Specification

```text
Usage: belady-concurrent [OPTIONS]

Required:
  --trace-dir <dir>        Directory containing pid_0.btrace .. pid_{P-1}.btrace
                           (or repeat --stream <path.btrace> multiple times)
  --policy <name>          Online policy: fifo | lru | clock | ai_linear | ai_tree
  --frames <F>             Physical RAM frames (>= 1)

Optional:
  --mode <mode>            threads (default, pthreads) | processes (fork + POSIX SHM)
  --batch-size <B>         Records per producer push batch (default: 32, range [1, 512])
  --alloc-mode <mode>      global (default) | local_equal
  --record-realized <path> Save exact realized interleaved stream as canonical .btrace
  --output-json <path>     Write structured JSON including VM + IPC telemetry
  --help                   Print usage and exit 0
```

**JSON Telemetry Extension:** Output JSON includes all fields from `SPEC-002` § 6.2 plus an `ipc_telemetry` block:
```json
"ipc_telemetry": {
  "mode": "threads",
  "num_producers": 4,
  "batch_size": 32,
  "shm_capacity_records": 4096,
  "total_enqueued": 500000,
  "total_dequeued": 500000,
  "producer_wait_events": 142,
  "consumer_wait_events": 19,
  "end_to_end_wall_ms": 214.6
}
```
