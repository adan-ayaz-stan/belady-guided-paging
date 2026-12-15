#pragma once

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/trace_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define BELADY_ALIGNAS(n) alignas(n)
#else
#define BELADY_ALIGNAS(n) _Alignas(n)
#endif

#define SHM_RING_MAGIC        0x524D4853u /* "SHMR" */
#define SHM_RING_VERSION      1u
#define SHM_RING_CAPACITY     4096u       /* Max power-of-2 slots (4096 * 32B = 128 KiB) */
#define SHM_DEFAULT_BATCH     32u
#define SHM_NAME_MAX_LEN      64u

/*
 * Cache-line-aligned MPSC bounded ring buffer residing in POSIX shared memory
 * (SPEC-003 § 3.2). Synchronized with PTHREAD_PROCESS_SHARED mutex & condvars
 * so it operates identically across pthreads and forked OS processes.
 */
typedef struct {
    BELADY_ALIGNAS(64) uint32_t magic;
    uint32_t version;
    uint32_t capacity;             /* Active capacity <= SHM_RING_CAPACITY (power of 2) */
    uint32_t mask;                 /* capacity - 1 */
    uint32_t total_producers;
    uint32_t active_producers;     /* Decremented when each producer finishes */
    uint32_t shutdown_requested;   /* Set to 1 on error or SIGINT/SIGTERM */
    uint32_t reserved_pad;

    /* Process-shared synchronization primitives */
    BELADY_ALIGNAS(64) pthread_mutex_t lock;
    pthread_cond_t not_full;
    pthread_cond_t not_empty;

    /* Ring indices & IPC telemetry (all protected by lock) */
    BELADY_ALIGNAS(64) uint64_t write_idx;
    uint64_t read_idx;
    uint64_t total_enqueued;
    uint64_t total_dequeued;
    uint64_t producer_wait_events;
    uint64_t consumer_wait_events;

    /* Ring payload */
    BELADY_ALIGNAS(64) TraceRecord slots[SHM_RING_CAPACITY];
} ShmRingBuffer;

typedef struct {
    ShmRingBuffer* ring;
    char shm_name[SHM_NAME_MAX_LEN];
    bool is_owner;
    bool unlinked;
} ShmRingHandle;

/* Create and initialize a new POSIX shared-memory ring buffer */
int shm_ring_create_with_capacity(ShmRingHandle* out,
                                  uint32_t num_producers,
                                  uint32_t capacity,
                                  bool unlink_immediately);

static inline int shm_ring_create(ShmRingHandle* out,
                                  uint32_t num_producers,
                                  bool unlink_immediately) {
    return shm_ring_create_with_capacity(out, num_producers, SHM_RING_CAPACITY, unlink_immediately);
}

/* Attach to an existing named POSIX shared-memory ring buffer (for separate processes) */
int shm_ring_attach(ShmRingHandle* out, const char* shm_name);

/* Explicitly unlink the POSIX shared memory object from /dev/shm (safe to call once) */
int shm_ring_unlink(ShmRingHandle* handle);

/* Destroy sync primitives (if owner), munmap, and unlink if still present */
void shm_ring_destroy(ShmRingHandle* handle);

/* Producer: push `count` records into ring buffer (blocks on not_full; returns 0 or -1 on shutdown) */
int shm_ring_push_batch(ShmRingBuffer* r, const TraceRecord* recs, size_t count);

/* Producer: mark this producer finished and wake consumer */
void shm_ring_producer_done(ShmRingBuffer* r);

/* Consumer: pop up to `max_count` records (blocks on not_empty; returns 0 on clean EOF/shutdown) */
size_t shm_ring_pop_batch(ShmRingBuffer* r, TraceRecord* out_buf, size_t max_count);

/* Signal graceful shutdown and wake all blocked producers and consumer */
void shm_ring_request_shutdown(ShmRingBuffer* r);

#ifdef __cplusplus
}
#endif
