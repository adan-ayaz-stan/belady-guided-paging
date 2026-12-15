#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/trace_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BELADY_PC_HASH_BUCKETS     256u
#define BELADY_REGION_HASH_BUCKETS 128u
#define BELADY_STRIDE_CLASSES      9u
#define BELADY_STRIDE_STREAKS      4u
#define BELADY_RECENCY_BUCKETS     8u
#define BELADY_PAGE_HIT_BUCKETS    8u
#define BELADY_PC_HIT_OCTILES      8u
#define BELADY_PC_STRIDE_CROSS     64u
#define BELADY_LINEAR_FEATURE_DIM  487u

/* Bit-exact online feature tuple shared between C runtime and Python offline trainer (SPEC-004 § 3.3) */
typedef struct {
    uint16_t pc_bucket;            /* [0..255] */
    uint16_t region_bucket;        /* [0..127] */
    uint8_t  stride_class;         /* [0..8]   */
    uint8_t  stride_streak_bucket; /* [0..3]   */
    uint8_t  recency_bucket;       /* [0..7]   */
    uint8_t  page_hit_bucket;      /* [0..7]   */
    uint8_t  pc_hit_octile;        /* [0..7]   */
    uint8_t  op_is_write;          /* {0, 1}   */
    uint8_t  is_hit;               /* {0, 1}   */
    uint8_t  pc_stride_cross;      /* [0..63]  */
} FeatureInput;

typedef struct {
    uint64_t last_vpn;
    int64_t  last_stride;
    uint16_t stride_streak;
    uint16_t pc_accesses;
    uint16_t pc_hits;
    uint16_t reserved;
} PcTrackerEntry;

typedef struct {
    uint64_t vpn;
    uint64_t last_step;
    uint32_t pid;
    uint8_t  page_hits;
    uint8_t  occupied;
    uint16_t reserved;
    uint32_t fifo_prev; /* Intrusive LRU/FIFO ring for bounded 4*F eviction */
    uint32_t fifo_next;
} ShadowPageNode;

/* O(F)-memory, O(1)-time online feature tracker (zero dynamic allocation per access) */
typedef struct {
    uint32_t num_frames;
    uint32_t shadow_capacity; /* 4 * num_frames */
    uint32_t table_mask;      /* Power-of-two hash table size - 1 */
    uint32_t shadow_size;
    uint32_t fifo_head;       /* Oldest entry to evict when shadow full */
    uint32_t fifo_tail;       /* Most recently inserted/updated entry */
    uint32_t free_cursor;     /* Next unallocated node index [0..shadow_capacity) */
    PcTrackerEntry pc_table[BELADY_PC_HASH_BUCKETS];
    ShadowPageNode* nodes;    /* Array of length shadow_capacity */
    uint32_t* hash_buckets;   /* Open-addressed table of length table_mask + 1 (UINT32_MAX = empty) */
    uint32_t* next_in_bucket; /* Chaining array of length shadow_capacity (UINT32_MAX = end) */
} FeatureTracker;

bool feature_tracker_init(FeatureTracker* tracker, uint32_t num_frames);
void feature_tracker_destroy(FeatureTracker* tracker);
void feature_tracker_reset(FeatureTracker* tracker);

/* Extracts features BEFORE updating tracker state, then updates state for (rec, step, is_hit). */
void feature_tracker_extract_and_update(FeatureTracker* tracker,
                                        const TraceRecord* rec,
                                        uint32_t page_shift,
                                        uint64_t step,
                                        bool is_hit,
                                        FeatureInput* out_features);

#ifdef __cplusplus
}
#endif
