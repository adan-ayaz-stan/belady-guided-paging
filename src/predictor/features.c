#include "predictor/features.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "common/hash_utils.h"

#define INVALID_IDX UINT32_MAX

static uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 16u) return 16u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static uint8_t classify_stride(int64_t d) {
    if (d == INT64_MAX) return 0u;
    if (d == 0) return 1u;
    if (d == 1) return 2u;
    if (d == -1) return 3u;
    if (d >= 2 && d <= 8) return 4u;
    if (d >= 9 && d <= 64) return 5u;
    if (d > 64) return 6u;
    if (d >= -64 && d <= -2) return 7u;
    return 8u;
}

static uint8_t bucket_stride_streak(uint16_t streak) {
    if (streak == 0u) return 0u;
    if (streak <= 2u) return 1u;
    if (streak <= 7u) return 2u;
    return 3u;
}

static uint8_t bucket_recency(uint64_t gap, uint32_t num_frames) {
    const uint64_t f = (num_frames == 0u) ? 1ULL : (uint64_t)num_frames;
    const uint64_t q = (gap * 4ULL) / f;
    if (q == 0ULL) return 0u;
    if (q == 1ULL) return 1u;
    if (q <= 3ULL) return 2u;
    if (q <= 7ULL) return 3u;
    if (q <= 11ULL) return 4u;
    if (q <= 15ULL) return 5u;
    return 6u;
}

static uint8_t bucket_page_hits(uint8_t hits) {
    if (hits == 0u) return 0u;
    if (hits == 1u) return 1u;
    if (hits == 2u) return 2u;
    if (hits <= 4u) return 3u;
    if (hits <= 8u) return 4u;
    if (hits <= 16u) return 5u;
    if (hits <= 32u) return 6u;
    return 7u;
}

static inline uint32_t shadow_hash_slot(uint32_t pid, uint64_t vpn, uint32_t mask) {
    const uint64_t key = ((uint64_t)pid << 44) ^ (vpn & 0x0FFFFFFFFFFFULL);
    return (uint32_t)(belady_mix64(key) & (uint64_t)mask);
}

static uint32_t shadow_find(const FeatureTracker* t, uint32_t pid, uint64_t vpn) {
    const uint32_t slot = shadow_hash_slot(pid, vpn, t->table_mask);
    uint32_t idx = t->hash_buckets[slot];
    while (idx != INVALID_IDX) {
        if (t->nodes[idx].pid == pid && t->nodes[idx].vpn == vpn) {
            return idx;
        }
        idx = t->next_in_bucket[idx];
    }
    return INVALID_IDX;
}

static void shadow_unlink_fifo(FeatureTracker* t, uint32_t idx) {
    const uint32_t prev = t->nodes[idx].fifo_prev;
    const uint32_t next = t->nodes[idx].fifo_next;
    if (prev != INVALID_IDX) {
        t->nodes[prev].fifo_next = next;
    } else {
        t->fifo_head = next;
    }
    if (next != INVALID_IDX) {
        t->nodes[next].fifo_prev = prev;
    } else {
        t->fifo_tail = prev;
    }
    t->nodes[idx].fifo_prev = INVALID_IDX;
    t->nodes[idx].fifo_next = INVALID_IDX;
}

static void shadow_push_tail(FeatureTracker* t, uint32_t idx) {
    t->nodes[idx].fifo_prev = t->fifo_tail;
    t->nodes[idx].fifo_next = INVALID_IDX;
    if (t->fifo_tail != INVALID_IDX) {
        t->nodes[t->fifo_tail].fifo_next = idx;
    } else {
        t->fifo_head = idx;
    }
    t->fifo_tail = idx;
}

static void shadow_hash_remove(FeatureTracker* t, uint32_t idx) {
    const uint32_t slot = shadow_hash_slot(t->nodes[idx].pid, t->nodes[idx].vpn, t->table_mask);
    uint32_t cur = t->hash_buckets[slot];
    uint32_t prev = INVALID_IDX;
    while (cur != INVALID_IDX) {
        if (cur == idx) {
            if (prev == INVALID_IDX) {
                t->hash_buckets[slot] = t->next_in_bucket[cur];
            } else {
                t->next_in_bucket[prev] = t->next_in_bucket[cur];
            }
            t->next_in_bucket[cur] = INVALID_IDX;
            return;
        }
        prev = cur;
        cur = t->next_in_bucket[cur];
    }
}

static void shadow_hash_insert(FeatureTracker* t, uint32_t idx) {
    const uint32_t slot = shadow_hash_slot(t->nodes[idx].pid, t->nodes[idx].vpn, t->table_mask);
    t->next_in_bucket[idx] = t->hash_buckets[slot];
    t->hash_buckets[slot] = idx;
}

bool feature_tracker_init(FeatureTracker* tracker, uint32_t num_frames) {
    if (!tracker || num_frames == 0u) return false;
    memset(tracker, 0, sizeof(*tracker));

    const uint32_t cap = (num_frames > (UINT32_MAX / 4u)) ? (UINT32_MAX / 4u) : (num_frames * 4u);
    const uint32_t buckets = next_pow2_u32(cap * 2u);

    tracker->num_frames = num_frames;
    tracker->shadow_capacity = cap;
    tracker->table_mask = buckets - 1u;

    tracker->nodes = (ShadowPageNode*)calloc(cap, sizeof(ShadowPageNode));
    tracker->hash_buckets = (uint32_t*)malloc(buckets * sizeof(uint32_t));
    tracker->next_in_bucket = (uint32_t*)malloc(cap * sizeof(uint32_t));
    if (!tracker->nodes || !tracker->hash_buckets || !tracker->next_in_bucket) {
        feature_tracker_destroy(tracker);
        return false;
    }

    feature_tracker_reset(tracker);
    return true;
}

void feature_tracker_destroy(FeatureTracker* tracker) {
    if (!tracker) return;
    free(tracker->nodes);
    free(tracker->hash_buckets);
    free(tracker->next_in_bucket);
    memset(tracker, 0, sizeof(*tracker));
}

void feature_tracker_reset(FeatureTracker* tracker) {
    if (!tracker || !tracker->nodes) return;
    for (uint32_t i = 0; i < BELADY_PC_HASH_BUCKETS; ++i) {
        tracker->pc_table[i].last_vpn = UINT64_MAX;
        tracker->pc_table[i].last_stride = INT64_MAX;
        tracker->pc_table[i].stride_streak = 0u;
        tracker->pc_table[i].pc_accesses = 0u;
        tracker->pc_table[i].pc_hits = 0u;
        tracker->pc_table[i].reserved = 0u;
    }
    const uint32_t buckets = tracker->table_mask + 1u;
    for (uint32_t i = 0; i < buckets; ++i) {
        tracker->hash_buckets[i] = INVALID_IDX;
    }
    for (uint32_t i = 0; i < tracker->shadow_capacity; ++i) {
        tracker->next_in_bucket[i] = INVALID_IDX;
        tracker->nodes[i].occupied = 0u;
        tracker->nodes[i].fifo_prev = INVALID_IDX;
        tracker->nodes[i].fifo_next = INVALID_IDX;
    }
    tracker->shadow_size = 0u;
    tracker->fifo_head = INVALID_IDX;
    tracker->fifo_tail = INVALID_IDX;
    tracker->free_cursor = 0u;
}

void feature_tracker_extract_and_update(FeatureTracker* tracker,
                                        const TraceRecord* rec,
                                        uint32_t page_shift,
                                        uint64_t step,
                                        bool is_hit,
                                        FeatureInput* out_features) {
    const uint64_t vpn = rec->vaddr >> page_shift;
    const uint16_t pc_bucket = (uint16_t)(belady_mix64(rec->pc) & (BELADY_PC_HASH_BUCKETS - 1u));
    const uint64_t region_vpn = vpn >> 6;
    const uint16_t region_bucket = (uint16_t)(
        belady_mix64(((uint64_t)rec->pid << 48) ^ region_vpn) & (BELADY_REGION_HASH_BUCKETS - 1u));

    PcTrackerEntry* pe = &tracker->pc_table[pc_bucket];
    int64_t d = INT64_MAX;
    if (pe->last_vpn != UINT64_MAX) {
        d = (int64_t)(vpn - pe->last_vpn);
    }
    const uint8_t stride_class = classify_stride(d);

    uint16_t next_streak = 0u;
    if (d != INT64_MAX && d == pe->last_stride && d != 0) {
        next_streak = (pe->stride_streak < 255u) ? (uint16_t)(pe->stride_streak + 1u) : 255u;
    }
    const uint8_t stride_streak_bucket = bucket_stride_streak(next_streak);

    const uint32_t shadow_idx = shadow_find(tracker, rec->pid, vpn);
    uint8_t recency_bucket = 7u; /* Cold / unseen */
    uint8_t page_hit_bucket = 0u;
    if (shadow_idx != INVALID_IDX) {
        const ShadowPageNode* node = &tracker->nodes[shadow_idx];
        const uint64_t gap = (step >= node->last_step) ? (step - node->last_step) : 0ULL;
        recency_bucket = bucket_recency(gap, tracker->num_frames);
        page_hit_bucket = bucket_page_hits(node->page_hits);
    }

    const uint8_t pc_hit_octile = (uint8_t)((pe->pc_accesses == 0u)
                                                ? 3u
                                                : (((uint32_t)pe->pc_hits * 7u) / (uint32_t)pe->pc_accesses));

    const uint8_t op_is_write = (rec->op == MEM_OP_WRITE) ? 1u : 0u;
    const uint8_t hit_flag = is_hit ? 1u : 0u;
    const uint8_t pc_stride_cross = (uint8_t)(
        belady_mix64(((uint64_t)pc_bucket << 8) ^ (uint64_t)stride_class) & (BELADY_PC_STRIDE_CROSS - 1u));

    if (out_features) {
        out_features->pc_bucket = pc_bucket;
        out_features->region_bucket = region_bucket;
        out_features->stride_class = stride_class;
        out_features->stride_streak_bucket = stride_streak_bucket;
        out_features->recency_bucket = recency_bucket;
        out_features->page_hit_bucket = page_hit_bucket;
        out_features->pc_hit_octile = pc_hit_octile;
        out_features->op_is_write = op_is_write;
        out_features->is_hit = hit_flag;
        out_features->pc_stride_cross = pc_stride_cross;
    }

    /* Update per-PC state */
    pe->last_vpn = vpn;
    pe->last_stride = d;
    pe->stride_streak = next_streak;
    pe->pc_accesses = (uint16_t)(pe->pc_accesses + 1u);
    if (is_hit) {
        pe->pc_hits = (uint16_t)(pe->pc_hits + 1u);
    }
    if (pe->pc_accesses >= 255u) {
        pe->pc_accesses >>= 1;
        pe->pc_hits >>= 1;
    }

    /* Update bounded 4*F shadow history table (LRU-ordered eviction) */
    if (shadow_idx != INVALID_IDX) {
        ShadowPageNode* node = &tracker->nodes[shadow_idx];
        node->last_step = step;
        if (is_hit && node->page_hits < 255u) {
            node->page_hits = (uint8_t)(node->page_hits + 1u);
        }
        shadow_unlink_fifo(tracker, shadow_idx);
        shadow_push_tail(tracker, shadow_idx);
    } else {
        uint32_t target = INVALID_IDX;
        if (tracker->free_cursor < tracker->shadow_capacity) {
            target = tracker->free_cursor++;
            tracker->shadow_size++;
        } else {
            target = tracker->fifo_head;
            shadow_unlink_fifo(tracker, target);
            shadow_hash_remove(tracker, target);
        }
        ShadowPageNode* node = &tracker->nodes[target];
        node->pid = rec->pid;
        node->vpn = vpn;
        node->last_step = step;
        node->page_hits = is_hit ? 1u : 0u;
        node->occupied = 1u;
        shadow_hash_insert(tracker, target);
        shadow_push_tail(tracker, target);
    }
}
