#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/hash_utils.h"
#include "vm/policy.hpp"

namespace belady {

/*
 * Exact Offline Belady's MIN Oracle (SPEC-002 § 5.4).
 * - O(N) backward preprocessing computes next_use[step] (UINT64_MAX if never referenced again).
 * - O(log F) indexed binary max-heap updates keys on HIT and evicts max(next_use), breaking
 *   ties deterministically by smallest frame_id.
 */
class PolicyBelady final : public ReplacementPolicy {
public:
    const char* name() const noexcept override { return "belady"; }

    void init(uint32_t num_frames,
              uint32_t page_shift,
              const TraceRecord* trace,
              size_t trace_len) override {
        if (num_frames == 0) {
            throw std::invalid_argument("PolicyBelady requires num_frames >= 1");
        }
        if (trace == nullptr && trace_len > 0) {
            throw std::invalid_argument(
                "PolicyBelady requires full offline trace buffer (cannot run in live streaming mode)");
        }

        num_frames_ = num_frames;
        heap_.clear();
        heap_.reserve(num_frames);
        pos_.assign(num_frames, kNone);

        /* O(N) backward pass computing exact next-use step index for every access */
        next_use_.assign(trace_len, UINT64_MAX);
        if (trace_len > 0) {
            std::unordered_map<PageId, uint64_t, PageIdHash> last_seen;
            last_seen.reserve(4096);
            for (size_t idx = trace_len; idx-- > 0;) {
                TraceRecord r {};
                std::memcpy(&r, &trace[idx], sizeof(TraceRecord));
                const PageId key{r.pid, r.vaddr >> page_shift};
                auto it = last_seen.find(key);
                if (it != last_seen.end()) {
                    next_use_[idx] = it->second;
                    it->second = static_cast<uint64_t>(idx);
                } else {
                    last_seen.emplace(key, static_cast<uint64_t>(idx));
                }
            }
        }
    }

    void on_hit(uint32_t frame_id, const TraceRecord& /*rec*/, uint64_t step) override {
        const uint32_t idx = pos_[frame_id];
        if (idx == kNone) {
            throw std::logic_error("PolicyBelady::on_hit called for non-resident frame");
        }
        const uint64_t nu = (step < next_use_.size()) ? next_use_[static_cast<size_t>(step)] : UINT64_MAX;
        heap_[idx].next_use = nu;
        sift_up(idx);
        sift_down(pos_[frame_id]);
    }

    uint32_t select_victim(const TraceRecord& /*rec*/, uint64_t /*step*/) override {
        if (heap_.empty()) {
            throw std::logic_error("PolicyBelady::select_victim called on empty pool");
        }
        const uint32_t victim = heap_[0].frame_id;
        pos_[victim] = kNone;

        if (heap_.size() > 1) {
            heap_[0] = heap_.back();
            heap_.pop_back();
            pos_[heap_[0].frame_id] = 0u;
            sift_down(0u);
        } else {
            heap_.pop_back();
        }
        return victim;
    }

    void on_insert(uint32_t frame_id, const TraceRecord& /*rec*/, uint64_t step) override {
        const uint64_t nu = (step < next_use_.size()) ? next_use_[static_cast<size_t>(step)] : UINT64_MAX;
        const uint32_t idx = static_cast<uint32_t>(heap_.size());
        heap_.push_back({nu, frame_id});
        pos_[frame_id] = idx;
        sift_up(idx);
    }

    const std::vector<uint64_t>& next_use_table() const noexcept { return next_use_; }

private:
    static constexpr uint32_t kNone = UINT32_MAX;

    struct PageId {
        uint32_t pid;
        uint64_t vpn;
        bool operator==(const PageId& o) const noexcept {
            return pid == o.pid && vpn == o.vpn;
        }
    };

    struct PageIdHash {
        size_t operator()(const PageId& k) const noexcept {
            return static_cast<size_t>(
                belady_mix64((static_cast<uint64_t>(k.pid) << 44) ^ (k.vpn & 0x0FFFFFFFFFFFULL)));
        }
    };

    struct HeapEntry {
        uint64_t next_use;
        uint32_t frame_id;
    };

    /* True iff `a` has strictly higher eviction priority than `b` (SPEC-002 § 5.4 tie-breaking) */
    static inline bool higher_priority(const HeapEntry& a, const HeapEntry& b) noexcept {
        if (a.next_use != b.next_use) {
            return a.next_use > b.next_use;
        }
        return a.frame_id < b.frame_id;
    }

    void swap_nodes(uint32_t i, uint32_t j) noexcept {
        std::swap(heap_[i], heap_[j]);
        pos_[heap_[i].frame_id] = i;
        pos_[heap_[j].frame_id] = j;
    }

    void sift_up(uint32_t idx) noexcept {
        while (idx > 0u) {
            const uint32_t parent = (idx - 1u) >> 1;
            if (higher_priority(heap_[idx], heap_[parent])) {
                swap_nodes(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    void sift_down(uint32_t idx) noexcept {
        const uint32_t n = static_cast<uint32_t>(heap_.size());
        while (true) {
            const uint32_t left = (idx << 1) + 1u;
            const uint32_t right = left + 1u;
            uint32_t best = idx;
            if (left < n && higher_priority(heap_[left], heap_[best])) {
                best = left;
            }
            if (right < n && higher_priority(heap_[right], heap_[best])) {
                best = right;
            }
            if (best != idx) {
                swap_nodes(idx, best);
                idx = best;
            } else {
                break;
            }
        }
    }

    uint32_t num_frames_ = 0u;
    std::vector<uint64_t>  next_use_;
    std::vector<HeapEntry> heap_;
    std::vector<uint32_t>  pos_;
};

} // namespace belady
