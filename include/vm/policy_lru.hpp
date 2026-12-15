#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "vm/policy.hpp"

namespace belady {

/* O(1) Intrusive Flat-Array Doubly-Linked List LRU Policy (SPEC-002 § 5.2) */
class PolicyLRU final : public ReplacementPolicy {
public:
    const char* name() const noexcept override { return "lru"; }

    void init(uint32_t num_frames,
              uint32_t /*page_shift*/,
              const TraceRecord* /*trace*/,
              size_t /*trace_len*/) override {
        if (num_frames == 0) {
            throw std::invalid_argument("PolicyLRU requires num_frames >= 1");
        }
        prev_.assign(num_frames, kNone);
        next_.assign(num_frames, kNone);
        in_list_.assign(num_frames, 0u);
        head_ = kNone;
        tail_ = kNone;
    }

    void on_hit(uint32_t frame_id, const TraceRecord& /*rec*/, uint64_t /*step*/) override {
        if (frame_id == head_) {
            return;
        }
        unlink(frame_id);
        push_front(frame_id);
    }

    uint32_t select_victim(const TraceRecord& /*rec*/, uint64_t /*step*/) override {
        if (tail_ == kNone) {
            throw std::logic_error("PolicyLRU::select_victim called on empty pool");
        }
        const uint32_t victim = tail_;
        unlink(victim);
        return victim;
    }

    void on_insert(uint32_t frame_id, const TraceRecord& /*rec*/, uint64_t /*step*/) override {
        if (in_list_[frame_id]) {
            unlink(frame_id);
        }
        push_front(frame_id);
    }

private:
    static constexpr uint32_t kNone = UINT32_MAX;

    void unlink(uint32_t id) noexcept {
        const uint32_t p = prev_[id];
        const uint32_t n = next_[id];
        if (p != kNone) {
            next_[p] = n;
        } else {
            head_ = n;
        }
        if (n != kNone) {
            prev_[n] = p;
        } else {
            tail_ = p;
        }
        prev_[id] = kNone;
        next_[id] = kNone;
        in_list_[id] = 0u;
    }

    void push_front(uint32_t id) noexcept {
        prev_[id] = kNone;
        next_[id] = head_;
        if (head_ != kNone) {
            prev_[head_] = id;
        } else {
            tail_ = id;
        }
        head_ = id;
        in_list_[id] = 1u;
    }

    std::vector<uint32_t> prev_;
    std::vector<uint32_t> next_;
    std::vector<uint8_t>  in_list_;
    uint32_t head_ = kNone; /* MRU */
    uint32_t tail_ = kNone; /* LRU */
};

} // namespace belady
