#pragma once

#include <stdexcept>
#include <vector>

#include "vm/policy.hpp"

namespace belady {

/* O(1) Circular-Queue FIFO Page Replacement Policy (SPEC-002 § 5.1) */
class PolicyFIFO final : public ReplacementPolicy {
public:
    const char* name() const noexcept override { return "fifo"; }

    void init(uint32_t num_frames,
              uint32_t /*page_shift*/,
              const TraceRecord* /*trace*/,
              size_t /*trace_len*/) override {
        if (num_frames == 0) {
            throw std::invalid_argument("PolicyFIFO requires num_frames >= 1");
        }
        queue_.assign(num_frames, 0u);
        cap_ = num_frames;
        head_ = 0;
        tail_ = 0;
        size_ = 0;
    }

    void on_hit(uint32_t /*frame_id*/, const TraceRecord& /*rec*/, uint64_t /*step*/) override {}

    uint32_t select_victim(const TraceRecord& /*rec*/, uint64_t /*step*/) override {
        if (size_ == 0) {
            throw std::logic_error("PolicyFIFO::select_victim called on empty pool");
        }
        const uint32_t victim = queue_[head_];
        head_ = (head_ + 1u) % cap_;
        --size_;
        return victim;
    }

    void on_insert(uint32_t frame_id, const TraceRecord& /*rec*/, uint64_t /*step*/) override {
        if (size_ >= cap_) {
            throw std::logic_error("PolicyFIFO::on_insert called on full pool");
        }
        queue_[tail_] = frame_id;
        tail_ = (tail_ + 1u) % cap_;
        ++size_;
    }

private:
    std::vector<uint32_t> queue_;
    uint32_t cap_  = 0;
    uint32_t head_ = 0;
    uint32_t tail_ = 0;
    uint32_t size_ = 0;
};

} // namespace belady
