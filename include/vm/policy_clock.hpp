#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "vm/policy.hpp"

namespace belady {

/* O(1) Amortized Second-Chance CLOCK Policy (SPEC-002 § 5.3) */
class PolicyCLOCK final : public ReplacementPolicy {
public:
    const char* name() const noexcept override { return "clock"; }

    void init(uint32_t num_frames,
              uint32_t /*page_shift*/,
              const TraceRecord* /*trace*/,
              size_t /*trace_len*/) override {
        if (num_frames == 0) {
            throw std::invalid_argument("PolicyCLOCK requires num_frames >= 1");
        }
        ref_bit_.assign(num_frames, 0u);
        num_frames_ = num_frames;
        hand_ = 0u;
    }

    void on_hit(uint32_t frame_id, const TraceRecord& /*rec*/, uint64_t /*step*/) override {
        ref_bit_[frame_id] = 1u;
    }

    uint32_t select_victim(const TraceRecord& /*rec*/, uint64_t /*step*/) override {
        while (true) {
            if (ref_bit_[hand_] == 0u) {
                const uint32_t victim = hand_;
                hand_ = (hand_ + 1u) % num_frames_;
                return victim;
            }
            ref_bit_[hand_] = 0u;
            hand_ = (hand_ + 1u) % num_frames_;
        }
    }

    void on_insert(uint32_t frame_id, const TraceRecord& /*rec*/, uint64_t /*step*/) override {
        ref_bit_[frame_id] = 1u;
    }

private:
    std::vector<uint8_t> ref_bit_;
    uint32_t num_frames_ = 0u;
    uint32_t hand_       = 0u;
};

} // namespace belady
