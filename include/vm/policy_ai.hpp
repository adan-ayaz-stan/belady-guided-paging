#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/timing.h"
#include "predictor/features.h"
#include "predictor/predictor.h"
#include "vm/policy.hpp"

namespace belady {

/*
 * Hawkeye-Inspired 3-Bit RRIP AI-Guided Replacement Policy (SPEC-002 § 5.5).
 * Maintains 8 intrusive doubly-linked priority buckets (rrpv in 0..7):
 *   - CACHE_AVERSE (0)   -> inserted/moved to RRPV = 7 (immediate eviction tier)
 *   - CACHE_FRIENDLY (1) -> inserted/moved to RRPV = 0 with gentle periodic aging across 0..5 -> 1..6
 *   - Victim selection   -> LRU tail of RRPV = 7 (shifting all buckets up if RRPV = 7 is empty)
 */
class PolicyAI final : public ReplacementPolicy {
public:
    PolicyAI(PredictorBackend backend, bool measure_latency)
        : backend_(backend), measure_latency_(measure_latency) {}

    ~PolicyAI() override {
        feature_tracker_destroy(&tracker_);
    }

    const char* name() const noexcept override {
        return (backend_ == PREDICTOR_BACKEND_TREE) ? "ai_tree" : "ai_linear";
    }

    void init(uint32_t num_frames,
              uint32_t page_shift,
              const TraceRecord* /*trace*/,
              size_t /*trace_len*/) override {
        if (num_frames == 0) {
            throw std::invalid_argument("PolicyAI requires num_frames >= 1");
        }
        num_frames_ = num_frames;
        page_shift_ = page_shift;
        age_interval_ = std::max<uint32_t>(1u, num_frames / 8u);
        friendly_inserts_since_age_ = 0u;

        prev_.assign(num_frames, kNone);
        next_.assign(num_frames, kNone);
        rrpv_.assign(num_frames, 0u);
        in_bucket_.assign(num_frames, 0u);
        head_.fill(kNone);
        tail_.fill(kNone);
        bucket_sizes_.fill(0u);

        feature_tracker_destroy(&tracker_);
        if (!feature_tracker_init(&tracker_, num_frames)) {
            throw std::runtime_error("PolicyAI failed to initialize FeatureTracker");
        }

        predictions_total_ = 0;
        predicted_friendly_ = 0;
        predicted_averse_ = 0;
        latencies_ns_.clear();
        if (measure_latency_) {
            latencies_ns_.reserve(65536);
        }
    }

    void on_hit(uint32_t frame_id, const TraceRecord& rec, uint64_t step) override {
        const PredictorLabel pred = classify(rec, step, true);
        if (in_bucket_[frame_id]) {
            unlink(frame_id);
        }
        const uint8_t target_bucket = (pred == PRED_CACHE_FRIENDLY) ? 0u : 7u;
        push_front(frame_id, target_bucket);
    }

    uint32_t select_victim(const TraceRecord& /*rec*/, uint64_t /*step*/) override {
        int b_max = 7;
        while (b_max >= 0 && head_[static_cast<size_t>(b_max)] == kNone) {
            --b_max;
        }
        if (b_max < 0) {
            throw std::logic_error("PolicyAI::select_victim called on empty pool");
        }

        if (b_max < 7) {
            const uint8_t delta = static_cast<uint8_t>(7 - b_max);
            for (int b = b_max; b >= 0; --b) {
                const size_t src = static_cast<size_t>(b);
                const size_t dst = static_cast<size_t>(b + delta);
                head_[dst] = head_[src];
                tail_[dst] = tail_[src];
                bucket_sizes_[dst] = bucket_sizes_[src];
                head_[src] = kNone;
                tail_[src] = kNone;
                bucket_sizes_[src] = 0u;
                for (uint32_t cur = head_[dst]; cur != kNone; cur = next_[cur]) {
                    rrpv_[cur] = static_cast<uint8_t>(dst);
                }
            }
        }

        const uint32_t victim = tail_[7];
        unlink(victim);
        return victim;
    }

    void on_insert(uint32_t frame_id, const TraceRecord& rec, uint64_t step) override {
        const PredictorLabel pred = classify(rec, step, false);
        if (in_bucket_[frame_id]) {
            unlink(frame_id);
        }

        if (pred == PRED_CACHE_AVERSE) {
            push_front(frame_id, 7u);
        } else {
            ++friendly_inserts_since_age_;
            if (friendly_inserts_since_age_ >= age_interval_) {
                friendly_inserts_since_age_ = 0u;
                age_friendly_tiers();
            }
            push_front(frame_id, 0u);
        }
    }

    void export_policy_stats(PolicyTelemetry& out) const noexcept override {
        out = PolicyTelemetry{};
        out.has_ai_telemetry = true;
        out.predictions_total = predictions_total_;
        out.predicted_friendly = predicted_friendly_;
        out.predicted_averse = predicted_averse_;

        if (!latencies_ns_.empty()) {
            std::vector<uint64_t> sorted = latencies_ns_;
            std::sort(sorted.begin(), sorted.end());
            const size_t n = sorted.size();
            double sum = 0.0;
            for (uint64_t ns : sorted) {
                sum += static_cast<double>(ns);
            }
            out.inference_latency_mean_us = (sum / static_cast<double>(n)) / 1000.0;
            out.inference_latency_p50_us = static_cast<double>(sorted[(n * 50u) / 100u]) / 1000.0;
            out.inference_latency_p95_us = static_cast<double>(sorted[(n * 95u) / 100u]) / 1000.0;
            out.inference_latency_p99_us =
                static_cast<double>(sorted[std::min(n - 1u, (n * 99u) / 100u)]) / 1000.0;
        }
    }

    /* Structural invariant checker for unit tests (SPEC-006 § 2.3) */
    bool verify_invariants(uint32_t expected_resident) const noexcept {
        uint32_t total = 0u;
        std::vector<uint8_t> seen(num_frames_, 0u);
        for (uint8_t b = 0; b < 8u; ++b) {
            uint32_t count = 0u;
            uint32_t prev = kNone;
            for (uint32_t cur = head_[b]; cur != kNone; cur = next_[cur]) {
                if (cur >= num_frames_ || seen[cur] || !in_bucket_[cur] || rrpv_[cur] != b ||
                    prev_[cur] != prev) {
                    return false;
                }
                seen[cur] = 1u;
                prev = cur;
                ++count;
            }
            if (prev != tail_[b] || count != bucket_sizes_[b]) {
                return false;
            }
            total += count;
        }
        return total == expected_resident;
    }

private:
    static constexpr uint32_t kNone = UINT32_MAX;

    PredictorLabel classify(const TraceRecord& rec, uint64_t step, bool is_hit) {
        FeatureInput feat {};
        feature_tracker_extract_and_update(&tracker_, &rec, page_shift_, step, is_hit, &feat);

        PredictorLabel label;
        if (measure_latency_) {
            const uint64_t t0 = belady_now_ns();
            label = predictor_predict(backend_, &feat);
            const uint64_t t1 = belady_now_ns();
            if (latencies_ns_.size() < 200000u) {
                latencies_ns_.push_back((t1 >= t0) ? (t1 - t0) : 0ULL);
            }
        } else {
            label = predictor_predict(backend_, &feat);
        }

        ++predictions_total_;
        if (label == PRED_CACHE_FRIENDLY) {
            ++predicted_friendly_;
        } else {
            ++predicted_averse_;
        }
        return label;
    }

    void unlink(uint32_t id) noexcept {
        const uint8_t b = rrpv_[id];
        const uint32_t p = prev_[id];
        const uint32_t n = next_[id];
        if (p != kNone) {
            next_[p] = n;
        } else {
            head_[b] = n;
        }
        if (n != kNone) {
            prev_[n] = p;
        } else {
            tail_[b] = p;
        }
        prev_[id] = kNone;
        next_[id] = kNone;
        in_bucket_[id] = 0u;
        --bucket_sizes_[b];
    }

    void push_front(uint32_t id, uint8_t b) noexcept {
        rrpv_[id] = b;
        prev_[id] = kNone;
        next_[id] = head_[b];
        if (head_[b] != kNone) {
            prev_[head_[b]] = id;
        } else {
            tail_[b] = id;
        }
        head_[b] = id;
        in_bucket_[id] = 1u;
        ++bucket_sizes_[b];
    }

    /* Gentle aging of friendly tiers: buckets 5->6, 4->5, ..., 0->1 (never pushing directly into 7) */
    void age_friendly_tiers() noexcept {
        for (int b = 5; b >= 0; --b) {
            const size_t src = static_cast<size_t>(b);
            const size_t dst = static_cast<size_t>(b + 1);
            if (head_[src] == kNone) {
                continue;
            }
            for (uint32_t cur = head_[src]; cur != kNone; cur = next_[cur]) {
                rrpv_[cur] = static_cast<uint8_t>(dst);
            }
            if (head_[dst] == kNone) {
                head_[dst] = head_[src];
                tail_[dst] = tail_[src];
                bucket_sizes_[dst] = bucket_sizes_[src];
            } else {
                /* Splice src list onto MRU front of dst so older dst entries stay nearer tail */
                next_[tail_[src]] = head_[dst];
                prev_[head_[dst]] = tail_[src];
                head_[dst] = head_[src];
                bucket_sizes_[dst] += bucket_sizes_[src];
            }
            head_[src] = kNone;
            tail_[src] = kNone;
            bucket_sizes_[src] = 0u;
        }
    }

    PredictorBackend backend_;
    bool measure_latency_ = false;
    uint32_t num_frames_ = 0u;
    uint32_t page_shift_ = 12u;
    uint32_t age_interval_ = 1u;
    uint32_t friendly_inserts_since_age_ = 0u;

    std::vector<uint32_t> prev_;
    std::vector<uint32_t> next_;
    std::vector<uint8_t>  rrpv_;
    std::vector<uint8_t>  in_bucket_;
    std::array<uint32_t, 8> head_{};
    std::array<uint32_t, 8> tail_{};
    std::array<uint32_t, 8> bucket_sizes_{};

    FeatureTracker tracker_{};
    uint64_t predictions_total_ = 0;
    uint64_t predicted_friendly_ = 0;
    uint64_t predicted_averse_ = 0;
    std::vector<uint64_t> latencies_ns_;
};

} // namespace belady
