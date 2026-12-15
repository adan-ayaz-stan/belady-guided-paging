#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/trace_format.h"

namespace belady {

struct PolicyTelemetry {
    bool     has_ai_telemetry          = false;
    uint64_t predictions_total         = 0;
    uint64_t predicted_friendly        = 0;
    uint64_t predicted_averse          = 0;
    double   inference_latency_p50_us  = 0.0;
    double   inference_latency_p95_us  = 0.0;
    double   inference_latency_p99_us  = 0.0;
    double   inference_latency_mean_us = 0.0;
};

/* Abstract base interface for all page replacement policies (SPEC-002 § 4) */
class ReplacementPolicy {
public:
    virtual ~ReplacementPolicy() = default;

    virtual const char* name() const noexcept = 0;

    virtual void init(uint32_t num_frames,
                      uint32_t page_shift,
                      const TraceRecord* trace,
                      size_t trace_len) = 0;

    virtual void on_hit(uint32_t frame_id, const TraceRecord& rec, uint64_t step) = 0;

    virtual uint32_t select_victim(const TraceRecord& rec, uint64_t step) = 0;

    virtual void on_insert(uint32_t frame_id, const TraceRecord& rec, uint64_t step) = 0;

    virtual void export_policy_stats(PolicyTelemetry& out) const noexcept {
        out = PolicyTelemetry{};
    }
};

enum class PolicyKind {
    FIFO,
    LRU,
    CLOCK,
    BELADY,
    AI_LINEAR,
    AI_TREE
};

bool parse_policy_kind(const std::string& name, PolicyKind& out) noexcept;
const char* policy_kind_name(PolicyKind kind) noexcept;

std::unique_ptr<ReplacementPolicy> create_policy(PolicyKind kind, bool measure_latency = false);

} // namespace belady
