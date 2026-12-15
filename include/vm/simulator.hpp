#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/hash_utils.h"
#include "common/trace_format.h"
#include "vm/policy.hpp"

namespace belady {

enum class AllocMode {
    GLOBAL,
    LOCAL_EQUAL
};

bool parse_alloc_mode(const std::string& name, AllocMode& out) noexcept;
const char* alloc_mode_name(AllocMode mode) noexcept;

struct PageKey {
    uint32_t pid = 0;
    uint64_t vpn = 0;
    bool operator==(const PageKey& o) const noexcept {
        return pid == o.pid && vpn == o.vpn;
    }
};

struct PageKeyHash {
    size_t operator()(const PageKey& k) const noexcept {
        return static_cast<size_t>(
            belady_mix64((static_cast<uint64_t>(k.pid) << 44) ^ (k.vpn & 0x0FFFFFFFFFFFULL)));
    }
};

struct PageTableEntry {
    uint32_t frame_id   = UINT32_MAX; /* Pool-local frame index iff present == true */
    bool     present    = false;
    bool     dirty      = false;
    bool     referenced = false;
    bool     ever_seen  = false;
};

struct FrameEntry {
    PageKey  key{0, 0};
    uint64_t loaded_seq = 0;
    uint32_t owner_pid  = 0;
    bool     occupied   = false;
    bool     dirty      = false;
    bool     referenced = false;
};

struct PidStats {
    uint32_t pid               = 0;
    uint64_t accesses          = 0;
    uint64_t page_hits         = 0;
    uint64_t page_faults       = 0;
    uint64_t compulsory_faults = 0;
    uint64_t capacity_faults   = 0;
    uint64_t evictions         = 0;
    uint64_t dirty_writebacks  = 0;
};

struct SimConfig {
    PolicyKind policy          = PolicyKind::LRU;
    uint32_t   num_frames      = 256;
    AllocMode  alloc_mode      = AllocMode::GLOBAL;
    uint32_t   page_size       = BTRACE_DEFAULT_PAGE_SIZE;
    uint32_t   num_processes   = 1;
    uint64_t   warmup_accesses = 0;
    bool       measure_latency = false;
    bool       record_hits     = false; /* Captures per-step hit bit (for --dump-oracle) */
};

struct SimulationResult {
    std::string policy_name;
    AllocMode   alloc_mode                  = AllocMode::GLOBAL;
    uint32_t    num_frames                  = 0;
    uint64_t    total_accesses              = 0;
    uint64_t    warmup_accesses             = 0;
    uint64_t    unique_pages                = 0;
    uint64_t    page_faults                 = 0;
    uint64_t    compulsory_faults           = 0;
    uint64_t    capacity_faults             = 0;
    uint64_t    page_hits                   = 0;
    double      hit_rate_pct                = 0.0;
    double      fault_rate_pct              = 0.0;
    uint64_t    evictions                   = 0;
    uint64_t    dirty_writebacks            = 0;
    double      sim_wall_time_ms            = 0.0;
    double      throughput_accesses_per_sec = 0.0;
    PolicyTelemetry ai_telemetry{};
    std::vector<PidStats> per_pid_stats;
    std::vector<uint8_t>  hit_vector;      /* Populated iff SimConfig::record_hits == true */
    std::vector<uint64_t> oracle_next_use; /* Populated iff Belady + record_hits == true */
};

/* Demand-paging virtual memory simulator (supports offline batch replay & live streaming) */
class VMSimulator {
public:
    VMSimulator() = default;

    /* Run complete trace offline (supports all policies including Belady MIN) */
    SimulationResult run_trace(const SimConfig& cfg,
                               const TraceRecord* records,
                               size_t count);

    /* Streaming API for live POSIX SHM / pthreads replay (SPEC-003) */
    void begin_stream(const SimConfig& cfg);
    void step(const TraceRecord& rec);
    SimulationResult finish_stream();

    /* Export oracle dump binary sidecar for Python cross-verification (SPEC-002 § 6.1) */
    static bool dump_oracle_binary(const std::string& path,
                                   const SimulationResult& res,
                                   std::string& err_msg);

private:
    struct FramePool {
        uint32_t num_frames = 0;
        uint32_t free_cursor = 0;
        std::vector<FrameEntry> frames;
        std::unique_ptr<ReplacementPolicy> policy;
    };

    void init_internal(const SimConfig& cfg, const TraceRecord* trace, size_t trace_len);
    PidStats& get_pid_stats(uint32_t pid);

    SimConfig cfg_{};
    uint32_t page_shift_ = BTRACE_DEFAULT_PAGE_SHIFT;
    std::vector<FramePool> pools_;
    std::unordered_map<PageKey, PageTableEntry, PageKeyHash> page_table_;
    std::vector<PidStats> pid_stats_;

    uint64_t step_count_ = 0;
    uint64_t start_ns_ = 0;
    uint64_t unique_pages_seen_ = 0;
    uint64_t total_measured_accesses_ = 0;
    uint64_t hits_ = 0;
    uint64_t faults_ = 0;
    uint64_t compulsory_faults_ = 0;
    uint64_t capacity_faults_ = 0;
    uint64_t evictions_ = 0;
    uint64_t dirty_writebacks_ = 0;
    std::vector<uint8_t> hit_vector_;
};

} // namespace belady
