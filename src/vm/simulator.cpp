#include "vm/simulator.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "common/timing.h"
#include "vm/policy_belady.hpp"

namespace belady {

bool parse_alloc_mode(const std::string& name, AllocMode& out) noexcept {
    if (name == "global") {
        out = AllocMode::GLOBAL;
        return true;
    }
    if (name == "local_equal") {
        out = AllocMode::LOCAL_EQUAL;
        return true;
    }
    return false;
}

const char* alloc_mode_name(AllocMode mode) noexcept {
    return (mode == AllocMode::LOCAL_EQUAL) ? "local_equal" : "global";
}

void VMSimulator::init_internal(const SimConfig& cfg,
                                const TraceRecord* trace,
                                size_t trace_len) {
    if (cfg.num_frames == 0u) {
        throw std::invalid_argument("VMSimulator requires num_frames >= 1");
    }
    if (!btrace_is_valid_page_size(cfg.page_size)) {
        throw std::invalid_argument("VMSimulator requires valid power-of-two page_size");
    }
    if (cfg.num_processes == 0u) {
        throw std::invalid_argument("VMSimulator requires num_processes >= 1");
    }
    if (cfg.alloc_mode == AllocMode::LOCAL_EQUAL && cfg.num_frames < cfg.num_processes) {
        throw std::invalid_argument(
            "local_equal allocation requires frames >= num_processes");
    }
    if (cfg.policy == PolicyKind::BELADY && trace == nullptr && trace_len > 0) {
        throw std::invalid_argument(
            "Belady's MIN requires offline trace replay and cannot run in live streaming mode");
    }

    cfg_ = cfg;
    page_shift_ = btrace_page_shift(cfg.page_size);

    pools_.clear();
    if (cfg.alloc_mode == AllocMode::GLOBAL) {
        FramePool pool;
        pool.num_frames = cfg.num_frames;
        pool.free_cursor = 0u;
        pool.frames.resize(cfg.num_frames);
        pool.policy = create_policy(cfg.policy, cfg.measure_latency);
        pool.policy->init(cfg.num_frames, page_shift_, trace, trace_len);
        pools_.push_back(std::move(pool));
    } else {
        const uint32_t p_count = cfg.num_processes;
        const uint32_t base = cfg.num_frames / p_count;
        const uint32_t rem = cfg.num_frames % p_count;
        pools_.reserve(p_count);
        for (uint32_t pid = 0; pid < p_count; ++pid) {
            FramePool pool;
            pool.num_frames = base + (pid < rem ? 1u : 0u);
            pool.free_cursor = 0u;
            pool.frames.resize(pool.num_frames);
            pool.policy = create_policy(cfg.policy, cfg.measure_latency);
            pool.policy->init(pool.num_frames, page_shift_, trace, trace_len);
            pools_.push_back(std::move(pool));
        }
    }

    page_table_.clear();
    page_table_.reserve(std::max<size_t>(4096u, static_cast<size_t>(cfg.num_frames) * 8u));

    pid_stats_.clear();
    pid_stats_.resize(cfg.num_processes);
    for (uint32_t p = 0; p < cfg.num_processes; ++p) {
        pid_stats_[p].pid = p;
    }

    step_count_ = 0;
    unique_pages_seen_ = 0;
    total_measured_accesses_ = 0;
    hits_ = 0;
    faults_ = 0;
    compulsory_faults_ = 0;
    capacity_faults_ = 0;
    evictions_ = 0;
    dirty_writebacks_ = 0;
    hit_vector_.clear();
    if (cfg.record_hits) {
        hit_vector_.reserve(trace_len);
    }
    start_ns_ = belady_now_ns();
}

PidStats& VMSimulator::get_pid_stats(uint32_t pid) {
    if (pid >= pid_stats_.size()) {
        const size_t old_sz = pid_stats_.size();
        pid_stats_.resize(static_cast<size_t>(pid) + 1u);
        for (size_t i = old_sz; i < pid_stats_.size(); ++i) {
            pid_stats_[i].pid = static_cast<uint32_t>(i);
        }
    }
    return pid_stats_[pid];
}

void VMSimulator::begin_stream(const SimConfig& cfg) {
    if (cfg.policy == PolicyKind::BELADY) {
        throw std::invalid_argument(
            "Belady's MIN requires offline replay of a complete trace (cannot run live streaming)");
    }
    init_internal(cfg, nullptr, 0);
}

void VMSimulator::step(const TraceRecord& rec) {
    const uint64_t step_idx = step_count_++;
    const bool record_stats = (step_idx >= cfg_.warmup_accesses);
    const uint64_t vpn = rec.vaddr >> page_shift_;
    const PageKey key{rec.pid, vpn};
    const bool is_write = (rec.op == MEM_OP_WRITE);

    size_t pool_idx = 0u;
    if (cfg_.alloc_mode == AllocMode::LOCAL_EQUAL) {
        if (rec.pid >= pools_.size()) {
            throw std::out_of_range("TraceRecord pid exceeds num_processes in local_equal mode");
        }
        pool_idx = static_cast<size_t>(rec.pid);
    }
    FramePool& pool = pools_[pool_idx];

    PageTableEntry& pte = page_table_[key];
    PidStats& ps = get_pid_stats(rec.pid);

    if (record_stats) {
        ++total_measured_accesses_;
        ++ps.accesses;
    }

    if (pte.present) {
        /* Page HIT */
        const uint32_t fid = pte.frame_id;
        pte.referenced = true;
        pool.frames[fid].referenced = true;
        if (is_write) {
            pte.dirty = true;
            pool.frames[fid].dirty = true;
        }
        pool.policy->on_hit(fid, rec, step_idx);

        if (record_stats) {
            ++hits_;
            ++ps.page_hits;
        }
        if (cfg_.record_hits) {
            hit_vector_.push_back(1u);
        }
        return;
    }

    /* Page FAULT */
    const bool is_compulsory = !pte.ever_seen;
    if (is_compulsory) {
        pte.ever_seen = true;
        ++unique_pages_seen_;
    }

    if (record_stats) {
        ++faults_;
        ++ps.page_faults;
        if (is_compulsory) {
            ++compulsory_faults_;
            ++ps.compulsory_faults;
        } else {
            ++capacity_faults_;
            ++ps.capacity_faults;
        }
    }
    if (cfg_.record_hits) {
        hit_vector_.push_back(0u);
    }

    uint32_t target_frame = 0u;
    if (pool.free_cursor < pool.num_frames) {
        target_frame = pool.free_cursor++;
    } else {
        target_frame = pool.policy->select_victim(rec, step_idx);
        FrameEntry& old_frame = pool.frames[target_frame];

        if (record_stats) {
            ++evictions_;
            ++ps.evictions;
            if (old_frame.dirty) {
                ++dirty_writebacks_;
                ++ps.dirty_writebacks;
            }
        }

        auto old_it = page_table_.find(old_frame.key);
        if (old_it != page_table_.end()) {
            old_it->second.present = false;
            old_it->second.frame_id = UINT32_MAX;
            old_it->second.dirty = false;
            old_it->second.referenced = false;
        }
    }

    /* Load faulted page into target_frame */
    FrameEntry& frame = pool.frames[target_frame];
    frame.key = key;
    frame.loaded_seq = rec.seq_id;
    frame.owner_pid = rec.pid;
    frame.occupied = true;
    frame.dirty = is_write;
    frame.referenced = true;

    /* Note: re-lookup pte in case page_table_ was unaffected (find above didn't insert/rehash) */
    pte.frame_id = target_frame;
    pte.present = true;
    pte.dirty = is_write;
    pte.referenced = true;

    pool.policy->on_insert(target_frame, rec, step_idx);
}

SimulationResult VMSimulator::finish_stream() {
    const uint64_t end_ns = belady_now_ns();
    const double wall_ms =
        (end_ns >= start_ns_) ? (static_cast<double>(end_ns - start_ns_) / 1e6) : 0.0;

    SimulationResult res;
    res.policy_name = policy_kind_name(cfg_.policy);
    res.alloc_mode = cfg_.alloc_mode;
    res.num_frames = cfg_.num_frames;
    res.total_accesses = total_measured_accesses_;
    res.warmup_accesses = cfg_.warmup_accesses;
    res.unique_pages = unique_pages_seen_;
    res.page_faults = faults_;
    res.compulsory_faults = compulsory_faults_;
    res.capacity_faults = capacity_faults_;
    res.page_hits = hits_;
    if (total_measured_accesses_ > 0) {
        res.hit_rate_pct =
            100.0 * static_cast<double>(hits_) / static_cast<double>(total_measured_accesses_);
        res.fault_rate_pct =
            100.0 * static_cast<double>(faults_) / static_cast<double>(total_measured_accesses_);
    }
    res.evictions = evictions_;
    res.dirty_writebacks = dirty_writebacks_;
    res.sim_wall_time_ms = wall_ms;
    res.throughput_accesses_per_sec =
        (wall_ms > 0.0) ? (static_cast<double>(step_count_) / (wall_ms / 1000.0)) : 0.0;

    /* Aggregate AI telemetry across all frame pools */
    bool any_ai = false;
    PolicyTelemetry agg{};
    double weighted_mean = 0.0;
    for (const auto& pool : pools_) {
        PolicyTelemetry pt{};
        pool.policy->export_policy_stats(pt);
        if (pt.has_ai_telemetry) {
            any_ai = true;
            agg.predictions_total += pt.predictions_total;
            agg.predicted_friendly += pt.predicted_friendly;
            agg.predicted_averse += pt.predicted_averse;
            weighted_mean += pt.inference_latency_mean_us * static_cast<double>(pt.predictions_total);
            agg.inference_latency_p50_us =
                std::max(agg.inference_latency_p50_us, pt.inference_latency_p50_us);
            agg.inference_latency_p95_us =
                std::max(agg.inference_latency_p95_us, pt.inference_latency_p95_us);
            agg.inference_latency_p99_us =
                std::max(agg.inference_latency_p99_us, pt.inference_latency_p99_us);
        }
    }
    if (any_ai) {
        agg.has_ai_telemetry = true;
        if (agg.predictions_total > 0) {
            agg.inference_latency_mean_us =
                weighted_mean / static_cast<double>(agg.predictions_total);
        }
        res.ai_telemetry = agg;
    }

    res.per_pid_stats = pid_stats_;
    if (cfg_.record_hits) {
        res.hit_vector = hit_vector_;
        if (cfg_.policy == PolicyKind::BELADY && !pools_.empty()) {
            const auto* belady_pol = dynamic_cast<const PolicyBelady*>(pools_[0].policy.get());
            if (belady_pol != nullptr) {
                res.oracle_next_use = belady_pol->next_use_table();
            }
        }
    }
    return res;
}

SimulationResult VMSimulator::run_trace(const SimConfig& cfg,
                                        const TraceRecord* records,
                                        size_t count) {
    init_internal(cfg, records, count);
    for (size_t i = 0; i < count; ++i) {
        TraceRecord rec {};
        std::memcpy(&rec, &records[i], sizeof(TraceRecord));
        step(rec);
    }
    return finish_stream();
}

bool VMSimulator::dump_oracle_binary(const std::string& path,
                                     const SimulationResult& res,
                                     std::string& err_msg) {
    if (res.hit_vector.empty() || res.oracle_next_use.size() != res.hit_vector.size()) {
        err_msg = "Oracle dump requires Belady policy run with record_hits enabled";
        return false;
    }
    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (fp == nullptr) {
        err_msg = "Failed to open oracle dump '" + path + "': " + std::strerror(errno);
        return false;
    }
    const uint64_t n = static_cast<uint64_t>(res.hit_vector.size());
    bool ok = (std::fwrite(&n, sizeof(n), 1, fp) == 1) &&
              (std::fwrite(res.hit_vector.data(), sizeof(uint8_t), res.hit_vector.size(), fp) ==
               res.hit_vector.size()) &&
              (std::fwrite(res.oracle_next_use.data(),
                           sizeof(uint64_t),
                           res.oracle_next_use.size(),
                           fp) == res.oracle_next_use.size());
    if (std::fclose(fp) != 0) {
        ok = false;
    }
    if (!ok) {
        err_msg = "I/O error writing oracle dump '" + path + "'";
    }
    return ok;
}

} // namespace belady
