#include "common/workloads.hpp"

#include <array>
#include <filesystem>
#include <unordered_set>

#include "common/hash_utils.h"
#include "common/prng.hpp"
#include "common/trace_io.hpp"

namespace belady {

namespace {

struct PageKeyHash {
    size_t operator()(uint64_t packed) const noexcept {
        return static_cast<size_t>(belady_mix64(packed));
    }
};

/* Unique page tracker keyed by (pid, vpn) */
class UniquePageTracker {
public:
    void record(uint32_t pid, uint64_t vaddr, uint32_t page_shift) {
        const uint64_t vpn = vaddr >> page_shift;
        const uint64_t key = (static_cast<uint64_t>(pid) << 44) ^ (vpn & 0x0FFFFFFFFFFFULL);
        seen_.insert(key);
    }

    uint64_t count() const noexcept {
        return static_cast<uint64_t>(seen_.size());
    }

private:
    std::unordered_set<uint64_t, PageKeyHash> seen_;
};

inline uint64_t random_line_offset(Xoshiro256StarStar& rng, uint32_t page_size) noexcept {
    const uint64_t lines = page_size / 64u;
    if (lines <= 1u) return 0ULL;
    return rng.next_bounded(lines) * 64ULL;
}

/* Workload 1: Scan-Polluted Working Set (SPEC-001 § 4.1) */
bool generate_scan_polluted(const WorkloadConfig& cfg,
                            TraceWriter& writer,
                            UniquePageTracker& unique,
                            std::string& err_msg) {
    constexpr uint64_t kHotPages = 256;
    constexpr double kZipfAlpha = 1.15;
    constexpr uint64_t kScanPages = 2048;
    constexpr uint64_t kScanPeriod = 8192;
    constexpr uint64_t kScanBurstLen = 1024;
    constexpr double kInterleaveProb = 0.15;
    constexpr double kHotWriteRatio = 0.25;
    constexpr double kScanWriteRatio = 0.05;
    constexpr uint64_t kHotBase = 0x10000000ULL;
    constexpr uint64_t kScanBase = 0x40000000ULL;

    Xoshiro256StarStar rng(cfg.seed);
    ZipfSampler hot_zipf(kHotPages, kZipfAlpha);
    const uint32_t shift = btrace_page_shift(cfg.page_size);

    uint64_t scan_cursor = 0;
    uint64_t hot_since_scan = 0;
    uint64_t scan_remaining = 0;

    for (uint64_t seq = 0; seq < cfg.num_accesses; ++seq) {
        bool do_scan = false;
        if (scan_remaining > 0) {
            if (!rng.next_bernoulli(kInterleaveProb)) {
                do_scan = true;
                --scan_remaining;
            }
        } else if (hot_since_scan >= kScanPeriod) {
            hot_since_scan = 0;
            scan_remaining = kScanBurstLen - 1;
            do_scan = true;
        }

        TraceRecord rec {};
        rec.seq_id = seq;
        rec.pid = 0;
        rec.reserved = 0;

        if (do_scan) {
            const uint64_t page = scan_cursor;
            scan_cursor = (scan_cursor + 1ULL) % kScanPages;
            const uint64_t scan_pc_idx = (page >> 5) & 1ULL;
            rec.vaddr = kScanBase + cfg.vaddr_offset + page * cfg.page_size +
                        random_line_offset(rng, cfg.page_size);
            rec.pc = 0x00402000ULL + scan_pc_idx * 0x40ULL + cfg.pc_offset;
            rec.op = rng.next_bernoulli(kScanWriteRatio) ? MEM_OP_WRITE : MEM_OP_READ;
            rec.region_hint = REGION_HINT_SCAN;
        } else {
            ++hot_since_scan;
            const uint64_t page = hot_zipf.sample(rng);
            const uint64_t hot_pc_idx = (page * 8ULL) / kHotPages;
            rec.vaddr = kHotBase + cfg.vaddr_offset + page * cfg.page_size +
                        random_line_offset(rng, cfg.page_size);
            rec.pc = 0x00401000ULL + hot_pc_idx * 0x40ULL + cfg.pc_offset;
            rec.op = rng.next_bernoulli(kHotWriteRatio) ? MEM_OP_WRITE : MEM_OP_READ;
            rec.region_hint = REGION_HINT_HOT_HEAP;
        }

        unique.record(rec.pid, rec.vaddr, shift);
        if (!writer.append(rec, err_msg)) {
            return false;
        }
    }
    return true;
}

/* Workload 2: Strided Matrix & Loop Accesses (SPEC-001 § 4.2) */
bool generate_strided_matrix(const WorkloadConfig& cfg,
                             TraceWriter& writer,
                             UniquePageTracker& unique,
                             std::string& err_msg) {
    constexpr uint64_t kMatrixPages = 1024;
    constexpr std::array<uint64_t, 4> kStrides = {1, 7, 16, 32};
    constexpr uint64_t kParamPages = 96;
    constexpr double kInnerParamRatio = 0.35;
    constexpr uint64_t kSubLoopPages = 384;
    constexpr uint64_t kPhaseLength = 25000;
    constexpr uint64_t kParamBase = 0x12000000ULL;
    constexpr uint64_t kMatrixBase = 0x60000000ULL;
    constexpr uint64_t kLoopBase = 0x50000000ULL;

    Xoshiro256StarStar rng(cfg.seed);
    ZipfSampler param_zipf(kParamPages, 1.0);
    const uint32_t shift = btrace_page_shift(cfg.page_size);

    uint64_t matrix_cursor = 0;
    uint64_t matrix_steps_in_stride = 0;
    size_t stride_idx = 0;
    uint64_t loop_cursor = 0;

    for (uint64_t seq = 0; seq < cfg.num_accesses; ++seq) {
        const bool in_cyclic_phase = ((seq / kPhaseLength) % 2ULL) == 1ULL;
        const bool is_param = rng.next_bernoulli(kInnerParamRatio);

        TraceRecord rec {};
        rec.seq_id = seq;
        rec.pid = 0;
        rec.reserved = 0;

        if (is_param) {
            const uint64_t page = param_zipf.sample(rng);
            const uint64_t pc_idx = (page * 4ULL) / kParamPages;
            rec.vaddr = kParamBase + cfg.vaddr_offset + page * cfg.page_size +
                        random_line_offset(rng, cfg.page_size);
            rec.pc = 0x00403000ULL + pc_idx * 0x40ULL + cfg.pc_offset;
            rec.op = rng.next_bernoulli(0.20) ? MEM_OP_WRITE : MEM_OP_READ;
            rec.region_hint = REGION_HINT_HOT_HEAP;
        } else if (!in_cyclic_phase) {
            const uint64_t page = matrix_cursor;
            const uint64_t stride = kStrides[stride_idx];
            matrix_cursor = (matrix_cursor + stride) % kMatrixPages;
            ++matrix_steps_in_stride;
            if (matrix_steps_in_stride >= kMatrixPages) {
                matrix_steps_in_stride = 0;
                stride_idx = (stride_idx + 1u) % kStrides.size();
                matrix_cursor = stride_idx; /* distinct starting offset per pass */
            }
            rec.vaddr = kMatrixBase + cfg.vaddr_offset + page * cfg.page_size +
                        random_line_offset(rng, cfg.page_size);
            rec.pc = 0x00404000ULL + static_cast<uint64_t>(stride_idx) * 0x40ULL + cfg.pc_offset;
            rec.op = rng.next_bernoulli(0.15) ? MEM_OP_WRITE : MEM_OP_READ;
            rec.region_hint = REGION_HINT_MATRIX;
        } else {
            const uint64_t page = loop_cursor;
            loop_cursor = (loop_cursor + 1ULL) % kSubLoopPages;
            rec.vaddr = kLoopBase + cfg.vaddr_offset + page * cfg.page_size +
                        random_line_offset(rng, cfg.page_size);
            rec.pc = 0x00405000ULL + cfg.pc_offset;
            rec.op = rng.next_bernoulli(0.10) ? MEM_OP_WRITE : MEM_OP_READ;
            rec.region_hint = REGION_HINT_SCAN;
        }

        unique.record(rec.pid, rec.vaddr, shift);
        if (!writer.append(rec, err_msg)) {
            return false;
        }
    }
    return true;
}

/* Stateful per-PID stream generator for Workload 3 (SPEC-001 § 4.3) */
class MultiProcPidStream {
public:
    MultiProcPidStream(uint32_t pid, const WorkloadConfig& cfg)
        : pid_(pid),
          cfg_(cfg),
          rng_(belady_mix64(cfg.seed ^ (0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(pid) + 1ULL)))),
          zipf_p0_(160, 1.2),
          zipf_p2_hot_(48, 1.0),
          zipf_p3_(96, 1.1) {}

    TraceRecord next(uint64_t seq_id) {
        TraceRecord rec {};
        rec.seq_id = seq_id;
        rec.pid = pid_;
        rec.reserved = 0;

        switch (pid_) {
            case 0: { /* Hot Interactive Service (DB/Index) */
                const uint64_t page = zipf_p0_.sample(rng_);
                const uint64_t pc_idx = (page * 4ULL) / 160ULL;
                rec.vaddr = 0x14000000ULL + cfg_.vaddr_offset + page * cfg_.page_size +
                            random_line_offset(rng_, cfg_.page_size);
                rec.pc = 0x00406000ULL + pc_idx * 0x40ULL + cfg_.pc_offset;
                rec.op = rng_.next_bernoulli(0.30) ? MEM_OP_WRITE : MEM_OP_READ;
                rec.region_hint = REGION_HINT_HOT_HEAP;
                break;
            }
            case 1: { /* Background Bulk Scanner */
                const uint64_t page = cursor_;
                cursor_ = (cursor_ + 1ULL) % 4096ULL;
                rec.vaddr = 0x44000000ULL + cfg_.vaddr_offset + page * cfg_.page_size +
                            random_line_offset(rng_, cfg_.page_size);
                rec.pc = 0x00407000ULL + cfg_.pc_offset;
                rec.op = rng_.next_bernoulli(0.02) ? MEM_OP_WRITE : MEM_OP_READ;
                rec.region_hint = REGION_HINT_SCAN;
                break;
            }
            case 2: { /* Strided Analytics Worker (768 matrix pages + 48 hot coeff pages) */
                if (rng_.next_bernoulli(0.30)) {
                    const uint64_t page = zipf_p2_hot_.sample(rng_);
                    rec.vaddr = 0x16000000ULL + cfg_.vaddr_offset + page * cfg_.page_size +
                                random_line_offset(rng_, cfg_.page_size);
                    rec.pc = 0x00408000ULL + cfg_.pc_offset;
                    rec.op = rng_.next_bernoulli(0.15) ? MEM_OP_WRITE : MEM_OP_READ;
                    rec.region_hint = REGION_HINT_HOT_HEAP;
                } else {
                    const uint64_t stride_id = (local_steps_ / 10000ULL) & 1ULL;
                    const uint64_t stride = (stride_id == 0ULL) ? 8ULL : 16ULL;
                    const uint64_t page = cursor_;
                    cursor_ = (cursor_ + stride) % 768ULL;
                    rec.vaddr = 0x64000000ULL + cfg_.vaddr_offset + page * cfg_.page_size +
                                random_line_offset(rng_, cfg_.page_size);
                    rec.pc = 0x00408040ULL + stride_id * 0x40ULL + cfg_.pc_offset;
                    rec.op = rng_.next_bernoulli(0.15) ? MEM_OP_WRITE : MEM_OP_READ;
                    rec.region_hint = REGION_HINT_MATRIX;
                }
                break;
            }
            default: { /* PID 3: Phase-Shifting Worker (alternates 96-page Hot A / Hot B every 20k) */
                const uint64_t phase = (local_steps_ / 20000ULL) & 1ULL;
                const uint64_t base = (phase == 0ULL) ? 0x18000000ULL : 0x19000000ULL;
                const uint64_t page = zipf_p3_.sample(rng_);
                rec.vaddr = base + cfg_.vaddr_offset + page * cfg_.page_size +
                            random_line_offset(rng_, cfg_.page_size);
                rec.pc = 0x00409000ULL + phase * 0x40ULL + cfg_.pc_offset;
                rec.op = rng_.next_bernoulli(0.25) ? MEM_OP_WRITE : MEM_OP_READ;
                rec.region_hint = REGION_HINT_HOT_HEAP;
                break;
            }
        }
        ++local_steps_;
        return rec;
    }

private:
    uint32_t pid_;
    WorkloadConfig cfg_;
    Xoshiro256StarStar rng_;
    ZipfSampler zipf_p0_;
    ZipfSampler zipf_p2_hot_;
    ZipfSampler zipf_p3_;
    uint64_t cursor_ = 0;
    uint64_t local_steps_ = 0;
};

/* Workload 3: Pre-interleaved multi-process trace */
bool generate_multiproc_interleaved(const WorkloadConfig& cfg,
                                    TraceWriter& writer,
                                    UniquePageTracker& unique,
                                    std::string& err_msg) {
    Xoshiro256StarStar sched_rng(cfg.seed);
    std::array<MultiProcPidStream, 4> streams = {
        MultiProcPidStream(0, cfg),
        MultiProcPidStream(1, cfg),
        MultiProcPidStream(2, cfg),
        MultiProcPidStream(3, cfg)
    };
    const uint32_t shift = btrace_page_shift(cfg.page_size);

    for (uint64_t seq = 0; seq < cfg.num_accesses; ++seq) {
        const double u = sched_rng.next_double();
        uint32_t pid = 3;
        if (u < 0.30) {
            pid = 0;
        } else if (u < 0.60) {
            pid = 1;
        } else if (u < 0.85) {
            pid = 2;
        }

        const TraceRecord rec = streams[pid].next(seq);
        unique.record(rec.pid, rec.vaddr, shift);
        if (!writer.append(rec, err_msg)) {
            return false;
        }
    }
    return true;
}

/* Workload 3: Split per-PID stream files + interleaved.btrace */
bool generate_multiproc_split(const WorkloadConfig& cfg,
                              const std::string& output_dir,
                              GenerationSummary& summary,
                              std::string& err_msg) {
    std::error_code ec;
    std::filesystem::create_directories(output_dir, ec);
    if (ec) {
        err_msg = "Failed to create output directory '" + output_dir + "': " + ec.message();
        return false;
    }

    const uint64_t n0 = (cfg.num_accesses * 30ULL) / 100ULL;
    const uint64_t n1 = (cfg.num_accesses * 30ULL) / 100ULL;
    const uint64_t n2 = (cfg.num_accesses * 25ULL) / 100ULL;
    const uint64_t n3 = cfg.num_accesses - (n0 + n1 + n2);
    const std::array<uint64_t, 4> counts = {n0, n1, n2, n3};

    const uint32_t shift = btrace_page_shift(cfg.page_size);
    UniquePageTracker unique;
    summary.split_files.clear();

    for (uint32_t pid = 0; pid < 4; ++pid) {
        const std::string file_path =
            (std::filesystem::path(output_dir) / ("pid_" + std::to_string(pid) + ".btrace")).string();
        TraceWriter writer;
        if (!writer.open(file_path,
                         WORKLOAD_MULTIPROC_MIXED,
                         cfg.seed,
                         cfg.page_size,
                         1u,
                         0u,
                         cfg.compute_checksum,
                         err_msg)) {
            return false;
        }
        MultiProcPidStream stream(pid, cfg);
        for (uint64_t seq = 0; seq < counts[pid]; ++seq) {
            const TraceRecord rec = stream.next(seq);
            unique.record(rec.pid, rec.vaddr, shift);
            if (!writer.append(rec, err_msg)) {
                return false;
            }
        }
        if (!writer.finalize(err_msg)) {
            return false;
        }
        summary.split_files.push_back(file_path);
    }

    /* Also write canonical interleaved.btrace in the directory for direct belady-sim runs */
    const std::string interleaved_path =
        (std::filesystem::path(output_dir) / "interleaved.btrace").string();
    TraceWriter inter_writer;
    if (!inter_writer.open(interleaved_path,
                           WORKLOAD_MULTIPROC_MIXED,
                           cfg.seed,
                           cfg.page_size,
                           4u,
                           BTRACE_FLAG_INTERLEAVED,
                           cfg.compute_checksum,
                           err_msg)) {
        return false;
    }
    UniquePageTracker inter_unique;
    if (!generate_multiproc_interleaved(cfg, inter_writer, inter_unique, err_msg)) {
        return false;
    }
    if (!inter_writer.finalize(err_msg)) {
        return false;
    }

    summary.output_path = output_dir;
    summary.workload = WORKLOAD_MULTIPROC_MIXED;
    summary.seed = cfg.seed;
    summary.record_count = cfg.num_accesses;
    summary.unique_pages = unique.count();
    summary.num_processes = 4u;
    summary.payload_fnv1a64 = inter_writer.checksum();
    return true;
}

/* Workload 4: Uniform Random Control (SPEC-001 § 4.4) */
bool generate_uniform_random(const WorkloadConfig& cfg,
                             TraceWriter& writer,
                             UniquePageTracker& unique,
                             std::string& err_msg) {
    constexpr uint64_t kPagePool = 1024;
    constexpr uint64_t kNumPcs = 4;
    constexpr uint64_t kBase = 0x70000000ULL;

    Xoshiro256StarStar rng(cfg.seed);
    const uint32_t shift = btrace_page_shift(cfg.page_size);

    for (uint64_t seq = 0; seq < cfg.num_accesses; ++seq) {
        const uint64_t page = rng.next_bounded(kPagePool);
        const uint64_t pc_idx = rng.next_bounded(kNumPcs);

        TraceRecord rec {};
        rec.vaddr = kBase + cfg.vaddr_offset + page * cfg.page_size +
                    random_line_offset(rng, cfg.page_size);
        rec.pc = 0x0040a000ULL + pc_idx * 0x40ULL + cfg.pc_offset;
        rec.seq_id = seq;
        rec.pid = 0;
        rec.op = rng.next_bernoulli(0.25) ? MEM_OP_WRITE : MEM_OP_READ;
        rec.region_hint = REGION_HINT_UNKNOWN;
        rec.reserved = 0;

        unique.record(rec.pid, rec.vaddr, shift);
        if (!writer.append(rec, err_msg)) {
            return false;
        }
    }
    return true;
}

} // namespace

bool generate_workload_trace(const WorkloadConfig& cfg,
                             const std::string& output_path,
                             GenerationSummary& summary,
                             std::string& err_msg) {
    if (!btrace_is_valid_page_size(cfg.page_size)) {
        err_msg = "Invalid page_size: must be power of two in [256, 65536]";
        return false;
    }

    if (cfg.split_by_pid) {
        if (cfg.workload != WORKLOAD_MULTIPROC_MIXED) {
            err_msg = "--split-by-pid is only valid for workload 'multiproc_mixed'";
            return false;
        }
        return generate_multiproc_split(cfg, output_path, summary, err_msg);
    }

    const std::filesystem::path out_p(output_path);
    if (out_p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_p.parent_path(), ec);
        if (ec) {
            err_msg = "Failed to create parent directory: " + ec.message();
            return false;
        }
    }

    const uint32_t num_procs = (cfg.workload == WORKLOAD_MULTIPROC_MIXED) ? 4u : 1u;
    const uint16_t flags = (cfg.workload == WORKLOAD_MULTIPROC_MIXED) ? BTRACE_FLAG_INTERLEAVED : 0u;

    TraceWriter writer;
    if (!writer.open(output_path,
                     cfg.workload,
                     cfg.seed,
                     cfg.page_size,
                     num_procs,
                     flags,
                     cfg.compute_checksum,
                     err_msg)) {
        return false;
    }

    UniquePageTracker unique;
    bool ok = false;
    switch (cfg.workload) {
        case WORKLOAD_SCAN_POLLUTED:
            ok = generate_scan_polluted(cfg, writer, unique, err_msg);
            break;
        case WORKLOAD_STRIDED_MATRIX:
            ok = generate_strided_matrix(cfg, writer, unique, err_msg);
            break;
        case WORKLOAD_MULTIPROC_MIXED:
            ok = generate_multiproc_interleaved(cfg, writer, unique, err_msg);
            break;
        case WORKLOAD_UNIFORM_RANDOM:
            ok = generate_uniform_random(cfg, writer, unique, err_msg);
            break;
        default:
            err_msg = "Unsupported workload type for synthetic generator";
            return false;
    }

    if (!ok) {
        return false;
    }
    if (!writer.finalize(err_msg)) {
        return false;
    }

    summary.output_path = output_path;
    summary.workload = cfg.workload;
    summary.seed = cfg.seed;
    summary.record_count = writer.record_count();
    summary.unique_pages = unique.count();
    summary.num_processes = num_procs;
    summary.payload_fnv1a64 = writer.checksum();
    summary.split_files.clear();
    return true;
}

} // namespace belady
