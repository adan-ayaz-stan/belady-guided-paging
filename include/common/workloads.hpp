#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "common/trace_format.h"

namespace belady {

struct WorkloadConfig {
    WorkloadType workload = WORKLOAD_SCAN_POLLUTED;
    uint64_t num_accesses = 500000;
    uint64_t seed = 3001;
    uint32_t page_size = BTRACE_DEFAULT_PAGE_SIZE;
    uint64_t pc_offset = 0;
    uint64_t vaddr_offset = 0;
    bool compute_checksum = true;
    bool split_by_pid = false;
};

struct GenerationSummary {
    std::string output_path;
    WorkloadType workload = WORKLOAD_UNKNOWN;
    uint64_t seed = 0;
    uint64_t record_count = 0;
    uint64_t unique_pages = 0;
    uint32_t num_processes = 1;
    uint64_t payload_fnv1a64 = 0;
    std::vector<std::string> split_files;
};

/* Generates a single .btrace file (or per-PID files + interleaved.btrace when split_by_pid is true) */
bool generate_workload_trace(const WorkloadConfig& cfg,
                             const std::string& output_path,
                             GenerationSummary& summary,
                             std::string& err_msg);

} // namespace belady
