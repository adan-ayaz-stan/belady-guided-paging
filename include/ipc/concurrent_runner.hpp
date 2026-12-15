#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "vm/policy.hpp"
#include "vm/simulator.hpp"

namespace belady {

enum class ConcurrencyMode {
    THREADS,   /* POSIX pthreads producers + POSIX shm_open/mmap ring buffer */
    PROCESSES  /* fork() child process producers + PTHREAD_PROCESS_SHARED SHM ring buffer */
};

bool parse_concurrency_mode(const std::string& name, ConcurrencyMode& out) noexcept;
const char* concurrency_mode_name(ConcurrencyMode mode) noexcept;

struct ConcurrentConfig {
    std::vector<std::string> stream_paths;
    PolicyKind       policy          = PolicyKind::LRU;
    uint32_t         num_frames      = 256;
    AllocMode        alloc_mode      = AllocMode::GLOBAL;
    ConcurrencyMode  mode            = ConcurrencyMode::THREADS;
    uint32_t         batch_size      = 32;
    bool             measure_latency = false;
    std::string      record_realized_path; /* Optional output .btrace of realized interleaving */
};

struct IpcTelemetry {
    std::string mode;
    uint32_t    num_producers        = 0;
    uint32_t    batch_size           = 0;
    uint32_t    shm_capacity_records = 0;
    uint64_t    total_enqueued       = 0;
    uint64_t    total_dequeued       = 0;
    uint64_t    producer_wait_events = 0;
    uint64_t    consumer_wait_events = 0;
    double      end_to_end_wall_ms   = 0.0;
    bool        interrupted          = false;
};

struct ConcurrentRunResult {
    SimulationResult vm_result;
    IpcTelemetry     ipc;
    uint32_t         page_size = BTRACE_DEFAULT_PAGE_SIZE;
    uint64_t         seed      = 0;
};

/* Discover sorted pid_0.btrace .. pid_{P-1}.btrace inside a directory */
bool discover_pid_streams(const std::string& dir_path,
                          std::vector<std::string>& out_paths,
                          std::string& err_msg);

/* Run multi-stream concurrent VM simulation over POSIX SHM + pthreads or fork() */
bool run_concurrent_simulation(const ConcurrentConfig& cfg,
                               ConcurrentRunResult& out_result,
                               std::string& err_msg);

} // namespace belady
