#include "ipc/concurrent_runner.hpp"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <pthread.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "common/timing.h"
#include "common/trace_io.hpp"
#include "ipc/shm_ring.h"

namespace belady {

namespace {

volatile std::sig_atomic_t g_stop_requested = 0;

extern "C" void handle_shutdown_signal(int /*signum*/) {
    g_stop_requested = 1;
}

struct ScopedSignalHandlers {
    struct sigaction prev_int {};
    struct sigaction prev_term {};
    bool installed = false;

    ScopedSignalHandlers() {
        g_stop_requested = 0;
        struct sigaction sa {};
        sa.sa_handler = handle_shutdown_signal;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        if (sigaction(SIGINT, &sa, &prev_int) == 0 &&
            sigaction(SIGTERM, &sa, &prev_term) == 0) {
            installed = true;
        }
    }

    ~ScopedSignalHandlers() {
        if (installed) {
            sigaction(SIGINT, &prev_int, nullptr);
            sigaction(SIGTERM, &prev_term, nullptr);
        }
    }
};

struct ScopedShmRing {
    ShmRingHandle handle{};
    bool active = false;

    ~ScopedShmRing() {
        if (active) {
            shm_ring_destroy(&handle);
        }
    }
};

struct ProducerThreadArg {
    std::string trace_path;
    ShmRingBuffer* ring = nullptr;
    uint32_t batch_size = SHM_DEFAULT_BATCH;
    int status = 0;
};

int run_producer_stream(const std::string& path, ShmRingBuffer* ring, uint32_t batch_size) {
    MappedTrace mt;
    std::string err;
    if (!mt.open(path, true, err)) {
        std::fprintf(stderr, "Producer error opening '%s': %s\n", path.c_str(), err.c_str());
        shm_ring_producer_done(ring);
        return -1;
    }

    const size_t total = mt.size();
    const TraceRecord* recs = mt.records();
    std::vector<TraceRecord> batch_buf(batch_size);

    size_t offset = 0;
    while (offset < total) {
        if (g_stop_requested) {
            shm_ring_request_shutdown(ring);
            break;
        }
        const size_t n = std::min<size_t>(batch_size, total - offset);
        std::memcpy(batch_buf.data(), &recs[offset], n * sizeof(TraceRecord));
        if (shm_ring_push_batch(ring, batch_buf.data(), n) != 0) {
            break;
        }
        offset += n;
    }

    shm_ring_producer_done(ring);
    return 0;
}

extern "C" void* producer_thread_entry(void* raw_arg) {
    auto* arg = static_cast<ProducerThreadArg*>(raw_arg);
    arg->status = run_producer_stream(arg->trace_path, arg->ring, arg->batch_size);
    return nullptr;
}

} // namespace

bool parse_concurrency_mode(const std::string& name, ConcurrencyMode& out) noexcept {
    if (name == "threads") {
        out = ConcurrencyMode::THREADS;
        return true;
    }
    if (name == "processes") {
        out = ConcurrencyMode::PROCESSES;
        return true;
    }
    return false;
}

const char* concurrency_mode_name(ConcurrencyMode mode) noexcept {
    return (mode == ConcurrencyMode::PROCESSES) ? "processes" : "threads";
}

bool discover_pid_streams(const std::string& dir_path,
                          std::vector<std::string>& out_paths,
                          std::string& err_msg) {
    namespace fs = std::filesystem;
    out_paths.clear();
    if (!fs::is_directory(dir_path)) {
        err_msg = "Trace directory does not exist: '" + dir_path + "'";
        return false;
    }

    std::vector<std::pair<uint32_t, std::string>> found;
    for (const auto& entry : fs::directory_iterator(dir_path)) {
        if (!entry.is_regular_file()) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.rfind("pid_", 0) == 0 && fname.size() > 11 &&
            fname.substr(fname.size() - 7) == ".btrace") {
            const std::string num_str = fname.substr(4, fname.size() - 11);
            char* end = nullptr;
            unsigned long pid_val = std::strtoul(num_str.c_str(), &end, 10);
            if (end != num_str.c_str() && *end == '\0') {
                found.emplace_back(static_cast<uint32_t>(pid_val), entry.path().string());
            }
        }
    }

    if (found.empty()) {
        err_msg = "No pid_*.btrace stream files found in '" + dir_path + "'";
        return false;
    }
    std::sort(found.begin(), found.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& item : found) {
        out_paths.push_back(item.second);
    }
    return true;
}

bool run_concurrent_simulation(const ConcurrentConfig& cfg,
                               ConcurrentRunResult& out_result,
                               std::string& err_msg) {
    if (cfg.stream_paths.empty()) {
        err_msg = "At least one producer stream is required";
        return false;
    }
    if (cfg.policy == PolicyKind::BELADY) {
        err_msg = "Belady's MIN cannot run live in belady-concurrent. Use --record-realized and "
                  "replay the realized .btrace through belady-sim --policy all.";
        return false;
    }
    if (cfg.batch_size == 0 || cfg.batch_size > 512) {
        err_msg = "batch_size must be in [1, 512]";
        return false;
    }
    if (cfg.num_frames == 0) {
        err_msg = "num_frames must be >= 1";
        return false;
    }

    const uint32_t num_producers = static_cast<uint32_t>(cfg.stream_paths.size());
    if (cfg.alloc_mode == AllocMode::LOCAL_EQUAL && cfg.num_frames < num_producers) {
        err_msg = "local_equal allocation requires frames >= number of producer streams";
        return false;
    }

    /* Pre-validate stream headers and verify consistent page_size */
    uint32_t common_page_size = 0;
    uint64_t common_seed = 0;
    for (size_t i = 0; i < cfg.stream_paths.size(); ++i) {
        MappedTrace probe;
        if (!probe.open(cfg.stream_paths[i], false, err_msg)) {
            return false;
        }
        if (i == 0) {
            common_page_size = probe.header().page_size;
            common_seed = probe.header().prng_seed;
        } else if (probe.header().page_size != common_page_size) {
            err_msg = "Mismatched page_size across concurrent streams";
            return false;
        }
    }

    ScopedSignalHandlers sig_guard;

    /* Create POSIX shared-memory ring buffer and unlink immediately (0% /dev/shm leak even on SIGKILL) */
    ScopedShmRing shm_guard;
    if (shm_ring_create(&shm_guard.handle, num_producers, true) != 0) {
        err_msg = "Failed to create POSIX shared memory ring buffer: " + std::string(std::strerror(errno));
        return false;
    }
    shm_guard.active = true;
    ShmRingBuffer* ring = shm_guard.handle.ring;

    /* Prepare optional realized-interleaving TraceWriter */
    TraceWriter realized_writer;
    const bool recording = !cfg.record_realized_path.empty();
    if (recording) {
        const std::filesystem::path rp(cfg.record_realized_path);
        if (rp.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(rp.parent_path(), ec);
        }
        if (!realized_writer.open(cfg.record_realized_path,
                                  WORKLOAD_MULTIPROC_MIXED,
                                  common_seed,
                                  common_page_size,
                                  num_producers,
                                  BTRACE_FLAG_INTERLEAVED,
                                  true,
                                  err_msg)) {
            return false;
        }
    }

    VMSimulator sim;
    SimConfig sim_cfg;
    sim_cfg.policy = cfg.policy;
    sim_cfg.num_frames = cfg.num_frames;
    sim_cfg.alloc_mode = cfg.alloc_mode;
    sim_cfg.page_size = common_page_size;
    sim_cfg.num_processes = num_producers;
    sim_cfg.measure_latency = cfg.measure_latency;
    sim.begin_stream(sim_cfg);

    const uint64_t wall_t0 = belady_now_ns();

    std::vector<pthread_t> threads;
    std::vector<ProducerThreadArg> thread_args;
    std::vector<pid_t> child_pids;

    if (cfg.mode == ConcurrencyMode::THREADS) {
        threads.resize(num_producers);
        thread_args.resize(num_producers);
        for (uint32_t i = 0; i < num_producers; ++i) {
            thread_args[i].trace_path = cfg.stream_paths[i];
            thread_args[i].ring = ring;
            thread_args[i].batch_size = cfg.batch_size;
            const int rc = pthread_create(&threads[i], nullptr, producer_thread_entry, &thread_args[i]);
            if (rc != 0) {
                shm_ring_request_shutdown(ring);
                for (uint32_t j = 0; j < i; ++j) {
                    pthread_join(threads[j], nullptr);
                }
                err_msg = "pthread_create failed: " + std::string(std::strerror(rc));
                return false;
            }
        }
    } else {
        /* Multi-process mode: flush stdio before fork() so buffers aren't duplicated */
        std::fflush(stdout);
        std::fflush(stderr);
        child_pids.reserve(num_producers);
        for (uint32_t i = 0; i < num_producers; ++i) {
            const pid_t cpid = ::fork();
            if (cpid < 0) {
                shm_ring_request_shutdown(ring);
                for (pid_t existing : child_pids) {
                    int st = 0;
                    ::waitpid(existing, &st, 0);
                }
                err_msg = "fork() failed: " + std::string(std::strerror(errno));
                return false;
            }
            if (cpid == 0) {
                /* Child OS process inherits MAP_SHARED ring buffer */
                const int st = run_producer_stream(cfg.stream_paths[i], ring, cfg.batch_size);
                ::_exit(st == 0 ? 0 : 1);
            }
            child_pids.push_back(cpid);
        }
    }

    /* Consumer loop: pop batches from POSIX SHM ring buffer and execute VM demand paging */
    constexpr size_t kConsumerBatch = 64u;
    std::vector<TraceRecord> pop_buf(kConsumerBatch);
    uint64_t realized_seq = 0;
    bool write_ok = true;

    while (true) {
        if (g_stop_requested) {
            shm_ring_request_shutdown(ring);
        }
        const size_t n = shm_ring_pop_batch(ring, pop_buf.data(), kConsumerBatch);
        if (n == 0u) {
            break;
        }
        for (size_t i = 0; i < n; ++i) {
            TraceRecord rec = pop_buf[i];
            rec.seq_id = realized_seq++;
            sim.step(rec);
            if (recording && write_ok) {
                if (!realized_writer.append(rec, err_msg)) {
                    write_ok = false;
                    shm_ring_request_shutdown(ring);
                }
            }
        }
    }

    /* Join producer threads or reap child processes */
    bool producer_error = false;
    if (cfg.mode == ConcurrencyMode::THREADS) {
        for (uint32_t i = 0; i < num_producers; ++i) {
            pthread_join(threads[i], nullptr);
            if (thread_args[i].status != 0) {
                producer_error = true;
            }
        }
    } else {
        for (pid_t cpid : child_pids) {
            int status = 0;
            while (::waitpid(cpid, &status, 0) < 0 && errno == EINTR) {}
            if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                producer_error = true;
            }
        }
    }

    const uint64_t wall_t1 = belady_now_ns();
    const double wall_ms = (wall_t1 >= wall_t0) ? (static_cast<double>(wall_t1 - wall_t0) / 1e6) : 0.0;

    if (recording) {
        std::string fin_err;
        if (!realized_writer.finalize(fin_err) && write_ok) {
            err_msg = fin_err;
            write_ok = false;
        }
    }

    if (!write_ok) {
        return false;
    }
    if (producer_error && !g_stop_requested) {
        err_msg = "One or more producer workers failed while streaming";
        return false;
    }

    out_result.vm_result = sim.finish_stream();
    out_result.page_size = common_page_size;
    out_result.seed = common_seed;

    out_result.ipc.mode = concurrency_mode_name(cfg.mode);
    out_result.ipc.num_producers = num_producers;
    out_result.ipc.batch_size = cfg.batch_size;
    out_result.ipc.shm_capacity_records = ring->capacity;
    out_result.ipc.total_enqueued = ring->total_enqueued;
    out_result.ipc.total_dequeued = ring->total_dequeued;
    out_result.ipc.producer_wait_events = ring->producer_wait_events;
    out_result.ipc.consumer_wait_events = ring->consumer_wait_events;
    out_result.ipc.end_to_end_wall_ms = wall_ms;
    out_result.ipc.interrupted = (g_stop_requested != 0);

    return true;
}

} // namespace belady
