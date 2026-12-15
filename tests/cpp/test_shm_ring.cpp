#include <cstdint>
#include <cstring>
#include <filesystem>
#include <pthread.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "common/trace_format.h"
#include "common/trace_io.hpp"
#include "common/workloads.hpp"
#include "ipc/concurrent_runner.hpp"
#include "ipc/shm_ring.h"
#include "test_harness.hpp"
#include "vm/simulator.hpp"

namespace fs = std::filesystem;

namespace {

struct ThreadStressArg {
    ShmRingBuffer* ring = nullptr;
    uint32_t pid = 0;
    uint32_t count = 0;
    uint32_t batch = 1;
};

extern "C" void* stress_producer_fn(void* raw) {
    auto* arg = static_cast<ThreadStressArg*>(raw);
    std::vector<TraceRecord> buf(arg->batch);
    uint32_t sent = 0;
    while (sent < arg->count) {
        const uint32_t n = std::min(arg->batch, arg->count - sent);
        for (uint32_t i = 0; i < n; ++i) {
            TraceRecord r {};
            r.vaddr = (static_cast<uint64_t>(sent + i) << 12);
            r.pc = 0x401000ULL + arg->pid;
            r.seq_id = static_cast<uint64_t>(sent + i);
            r.pid = arg->pid;
            r.op = MEM_OP_READ;
            buf[i] = r;
        }
        if (shm_ring_push_batch(arg->ring, buf.data(), n) != 0) {
            break;
        }
        sent += n;
    }
    shm_ring_producer_done(arg->ring);
    return nullptr;
}

} // namespace

TEST(ShmRing, CreateAttachByNameAndDestroy) {
    ShmRingHandle owner {};
    ASSERT_EQ(shm_ring_create_with_capacity(&owner, 1u, 16u, false), 0);
    ASSERT_TRUE(owner.ring != nullptr);

    ShmRingHandle client {};
    ASSERT_EQ(shm_ring_attach(&client, owner.shm_name), 0);
    ASSERT_TRUE(client.ring != nullptr);
    EXPECT_EQ(client.ring->magic, SHM_RING_MAGIC);
    EXPECT_EQ(client.ring->capacity, 16u);

    TraceRecord rec {};
    rec.vaddr = 0x12345000ULL;
    rec.pc = 0x401000ULL;
    rec.seq_id = 77;
    rec.pid = 2;
    rec.op = MEM_OP_WRITE;
    ASSERT_EQ(shm_ring_push_batch(client.ring, &rec, 1u), 0);
    shm_ring_producer_done(client.ring);

    TraceRecord out {};
    ASSERT_EQ(shm_ring_pop_batch(owner.ring, &out, 1u), 1u);
    EXPECT_EQ(out.vaddr, rec.vaddr);
    EXPECT_EQ(out.seq_id, 77ULL);
    EXPECT_EQ(out.pid, 2u);
    EXPECT_EQ(shm_ring_pop_batch(owner.ring, &out, 1u), 0u);

    shm_ring_destroy(&client);
    shm_ring_destroy(&owner);
}

TEST(ShmRing, MultiThreadStressConservationAndOrder) {
    /* Tiny capacity (16) + varied producer counts & batch sizes forces heavy wraparound & waits */
    const std::vector<std::pair<uint32_t, uint32_t>> configs = {
        {1, 1},
        {2, 7},
        {4, 13},
        {8, 32},
    };

    for (const auto& [num_producers, batch] : configs) {
        constexpr uint32_t kPerProducer = 5000;
        ShmRingHandle handle {};
        ASSERT_EQ(shm_ring_create_with_capacity(&handle, num_producers, 16u, true), 0);

        std::vector<pthread_t> tids(num_producers);
        std::vector<ThreadStressArg> args(num_producers);
        for (uint32_t p = 0; p < num_producers; ++p) {
            args[p] = {handle.ring, p, kPerProducer, batch};
            ASSERT_EQ(pthread_create(&tids[p], nullptr, stress_producer_fn, &args[p]), 0);
        }

        std::vector<uint64_t> expected_seq(num_producers, 0);
        std::vector<TraceRecord> pop_buf(11);
        uint64_t total_popped = 0;

        while (true) {
            const size_t n = shm_ring_pop_batch(handle.ring, pop_buf.data(), pop_buf.size());
            if (n == 0u) break;
            for (size_t i = 0; i < n; ++i) {
                const uint32_t pid = pop_buf[i].pid;
                ASSERT_TRUE(pid < num_producers);
                /* Exact intra-PID FIFO ordering with zero gaps or duplicates */
                ASSERT_EQ(pop_buf[i].seq_id, expected_seq[pid]);
                expected_seq[pid]++;
                total_popped++;
            }
        }

        for (uint32_t p = 0; p < num_producers; ++p) {
            pthread_join(tids[p], nullptr);
            EXPECT_EQ(expected_seq[p], static_cast<uint64_t>(kPerProducer));
        }

        const uint64_t expected_total = static_cast<uint64_t>(num_producers) * kPerProducer;
        EXPECT_EQ(total_popped, expected_total);
        EXPECT_EQ(handle.ring->total_enqueued, expected_total);
        EXPECT_EQ(handle.ring->total_dequeued, expected_total);
        shm_ring_destroy(&handle);
    }
}

#if !defined(__SANITIZE_THREAD__)
TEST(ShmRing, MultiProcessForkStress) {
    constexpr uint32_t kProducers = 4;
    constexpr uint32_t kPerProducer = 4000;

    ShmRingHandle handle {};
    ASSERT_EQ(shm_ring_create_with_capacity(&handle, kProducers, 32u, true), 0);

    std::fflush(stdout);
    std::fflush(stderr);
    std::vector<pid_t> children;
    for (uint32_t p = 0; p < kProducers; ++p) {
        const pid_t cpid = ::fork();
        ASSERT_TRUE(cpid >= 0);
        if (cpid == 0) {
            std::vector<TraceRecord> batch(16);
            uint32_t sent = 0;
            while (sent < kPerProducer) {
                const uint32_t n = std::min<uint32_t>(16u, kPerProducer - sent);
                for (uint32_t i = 0; i < n; ++i) {
                    TraceRecord r {};
                    r.vaddr = (static_cast<uint64_t>(sent + i) << 12);
                    r.pc = 0x500000ULL + p;
                    r.seq_id = static_cast<uint64_t>(sent + i);
                    r.pid = p;
                    r.op = MEM_OP_READ;
                    batch[i] = r;
                }
                if (shm_ring_push_batch(handle.ring, batch.data(), n) != 0) {
                    ::_exit(1);
                }
                sent += n;
            }
            shm_ring_producer_done(handle.ring);
            ::_exit(0);
        }
        children.push_back(cpid);
    }

    std::vector<uint64_t> expected_seq(kProducers, 0);
    std::vector<TraceRecord> pop_buf(32);
    uint64_t total_popped = 0;
    while (true) {
        const size_t n = shm_ring_pop_batch(handle.ring, pop_buf.data(), pop_buf.size());
        if (n == 0u) break;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t pid = pop_buf[i].pid;
            ASSERT_TRUE(pid < kProducers);
            ASSERT_EQ(pop_buf[i].seq_id, expected_seq[pid]);
            expected_seq[pid]++;
            total_popped++;
        }
    }

    for (pid_t cpid : children) {
        int status = 0;
        ::waitpid(cpid, &status, 0);
        EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }

    EXPECT_EQ(total_popped, static_cast<uint64_t>(kProducers) * kPerProducer);
    EXPECT_EQ(handle.ring->total_enqueued, handle.ring->total_dequeued);
    shm_ring_destroy(&handle);
}
#endif

TEST(ConcurrentRunner, RealizedInterleavingExactReplayParity) {
    const fs::path base_dir = fs::temp_directory_path() / "belady_spec3_tests";
    const fs::path split_dir = base_dir / "w3_split";
    fs::remove_all(base_dir);

    belady::WorkloadConfig wcfg;
    wcfg.workload = WORKLOAD_MULTIPROC_MIXED;
    wcfg.num_accesses = 20000;
    wcfg.seed = 3001;
    wcfg.split_by_pid = true;

    belady::GenerationSummary gen_sum;
    std::string err;
    ASSERT_TRUE(belady::generate_workload_trace(wcfg, split_dir.string(), gen_sum, err));

    std::vector<belady::ConcurrencyMode> modes = {belady::ConcurrencyMode::THREADS};
#if !defined(__SANITIZE_THREAD__)
    modes.push_back(belady::ConcurrencyMode::PROCESSES);
#endif

    for (belady::ConcurrencyMode mode : modes) {
        const fs::path realized_path =
            base_dir / (std::string("realized_") + belady::concurrency_mode_name(mode) + ".btrace");

        belady::ConcurrentConfig ccfg;
        ASSERT_TRUE(belady::discover_pid_streams(split_dir.string(), ccfg.stream_paths, err));
        ccfg.policy = belady::PolicyKind::AI_LINEAR;
        ccfg.num_frames = 256;
        ccfg.mode = mode;
        ccfg.batch_size = 32;
        ccfg.record_realized_path = realized_path.string();

        belady::ConcurrentRunResult cres;
        ASSERT_TRUE(belady::run_concurrent_simulation(ccfg, cres, err));

        EXPECT_EQ(cres.ipc.total_enqueued, 20000ULL);
        EXPECT_EQ(cres.ipc.total_dequeued, 20000ULL);
        EXPECT_EQ(cres.vm_result.total_accesses, 20000ULL);

        /* Replay the realized .btrace offline through VMSimulator -> MUST match 100% identically! */
        belady::MappedTrace mt;
        ASSERT_TRUE(mt.open(realized_path.string(), true, err));
        ASSERT_EQ(mt.size(), 20000u);

        belady::VMSimulator sim;
        belady::SimConfig scfg;
        scfg.policy = belady::PolicyKind::AI_LINEAR;
        scfg.num_frames = 256;
        scfg.page_size = mt.header().page_size;
        scfg.num_processes = mt.header().num_processes;

        const auto offline_res = sim.run_trace(scfg, mt.records(), mt.size());
        EXPECT_EQ(offline_res.page_faults, cres.vm_result.page_faults);
        EXPECT_EQ(offline_res.page_hits, cres.vm_result.page_hits);
        EXPECT_EQ(offline_res.evictions, cres.vm_result.evictions);

        /* And verify Belady MIN <= AI-Linear on the exact realized concurrent trace! */
        scfg.policy = belady::PolicyKind::BELADY;
        const auto min_res = sim.run_trace(scfg, mt.records(), mt.size());
        EXPECT_LE(min_res.page_faults, offline_res.page_faults);
    }
}

int main() {
    return belady_test::run_all_tests();
}
