#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/prng.hpp"
#include "common/trace_format.h"
#include "common/trace_io.hpp"
#include "common/workloads.hpp"
#include "test_harness.hpp"
#include "vm/policy.hpp"
#include "vm/policy_ai.hpp"
#include "vm/simulator.hpp"

namespace {

std::vector<TraceRecord> make_vpn_trace(const std::vector<uint64_t>& vpns,
                                        uint32_t pid = 0,
                                        uint8_t op = MEM_OP_READ) {
    std::vector<TraceRecord> out;
    out.reserve(vpns.size());
    for (size_t i = 0; i < vpns.size(); ++i) {
        TraceRecord r {};
        r.vaddr = vpns[i] << 12;
        r.pc = 0x00401000ULL;
        r.seq_id = static_cast<uint64_t>(i);
        r.pid = pid;
        r.op = op;
        r.region_hint = REGION_HINT_UNKNOWN;
        r.reserved = 0;
        out.push_back(r);
    }
    return out;
}

} // namespace

TEST(PoliciesExact, FifoBeladyAnomaly) {
    const auto trace = make_vpn_trace({1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5});
    belady::VMSimulator sim;

    belady::SimConfig c3;
    c3.policy = belady::PolicyKind::FIFO;
    c3.num_frames = 3;
    const auto r3 = sim.run_trace(c3, trace.data(), trace.size());
    EXPECT_EQ(r3.page_faults, 9ULL);

    belady::SimConfig c4 = c3;
    c4.num_frames = 4;
    const auto r4 = sim.run_trace(c4, trace.data(), trace.size());
    EXPECT_EQ(r4.page_faults, 10ULL);
    EXPECT_GT(r4.page_faults, r3.page_faults);
}

TEST(PoliciesExact, TextbookLruAndBeladyMin) {
    const auto trace = make_vpn_trace({7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2});
    belady::VMSimulator sim;

    belady::SimConfig cfg;
    cfg.num_frames = 3;

    cfg.policy = belady::PolicyKind::LRU;
    const auto r_lru = sim.run_trace(cfg, trace.data(), trace.size());
    EXPECT_EQ(r_lru.page_faults, 9ULL);
    EXPECT_EQ(r_lru.compulsory_faults, 6ULL);
    EXPECT_EQ(r_lru.capacity_faults, 3ULL);
    EXPECT_EQ(r_lru.page_hits, 4ULL);

    cfg.policy = belady::PolicyKind::BELADY;
    const auto r_min = sim.run_trace(cfg, trace.data(), trace.size());
    EXPECT_EQ(r_min.page_faults, 7ULL);
    EXPECT_EQ(r_min.compulsory_faults, 6ULL);
    EXPECT_EQ(r_min.capacity_faults, 1ULL);
}

TEST(PoliciesExact, TextbookClock) {
    const auto trace = make_vpn_trace({2, 3, 2, 1, 5, 2, 4, 5, 3, 2, 5, 2});
    belady::VMSimulator sim;

    belady::SimConfig cfg;
    cfg.policy = belady::PolicyKind::CLOCK;
    cfg.num_frames = 3;
    const auto res = sim.run_trace(cfg, trace.data(), trace.size());
    EXPECT_EQ(res.page_faults, 8ULL);
    EXPECT_EQ(res.page_hits, 4ULL);
}

TEST(PoliciesExact, BeladyHitKeyUpdateRegression) {
    /*
     * Frame capacity F = 2.
     * Step 0: page 1 (next_use=2) -> load f0
     * Step 1: page 2 (next_use=4) -> load f1
     * Step 2: page 1 HIT! next_use[2] = INF (never used again!).
     *         If Belady forgets to update heap key on hit, it still thinks page 1 has next_use=2
     *         and evicts page 2 at step 3 (causing extra fault at step 4).
     *         With proper key update on hit, Belady evicts page 1 at step 3 -> HIT at step 4!
     * Step 3: page 3 (fault, must evict page 1)
     * Step 4: page 2 (MUST BE HIT!)
     */
    const auto trace = make_vpn_trace({1, 2, 1, 3, 2});
    belady::VMSimulator sim;
    belady::SimConfig cfg;
    cfg.policy = belady::PolicyKind::BELADY;
    cfg.num_frames = 2;
    cfg.record_hits = true;
    const auto res = sim.run_trace(cfg, trace.data(), trace.size());
    EXPECT_EQ(res.page_faults, 3ULL);
    ASSERT_EQ(res.hit_vector.size(), 5u);
    EXPECT_EQ(res.hit_vector[4], 1u);
}

TEST(VmInvariants, AccountingDirtyAndLocalAllocation) {
    /* Multi-process trace with writes to verify dirty writebacks and local_equal isolation */
    std::vector<TraceRecord> trace;
    for (uint64_t i = 0; i < 40; ++i) {
        TraceRecord r0 {};
        r0.vaddr = ((i % 4) << 12);
        r0.pc = 0x401000;
        r0.seq_id = i * 2;
        r0.pid = 0;
        r0.op = (i % 2 == 0) ? MEM_OP_WRITE : MEM_OP_READ;
        trace.push_back(r0);

        TraceRecord r1 {};
        r1.vaddr = ((100 + i) << 12); /* Pure scan for PID 1 */
        r1.pc = 0x402000;
        r1.seq_id = i * 2 + 1;
        r1.pid = 1;
        r1.op = MEM_OP_READ;
        trace.push_back(r1);
    }

    belady::VMSimulator sim;

    /* Global mode: PID 1's scan pollutes PID 0's 4 hot pages under LRU(F=8) */
    belady::SimConfig gcfg;
    gcfg.policy = belady::PolicyKind::LRU;
    gcfg.num_frames = 8;
    gcfg.num_processes = 2;
    gcfg.alloc_mode = belady::AllocMode::GLOBAL;
    const auto rg = sim.run_trace(gcfg, trace.data(), trace.size());
    EXPECT_EQ(rg.page_hits + rg.page_faults, trace.size());
    EXPECT_EQ(rg.compulsory_faults + rg.capacity_faults, rg.page_faults);
    EXPECT_EQ(rg.compulsory_faults, rg.unique_pages);
    EXPECT_EQ(rg.evictions, rg.page_faults - 8ULL);
    EXPECT_LE(rg.dirty_writebacks, rg.evictions);

    /* Local-equal mode: PID 0 gets 4 dedicated frames -> ONLY 4 compulsory faults for PID 0! */
    belady::SimConfig lcfg = gcfg;
    lcfg.alloc_mode = belady::AllocMode::LOCAL_EQUAL;
    const auto rl = sim.run_trace(lcfg, trace.data(), trace.size());
    ASSERT_EQ(rl.per_pid_stats.size(), 2u);
    EXPECT_EQ(rl.per_pid_stats[0].page_faults, 4ULL);
    EXPECT_EQ(rl.per_pid_stats[0].capacity_faults, 0ULL);
    EXPECT_EQ(rl.per_pid_stats[1].page_faults, 40ULL);

    /* Reject F < num_processes in local_equal mode */
    belady::SimConfig bad_cfg = lcfg;
    bad_cfg.num_frames = 1;
    bool threw = false;
    try {
        (void)sim.run_trace(bad_cfg, trace.data(), trace.size());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    EXPECT_TRUE(threw);
}

TEST(PolicyAI, BucketInvariantsStress) {
    /* Directly drive PolicyAI across 5,000 random inserts/hits/evictions and verify bucket structure */
    constexpr uint32_t F = 32;
    belady::PolicyAI pol(PREDICTOR_BACKEND_LINEAR, true);
    pol.init(F, 12u, nullptr, 0);

    belady::Xoshiro256StarStar rng(12345);
    std::vector<uint8_t> resident(F, 0u);
    uint32_t count = 0u;

    for (uint64_t step = 0; step < 5000; ++step) {
        TraceRecord rec {};
        rec.vaddr = rng.next_bounded(256) << 12;
        rec.pc = 0x401000ULL + rng.next_bounded(8) * 0x40ULL;
        rec.seq_id = step;
        rec.pid = 0;
        rec.op = rng.next_bernoulli(0.2) ? MEM_OP_WRITE : MEM_OP_READ;

        if (count < F) {
            const uint32_t fid = count;
            resident[fid] = 1u;
            ++count;
            pol.on_insert(fid, rec, step);
        } else if (rng.next_bernoulli(0.5)) {
            const uint32_t fid = static_cast<uint32_t>(rng.next_bounded(F));
            pol.on_hit(fid, rec, step);
        } else {
            const uint32_t victim = pol.select_victim(rec, step);
            ASSERT_TRUE(victim < F);
            ASSERT_TRUE(resident[victim] == 1u);
            pol.on_insert(victim, rec, step);
        }
        ASSERT_TRUE(pol.verify_invariants(count));
    }

    belady::PolicyTelemetry pt;
    pol.export_policy_stats(pt);
    EXPECT_TRUE(pt.has_ai_telemetry);
    EXPECT_EQ(pt.predictions_total, 5000ULL);
    EXPECT_EQ(pt.predicted_friendly + pt.predicted_averse, 5000ULL);
}

TEST(MathematicalProperties, BeladyOptimalityAndLruStackInclusion) {
    const std::array<belady::PolicyKind, 5> online_policies = {
        belady::PolicyKind::FIFO,
        belady::PolicyKind::CLOCK,
        belady::PolicyKind::LRU,
        belady::PolicyKind::AI_LINEAR,
        belady::PolicyKind::AI_TREE,
    };

    belady::VMSimulator sim;

    /* 1. Oracle Optimality across 15 random/structured traces and capacities F in {1, 2, 4, 8, 32} */
    const std::array<uint32_t, 5> caps = {1, 2, 4, 8, 32};
    for (uint64_t seed = 1; seed <= 10; ++seed) {
        belady::Xoshiro256StarStar rng(seed * 997ULL);
        belady::ZipfSampler zipf(64, 1.1);
        std::vector<uint64_t> vpns;
        vpns.reserve(600);
        for (size_t i = 0; i < 600; ++i) {
            vpns.push_back((i % 20 < 15) ? zipf.sample(rng) : (100ULL + (i % 80)));
        }
        const auto trace = make_vpn_trace(vpns);

        for (uint32_t F : caps) {
            belady::SimConfig min_cfg;
            min_cfg.policy = belady::PolicyKind::BELADY;
            min_cfg.num_frames = F;
            const auto min_res = sim.run_trace(min_cfg, trace.data(), trace.size());

            for (belady::PolicyKind pk : online_policies) {
                belady::SimConfig cfg;
                cfg.policy = pk;
                cfg.num_frames = F;
                const auto res = sim.run_trace(cfg, trace.data(), trace.size());
                EXPECT_LE(min_res.page_faults, res.page_faults);
            }
        }
    }

    /* 2. LRU Stack Inclusion Property: Faults_LRU(F+1) <= Faults_LRU(F) for F = 1..20 */
    for (uint64_t seed = 100; seed < 110; ++seed) {
        belady::Xoshiro256StarStar rng(seed);
        std::vector<uint64_t> vpns;
        vpns.reserve(500);
        for (size_t i = 0; i < 500; ++i) {
            vpns.push_back(rng.next_bounded(30));
        }
        const auto trace = make_vpn_trace(vpns);

        uint64_t prev_faults = UINT64_MAX;
        for (uint32_t F = 1; F <= 20; ++F) {
            belady::SimConfig cfg;
            cfg.policy = belady::PolicyKind::LRU;
            cfg.num_frames = F;
            const auto res = sim.run_trace(cfg, trace.data(), trace.size());
            EXPECT_LE(res.page_faults, prev_faults);
            prev_faults = res.page_faults;
        }
    }
}

TEST(WorkloadEndToEnd, StreamingMatchesBatchReplay) {
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "belady_spec2_stream.btrace";
    belady::WorkloadConfig wcfg;
    wcfg.workload = WORKLOAD_SCAN_POLLUTED;
    wcfg.num_accesses = 10000;
    wcfg.seed = 3001;
    belady::GenerationSummary summary;
    std::string err;
    ASSERT_TRUE(belady::generate_workload_trace(wcfg, tmp.string(), summary, err));

    belady::MappedTrace mt;
    ASSERT_TRUE(mt.open(tmp.string(), true, err));

    belady::VMSimulator sim_batch, sim_stream;
    belady::SimConfig cfg;
    cfg.policy = belady::PolicyKind::AI_LINEAR;
    cfg.num_frames = 128;
    cfg.page_size = mt.header().page_size;
    cfg.num_processes = mt.header().num_processes;

    const auto rb = sim_batch.run_trace(cfg, mt.records(), mt.size());

    sim_stream.begin_stream(cfg);
    for (size_t i = 0; i < mt.size(); ++i) {
        TraceRecord rec {};
        std::memcpy(&rec, &mt.records()[i], sizeof(TraceRecord));
        sim_stream.step(rec);
    }
    const auto rs = sim_stream.finish_stream();

    EXPECT_EQ(rb.page_faults, rs.page_faults);
    EXPECT_EQ(rb.page_hits, rs.page_hits);
    EXPECT_EQ(rb.evictions, rs.evictions);
    EXPECT_EQ(rb.dirty_writebacks, rs.dirty_writebacks);

    /* Verify Belady MIN strictly beats LRU on scan_polluted at F=128 */
    cfg.policy = belady::PolicyKind::LRU;
    const auto r_lru = sim_batch.run_trace(cfg, mt.records(), mt.size());
    cfg.policy = belady::PolicyKind::BELADY;
    const auto r_min = sim_batch.run_trace(cfg, mt.records(), mt.size());
    EXPECT_LT(r_min.page_faults, r_lru.page_faults);
}

int main() {
    return belady_test::run_all_tests();
}
