#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/hash_utils.h"
#include "common/prng.hpp"
#include "common/trace_format.h"
#include "common/trace_io.hpp"
#include "common/workloads.hpp"
#include "test_harness.hpp"

namespace fs = std::filesystem;

namespace {

fs::path temp_dir() {
    fs::path dir = fs::temp_directory_path() / "belady_spec1_cpp_tests";
    fs::create_directories(dir);
    return dir;
}

} // namespace

TEST(TraceFormat, StructSizesAndConstants) {
    EXPECT_EQ(sizeof(TraceHeader), 64u);
    EXPECT_EQ(sizeof(TraceRecord), 32u);
    EXPECT_EQ(BTRACE_MAGIC, 0x43525442u);
    EXPECT_TRUE(btrace_is_valid_page_size(256u));
    EXPECT_TRUE(btrace_is_valid_page_size(4096u));
    EXPECT_TRUE(btrace_is_valid_page_size(65536u));
    EXPECT_FALSE(btrace_is_valid_page_size(0u));
    EXPECT_FALSE(btrace_is_valid_page_size(128u));
    EXPECT_FALSE(btrace_is_valid_page_size(3000u));
    EXPECT_FALSE(btrace_is_valid_page_size(131072u));
    EXPECT_EQ(btrace_page_shift(4096u), 12u);
}

TEST(HashUtils, StandardFnv1a64Vectors) {
    /* Standard IETF FNV-1a 64-bit reference test vectors */
    EXPECT_EQ(belady_fnv1a64("", 0), 0xcbf29ce484222325ULL);
    EXPECT_EQ(belady_fnv1a64("a", 1), 0xaf63dc4c8601ec8cULL);
    EXPECT_EQ(belady_fnv1a64("foobar", 6), 0x85944171f73967e8ULL);

    /* Streaming update must equal one-shot hash */
    uint64_t h = belady_fnv1a64_init();
    h = belady_fnv1a64_update(h, "foo", 3);
    h = belady_fnv1a64_update(h, "bar", 3);
    EXPECT_EQ(h, 0x85944171f73967e8ULL);

    /* Mix64 deterministic non-trivial avalanche */
    EXPECT_EQ(belady_mix64(0ULL), 0xe220a8397b1dcdafULL);
    EXPECT_NE(belady_mix64(1ULL), belady_mix64(2ULL));
}

TEST(Prng, DeterminismAndZipfSkew) {
    belady::Xoshiro256StarStar rng1(42);
    belady::Xoshiro256StarStar rng2(42);
    belady::Xoshiro256StarStar rng3(43);

    for (int i = 0; i < 1000; ++i) {
        const uint64_t a = rng1.next_u64();
        const uint64_t b = rng2.next_u64();
        EXPECT_EQ(a, b);
        if (i == 0) {
            EXPECT_NE(a, rng3.next_u64());
        }
    }

    for (int i = 0; i < 1000; ++i) {
        EXPECT_LT(rng1.next_bounded(17), 17ULL);
        const double u = rng1.next_double();
        EXPECT_GE(u, 0.0);
        EXPECT_LT(u, 1.0);
    }

    belady::ZipfSampler zipf(256, 1.15);
    std::vector<uint64_t> counts(256, 0);
    for (int i = 0; i < 20000; ++i) {
        const uint64_t idx = zipf.sample(rng1);
        ASSERT_TRUE(idx < 256);
        counts[idx]++;
    }
    EXPECT_GT(counts[0], counts[10]);
    EXPECT_GT(counts[0], counts[200] * 10);
}

TEST(TraceIO, RoundTripAndEmptyTrace) {
    const fs::path p = temp_dir() / "roundtrip.btrace";
    std::string err;

    belady::TraceWriter writer;
    ASSERT_TRUE(writer.open(p.string(), WORKLOAD_SCAN_POLLUTED, 1234, 4096, 1, 0, true, err));
    for (uint64_t i = 0; i < 100; ++i) {
        TraceRecord rec {};
        rec.vaddr = 0x10000000ULL + i * 4096ULL;
        rec.pc = 0x00401000ULL;
        rec.seq_id = i;
        rec.pid = 0;
        rec.op = (i % 3 == 0) ? MEM_OP_WRITE : MEM_OP_READ;
        rec.region_hint = REGION_HINT_HOT_HEAP;
        rec.reserved = 0;
        ASSERT_TRUE(writer.append(rec, err));
    }
    ASSERT_TRUE(writer.finalize(err));

    belady::MappedTrace reader;
    ASSERT_TRUE(reader.open(p.string(), true, err));
    EXPECT_EQ(reader.size(), 100u);
    EXPECT_EQ(reader.header().prng_seed, 1234ULL);
    EXPECT_EQ(reader.header().payload_fnv1a64, writer.checksum());
    for (size_t i = 0; i < 100; ++i) {
        TraceRecord rec {};
        std::memcpy(&rec, &reader.records()[i], sizeof(TraceRecord));
        EXPECT_EQ(rec.seq_id, static_cast<uint64_t>(i));
        EXPECT_EQ(rec.vaddr, 0x10000000ULL + static_cast<uint64_t>(i) * 4096ULL);
    }
    reader.close();

    /* Empty trace edge case (0 records) */
    const fs::path empty_p = temp_dir() / "empty.btrace";
    belady::TraceWriter empty_writer;
    ASSERT_TRUE(empty_writer.open(empty_p.string(), WORKLOAD_UNKNOWN, 0, 4096, 1, 0, true, err));
    ASSERT_TRUE(empty_writer.finalize(err));
    ASSERT_TRUE(reader.open(empty_p.string(), true, err));
    EXPECT_EQ(reader.size(), 0u);
}

TEST(TraceIO, RejectsCorruptFiles) {
    const fs::path base_p = temp_dir() / "valid_for_corrupt.btrace";
    std::string err;

    belady::WorkloadConfig cfg;
    cfg.workload = WORKLOAD_UNIFORM_RANDOM;
    cfg.num_accesses = 64;
    cfg.seed = 99;
    belady::GenerationSummary summary;
    ASSERT_TRUE(belady::generate_workload_trace(cfg, base_p.string(), summary, err));

    std::ifstream ifs(base_p, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    ASSERT_EQ(raw.size(), 64u + 64u * 32u);

    auto write_bytes = [](const fs::path& path, const std::vector<uint8_t>& data) {
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    };

    belady::MappedTrace reader;

    /* 1. Too short (< 64 bytes) */
    const fs::path p_short = temp_dir() / "short.btrace";
    write_bytes(p_short, std::vector<uint8_t>(32, 0));
    EXPECT_FALSE(reader.open(p_short.string(), true, err));

    /* 2. Bad magic */
    auto bad_magic = raw;
    bad_magic[0] ^= 0xFFu;
    const fs::path p_magic = temp_dir() / "bad_magic.btrace";
    write_bytes(p_magic, bad_magic);
    EXPECT_FALSE(reader.open(p_magic.string(), true, err));

    /* 3. Bad version */
    auto bad_ver = raw;
    bad_ver[4] = 99;
    const fs::path p_ver = temp_dir() / "bad_ver.btrace";
    write_bytes(p_ver, bad_ver);
    EXPECT_FALSE(reader.open(p_ver.string(), true, err));

    /* 4. Invalid page_size (non power of two) */
    auto bad_pg = raw;
    uint32_t bad_ps = 3000;
    std::memcpy(bad_pg.data() + 8, &bad_ps, sizeof(bad_ps));
    const fs::path p_pg = temp_dir() / "bad_pg.btrace";
    write_bytes(p_pg, bad_pg);
    EXPECT_FALSE(reader.open(p_pg.string(), true, err));

    /* 5. Truncated payload */
    auto trunc = raw;
    trunc.resize(raw.size() - 16);
    const fs::path p_trunc = temp_dir() / "trunc.btrace";
    write_bytes(p_trunc, trunc);
    EXPECT_FALSE(reader.open(p_trunc.string(), true, err));

    /* 6. Single flipped payload byte (checksum failure) */
    auto bad_crc = raw;
    bad_crc[64 + 10] ^= 0x01u;
    const fs::path p_crc = temp_dir() / "bad_crc.btrace";
    write_bytes(p_crc, bad_crc);
    EXPECT_FALSE(reader.open(p_crc.string(), true, err));
}

TEST(Workloads, AllFourWorkloadsDeterminismAndOffsets) {
    const std::array<WorkloadType, 4> types = {
        WORKLOAD_SCAN_POLLUTED,
        WORKLOAD_STRIDED_MATRIX,
        WORKLOAD_MULTIPROC_MIXED,
        WORKLOAD_UNIFORM_RANDOM,
    };

    for (WorkloadType wt : types) {
        belady::WorkloadConfig cfg;
        cfg.workload = wt;
        cfg.num_accesses = 20000;
        cfg.seed = 3001;

        const fs::path p1 = temp_dir() / (std::string(btrace_workload_name(wt)) + "_1.btrace");
        const fs::path p2 = temp_dir() / (std::string(btrace_workload_name(wt)) + "_2.btrace");
        belady::GenerationSummary s1, s2;
        std::string err;

        ASSERT_TRUE(belady::generate_workload_trace(cfg, p1.string(), s1, err));
        ASSERT_TRUE(belady::generate_workload_trace(cfg, p2.string(), s2, err));

        EXPECT_EQ(s1.record_count, 20000ULL);
        EXPECT_EQ(s1.payload_fnv1a64, s2.payload_fnv1a64);
        EXPECT_EQ(s1.unique_pages, s2.unique_pages);
        EXPECT_GT(s1.unique_pages, 50ULL);

        belady::MappedTrace mt;
        ASSERT_TRUE(mt.open(p1.string(), true, err));
        EXPECT_EQ(mt.size(), 20000u);
        if (wt == WORKLOAD_MULTIPROC_MIXED) {
            EXPECT_EQ(mt.header().num_processes, 4u);
            EXPECT_EQ(mt.header().flags & BTRACE_FLAG_INTERLEAVED, BTRACE_FLAG_INTERLEAVED);
        } else {
            EXPECT_EQ(mt.header().num_processes, 1u);
        }
    }

    /* Verify --pc-offset and --vaddr-offset shift addresses cleanly */
    belady::WorkloadConfig base_cfg;
    base_cfg.workload = WORKLOAD_SCAN_POLLUTED;
    base_cfg.num_accesses = 500;
    base_cfg.seed = 777;

    belady::WorkloadConfig shifted_cfg = base_cfg;
    shifted_cfg.pc_offset = 0x10000ULL;
    shifted_cfg.vaddr_offset = 0x05000000ULL;

    const fs::path p_base = temp_dir() / "offset_base.btrace";
    const fs::path p_shift = temp_dir() / "offset_shift.btrace";
    belady::GenerationSummary sb, ss;
    std::string err;
    ASSERT_TRUE(belady::generate_workload_trace(base_cfg, p_base.string(), sb, err));
    ASSERT_TRUE(belady::generate_workload_trace(shifted_cfg, p_shift.string(), ss, err));

    belady::MappedTrace mb, ms;
    ASSERT_TRUE(mb.open(p_base.string(), true, err));
    ASSERT_TRUE(ms.open(p_shift.string(), true, err));
    for (size_t i = 0; i < 500; ++i) {
        TraceRecord rb {}, rs {};
        std::memcpy(&rb, &mb.records()[i], sizeof(TraceRecord));
        std::memcpy(&rs, &ms.records()[i], sizeof(TraceRecord));
        EXPECT_EQ(rs.pc, rb.pc + 0x10000ULL);
        EXPECT_EQ(rs.vaddr, rb.vaddr + 0x05000000ULL);
    }
}

TEST(Workloads, MultiProcSplitByPidAndCsvExport) {
    const fs::path split_dir = temp_dir() / "w3_split";
    fs::remove_all(split_dir);

    belady::WorkloadConfig cfg;
    cfg.workload = WORKLOAD_MULTIPROC_MIXED;
    cfg.num_accesses = 10000;
    cfg.seed = 3001;
    cfg.split_by_pid = true;

    belady::GenerationSummary summary;
    std::string err;
    ASSERT_TRUE(belady::generate_workload_trace(cfg, split_dir.string(), summary, err));
    ASSERT_EQ(summary.split_files.size(), 4u);

    uint64_t sum_records = 0;
    for (uint32_t pid = 0; pid < 4; ++pid) {
        belady::MappedTrace mt;
        ASSERT_TRUE(mt.open(summary.split_files[pid], true, err));
        EXPECT_EQ(mt.header().num_processes, 1u);
        EXPECT_GT(mt.size(), 0u);
        sum_records += mt.size();
        for (size_t i = 0; i < mt.size(); ++i) {
            TraceRecord r {};
            std::memcpy(&r, &mt.records()[i], sizeof(TraceRecord));
            EXPECT_EQ(r.pid, pid);
            EXPECT_EQ(r.seq_id, static_cast<uint64_t>(i));
        }
    }
    EXPECT_EQ(sum_records, 10000ULL);

    /* CSV export sanity */
    const fs::path csv_p = temp_dir() / "sample.csv";
    ASSERT_TRUE(belady::export_trace_csv(
        (split_dir / "interleaved.btrace").string(), csv_p.string(), 25, err));
    std::ifstream csv_in(csv_p);
    size_t lines = 0;
    std::string line;
    while (std::getline(csv_in, line)) {
        ++lines;
    }
    EXPECT_EQ(lines, 26u); /* 1 header + 25 rows */
}

int main() {
    return belady_test::run_all_tests();
}
