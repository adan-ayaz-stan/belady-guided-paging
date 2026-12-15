#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#include "common/trace_format.h"
#include "predictor/features.h"
#include "predictor/predictor.h"
#include "test_harness.hpp"

namespace {

constexpr uint32_t kParityMagic = 0x50525459u; /* "PRTY" */

struct __attribute__((packed)) GoldenHeader {
    uint32_t magic;
    uint32_t num_frames;
    uint32_t page_shift;
    uint32_t count;
};

struct __attribute__((packed)) GoldenEntry {
    TraceRecord  rec;
    FeatureInput feat;
    int32_t      score_q16;
    uint8_t      is_hit;
    uint8_t      linear_label;
    uint8_t      tree_label;
    uint8_t      pad;
    uint32_t     step;
};

static_assert(sizeof(GoldenHeader) == 16, "GoldenHeader must be 16 bytes");
static_assert(sizeof(GoldenEntry) == 56, "GoldenEntry must be 56 bytes");

} // namespace

TEST(PredictorFootprint, FitsInL1CacheSla) {
    const uint32_t lin_bytes = predictor_model_footprint_bytes(PREDICTOR_BACKEND_LINEAR);
    const uint32_t tree_bytes = predictor_model_footprint_bytes(PREDICTOR_BACKEND_TREE);
    EXPECT_GT(lin_bytes, 0u);
    EXPECT_LE(lin_bytes, 16384u);
    EXPECT_LE(tree_bytes, 16384u);
    EXPECT_TRUE(predictor_model_version() != nullptr);
}

TEST(ParityGolden, PythonToCBitExactFeaturesAndInference) {
    const std::filesystem::path golden_path = "tests/golden/parity_vectors.bin";
    ASSERT_TRUE(std::filesystem::exists(golden_path));

    std::ifstream ifs(golden_path, std::ios::binary);
    ASSERT_TRUE(ifs.good());

    GoldenHeader hdr {};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    ASSERT_TRUE(ifs.good());
    ASSERT_EQ(hdr.magic, kParityMagic);
    ASSERT_TRUE(hdr.count > 0u);

    std::vector<GoldenEntry> entries(hdr.count);
    ifs.read(reinterpret_cast<char*>(entries.data()),
             static_cast<std::streamsize>(entries.size() * sizeof(GoldenEntry)));
    ASSERT_TRUE(ifs.good());

    FeatureTracker tracker {};
    ASSERT_TRUE(feature_tracker_init(&tracker, hdr.num_frames));

    uint64_t feat_mismatches = 0;
    uint64_t score_mismatches = 0;
    uint64_t lin_mismatches = 0;
    uint64_t tree_mismatches = 0;

    for (uint32_t i = 0; i < hdr.count; ++i) {
        GoldenEntry e {};
        std::memcpy(&e, &entries[i], sizeof(GoldenEntry));

        FeatureInput actual {};
        feature_tracker_extract_and_update(
            &tracker, &e.rec, hdr.page_shift, e.step, e.is_hit != 0u, &actual);

        if (std::memcmp(&actual, &e.feat, sizeof(FeatureInput)) != 0) {
            if (feat_mismatches < 5) {
                std::fprintf(stderr,
                             "  Feature mismatch at step %u: pc(%u vs %u) reg(%u vs %u) "
                             "sc(%u vs %u) ss(%u vs %u) rec(%u vs %u) ph(%u vs %u) pch(%u vs %u)\n",
                             e.step,
                             actual.pc_bucket, e.feat.pc_bucket,
                             actual.region_bucket, e.feat.region_bucket,
                             actual.stride_class, e.feat.stride_class,
                             actual.stride_streak_bucket, e.feat.stride_streak_bucket,
                             actual.recency_bucket, e.feat.recency_bucket,
                             actual.page_hit_bucket, e.feat.page_hit_bucket,
                             actual.pc_hit_octile, e.feat.pc_hit_octile);
            }
            ++feat_mismatches;
        }

        const int32_t score = predictor_score_linear_q16(&actual);
        const uint8_t lin_lbl = static_cast<uint8_t>(predictor_predict_linear(&actual));
        const uint8_t tree_lbl = static_cast<uint8_t>(predictor_predict_tree(&actual));

        if (score != e.score_q16) ++score_mismatches;
        if (lin_lbl != e.linear_label) ++lin_mismatches;
        if (tree_lbl != e.tree_label) ++tree_mismatches;
    }

    feature_tracker_destroy(&tracker);

    std::printf("  Verified %u golden parity vectors: feat_err=%llu score_err=%llu "
                "lin_err=%llu tree_err=%llu\n",
                hdr.count,
                static_cast<unsigned long long>(feat_mismatches),
                static_cast<unsigned long long>(score_mismatches),
                static_cast<unsigned long long>(lin_mismatches),
                static_cast<unsigned long long>(tree_mismatches));

    EXPECT_EQ(feat_mismatches, 0ULL);
    EXPECT_EQ(score_mismatches, 0ULL);
    EXPECT_EQ(lin_mismatches, 0ULL);
    EXPECT_EQ(tree_mismatches, 0ULL);
}

int main() {
    return belady_test::run_all_tests();
}
