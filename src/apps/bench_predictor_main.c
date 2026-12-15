/*
 * Pure C17 inference latency, static footprint & stage breakdown microbenchmark
 * (SPEC-005 § 2.4, SPEC-007 § 3.1).
 *
 * Zero C++, zero Python runtime. Uses CLOCK_MONOTONIC_RAW over batched windows
 * (K = 100 calls per timing pair) to resolve sub-100ns C predictions, and optional
 * --breakdown <trace.btrace> to isolate feature-extraction time vs pure inference time.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/hash_utils.h"
#include "common/timing.h"
#include "common/trace_format.h"
#include "predictor/features.h"
#include "predictor/predictor.h"

#define BENCH_POOL_SIZE      100000u
#define BENCH_WARMUP_CALLS   50000u
#define BENCH_NUM_WINDOWS    10000u
#define BENCH_CALLS_PER_WIN  100u
#define BREAKDOWN_REPS       5u

#define SLA_P50_US           0.50
#define SLA_P99_US           1.50
#define SLA_FOOTPRINT_BYTES  16384u

typedef struct {
    double mean_us;
    double p50_us;
    double p95_us;
    double p99_us;
    double min_us;
    uint32_t footprint_bytes;
    uint64_t friendly_count;
} BenchMetrics;

typedef struct {
    bool     ran;
    uint64_t records_profiled;
    uint32_t num_frames;
    uint32_t repetitions;
    double   feature_extract_median_ns;
    double   feature_extract_mean_ns;
    double   infer_linear_on_trace_ns;
    double   infer_tree_on_trace_ns;
} StageBreakdown;

static int cmp_double(const void* a, const void* b) {
    const double da = *(const double*)a;
    const double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

static void populate_feature_pool(FeatureInput* pool, size_t n) {
    uint64_t s = 0xdeadbeefcafebabeULL;
    for (size_t i = 0; i < n; ++i) {
        s = belady_mix64(s + (uint64_t)i);
        pool[i].pc_bucket            = (uint16_t)(s & 255ULL);
        pool[i].region_bucket        = (uint16_t)((s >> 8) & 127ULL);
        pool[i].stride_class         = (uint8_t)(((s >> 16) & 255ULL) % BELADY_STRIDE_CLASSES);
        pool[i].stride_streak_bucket = (uint8_t)((s >> 24) & 3ULL);
        pool[i].recency_bucket       = (uint8_t)((s >> 28) & 7ULL);
        pool[i].page_hit_bucket      = (uint8_t)((s >> 32) & 7ULL);
        pool[i].pc_hit_octile        = (uint8_t)((s >> 36) & 7ULL);
        pool[i].op_is_write          = (uint8_t)((s >> 40) & 1ULL);
        pool[i].is_hit               = (uint8_t)((s >> 41) & 1ULL);
        pool[i].pc_stride_cross      = (uint8_t)((s >> 44) & 63ULL);
    }
}

static double measure_timer_floor_ns(void) {
    double samples[2000];
    for (size_t i = 0; i < 2000; ++i) {
        const uint64_t t0 = belady_now_ns();
        const uint64_t t1 = belady_now_ns();
        samples[i] = (t1 >= t0) ? (double)(t1 - t0) : 0.0;
    }
    qsort(samples, 2000, sizeof(double), cmp_double);
    return samples[1000];
}

static BenchMetrics run_backend_bench(PredictorBackend backend,
                                      const FeatureInput* pool,
                                      double timer_floor_ns) {
    volatile uint32_t sink = 0u;

    for (size_t i = 0; i < BENCH_WARMUP_CALLS; ++i) {
        sink += (uint32_t)predictor_predict(backend, &pool[i % BENCH_POOL_SIZE]);
    }

    double* win_us = (double*)malloc(BENCH_NUM_WINDOWS * sizeof(double));
    if (!win_us) {
        fprintf(stderr, "Error: out of memory in bench\n");
        exit(2);
    }

    uint64_t friendly = 0ULL;
    double sum_us = 0.0;
    size_t idx = 0u;

    for (size_t w = 0; w < BENCH_NUM_WINDOWS; ++w) {
        uint32_t local_acc = 0u;
        const uint64_t t0 = belady_now_ns();
        for (size_t k = 0; k < BENCH_CALLS_PER_WIN; ++k) {
            const FeatureInput* f = &pool[idx];
            idx++;
            if (idx == BENCH_POOL_SIZE) idx = 0u;
            local_acc += (uint32_t)predictor_predict(backend, f);
        }
        const uint64_t t1 = belady_now_ns();
        sink += local_acc;
        friendly += (uint64_t)local_acc;

        double elapsed_ns = (t1 >= t0) ? (double)(t1 - t0) : 0.0;
        if (elapsed_ns > timer_floor_ns) {
            elapsed_ns -= timer_floor_ns;
        }
        const double per_call_us = (elapsed_ns / (double)BENCH_CALLS_PER_WIN) / 1000.0;
        win_us[w] = per_call_us;
        sum_us += per_call_us;
    }
    (void)sink;

    qsort(win_us, BENCH_NUM_WINDOWS, sizeof(double), cmp_double);

    BenchMetrics m;
    m.mean_us = sum_us / (double)BENCH_NUM_WINDOWS;
    m.min_us  = win_us[0];
    m.p50_us  = win_us[(BENCH_NUM_WINDOWS * 50u) / 100u];
    m.p95_us  = win_us[(BENCH_NUM_WINDOWS * 95u) / 100u];
    m.p99_us  = win_us[(BENCH_NUM_WINDOWS * 99u) / 100u];
    m.footprint_bytes = predictor_model_footprint_bytes(backend);
    m.friendly_count = friendly;

    free(win_us);
    return m;
}

static StageBreakdown run_stage_breakdown(const char* trace_path, uint32_t num_frames) {
    StageBreakdown sb;
    memset(&sb, 0, sizeof(sb));

    FILE* fp = fopen(trace_path, "rb");
    if (!fp) {
        fprintf(stderr, "Error: cannot open breakdown trace '%s'\n", trace_path);
        exit(2);
    }

    TraceHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != BTRACE_MAGIC ||
        hdr.version != BTRACE_VERSION || !btrace_is_valid_page_size(hdr.page_size)) {
        fprintf(stderr, "Error: invalid .btrace header in '%s'\n", trace_path);
        fclose(fp);
        exit(2);
    }

    const size_t n = (size_t)hdr.record_count;
    const uint32_t shift = btrace_page_shift(hdr.page_size);
    TraceRecord* recs = (TraceRecord*)malloc(n * sizeof(TraceRecord));
    FeatureInput* extracted = (FeatureInput*)malloc(n * sizeof(FeatureInput));
    if (!recs || !extracted) {
        fprintf(stderr, "Error: out of memory loading breakdown trace\n");
        free(recs);
        free(extracted);
        fclose(fp);
        exit(2);
    }

    if (fread(recs, sizeof(TraceRecord), n, fp) != n) {
        fprintf(stderr, "Error: truncated breakdown trace '%s'\n", trace_path);
        free(recs);
        free(extracted);
        fclose(fp);
        exit(2);
    }
    fclose(fp);

    FeatureTracker tracker;
    if (!feature_tracker_init(&tracker, num_frames)) {
        fprintf(stderr, "Error: failed to init FeatureTracker\n");
        free(recs);
        free(extracted);
        exit(2);
    }

    volatile uint32_t sink = 0u;
    double feat_reps[BREAKDOWN_REPS];
    double lin_reps[BREAKDOWN_REPS];
    double tree_reps[BREAKDOWN_REPS];

    /* Warmup pass */
    feature_tracker_reset(&tracker);
    for (size_t i = 0; i < n; ++i) {
        feature_tracker_extract_and_update(&tracker, &recs[i], shift, (uint64_t)i, (i & 3u) != 0u, &extracted[i]);
    }

    for (unsigned rep = 0; rep < BREAKDOWN_REPS; ++rep) {
        feature_tracker_reset(&tracker);
        const uint64_t t0 = belady_now_ns();
        for (size_t i = 0; i < n; ++i) {
            feature_tracker_extract_and_update(&tracker, &recs[i], shift, (uint64_t)i, (i & 3u) != 0u, &extracted[i]);
        }
        const uint64_t t1 = belady_now_ns();
        feat_reps[rep] = (double)(t1 - t0) / (double)n;
        sink += extracted[n - 1u].recency_bucket;

        uint32_t acc = 0u;
        const uint64_t t2 = belady_now_ns();
        for (size_t i = 0; i < n; ++i) {
            acc += (uint32_t)predictor_predict_linear(&extracted[i]);
        }
        const uint64_t t3 = belady_now_ns();
        lin_reps[rep] = (double)(t3 - t2) / (double)n;
        sink += acc;

        acc = 0u;
        const uint64_t t4 = belady_now_ns();
        for (size_t i = 0; i < n; ++i) {
            acc += (uint32_t)predictor_predict_tree(&extracted[i]);
        }
        const uint64_t t5 = belady_now_ns();
        tree_reps[rep] = (double)(t5 - t4) / (double)n;
        sink += acc;
    }
    (void)sink;

    feature_tracker_destroy(&tracker);
    free(recs);
    free(extracted);

    double feat_sum = 0.0;
    for (unsigned r = 0; r < BREAKDOWN_REPS; ++r) feat_sum += feat_reps[r];
    qsort(feat_reps, BREAKDOWN_REPS, sizeof(double), cmp_double);
    qsort(lin_reps, BREAKDOWN_REPS, sizeof(double), cmp_double);
    qsort(tree_reps, BREAKDOWN_REPS, sizeof(double), cmp_double);

    sb.ran = true;
    sb.records_profiled = (uint64_t)n;
    sb.num_frames = num_frames;
    sb.repetitions = BREAKDOWN_REPS;
    sb.feature_extract_median_ns = feat_reps[BREAKDOWN_REPS / 2u];
    sb.feature_extract_mean_ns = feat_sum / (double)BREAKDOWN_REPS;
    sb.infer_linear_on_trace_ns = lin_reps[BREAKDOWN_REPS / 2u];
    sb.infer_tree_on_trace_ns = tree_reps[BREAKDOWN_REPS / 2u];
    return sb;
}

int main(int argc, char** argv) {
    const char* out_json = NULL;
    const char* breakdown_trace = NULL;
    uint32_t breakdown_frames = 256u;
    bool check_sla = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--output-json") == 0 && i + 1 < argc) {
            out_json = argv[++i];
        } else if (strcmp(argv[i], "--breakdown") == 0 && i + 1 < argc) {
            breakdown_trace = argv[++i];
        } else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            breakdown_frames = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (breakdown_frames == 0u) breakdown_frames = 256u;
        } else if (strcmp(argv[i], "--check-sla") == 0) {
            check_sla = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: %s [--output-json <path>] [--breakdown <trace.btrace>] [--frames F] [--check-sla]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
            return 1;
        }
    }

    FeatureInput* pool = (FeatureInput*)malloc(BENCH_POOL_SIZE * sizeof(FeatureInput));
    if (!pool) {
        fprintf(stderr, "Error: failed to allocate benchmark pool\n");
        return 2;
    }
    populate_feature_pool(pool, BENCH_POOL_SIZE);

    const double floor_ns = measure_timer_floor_ns();
    const BenchMetrics m_lin  = run_backend_bench(PREDICTOR_BACKEND_LINEAR, pool, floor_ns);
    const BenchMetrics m_tree = run_backend_bench(PREDICTOR_BACKEND_TREE, pool, floor_ns);
    free(pool);

    StageBreakdown sb;
    memset(&sb, 0, sizeof(sb));
    if (breakdown_trace != NULL) {
        sb = run_stage_breakdown(breakdown_trace, breakdown_frames);
    }

    const bool sla_ok = (m_lin.p50_us <= SLA_P50_US) &&
                        (m_lin.p99_us <= SLA_P99_US) &&
                        (m_tree.p50_us <= SLA_P50_US) &&
                        (m_tree.p99_us <= SLA_P99_US) &&
                        (m_lin.footprint_bytes <= SLA_FOOTPRINT_BYTES) &&
                        (m_tree.footprint_bytes <= SLA_FOOTPRINT_BYTES);

    fprintf(stderr,
            "\nPure C17 Predictor Microbenchmark | version=%s | default=%s | windows=%u x %u calls\n"
            "  Timer median floor: %.1f ns\n"
            "  %-12s  mean=%.4f us (%.1f ns)  p50=%.4f us  p95=%.4f us  p99=%.4f us  footprint=%u B\n"
            "  %-12s  mean=%.4f us (%.1f ns)  p50=%.4f us  p95=%.4f us  p99=%.4f us  footprint=%u B\n"
            "  SLA (p50 <= %.2f us, p99 <= %.2f us, footprint <= %u B): %s\n",
            predictor_model_version(),
            (predictor_default_backend() == PREDICTOR_BACKEND_TREE) ? "ai_tree" : "ai_linear",
            BENCH_NUM_WINDOWS,
            BENCH_CALLS_PER_WIN,
            floor_ns,
            "ai_linear", m_lin.mean_us, m_lin.mean_us * 1000.0, m_lin.p50_us, m_lin.p95_us, m_lin.p99_us, m_lin.footprint_bytes,
            "ai_tree",   m_tree.mean_us, m_tree.mean_us * 1000.0, m_tree.p50_us, m_tree.p95_us, m_tree.p99_us, m_tree.footprint_bytes,
            SLA_P50_US, SLA_P99_US, SLA_FOOTPRINT_BYTES,
            sla_ok ? "PASS" : "FAIL");
    if (sb.ran) {
        fprintf(stderr,
                "  Stage Breakdown (%llu records, F=%u, %u reps): feature_extract=%.2f ns | "
                "infer_linear=%.2f ns | infer_tree=%.2f ns\n",
                (unsigned long long)sb.records_profiled,
                sb.num_frames,
                sb.repetitions,
                sb.feature_extract_median_ns,
                sb.infer_linear_on_trace_ns,
                sb.infer_tree_on_trace_ns);
    }
    fprintf(stderr, "\n");

    FILE* fp = stdout;
    if (out_json != NULL) {
        fp = fopen(out_json, "w");
        if (!fp) {
            fprintf(stderr, "Error: cannot open '%s' for writing\n", out_json);
            return 2;
        }
    }

    fprintf(fp,
            "{\n"
            "  \"model_version\": \"%s\",\n"
            "  \"default_backend\": \"%s\",\n"
            "  \"warmup_calls\": %u,\n"
            "  \"windows\": %u,\n"
            "  \"calls_per_window\": %u,\n"
            "  \"clock_source\": \"CLOCK_MONOTONIC_RAW\",\n"
            "  \"timer_floor_ns\": %.2f,\n"
            "  \"sla_passed\": %s,\n"
            "  \"backends\": {\n"
            "    \"ai_linear\": {\n"
            "      \"mean_us\": %.6f,\n"
            "      \"p50_us\": %.6f,\n"
            "      \"p95_us\": %.6f,\n"
            "      \"p99_us\": %.6f,\n"
            "      \"min_us\": %.6f,\n"
            "      \"footprint_bytes\": %u\n"
            "    },\n"
            "    \"ai_tree\": {\n"
            "      \"mean_us\": %.6f,\n"
            "      \"p50_us\": %.6f,\n"
            "      \"p95_us\": %.6f,\n"
            "      \"p99_us\": %.6f,\n"
            "      \"min_us\": %.6f,\n"
            "      \"footprint_bytes\": %u\n"
            "    }\n"
            "  }",
            predictor_model_version(),
            (predictor_default_backend() == PREDICTOR_BACKEND_TREE) ? "ai_tree" : "ai_linear",
            BENCH_WARMUP_CALLS,
            BENCH_NUM_WINDOWS,
            BENCH_CALLS_PER_WIN,
            floor_ns,
            sla_ok ? "true" : "false",
            m_lin.mean_us, m_lin.p50_us, m_lin.p95_us, m_lin.p99_us, m_lin.min_us, m_lin.footprint_bytes,
            m_tree.mean_us, m_tree.p50_us, m_tree.p95_us, m_tree.p99_us, m_tree.min_us, m_tree.footprint_bytes);

    if (sb.ran) {
        fprintf(fp,
                ",\n  \"stage_breakdown_c\": {\n"
                "    \"records_profiled\": %llu,\n"
                "    \"num_frames\": %u,\n"
                "    \"repetitions\": %u,\n"
                "    \"feature_extract_median_ns\": %.3f,\n"
                "    \"feature_extract_mean_ns\": %.3f,\n"
                "    \"infer_linear_on_trace_ns\": %.3f,\n"
                "    \"infer_tree_on_trace_ns\": %.3f\n"
                "  }\n",
                (unsigned long long)sb.records_profiled,
                sb.num_frames,
                sb.repetitions,
                sb.feature_extract_median_ns,
                sb.feature_extract_mean_ns,
                sb.infer_linear_on_trace_ns,
                sb.infer_tree_on_trace_ns);
    } else {
        fprintf(fp, "\n");
    }
    fprintf(fp, "}\n");

    if (out_json != NULL) {
        fclose(fp);
    }

    if (check_sla && !sla_ok) {
        return 3;
    }
    return 0;
}
