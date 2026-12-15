/*
 * Reference real-Linux micro-workload probe (SPEC-001 § 6.2, SPEC-007 § 4.1).
 * Performs skewed hot working-set table lookups interleaved with sequential bulk array scans.
 *
 * Usage:
 *   1. Native Valgrind Lackey capture (on Ubuntu VMware with valgrind installed):
 *        valgrind --tool=lackey --trace-mem=yes ./build/belady-real-probe 2> raw_lackey.txt
 *   2. Self-instrumented Lackey trace capture (genuine compiled x86_64 heap virtual addresses
 *      and real .text function addresses, works anywhere including WSL2/CI):
 *        ./build/belady-real-probe --emit-lackey raw_lackey.txt
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HOT_PAGES   128u
#define SCAN_PAGES  1024u
#define PAGE_BYTES  4096u
#define NUM_ROUNDS  24u
#define HOT_PER_RND 6144u
#define SCAN_BURST  512u

static uint64_t xorshift64(uint64_t* state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

/* Distinct non-inlined access sites so real compiled .text addresses distinguish hot vs scan paths */
__attribute__((noinline))
static uint64_t hot_load_site(const volatile uint64_t* ptr, FILE* log_fp) {
    const uint64_t val = *ptr;
    if (log_fp) {
        const uintptr_t pc = (uintptr_t)&hot_load_site;
        const uintptr_t va = (uintptr_t)ptr;
        fprintf(log_fp, "I  %012llx,4\n L %012llx,8\n",
                (unsigned long long)pc, (unsigned long long)va);
    }
    return val;
}

__attribute__((noinline))
static void hot_store_site(volatile uint64_t* ptr, uint64_t val, FILE* log_fp) {
    *ptr = val;
    if (log_fp) {
        const uintptr_t pc = (uintptr_t)&hot_store_site;
        const uintptr_t va = (uintptr_t)ptr;
        fprintf(log_fp, "I  %012llx,4\n S %012llx,8\n",
                (unsigned long long)pc, (unsigned long long)va);
    }
}

__attribute__((noinline))
static uint64_t scan_load_site(const volatile uint64_t* ptr, FILE* log_fp) {
    const uint64_t val = *ptr;
    if (log_fp) {
        const uintptr_t pc = (uintptr_t)&scan_load_site;
        const uintptr_t va = (uintptr_t)ptr;
        fprintf(log_fp, "I  %012llx,4\n L %012llx,8\n",
                (unsigned long long)pc, (unsigned long long)va);
    }
    return val;
}

static uint64_t hot_lookup(volatile uint64_t* hot_buf, uint64_t* rng, FILE* log_fp) {
    /* Quadratic skew favoring lower hot pages (approximates Zipfian locality) */
    uint64_t u = xorshift64(rng) & 1023u;
    uint64_t page = (u * u * HOT_PAGES) >> 20;
    if (page >= HOT_PAGES) page = HOT_PAGES - 1u;
    size_t idx = (size_t)(page * (PAGE_BYTES / sizeof(uint64_t)) + (xorshift64(rng) & 63u));
    uint64_t val = hot_load_site(&hot_buf[idx], log_fp);
    if ((u & 3u) == 0u) {
        hot_store_site(&hot_buf[idx], val + 1u, log_fp);
    }
    return val;
}

static uint64_t scan_pass(const volatile uint64_t* scan_buf,
                          size_t start_page,
                          size_t count_pages,
                          FILE* log_fp) {
    uint64_t acc = 0;
    for (size_t p = 0; p < count_pages; ++p) {
        size_t page = (start_page + p) % SCAN_PAGES;
        size_t idx = page * (PAGE_BYTES / sizeof(uint64_t));
        acc += scan_load_site(&scan_buf[idx], log_fp);
    }
    return acc;
}

int main(int argc, char** argv) {
    const char* emit_path = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--emit-lackey") == 0 && i + 1 < argc) {
            emit_path = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: %s [--emit-lackey <raw_lackey.txt>]\n", argv[0]);
            return 0;
        }
    }

    FILE* log_fp = NULL;
    if (emit_path != NULL) {
        log_fp = fopen(emit_path, "w");
        if (!log_fp) {
            fprintf(stderr, "Error: cannot open '%s' for writing\n", emit_path);
            return 2;
        }
        fprintf(log_fp, "==real-probe== Self-instrumented Lackey-format trace (genuine x86_64 heap & .text addresses)\n");
    }

    const size_t hot_elems = (size_t)HOT_PAGES * (PAGE_BYTES / sizeof(uint64_t));
    const size_t scan_elems = (size_t)SCAN_PAGES * (PAGE_BYTES / sizeof(uint64_t));

    uint64_t* hot_buf = (uint64_t*)calloc(hot_elems, sizeof(uint64_t));
    uint64_t* scan_buf = (uint64_t*)calloc(scan_elems, sizeof(uint64_t));
    if (!hot_buf || !scan_buf) {
        free(hot_buf);
        free(scan_buf);
        if (log_fp) fclose(log_fp);
        return 1;
    }

    for (size_t i = 0; i < scan_elems; i += (PAGE_BYTES / sizeof(uint64_t))) {
        scan_buf[i] = (uint64_t)i;
    }

    uint64_t rng = 0x123456789abcdef0ULL;
    uint64_t checksum = 0;
    size_t scan_cursor = 0;

    for (unsigned round = 0; round < NUM_ROUNDS; ++round) {
        for (unsigned i = 0; i < HOT_PER_RND; ++i) {
            checksum += hot_lookup(hot_buf, &rng, log_fp);
        }
        checksum += scan_pass(scan_buf, scan_cursor, SCAN_BURST, log_fp);
        scan_cursor = (scan_cursor + SCAN_BURST) % SCAN_PAGES;
    }

    if (log_fp) {
        fclose(log_fp);
    }
    printf("real_workload_probe checksum=%llu\n", (unsigned long long)checksum);
    free(hot_buf);
    free(scan_buf);
    return 0;
}
