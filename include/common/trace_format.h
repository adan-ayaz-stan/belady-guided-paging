#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BTRACE_MAGIC              0x43525442u /* ASCII "BTRC" in little-endian */
#define BTRACE_VERSION            1u
#define BTRACE_DEFAULT_PAGE_SHIFT 12u         /* 4096-byte virtual pages */
#define BTRACE_DEFAULT_PAGE_SIZE  4096u
#define BTRACE_MIN_PAGE_SIZE      256u
#define BTRACE_MAX_PAGE_SIZE      65536u

#define BTRACE_FLAG_INTERLEAVED   ((uint16_t)(1u << 0))
#define BTRACE_FLAG_CAPTURED      ((uint16_t)(1u << 1))

typedef enum {
    WORKLOAD_UNKNOWN         = 0,
    WORKLOAD_SCAN_POLLUTED   = 1, /* Zipfian hot set + sequential array scans */
    WORKLOAD_STRIDED_MATRIX  = 2, /* Periodic multi-pass matrix & loop strides */
    WORKLOAD_MULTIPROC_MIXED = 3, /* Concurrent multi-PID mixed streams */
    WORKLOAD_UNIFORM_RANDOM  = 4, /* Neutral control: uniform random pages */
    WORKLOAD_LINUX_CAPTURED  = 5  /* Real Linux capture (valgrind lackey / perf) */
} WorkloadType;

typedef enum {
    MEM_OP_READ  = 0,
    MEM_OP_WRITE = 1,
    MEM_OP_FETCH = 2
} MemOpType;

typedef enum {
    REGION_HINT_UNKNOWN  = 0,
    REGION_HINT_HOT_HEAP = 1,
    REGION_HINT_SCAN     = 2,
    REGION_HINT_MATRIX   = 3,
    REGION_HINT_STACK    = 4
} RegionHint;

typedef struct __attribute__((packed)) {
    uint32_t magic;           /* MUST equal BTRACE_MAGIC (0x43525442) */
    uint16_t version;         /* MUST equal BTRACE_VERSION (1) */
    uint16_t flags;           /* Bit 0: interleaved multi-PID; Bit 1: real capture */
    uint32_t page_size;       /* Virtual page size in bytes (power of 2 in [256, 65536]) */
    uint32_t workload_type;   /* WorkloadType enum value */
    uint64_t record_count;    /* Exact number of TraceRecord entries following header */
    uint64_t prng_seed;       /* Seed used to generate trace (0 for captured traces) */
    uint32_t num_processes;   /* Distinct active PIDs in trace (>= 1) */
    uint32_t reserved_u32;    /* MUST be 0 */
    uint64_t payload_fnv1a64; /* FNV-1a 64-bit checksum of payload bytes (0 if unchecked) */
    uint8_t  reserved[16];    /* Zero-padded to exact 64 bytes */
} TraceHeader;

typedef struct __attribute__((packed)) {
    uint64_t vaddr;       /* Full virtual byte address; VPN = vaddr >> page_shift */
    uint64_t pc;          /* Program Counter / synthetic access-site identifier */
    uint64_t seq_id;      /* Monotonic 0-based logical sequence number */
    uint32_t pid;         /* Process / stream identifier */
    uint8_t  op;          /* MemOpType (0=READ, 1=WRITE, 2=FETCH) */
    uint8_t  region_hint; /* Diagnostic only; MUST NOT be used by AI predictor */
    uint16_t reserved;    /* MUST be 0 */
} TraceRecord;

#ifdef __cplusplus
static_assert(sizeof(TraceHeader) == 64, "TraceHeader must be exactly 64 bytes");
static_assert(sizeof(TraceRecord) == 32, "TraceRecord must be exactly 32 bytes");
#else
_Static_assert(sizeof(TraceHeader) == 64, "TraceHeader must be exactly 64 bytes");
_Static_assert(sizeof(TraceRecord) == 32, "TraceRecord must be exactly 32 bytes");
#endif

static inline bool btrace_is_valid_page_size(uint32_t page_size) {
    return page_size >= BTRACE_MIN_PAGE_SIZE &&
           page_size <= BTRACE_MAX_PAGE_SIZE &&
           ((page_size & (page_size - 1u)) == 0u);
}

static inline uint32_t btrace_page_shift(uint32_t page_size) {
    return (uint32_t)__builtin_ctz(page_size);
}

static inline const char* btrace_workload_name(uint32_t workload_type) {
    switch (workload_type) {
        case WORKLOAD_SCAN_POLLUTED:   return "scan_polluted";
        case WORKLOAD_STRIDED_MATRIX:  return "strided_matrix";
        case WORKLOAD_MULTIPROC_MIXED: return "multiproc_mixed";
        case WORKLOAD_UNIFORM_RANDOM:  return "uniform_random";
        case WORKLOAD_LINUX_CAPTURED:  return "linux_captured";
        default:                       return "unknown";
    }
}

static inline WorkloadType btrace_parse_workload(const char* name) {
    if (name == NULL) return WORKLOAD_UNKNOWN;
    if (strcmp(name, "scan_polluted") == 0)   return WORKLOAD_SCAN_POLLUTED;
    if (strcmp(name, "strided_matrix") == 0)  return WORKLOAD_STRIDED_MATRIX;
    if (strcmp(name, "multiproc_mixed") == 0) return WORKLOAD_MULTIPROC_MIXED;
    if (strcmp(name, "uniform_random") == 0)  return WORKLOAD_UNIFORM_RANDOM;
    if (strcmp(name, "linux_captured") == 0)  return WORKLOAD_LINUX_CAPTURED;
    return WORKLOAD_UNKNOWN;
}

static inline char btrace_op_char(uint8_t op) {
    switch (op) {
        case MEM_OP_READ:  return 'R';
        case MEM_OP_WRITE: return 'W';
        case MEM_OP_FETCH: return 'I';
        default:           return '?';
    }
}

#ifdef __cplusplus
}
#endif
