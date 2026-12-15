#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BELADY_FNV1A64_OFFSET_BASIS 0xcbf29ce484222325ULL
#define BELADY_FNV1A64_PRIME        0x00000100000001b3ULL

/* Canonical SplitMix64 avalanche mixer (bit-exact with Python belady_ml) */
static inline uint64_t belady_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* Streaming FNV-1a 64-bit checksum */
static inline uint64_t belady_fnv1a64_init(void) {
    return BELADY_FNV1A64_OFFSET_BASIS;
}

static inline uint64_t belady_fnv1a64_update(uint64_t hash, const void* data, size_t len) {
    const uint8_t* bytes = (const uint8_t*)data;
    for (size_t i = 0; i < len; ++i) {
        hash ^= (uint64_t)bytes[i];
        hash *= BELADY_FNV1A64_PRIME;
    }
    return hash;
}

static inline uint64_t belady_fnv1a64(const void* data, size_t len) {
    return belady_fnv1a64_update(belady_fnv1a64_init(), data, len);
}

#ifdef __cplusplus
}
#endif
