#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace belady {

/* Deterministic SplitMix64 (used to seed xoshiro256** identically across compilers/hosts) */
class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) noexcept : state_(seed) {}

    uint64_t next() noexcept {
        uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

private:
    uint64_t state_;
};

/* Deterministic xoshiro256** PRNG with Lemire unbiased bounded sampling (SPEC-001 § 3) */
class Xoshiro256StarStar {
public:
    explicit Xoshiro256StarStar(uint64_t seed) noexcept {
        SplitMix64 sm(seed);
        s_[0] = sm.next();
        s_[1] = sm.next();
        s_[2] = sm.next();
        s_[3] = sm.next();
    }

    uint64_t next_u64() noexcept {
        const uint64_t result = rotl(s_[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s_[1] << 17;

        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];

        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    /* Lemire's nearly-divisionless unbiased range reduction in [0, bound) */
    uint64_t next_bounded(uint64_t bound) noexcept {
        if (bound <= 1ULL) {
            return 0ULL;
        }
        __extension__ using u128 = unsigned __int128;
        uint64_t x = next_u64();
        u128 m = static_cast<u128>(x) * static_cast<u128>(bound);
        uint64_t l = static_cast<uint64_t>(m);
        if (l < bound) {
            const uint64_t t = (0ULL - bound) % bound;
            while (l < t) {
                x = next_u64();
                m = static_cast<u128>(x) * static_cast<u128>(bound);
                l = static_cast<uint64_t>(m);
            }
        }
        return static_cast<uint64_t>(m >> 64);
    }

    /* Uniform IEEE-754 double in [0.0, 1.0) with 53 bits of precision */
    double next_double() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    bool next_bernoulli(double prob) noexcept {
        return next_double() < prob;
    }

private:
    static inline uint64_t rotl(const uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t s_[4];
};

/* Exact discrete Zipfian sampler over [0, num_items) via precomputed normalized CDF */
class ZipfSampler {
public:
    ZipfSampler(uint64_t num_items, double alpha) {
        if (num_items == 0) {
            throw std::invalid_argument("ZipfSampler requires num_items >= 1");
        }
        cdf_.resize(static_cast<size_t>(num_items));
        double sum = 0.0;
        for (uint64_t k = 1; k <= num_items; ++k) {
            sum += 1.0 / std::pow(static_cast<double>(k), alpha);
            cdf_[static_cast<size_t>(k - 1)] = sum;
        }
        const double inv_sum = 1.0 / sum;
        for (double& v : cdf_) {
            v *= inv_sum;
        }
        cdf_.back() = 1.0;
    }

    uint64_t sample(Xoshiro256StarStar& rng) const noexcept {
        const double u = rng.next_double();
        auto it = std::lower_bound(cdf_.begin(), cdf_.end(), u);
        if (it == cdf_.end()) {
            return static_cast<uint64_t>(cdf_.size() - 1);
        }
        return static_cast<uint64_t>(it - cdf_.begin());
    }

    uint64_t size() const noexcept {
        return static_cast<uint64_t>(cdf_.size());
    }

private:
    std::vector<double> cdf_;
};

} // namespace belady
