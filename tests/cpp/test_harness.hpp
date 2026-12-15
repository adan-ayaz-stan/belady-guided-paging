#pragma once

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace belady_test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

inline int& failure_count() {
    static int failures = 0;
    return failures;
}

struct TestRegistrar {
    TestRegistrar(const char* suite, const char* name, std::function<void()> fn) {
        registry().push_back({std::string(suite) + "." + name, std::move(fn)});
    }
};

struct AssertionAbort : std::exception {};

inline int run_all_tests() {
    int passed = 0;
    int failed = 0;
    std::printf("[==========] Running %zu test(s).\n", registry().size());
    for (const auto& tc : registry()) {
        const int before = failure_count();
        std::printf("[ RUN      ] %s\n", tc.name.c_str());
        try {
            tc.fn();
        } catch (const AssertionAbort&) {
            /* Fatal assertion already logged */
        } catch (const std::exception& e) {
            ++failure_count();
            std::fprintf(stderr, "  Unhandled exception: %s\n", e.what());
        }
        if (failure_count() == before) {
            ++passed;
            std::printf("[       OK ] %s\n", tc.name.c_str());
        } else {
            ++failed;
            std::printf("[  FAILED  ] %s\n", tc.name.c_str());
        }
    }
    std::printf("[==========] %zu test(s) ran: %d passed, %d failed.\n",
                registry().size(), passed, failed);
    return (failed == 0) ? 0 : 1;
}

} // namespace belady_test

#define TEST(suite, name)                                                                          \
    static void suite##_##name##_impl();                                                           \
    static ::belady_test::TestRegistrar suite##_##name##_reg(#suite, #name, suite##_##name##_impl);\
    static void suite##_##name##_impl()

#define EXPECT_TRUE(cond)                                                                          \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++::belady_test::failure_count();                                                      \
            std::fprintf(stderr, "  %s:%d: EXPECT_TRUE(%s) failed\n", __FILE__, __LINE__, #cond);  \
        }                                                                                          \
    } while (0)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))

#define ASSERT_TRUE(cond)                                                                          \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++::belady_test::failure_count();                                                      \
            std::fprintf(stderr, "  %s:%d: ASSERT_TRUE(%s) failed\n", __FILE__, __LINE__, #cond);  \
            throw ::belady_test::AssertionAbort();                                                 \
        }                                                                                          \
    } while (0)

#define EXPECT_EQ(a, b)                                                                            \
    do {                                                                                           \
        const auto _va = (a);                                                                      \
        const auto _vb = (b);                                                                      \
        if (!(_va == _vb)) {                                                                       \
            ++::belady_test::failure_count();                                                      \
            std::ostringstream _oss;                                                               \
            _oss << "  " << __FILE__ << ":" << __LINE__ << ": EXPECT_EQ(" << #a << ", " << #b      \
                 << ") failed: actual=" << _va << " vs expected=" << _vb << "\n";                  \
            std::fprintf(stderr, "%s", _oss.str().c_str());                                        \
        }                                                                                          \
    } while (0)

#define EXPECT_NE(a, b)                                                                            \
    do {                                                                                           \
        const auto _va = (a);                                                                      \
        const auto _vb = (b);                                                                      \
        if (_va == _vb) {                                                                          \
            ++::belady_test::failure_count();                                                      \
            std::ostringstream _oss;                                                               \
            _oss << "  " << __FILE__ << ":" << __LINE__ << ": EXPECT_NE(" << #a << ", " << #b      \
                 << ") failed: both=" << _va << "\n";                                              \
            std::fprintf(stderr, "%s", _oss.str().c_str());                                        \
        }                                                                                          \
    } while (0)

#define ASSERT_EQ(a, b)                                                                            \
    do {                                                                                           \
        const auto _va = (a);                                                                      \
        const auto _vb = (b);                                                                      \
        if (!(_va == _vb)) {                                                                       \
            ++::belady_test::failure_count();                                                      \
            std::ostringstream _oss;                                                               \
            _oss << "  " << __FILE__ << ":" << __LINE__ << ": ASSERT_EQ(" << #a << ", " << #b      \
                 << ") failed: actual=" << _va << " vs expected=" << _vb << "\n";                  \
            std::fprintf(stderr, "%s", _oss.str().c_str());                                        \
            throw ::belady_test::AssertionAbort();                                                 \
        }                                                                                          \
    } while (0)

#define EXPECT_GT(a, b) EXPECT_TRUE((a) > (b))
#define EXPECT_GE(a, b) EXPECT_TRUE((a) >= (b))
#define EXPECT_LT(a, b) EXPECT_TRUE((a) < (b))
#define EXPECT_LE(a, b) EXPECT_TRUE((a) <= (b))
