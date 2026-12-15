#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

#include "common/trace_format.h"
#include "common/trace_io.hpp"
#include "common/workloads.hpp"

namespace {

void print_usage(const char* prog) {
    std::fprintf(
        stdout,
        "Usage: %s [OPTIONS]\n\n"
        "Required:\n"
        "  --workload <name>      One of: scan_polluted | strided_matrix | multiproc_mixed | uniform_random\n"
        "  --output <path>        Output .btrace file path (or directory when --split-by-pid is set)\n\n"
        "Common Options:\n"
        "  --accesses <N>         Number of records to generate (default: 500000)\n"
        "  --seed <uint64>        64-bit deterministic seed (default: 3001)\n"
        "  --page-size <bytes>    Page size power-of-2 in [256, 65536] (default: 4096)\n"
        "  --pc-offset <hex>      Optional offset added to synthetic PCs (default: 0x0)\n"
        "  --vaddr-offset <hex>   Optional offset added to virtual bases (default: 0x0)\n"
        "  --split-by-pid         For multiproc_mixed, write pid_0.btrace..pid_3.btrace + interleaved.btrace\n"
        "  --export-csv <path>    Additionally export first --csv-limit records as CSV\n"
        "  --csv-limit <N>        Max CSV rows (default: 1000)\n"
        "  --no-checksum          Skip FNV-1a payload checksum (not recommended)\n"
        "  --help                 Print usage and exit 0\n",
        prog);
}

bool parse_u64(const char* s, int base, uint64_t& out) {
    if (s == nullptr || *s == '\0') return false;
    if (s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(s, &end, base);
    if (errno != 0 || end == s || *end != '\0') return false;
    out = static_cast<uint64_t>(val);
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    belady::WorkloadConfig cfg;
    bool has_workload = false;
    std::string output_path;
    std::string csv_path;
    size_t csv_limit = 1000;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--workload") {
            const char* val = require_value("--workload");
            cfg.workload = btrace_parse_workload(val);
            if (cfg.workload == WORKLOAD_UNKNOWN || cfg.workload == WORKLOAD_LINUX_CAPTURED) {
                std::fprintf(stderr, "Error: invalid synthetic workload '%s'\n", val);
                return 1;
            }
            has_workload = true;
        } else if (arg == "--output") {
            output_path = require_value("--output");
        } else if (arg == "--accesses") {
            uint64_t v = 0;
            if (!parse_u64(require_value("--accesses"), 10, v)) {
                std::fprintf(stderr, "Error: invalid --accesses value\n");
                return 1;
            }
            cfg.num_accesses = v;
        } else if (arg == "--seed") {
            uint64_t v = 0;
            if (!parse_u64(require_value("--seed"), 0, v)) {
                std::fprintf(stderr, "Error: invalid --seed value\n");
                return 1;
            }
            cfg.seed = v;
        } else if (arg == "--page-size") {
            uint64_t v = 0;
            if (!parse_u64(require_value("--page-size"), 10, v) ||
                v > UINT32_MAX ||
                !btrace_is_valid_page_size(static_cast<uint32_t>(v))) {
                std::fprintf(stderr, "Error: --page-size must be power of two in [256, 65536]\n");
                return 1;
            }
            cfg.page_size = static_cast<uint32_t>(v);
        } else if (arg == "--pc-offset") {
            uint64_t v = 0;
            if (!parse_u64(require_value("--pc-offset"), 0, v)) {
                std::fprintf(stderr, "Error: invalid --pc-offset value\n");
                return 1;
            }
            cfg.pc_offset = v;
        } else if (arg == "--vaddr-offset") {
            uint64_t v = 0;
            if (!parse_u64(require_value("--vaddr-offset"), 0, v)) {
                std::fprintf(stderr, "Error: invalid --vaddr-offset value\n");
                return 1;
            }
            cfg.vaddr_offset = v;
        } else if (arg == "--split-by-pid") {
            cfg.split_by_pid = true;
        } else if (arg == "--export-csv") {
            csv_path = require_value("--export-csv");
        } else if (arg == "--csv-limit") {
            uint64_t v = 0;
            if (!parse_u64(require_value("--csv-limit"), 10, v)) {
                std::fprintf(stderr, "Error: invalid --csv-limit value\n");
                return 1;
            }
            csv_limit = static_cast<size_t>(v);
        } else if (arg == "--no-checksum") {
            cfg.compute_checksum = false;
        } else {
            std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
            return 1;
        }
    }

    if (!has_workload || output_path.empty()) {
        std::fprintf(stderr, "Error: --workload and --output are required. Use --help for usage.\n");
        return 1;
    }

    if (cfg.split_by_pid && cfg.workload != WORKLOAD_MULTIPROC_MIXED) {
        std::fprintf(stderr, "Error: --split-by-pid is only supported with --workload multiproc_mixed\n");
        return 1;
    }

    belady::GenerationSummary summary;
    std::string err_msg;
    if (!belady::generate_workload_trace(cfg, output_path, summary, err_msg)) {
        std::fprintf(stderr, "Error: %s\n", err_msg.c_str());
        return 2;
    }

    if (!csv_path.empty()) {
        const std::string csv_src = cfg.split_by_pid
                                        ? (std::filesystem::path(output_path) / "interleaved.btrace").string()
                                        : output_path;
        if (!belady::export_trace_csv(csv_src, csv_path, csv_limit, err_msg)) {
            std::fprintf(stderr, "Error exporting CSV: %s\n", err_msg.c_str());
            return 2;
        }
    }

    std::fprintf(
        stdout,
        "{\"output_path\":\"%s\",\"workload\":\"%s\",\"seed\":%" PRIu64
        ",\"record_count\":%" PRIu64 ",\"unique_pages\":%" PRIu64
        ",\"num_processes\":%" PRIu32 ",\"payload_fnv1a64\":\"0x%016" PRIx64 "\"}\n",
        json_escape(summary.output_path).c_str(),
        btrace_workload_name(static_cast<uint32_t>(summary.workload)),
        summary.seed,
        summary.record_count,
        summary.unique_pages,
        summary.num_processes,
        summary.payload_fnv1a64);
    return 0;
}
