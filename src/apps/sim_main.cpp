#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "common/trace_format.h"
#include "common/trace_io.hpp"
#include "vm/policy.hpp"
#include "vm/simulator.hpp"

namespace {

void print_usage(const char* prog) {
    std::fprintf(
        stdout,
        "Usage: %s [OPTIONS]\n\n"
        "Required:\n"
        "  --trace <path>           Input .btrace file\n"
        "  --policy <name>          One of: fifo | lru | clock | belady | ai_linear | ai_tree | all\n"
        "  --frames <F>             Number of physical RAM frames (integer >= 1)\n\n"
        "Optional:\n"
        "  --alloc-mode <mode>      global (default) | local_equal\n"
        "  --output-json <path>     Write structured JSON result (default: stdout)\n"
        "  --output-csv <path>      Append summary row(s) to CSV file\n"
        "  --measure-latency        Enable per-prediction CLOCK_MONOTONIC_RAW latency telemetry\n"
        "  --warmup <N>             Warmup accesses excluded from steady-state stats (default: 0)\n"
        "  --dump-oracle <path>     Dump Belady hit vector & next-use table binary (belady/all)\n"
        "  --quiet                  Suppress human-readable comparison table on stderr\n"
        "  --help                   Print usage and exit 0\n",
        prog);
}

bool parse_u64(const char* s, uint64_t& out) {
    if (s == nullptr || *s == '\0' || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\' || c == '"') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

std::optional<double> compute_gap_closed(uint64_t lru_faults,
                                         uint64_t oracle_faults,
                                         uint64_t pol_faults) {
    if (lru_faults <= oracle_faults) {
        return std::nullopt;
    }
    const double num = static_cast<double>(static_cast<int64_t>(lru_faults) -
                                           static_cast<int64_t>(pol_faults));
    const double den = static_cast<double>(lru_faults - oracle_faults);
    return 100.0 * (num / den);
}

std::string format_json(const std::string& trace_path,
                        const TraceHeader& hdr,
                        uint32_t num_frames,
                        belady::AllocMode alloc_mode,
                        const std::vector<belady::SimulationResult>& results) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);

    const uint64_t unique_pages = results.empty() ? 0ULL : results[0].unique_pages;
    const uint64_t total_acc = results.empty() ? 0ULL : results[0].total_accesses;

    oss << "{\n";
    oss << "  \"schema_version\": \"1.0\",\n";
    oss << "  \"trace_path\": \"" << json_escape(trace_path) << "\",\n";
    oss << "  \"workload_type\": \"" << btrace_workload_name(hdr.workload_type) << "\",\n";
    oss << "  \"seed\": " << hdr.prng_seed << ",\n";
    oss << "  \"page_size\": " << hdr.page_size << ",\n";
    oss << "  \"num_processes\": " << hdr.num_processes << ",\n";
    oss << "  \"num_frames\": " << num_frames << ",\n";
    oss << "  \"alloc_mode\": \"" << belady::alloc_mode_name(alloc_mode) << "\",\n";
    oss << "  \"total_accesses\": " << total_acc << ",\n";
    oss << "  \"unique_pages\": " << unique_pages << ",\n";
    oss << "  \"results\": [\n";

    const belady::SimulationResult* lru_res = nullptr;
    const belady::SimulationResult* belady_res = nullptr;
    const belady::SimulationResult* ai_lin_res = nullptr;
    const belady::SimulationResult* ai_tree_res = nullptr;

    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        if (r.policy_name == "lru") lru_res = &r;
        if (r.policy_name == "belady") belady_res = &r;
        if (r.policy_name == "ai_linear") ai_lin_res = &r;
        if (r.policy_name == "ai_tree") ai_tree_res = &r;

        oss << "    {\n";
        oss << "      \"policy\": \"" << r.policy_name << "\",\n";
        oss << "      \"page_faults\": " << r.page_faults << ",\n";
        oss << "      \"compulsory_faults\": " << r.compulsory_faults << ",\n";
        oss << "      \"capacity_faults\": " << r.capacity_faults << ",\n";
        oss << "      \"page_hits\": " << r.page_hits << ",\n";
        oss << "      \"hit_rate_pct\": " << std::setprecision(4) << r.hit_rate_pct << ",\n";
        oss << "      \"fault_rate_pct\": " << std::setprecision(4) << r.fault_rate_pct << ",\n";
        oss << "      \"evictions\": " << r.evictions << ",\n";
        oss << "      \"dirty_writebacks\": " << r.dirty_writebacks << ",\n";
        oss << "      \"sim_wall_time_ms\": " << std::setprecision(3) << r.sim_wall_time_ms << ",\n";
        oss << "      \"throughput_accesses_per_sec\": " << std::setprecision(1)
            << r.throughput_accesses_per_sec;

        if (!r.per_pid_stats.empty()) {
            oss << ",\n      \"per_pid_stats\": [";
            for (size_t p = 0; p < r.per_pid_stats.size(); ++p) {
                const auto& ps = r.per_pid_stats[p];
                if (p > 0) oss << ",";
                oss << "{\"pid\":" << ps.pid
                    << ",\"accesses\":" << ps.accesses
                    << ",\"page_faults\":" << ps.page_faults
                    << ",\"page_hits\":" << ps.page_hits << "}";
            }
            oss << "]";
        }

        if (r.ai_telemetry.has_ai_telemetry) {
            oss << ",\n      \"ai_telemetry\": {\n";
            oss << "        \"predictions_total\": " << r.ai_telemetry.predictions_total << ",\n";
            oss << "        \"predicted_friendly\": " << r.ai_telemetry.predicted_friendly << ",\n";
            oss << "        \"predicted_averse\": " << r.ai_telemetry.predicted_averse << ",\n";
            oss << "        \"inference_latency_p50_us\": " << std::setprecision(4)
                << r.ai_telemetry.inference_latency_p50_us << ",\n";
            oss << "        \"inference_latency_p95_us\": " << std::setprecision(4)
                << r.ai_telemetry.inference_latency_p95_us << ",\n";
            oss << "        \"inference_latency_p99_us\": " << std::setprecision(4)
                << r.ai_telemetry.inference_latency_p99_us << ",\n";
            oss << "        \"inference_latency_mean_us\": " << std::setprecision(4)
                << r.ai_telemetry.inference_latency_mean_us << "\n";
            oss << "      }\n";
        } else {
            oss << "\n";
        }
        oss << "    }" << ((i + 1 < results.size()) ? "," : "") << "\n";
    }
    oss << "  ]";

    if (lru_res != nullptr && belady_res != nullptr) {
        oss << ",\n  \"derived_comparisons\": {\n";
        oss << "    \"lru_faults\": " << lru_res->page_faults << ",\n";
        oss << "    \"oracle_faults\": " << belady_res->page_faults << ",\n";

        auto emit_gap = [&](const char* key,
                            const belady::SimulationResult* pr,
                            bool comma) {
            oss << "    \"" << key << "\": ";
            if (pr == nullptr) {
                oss << "null";
            } else {
                const auto g = compute_gap_closed(
                    lru_res->page_faults, belady_res->page_faults, pr->page_faults);
                if (g.has_value()) {
                    oss << std::setprecision(3) << *g;
                } else {
                    oss << "null";
                }
            }
            oss << (comma ? ",\n" : "\n");
        };

        emit_gap("ai_linear_gap_closed_pct", ai_lin_res, true);
        emit_gap("ai_tree_gap_closed_pct", ai_tree_res, false);
        oss << "  }\n";
    } else {
        oss << "\n";
    }
    oss << "}\n";
    return oss.str();
}

void print_table_stderr(const TraceHeader& hdr,
                        uint32_t frames,
                        belady::AllocMode alloc_mode,
                        const std::vector<belady::SimulationResult>& results) {
    uint64_t lru_f = 0;
    uint64_t min_f = 0;
    bool has_lru = false;
    bool has_min = false;
    for (const auto& r : results) {
        if (r.policy_name == "lru") { lru_f = r.page_faults; has_lru = true; }
        if (r.policy_name == "belady") { min_f = r.page_faults; has_min = true; }
    }

    std::fprintf(stderr,
                 "\nBelady VM Simulator | workload=%s | seed=%" PRIu64
                 " | frames=%" PRIu32 " | alloc=%s | accesses=%" PRIu64 "\n",
                 btrace_workload_name(hdr.workload_type),
                 hdr.prng_seed,
                 frames,
                 belady::alloc_mode_name(alloc_mode),
                 hdr.record_count);
    std::fprintf(stderr,
                 "%-10s %10s %10s %9s %11s %10s %12s\n",
                 "Policy", "Faults", "Capacity", "HitRate%", "GapClosed%", "Writebacks", "M_acc/sec");
    std::fprintf(stderr,
                 "------------------------------------------------------------------------------\n");
    for (const auto& r : results) {
        char gap_buf[16] = "N/A";
        if (has_lru && has_min) {
            auto g = compute_gap_closed(lru_f, min_f, r.page_faults);
            if (g.has_value()) {
                std::snprintf(gap_buf, sizeof(gap_buf), "%+.2f%%", *g);
            }
        }
        std::fprintf(stderr,
                     "%-10s %10" PRIu64 " %10" PRIu64 " %8.3f%% %11s %10" PRIu64 " %12.2f\n",
                     r.policy_name.c_str(),
                     r.page_faults,
                     r.capacity_faults,
                     r.hit_rate_pct,
                     gap_buf,
                     r.dirty_writebacks,
                     r.throughput_accesses_per_sec / 1e6);
    }
    std::fprintf(stderr, "\n");
}

bool append_csv(const std::string& csv_path,
                const TraceHeader& hdr,
                uint32_t frames,
                belady::AllocMode alloc_mode,
                const std::vector<belady::SimulationResult>& results,
                std::string& err_msg) {
    const bool needs_header = !std::filesystem::exists(csv_path) ||
                              std::filesystem::file_size(csv_path) == 0;
    std::ofstream ofs(csv_path, std::ios::app);
    if (!ofs) {
        err_msg = "Failed to open CSV output '" + csv_path + "'";
        return false;
    }
    if (needs_header) {
        ofs << "workload,seed,frames,alloc_mode,policy,total_accesses,page_faults,"
               "compulsory_faults,capacity_faults,hit_rate_pct,evictions,dirty_writebacks,"
               "wall_ms,throughput_acc_per_sec\n";
    }
    ofs << std::fixed << std::setprecision(4);
    for (const auto& r : results) {
        ofs << btrace_workload_name(hdr.workload_type) << ','
            << hdr.prng_seed << ','
            << frames << ','
            << belady::alloc_mode_name(alloc_mode) << ','
            << r.policy_name << ','
            << r.total_accesses << ','
            << r.page_faults << ','
            << r.compulsory_faults << ','
            << r.capacity_faults << ','
            << r.hit_rate_pct << ','
            << r.evictions << ','
            << r.dirty_writebacks << ','
            << r.sim_wall_time_ms << ','
            << r.throughput_accesses_per_sec << '\n';
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string trace_path;
    std::string policy_arg;
    uint32_t num_frames = 0;
    belady::AllocMode alloc_mode = belady::AllocMode::GLOBAL;
    std::string output_json_path;
    std::string output_csv_path;
    std::string dump_oracle_path;
    uint64_t warmup = 0;
    bool measure_latency = false;
    bool quiet = false;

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
        } else if (arg == "--trace") {
            trace_path = require_value("--trace");
        } else if (arg == "--policy") {
            policy_arg = require_value("--policy");
        } else if (arg == "--frames") {
            uint64_t v = 0;
            if (!parse_u64(require_value("--frames"), v) || v == 0 || v > UINT32_MAX) {
                std::fprintf(stderr, "Error: --frames must be an integer >= 1\n");
                return 1;
            }
            num_frames = static_cast<uint32_t>(v);
        } else if (arg == "--alloc-mode") {
            const std::string m = require_value("--alloc-mode");
            if (!belady::parse_alloc_mode(m, alloc_mode)) {
                std::fprintf(stderr, "Error: invalid --alloc-mode '%s'\n", m.c_str());
                return 1;
            }
        } else if (arg == "--output-json") {
            output_json_path = require_value("--output-json");
        } else if (arg == "--output-csv") {
            output_csv_path = require_value("--output-csv");
        } else if (arg == "--dump-oracle") {
            dump_oracle_path = require_value("--dump-oracle");
        } else if (arg == "--warmup") {
            if (!parse_u64(require_value("--warmup"), warmup)) {
                std::fprintf(stderr, "Error: invalid --warmup value\n");
                return 1;
            }
        } else if (arg == "--measure-latency") {
            measure_latency = true;
        } else if (arg == "--quiet") {
            quiet = true;
        } else {
            std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
            return 1;
        }
    }

    if (trace_path.empty() || policy_arg.empty() || num_frames == 0) {
        std::fprintf(stderr,
                     "Error: --trace, --policy, and --frames are required. Use --help for usage.\n");
        return 1;
    }

    std::vector<belady::PolicyKind> policies;
    if (policy_arg == "all") {
        policies = {
            belady::PolicyKind::FIFO,
            belady::PolicyKind::CLOCK,
            belady::PolicyKind::LRU,
            belady::PolicyKind::AI_LINEAR,
            belady::PolicyKind::AI_TREE,
            belady::PolicyKind::BELADY
        };
    } else {
        belady::PolicyKind pk;
        if (!belady::parse_policy_kind(policy_arg, pk)) {
            std::fprintf(stderr, "Error: unknown --policy '%s'\n", policy_arg.c_str());
            return 1;
        }
        policies.push_back(pk);
    }

    belady::MappedTrace trace;
    std::string err_msg;
    if (!trace.open(trace_path, true, err_msg)) {
        std::fprintf(stderr, "Error loading trace: %s\n", err_msg.c_str());
        return 2;
    }

    if (alloc_mode == belady::AllocMode::LOCAL_EQUAL && num_frames < trace.header().num_processes) {
        std::fprintf(stderr,
                     "Error: local_equal allocation requires --frames (%" PRIu32
                     ") >= num_processes (%" PRIu32 ")\n",
                     num_frames,
                     trace.header().num_processes);
        return 1;
    }

    std::vector<belady::SimulationResult> results;
    results.reserve(policies.size());

    try {
        belady::VMSimulator sim;
        for (belady::PolicyKind pk : policies) {
            belady::SimConfig cfg;
            cfg.policy = pk;
            cfg.num_frames = num_frames;
            cfg.alloc_mode = alloc_mode;
            cfg.page_size = trace.header().page_size;
            cfg.num_processes = trace.header().num_processes;
            cfg.warmup_accesses = warmup;
            cfg.measure_latency = measure_latency;
            cfg.record_hits = (!dump_oracle_path.empty() && pk == belady::PolicyKind::BELADY);

            belady::SimulationResult res = sim.run_trace(cfg, trace.records(), trace.size());
            if (cfg.record_hits) {
                if (!belady::VMSimulator::dump_oracle_binary(dump_oracle_path, res, err_msg)) {
                    std::fprintf(stderr, "Error dumping oracle: %s\n", err_msg.c_str());
                    return 2;
                }
            }
            results.push_back(std::move(res));
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Simulation error: %s\n", e.what());
        return 1;
    }

    if (!quiet) {
        print_table_stderr(trace.header(), num_frames, alloc_mode, results);
    }

    const std::string json_str =
        format_json(trace_path, trace.header(), num_frames, alloc_mode, results);
    if (output_json_path.empty()) {
        std::fputs(json_str.c_str(), stdout);
    } else {
        const std::filesystem::path p(output_json_path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        std::ofstream ofs(output_json_path);
        if (!ofs) {
            std::fprintf(stderr, "Error writing JSON output '%s'\n", output_json_path.c_str());
            return 2;
        }
        ofs << json_str;
    }

    if (!output_csv_path.empty()) {
        if (!append_csv(output_csv_path, trace.header(), num_frames, alloc_mode, results, err_msg)) {
            std::fprintf(stderr, "Error: %s\n", err_msg.c_str());
            return 2;
        }
    }

    return 0;
}
