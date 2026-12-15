#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "ipc/concurrent_runner.hpp"

namespace {

void print_usage(const char* prog) {
    std::fprintf(
        stdout,
        "Usage: %s [OPTIONS]\n\n"
        "Required:\n"
        "  --trace-dir <dir>        Directory containing pid_0.btrace .. pid_{P-1}.btrace\n"
        "                           (or pass --stream <path.btrace> multiple times)\n"
        "  --policy <name>          Online policy: fifo | lru | clock | ai_linear | ai_tree\n"
        "  --frames <F>             Physical RAM frames (>= 1)\n\n"
        "Optional:\n"
        "  --mode <mode>            threads (default, pthreads) | processes (fork + POSIX SHM)\n"
        "  --batch-size <B>         Records per producer push batch (default: 32, range [1, 512])\n"
        "  --alloc-mode <mode>      global (default) | local_equal\n"
        "  --record-realized <path> Save exact realized interleaved stream as canonical .btrace\n"
        "  --output-json <path>     Write structured JSON including VM + IPC telemetry\n"
        "  --measure-latency        Enable per-prediction latency telemetry for AI policies\n"
        "  --quiet                  Suppress human-readable summary on stderr\n"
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

std::string format_concurrent_json(const belady::ConcurrentConfig& cfg,
                                   const belady::ConcurrentRunResult& res) {
    const auto& r = res.vm_result;
    const auto& ipc = res.ipc;
    std::ostringstream oss;
    oss << std::fixed;
    oss << "{\n";
    oss << "  \"schema_version\": \"1.0\",\n";
    oss << "  \"workload_type\": \"multiproc_mixed\",\n";
    oss << "  \"seed\": " << res.seed << ",\n";
    oss << "  \"page_size\": " << res.page_size << ",\n";
    oss << "  \"num_frames\": " << r.num_frames << ",\n";
    oss << "  \"alloc_mode\": \"" << belady::alloc_mode_name(r.alloc_mode) << "\",\n";
    if (!cfg.record_realized_path.empty()) {
        oss << "  \"realized_trace_path\": \"" << json_escape(cfg.record_realized_path) << "\",\n";
    }
    oss << "  \"result\": {\n";
    oss << "    \"policy\": \"" << r.policy_name << "\",\n";
    oss << "    \"total_accesses\": " << r.total_accesses << ",\n";
    oss << "    \"unique_pages\": " << r.unique_pages << ",\n";
    oss << "    \"page_faults\": " << r.page_faults << ",\n";
    oss << "    \"compulsory_faults\": " << r.compulsory_faults << ",\n";
    oss << "    \"capacity_faults\": " << r.capacity_faults << ",\n";
    oss << "    \"page_hits\": " << r.page_hits << ",\n";
    oss << "    \"hit_rate_pct\": " << std::setprecision(4) << r.hit_rate_pct << ",\n";
    oss << "    \"fault_rate_pct\": " << std::setprecision(4) << r.fault_rate_pct << ",\n";
    oss << "    \"evictions\": " << r.evictions << ",\n";
    oss << "    \"dirty_writebacks\": " << r.dirty_writebacks << ",\n";
    oss << "    \"per_pid_stats\": [";
    for (size_t i = 0; i < r.per_pid_stats.size(); ++i) {
        const auto& ps = r.per_pid_stats[i];
        if (i > 0) oss << ",";
        oss << "{\"pid\":" << ps.pid
            << ",\"accesses\":" << ps.accesses
            << ",\"page_faults\":" << ps.page_faults
            << ",\"page_hits\":" << ps.page_hits << "}";
    }
    oss << "]\n";
    oss << "  },\n";
    oss << "  \"ipc_telemetry\": {\n";
    oss << "    \"mode\": \"" << ipc.mode << "\",\n";
    oss << "    \"num_producers\": " << ipc.num_producers << ",\n";
    oss << "    \"batch_size\": " << ipc.batch_size << ",\n";
    oss << "    \"shm_capacity_records\": " << ipc.shm_capacity_records << ",\n";
    oss << "    \"total_enqueued\": " << ipc.total_enqueued << ",\n";
    oss << "    \"total_dequeued\": " << ipc.total_dequeued << ",\n";
    oss << "    \"producer_wait_events\": " << ipc.producer_wait_events << ",\n";
    oss << "    \"consumer_wait_events\": " << ipc.consumer_wait_events << ",\n";
    oss << "    \"end_to_end_wall_ms\": " << std::setprecision(3) << ipc.end_to_end_wall_ms << ",\n";
    oss << "    \"interrupted\": " << (ipc.interrupted ? "true" : "false") << "\n";
    oss << "  }\n";
    oss << "}\n";
    return oss.str();
}

} // namespace

int main(int argc, char** argv) {
    belady::ConcurrentConfig cfg;
    std::string trace_dir;
    std::string policy_arg;
    std::string output_json_path;
    bool has_frames = false;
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
        } else if (arg == "--trace-dir") {
            trace_dir = require_value("--trace-dir");
        } else if (arg == "--stream") {
            cfg.stream_paths.emplace_back(require_value("--stream"));
        } else if (arg == "--policy") {
            policy_arg = require_value("--policy");
        } else if (arg == "--frames") {
            uint64_t v = 0;
            if (!parse_u64(require_value("--frames"), v) || v == 0 || v > UINT32_MAX) {
                std::fprintf(stderr, "Error: --frames must be >= 1\n");
                return 1;
            }
            cfg.num_frames = static_cast<uint32_t>(v);
            has_frames = true;
        } else if (arg == "--mode") {
            const std::string m = require_value("--mode");
            if (!belady::parse_concurrency_mode(m, cfg.mode)) {
                std::fprintf(stderr, "Error: invalid --mode '%s' (use threads|processes)\n", m.c_str());
                return 1;
            }
        } else if (arg == "--batch-size") {
            uint64_t v = 0;
            if (!parse_u64(require_value("--batch-size"), v) || v < 1 || v > 512) {
                std::fprintf(stderr, "Error: --batch-size must be in [1, 512]\n");
                return 1;
            }
            cfg.batch_size = static_cast<uint32_t>(v);
        } else if (arg == "--alloc-mode") {
            const std::string m = require_value("--alloc-mode");
            if (!belady::parse_alloc_mode(m, cfg.alloc_mode)) {
                std::fprintf(stderr, "Error: invalid --alloc-mode '%s'\n", m.c_str());
                return 1;
            }
        } else if (arg == "--record-realized") {
            cfg.record_realized_path = require_value("--record-realized");
        } else if (arg == "--output-json") {
            output_json_path = require_value("--output-json");
        } else if (arg == "--measure-latency") {
            cfg.measure_latency = true;
        } else if (arg == "--quiet") {
            quiet = true;
        } else {
            std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
            return 1;
        }
    }

    if ((trace_dir.empty() && cfg.stream_paths.empty()) || policy_arg.empty() || !has_frames) {
        std::fprintf(stderr,
                     "Error: --trace-dir (or --stream), --policy, and --frames are required.\n");
        return 1;
    }

    if (!belady::parse_policy_kind(policy_arg, cfg.policy)) {
        std::fprintf(stderr, "Error: unknown --policy '%s'\n", policy_arg.c_str());
        return 1;
    }
    if (cfg.policy == belady::PolicyKind::BELADY) {
        std::fprintf(stderr,
                     "Error: belady requires offline replay. Run belady-concurrent with "
                     "--record-realized <file.btrace> and then replay via belady-sim --policy all.\n");
        return 1;
    }

    std::string err_msg;
    if (!trace_dir.empty()) {
        std::vector<std::string> discovered;
        if (!belady::discover_pid_streams(trace_dir, discovered, err_msg)) {
            std::fprintf(stderr, "Error: %s\n", err_msg.c_str());
            return 2;
        }
        cfg.stream_paths.insert(cfg.stream_paths.end(), discovered.begin(), discovered.end());
    }

    belady::ConcurrentRunResult result;
    if (!belady::run_concurrent_simulation(cfg, result, err_msg)) {
        std::fprintf(stderr, "Concurrent run error: %s\n", err_msg.c_str());
        return 2;
    }

    if (!quiet) {
        const auto& r = result.vm_result;
        const auto& ipc = result.ipc;
        std::fprintf(
            stderr,
            "\nPOSIX SHM Concurrent Replay | mode=%s | producers=%" PRIu32
            " | batch=%" PRIu32 " | policy=%s | frames=%" PRIu32 " | alloc=%s\n"
            "  Accesses: %" PRIu64 " | Faults: %" PRIu64 " | HitRate: %.3f%% | Wall: %.2f ms\n"
            "  IPC SHM: enqueued=%" PRIu64 " dequeued=%" PRIu64
            " prod_waits=%" PRIu64 " cons_waits=%" PRIu64 "\n\n",
            ipc.mode.c_str(),
            ipc.num_producers,
            ipc.batch_size,
            r.policy_name.c_str(),
            r.num_frames,
            belady::alloc_mode_name(r.alloc_mode),
            r.total_accesses,
            r.page_faults,
            r.hit_rate_pct,
            ipc.end_to_end_wall_ms,
            ipc.total_enqueued,
            ipc.total_dequeued,
            ipc.producer_wait_events,
            ipc.consumer_wait_events);
    }

    const std::string json_str = format_concurrent_json(cfg, result);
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

    return 0;
}
