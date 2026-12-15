#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "common/trace_format.h"

namespace belady {

/* Streaming writer for canonical .btrace files with running FNV-1a 64-bit checksum */
class TraceWriter {
public:
    TraceWriter() = default;
    ~TraceWriter();

    TraceWriter(const TraceWriter&) = delete;
    TraceWriter& operator=(const TraceWriter&) = delete;

    bool open(const std::string& path,
              WorkloadType workload,
              uint64_t seed,
              uint32_t page_size,
              uint32_t num_processes,
              uint16_t flags,
              bool compute_checksum,
              std::string& err_msg);

    bool append(const TraceRecord& rec, std::string& err_msg);
    bool append_batch(const TraceRecord* recs, size_t count, std::string& err_msg);

    /* Flushes buffers, writes final header with record_count & checksum, and closes file */
    bool finalize(std::string& err_msg);

    uint64_t record_count() const noexcept { return header_.record_count; }
    uint64_t checksum() const noexcept { return compute_checksum_ ? fnv_state_ : 0ULL; }
    const TraceHeader& header() const noexcept { return header_; }

private:
    bool flush_buffer(std::string& err_msg);

    std::FILE* fp_ = nullptr;
    TraceHeader header_{};
    bool compute_checksum_ = true;
    bool finalized_ = false;
    uint64_t fnv_state_ = 0;
    std::vector<TraceRecord> buffer_;
};

/* Zero-copy read-only mmap reader for .btrace files with strict SPEC-001 § 2.3 validation */
class MappedTrace {
public:
    MappedTrace() = default;
    ~MappedTrace();

    MappedTrace(const MappedTrace&) = delete;
    MappedTrace& operator=(const MappedTrace&) = delete;
    MappedTrace(MappedTrace&& other) noexcept;
    MappedTrace& operator=(MappedTrace&& other) noexcept;

    bool open(const std::string& path, bool verify_checksum, std::string& err_msg);
    void close() noexcept;

    bool is_open() const noexcept { return mapped_ != nullptr; }
    const TraceHeader& header() const noexcept { return header_; }
    const TraceRecord* records() const noexcept { return records_; }
    size_t size() const noexcept { return static_cast<size_t>(header_.record_count); }
    uint32_t page_shift() const noexcept { return btrace_page_shift(header_.page_size); }

private:
    void* mapped_ = nullptr;
    size_t mapped_bytes_ = 0;
    TraceHeader header_{};
    const TraceRecord* records_ = nullptr;
};

/* Export first `limit` records of a trace to UTF-8 CSV (SPEC-001 § 2.4) */
bool export_trace_csv(const std::string& btrace_path,
                      const std::string& csv_path,
                      size_t limit,
                      std::string& err_msg);

} // namespace belady
