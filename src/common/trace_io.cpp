#include "common/trace_io.hpp"

#include <cerrno>
#include <cinttypes>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/hash_utils.h"

namespace belady {

namespace {
constexpr size_t kWriteBufferRecords = 4096;
} // namespace

TraceWriter::~TraceWriter() {
    if (fp_ != nullptr) {
        std::string ignored;
        if (!finalized_) {
            (void)finalize(ignored);
        }
        if (fp_ != nullptr) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
    }
}

bool TraceWriter::open(const std::string& path,
                       WorkloadType workload,
                       uint64_t seed,
                       uint32_t page_size,
                       uint32_t num_processes,
                       uint16_t flags,
                       bool compute_checksum,
                       std::string& err_msg) {
    if (!btrace_is_valid_page_size(page_size)) {
        err_msg = "Invalid page_size: must be power of two in [256, 65536]";
        return false;
    }
    if (num_processes == 0) {
        err_msg = "Invalid num_processes: must be >= 1";
        return false;
    }

    fp_ = std::fopen(path.c_str(), "wb");
    if (fp_ == nullptr) {
        err_msg = "Failed to open '" + path + "' for writing: " + std::strerror(errno);
        return false;
    }

    std::memset(&header_, 0, sizeof(header_));
    header_.magic = BTRACE_MAGIC;
    header_.version = BTRACE_VERSION;
    header_.flags = flags;
    header_.page_size = page_size;
    header_.workload_type = static_cast<uint32_t>(workload);
    header_.record_count = 0;
    header_.prng_seed = seed;
    header_.num_processes = num_processes;
    header_.reserved_u32 = 0;
    header_.payload_fnv1a64 = 0;

    compute_checksum_ = compute_checksum;
    finalized_ = false;
    fnv_state_ = belady_fnv1a64_init();
    buffer_.clear();
    buffer_.reserve(kWriteBufferRecords);

    /* Write placeholder 64-byte header */
    if (std::fwrite(&header_, sizeof(header_), 1, fp_) != 1) {
        err_msg = "Failed to write placeholder header: " + std::string(std::strerror(errno));
        std::fclose(fp_);
        fp_ = nullptr;
        return false;
    }
    return true;
}

bool TraceWriter::append(const TraceRecord& rec, std::string& err_msg) {
    buffer_.push_back(rec);
    if (buffer_.size() >= kWriteBufferRecords) {
        return flush_buffer(err_msg);
    }
    return true;
}

bool TraceWriter::append_batch(const TraceRecord* recs, size_t count, std::string& err_msg) {
    if (count == 0) return true;
    if (recs == nullptr) {
        err_msg = "Null record buffer passed to append_batch";
        return false;
    }
    if (!flush_buffer(err_msg)) {
        return false;
    }
    if (compute_checksum_) {
        fnv_state_ = belady_fnv1a64_update(fnv_state_, recs, count * sizeof(TraceRecord));
    }
    if (std::fwrite(recs, sizeof(TraceRecord), count, fp_) != count) {
        err_msg = "Failed to write record batch: " + std::string(std::strerror(errno));
        return false;
    }
    header_.record_count += static_cast<uint64_t>(count);
    return true;
}

bool TraceWriter::flush_buffer(std::string& err_msg) {
    if (buffer_.empty()) {
        return true;
    }
    const size_t n = buffer_.size();
    if (compute_checksum_) {
        fnv_state_ = belady_fnv1a64_update(fnv_state_, buffer_.data(), n * sizeof(TraceRecord));
    }
    if (std::fwrite(buffer_.data(), sizeof(TraceRecord), n, fp_) != n) {
        err_msg = "Failed to write buffered records: " + std::string(std::strerror(errno));
        return false;
    }
    header_.record_count += static_cast<uint64_t>(n);
    buffer_.clear();
    return true;
}

bool TraceWriter::finalize(std::string& err_msg) {
    if (fp_ == nullptr || finalized_) {
        return true;
    }
    if (!flush_buffer(err_msg)) {
        return false;
    }
    header_.payload_fnv1a64 = compute_checksum_ ? fnv_state_ : 0ULL;

    if (std::fseek(fp_, 0, SEEK_SET) != 0) {
        err_msg = "Failed to seek to header offset: " + std::string(std::strerror(errno));
        return false;
    }
    if (std::fwrite(&header_, sizeof(header_), 1, fp_) != 1) {
        err_msg = "Failed to write final header: " + std::string(std::strerror(errno));
        return false;
    }
    if (std::fflush(fp_) != 0) {
        err_msg = "Failed to flush trace file: " + std::string(std::strerror(errno));
        return false;
    }
    if (std::fclose(fp_) != 0) {
        fp_ = nullptr;
        err_msg = "Failed to close trace file: " + std::string(std::strerror(errno));
        return false;
    }
    fp_ = nullptr;
    finalized_ = true;
    return true;
}

MappedTrace::~MappedTrace() {
    close();
}

MappedTrace::MappedTrace(MappedTrace&& other) noexcept
    : mapped_(other.mapped_),
      mapped_bytes_(other.mapped_bytes_),
      header_(other.header_),
      records_(other.records_) {
    other.mapped_ = nullptr;
    other.mapped_bytes_ = 0;
    other.records_ = nullptr;
}

MappedTrace& MappedTrace::operator=(MappedTrace&& other) noexcept {
    if (this != &other) {
        close();
        mapped_ = other.mapped_;
        mapped_bytes_ = other.mapped_bytes_;
        header_ = other.header_;
        records_ = other.records_;
        other.mapped_ = nullptr;
        other.mapped_bytes_ = 0;
        other.records_ = nullptr;
    }
    return *this;
}

void MappedTrace::close() noexcept {
    if (mapped_ != nullptr) {
        ::munmap(mapped_, mapped_bytes_);
        mapped_ = nullptr;
        mapped_bytes_ = 0;
        records_ = nullptr;
    }
}

bool MappedTrace::open(const std::string& path, bool verify_checksum, std::string& err_msg) {
    close();

    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err_msg = "Failed to open '" + path + "': " + std::strerror(errno);
        return false;
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        err_msg = "Failed to stat '" + path + "': " + std::strerror(errno);
        ::close(fd);
        return false;
    }

    if (st.st_size < static_cast<off_t>(sizeof(TraceHeader))) {
        err_msg = "Invalid .btrace file '" + path + "': size < 64 bytes";
        ::close(fd);
        return false;
    }

    const size_t file_size = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) {
        err_msg = "mmap failed for '" + path + "': " + std::strerror(errno);
        return false;
    }

    TraceHeader hdr {};
    std::memcpy(&hdr, ptr, sizeof(TraceHeader));

    if (hdr.magic != BTRACE_MAGIC) {
        ::munmap(ptr, file_size);
        err_msg = "Invalid .btrace magic in '" + path + "'";
        return false;
    }
    if (hdr.version != BTRACE_VERSION) {
        ::munmap(ptr, file_size);
        err_msg = "Unsupported .btrace version in '" + path + "'";
        return false;
    }
    if (!btrace_is_valid_page_size(hdr.page_size)) {
        ::munmap(ptr, file_size);
        err_msg = "Invalid page_size in '" + path + "': must be power of two in [256, 65536]";
        return false;
    }
    if (hdr.num_processes == 0) {
        ::munmap(ptr, file_size);
        err_msg = "Invalid num_processes (0) in '" + path + "'";
        return false;
    }

    const size_t payload_bytes = file_size - sizeof(TraceHeader);
    if (hdr.record_count > (SIZE_MAX / sizeof(TraceRecord)) ||
        payload_bytes != static_cast<size_t>(hdr.record_count) * sizeof(TraceRecord)) {
        ::munmap(ptr, file_size);
        err_msg = "File size mismatch in '" + path + "': payload bytes != record_count * 32";
        return false;
    }

    const auto* payload_ptr = static_cast<const uint8_t*>(ptr) + sizeof(TraceHeader);
    if (verify_checksum && hdr.payload_fnv1a64 != 0ULL) {
        const uint64_t actual = belady_fnv1a64(payload_ptr, payload_bytes);
        if (actual != hdr.payload_fnv1a64) {
            ::munmap(ptr, file_size);
            err_msg = "FNV-1a payload checksum mismatch in '" + path + "'";
            return false;
        }
    }

    mapped_ = ptr;
    mapped_bytes_ = file_size;
    header_ = hdr;
    records_ = (hdr.record_count > 0)
                   ? reinterpret_cast<const TraceRecord*>(payload_ptr)
                   : nullptr;
    return true;
}

bool export_trace_csv(const std::string& btrace_path,
                      const std::string& csv_path,
                      size_t limit,
                      std::string& err_msg) {
    MappedTrace trace;
    if (!trace.open(btrace_path, true, err_msg)) {
        return false;
    }

    std::FILE* fp = std::fopen(csv_path.c_str(), "w");
    if (fp == nullptr) {
        err_msg = "Failed to open CSV '" + csv_path + "': " + std::strerror(errno);
        return false;
    }

    std::fprintf(fp, "seq_id,pid,op,vaddr_hex,vpn,pc_hex\n");
    const uint32_t shift = trace.page_shift();
    const size_t n = (limit < trace.size()) ? limit : trace.size();
    const TraceRecord* recs = trace.records();

    for (size_t i = 0; i < n; ++i) {
        TraceRecord r {};
        std::memcpy(&r, &recs[i], sizeof(TraceRecord));
        const uint64_t vpn = r.vaddr >> shift;
        std::fprintf(fp,
                     "%" PRIu64 ",%" PRIu32 ",%c,0x%016" PRIx64 ",%" PRIu64 ",0x%016" PRIx64 "\n",
                     r.seq_id,
                     r.pid,
                     btrace_op_char(r.op),
                     r.vaddr,
                     vpn,
                     r.pc);
    }

    if (std::fclose(fp) != 0) {
        err_msg = "Failed to close CSV '" + csv_path + "': " + std::strerror(errno);
        return false;
    }
    return true;
}

} // namespace belady
