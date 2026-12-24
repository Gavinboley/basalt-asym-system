// basalt_cpp_probe.cpp - Real Basalt C++ engine-code drive probe & asymmetric dual-drive verifier/benchmark.
// Links directly against Basalt's platform (DirectFile, MultiDirectFile), core (sidecar, FileReads,
// PrefetchBudgetTracker), and ngram (PleReader) implementations.
#include "basalt/core/file_reads.hpp"
#include "basalt/core/prefetch_budget.hpp"
#include "basalt/core/sidecar.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/multi_direct_file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace basalt::core;
using namespace basalt::ngram;
using namespace basalt::platform;

namespace fs = std::filesystem;

constexpr uint64_t kAlign = 4096;
constexpr uint64_t kSlabBytes = 4ull << 20;  // 4 MiB (1024 * 4096, aligned)
constexpr uint32_t kPleRowBytes = 160;
constexpr size_t kPleRowsPerTicket = 16;

std::atomic<bool> g_interrupted{false};
void on_sig(int) { g_interrupted.store(true, std::memory_order_release); }

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline void fill_deterministic(uint8_t* dst, size_t len, uint64_t byte_offset, uint64_t seed) {
    size_t pos = 0;
    while (pos < len) {
        const uint64_t word_idx = (byte_offset + pos) >> 3;
        const uint64_t w = splitmix64(seed ^ word_idx);
        const size_t shift = (byte_offset + pos) & 7;
        const size_t take = std::min(len - pos, 8 - shift);
        std::memcpy(dst + pos, reinterpret_cast<const uint8_t*>(&w) + shift, take);
        pos += take;
    }
}

inline uint64_t fnv1a_update(uint64_t h, const uint8_t* p, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t fnv1a_bytes(const uint8_t* p, size_t len) {
    return fnv1a_update(14695981039346656037ull, p, len);
}

struct CiStats {
    double mean = 0.0;
    double ci_lo = 0.0;
    double ci_hi = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
};

double percentile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 0.0;
    if (s.size() == 1) return s[0];
    const double idx = std::clamp(q, 0.0, 1.0) * static_cast<double>(s.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1, s.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return s[lo] * (1.0 - frac) + s[hi] * frac;
}

CiStats summarize_samples(const std::vector<double>& samples, uint64_t rng_seed = 0xB5A17ull) {
    CiStats out{};
    if (samples.empty()) return out;
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    out.mean = sum / static_cast<double>(samples.size());
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    out.p50 = percentile_sorted(sorted, 0.50);
    out.p95 = percentile_sorted(sorted, 0.95);
    out.p99 = percentile_sorted(sorted, 0.99);

    constexpr int kBoot = 1000;
    std::vector<double> means;
    means.reserve(kBoot);
    uint64_t st = rng_seed;
    const size_t n = samples.size();
    for (int b = 0; b < kBoot; ++b) {
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            st = splitmix64(st);
            acc += samples[st % n];
        }
        means.push_back(acc / static_cast<double>(n));
    }
    std::sort(means.begin(), means.end());
    out.ci_lo = percentile_sorted(means, 0.025);
    out.ci_hi = percentile_sorted(means, 0.975);
    return out;
}

struct TempFilesGuard {
    std::vector<fs::path> paths;
    ~TempFilesGuard() { cleanup(); }
    void add(const fs::path& p) { paths.push_back(p); }
    void cleanup() {
        for (const auto& p : paths) {
            std::error_code ec;
            fs::remove(p, ec);
        }
        paths.clear();
    }
};

bool write_deterministic_file(const fs::path& path, uint64_t total_bytes, uint64_t seed, std::string& err) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "cannot create " + path.string();
        return false;
    }
    constexpr size_t kChunk = 4ull << 20;
    std::vector<uint8_t> buf(kChunk);
    uint64_t off = 0;
    while (off < total_bytes) {
        if (g_interrupted.load(std::memory_order_acquire)) {
            err = "interrupted";
            return false;
        }
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, total_bytes - off));
        fill_deterministic(buf.data(), n, off, seed);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
        if (!out) {
            err = "write failed for " + path.string();
            return false;
        }
        off += n;
    }
    out.flush();
    return out.good();
}

bool write_ple_sidecar(const fs::path& path, uint64_t n_rows, uint32_t row_bytes, uint64_t seed, uint64_t src_off,
                       std::string& err) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "cannot create " + path.string();
        return false;
    }
    const uint64_t data_bytes = n_rows * static_cast<uint64_t>(row_bytes);
    PleSidecarHeader hdr{};
    std::memcpy(hdr.magic, kPleSidecarMagic, sizeof hdr.magic);
    hdr.version = kSidecarVersion;
    hdr.reserved = 0;
    hdr.row_bytes = row_bytes;
    hdr.n_rows = n_rows;
    hdr.data_offset = kAlign;
    hdr.data_bytes = data_bytes;

    std::vector<uint8_t> page(kAlign, 0);
    std::memcpy(page.data(), &hdr, sizeof hdr);
    out.write(reinterpret_cast<const char*>(page.data()), static_cast<std::streamsize>(page.size()));

    constexpr size_t kChunk = 4ull << 20;
    std::vector<uint8_t> buf(kChunk);
    uint64_t off = 0;
    while (off < data_bytes) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, data_bytes - off));
        fill_deterministic(buf.data(), n, src_off + off, seed);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
        if (!out) {
            err = "write failed for " + path.string();
            return false;
        }
        off += n;
    }
    // Pad tail to 4096 boundary for clean O_DIRECT reads of last page.
    const uint64_t rem = data_bytes % kAlign;
    if (rem != 0) {
        std::vector<uint8_t> pad(static_cast<size_t>(kAlign - rem), 0);
        out.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
    }
    out.flush();
    return out.good();
}

bool write_expert_sidecar(const fs::path& path, uint64_t section_offset, uint64_t section_bytes,
                          const std::vector<std::pair<uint64_t, uint64_t>>& rel_extents, uint64_t seed,
                          std::string& err) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "cannot create " + path.string();
        return false;
    }
    const uint64_t table_bytes = static_cast<uint64_t>(rel_extents.size()) * sizeof(ExpertSidecarExtent);
    const uint64_t header_end = sizeof(ExpertSidecarHeader) + table_bytes;
    const uint64_t data_offset = ((header_end + kAlign - 1) / kAlign) * kAlign;

    ExpertSidecarHeader hdr{};
    std::memcpy(hdr.magic, kExpertSidecarMagic, sizeof hdr.magic);
    hdr.version = kSidecarVersion;
    hdr.n_extents = static_cast<uint32_t>(rel_extents.size());
    hdr.source_bytes = section_bytes;
    hdr.data_offset = data_offset;

    std::vector<ExpertSidecarExtent> exts;
    exts.reserve(rel_extents.size());
    uint64_t cur_local = data_offset;
    for (const auto& [rel_off, len] : rel_extents) {
        exts.push_back(ExpertSidecarExtent{rel_off, len, cur_local});
        cur_local += len;
    }

    std::vector<uint8_t> head_buf(static_cast<size_t>(data_offset), 0);
    std::memcpy(head_buf.data(), &hdr, sizeof hdr);
    if (!exts.empty()) {
        std::memcpy(head_buf.data() + sizeof(ExpertSidecarHeader), exts.data(), static_cast<size_t>(table_bytes));
    }
    out.write(reinterpret_cast<const char*>(head_buf.data()), static_cast<std::streamsize>(head_buf.size()));

    constexpr size_t kChunk = 4ull << 20;
    std::vector<uint8_t> buf(kChunk);
    for (const auto& e : exts) {
        uint64_t done = 0;
        while (done < e.length) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, e.length - done));
            fill_deterministic(buf.data(), n, section_offset + e.section_offset + done, seed);
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
            if (!out) {
                err = "write failed for " + path.string();
                return false;
            }
            done += n;
        }
    }
    out.flush();
    return out.good();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

struct SlabBenchResult {
    bool ok = false;
    bool unbuffered = false;
    size_t drive_count = 0;
    CiStats bw_gbps{};
    uint64_t total_bytes = 0;
    uint64_t checksum = 0;
    uint64_t checksum_errors = 0;
    double effective_bw_gbps = 0.0;
    std::vector<DriveStats> drives;
    std::string err;
};

SlabBenchResult run_file_reads_bench(const fs::path& primary, const std::vector<std::string>& spill_paths,
                                     uint64_t section_offset, uint64_t section_bytes, uint64_t n_slabs,
                                     size_t batch_slabs, int rounds, uint64_t seed) {
    SlabBenchResult res{};
    const int fd = open_fd_utf8(primary.string());
    if (fd < 0) {
        res.err = "open_fd_utf8 failed for " + primary.string();
        return res;
    }

    FileReads fr;
    std::string err;
    const bool opened = spill_paths.empty()
                            ? fr.open(primary.string(), fd, err, /*mapped_elsewhere=*/false)
                            : fr.open(primary.string(), fd, spill_paths, section_offset, section_bytes, nullptr, err,
                                      /*mapped_elsewhere=*/false);
    if (!opened) {
        close_fd(fd);
        res.err = err;
        return res;
    }

    res.unbuffered = fr.unbuffered();
    res.drive_count = fr.drive_count();

    const size_t buf_bytes = batch_slabs * static_cast<size_t>(kSlabBytes);
    uint8_t* raw_buf = static_cast<uint8_t*>(alloc_aligned(buf_bytes, kAlign));
    if (!raw_buf) {
        close_fd(fd);
        res.err = "alloc_aligned failed";
        return res;
    }

    std::vector<double> round_gbps;
    round_gbps.reserve(static_cast<size_t>(rounds));
    std::vector<uint8_t> expected_first_page(kAlign);
    uint64_t combined_hash = 14695981039346656037ull;

    // 1 warmup round + `rounds` timed rounds
    for (int r = -1; r < rounds; ++r) {
        std::vector<FileReads::Blob> blobs;
        blobs.reserve(batch_slabs);
        std::vector<uint64_t> slab_ids;
        slab_ids.reserve(batch_slabs);
        uint64_t st = 0x123456789abcdef0ull ^ static_cast<uint64_t>(r + 100);
        for (size_t i = 0; i < batch_slabs; ++i) {
            st = splitmix64(st);
            const uint64_t sid = st % n_slabs;
            slab_ids.push_back(sid);
            // Poison first and last 64 bytes before read
            std::memset(raw_buf + i * kSlabBytes, 0xA5, 64);
            std::memset(raw_buf + (i + 1) * kSlabBytes - 64, 0x5A, 64);
            blobs.push_back(FileReads::Blob{section_offset + sid * kSlabBytes, kSlabBytes, raw_buf + i * kSlabBytes,
                                            nullptr});
        }

        const double t0 = now_us();
        fr.start(blobs);
        if (!fr.wait(err)) {
            free_aligned(raw_buf);
            close_fd(fd);
            res.err = err;
            return res;
        }
        const double t1 = now_us();

        // Verify deterministic content on first and last page of every slab + hash
        for (size_t i = 0; i < batch_slabs; ++i) {
            const uint64_t file_off = section_offset + slab_ids[i] * kSlabBytes;
            const uint8_t* got = raw_buf + i * kSlabBytes;
            fill_deterministic(expected_first_page.data(), kAlign, file_off, seed);
            if (std::memcmp(got, expected_first_page.data(), kAlign) != 0) ++res.checksum_errors;
            fill_deterministic(expected_first_page.data(), kAlign, file_off + kSlabBytes - kAlign, seed);
            if (std::memcmp(got + kSlabBytes - kAlign, expected_first_page.data(), kAlign) != 0) ++res.checksum_errors;
            if (r >= 0) {
                combined_hash = fnv1a_update(combined_hash, got, 256);
                combined_hash = fnv1a_update(combined_hash, got + kSlabBytes - 256, 256);
            }
        }

        if (r >= 0) {
            const double dt_s = std::max(t1 - t0, 1.0) * 1e-6;
            const double bytes_d = static_cast<double>(batch_slabs) * static_cast<double>(kSlabBytes);
            round_gbps.push_back((bytes_d / dt_s) / 1e9);
            res.total_bytes += batch_slabs * kSlabBytes;
        }
    }

    res.bw_gbps = summarize_samples(round_gbps, 0x51ABull);
    res.checksum = combined_hash;
    res.effective_bw_gbps = fr.effective_bw_bps() / 1e9;
    res.drives = fr.drive_stats();
    res.ok = true;

    free_aligned(raw_buf);
    close_fd(fd);
    return res;
}

struct PleBenchResult {
    bool ok = false;
    CiStats ticket_ms{};
    double read_p50_us = 0.0;
    double read_p95_us = 0.0;
    double read_p99_us = 0.0;
    uint64_t checksum = 0;
    uint64_t checksum_errors = 0;
    uint64_t bg_slab_bytes = 0;
    double bg_bw_gbps = 0.0;
    std::string err;
};

PleBenchResult run_ple_bench(const fs::path& ple_file, uint64_t ple_data_offset, uint64_t n_rows,
                             bool mapped_elsewhere, uint64_t ple_src_off, uint64_t seed, int tickets,
                             const fs::path* contend_file, uint64_t contend_section_off, uint64_t contend_n_slabs) {
    PleBenchResult res{};
    PleReader ple;
    std::string err;
    if (!ple.open(ple_file.string(), ple_data_offset, n_rows, /*max_inflight=*/16, /*cache_rows=*/0, err,
                  kPleRowBytes, mapped_elsewhere)) {
        res.err = err;
        return res;
    }

    std::atomic<bool> stop_bg{false};
    std::atomic<uint64_t> bg_bytes{0};
    std::atomic<bool> bg_ready{false};
    double bg_t0 = 0.0, bg_t1 = 0.0;
    std::thread bg_thread;
    if (contend_file != nullptr) {
        bg_thread = std::thread([&] {
            const int bfd = open_fd_utf8(contend_file->string());
            if (bfd < 0) {
                bg_ready.store(true, std::memory_order_release);
                return;
            }
            FileReads bg_fr;
            std::string berr;
            if (!bg_fr.open(contend_file->string(), bfd, berr, /*mapped_elsewhere=*/false)) {
                close_fd(bfd);
                bg_ready.store(true, std::memory_order_release);
                return;
            }
            constexpr size_t kBgBatch = 8;
            uint8_t* bbuf = static_cast<uint8_t*>(alloc_aligned(kBgBatch * kSlabBytes, kAlign));
            if (!bbuf) {
                close_fd(bfd);
                bg_ready.store(true, std::memory_order_release);
                return;
            }
            bg_t0 = now_us();
            uint64_t st = 0xC0FFEE1234ull;
            bool signaled = false;
            while (!stop_bg.load(std::memory_order_acquire)) {
                std::vector<FileReads::Blob> blobs;
                blobs.reserve(kBgBatch);
                for (size_t i = 0; i < kBgBatch; ++i) {
                    st = splitmix64(st);
                    const uint64_t sid = st % contend_n_slabs;
                    blobs.push_back(FileReads::Blob{contend_section_off + sid * kSlabBytes, kSlabBytes,
                                                    bbuf + i * kSlabBytes, nullptr});
                }
                bg_fr.start(blobs);
                if (!signaled) {
                    bg_ready.store(true, std::memory_order_release);
                    signaled = true;
                }
                if (!bg_fr.wait(berr)) break;
                bg_bytes.fetch_add(kBgBatch * kSlabBytes, std::memory_order_relaxed);
            }
            bg_t1 = now_us();
            free_aligned(bbuf);
            close_fd(bfd);
        });
        while (!bg_ready.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    std::vector<uint8_t> out_rows(kPleRowsPerTicket * kPleRowBytes);
    std::vector<uint8_t> exp_row(kPleRowBytes);
    std::vector<double> ticket_ms;
    ticket_ms.reserve(static_cast<size_t>(tickets));
    uint64_t hash = 14695981039346656037ull;

    for (int t = -8; t < tickets; ++t) {
        if (t == 0) ple.reset_stats();
        uint32_t row_ids[kPleRowsPerTicket];
        uint64_t st = 0xFACEFEEDull ^ static_cast<uint64_t>(t + 1000);
        for (size_t i = 0; i < kPleRowsPerTicket; ++i) {
            st = splitmix64(st);
            row_ids[i] = static_cast<uint32_t>(st % n_rows);
        }
        std::memset(out_rows.data(), 0xCC, out_rows.size());
        const double t0 = now_us();
        auto tk = ple.issue(row_ids, kPleRowsPerTicket, out_rows.data());
        if (!ple.collect(tk, err)) {
            stop_bg.store(true, std::memory_order_release);
            if (bg_thread.joinable()) bg_thread.join();
            res.err = err;
            return res;
        }
        const double t1 = now_us();
        for (size_t i = 0; i < kPleRowsPerTicket; ++i) {
            fill_deterministic(exp_row.data(), kPleRowBytes,
                               ple_src_off + static_cast<uint64_t>(row_ids[i]) * kPleRowBytes, seed);
            if (std::memcmp(out_rows.data() + i * kPleRowBytes, exp_row.data(), kPleRowBytes) != 0) {
                ++res.checksum_errors;
            }
        }
        if (t >= 0) {
            ticket_ms.push_back((t1 - t0) * 1e-3);
            hash = fnv1a_update(hash, out_rows.data(), out_rows.size());
        }
    }

    const ReaderStats st_snap = ple.snapshot();
    stop_bg.store(true, std::memory_order_release);
    if (bg_thread.joinable()) bg_thread.join();

    res.ticket_ms = summarize_samples(ticket_ms, 0x91E1ull);
    res.read_p50_us = st_snap.percentile(0.50);
    res.read_p95_us = st_snap.percentile(0.95);
    res.read_p99_us = st_snap.percentile(0.99);
    res.checksum = hash;
    res.bg_slab_bytes = bg_bytes.load(std::memory_order_relaxed);
    if (contend_file != nullptr && bg_t1 > bg_t0) {
        res.bg_bw_gbps = (static_cast<double>(res.bg_slab_bytes) / ((bg_t1 - bg_t0) * 1e-6)) / 1e9;
    }
    res.ok = true;
    return res;
}

int run_probe_mode(const std::vector<std::string>& dirs, uint64_t size_mib, int rounds, bool as_json) {
    TempFilesGuard guard;
    const uint64_t total_bytes = std::max<uint64_t>(size_mib, 64) << 20;
    const uint64_t n_slabs = total_bytes / kSlabBytes;
    const uint64_t ple_bytes = std::min<uint64_t>(total_bytes, 64ull << 20);
    const uint64_t ple_rows = ple_bytes / kPleRowBytes;
    const uint64_t seed = 0xA571BEEFull;
    const uint64_t pid = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count() & 0xfffff);

    struct DriveProbe {
        std::string dir;
        bool unbuffered = false;
        CiStats bw_gbps{};
        double ple_p50_us = 0.0;
        double ple_p95_us = 0.0;
        double ple_p99_us = 0.0;
        CiStats ple_ticket_ms{};
        uint64_t errors = 0;
    };
    std::vector<DriveProbe> results;

    for (size_t i = 0; i < dirs.size(); ++i) {
        const fs::path base = fs::path(dirs[i]);
        const fs::path fpath = base / ("basalt_probe_" + std::to_string(pid) + "_" + std::to_string(i) + ".tmp");
        guard.add(fpath);
        std::string err;
        if (!write_deterministic_file(fpath, total_bytes, seed + i, err)) {
            std::cerr << "probe error on " << dirs[i] << ": " << err << "\n";
            return 1;
        }
        auto sres = run_file_reads_bench(fpath, {}, 0, total_bytes, n_slabs, /*batch_slabs=*/16, rounds, seed + i);
        if (!sres.ok) {
            std::cerr << "slab probe error on " << dirs[i] << ": " << sres.err << "\n";
            return 1;
        }
        auto pres = run_ple_bench(fpath, 0, ple_rows, /*mapped_elsewhere=*/false, 0, seed + i, /*tickets=*/64,
                                  nullptr, 0, 0);
        if (!pres.ok) {
            std::cerr << "ple probe error on " << dirs[i] << ": " << pres.err << "\n";
            return 1;
        }
        DriveProbe dp;
        dp.dir = dirs[i];
        dp.unbuffered = sres.unbuffered;
        dp.bw_gbps = sres.bw_gbps;
        dp.ple_p50_us = pres.read_p50_us;
        dp.ple_p95_us = pres.read_p95_us;
        dp.ple_p99_us = pres.read_p99_us;
        dp.ple_ticket_ms = pres.ticket_ms;
        dp.errors = sres.checksum_errors + pres.checksum_errors;
        results.push_back(dp);
        guard.cleanup();
    }

    if (as_json) {
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "{\n  \"tool\": \"basalt_cpp_probe\",\n  \"slab_bytes\": " << kSlabBytes
                  << ",\n  \"probe_mib\": " << size_mib << ",\n  \"rounds\": " << rounds << ",\n  \"drives\": [\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& d = results[i];
            std::cout << "    {\"dir\": \"" << json_escape(d.dir) << "\", \"unbuffered\": "
                      << (d.unbuffered ? "true" : "false") << ", \"bw_gbps\": " << d.bw_gbps.mean
                      << ", \"bw_ci95\": [" << d.bw_gbps.ci_lo << ", " << d.bw_gbps.ci_hi << "]"
                      << ", \"ple_p50_us\": " << d.ple_p50_us << ", \"ple_p95_us\": " << d.ple_p95_us
                      << ", \"ple_p99_us\": " << d.ple_p99_us << ", \"ple_ticket_ms\": " << d.ple_ticket_ms.mean
                      << ", \"ple_ticket_ci95\": [" << d.ple_ticket_ms.ci_lo << ", " << d.ple_ticket_ms.ci_hi << "]"
                      << ", \"checksum_errors\": " << d.errors << "}" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        std::cout << "  ]\n}\n";
    } else {
        std::cout << std::fixed << std::setprecision(3);
        for (const auto& d : results) {
            std::cout << d.dir << ": bw=" << d.bw_gbps.mean << " GB/s [95% CI " << d.bw_gbps.ci_lo << ", "
                      << d.bw_gbps.ci_hi << "] unbuffered=" << (d.unbuffered ? "yes" : "no")
                      << " ple_p50/p99=" << d.ple_p50_us << "/" << d.ple_p99_us << " us"
                      << " errors=" << d.errors << "\n";
        }
    }
    return 0;
}

int run_bench_suite(const fs::path& primary_dir, const fs::path& secondary_dir, uint64_t primary_mib,
                    uint64_t spill_mib, uint64_t ple_mib, int rounds, bool as_json) {
    TempFilesGuard guard;
    const uint64_t seed = 0x5EEDBA5A17ull;
    const uint64_t pid = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count() & 0xfffff);

    const uint64_t expert_bytes = std::max<uint64_t>(primary_mib, 64) << 20;
    const uint64_t ple_bytes = std::max<uint64_t>(ple_mib, 16) << 20;
    const uint64_t section_offset = 2ull << 20;  // 2 MiB aligned like .basalt
    const uint64_t ple_offset = section_offset + expert_bytes;
    const uint64_t primary_total = ple_offset + ple_bytes;

    const uint64_t n_slabs = expert_bytes / kSlabBytes;
    const uint64_t spill_slabs = std::min(n_slabs, std::max<uint64_t>(spill_mib << 20, kSlabBytes) / kSlabBytes);
    const uint64_t ple_rows = ple_bytes / kPleRowBytes;

    const fs::path primary_path = primary_dir / ("basalt_asym_primary_" + std::to_string(pid) + ".pack");
    const fs::path spill_path = secondary_dir / ("basalt_asym_spill_" + std::to_string(pid) + ".xs");
    const fs::path ple_path = secondary_dir / ("basalt_asym_ple_" + std::to_string(pid) + ".pl");
    guard.add(primary_path);
    guard.add(spill_path);
    guard.add(ple_path);

    std::string err;
    if (!write_deterministic_file(primary_path, primary_total, seed, err)) {
        std::cerr << "error creating primary: " << err << "\n";
        return 1;
    }

    // Build BASALTXS covering `spill_slabs` strided every 2nd slab (or contiguous prefix if > 50%).
    std::vector<std::pair<uint64_t, uint64_t>> rel_extents;
    if (spill_slabs * 2 <= n_slabs) {
        for (uint64_t i = 0; i < spill_slabs; ++i) {
            rel_extents.push_back({(i * 2) * kSlabBytes, kSlabBytes});
        }
    } else {
        rel_extents.push_back({0, spill_slabs * kSlabBytes});
    }
    if (!write_expert_sidecar(spill_path, section_offset, expert_bytes, rel_extents, seed, err)) {
        std::cerr << "error creating BASALTXS: " << err << "\n";
        return 1;
    }
    if (!write_ple_sidecar(ple_path, ple_rows, kPleRowBytes, seed, ple_offset, err)) {
        std::cerr << "error creating BASALTPL: " << err << "\n";
        return 1;
    }

    // Validate both sidecars through Basalt's actual core::resolve_*_sidecar functions!
    DriveSpec resolved_xs;
    if (!resolve_expert_sidecar(spill_path.string(), primary_total, section_offset, expert_bytes, nullptr,
                                resolved_xs, err)) {
        std::cerr << "resolve_expert_sidecar failed: " << err << "\n";
        return 1;
    }
    uint64_t resolved_ple_off = 0;
    if (!resolve_ple_sidecar(ple_path.string(), ple_rows, kPleRowBytes, nullptr, resolved_ple_off, err)) {
        std::cerr << "resolve_ple_sidecar failed: " << err << "\n";
        return 1;
    }

    // 1. Single-file FileReads
    auto r_single = run_file_reads_bench(primary_path, {}, section_offset, expert_bytes, n_slabs, 16, rounds, seed);
    if (!r_single.ok) {
        std::cerr << "single bench failed: " << r_single.err << "\n";
        return 1;
    }

    // 2. Dual-drive JSWQ FileReads with BASALTXS partial sidecar
    auto r_asym = run_file_reads_bench(primary_path, {spill_path.string()}, section_offset, expert_bytes, n_slabs, 16,
                                       rounds, seed);
    if (!r_asym.ok) {
        std::cerr << "asym bench failed: " << r_asym.err << "\n";
        return 1;
    }
    const bool slab_parity = (r_single.checksum == r_asym.checksum && r_single.checksum_errors == 0 &&
                              r_asym.checksum_errors == 0);

    // 3. PLE contended (on primary pack while slabs stream on primary pack)
    auto r_ple_cont = run_ple_bench(primary_path, ple_offset, ple_rows, /*mapped_elsewhere=*/true, ple_offset, seed,
                                    96, &primary_path, section_offset, n_slabs);
    if (!r_ple_cont.ok) {
        std::cerr << "ple contended failed: " << r_ple_cont.err << "\n";
        return 1;
    }

    // 4. PLE isolated (BASALTPL on secondary dir while slabs stream on primary pack)
    auto r_ple_iso = run_ple_bench(ple_path, resolved_ple_off, ple_rows, /*mapped_elsewhere=*/false, ple_offset, seed,
                                   96, &primary_path, section_offset, n_slabs);
    if (!r_ple_iso.ok) {
        std::cerr << "ple isolated failed: " << r_ple_iso.err << "\n";
        return 1;
    }
    const bool ple_parity = (r_ple_cont.checksum == r_ple_iso.checksum && r_ple_cont.checksum_errors == 0 &&
                             r_ple_iso.checksum_errors == 0);

    // 5. PrefetchBudgetTracker calibration using live effective_bw_bps()
    PrefetchBudgetTracker tracker;
    tracker.observe_compute_us(1500.0);
    const double live_bw_bps = r_asym.effective_bw_gbps * 1e9;
    tracker.observe_bw_bps(live_bw_bps);
    constexpr uint64_t kHy4SlabBytes = 3981312;
    const int k_budget = tracker.budget(live_bw_bps, kHy4SlabBytes, 10, 10);
    const double h_star =
        k_budget > 0 ? prefetch_breakeven_hit_rate(k_budget, 1500.0, live_bw_bps, kHy4SlabBytes) : 0.0;

    guard.cleanup();

    if (as_json) {
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "{\n"
                  << "  \"primary_dir\": \"" << json_escape(primary_dir.string()) << "\",\n"
                  << "  \"secondary_dir\": \"" << json_escape(secondary_dir.string()) << "\",\n"
                  << "  \"expert_mib\": " << primary_mib << ",\n"
                  << "  \"spill_mib\": " << spill_mib << ",\n"
                  << "  \"spill_coverage_pct\": " << (100.0 * static_cast<double>(spill_slabs) / n_slabs) << ",\n"
                  << "  \"ple_mib\": " << ple_mib << ",\n"
                  << "  \"rounds\": " << rounds << ",\n"
                  << "  \"file_reads_single\": {\"unbuffered\": " << (r_single.unbuffered ? "true" : "false")
                  << ", \"mean_gbps\": " << r_single.bw_gbps.mean << ", \"ci95\": [" << r_single.bw_gbps.ci_lo << ", "
                  << r_single.bw_gbps.ci_hi << "], \"checksum_errors\": " << r_single.checksum_errors << "},\n"
                  << "  \"file_reads_asym_xs\": {\"unbuffered\": " << (r_asym.unbuffered ? "true" : "false")
                  << ", \"drive_count\": " << r_asym.drive_count << ", \"mean_gbps\": " << r_asym.bw_gbps.mean
                  << ", \"ci95\": [" << r_asym.bw_gbps.ci_lo << ", " << r_asym.bw_gbps.ci_hi << "]"
                  << ", \"ema_effective_gbps\": " << r_asym.effective_bw_gbps
                  << ", \"checksum_errors\": " << r_asym.checksum_errors
                  << ", \"bit_exact_parity\": " << (slab_parity ? "true" : "false") << ", \"drives\": [";
        for (size_t i = 0; i < r_asym.drives.size(); ++i) {
            const auto& ds = r_asym.drives[i];
            std::cout << "{\"reads\": " << ds.reads << ", \"bytes\": " << ds.bytes
                      << ", \"ema_gbps\": " << (ds.bw_bps / 1e9) << "}"
                      << (i + 1 < r_asym.drives.size() ? ", " : "");
        }
        std::cout << "]},\n"
                  << "  \"ple_contended\": {\"ticket_ms\": " << r_ple_cont.ticket_ms.mean << ", \"ci95\": ["
                  << r_ple_cont.ticket_ms.ci_lo << ", " << r_ple_cont.ticket_ms.ci_hi << "]"
                  << ", \"p50_us\": " << r_ple_cont.read_p50_us << ", \"p95_us\": " << r_ple_cont.read_p95_us
                  << ", \"p99_us\": " << r_ple_cont.read_p99_us << ", \"bg_gbps\": " << r_ple_cont.bg_bw_gbps
                  << ", \"checksum_errors\": " << r_ple_cont.checksum_errors << "},\n"
                  << "  \"ple_isolated\": {\"ticket_ms\": " << r_ple_iso.ticket_ms.mean << ", \"ci95\": ["
                  << r_ple_iso.ticket_ms.ci_lo << ", " << r_ple_iso.ticket_ms.ci_hi << "]"
                  << ", \"p50_us\": " << r_ple_iso.read_p50_us << ", \"p95_us\": " << r_ple_iso.read_p95_us
                  << ", \"p99_us\": " << r_ple_iso.read_p99_us << ", \"bg_gbps\": " << r_ple_iso.bg_bw_gbps
                  << ", \"checksum_errors\": " << r_ple_iso.checksum_errors
                  << ", \"bit_exact_parity\": " << (ple_parity ? "true" : "false") << "},\n"
                  << "  \"prefetch_budget\": {\"compute_us\": 1500.0, \"slab_bytes\": " << kHy4SlabBytes
                  << ", \"k_budget\": " << k_budget << ", \"h_star\": " << h_star << "}\n"
                  << "}\n";
    } else {
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "single FileReads:   " << r_single.bw_gbps.mean << " GB/s [" << r_single.bw_gbps.ci_lo << ", "
                  << r_single.bw_gbps.ci_hi << "] unbuf=" << r_single.unbuffered << "\n";
        std::cout << "asym BASALTXS JSWQ: " << r_asym.bw_gbps.mean << " GB/s [" << r_asym.bw_gbps.ci_lo << ", "
                  << r_asym.bw_gbps.ci_hi << "] ema=" << r_asym.effective_bw_gbps
                  << " GB/s parity=" << (slab_parity ? "OK" : "FAIL") << "\n";
        std::cout << "PLE contended:      ticket=" << r_ple_cont.ticket_ms.mean << " ms [" << r_ple_cont.ticket_ms.ci_lo
                  << ", " << r_ple_cont.ticket_ms.ci_hi << "] p50/p99=" << r_ple_cont.read_p50_us << "/"
                  << r_ple_cont.read_p99_us << " us\n";
        std::cout << "PLE isolated:       ticket=" << r_ple_iso.ticket_ms.mean << " ms [" << r_ple_iso.ticket_ms.ci_lo
                  << ", " << r_ple_iso.ticket_ms.ci_hi << "] p50/p99=" << r_ple_iso.read_p50_us << "/"
                  << r_ple_iso.read_p99_us << " us parity=" << (ple_parity ? "OK" : "FAIL") << "\n";
        std::cout << "PrefetchBudget:     k_budget=" << k_budget << " h*=" << h_star << "\n";
    }
    return (slab_parity && ple_parity) ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);

    bool mode_probe = false;
    bool mode_suite = false;
    bool as_json = false;
    std::vector<std::string> probe_dirs;
    fs::path primary_dir = "/tmp";
    fs::path secondary_dir = "/tmp";
    uint64_t size_mib = 256;
    uint64_t primary_mib = 256;
    uint64_t spill_mib = 128;
    uint64_t ple_mib = 64;
    int rounds = 10;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--probe") {
            mode_probe = true;
            while (i + 1 < argc && argv[i + 1][0] != '-') probe_dirs.emplace_back(argv[++i]);
        } else if (a == "--bench-suite") {
            mode_suite = true;
        } else if (a == "--primary-dir" && i + 1 < argc) {
            primary_dir = argv[++i];
        } else if (a == "--secondary-dir" && i + 1 < argc) {
            secondary_dir = argv[++i];
        } else if (a == "--size-mib" && i + 1 < argc) {
            size_mib = std::stoull(argv[++i]);
        } else if (a == "--primary-mib" && i + 1 < argc) {
            primary_mib = std::stoull(argv[++i]);
        } else if (a == "--spill-mib" && i + 1 < argc) {
            spill_mib = std::stoull(argv[++i]);
        } else if (a == "--ple-mib" && i + 1 < argc) {
            ple_mib = std::stoull(argv[++i]);
        } else if (a == "--rounds" && i + 1 < argc) {
            rounds = std::stoi(argv[++i]);
        } else if (a == "--json") {
            as_json = true;
        } else {
            std::cerr << "usage: basalt_cpp_probe [--probe <dir1> [dir2 ...]] | [--bench-suite --primary-dir <d1> "
                         "--secondary-dir <d2>] [--size-mib N] [--primary-mib N] [--spill-mib N] [--ple-mib N] "
                         "[--rounds N] [--json]\n";
            return 2;
        }
    }

    if (mode_probe) {
        if (probe_dirs.empty()) {
            std::cerr << "--probe requires at least one directory\n";
            return 2;
        }
        return run_probe_mode(probe_dirs, size_mib, rounds, as_json);
    }
    if (mode_suite) {
        return run_bench_suite(primary_dir, secondary_dir, primary_mib, spill_mib, ple_mib, rounds, as_json);
    }
    std::cerr << "specify --probe or --bench-suite\n";
    return 2;
}
