#pragma once
// Native FP8 Engram Acceleration for DeepSeek-V4.1-Flash-1214:
// 1. EgScaleRam: Preloads layers.{1,14}.engram.embed.scale (5.72 GiB total) into host RAM once at load
//    via parallel pread + POSIX_FADV_DONTNEED. Cuts cold Engram NVMe IOPS strictly in HALF (1 read instead of 2)
//    with 100% bit-exact lossless FP8 scaling!
// 2. EgRowCache: Lock-free 2-way set-associative seqlock hot-row FP8 weight cache (272 B/slot, default up to
//    17-34 GiB on high-RAM rigs, 0 on tight-RAM rigs, cleanly evictable under memory pressure by mem_guard).
//    Cache hits serve 256-byte FP8 rows directly from RAM with ZERO NVMe IOPS!

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace dsv4 {

struct EgScaleRam {
    uint8_t* ptr[2] = {nullptr, nullptr};
    size_t bytes[2] = {0, 0};
    size_t nrows[2] = {0, 0};
    bool active = false;

    bool load(int li, const std::string& path, size_t file_off, size_t nr, int nthreads = 16) {
        if (li < 0 || li > 1 || nr == 0) return false;
        const size_t nb = nr * 8;
        void* m = mmap(nullptr, nb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return false;
        madvise(m, nb, MADV_DONTDUMP);
        madvise(m, nb, MADV_DONTFORK);
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            munmap(m, nb);
            return false;
        }
        const size_t piece = (size_t)32 << 20;
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        const int nt = std::clamp(nthreads, 1, 16);
        std::vector<std::thread> th;
        for (int t = 0; t < nt; t++) {
            th.emplace_back([&] {
                while (!failed.load(std::memory_order_relaxed)) {
                    const size_t off = next.fetch_add(piece);
                    if (off >= nb) break;
                    const size_t n = std::min(piece, nb - off);
                    size_t got = 0;
                    while (got < n) {
                        const ssize_t r = pread(fd, (uint8_t*)m + off + got, n - got, (off_t)(file_off + off + got));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) { failed.store(true); break; }
                        got += (size_t)r;
                    }
                    posix_fadvise(fd, (off_t)(file_off + off), (off_t)n, POSIX_FADV_DONTNEED);
                }
            });
        }
        for (auto& x : th) x.join();
        close(fd);
        if (failed.load()) {
            munmap(m, nb);
            return false;
        }
        ptr[li] = (uint8_t*)m;
        bytes[li] = nb;
        nrows[li] = nr;
        active = (ptr[0] != nullptr && ptr[1] != nullptr);
        return true;
    }

    inline bool read_scale(int li, int64_t row, uint8_t* dst8) const {
        if (!ptr[li] || row < 0 || (size_t)row >= nrows[li]) return false;
        memcpy(dst8, ptr[li] + (size_t)row * 8, 8);
        return true;
    }

    void release() {
        active = false;
        for (int li = 0; li < 2; li++) {
            if (ptr[li]) { munmap(ptr[li], bytes[li]); ptr[li] = nullptr; }
            bytes[li] = 0;
            nrows[li] = 0;
        }
    }
    ~EgScaleRam() { release(); }
};

// P2-3.2: Opt-in full host-RAM Engram weight table preload (--engram-ram 1 / DSV4_ENGRAM_RAM=1) for 512 GiB - 1 TiB+ rigs.
// Uses multi-threaded 32 MiB pread() + POSIX_FADV_DONTNEED (0 OS page-cache bloat; no MADV_HUGEPAGE alongside pinned
// experts per Common Pitfall #18) and strict MemAvailable headroom guard so smaller rigs stay on NVMe with 0 B swap.
struct EgWeightRam {
    uint8_t* ptr[2] = {nullptr, nullptr};
    size_t bytes[2] = {0, 0};
    size_t nrows[2] = {0, 0};
    size_t row_bytes = 256;   // 256 for native FP8, 210 for GGUF Q6_K
    bool active = false;

    static bool check_headroom(double need_gib, double avail_gib, double guard_gib = 24.0) {
        if (need_gib <= 0.0) return false;
        if (avail_gib < 0.0) return false;   // unknown MemAvailable -> refuse safely
        return avail_gib >= need_gib + guard_gib;
    }

    bool load(int li, const std::string& path, size_t file_off, size_t nr, size_t rb = 256, int nthreads = 16) {
        if (li < 0 || li > 1 || nr == 0 || rb == 0) return false;
        const size_t nb = nr * rb;
        void* m = mmap(nullptr, nb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return false;
        madvise(m, nb, MADV_DONTDUMP);
        madvise(m, nb, MADV_DONTFORK);
        // No MADV_HUGEPAGE alongside pinned experts (Common Pitfall #18: THP compaction stalls 6x)
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            munmap(m, nb);
            return false;
        }
        const size_t piece = (size_t)32 << 20;
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        const int nt = std::clamp(nthreads, 1, 16);
        std::vector<std::thread> th;
        for (int t = 0; t < nt; t++) {
            th.emplace_back([&] {
                while (!failed.load(std::memory_order_relaxed)) {
                    const size_t off = next.fetch_add(piece);
                    if (off >= nb) break;
                    const size_t n = std::min(piece, nb - off);
                    size_t got = 0;
                    while (got < n) {
                        const ssize_t r = pread(fd, (uint8_t*)m + off + got, n - got, (off_t)(file_off + off + got));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) { failed.store(true); break; }
                        got += (size_t)r;
                    }
                    posix_fadvise(fd, (off_t)(file_off + off), (off_t)n, POSIX_FADV_DONTNEED);
                }
            });
        }
        for (auto& x : th) x.join();
        close(fd);
        if (failed.load()) {
            munmap(m, nb);
            return false;
        }
        ptr[li] = (uint8_t*)m;
        bytes[li] = nb;
        nrows[li] = nr;
        row_bytes = rb;
        active = (ptr[0] != nullptr && ptr[1] != nullptr);
        return true;
    }

    inline bool read_weight(int li, int64_t row, uint8_t* dst) const {
        if (!active || !ptr[li] || row < 0 || (size_t)row >= nrows[li]) return false;
        memcpy(dst, ptr[li] + (size_t)row * row_bytes, row_bytes);
        return true;
    }

    void release() {
        active = false;
        for (int li = 0; li < 2; li++) {
            if (ptr[li]) { munmap(ptr[li], bytes[li]); ptr[li] = nullptr; }
            bytes[li] = 0;
            nrows[li] = 0;
        }
    }
    ~EgWeightRam() { release(); }
};

struct EgRowCache {
    struct Slot {
        std::atomic<uint64_t> seq;  // even = stable, odd = writer active
        uint64_t key;               // ((li + 1) << 40) | row (0 = empty)
        uint8_t w[256];             // lossless FP8 E4M3 weights
    };
    static_assert(sizeof(Slot) == 272, "EgRowCache::Slot must be 272 bytes");

    Slot* slots = nullptr;
    size_t nsets = 0;        // power of 2 (2 ways per set -> nslots = 2 * nsets)
    size_t nslots = 0;
    uint64_t mask = 0;
    size_t alloc_bytes = 0;
    std::atomic<bool> active{false};
    std::atomic<long long> hits{0}, misses{0}, inserts{0};

    static inline uint64_t make_key(int li, int64_t row) {
        return ((uint64_t)(li + 1) << 40) | ((uint64_t)row & 0xffffffffffull);
    }
    static inline size_t hash_set(uint64_t key, uint64_t m) {
        uint64_t h = key * 11400714819323198485ull;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        return (size_t)(h & m);
    }

    // Allocate largest power-of-2 2-way table fitting within target_gib GiB (0 = disabled).
    bool init(double target_gib) {
        release();
        if (target_gib < 0.05) return false;
        const size_t max_bytes = (size_t)(target_gib * 1073741824.0);
        size_t ns = 1;
        while ((ns << 1) * 2 * sizeof(Slot) <= max_bytes && (ns << 1) <= (1ull << 27)) ns <<= 1;
        if (ns < 512) return false;
        const size_t nb = ns * 2 * sizeof(Slot);
        void* m = mmap(nullptr, nb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return false;
        madvise(m, nb, MADV_DONTDUMP);
        madvise(m, nb, MADV_DONTFORK);
        slots = (Slot*)m;
        nsets = ns;
        nslots = ns * 2;
        mask = (uint64_t)(ns - 1);
        alloc_bytes = nb;
        active.store(true, std::memory_order_release);
        return true;
    }

    inline bool get(int li, int64_t row, uint8_t* dst256) {
        if (!active.load(std::memory_order_acquire) || !slots) return false;
        const uint64_t k = make_key(li, row);
        const size_t base = hash_set(k, mask) * 2;
        for (int way = 0; way < 2; way++) {
            const Slot& s = slots[base + way];
            const uint64_t s1 = s.seq.load(std::memory_order_acquire);
            if (s1 & 1ull) continue;
            if (s.key != k) continue;
            memcpy(dst256, s.w, 256);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s2 = s.seq.load(std::memory_order_acquire);
            if (s1 == s2) {
                hits.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        misses.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    inline void put(int li, int64_t row, const uint8_t* src256) {
        if (!active.load(std::memory_order_acquire) || !slots) return;
        const uint64_t k = make_key(li, row);
        const size_t base = hash_set(k, mask) * 2;
        // Prefer matching key or empty way; else pick way with smaller seq (older write)
        int pick = 0;
        const uint64_t s0 = slots[base].seq.load(std::memory_order_relaxed);
        const uint64_t s1 = slots[base + 1].seq.load(std::memory_order_relaxed);
        if ((s0 & 1ull) == 0 && slots[base].key == k) pick = 0;
        else if ((s1 & 1ull) == 0 && slots[base + 1].key == k) pick = 1;
        else if (s0 == 0) pick = 0;
        else if (s1 == 0) pick = 1;
        else pick = (s1 < s0) ? 1 : 0;

        Slot& s = slots[base + pick];
        uint64_t sv = s.seq.load(std::memory_order_relaxed);
        if (sv & 1ull) return;
        if (!s.seq.compare_exchange_strong(sv, sv + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) return;
        s.key = k;
        memcpy(s.w, src256, 256);
        s.seq.store(sv + 2, std::memory_order_release);
        inserts.fetch_add(1, std::memory_order_relaxed);
    }

    void release() {
        active.store(false, std::memory_order_release);
        if (slots) {
            munmap(slots, alloc_bytes);
            slots = nullptr;
        }
        nsets = 0;
        nslots = 0;
        mask = 0;
        alloc_bytes = 0;
    }
    ~EgRowCache() { release(); }
};

}  // namespace dsv4
