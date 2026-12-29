#pragma once
// Portable Multi-Rig CPU Topology Discovery, NUMA Interleaving, RLIMIT_MEMLOCK Pre-Check,
// and Live Physical L3 Cache Probe for DSV4 (QEngine Generalization Standard §2 & §4).
// Zero external dependencies (no libnuma); plain baseline x86-64 C++20.

#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace dsv4 {

struct CpuInfo {
    int cpu = -1;
    int pkg = 0;      // physical_package_id (socket)
    int core = -1;    // core_id within package
    int l3 = -1;      // lowest CPU id in shared_cpu_list of L3 cache (-1 if unknown)
    int numa = 0;     // NUMA node id
    bool is_ecore = false;
    bool is_smt = false;
};

struct CpuCoreMap {
    std::vector<int> os_cpus;     // Reserved for OS / HTTP / background I/O (NEVER pinned by engine)
    std::vector<int> enq_cpus;    // Enqueue / GPU driver threads
    std::vector<int> lane_cpus;   // CPU cold-expert lane workers
    int n_phys = 0;
    int n_pcores = 0;
    int n_ecores = 0;
    int n_sockets = 1;
    int n_l3_domains = 1;
    int ccx_width = 8;            // Effective CCX/L3 width for work-stealing locality
    bool flattened_l3 = false;    // True on VMs (ESXi/KVM) reporting 1 virtual L3 across >= 16 cores
    bool compact_tp = false;      // Small-CPU mode (6..16 physical cores)
    bool tp_lane_shared = false;  // True if enq/TP threads share physical/logical core with lane_cpus
    int default_spin_us = 3000;   // 0 when tp_lane_shared, else 3000 (overridable via DSV4_CPU_SPIN_US)
};

inline std::set<int> parse_cpu_list(const std::string& s) {
    std::set<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == ',' || s[i] == '\n' || s[i] == '\r')) i++;
        if (i >= s.size()) break;
        char* e = nullptr;
        long a = strtol(s.c_str() + i, &e, 10);
        if (e == s.c_str() + i) break;
        i = (size_t)(e - s.c_str());
        if (i < s.size() && s[i] == '-') {
            i++;
            long b = strtol(s.c_str() + i, &e, 10);
            if (e > s.c_str() + i) {
                for (long c = a; c <= b; c++) out.insert((int)c);
                i = (size_t)(e - s.c_str());
            }
        } else {
            out.insert((int)a);
        }
    }
    return out;
}

inline std::string read_sysfs_str(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::string s;
    std::getline(f, s);
    return s;
}

inline int read_sysfs_int(const std::string& path, int def = -1) {
    std::string s = read_sysfs_str(path);
    if (s.empty()) return def;
    return atoi(s.c_str());
}

// Discover topology strictly within the process's allowed affinity mask (Docker/cgroups/ESXi safe)
inline std::vector<CpuInfo> discover_host_topology() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::vector<int> allowed;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int c = 0; c < CPU_SETSIZE; c++)
            if (CPU_ISSET(c, &mask)) allowed.push_back(c);
    }
    if (allowed.empty()) {
        int nhw = std::max(1, (int)std::thread::hardware_concurrency());
        for (int c = 0; c < nhw; c++) allowed.push_back(c);
    }

    // Intel Hybrid P-core / E-core detection
    std::set<int> atom_cpus = parse_cpu_list(read_sysfs_str("/sys/devices/cpu_atom/cpus"));
    std::set<int> core_cpus = parse_cpu_list(read_sysfs_str("/sys/devices/cpu_core/cpus"));

    std::vector<CpuInfo> infos;
    std::set<std::pair<int, int>> seen_phys;
    for (int c : allowed) {
        CpuInfo ci;
        ci.cpu = c;
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c);
        ci.pkg = std::max(0, read_sysfs_int(base + "/topology/physical_package_id", 0));
        ci.core = read_sysfs_int(base + "/topology/core_id", c);
        std::string l3s = read_sysfs_str(base + "/cache/index3/shared_cpu_list");
        if (!l3s.empty()) {
            auto l3set = parse_cpu_list(l3s);
            if (!l3set.empty()) ci.l3 = *l3set.begin();
        }
        // NUMA node
        ci.numa = 0;
        for (int n = 0; n < 16; n++) {
            std::string np = "/sys/devices/system/node/node" + std::to_string(n) + "/cpulist";
            std::string ns = read_sysfs_str(np);
            if (ns.empty()) {
                if (n > 0) break;
                continue;
            }
            if (parse_cpu_list(ns).count(c)) {
                ci.numa = n;
                break;
            }
        }
        if (!atom_cpus.empty() && atom_cpus.count(c)) ci.is_ecore = true;
        else if (!core_cpus.empty() && !core_cpus.count(c) && !atom_cpus.empty()) ci.is_ecore = true;

        std::pair<int, int> pk{ci.pkg, ci.core};
        if (seen_phys.count(pk)) ci.is_smt = true;
        else seen_phys.insert(pk);

        infos.push_back(ci);
    }
    return infos;
}

// Pure topology planner (testable with synthetic CpuInfo vectors on any machine)
inline CpuCoreMap build_cpu_core_map_from_topo(const std::vector<CpuInfo>& topo,
                                               int req_lane_threads = 0,
                                               int n_enq = 1,
                                               bool allow_smt = false,
                                               bool allow_ecores = false,
                                               int req_os_cores = -1,
                                               int spin_override_us = -1) {
    CpuCoreMap M;
    if (topo.empty()) {
        M.lane_cpus = {0};
        M.n_phys = 1;
        M.n_pcores = 1;
        M.tp_lane_shared = true;
        M.default_spin_us = spin_override_us >= 0 ? spin_override_us : 0;
        return M;
    }

    std::set<int> sockets, l3_domains;
    std::vector<CpuInfo> p_phys, p_smt, e_phys;
    for (const auto& ci : topo) {
        sockets.insert(ci.pkg);
        if (ci.l3 >= 0) l3_domains.insert((ci.pkg << 16) | ci.l3);
        if (ci.is_ecore) {
            if (!ci.is_smt) e_phys.push_back(ci);
        } else {
            if (!ci.is_smt) p_phys.push_back(ci);
            else p_smt.push_back(ci);
        }
    }
    M.n_sockets = std::max(1, (int)sockets.size());
    M.n_pcores = (int)p_phys.size();
    M.n_ecores = (int)e_phys.size();
    M.n_phys = M.n_pcores + M.n_ecores;
    M.n_l3_domains = std::max(1, (int)l3_domains.size());
    M.flattened_l3 = (M.n_l3_domains == 1 && M.n_pcores >= 16);

    // Group P-core physical CPUs by L3/CCD domain (or stride-8 buckets on flattened VM L3)
    auto stripe_by_domain = [&](const std::vector<CpuInfo>& v) -> std::vector<CpuInfo> {
        if (v.empty()) return {};
        std::map<int, std::vector<CpuInfo>> buckets;
        if (M.flattened_l3) {
            for (size_t i = 0; i < v.size(); i++) buckets[(int)(i / 8)].push_back(v[i]);
        } else {
            for (const auto& ci : v) {
                int key = (ci.pkg << 20) | (ci.l3 >= 0 ? ci.l3 : (ci.cpu / 8));
                buckets[key].push_back(ci);
            }
        }
        std::vector<CpuInfo> striped;
        striped.reserve(v.size());
        bool any = true;
        size_t idx = 0;
        while (any) {
            any = false;
            for (auto& kv : buckets) {
                if (idx < kv.second.size()) {
                    striped.push_back(kv.second[idx]);
                    any = true;
                }
            }
            idx++;
        }
        return striped;
    };

    // Determine effective CCX width for work-stealing locality
    if (M.flattened_l3) {
        M.ccx_width = 8;
    } else if (!l3_domains.empty()) {
        int avg = std::max(2, M.n_pcores / M.n_l3_domains);
        M.ccx_width = std::clamp(avg, 2, 16);
    } else {
        M.ccx_width = 8;
    }

    const int P = M.n_pcores > 0 ? M.n_pcores : M.n_phys;
    const int os_want = req_os_cores >= 0 ? req_os_cores : (P >= 28 ? 4 : P >= 12 ? 2 : 1);
    M.compact_tp = (M.n_pcores >= 4 && M.n_pcores <= 16);

    std::vector<CpuInfo> p_striped = stripe_by_domain(p_phys);
    std::vector<CpuInfo> e_striped = stripe_by_domain(e_phys);
    std::vector<CpuInfo> smt_striped = stripe_by_domain(p_smt);

    // 1. OS cores: take E-cores first (0 P-cores lost on Intel Hybrid!), then tail of striped P-cores
    std::set<int> used_cpus;
    for (size_t i = 0; i < e_striped.size() && (int)M.os_cpus.size() < os_want; i++) {
        M.os_cpus.push_back(e_striped[i].cpu);
        used_cpus.insert(e_striped[i].cpu);
    }
    // Pull remaining OS cores from the tail of P-cores (preserving contiguous domain balance at the front)
    for (int i = (int)p_striped.size() - 1; i >= 0 && (int)M.os_cpus.size() < os_want; i--) {
        if ((int)p_striped.size() - (int)M.os_cpus.size() <= 2) break;  // always leave >= 2 P-cores
        M.os_cpus.push_back(p_striped[i].cpu);
        used_cpus.insert(p_striped[i].cpu);
    }

    // 2. Enqueue / GPU driver cores:
    //    - On compact CPUs (<=16P): put on P-core SMT siblings if available (never E-cores), else share OS/P-core
    //    - On larger servers: dedicate physical P-core(s) from the tail
    int enq_need = std::max(1, n_enq);
    if (M.compact_tp) {
        for (size_t i = 0; i < smt_striped.size() && (int)M.enq_cpus.size() < enq_need; i++) {
            M.enq_cpus.push_back(smt_striped[i].cpu);
            used_cpus.insert(smt_striped[i].cpu);
        }
        if ((int)M.enq_cpus.size() < enq_need) {
            for (const auto& ci : p_striped) {
                if ((int)M.enq_cpus.size() >= enq_need) break;
                if (std::find(M.enq_cpus.begin(), M.enq_cpus.end(), ci.cpu) == M.enq_cpus.end())
                    M.enq_cpus.push_back(ci.cpu);
            }
        }
    } else {
        for (int i = (int)p_striped.size() - 1; i >= 0 && (int)M.enq_cpus.size() < enq_need; i--) {
            if (!used_cpus.count(p_striped[i].cpu)) {
                M.enq_cpus.push_back(p_striped[i].cpu);
                used_cpus.insert(p_striped[i].cpu);
            }
        }
    }

    // 3. Lane workers: remaining physical P-cores striped across L3/CCD domains
    std::vector<int> avail_lane;
    for (const auto& ci : p_striped) {
        if (!used_cpus.count(ci.cpu)) avail_lane.push_back(ci.cpu);
    }
    if (allow_ecores) {
        for (const auto& ci : e_striped) {
            if (!used_cpus.count(ci.cpu)) avail_lane.push_back(ci.cpu);
        }
    }
    if (allow_smt) {
        for (const auto& ci : smt_striped) {
            if (!used_cpus.count(ci.cpu)) avail_lane.push_back(ci.cpu);
        }
    }
    if (avail_lane.empty()) {
        for (const auto& ci : p_striped) avail_lane.push_back(ci.cpu);
    }
    if (avail_lane.empty()) avail_lane.push_back(topo[0].cpu);

    const int server_cap = M.n_sockets >= 2 ? 48 : 32;
    int target = req_lane_threads > 0 ? req_lane_threads : std::min<int>((int)avail_lane.size(), server_cap);
    target = std::max(1, std::min<int>(target, (int)avail_lane.size()));
    M.lane_cpus.assign(avail_lane.begin(), avail_lane.begin() + target);

    // 4. Detect shared physical or logical core between enq_cpus and lane_cpus -> auto spin_us = 0
    std::map<int, std::pair<int, int>> cpu_to_phys;
    for (const auto& ci : topo) cpu_to_phys[ci.cpu] = {ci.pkg, ci.core};
    std::set<std::pair<int, int>> lane_phys;
    std::set<int> lane_set(M.lane_cpus.begin(), M.lane_cpus.end());
    for (int c : M.lane_cpus) lane_phys.insert(cpu_to_phys[c]);
    for (int c : M.enq_cpus) {
        if (lane_set.count(c) || lane_phys.count(cpu_to_phys[c])) {
            M.tp_lane_shared = true;
            break;
        }
    }
    // 8000 us on dedicated-core servers bridges the ~4.5 ms DSpark draft+head gap without Layer-0 futex wakeup;
    // stays 0 us on compact/hybrid shared-core rigs (Generalization §2).
    M.default_spin_us = spin_override_us >= 0 ? spin_override_us : (M.tp_lane_shared ? 0 : 8000);
    return M;
}

inline CpuCoreMap build_cpu_core_map(int req_lane_threads = 0, int n_enq = 1) {
    const bool smt = getenv("DSV4_CPU_SMT") && atoi(getenv("DSV4_CPU_SMT")) != 0;
    const bool ecores = getenv("DSV4_CPU_ECORES") && atoi(getenv("DSV4_CPU_ECORES")) != 0;
    const int os_req = getenv("DSV4_OS_CORES") ? atoi(getenv("DSV4_OS_CORES")) : -1;
    const int spin_ov = getenv("DSV4_CPU_SPIN_US") ? atoi(getenv("DSV4_CPU_SPIN_US")) : -1;
    int lane_req = req_lane_threads;
    if (getenv("DSV4_CPU_THREADS") && atoi(getenv("DSV4_CPU_THREADS")) > 0)
        lane_req = atoi(getenv("DSV4_CPU_THREADS"));
    return build_cpu_core_map_from_topo(discover_host_topology(), lane_req, n_enq, smt, ecores, os_req, spin_ov);
}

// Pure-Linux multi-socket NUMA interleaving via SYS_mbind (0 libnuma dependency; silent no-op on 1-node hosts)
inline int host_numa_nodes() {
    static const int n = [] {
        std::string s = read_sysfs_str("/sys/devices/system/node/online");
        if (s.empty()) return 1;
        auto nodes = parse_cpu_list(s);
        return std::max(1, (int)nodes.size());
    }();
    return n;
}

inline void numa_interleave_range(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    static const bool enabled = !getenv("DSV4_NUMA_INTERLEAVE") || atoi(getenv("DSV4_NUMA_INTERLEAVE")) != 0;
    if (!enabled) return;
    const int nn = host_numa_nodes();
    if (nn <= 1) return;
#ifdef __NR_mbind
    constexpr int kMpolInterleave = 3;
    unsigned long mask = (nn >= 64) ? ~0UL : ((1UL << nn) - 1UL);
    long r = syscall(__NR_mbind, ptr, bytes, kMpolInterleave, &mask, 64UL, 0U);
    static std::atomic<bool> warned{false};
    if (r != 0 && !warned.exchange(true)) {
        fprintf(stderr,
                "warning: SYS_mbind(MPOL_INTERLEAVE) across %d NUMA nodes failed (%s); "
                "use `numactl --interleave=all` on bare metal or `--cap-add=SYS_NICE` / `--security-opt seccomp=unconfined` in Docker\n",
                nn, strerror(errno));
    }
#endif
}

// Exact RLIMIT_MEMLOCK startup pre-check (Generalization §4)
inline void check_memlock_rlimit(double need_gib) {
    struct rlimit rl{};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return;
    if (rl.rlim_cur == RLIM_INFINITY) return;
    const double cur_gib = (double)rl.rlim_cur / 1073741824.0;
    if (cur_gib < need_gib) {
        fprintf(stderr,
                "WARNING: RLIMIT_MEMLOCK is %.2f GiB, but this configuration needs ~%.1f GiB of pinned host RAM. "
                "Raise it with `ulimit -l unlimited` (bare metal) or `--ulimit memlock=-1` (Docker) before cudaHostRegister fails.\n",
                cur_gib, need_gib);
    }
}

// Read exact aggregate L3 size (MiB) from Linux sysfs by summing unique index3 shared_cpu_list domains
// covering the lane workers (0 ms; returns 0 when sysfs is unavailable or flattened by KVM/ESXi).
inline int sysfs_aggregate_l3_mb(const CpuCoreMap& map) {
    if (map.flattened_l3 || map.lane_cpus.empty()) return 0;
    std::set<std::string> seen_domains;
    uint64_t total_kb = 0;
    for (int cpu : map.lane_cpus) {
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index3/";
        std::string sh = read_sysfs_str(base + "shared_cpu_list");
        std::string sz = read_sysfs_str(base + "size");
        if (sh.empty() || sz.empty()) return 0;
        if (!seen_domains.insert(sh).second) continue;
        char* endp = nullptr;
        unsigned long long val = strtoull(sz.c_str(), &endp, 10);
        if (endp && (*endp == 'M' || *endp == 'm')) val *= 1024ULL;
        else if (endp && (*endp == 'G' || *endp == 'g')) val *= 1024ULL * 1024ULL;
        total_kb += (uint64_t)val;
    }
    return total_kb >= 1024ULL ? (int)(total_kb / 1024ULL) : 0;
}

// Persistent-Barrier Live Physical L3 Cache Probe (0 AVX/VEX/EVEX, ~35-45 ms):
// Accurately detects true aggregate physical L3 across ALL lane CCDs even when KVM/ESXi flattens sysfs to 32 MiB!
inline int probe_l3_mb(const std::vector<int>& cpus) {
    if (const char* ov = getenv("DSV4_L3_MB")) {
        int v = atoi(ov);
        if (v > 0) return v;
    }
    const int nt = std::min<int>((int)cpus.size(), 32);
    if (nt <= 0) return 32;
    const size_t max_bytes = (size_t)384 << 20;
    uint8_t* buf = nullptr;
    if (posix_memalign((void**)&buf, 4096, max_bytes) != 0 || !buf) return 32;

    std::atomic<int> phase{0}, arrived{0}, go{0}, done{0};
    std::atomic<size_t> cur_sz{0};
    std::atomic<int> cur_reps{0};
    std::atomic<bool> quit{false};
    std::atomic<uint64_t> sink{0};

    std::vector<std::thread> th;
    th.reserve(nt);
    for (int t = 0; t < nt; t++) {
        th.emplace_back([&, t] {
            if (t < (int)cpus.size() && cpus[t] >= 0) {
                cpu_set_t cs;
                CPU_ZERO(&cs);
                CPU_SET(cpus[t], &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
            }
            // Parallel NUMA-aware first-touch across all lane workers
            const size_t lo = max_bytes * (size_t)t / (size_t)nt;
            const size_t hi = max_bytes * (size_t)(t + 1) / (size_t)nt;
            for (size_t o = lo; o < hi; o += 4096) buf[o] = (uint8_t)(o >> 12);
            arrived.fetch_add(1, std::memory_order_release);

            int seen = 0;
            while (true) {
                int p;
                while ((p = phase.load(std::memory_order_acquire)) == seen) __builtin_ia32_pause();
                seen = p;
                if (quit.load(std::memory_order_relaxed)) return;
                const size_t sz = cur_sz.load(std::memory_order_relaxed);
                const int reps = cur_reps.load(std::memory_order_relaxed);
                const size_t chunk = (sz / (size_t)nt) & ~(size_t)255;
                if (chunk < 256) {
                    arrived.fetch_add(1, std::memory_order_acq_rel);
                    while (go.load(std::memory_order_acquire) < p) __builtin_ia32_pause();
                    done.fetch_add(1, std::memory_order_release);
                    continue;
                }
                const uint64_t* ptr = (const uint64_t*)(buf + (size_t)t * chunk);
                const size_t nw = chunk / 8;
                uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                // Warmup pass loads working set into L3 before timed barrier
                for (size_t i = 0; i + 32 <= nw; i += 32) {
                    a0 += ptr[i]; a1 += ptr[i + 8]; a2 += ptr[i + 16]; a3 += ptr[i + 24];
                }
                arrived.fetch_add(1, std::memory_order_acq_rel);
                while (go.load(std::memory_order_acquire) < p) __builtin_ia32_pause();
                for (int r = 0; r < reps; r++) {
                    for (size_t i = 0; i + 32 <= nw; i += 32) {
                        a0 += ptr[i]; a1 += ptr[i + 8]; a2 += ptr[i + 16]; a3 += ptr[i + 24];
                    }
                    asm volatile("" : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3) :: "memory");
                }
                sink.fetch_xor(a0 ^ a1 ^ a2 ^ a3, std::memory_order_relaxed);
                done.fetch_add(1, std::memory_order_release);
            }
        });
    }
    while (arrived.load(std::memory_order_acquire) < nt) __builtin_ia32_pause();

    const int sizes_mb[] = {16, 32, 48, 64, 96, 128, 160, 192, 256, 384};
    double bw[10] = {};
    for (int idx = 0; idx < 10; idx++) {
        const size_t sz = (size_t)sizes_mb[idx] << 20;
        const int reps = std::max(2, std::min(16, (int)((256ULL << 20) / sz)));
        cur_sz.store(sz, std::memory_order_relaxed);
        cur_reps.store(reps, std::memory_order_relaxed);
        arrived.store(0, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        const int nextp = phase.load(std::memory_order_relaxed) + 1;
        phase.store(nextp, std::memory_order_release);
        while (arrived.load(std::memory_order_acquire) < nt) __builtin_ia32_pause();
        const auto t0 = std::chrono::steady_clock::now();
        go.store(nextp, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < nt) __builtin_ia32_pause();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const size_t chunk = (sz / (size_t)nt) & ~(size_t)255;
        bw[idx] = ((double)chunk * (double)nt * (double)reps) / std::max(dt, 1e-6) / 1e9;
    }
    quit.store(true, std::memory_order_relaxed);
    phase.fetch_add(1, std::memory_order_release);
    for (auto& x : th) x.join();
    (void)sink.load();
    free(buf);

    const double dram_bw = std::max(1.0, bw[9]);
    int detected = 16;
    for (int i = 0; i < 9; i++) {
        if (bw[i] >= 1.35 * dram_bw) detected = sizes_mb[i];
    }
    return std::max(16, detected);
}

// Unified L3 auto-detection: DSV4_L3_MB override -> bare-metal sysfs domain sum -> live persistent-barrier probe.
inline int detect_l3_mb(const CpuCoreMap& map, const char** out_src = nullptr) {
    if (const char* ov = getenv("DSV4_L3_MB")) {
        int v = atoi(ov);
        if (v > 0) {
            if (out_src) *out_src = "env";
            return v;
        }
    }
    const int sys_mb = sysfs_aggregate_l3_mb(map);
    if (sys_mb > 0) {
        if (out_src) *out_src = "sysfs";
        return sys_mb;
    }
    if (out_src) *out_src = "probed";
    return probe_l3_mb(map.lane_cpus);
}

}  // namespace dsv4
