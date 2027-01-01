#pragma once
// QEngine Performance Tuner — Level 1: Hardware Profiler (Common for ALL QEngine Models)
// Schema: "qe-hwprofile-1" (QEngine Performance Tuner Level 1 Hardware Profile)
//
// Design guarantees:
//   - Zero -lcuda, zero -lnuma, zero libnvidia-ml link dependencies (dlopen NVML + pure Linux sysfs/syscalls).
//   - Baseline x86-64 -mtune=generic safe (0 unauthorized AVX/VEX/EVEX instructions).
//   - Strictly respects active GPU power limits and graphics clock caps (queries via NVML/nvidia-smi; NEVER alters/resets).
//   - Fingerprints CPU/affinity/ISA/RAM/storage/driver/GPUs/PCIe/P2P/active power+clock caps; prints itemized
//     human-readable change reasons whenever anything changed before re-running calibration.
//   - Atomic file persistence (<path>.tmp.<pid> + fsync + rename); skips saving if another GPU compute process is active.

#include "../json.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
#include <linux/io_uring.h>
#endif

namespace qe_pt {

static constexpr const char* HW_PROFILE_SCHEMA = "qe-hwprofile-1";

// ---- Minimal self-contained SHA-256 (deterministic fingerprint hashing, zero OpenSSL dep) ----
inline std::string sha256_hex(const std::string& data) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    auto ror = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    std::vector<uint8_t> msg(data.begin(), data.end());
    uint64_t bit_len = (uint64_t)msg.size() * 8ull;
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0u);
    for (int i = 7; i >= 0; i--) msg.push_back((uint8_t)((bit_len >> (i * 8)) & 0xffu));
    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)msg[off + 4 * i] << 24) | ((uint32_t)msg[off + 4 * i + 1] << 16) |
                   ((uint32_t)msg[off + 4 * i + 2] << 8) | (uint32_t)msg[off + 4 * i + 3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char out[65];
    for (int i = 0; i < 8; i++) snprintf(out + i * 8, 9, "%08x", h[i]);
    return std::string(out, 64);
}

inline std::string json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); out += b; }
        else out.push_back((char)c);
    }
    return out;
}

inline std::string utc_now_iso8601() {
    std::time_t now = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&now, &tm);
    char b[32];
    std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return std::string(b);
}

inline bool ensure_dir_p(const std::string& dir) {
    if (dir.empty()) return false;
    std::string cur;
    for (size_t i = 0; i < dir.size(); i++) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' && cur.size() > 1) {
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
        }
    }
    if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
    return true;
}

inline bool atomic_write_file(const std::string& path, const std::string& content) {
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) ensure_dir_p(path.substr(0, slash));
    const std::string tmp = path + ".tmp." + std::to_string((long)getpid());
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    const char* p = content.data();
    size_t left = content.size();
    while (left > 0) {
        ssize_t w = write(fd, p, left);
        if (w <= 0) { close(fd); unlink(tmp.c_str()); return false; }
        p += w;
        left -= (size_t)w;
    }
    (void)fsync(fd);
    if (close(fd) != 0) { unlink(tmp.c_str()); return false; }
    if (rename(tmp.c_str(), path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
    return true;
}

inline bool read_file_str(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return !out.empty();
}

inline std::string default_perf_cache_dir(const std::string& model_cache_dir = "") {
    if (const char* e = getenv("QE_PERF_CACHE_DIR"); e && *e) return std::string(e);
    if (!model_cache_dir.empty()) return model_cache_dir + "/perf_tuner";
    if (const char* home = getenv("HOME"); home && *home) return std::string(home) + "/.cache/qengine/perf_tuner";
    return "/tmp/qengine_perf_tuner";
}

// ---- Dynamic NVML loader (0 link dependency; safe when NVML absent) ----
struct PtNvml {
    void* lib = nullptr;
    int (*init)() = nullptr;
    int (*by_bus)(const char*, void**) = nullptr;
    int (*procs)(void*, unsigned*, void*) = nullptr;
    int (*plimit)(void*, unsigned*) = nullptr;
    int (*pdef)(void*, unsigned*) = nullptr;
    int (*pcur)(void*, unsigned*) = nullptr;
    int (*pmode)(void*, int*) = nullptr;
    int (*temp)(void*, int, unsigned*) = nullptr;
    int (*app_clk)(void*, int, unsigned*) = nullptr;
    int (*max_clk)(void*, int, unsigned*) = nullptr;
    int (*cur_clk)(void*, int, unsigned*) = nullptr;
    int (*cur_gen)(void*, unsigned*) = nullptr;
    int (*max_gen)(void*, unsigned*) = nullptr;
    int (*cur_w)(void*, unsigned*) = nullptr;
    int (*max_w)(void*, unsigned*) = nullptr;
    int (*nvl_state)(void*, unsigned, int*) = nullptr;
    bool ok = false;

    static PtNvml& get() {
        static PtNvml n = [] {
            PtNvml x;
            x.lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
            if (!x.lib) return x;
            auto f = [&](const char* s) { return dlsym(x.lib, s); };
            x.init      = (int (*)())f("nvmlInit_v2");
            x.by_bus    = (int (*)(const char*, void**))f("nvmlDeviceGetHandleByPciBusId_v2");
            x.procs     = (int (*)(void*, unsigned*, void*))f("nvmlDeviceGetComputeRunningProcesses_v2");
            x.plimit    = (int (*)(void*, unsigned*))f("nvmlDeviceGetPowerManagementLimit");
            x.pdef      = (int (*)(void*, unsigned*))f("nvmlDeviceGetPowerManagementDefaultLimit");
            x.pcur      = (int (*)(void*, unsigned*))f("nvmlDeviceGetPowerUsage");
            x.pmode     = (int (*)(void*, int*))f("nvmlDeviceGetPersistenceMode");
            x.temp      = (int (*)(void*, int, unsigned*))f("nvmlDeviceGetTemperature");
            x.app_clk   = (int (*)(void*, int, unsigned*))f("nvmlDeviceGetApplicationsClock");
            x.max_clk   = (int (*)(void*, int, unsigned*))f("nvmlDeviceGetMaxClockInfo");
            x.cur_clk   = (int (*)(void*, int, unsigned*))f("nvmlDeviceGetClockInfo");
            x.cur_gen   = (int (*)(void*, unsigned*))f("nvmlDeviceGetCurrPcieLinkGeneration");
            x.max_gen   = (int (*)(void*, unsigned*))f("nvmlDeviceGetMaxPcieLinkGeneration");
            x.cur_w     = (int (*)(void*, unsigned*))f("nvmlDeviceGetCurrPcieLinkWidth");
            x.max_w     = (int (*)(void*, unsigned*))f("nvmlDeviceGetMaxPcieLinkWidth");
            x.nvl_state = (int (*)(void*, unsigned, int*))f("nvmlDeviceGetNvLinkState");
            x.ok = x.init && x.by_bus && x.init() == 0;
            return x;
        }();
        return n;
    }

    void* handle_by_bus(const char* bus) const {
        void* h = nullptr;
        return (ok && bus && *bus && by_bus(bus, &h) == 0) ? h : nullptr;
    }

    bool other_compute_proc_running(const char* bus) const {
        if (!ok || !procs) return false;
        void* h = handle_by_bus(bus);
        if (!h) return false;
        unsigned cnt = 64;
        // nvmlProcessInfo_v2_t: { unsigned int pid; unsigned long long mem; unsigned int gi; unsigned int ci; } = 24 bytes
        struct ProcInfoV2 { unsigned int pid; unsigned long long mem; unsigned int gi; unsigned int ci; };
        ProcInfoV2 buf[64];
        if (procs(h, &cnt, buf) != 0) return false;
        const unsigned int self_pid = (unsigned int)getpid();
        for (unsigned i = 0; i < cnt && i < 64; i++) {
            if (buf[i].pid != 0 && buf[i].pid != self_pid) return true;
        }
        return false;
    }
};

// ---- Data Structures (qe-hwprofile-1) ----
struct GpuFpInfo {
    int index = 0;
    std::string uuid;
    std::string name;
    std::string pci_bus_id;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    long long vram_total_mib = 0;
    long long l2_bytes = 0;
    long long smem_per_sm_bytes = 0;
    int pcie_gen_max = 0;
    int pcie_gen_cur = 0;
    int pcie_width_max = 0;
    int pcie_width_cur = 0;
    double power_limit_w = 0.0;
    double power_default_w = 0.0;
    bool power_cap_active = false;
    int clock_gr_lock_min_mhz = 0;
    int clock_gr_lock_max_mhz = 0;
    int clock_gr_max_mhz = 0;
    int clock_mem_max_mhz = 0;
    bool persistence_mode = false;
    int nvlink_active_count = 0;
};

struct HwFingerprint {
    std::string cpu_model;
    int cpu_logical = 0;
    int cpu_physical = 0;
    int cpu_pcores = 0;
    int cpu_ecores = 0;
    int numa_nodes = 1;
    std::string affinity_mask_hex;
    std::string isa_flags;
    long long ram_total_mib = 0;
    long long memlock_limit_bytes = 0;
    bool io_uring_ok = false;
    int cuda_driver_ver = 0;
    int cuda_runtime_ver = 0;
    int gpu_count = 0;
    std::string p2p_matrix;      // N*N chars: '1' verified peer, '0' no peer, 'X' self
    std::string storage_dev_id;  // "<major>:<minor>:<fstype>"
    std::vector<GpuFpInfo> gpus;

    std::string canonical_string() const {
        std::ostringstream ss;
        ss << "cpu=" << cpu_model << "|l=" << cpu_logical << "|p=" << cpu_physical
           << "|pc=" << cpu_pcores << "|ec=" << cpu_ecores << "|numa=" << numa_nodes
           << "|aff=" << affinity_mask_hex << "|isa=" << isa_flags
           << "|ram=" << ram_total_mib << "|mlock=" << memlock_limit_bytes
           << "|uring=" << (io_uring_ok ? 1 : 0)
           << "|drv=" << cuda_driver_ver << "|rt=" << cuda_runtime_ver
           << "|ng=" << gpu_count << "|p2p=" << p2p_matrix << "|stor=" << storage_dev_id;
        for (const auto& g : gpus) {
            ss << "|g" << g.index << ":" << g.uuid << ":" << g.pci_bus_id
               << ":sm" << g.sm_major << g.sm_minor << "x" << g.sm_count
               << ":v" << g.vram_total_mib << ":pcie" << g.pcie_gen_max << "x" << g.pcie_width_cur
               << ":pl" << (int)std::llround(g.power_limit_w)
               << ":clk" << g.clock_gr_lock_min_mhz << "-" << g.clock_gr_lock_max_mhz
               << ":pm" << (g.persistence_mode ? 1 : 0)
               << ":nvl" << g.nvlink_active_count;
        }
        return ss.str();
    }

    std::string sha256() const { return sha256_hex(canonical_string()); }
};

struct DramBwPoint {
    int threads = 0;
    double gbs = 0.0;
};

struct CpuMetrics {
    int l3_sysfs_mib = 0;
    int l3_probed_mib = 0;
    int l3_effective_mib = 0;
    int l3_domains = 1;
    bool l3_flat_vm = false;
    double l1_lat_ns = 0.0;
    double l2_lat_ns = 0.0;
    double l3_lat_ns = 0.0;
    double dram_lat_ns = 0.0;
    double l3_bw_gbs = 0.0;
    double dram_peak_gbs = 0.0;
    int dram_optimal_threads = 0;
    double dram_full_lane_gbs = 0.0;
    std::vector<DramBwPoint> dram_bw_curve;
};

struct GpuMetrics {
    int index = 0;
    double hbm_read_gbs = 0.0;
    double hbm_write_gbs = 0.0;
    double hbm_copy_gbs = 0.0;
    double l2_read_gbs = 0.0;
    double tc_bf16_tflops = 0.0;
    double tc_fp16_tflops = 0.0;
    double tc_int8_tops = 0.0;
    double kernel_launch_us = 0.0;
    double graph_launch_us = 0.0;
    double temp_idle_c = 0.0;
    double temp_peak_probe_c = 0.0;
    double pwr_peak_probe_w = 0.0;
    int clock_gr_peak_probe_mhz = 0;
};

struct InterconnectMetrics {
    bool p2p_ok_all = false;
    int p2p_pair_count = 0;
    std::vector<double> pcie_h2d_solo_gbs;
    std::vector<double> pcie_d2h_solo_gbs;
    std::vector<double> pcie_h2d_simul_idle_gbs;
    std::vector<double> pcie_d2h_simul_idle_gbs;
    std::vector<double> pcie_h2d_simul_loaded_gbs;
    std::vector<double> pcie_d2h_simul_loaded_gbs;
    double pcie_h2d_asym_ratio = 1.0;
    double pcie_nbio_contention_ratio = 1.0;
    double p2p_dma_mean_gbs = 0.0;
    double p2p_sm_push_mean_gbs = 0.0;
    double p2p_sm_pull_mean_gbs = 0.0;
    double p2p_lat_mean_us = 0.0;
    double ring_p2p_idle_us = 0.0;
    double ring_host_idle_us = 0.0;
    double ring_p2p_loaded_us = 0.0;
    double ring_host_loaded_us = 0.0;
};

struct StorageMetrics {
    bool io_uring_ok = false;
    double seq_read_mbs = 0.0;
    double rand4k_qd1_iops = 0.0;
    double rand4k_qd1_lat_us = 0.0;
    double rand4k_qd128_iops = 0.0;
    double rand4k_qd128_mbs = 0.0;
    double rand16k_qd128_iops = 0.0;
    double rand16k_qd128_mbs = 0.0;
    int optimal_uring_threads = 8;
    int optimal_uring_qd = 128;
};

struct HwProfile {
    std::string schema = HW_PROFILE_SCHEMA;
    std::string created_utc;
    double probe_duration_s = 0.0;
    std::string fp_sha256;
    HwFingerprint fp;
    CpuMetrics cpu;
    std::vector<GpuMetrics> gpus;
    InterconnectMetrics interconnect;
    StorageMetrics storage;
    bool loaded_from_cache = false;
    bool valid = false;
    std::string source_path;
};

struct HwProfileOptions {
    std::string cache_dir;
    std::string storage_probe_dir;
    std::vector<int> gpu_ids;
    bool force_recalibrate = false;
    bool disable_cache = false;
    bool cpu_only = false;
    bool disable_p2p = false;
    bool quiet = false;
};

// ---- Human-Readable Fingerprint Diffing (Mandatory User Notification!) ----
inline int count_p2p_pairs(const std::string& mat) {
    int ones = 0;
    for (char c : mat) if (c == '1') ones++;
    return ones / 2;
}

inline std::vector<std::string> diff_fingerprints(const HwFingerprint& a, const HwFingerprint& b) {
    std::vector<std::string> diffs;
    auto pushf = [&](const std::string& s) { diffs.push_back(s); };
    if (a.cpu_model != b.cpu_model)
        pushf("CPU model changed (" + a.cpu_model + " -> " + b.cpu_model + ")");
    if (a.affinity_mask_hex != b.affinity_mask_hex || a.cpu_logical != b.cpu_logical || a.cpu_physical != b.cpu_physical)
        pushf("CPU topology/affinity changed (" + std::to_string(a.cpu_physical) + "P/" + std::to_string(a.cpu_logical) +
              "L -> " + std::to_string(b.cpu_physical) + "P/" + std::to_string(b.cpu_logical) + "L)");
    if (a.cpu_pcores != b.cpu_pcores || a.cpu_ecores != b.cpu_ecores)
        pushf("CPU hybrid P/E layout changed (" + std::to_string(a.cpu_pcores) + "P+" + std::to_string(a.cpu_ecores) +
              "E -> " + std::to_string(b.cpu_pcores) + "P+" + std::to_string(b.cpu_ecores) + "E)");
    if (a.numa_nodes != b.numa_nodes)
        pushf("NUMA node count changed (" + std::to_string(a.numa_nodes) + " -> " + std::to_string(b.numa_nodes) + ")");
    if (a.isa_flags != b.isa_flags)
        pushf("CPU ISA flags changed (" + a.isa_flags + " -> " + b.isa_flags + ")");
    if (std::llabs(a.ram_total_mib - b.ram_total_mib) > 512)
        pushf("Host RAM changed (" + std::to_string(a.ram_total_mib) + " MiB -> " + std::to_string(b.ram_total_mib) + " MiB)");
    if (a.memlock_limit_bytes != b.memlock_limit_bytes)
        pushf("RLIMIT_MEMLOCK changed (" + std::to_string(a.memlock_limit_bytes) + " -> " + std::to_string(b.memlock_limit_bytes) + ")");
    if (a.io_uring_ok != b.io_uring_ok)
        pushf(std::string("io_uring availability changed (") + (a.io_uring_ok ? "enabled" : "blocked") + " -> " + (b.io_uring_ok ? "enabled" : "blocked") + ")");
    if (a.storage_dev_id != b.storage_dev_id)
        pushf("Storage/cache device changed (" + a.storage_dev_id + " -> " + b.storage_dev_id + ")");
    if (a.cuda_driver_ver != b.cuda_driver_ver || a.cuda_runtime_ver != b.cuda_runtime_ver)
        pushf("CUDA driver/runtime changed (drv " + std::to_string(a.cuda_driver_ver) + "/rt " + std::to_string(a.cuda_runtime_ver) +
              " -> drv " + std::to_string(b.cuda_driver_ver) + "/rt " + std::to_string(b.cuda_runtime_ver) + ")");
    if (a.gpu_count != b.gpu_count)
        pushf("GPU count changed (" + std::to_string(a.gpu_count) + " -> " + std::to_string(b.gpu_count) + ")");
    if (a.p2p_matrix != b.p2p_matrix) {
        const int pa = count_p2p_pairs(a.p2p_matrix), pb = count_p2p_pairs(b.p2p_matrix);
        pushf("P2P topology changed (" + std::to_string(pa) + " pairs [" + a.p2p_matrix + "] -> " +
              std::to_string(pb) + " pairs [" + b.p2p_matrix + "])");
    }
    const size_t ng = std::min(a.gpus.size(), b.gpus.size());
    for (size_t i = 0; i < ng; i++) {
        const auto& ga = a.gpus[i];
        const auto& gb = b.gpus[i];
        const std::string pfx = "GPU " + std::to_string(gb.index) + " (" + gb.name + ") ";
        if (ga.uuid != gb.uuid || ga.name != gb.name)
            pushf(pfx + "identity changed (" + ga.name + "/" + ga.uuid + " -> " + gb.name + "/" + gb.uuid + ")");
        if (ga.pci_bus_id != gb.pci_bus_id)
            pushf(pfx + "PCI slot changed (" + ga.pci_bus_id + " -> " + gb.pci_bus_id + ")");
        if (ga.pcie_gen_max != gb.pcie_gen_max || ga.pcie_width_cur != gb.pcie_width_cur)
            pushf(pfx + "PCIe link changed (Gen" + std::to_string(ga.pcie_gen_max) + " x" + std::to_string(ga.pcie_width_cur) +
                  " -> Gen" + std::to_string(gb.pcie_gen_max) + " x" + std::to_string(gb.pcie_width_cur) + ")");
        if (std::llround(ga.power_limit_w) != std::llround(gb.power_limit_w)) {
            char buf[128];
            snprintf(buf, sizeof buf, "%spower limit changed (%.0f W -> %.0f W)", pfx.c_str(), ga.power_limit_w, gb.power_limit_w);
            pushf(buf);
        }
        if (ga.clock_gr_lock_min_mhz != gb.clock_gr_lock_min_mhz || ga.clock_gr_lock_max_mhz != gb.clock_gr_lock_max_mhz) {
            char buf[160];
            snprintf(buf, sizeof buf, "%sgraphics clock lock changed (%d..%d MHz -> %d..%d MHz)",
                     pfx.c_str(), ga.clock_gr_lock_min_mhz, ga.clock_gr_lock_max_mhz,
                     gb.clock_gr_lock_min_mhz, gb.clock_gr_lock_max_mhz);
            pushf(buf);
        }
        if (ga.nvlink_active_count != gb.nvlink_active_count)
            pushf(pfx + "NVLink active links changed (" + std::to_string(ga.nvlink_active_count) + " -> " + std::to_string(gb.nvlink_active_count) + ")");
    }
    return diffs;
}

// ---- Host / Sysfs / CPU / Storage Discovery Helpers ----
inline std::string read_sysfs_line(const std::string& p) {
    std::ifstream f(p);
    std::string s;
    std::getline(f, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

inline std::vector<int> parse_cpu_range_list(const std::string& s) {
    std::vector<int> out;
    std::istringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        size_t dash = tok.find('-');
        if (dash == std::string::npos) {
            out.push_back(atoi(tok.c_str()));
        } else {
            int a = atoi(tok.substr(0, dash).c_str());
            int b = atoi(tok.substr(dash + 1).c_str());
            for (int x = a; x <= b && x < 4096; x++) out.push_back(x);
        }
    }
    return out;
}

inline bool probe_io_uring_available() {
#if defined(__linux__) && defined(__NR_io_uring_setup)
    struct io_uring_params p{};
    long fd = syscall(__NR_io_uring_setup, 8u, &p);
    if (fd >= 0) {
        close((int)fd);
        return true;
    }
#endif
    return false;
}

inline std::string detect_storage_dev_id(const std::string& dir) {
    std::string probe = dir.empty() ? "." : dir;
    struct stat st{};
    if (stat(probe.c_str(), &st) != 0) {
        const size_t sl = probe.find_last_of('/');
        if (sl != std::string::npos && sl > 0) stat(probe.substr(0, sl).c_str(), &st);
    }
    char buf[64];
    snprintf(buf, sizeof buf, "%u:%u", (unsigned)(st.st_dev >> 8), (unsigned)(st.st_dev & 0xffu));
    return std::string(buf);
}

inline std::string detect_cpu_isa_flags() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    std::string s;
    auto add = [&](const char* nm, bool ok) { if (ok) { if (!s.empty()) s += ","; s += nm; } };
    add("avx2", __builtin_cpu_supports("avx2"));
    add("fma", __builtin_cpu_supports("fma"));
    add("f16c", __builtin_cpu_supports("f16c"));
    add("avx512f", __builtin_cpu_supports("avx512f"));
    add("avx512bw", __builtin_cpu_supports("avx512bw"));
    add("avx512vl", __builtin_cpu_supports("avx512vl"));
    add("avx512bf16", __builtin_cpu_supports("avx512bf16"));
    return s.empty() ? "scalar" : s;
#else
    return "non-x86";
#endif
}

inline void collect_host_fingerprint(HwFingerprint& fp, const std::string& storage_probe_dir) {
    // CPU model from /proc/cpuinfo
    {
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("model name", 0) == 0) {
                size_t c = line.find(':');
                if (c != std::string::npos) {
                    std::string v = line.substr(c + 1);
                    size_t p = v.find_first_not_of(" \t");
                    fp.cpu_model = (p == std::string::npos) ? v : v.substr(p);
                    break;
                }
            }
        }
        if (fp.cpu_model.empty()) fp.cpu_model = "unknown-cpu";
    }
    // Affinity mask + logical/physical/P/E cores
    cpu_set_t aff;
    CPU_ZERO(&aff);
    std::vector<int> allowed;
    if (sched_getaffinity(0, sizeof aff, &aff) == 0) {
        for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, &aff)) allowed.push_back(c);
    }
    if (allowed.empty()) {
        int n = (int)sysconf(_SC_NPROCESSORS_ONLN);
        for (int c = 0; c < std::max(1, n); c++) allowed.push_back(c);
    }
    fp.cpu_logical = (int)allowed.size();
    {
        std::ostringstream hs;
        for (int c : allowed) hs << c << ",";
        fp.affinity_mask_hex = sha256_hex(hs.str()).substr(0, 16);
    }
    std::set<std::pair<int, int>> phys_cores;
    std::set<int> pcore_set, ecore_set;
    for (int c : parse_cpu_range_list(read_sysfs_line("/sys/devices/cpu_core/cpus"))) pcore_set.insert(c);
    for (int c : parse_cpu_range_list(read_sysfs_line("/sys/devices/cpu_atom/cpus"))) ecore_set.insert(c);
    std::set<std::pair<int, int>> p_phys, e_phys;
    for (int c : allowed) {
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::string pkg_s = read_sysfs_line(base + "physical_package_id");
        std::string cid_s = read_sysfs_line(base + "core_id");
        int pkg = pkg_s.empty() ? 0 : atoi(pkg_s.c_str());
        int cid = cid_s.empty() ? c : atoi(cid_s.c_str());
        phys_cores.insert({pkg, cid});
        if (!pcore_set.empty() || !ecore_set.empty()) {
            if (ecore_set.count(c)) e_phys.insert({pkg, cid});
            else p_phys.insert({pkg, cid});
        }
    }
    fp.cpu_physical = std::max(1, (int)phys_cores.size());
    if (!p_phys.empty() || !e_phys.empty()) {
        fp.cpu_pcores = (int)p_phys.size();
        fp.cpu_ecores = (int)e_phys.size();
    } else {
        fp.cpu_pcores = fp.cpu_physical;
        fp.cpu_ecores = 0;
    }
    auto nlist = parse_cpu_range_list(read_sysfs_line("/sys/devices/system/node/online"));
    fp.numa_nodes = std::max(1, (int)nlist.size());
    fp.isa_flags = detect_cpu_isa_flags();

    // Host RAM (/proc/meminfo)
    {
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("MemTotal:", 0) == 0) {
                long long kb = 0;
                if (sscanf(line.c_str() + 9, "%lld", &kb) == 1) fp.ram_total_mib = kb / 1024;
                break;
            }
        }
    }
    struct rlimit rl{};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
        fp.memlock_limit_bytes = (rl.rlim_cur == RLIM_INFINITY) ? -1LL : (long long)rl.rlim_cur;
    }
    fp.io_uring_ok = probe_io_uring_available();
    fp.storage_dev_id = detect_storage_dev_id(storage_probe_dir);
}

// ---- Query locked GPU graphics clock range safely via nvidia-smi (read-only, respects user caps) ----
inline void query_gpu_locked_clocks_readonly(std::vector<GpuFpInfo>& gpus) {
    if (gpus.empty()) return;
    // Read-only nvidia-smi query (never modifies clocks or power!)
    FILE* p = popen("nvidia-smi --query-gpu=pci.bus_id,clocks.max.graphics,clocks.max.memory,power.limit,power.default_limit,persistence_mode,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!p) return;
    std::map<std::string, std::vector<std::string>> rows;
    char line[512];
    while (fgets(line, sizeof line, p)) {
        std::vector<std::string> cols;
        std::istringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            size_t a = tok.find_first_not_of(" \t\r\n");
            size_t b = tok.find_last_not_of(" \t\r\n");
            cols.push_back(a == std::string::npos ? "" : tok.substr(a, b - a + 1));
        }
        if (cols.size() >= 10) {
            std::string bus = cols[0];
            for (auto& ch : bus) ch = (char)toupper((unsigned char)ch);
            // Strip leading 00000000: -> 0000: if needed
            if (bus.size() == 16 && bus.rfind("0000", 0) == 0) bus = bus.substr(4);
            rows[bus] = cols;
        }
    }
    pclose(p);
    for (auto& g : gpus) {
        std::string bus = g.pci_bus_id;
        for (auto& ch : bus) ch = (char)toupper((unsigned char)ch);
        if (bus.size() == 16 && bus.rfind("0000", 0) == 0) bus = bus.substr(4);
        auto it = rows.find(bus);
        if (it == rows.end()) continue;
        const auto& c = it->second;
        if (g.clock_gr_max_mhz <= 0) g.clock_gr_max_mhz = atoi(c[1].c_str());
        if (g.clock_mem_max_mhz <= 0) g.clock_mem_max_mhz = atoi(c[2].c_str());
        if (g.power_limit_w <= 0.0) g.power_limit_w = atof(c[3].c_str());
        if (g.power_default_w <= 0.0) g.power_default_w = atof(c[4].c_str());
        if (g.power_default_w > 0.0 && g.power_limit_w > 0.0 && g.power_limit_w < g.power_default_w - 1.0)
            g.power_cap_active = true;
        if (c[5] == "Enabled" || c[5] == "1") g.persistence_mode = true;
        if (g.pcie_gen_cur <= 0) g.pcie_gen_cur = atoi(c[6].c_str());
        if (g.pcie_gen_max <= 0) g.pcie_gen_max = atoi(c[7].c_str());
        if (g.pcie_width_cur <= 0) g.pcie_width_cur = atoi(c[8].c_str());
        if (g.pcie_width_max <= 0) g.pcie_width_max = atoi(c[9].c_str());
    }
    // Also read locked graphics clock ceiling via nvidia-smi -q -d CLOCK (read-only)
    FILE* p2 = popen("nvidia-smi -q -d CLOCK 2>/dev/null", "r");
    if (!p2) return;
    std::string cur_bus;
    bool in_max = false;
    while (fgets(line, sizeof line, p2)) {
        std::string s(line);
        if (s.rfind("GPU ", 0) == 0) {
            std::string b = s.substr(4);
            size_t e = b.find_first_of(" \r\n");
            if (e != std::string::npos) b = b.substr(0, e);
            for (auto& ch : b) ch = (char)toupper((unsigned char)ch);
            if (b.size() == 16 && b.rfind("0000", 0) == 0) b = b.substr(4);
            cur_bus = b;
            in_max = false;
        } else if (s.find("Max Clocks") != std::string::npos) {
            in_max = true;
        } else if (s.find("Max Customer Boost") != std::string::npos || s.find("SM Clock Samples") != std::string::npos) {
            in_max = false;
        } else if (in_max && s.find("Graphics") != std::string::npos) {
            size_t col = s.find(':');
            if (col != std::string::npos) {
                int mhz = atoi(s.c_str() + col + 1);
                for (auto& g : gpus) {
                    std::string gb = g.pci_bus_id;
                    for (auto& ch : gb) ch = (char)toupper((unsigned char)ch);
                    if (gb.size() == 16 && gb.rfind("0000", 0) == 0) gb = gb.substr(4);
                    if (gb == cur_bus && mhz > 0) g.clock_gr_max_mhz = mhz;
                }
            }
        }
    }
    pclose(p2);
    // Check active systemd/user locked clock via nvidia-smi -q -d PERFORMANCE / CLOCK (Applications Clocks or Locked)
    // Note: on RTX 3090 with -lgc 210,1600, Max Graphics in `clocks.max.graphics` stays 2100 while current clocks never exceed 1600.
    // Querying `nvidia-smi --query-gpu=clocks_event_reasons.applications_clocks_setting` or `clocks.applications.graphics`:
    FILE* p3 = popen("nvidia-smi --query-gpu=pci.bus_id,clocks.applications.graphics --format=csv,noheader,nounits 2>/dev/null", "r");
    if (p3) {
        while (fgets(line, sizeof line, p3)) {
            std::string s(line);
            size_t cm = s.find(',');
            if (cm == std::string::npos) continue;
            std::string bus = s.substr(0, cm);
            std::string val = s.substr(cm + 1);
            for (auto& ch : bus) ch = (char)toupper((unsigned char)ch);
            if (bus.size() == 16 && bus.rfind("0000", 0) == 0) bus = bus.substr(4);
            int mhz = atoi(val.c_str());
            if (mhz > 0) {
                for (auto& g : gpus) {
                    std::string gb = g.pci_bus_id;
                    for (auto& ch : gb) ch = (char)toupper((unsigned char)ch);
                    if (gb.size() == 16 && gb.rfind("0000", 0) == 0) gb = gb.substr(4);
                    if (gb == bus && g.clock_gr_lock_max_mhz <= 0) g.clock_gr_lock_max_mhz = mhz;
                }
            }
        }
        pclose(p3);
    }
}

// ---- Pure-CPU Level 1 Probes (0-AVX, 0% GPU, exact ns & GB/s) ----
inline double probe_pointer_chase_ns(size_t bytes, size_t steps = 2000000) {
    constexpr size_t STRIDE = 64; // 1 cache line
    const size_t n = std::max<size_t>(64, bytes / STRIDE);
    void* raw = nullptr;
    if (posix_memalign(&raw, 4096, n * STRIDE) != 0 || !raw) return 0.0;
    if (bytes >= (4ULL << 20)) (void)madvise(raw, n * STRIDE, MADV_HUGEPAGE);
    uint32_t* arr = (uint32_t*)raw;
    // Sattolo single-cycle permutation so every step is a dependent pointer dereference
    std::vector<uint32_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0u);
    uint64_t rng = 0x9e3779b97f4a7c15ull ^ (uint64_t)n;
    for (size_t i = n - 1; i > 0; i--) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        size_t j = (size_t)((rng * 0x2545f4914f6cdd1dull) % i);
        std::swap(perm[i], perm[j]);
    }
    for (size_t i = 0; i < n; i++) arr[i * (STRIDE / 4)] = perm[i];
    // Warm up
    volatile uint32_t idx = 0;
    for (size_t i = 0; i < std::min<size_t>(n * 2, 100000); i++) idx = arr[(size_t)idx * (STRIDE / 4)];
    auto t0 = std::chrono::steady_clock::now();
    uint32_t cur = idx;
    for (size_t i = 0; i < steps; i++) cur = arr[(size_t)cur * (STRIDE / 4)];
    auto t1 = std::chrono::steady_clock::now();
    idx = cur;
    (void)idx;
    free(raw);
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return ns / (double)steps;
}

inline void probe_cpu_metrics(const HwFingerprint& fp, CpuMetrics& out) {
    // 1. Sysfs L3 domain sum
    cpu_set_t aff;
    CPU_ZERO(&aff);
    std::vector<int> allowed;
    if (sched_getaffinity(0, sizeof aff, &aff) == 0) {
        for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, &aff)) allowed.push_back(c);
    }
    if (allowed.empty()) for (int c = 0; c < std::max(1, fp.cpu_logical); c++) allowed.push_back(c);

    std::set<std::string> seen_l3;
    long long l3_kb_sum = 0;
    for (int c : allowed) {
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/";
        std::string sl = read_sysfs_line(base + "shared_cpu_list");
        std::string sz = read_sysfs_line(base + "size");
        if (sl.empty() || sz.empty() || !seen_l3.insert(sl).second) continue;
        long long v = atoll(sz.c_str());
        char suf = sz.back();
        if (suf == 'M' || suf == 'm') v *= 1024;
        else if (suf == 'G' || suf == 'g') v *= 1024 * 1024;
        l3_kb_sum += v;
    }
    out.l3_domains = std::max(1, (int)seen_l3.size());
    out.l3_sysfs_mib = (int)(l3_kb_sum / 1024);
    out.l3_flat_vm = (out.l3_domains == 1 && fp.cpu_physical >= 12 && out.l3_sysfs_mib > 0 && out.l3_sysfs_mib <= 32);

    // 2. Pointer-chase latency ladder (L1, L2, L3, DRAM)
    out.l1_lat_ns = probe_pointer_chase_ns(16ULL << 10, 4000000);
    out.l2_lat_ns = probe_pointer_chase_ns(256ULL << 10, 2000000);
    const size_t l3_probe_lat_b = (size_t)std::clamp(out.l3_sysfs_mib > 0 ? out.l3_sysfs_mib / std::max(1, out.l3_domains) : 16, 4, 48) * (512ULL << 10);
    out.l3_lat_ns = probe_pointer_chase_ns(l3_probe_lat_b, 1000000);
    out.dram_lat_ns = probe_pointer_chase_ns(256ULL << 20, 400000);

    // 3. Persistent-barrier 0-AVX DRAM bandwidth thread sweep + L3 knee probe (512 MiB THP buffer)
    const size_t BUF_B = 512ULL << 20;
    void* raw = mmap(nullptr, BUF_B, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return;
    (void)madvise(raw, BUF_B, MADV_HUGEPAGE);
    // Touch pages parallel across threads for clean NUMA first-touch
    const int max_t = std::clamp(fp.cpu_physical, 1, 64);
    // Persistent CPU-pinned barrier pool with PER-THREAD timing (immune to VM vCPU preemption & spans ALL CCDs!)
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> ready{0}, done{0};
    std::atomic<bool> quit{false};
    std::atomic<uint64_t> sink{0};
    int cur_nt = max_t, cur_iters = 1;
    size_t cur_sz = BUF_B;
    std::vector<double> tbw((size_t)max_t, 0.0);
    std::vector<std::thread> pool;
    pool.reserve(max_t);
    for (int t = 0; t < max_t; t++) {
        int cpu_id = allowed[(size_t)t % allowed.size()];
        pool.emplace_back([&, t, cpu_id]() {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            if (cpu_id >= 0 && cpu_id < CPU_SETSIZE) {
                CPU_SET(cpu_id, &cs);
                (void)pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
            }
            // First-touch own slice of BUF_B on pinned core/NUMA domain
            size_t a = (BUF_B * (size_t)t) / (size_t)max_t;
            size_t b = (BUF_B * (size_t)(t + 1)) / (size_t)max_t;
            memset((uint8_t*)raw + a, (int)(t & 0xff), b - a);
            ready.fetch_add(1, std::memory_order_release);
            uint64_t seen = 0;
            while (true) {
                uint64_t ep = epoch.load(std::memory_order_acquire);
                while (ep == seen && !quit.load(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64)
                    asm volatile("pause" ::: "memory");
#endif
                    ep = epoch.load(std::memory_order_acquire);
                }
                if (quit.load(std::memory_order_relaxed)) break;
                seen = ep;
                const int nt = cur_nt;
                if (t < nt) {
                    const size_t chunk = (cur_sz / (size_t)nt) & ~(size_t)511;
                    const uint64_t* base = (const uint64_t*)((const uint8_t*)raw + (size_t)t * chunk);
                    const size_t nw = chunk / 8;
                    const int iters = cur_iters;
                    auto t0 = std::chrono::steady_clock::now();
                    uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
                    for (int it = 0; it < iters; it++) {
                        for (size_t i = 0; i + 3 < nw; i += 4) {
                            acc0 += base[i];
                            acc1 += base[i + 1];
                            acc2 += base[i + 2];
                            acc3 += base[i + 3];
                        }
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    sink.fetch_xor(acc0 ^ acc1 ^ acc2 ^ acc3, std::memory_order_relaxed);
                    double sec = std::chrono::duration<double>(t1 - t0).count();
                    tbw[t] = sec > 1e-6 ? ((double)chunk * (double)iters / 1e9) / sec : 0.0;
                    done.fetch_add(1, std::memory_order_release);
                }
            }
        });
    }
    while (ready.load(std::memory_order_acquire) < max_t) std::this_thread::yield();

    auto measure_stream_gbs = [&](int nt, size_t sz, int iters) -> double {
        cur_nt = nt;
        cur_sz = sz;
        cur_iters = iters;
        done.store(0, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < nt) {}
        std::vector<double> v(tbw.begin(), tbw.begin() + nt);
        std::sort(v.begin(), v.end());
        return v[v.size() / 2] * (double)nt;
    };

    // Sweep thread counts (median of 3 reps after 1 warmup -> rock-steady DDR bandwidth curve)
    std::vector<int> cands = {1, 2, 4, 8, 12, 16, 20, 24, 27, 32, 40, 48, 64};
    std::vector<int> sweep;
    for (int c : cands) if (c <= max_t) sweep.push_back(c);
    if (sweep.empty() || sweep.back() != max_t) sweep.push_back(max_t);
    out.dram_bw_curve.clear();
    double best_bw = 0.0;
    int best_t = max_t;
    for (int nt : sweep) {
        (void)measure_stream_gbs(nt, BUF_B, 1); // warmup
        double v[3] = {measure_stream_gbs(nt, BUF_B, 2), measure_stream_gbs(nt, BUF_B, 2), measure_stream_gbs(nt, BUF_B, 2)};
        std::sort(v, v + 3);
        double bw = v[1];
        out.dram_bw_curve.push_back({nt, bw});
        if (bw > best_bw * 1.01) { best_bw = bw; best_t = nt; }
    }
    out.dram_peak_gbs = best_bw;
    out.dram_optimal_threads = best_t;
    out.dram_full_lane_gbs = out.dram_bw_curve.empty() ? best_bw : out.dram_bw_curve.back().gbs;

    // L3 working-set knee probe on ALL physical cores so EVERY CCD's L3 slice is spanned (fixes flat-VM EPYC/Xeon!)
    // Warmup + 3-rep median per-thread BW cleanly separates L3 (~800 GB/s) from DRAM (~140 GB/s) with zero VM preemption jitter.
    auto med3_stream = [&](int nt, size_t sz, int iters) -> double {
        (void)measure_stream_gbs(nt, sz, std::max(1, iters / 2)); // warm into cache
        double v[3] = {measure_stream_gbs(nt, sz, iters), measure_stream_gbs(nt, sz, iters), measure_stream_gbs(nt, sz, iters)};
        std::sort(v, v + 3);
        return v[1];
    };
    const int l3_nt = max_t;
    double dram_ref = std::max(1.0, med3_stream(l3_nt, 512ULL << 20, 4));
    // Skip working sets <= ~0.75 MiB/core (those fit inside per-core L2!) when estimating pure L3 bandwidth plateau
    const int l2_guard_mb = std::max(16, (l3_nt * 3) / 4);
    const int sizes_mb[] = {16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384};
    constexpr int NSZ = (int)(sizeof(sizes_mb) / sizeof(sizes_mb[0]));
    double bws[NSZ] = {};
    double peak_l3_bw = 0.0;
    for (int i = 0; i < NSZ; i++) {
        int smb = sizes_mb[i];
        int iters = std::max(4, 2048 / smb);
        bws[i] = med3_stream(l3_nt, (size_t)smb << 20, iters);
        if (smb > l2_guard_mb && bws[i] > peak_l3_bw) peak_l3_bw = bws[i];
    }
    if (peak_l3_bw <= 0.0) peak_l3_bw = bws[0];
    out.l3_bw_gbs = peak_l3_bw;
    int knee_mb = out.l3_sysfs_mib > 0 ? out.l3_sysfs_mib : 32;
    if (peak_l3_bw > dram_ref * 1.40) {
        // Halfway between DRAM floor and L3 plateau cleanly nails the exact cliff (e.g. 192->224 MiB on 6-CCD EPYC!)
        // Scan all sizes without premature single-point early break so a transient dip at 32 MiB never hides 48..192 MiB.
        const double thresh = dram_ref + 0.48 * (peak_l3_bw - dram_ref);
        int consec_below = 0;
        for (int i = 0; i < NSZ; i++) {
            if (bws[i] >= thresh) {
                knee_mb = sizes_mb[i];
                consec_below = 0;
            } else if (sizes_mb[i] > l2_guard_mb) {
                if (++consec_below >= 2) break;
            }
        }
    }
    out.l3_probed_mib = knee_mb;
    out.l3_effective_mib = out.l3_flat_vm ? std::max(out.l3_sysfs_mib, out.l3_probed_mib)
                                          : (out.l3_sysfs_mib > 0 ? out.l3_sysfs_mib : out.l3_probed_mib);
    quit.store(true, std::memory_order_release);
    epoch.fetch_add(1, std::memory_order_release);
    for (auto& th : pool) th.join();
    munmap(raw, BUF_B);
}

// ---- Pure-Host Storage Level 1 Probe (O_DIRECT seq + random 4K/16K QD=1 & QD=128) ----
inline void probe_storage_metrics(const HwFingerprint& fp, const std::string& dir, StorageMetrics& out) {
    out.io_uring_ok = fp.io_uring_ok;
    if (dir.empty()) return;
    ensure_dir_p(dir);
    const std::string fpath = dir + "/.qe_hwprobe_io_" + std::to_string((long)getpid()) + ".tmp";
    constexpr size_t FILE_B = 64ULL << 20; // 64 MiB aligned temp probe file
    int wfd = open(fpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (wfd < 0) return;
    {
        std::vector<uint8_t> blk(4ULL << 20, 0x5au);
        for (size_t off = 0; off < FILE_B; off += blk.size()) {
            if (write(wfd, blk.data(), blk.size()) != (ssize_t)blk.size()) { close(wfd); unlink(fpath.c_str()); return; }
        }
        (void)fsync(wfd);
        (void)posix_fadvise(wfd, 0, (off_t)FILE_B, POSIX_FADV_DONTNEED);
    }
    close(wfd);

    int rfd = open(fpath.c_str(), O_RDONLY | O_DIRECT);
    const bool direct_ok = (rfd >= 0);
    if (!direct_ok) rfd = open(fpath.c_str(), O_RDONLY);
    if (rfd < 0) { unlink(fpath.c_str()); return; }

    // 1. Sequential read (4 MiB aligned blocks)
    {
        void* buf = nullptr;
        if (posix_memalign(&buf, 4096, 4ULL << 20) == 0 && buf) {
            auto t0 = std::chrono::steady_clock::now();
            size_t got = 0;
            for (size_t off = 0; off < FILE_B; off += (4ULL << 20)) {
                ssize_t r = pread(rfd, buf, 4ULL << 20, (off_t)off);
                if (r > 0) got += (size_t)r;
            }
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            if (sec > 1e-6) out.seq_read_mbs = ((double)got / 1e6) / sec;
            free(buf);
        }
    }

    // 2. Random 4K QD=1 latency & IOPS
    {
        void* buf = nullptr;
        if (posix_memalign(&buf, 4096, 4096) == 0 && buf) {
            const int N = 512;
            const size_t nblk = FILE_B / 4096;
            uint64_t rng = 0x123456789abcdef1ull;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < N; i++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                off_t off = (off_t)((rng % nblk) * 4096ULL);
                if (pread(rfd, buf, 4096, off) < 0) break;
            }
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            if (sec > 1e-6) {
                out.rand4k_qd1_iops = (double)N / sec;
                out.rand4k_qd1_lat_us = (sec * 1e6) / (double)N;
            }
            free(buf);
        }
    }

    // 3. Multi-thread random 4K & 16K sweep (models concurrent Engram I/O)
    auto bench_rand_mt = [&](int nt, size_t bs, int total_ops) -> std::pair<double, double> {
        std::atomic<int> ready{0}, go{0};
        const int per_t = std::max(32, total_ops / nt);
        const size_t nblk = FILE_B / bs;
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; t++) {
            ths.emplace_back([&, t]() {
                void* buf = nullptr;
                if (posix_memalign(&buf, 4096, bs) != 0 || !buf) { ready.fetch_add(1); return; }
                uint64_t rng = 0x9e3779b97f4a7c15ull ^ ((uint64_t)(t + 1) * 0xbf58476d1ce4e5b9ull);
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}
                for (int i = 0; i < per_t; i++) {
                    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                    off_t off = (off_t)((rng % nblk) * bs);
                    if (pread(rfd, buf, bs, off) < 0) break;
                }
                free(buf);
            });
        }
        while (ready.load(std::memory_order_acquire) < nt) std::this_thread::yield();
        auto t0 = std::chrono::steady_clock::now();
        go.store(1, std::memory_order_release);
        for (auto& th : ths) th.join();
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double iops = sec > 1e-6 ? ((double)per_t * (double)nt) / sec : 0.0;
        double mbs = (iops * (double)bs) / 1e6;
        return {iops, mbs};
    };

    const int tcands[] = {2, 4, 8};
    double best_16k_mbs = 0.0;
    int best_nt = 8;
    for (int nt : tcands) {
        if (nt > std::max(2, fp.cpu_logical)) continue;
        auto [iops16, mbs16] = bench_rand_mt(nt, 16384, 2048);
        if (mbs16 > best_16k_mbs * 1.05) {
            best_16k_mbs = mbs16;
            out.rand16k_qd128_iops = iops16;
            out.rand16k_qd128_mbs = mbs16;
            best_nt = nt;
        }
    }
    auto [iops4, mbs4] = bench_rand_mt(best_nt, 4096, 2048);
    out.rand4k_qd128_iops = iops4;
    out.rand4k_qd128_mbs = mbs4;
    out.optimal_uring_threads = direct_ok ? std::clamp(best_nt, 2, 8) : std::min(8, std::max(2, fp.cpu_logical / 4));
    // Higher IOPS NVMe benefits from deeper io_uring queues; slower SATA/HDD caps at 32-64
    out.optimal_uring_qd = (!direct_ok || out.rand4k_qd128_iops >= 40000.0) ? 128
                         : (out.rand4k_qd128_iops >= 10000.0 ? 64 : 32);

    close(rfd);
    unlink(fpath.c_str());
}

// ---- JSON Serialization & Deserialization (qe-hwprofile-1) ----
inline std::string serialize_hw_profile(const HwProfile& p) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(3);
    auto arr_d = [&](const std::vector<double>& v) {
        ss << "[";
        for (size_t i = 0; i < v.size(); i++) ss << (i ? ", " : "") << v[i];
        ss << "]";
    };
    ss << "{\n";
    ss << "  \"schema\": \"" << json_esc(p.schema) << "\",\n";
    ss << "  \"created_utc\": \"" << json_esc(p.created_utc) << "\",\n";
    ss << "  \"probe_duration_s\": " << p.probe_duration_s << ",\n";
    ss << "  \"fp_sha256\": \"" << json_esc(p.fp_sha256) << "\",\n";
    ss << "  \"fingerprint\": {\n";
    ss << "    \"cpu_model\": \"" << json_esc(p.fp.cpu_model) << "\",\n";
    ss << "    \"cpu_logical\": " << p.fp.cpu_logical << ",\n";
    ss << "    \"cpu_physical\": " << p.fp.cpu_physical << ",\n";
    ss << "    \"cpu_pcores\": " << p.fp.cpu_pcores << ",\n";
    ss << "    \"cpu_ecores\": " << p.fp.cpu_ecores << ",\n";
    ss << "    \"numa_nodes\": " << p.fp.numa_nodes << ",\n";
    ss << "    \"affinity_mask_hex\": \"" << json_esc(p.fp.affinity_mask_hex) << "\",\n";
    ss << "    \"isa_flags\": \"" << json_esc(p.fp.isa_flags) << "\",\n";
    ss << "    \"ram_total_mib\": " << p.fp.ram_total_mib << ",\n";
    ss << "    \"memlock_limit_bytes\": " << p.fp.memlock_limit_bytes << ",\n";
    ss << "    \"io_uring_ok\": " << (p.fp.io_uring_ok ? "true" : "false") << ",\n";
    ss << "    \"cuda_driver_ver\": " << p.fp.cuda_driver_ver << ",\n";
    ss << "    \"cuda_runtime_ver\": " << p.fp.cuda_runtime_ver << ",\n";
    ss << "    \"gpu_count\": " << p.fp.gpu_count << ",\n";
    ss << "    \"p2p_matrix\": \"" << json_esc(p.fp.p2p_matrix) << "\",\n";
    ss << "    \"storage_dev_id\": \"" << json_esc(p.fp.storage_dev_id) << "\",\n";
    ss << "    \"gpus\": [\n";
    for (size_t i = 0; i < p.fp.gpus.size(); i++) {
        const auto& g = p.fp.gpus[i];
        ss << "      {\"index\": " << g.index << ", \"uuid\": \"" << json_esc(g.uuid)
           << "\", \"name\": \"" << json_esc(g.name) << "\", \"pci_bus_id\": \"" << json_esc(g.pci_bus_id)
           << "\", \"sm_major\": " << g.sm_major << ", \"sm_minor\": " << g.sm_minor
           << ", \"sm_count\": " << g.sm_count << ", \"vram_total_mib\": " << g.vram_total_mib
           << ", \"l2_bytes\": " << g.l2_bytes << ", \"smem_per_sm_bytes\": " << g.smem_per_sm_bytes
           << ", \"pcie_gen_max\": " << g.pcie_gen_max << ", \"pcie_gen_cur\": " << g.pcie_gen_cur
           << ", \"pcie_width_max\": " << g.pcie_width_max << ", \"pcie_width_cur\": " << g.pcie_width_cur
           << ", \"power_limit_w\": " << g.power_limit_w << ", \"power_default_w\": " << g.power_default_w
           << ", \"power_cap_active\": " << (g.power_cap_active ? "true" : "false")
           << ", \"clock_gr_lock_min_mhz\": " << g.clock_gr_lock_min_mhz
           << ", \"clock_gr_lock_max_mhz\": " << g.clock_gr_lock_max_mhz
           << ", \"clock_gr_max_mhz\": " << g.clock_gr_max_mhz
           << ", \"clock_mem_max_mhz\": " << g.clock_mem_max_mhz
           << ", \"persistence_mode\": " << (g.persistence_mode ? "true" : "false")
           << ", \"nvlink_active_count\": " << g.nvlink_active_count << "}"
           << (i + 1 < p.fp.gpus.size() ? "," : "") << "\n";
    }
    ss << "    ]\n  },\n";
    ss << "  \"cpu\": {\n";
    ss << "    \"l3_sysfs_mib\": " << p.cpu.l3_sysfs_mib << ",\n";
    ss << "    \"l3_probed_mib\": " << p.cpu.l3_probed_mib << ",\n";
    ss << "    \"l3_effective_mib\": " << p.cpu.l3_effective_mib << ",\n";
    ss << "    \"l3_domains\": " << p.cpu.l3_domains << ",\n";
    ss << "    \"l3_flat_vm\": " << (p.cpu.l3_flat_vm ? "true" : "false") << ",\n";
    ss << "    \"l1_lat_ns\": " << p.cpu.l1_lat_ns << ",\n";
    ss << "    \"l2_lat_ns\": " << p.cpu.l2_lat_ns << ",\n";
    ss << "    \"l3_lat_ns\": " << p.cpu.l3_lat_ns << ",\n";
    ss << "    \"dram_lat_ns\": " << p.cpu.dram_lat_ns << ",\n";
    ss << "    \"l3_bw_gbs\": " << p.cpu.l3_bw_gbs << ",\n";
    ss << "    \"dram_peak_gbs\": " << p.cpu.dram_peak_gbs << ",\n";
    ss << "    \"dram_optimal_threads\": " << p.cpu.dram_optimal_threads << ",\n";
    ss << "    \"dram_full_lane_gbs\": " << p.cpu.dram_full_lane_gbs << ",\n";
    ss << "    \"dram_bw_curve\": [";
    for (size_t i = 0; i < p.cpu.dram_bw_curve.size(); i++) {
        ss << (i ? ", " : "") << "{\"threads\": " << p.cpu.dram_bw_curve[i].threads
           << ", \"gbs\": " << p.cpu.dram_bw_curve[i].gbs << "}";
    }
    ss << "]\n  },\n";
    ss << "  \"gpus\": [\n";
    for (size_t i = 0; i < p.gpus.size(); i++) {
        const auto& g = p.gpus[i];
        ss << "    {\"index\": " << g.index << ", \"hbm_read_gbs\": " << g.hbm_read_gbs
           << ", \"hbm_write_gbs\": " << g.hbm_write_gbs << ", \"hbm_copy_gbs\": " << g.hbm_copy_gbs
           << ", \"l2_read_gbs\": " << g.l2_read_gbs << ", \"tc_bf16_tflops\": " << g.tc_bf16_tflops
           << ", \"tc_fp16_tflops\": " << g.tc_fp16_tflops << ", \"tc_int8_tops\": " << g.tc_int8_tops
           << ", \"kernel_launch_us\": " << g.kernel_launch_us << ", \"graph_launch_us\": " << g.graph_launch_us
           << ", \"temp_idle_c\": " << g.temp_idle_c << ", \"temp_peak_probe_c\": " << g.temp_peak_probe_c
           << ", \"pwr_peak_probe_w\": " << g.pwr_peak_probe_w
           << ", \"clock_gr_peak_probe_mhz\": " << g.clock_gr_peak_probe_mhz << "}"
           << (i + 1 < p.gpus.size() ? "," : "") << "\n";
    }
    ss << "  ],\n";
    ss << "  \"interconnect\": {\n";
    ss << "    \"p2p_ok_all\": " << (p.interconnect.p2p_ok_all ? "true" : "false") << ",\n";
    ss << "    \"p2p_pair_count\": " << p.interconnect.p2p_pair_count << ",\n";
    ss << "    \"pcie_h2d_solo_gbs\": "; arr_d(p.interconnect.pcie_h2d_solo_gbs); ss << ",\n";
    ss << "    \"pcie_d2h_solo_gbs\": "; arr_d(p.interconnect.pcie_d2h_solo_gbs); ss << ",\n";
    ss << "    \"pcie_h2d_simul_idle_gbs\": "; arr_d(p.interconnect.pcie_h2d_simul_idle_gbs); ss << ",\n";
    ss << "    \"pcie_d2h_simul_idle_gbs\": "; arr_d(p.interconnect.pcie_d2h_simul_idle_gbs); ss << ",\n";
    ss << "    \"pcie_h2d_simul_loaded_gbs\": "; arr_d(p.interconnect.pcie_h2d_simul_loaded_gbs); ss << ",\n";
    ss << "    \"pcie_d2h_simul_loaded_gbs\": "; arr_d(p.interconnect.pcie_d2h_simul_loaded_gbs); ss << ",\n";
    ss << "    \"pcie_h2d_asym_ratio\": " << p.interconnect.pcie_h2d_asym_ratio << ",\n";
    ss << "    \"pcie_nbio_contention_ratio\": " << p.interconnect.pcie_nbio_contention_ratio << ",\n";
    ss << "    \"p2p_dma_mean_gbs\": " << p.interconnect.p2p_dma_mean_gbs << ",\n";
    ss << "    \"p2p_sm_push_mean_gbs\": " << p.interconnect.p2p_sm_push_mean_gbs << ",\n";
    ss << "    \"p2p_sm_pull_mean_gbs\": " << p.interconnect.p2p_sm_pull_mean_gbs << ",\n";
    ss << "    \"p2p_lat_mean_us\": " << p.interconnect.p2p_lat_mean_us << ",\n";
    ss << "    \"ring_p2p_idle_us\": " << p.interconnect.ring_p2p_idle_us << ",\n";
    ss << "    \"ring_host_idle_us\": " << p.interconnect.ring_host_idle_us << ",\n";
    ss << "    \"ring_p2p_loaded_us\": " << p.interconnect.ring_p2p_loaded_us << ",\n";
    ss << "    \"ring_host_loaded_us\": " << p.interconnect.ring_host_loaded_us << "\n";
    ss << "  },\n";
    ss << "  \"storage\": {\n";
    ss << "    \"io_uring_ok\": " << (p.storage.io_uring_ok ? "true" : "false") << ",\n";
    ss << "    \"seq_read_mbs\": " << p.storage.seq_read_mbs << ",\n";
    ss << "    \"rand4k_qd1_iops\": " << p.storage.rand4k_qd1_iops << ",\n";
    ss << "    \"rand4k_qd1_lat_us\": " << p.storage.rand4k_qd1_lat_us << ",\n";
    ss << "    \"rand4k_qd128_iops\": " << p.storage.rand4k_qd128_iops << ",\n";
    ss << "    \"rand4k_qd128_mbs\": " << p.storage.rand4k_qd128_mbs << ",\n";
    ss << "    \"rand16k_qd128_iops\": " << p.storage.rand16k_qd128_iops << ",\n";
    ss << "    \"rand16k_qd128_mbs\": " << p.storage.rand16k_qd128_mbs << ",\n";
    ss << "    \"optimal_uring_threads\": " << p.storage.optimal_uring_threads << ",\n";
    ss << "    \"optimal_uring_qd\": " << p.storage.optimal_uring_qd << "\n";
    ss << "  }\n}\n";
    return ss.str();
}

inline bool parse_hw_profile(const std::string& raw, HwProfile& p) {
    try {
        Json j = Json::parse(raw);
        if (!j.has("schema") || j["schema"].str != HW_PROFILE_SCHEMA) return false;
        auto sget = [](const Json& o, const char* k, const std::string& def = "") { return o.has(k) ? o[k].str : def; };
        auto iget = [](const Json& o, const char* k, long long def = 0) { return o.has(k) ? o[k].i() : def; };
        auto dget = [](const Json& o, const char* k, double def = 0.0) { return o.has(k) ? o[k].f() : def; };
        auto bget = [](const Json& o, const char* k, bool def = false) { return o.has(k) ? o[k].b : def; };
        auto vget = [](const Json& o, const char* k) {
            std::vector<double> r;
            if (o.has(k)) for (const auto& e : o[k].arr) r.push_back(e.f());
            return r;
        };
        p = HwProfile{};
        p.schema = sget(j, "schema", HW_PROFILE_SCHEMA);
        p.created_utc = sget(j, "created_utc");
        p.probe_duration_s = dget(j, "probe_duration_s");
        p.fp_sha256 = sget(j, "fp_sha256");

        const Json& jf = j["fingerprint"];
        p.fp.cpu_model = sget(jf, "cpu_model");
        p.fp.cpu_logical = (int)iget(jf, "cpu_logical");
        p.fp.cpu_physical = (int)iget(jf, "cpu_physical");
        p.fp.cpu_pcores = (int)iget(jf, "cpu_pcores");
        p.fp.cpu_ecores = (int)iget(jf, "cpu_ecores");
        p.fp.numa_nodes = (int)iget(jf, "numa_nodes", 1);
        p.fp.affinity_mask_hex = sget(jf, "affinity_mask_hex");
        p.fp.isa_flags = sget(jf, "isa_flags");
        p.fp.ram_total_mib = iget(jf, "ram_total_mib");
        p.fp.memlock_limit_bytes = iget(jf, "memlock_limit_bytes");
        p.fp.io_uring_ok = bget(jf, "io_uring_ok");
        p.fp.cuda_driver_ver = (int)iget(jf, "cuda_driver_ver");
        p.fp.cuda_runtime_ver = (int)iget(jf, "cuda_runtime_ver");
        p.fp.gpu_count = (int)iget(jf, "gpu_count");
        p.fp.p2p_matrix = sget(jf, "p2p_matrix");
        p.fp.storage_dev_id = sget(jf, "storage_dev_id");
        if (jf.has("gpus")) {
            for (const auto& jg : jf["gpus"].arr) {
                GpuFpInfo g;
                g.index = (int)iget(jg, "index");
                g.uuid = sget(jg, "uuid");
                g.name = sget(jg, "name");
                g.pci_bus_id = sget(jg, "pci_bus_id");
                g.sm_major = (int)iget(jg, "sm_major");
                g.sm_minor = (int)iget(jg, "sm_minor");
                g.sm_count = (int)iget(jg, "sm_count");
                g.vram_total_mib = iget(jg, "vram_total_mib");
                g.l2_bytes = iget(jg, "l2_bytes");
                g.smem_per_sm_bytes = iget(jg, "smem_per_sm_bytes");
                g.pcie_gen_max = (int)iget(jg, "pcie_gen_max");
                g.pcie_gen_cur = (int)iget(jg, "pcie_gen_cur");
                g.pcie_width_max = (int)iget(jg, "pcie_width_max");
                g.pcie_width_cur = (int)iget(jg, "pcie_width_cur");
                g.power_limit_w = dget(jg, "power_limit_w");
                g.power_default_w = dget(jg, "power_default_w");
                g.power_cap_active = bget(jg, "power_cap_active");
                g.clock_gr_lock_min_mhz = (int)iget(jg, "clock_gr_lock_min_mhz");
                g.clock_gr_lock_max_mhz = (int)iget(jg, "clock_gr_lock_max_mhz");
                g.clock_gr_max_mhz = (int)iget(jg, "clock_gr_max_mhz");
                g.clock_mem_max_mhz = (int)iget(jg, "clock_mem_max_mhz");
                g.persistence_mode = bget(jg, "persistence_mode");
                g.nvlink_active_count = (int)iget(jg, "nvlink_active_count");
                p.fp.gpus.push_back(std::move(g));
            }
        }
        const Json& jc = j["cpu"];
        p.cpu.l3_sysfs_mib = (int)iget(jc, "l3_sysfs_mib");
        p.cpu.l3_probed_mib = (int)iget(jc, "l3_probed_mib");
        p.cpu.l3_effective_mib = (int)iget(jc, "l3_effective_mib");
        p.cpu.l3_domains = (int)iget(jc, "l3_domains", 1);
        p.cpu.l3_flat_vm = bget(jc, "l3_flat_vm");
        p.cpu.l1_lat_ns = dget(jc, "l1_lat_ns");
        p.cpu.l2_lat_ns = dget(jc, "l2_lat_ns");
        p.cpu.l3_lat_ns = dget(jc, "l3_lat_ns");
        p.cpu.dram_lat_ns = dget(jc, "dram_lat_ns");
        p.cpu.l3_bw_gbs = dget(jc, "l3_bw_gbs");
        p.cpu.dram_peak_gbs = dget(jc, "dram_peak_gbs");
        p.cpu.dram_optimal_threads = (int)iget(jc, "dram_optimal_threads");
        p.cpu.dram_full_lane_gbs = dget(jc, "dram_full_lane_gbs");
        if (jc.has("dram_bw_curve")) {
            for (const auto& pt : jc["dram_bw_curve"].arr)
                p.cpu.dram_bw_curve.push_back({(int)iget(pt, "threads"), dget(pt, "gbs")});
        }
        if (j.has("gpus")) {
            for (const auto& jg : j["gpus"].arr) {
                GpuMetrics gm;
                gm.index = (int)iget(jg, "index");
                gm.hbm_read_gbs = dget(jg, "hbm_read_gbs");
                gm.hbm_write_gbs = dget(jg, "hbm_write_gbs");
                gm.hbm_copy_gbs = dget(jg, "hbm_copy_gbs");
                gm.l2_read_gbs = dget(jg, "l2_read_gbs");
                gm.tc_bf16_tflops = dget(jg, "tc_bf16_tflops");
                gm.tc_fp16_tflops = dget(jg, "tc_fp16_tflops");
                gm.tc_int8_tops = dget(jg, "tc_int8_tops");
                gm.kernel_launch_us = dget(jg, "kernel_launch_us");
                gm.graph_launch_us = dget(jg, "graph_launch_us");
                gm.temp_idle_c = dget(jg, "temp_idle_c");
                gm.temp_peak_probe_c = dget(jg, "temp_peak_probe_c");
                gm.pwr_peak_probe_w = dget(jg, "pwr_peak_probe_w");
                gm.clock_gr_peak_probe_mhz = (int)iget(jg, "clock_gr_peak_probe_mhz");
                p.gpus.push_back(gm);
            }
        }
        const Json& ji = j["interconnect"];
        p.interconnect.p2p_ok_all = bget(ji, "p2p_ok_all");
        p.interconnect.p2p_pair_count = (int)iget(ji, "p2p_pair_count");
        p.interconnect.pcie_h2d_solo_gbs = vget(ji, "pcie_h2d_solo_gbs");
        p.interconnect.pcie_d2h_solo_gbs = vget(ji, "pcie_d2h_solo_gbs");
        p.interconnect.pcie_h2d_simul_idle_gbs = vget(ji, "pcie_h2d_simul_idle_gbs");
        p.interconnect.pcie_d2h_simul_idle_gbs = vget(ji, "pcie_d2h_simul_idle_gbs");
        p.interconnect.pcie_h2d_simul_loaded_gbs = vget(ji, "pcie_h2d_simul_loaded_gbs");
        p.interconnect.pcie_d2h_simul_loaded_gbs = vget(ji, "pcie_d2h_simul_loaded_gbs");
        p.interconnect.pcie_h2d_asym_ratio = dget(ji, "pcie_h2d_asym_ratio", 1.0);
        p.interconnect.pcie_nbio_contention_ratio = dget(ji, "pcie_nbio_contention_ratio", 1.0);
        p.interconnect.p2p_dma_mean_gbs = dget(ji, "p2p_dma_mean_gbs");
        p.interconnect.p2p_sm_push_mean_gbs = dget(ji, "p2p_sm_push_mean_gbs");
        p.interconnect.p2p_sm_pull_mean_gbs = dget(ji, "p2p_sm_pull_mean_gbs");
        p.interconnect.p2p_lat_mean_us = dget(ji, "p2p_lat_mean_us");
        p.interconnect.ring_p2p_idle_us = dget(ji, "ring_p2p_idle_us");
        p.interconnect.ring_host_idle_us = dget(ji, "ring_host_idle_us");
        p.interconnect.ring_p2p_loaded_us = dget(ji, "ring_p2p_loaded_us");
        p.interconnect.ring_host_loaded_us = dget(ji, "ring_host_loaded_us");

        const Json& js = j["storage"];
        p.storage.io_uring_ok = bget(js, "io_uring_ok");
        p.storage.seq_read_mbs = dget(js, "seq_read_mbs");
        p.storage.rand4k_qd1_iops = dget(js, "rand4k_qd1_iops");
        p.storage.rand4k_qd1_lat_us = dget(js, "rand4k_qd1_lat_us");
        p.storage.rand4k_qd128_iops = dget(js, "rand4k_qd128_iops");
        p.storage.rand4k_qd128_mbs = dget(js, "rand4k_qd128_mbs");
        p.storage.rand16k_qd128_iops = dget(js, "rand16k_qd128_iops");
        p.storage.rand16k_qd128_mbs = dget(js, "rand16k_qd128_mbs");
        p.storage.optimal_uring_threads = (int)iget(js, "optimal_uring_threads", 8);
        p.storage.optimal_uring_qd = (int)iget(js, "optimal_uring_qd", 128);
        p.valid = true;
        return true;
    } catch (...) {
        return false;
    }
}

inline void print_hw_profile_summary(const HwProfile& p, FILE* out = stderr) {
    fprintf(out,
            "[perf-tuner] L1 Hardware Profile (%s, fp=%s, %.1fs): CPU=%s (%dP/%dL, %dP+%dE, NUMA=%d, L3=%d MiB%s, DRAM=%.1f GB/s @ %dt, lat L1/L2/L3/DRAM=%.1f/%.1f/%.1f/%.1f ns)\n",
            p.loaded_from_cache ? "cached <1ms" : "freshly profiled",
            p.fp_sha256.substr(0, 12).c_str(), p.probe_duration_s,
            p.fp.cpu_model.c_str(), p.fp.cpu_physical, p.fp.cpu_logical,
            p.fp.cpu_pcores, p.fp.cpu_ecores, p.fp.numa_nodes,
            p.cpu.l3_effective_mib, p.cpu.l3_flat_vm ? "[flat-VM]" : "",
            p.cpu.dram_peak_gbs, p.cpu.dram_optimal_threads,
            p.cpu.l1_lat_ns, p.cpu.l2_lat_ns, p.cpu.l3_lat_ns, p.cpu.dram_lat_ns);
    if (!p.fp.gpus.empty()) {
        std::string caps;
        for (size_t i = 0; i < p.fp.gpus.size(); i++) {
            const auto& g = p.fp.gpus[i];
            int pk_clk = (i < p.gpus.size()) ? p.gpus[i].clock_gr_peak_probe_mhz : 0;
            char b[128];
            if (pk_clk > 0)
                snprintf(b, sizeof b, "%sG%d:PL=%.0fW%s@%dMHz", i ? "," : "", g.index, g.power_limit_w,
                         g.power_cap_active ? "(cap)" : "", pk_clk);
            else
                snprintf(b, sizeof b, "%sG%d:PL=%.0fW%s", i ? "," : "", g.index, g.power_limit_w,
                         g.power_cap_active ? "(cap)" : "");
            caps += b;
        }
        double mean_hbm = 0.0, mean_bf16 = 0.0;
        for (const auto& gm : p.gpus) { mean_hbm += gm.hbm_copy_gbs; mean_bf16 += gm.tc_bf16_tflops; }
        if (!p.gpus.empty()) { mean_hbm /= (double)p.gpus.size(); mean_bf16 /= (double)p.gpus.size(); }
        fprintf(out,
                "[perf-tuner] L1 GPUs=%d (%s, sm_%d%d, HBM=%.1f GB/s [%.3f TB/s], BF16=%.1f TFLOPS, P2P=%s [%d pairs], ring p2p/host=%.1f/%.1f us, caps=[%s])\n",
                p.fp.gpu_count, p.fp.gpus[0].name.c_str(), p.fp.gpus[0].sm_major, p.fp.gpus[0].sm_minor,
                mean_hbm, mean_hbm / 1000.0, mean_bf16,
                p.interconnect.p2p_ok_all ? "ON" : "OFF/PARTIAL", p.interconnect.p2p_pair_count,
                p.interconnect.ring_p2p_loaded_us, p.interconnect.ring_host_loaded_us, caps.c_str());
    }
    fprintf(out,
            "[perf-tuner] L1 Storage (io_uring=%s): seq=%.0f MB/s, rand4K QD1=%.0f IOPS (%.1f us), rand16K=%.0f MB/s -> uring %dt x QD%d\n",
            p.storage.io_uring_ok ? "on" : "off", p.storage.seq_read_mbs,
            p.storage.rand4k_qd1_iops, p.storage.rand4k_qd1_lat_us,
            p.storage.rand16k_qd128_mbs, p.storage.optimal_uring_threads, p.storage.optimal_uring_qd);
}

// Pure-CPU entry point (used in CPU-only environments and zero-GPU unit tests)
inline HwProfile load_or_probe_hw_profile_cpu_only(const HwProfileOptions& opt) {
    const std::string cdir = opt.cache_dir.empty() ? default_perf_cache_dir() : opt.cache_dir;
    const std::string latest = cdir + "/hw_profile_latest.json";

    HwFingerprint live_fp;
    collect_host_fingerprint(live_fp, opt.storage_probe_dir.empty() ? cdir : opt.storage_probe_dir);
    const std::string live_sha = live_fp.sha256();
    const std::string exact = cdir + "/hw_profile_" + live_sha.substr(0, 16) + ".json";

    if (!opt.disable_cache && !opt.force_recalibrate) {
        std::string raw;
        HwProfile cached;
        if (read_file_str(exact, raw) && parse_hw_profile(raw, cached) && cached.fp_sha256 == live_sha) {
            cached.loaded_from_cache = true;
            cached.source_path = exact;
            if (!opt.quiet) print_hw_profile_summary(cached);
            return cached;
        }
        // Check latest for itemized change notice!
        if (read_file_str(latest, raw) && parse_hw_profile(raw, cached)) {
            auto diffs = diff_fingerprints(cached.fp, live_fp);
            if (!opt.quiet) {
                fprintf(stderr, "[perf-tuner] L1 Hardware Profile invalidated — detected hardware/config changes:\n");
                for (const auto& d : diffs) fprintf(stderr, "  * %s\n", d.c_str());
                fprintf(stderr, "[perf-tuner] Re-running Level 1 Hardware Profiler (CPU-only)...\n");
            }
        } else if (!opt.quiet) {
            fprintf(stderr, "[perf-tuner] No cached L1 Hardware Profile found — running first-time Level 1 Hardware Profiler (CPU-only)...\n");
        }
    } else if (opt.force_recalibrate && !opt.quiet) {
        fprintf(stderr, "[perf-tuner] Re-running Level 1 Hardware Profiler (requested via --recalibrate-hw / QE_RECALIBRATE_HW)...\n");
    }

    auto t0 = std::chrono::steady_clock::now();
    HwProfile prof;
    prof.fp = live_fp;
    prof.fp_sha256 = live_sha;
    prof.created_utc = utc_now_iso8601();
    probe_cpu_metrics(prof.fp, prof.cpu);
    probe_storage_metrics(prof.fp, opt.storage_probe_dir.empty() ? cdir : opt.storage_probe_dir, prof.storage);
    prof.probe_duration_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    prof.loaded_from_cache = false;
    prof.valid = true;
    prof.source_path = exact;

    if (!opt.disable_cache) {
        const std::string js = serialize_hw_profile(prof);
        (void)atomic_write_file(exact, js);
        (void)atomic_write_file(latest, js);
    }
    if (!opt.quiet) print_hw_profile_summary(prof);
    return prof;
}

} // namespace qe_pt
