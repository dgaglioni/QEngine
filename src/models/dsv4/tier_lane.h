#pragma once
// DSV4 CPU expert lane: the cold routed experts of a decode step (rows R <= 8) on the host cores.
// [dsv4-rel3-isa] three builds of the kernels (tier_lane_isa.cpp): AVX-512BW only with DSV4_CPU_ISA=skx, AVX-512 (the Zen 4 set: VNNI, VBMI,
// BITALG, BF16) and AVX2 (x86-64-v3: AVX2, FMA, F16C), picked at start from cpuid (cpu_isa()); DSV4_CPU_ISA=avx2
// forces the AVX2 kernels; DSV4_CPU_ISA=scalar runs exact baseline x86-64 scalar MXFP4 (0 AVX instructions, never aborts).
// Native MXFP4 (XF_FP4) runs lossless 15-bit INT16 vpmaddwd multi-row M=1..8 (tier_lane_mxfp4.h) with DSV4_CPU_FP32=1
// exact FP32 reference mode and live L3-probed prefetch capping + multi-rig topology pinning (cpu_topo.h).
#include <atomic>
#include <functional>
#include <memory>
#include <cstdint>
#include <thread>
#include <string>
#include <vector>

#include "engine.h"
#include "cpu_topo.h"

namespace dsv4 {

// [dsv4-rel3-isa] 1 = Zen 4 AVX-512, 2 = AVX-512BW (opt-in DSV4_CPU_ISA=skx), 0 = AVX2 (x86-64-v3), -1 = no AVX2.
// Note: DSV4_CPU_ISA=scalar sets scalar_mode_ in CpuLane (and if cpu_isa() == -1, CpuLane falls back to scalar instead of aborting).
int cpu_isa_select(const char* env, bool has_v3, bool has_skx, bool has_z4, bool* unknown_env = nullptr);
bool cpu_isa_supported(int isa);
inline bool cpu_isa_has_sparse(int isa) { return isa == 1; }
int cpu_isa();
const char* cpu_isa_name(int isa);
bool cpu_isa_force_scalar();

struct CpuJob {
    const uint8_t* base;   // expert bytes (engine.h expert_views layout)
    uint8_t fmt;           // XFmt
    int row;               // step row
    float w;               // routing weight
    const uint8_t* nat[3] = {nullptr, nullptr, nullptr};
    const uint8_t* w2t = nullptr;
    const float* s1n = nullptr;
    float t2 = 0.f, t3 = -1.f;
    uint8_t f2t = 0;
};

class CpuLane {
public:
    // Portable multi-rig startup: spawns nt dedicated workers on map.lane_cpus[0..nt-1].
    // NEVER pins the calling (Python/FastAPI/decode) thread!
    void start_mapped(const CpuCoreMap& map, int l3_mb_hint = 0);
    // Legacy signature (used by existing unit tests): synthesizes linear map without pinning caller thread.
    void start(int nthreads, int first_cpu);
    void stop();
    void set_codebooks(const float* cb3, const float* cb2);
    void run(int R, const float* xq, int nj, const CpuJob* jobs, float* y);
    void set_x16(bool on) { x16_ = on; }
    void prefetch(int n, const CpuJob* xs, const volatile int* stop, int stopval);
    void clear_pf() { pf_bases_.clear(); }
    long pf_lines = 0;
    std::atomic<long> pf_cap_hits{0};
    int threads() const { return nt_; }
    double last_ms[5] = {};
    std::string prof_report(bool reset);
    void reset_prof();
    void copy_worker_prof(int& nw, long& runs, double* gu_ms, double* dn_ms, double* busy_ms, double* wait_ms, int max_w) const;
    void set_bar_touch(bool on) { bar_touch_ = on; }
    bool bar_touch() const { return bar_touch_; }
    void set_steal(bool on) { steal_ = on; }
    std::atomic<long> stolen1{0}, stolen3{0};
    int isa() const { return isa_; }
    bool is_scalar() const { return scalar_mode_; }
    void set_isa(int v) {
        if (v < 0) { scalar_mode_ = true; isa_ = 0; return; }
        scalar_mode_ = false;
        isa_ = cpu_isa_supported(v) ? v : 0;
    }
    void set_l3_cap_bytes(size_t bytes) { l3_cap_bytes_ = bytes; }
    size_t l3_cap_bytes() const { return l3_cap_bytes_; }
    double last_saved = 0;
    std::atomic<long long> sp_groups{0}, sp_w3{0}, sp_w2{0};
    const float* gate_out(int j) const { return &gu_[(size_t)j * 2 * INTER]; }
    const float* h_out(int j) const { return &hs_[(size_t)j * INTER]; }
    const uint64_t* sp_mask3(int j) const { return &sm3_[(size_t)j * (INTER / 64)]; }
    const uint64_t* sp_mask2(int j) const { return &sm2_[(size_t)j * (INTER / 64)]; }

private:
    void worker(int id);
    void work(int id, uint64_t g) {
        if (scalar_mode_) { work_scalar(id, g); return; }
        isa_ == 1 ? work_avx512(id, g) : isa_ == 2 ? work_skx(id, g) : work_avx2(id, g);
    }
    void work_avx512(int id, uint64_t g);
    void work_skx(int id, uint64_t g);
    void work_avx2(int id, uint64_t g);
    void work_scalar(int id, uint64_t g);
    int isa_ = 0;
    bool scalar_mode_ = false;
    bool use_fp4_i16_ = true;   // 15-bit INT16 vpmaddwd multi-row MXFP4 (DSV4_FP4_I8=1 disables)
    bool use_fp4_f32_ = false;  // DSV4_CPU_FP32=1 exact FP32 reference mode
    int ccx_size_ = 8;
    int spin_us_ = 3000;
    size_t l3_cap_bytes_ = 24u << 20;
    bool bar_touch_ = true;
    bool dedicated_workers_ = true;  // true: nt_ background workers, caller unpinned; false: legacy
public:
    static constexpr int MAX_LANE_T = 64;
    struct alignas(64) Steal { std::atomic<uint64_t> fb{0}; };
    struct alignas(64) WDone { std::atomic<uint64_t> v{0}; };
private:
    bool steal_ = false;
    std::unique_ptr<Steal[]> st1_, st3_;
    alignas(64) std::atomic<uint64_t> st1_mask_{0};
    alignas(64) std::atomic<uint64_t> st3_mask_{0};
    uint64_t l3_peer_mask_[MAX_LANE_T] = {};
    struct alignas(64) Prof { double ph[5] = {}; double wait = 0; long n = 0; };
    std::vector<Prof> prof_;
    int nt_ = 0;
    std::vector<std::thread> th_;
    alignas(64) std::atomic<uint64_t> gen_{0};
    WDone wdone_[MAX_LANE_T];
    alignas(64) std::atomic<uint64_t> bar_go_{0};
    alignas(64) std::atomic<uint64_t> done_gen_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    void bump_gen(uint64_t g) {
        gen_.store(g, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) gen_.notify_all();
    }
    std::atomic<bool> quit_{false};
    uint8_t mode_[16] = {};
    uint64_t barbase_[16] = {};
    uint64_t runs_ = 0;
    struct Pf { int n = 0; CpuJob xs[2 * MAXR * TOPK]; const volatile int* stop = nullptr; int stopval = 0; } pf_[2];
    void prefetch_work(int id, uint64_t g) {
        if (scalar_mode_) { prefetch_work_scalar(id, g); return; }
        isa_ == 1 ? prefetch_work_avx512(id, g) : isa_ == 2 ? prefetch_work_skx(id, g) : prefetch_work_avx2(id, g);
    }
    void prefetch_work_avx512(int id, uint64_t g);
    void prefetch_work_skx(int id, uint64_t g);
    void prefetch_work_avx2(int id, uint64_t g);
    void prefetch_work_scalar(int id, uint64_t g);
    int R_ = 0, nj_ = 0;
    const float* xq_ = nullptr;
    bool x16_ = false;
    const CpuJob* jobs_ = nullptr;
    std::vector<int> gj_, gs_;
    std::vector<const uint8_t*> pf_bases_;
    std::vector<int> gj2_, gs2_;
    float* y_ = nullptr;
    // Buffers: legacy 8-bit + new 15-bit INT16 interleaved + shared pre-packed multi-row + FP32 reference / scalar
    std::vector<int8_t> aq4_, aq_, hq_;
    std::vector<int16_t> aq16_, hq16_;
    std::vector<float> as16_, hs16_;
    // Shared pre-packed group-major INT16 activations (packed once in Phase 0 / Phase 2 — ZERO per-thread re-pack thrash!)
    std::vector<int16_t> aq16_p_, hq16_p_;
    std::vector<float> as16_p_, hs16_p_;
    struct PackSlot { int base_q = 0, base_s = 0, idx = 0, M = 1; };
    PackSlot job_p1_[MAXR * TOPK], job_p3_[MAXR * TOPK];
    int grp_p1_off_[MAXR * TOPK] = {}, grp_p3_off_[MAXR * TOPK] = {};
    int row_p1_cnt_[MAXR] = {};
    PackSlot row_p1_slots_[MAXR][MAXR * TOPK];
    std::vector<float> af32e_, af32o_, hf32e_, hf32o_;
    std::vector<float> as32_, as128_, ascl_, gu_, hs_, hscl_, yj_;
    std::vector<float> hc_;
    std::vector<uint64_t> sm2_, sm3_;
    std::atomic<long long> saved_{0};
    alignas(64) uint8_t lut3_[64] = {}, lut2_[64] = {};
    float eff3_ = 1.f, eff2_ = 1.f;
};

class PfCpu {
public:
    struct Job {
        const uint8_t* base;
        uint8_t fmt;
        int m;
        const int* rows;
        const float* wt;
        float* y;
    };
    static bool fmt_ok(int f);
    void start(const std::vector<int>& cpus);
    void stop();
    bool started() const { return !th_.empty(); }
    int threads() const { return (int)th_.size(); }
    void run(const uint16_t* xq, int nj, const Job* jobs, std::function<void()> prep, const int8_t* xe = nullptr);
    bool done(int j) const { return dn_[j].load(std::memory_order_acquire) != 0; }
    void wait_all();
    double busy_ms = 0;
    double wall_ms = 0;
    int isa() const { return isa_; }
    void set_isa(int v);
private:
    int isa_ = 0;
    bool scalar_mode_ = false;
    void worker(int id);
    std::vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<bool> quit_{false};
    std::atomic<int> next_{0}, fin_{0}, prep_st_{0};
    std::unique_ptr<std::atomic<uint8_t>[]> dn_;
    int cap_ = 0, nj_ = 0;
    const Job* jobs_ = nullptr;
    const uint16_t* xq_ = nullptr;
    const int8_t* xe_ = nullptr;
    std::function<void()> prep_;
    std::atomic<long> busy_ns_{0};
    std::atomic<int64_t> t_comp0_ns_{0};
    std::atomic<long> wall_ns_{0};
};

namespace cpu_avx512 {
void pf_job(const PfCpu::Job& J, const uint16_t* xq, const int8_t* xe, uint16_t* xg, float* h13, uint16_t* hq);
void pf_init();
}
namespace cpu_skx {
void pf_job(const PfCpu::Job& J, const uint16_t* xq, const int8_t* xe, uint16_t* xg, float* h13, uint16_t* hq);
void pf_init();
}
namespace cpu_avx2 {
void pf_job(const PfCpu::Job& J, const uint16_t* xq, const int8_t* xe, uint16_t* xg, float* h13, uint16_t* hq);
void pf_init();
}

}  // namespace dsv4
