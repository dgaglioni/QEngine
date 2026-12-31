// DSV4 CPU expert lane (see tier_lane.h): portable baseline x86-64 code (ZERO AVX/VEX/EVEX in this TU!),
// multi-rig topology pinning (cpu_topo.h, NEVER pinning the caller/Python thread), exact scalar fallback,
// and runtime CPUID dispatch into AVX-512 / SKX / AVX2 / scalar kernel tiers.
#include "tier_lane.h"
#include "tier_lane_mxfp4.h"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "engine.h"

namespace dsv4 {

constexpr int HS = INTER / 32 + INTER / 128;

static bool has_znver4_set() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c") && __builtin_cpu_supports("bmi") && __builtin_cpu_supports("bmi2") &&
           __builtin_cpu_supports("lzcnt") && __builtin_cpu_supports("movbe") && __builtin_cpu_supports("popcnt") &&
           __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512ifma") &&
           __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512vbmi2") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bitalg") &&
           __builtin_cpu_supports("avx512vpopcntdq") && __builtin_cpu_supports("avx512bf16") &&
           __builtin_cpu_supports("gfni") && __builtin_cpu_supports("vaes") && __builtin_cpu_supports("vpclmulqdq");
}
static bool has_skx_avx512_set() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c") && __builtin_cpu_supports("bmi") && __builtin_cpu_supports("bmi2") &&
           __builtin_cpu_supports("lzcnt") && __builtin_cpu_supports("movbe") && __builtin_cpu_supports("popcnt") &&
           __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl");
}
static bool has_x86_64_v3() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c") && __builtin_cpu_supports("bmi") && __builtin_cpu_supports("bmi2") &&
           __builtin_cpu_supports("lzcnt") && __builtin_cpu_supports("movbe") && __builtin_cpu_supports("popcnt") &&
           __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("ssse3");
}
int cpu_isa_select(const char* env, bool has_v3, bool has_skx, bool has_z4, bool* unknown_env) {
    if (unknown_env) *unknown_env = false;
    if (env && !strcmp(env, "scalar")) return -1;
    if (env && !strcmp(env, "avx2")) return has_v3 ? 0 : -1;
    if (env && !strcmp(env, "skx")) return has_skx ? 2 : has_v3 ? 0 : -1;
    if (env && *env && strcmp(env, "avx512") && strcmp(env, "auto") && unknown_env) *unknown_env = true;
    return has_z4 ? 1 : has_v3 ? 0 : -1;
}
bool cpu_isa_supported(int isa) {
    static const bool v3 = has_x86_64_v3();
    static const bool skx = v3 && has_skx_avx512_set();
    static const bool z4 = skx && has_znver4_set();
    if (isa == 0) return v3;
    if (isa == 1) return z4;
    if (isa == 2) return skx;
    return false;
}
bool cpu_isa_force_scalar() {
    const char* e = getenv("DSV4_CPU_ISA");
    return e && !strcmp(e, "scalar");
}
int cpu_isa() {
    static const int v = [] {
        const char* e = getenv("DSV4_CPU_ISA");
        const bool v3 = has_x86_64_v3(), skx = v3 && has_skx_avx512_set(), z4 = skx && has_znver4_set();
        bool unknown = false;
        const int sel = cpu_isa_select(e, v3, skx, z4, &unknown);
        if (unknown) fprintf(stderr, "DSV4_CPU_ISA=%s not known (avx2, skx, avx512, scalar, auto): auto\n", e);
        return sel;
    }();
    return v;
}
const char* cpu_isa_name(int isa) { return isa == 1 ? "AVX-512" : isa == 2 ? "AVX-512BW" : isa == 0 ? "AVX2" : "scalar"; }

// Baseline scalar FP8 rounding (exact match to tier_lane_isa.cpp q_fp8_row, 0 AVX instructions)
static inline float pow2ceil_sc(float v) {
    int e = 0;
    float m = std::frexp(v, &e);
    if (m == 0.5f) e -= 1;
    return std::ldexp(1.f, e);
}
static inline float e4m3_rne_sc(float x) {
    if (x == 0.f) return 0.f;
    float s = x < 0.f ? -1.f : 1.f;
    float a = std::fabs(x);
    if (a >= 448.f) return s * 448.f;
    if (a < std::ldexp(1.f, -6)) {
        float q = std::nearbyint(a * 512.f);
        return s * q * (1.f / 512.f);
    }
    int e = 0;
    float m = std::frexp(a, &e);
    float q = std::nearbyint((m * 2.f - 1.f) * 8.f);
    if (q >= 8.f) return s * std::ldexp(1.f, e);
    return s * std::ldexp(1.f + q * 0.125f, e - 1);
}
static void q_fp8_row_sc(float* v, int n) {
    for (int b = 0; b < n; b += 32) {
        float am = 1e-4f;
        for (int j = 0; j < 32; j++) am = std::max(am, std::fabs(v[b + j]));
        float s = pow2ceil_sc(am * (1.f / 448.f));
        for (int j = 0; j < 32; j++) v[b + j] = e4m3_rne_sc(std::min(std::max(v[b + j] / s, -448.f), 448.f)) * s;
    }
}

// ---------------------------------------------------------------- lane
void CpuLane::set_codebooks(const float* cb3, const float* cb2) {
    auto snap = [](const float* c, int n, uint8_t* lut, float* eff) {
        float m = 0.f;
        for (int i = 0; i < n; i++) m = std::max(m, fabsf(c[i]));
        for (int i = 0; i < 64; i++) lut[i] = 128;
        for (int i = 0; i < n; i++) lut[i] = (uint8_t)(128 + (int)lrintf(c[i] / m * 127.f));
        *eff = m / 127.f;
    };
    snap(cb3, 8, lut3_, &eff3_);
    snap(cb2, 4, lut2_, &eff2_);
}

void CpuLane::start_mapped(const CpuCoreMap& map, int l3_mb_hint) {
    nt_ = std::clamp((int)map.lane_cpus.size(), 1, MAX_LANE_T);
    ccx_size_ = std::max(1, map.ccx_width);
    spin_us_ = map.default_spin_us;
    for (int i = 0; i < MAX_LANE_T; i++) {
        wdone_[i].v.store(0, std::memory_order_relaxed);
        l3_peer_mask_[i] = map.l3_peer_mask[i];
    }
    // Fallback peer mask when caller synthesized a minimal CpuCoreMap without l3_peer_mask
    bool any_pm = false;
    for (int i = 0; i < nt_; i++) any_pm |= (l3_peer_mask_[i] != 0);
    if (!any_pm && nt_ > 1) {
        const int cc = std::max(1, ccx_size_);
        for (int i = 0; i < nt_; i++) {
            const int c0 = (i / cc) * cc;
            uint64_t pm = 0;
            for (int j = c0; j < std::min(nt_, c0 + cc); j++)
                if (j != i) pm |= (1ULL << j);
            l3_peer_mask_[i] = pm;
        }
    }
    bar_go_.store(0, std::memory_order_relaxed);
    done_gen_.store(0, std::memory_order_relaxed);
    const int probed_mb = l3_mb_hint > 0 ? l3_mb_hint : detect_l3_mb(map);
    l3_cap_bytes_ = (size_t)std::max(8, probed_mb) * (size_t)(896 * 1024);  // 87.5% of aggregate L3 (Probe C optimum!)
    isa_ = cpu_isa();
    scalar_mode_ = cpu_isa_force_scalar() || (isa_ < 0);
    use_fp4_f32_ = getenv("DSV4_CPU_FP32") && atoi(getenv("DSV4_CPU_FP32")) != 0;
    use_fp4_i16_ = !(getenv("DSV4_FP4_I8") && atoi(getenv("DSV4_FP4_I8")) != 0) && !use_fp4_f32_;
    bar_touch_ = !(getenv("DSV4_NOBARTOUCH") && atoi(getenv("DSV4_NOBARTOUCH")) != 0);

    const int MJ = MAXR * TOPK;
    aq4_.resize((size_t)MAXR * D);
    aq_.resize((size_t)MAXR * D);
    aq16_.resize((size_t)MAXR * D);
    as16_.resize((size_t)MAXR * (D / 32));
    hq16_.resize((size_t)MJ * INTER);
    hs16_.resize((size_t)MJ * (INTER / 32));
    aq16_p_.resize((size_t)MJ * D);
    as16_p_.resize((size_t)MJ * (D / 32));
    hq16_p_.resize((size_t)MJ * INTER);
    hs16_p_.resize((size_t)MJ * (INTER / 32));
    af32e_.resize((size_t)MAXR * (D / 2));
    af32o_.resize((size_t)MAXR * (D / 2));
    hf32e_.resize((size_t)MJ * (INTER / 2));
    hf32o_.resize((size_t)MJ * (INTER / 2));
    as32_.resize((size_t)MAXR * D / 32);
    as128_.resize((size_t)MAXR * D / 128);
    ascl_.resize((size_t)MAXR * D / 128);
    gu_.resize((size_t)MJ * 2 * INTER);
    hs_.resize((size_t)MJ * INTER);
    hq_.resize((size_t)MJ * INTER);
    hscl_.resize((size_t)MJ * HS);
    yj_.resize((size_t)MJ * D);
    hc_.resize((size_t)MJ * INTER);
    sm2_.assign((size_t)MJ * (INTER / 64), 0);
    sm3_.assign((size_t)MJ * (INTER / 64), 0);
    prof_.assign(nt_, Prof{});
    steal_ = !getenv("DSV4_LANESTEAL") || atoi(getenv("DSV4_LANESTEAL")) != 0;
    st1_ = std::unique_ptr<Steal[]>(new Steal[nt_]);
    st3_ = std::unique_ptr<Steal[]>(new Steal[nt_]);

    // Dedicated workers 0..nt_-1 pinned ONLY to map.lane_cpus (NEVER pin the caller/Python/FastAPI thread!)
    dedicated_workers_ = true;
    const bool pin_on = !getenv("DSV4_CPU_NOPIN") || atoi(getenv("DSV4_CPU_NOPIN")) == 0;
    th_.reserve(nt_);
    for (int i = 0; i < nt_; i++) {
        const int cpu_id = i < (int)map.lane_cpus.size() ? map.lane_cpus[i] : -1;
        th_.emplace_back([this, i, cpu_id, pin_on] {
            if (pin_on && cpu_id >= 0) {
                cpu_set_t cs;
                CPU_ZERO(&cs);
                CPU_SET(cpu_id, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
            }
            worker(i);
        });
    }
}

void CpuLane::start(int nthreads, int first_cpu) {
    CpuCoreMap m;
    const int n = std::max(1, nthreads);
    const int np = std::max(1, (int)sysconf(_SC_NPROCESSORS_ONLN));
    for (int i = 0; i < n; i++) m.lane_cpus.push_back((first_cpu + i) % np);
    m.ccx_width = 8;
    m.default_spin_us = (n >= np - 1) ? 0 : 3000;
    start_mapped(m);
}

void CpuLane::stop() {
    quit_ = true;
    gen_.fetch_add(1, std::memory_order_seq_cst);
    gen_.notify_all();
    for (auto& t : th_) t.join();
    th_.clear();
}

void CpuLane::worker(int id) {
    uint64_t seen = 0;
    const auto spin_budget = std::chrono::microseconds(std::max(0, spin_us_));
    while (true) {
        uint64_t g;
        bool timed_started = false;
        std::chrono::steady_clock::time_point spin_t0;
        int spins = 0;
        while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            if (spin_us_ > 0) {
                if ((spins & 4095) == 0) {
                    const auto now = std::chrono::steady_clock::now();
                    if (!timed_started) { spin_t0 = now; timed_started = true; }
                    else if (now - spin_t0 >= spin_budget) goto sleep_wait;
                }
                ++spins;
                __builtin_ia32_pause();
                continue;
            }
        sleep_wait:
            for (int y = 0; y < 64 && (g = gen_.load(std::memory_order_acquire)) == seen; y++)
                std::this_thread::yield();
            if (g != seen) break;
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            gen_.wait(seen, std::memory_order_seq_cst);
            sleepers_.fetch_sub(1, std::memory_order_seq_cst);
            // Reset wall-clock budget only if woken spuriously, exiting immediately when g != seen.
            timed_started = false;
            spins = 0;
        }
        seen = g;
        if (quit_) return;
        if (mode_[g & 15] == 1) prefetch_work(id, g);
        else work(id, g);
    }
}

void CpuLane::run(int R, const float* xq, int nj, const CpuJob* jobs, float* y) {
    R_ = R;
    nj_ = nj;
    xq_ = xq;
    jobs_ = jobs;
    y_ = y;
    gj_.clear();
    gs_.clear();
    for (int j = 0; j < nj; j++) {
        bool seen = false;
        for (int i = 0; i < j && !seen; i++) seen = jobs[i].base == jobs[j].base;
        if (seen) continue;
        gs_.push_back((int)gj_.size());
        for (int i = j; i < nj; i++)
            if (jobs[i].base == jobs[j].base) gj_.push_back(i);
    }
    gs_.push_back((int)gj_.size());
    static const bool noord = getenv("DSV4_NOPFORD") != nullptr;
    if (!pf_bases_.empty() && !noord && gs_.size() > 2) {
        const int ng = (int)gs_.size() - 1;
        std::pair<int, int> key[MAXR * TOPK];
        for (int q = 0; q < ng; q++) {
            int rk = 1 << 20;
            const uint8_t* b = jobs[gj_[gs_[q]]].base;
            for (int i = 0; i < (int)pf_bases_.size(); i++)
                if (pf_bases_[i] == b) { rk = i; break; }
            key[q] = {rk, q};
        }
        std::stable_sort(key, key + ng, [](const auto& a, const auto& b) { return a.first < b.first; });
        gj2_.clear();
        gs2_.clear();
        for (int qi = 0; qi < ng; qi++) {
            const auto& kq = key[qi];
            gs2_.push_back((int)gj2_.size());
            for (int i = gs_[kq.second]; i < gs_[kq.second + 1]; i++) gj2_.push_back(gj_[i]);
        }
        gs2_.push_back((int)gj2_.size());
        gj_.swap(gj2_);
        gs_.swap(gs2_);
    }
    pf_bases_.clear();
    // Precompute shared group-major packed offsets for multi-row MXFP4 (eliminates per-thread pack thrash in steal_loop!)
    for (int r = 0; r < R_; r++) row_p1_cnt_[r] = 0;
    const int ng = (int)gs_.size() - 1;
    int p1_rows = 0, p3_rows = 0;
    for (int gi = 0; gi < ng; gi++) {
        const int g0 = gs_[gi], gn = gs_[gi + 1] - g0;
        grp_p1_off_[gi] = p1_rows;
        grp_p3_off_[gi] = p3_rows;
        for (int c0 = 0; c0 < gn; c0 += 8) {
            const int M = std::min(8, gn - c0);
            const int bq1 = (p1_rows + c0) * D, bs1 = (p1_rows + c0) * (D / 32);
            const int bq3 = (p3_rows + c0) * INTER, bs3 = (p3_rows + c0) * (INTER / 32);
            for (int i = 0; i < M; i++) {
                const int j = gj_[g0 + c0 + i];
                job_p1_[j] = PackSlot{bq1, bs1, i, M};
                job_p3_[j] = PackSlot{bq3, bs3, i, M};
                if (M >= 2) {
                    const int r = jobs_[j].row;
                    if (r >= 0 && r < R_ && row_p1_cnt_[r] < MAXR * TOPK) {
                        row_p1_slots_[r][row_p1_cnt_[r]++] = PackSlot{bq1, bs1, i, M};
                    }
                }
            }
        }
        p1_rows += gn;
        p3_rows += gn;
    }
    const uint64_t g = gen_.load(std::memory_order_relaxed) + 1;
    mode_[g & 15] = 0;
    barbase_[g & 15] = runs_ * 5;
    runs_++;
    if (steal_) {
        const uint64_t all_bits = (ng > 0) ? (nt_ >= 64 ? ~0ULL : ((1ULL << nt_) - 1ULL)) : 0ULL;
        st1_mask_.store(all_bits, std::memory_order_relaxed);
        st3_mask_.store(all_bits, std::memory_order_relaxed);
    }
    bump_gen(g);
    // Caller stays unpinned on OS cores and waits on single done_gen_ atomic (0 RFO contention!)
    int sp = 0;
    while (done_gen_.load(std::memory_order_acquire) < g) {
        if (++sp < 50000) __builtin_ia32_pause();
        else std::this_thread::yield();
    }
}

void CpuLane::prefetch(int n, const CpuJob* xs, const volatile int* stop, int stopval) {
    uint64_t g = gen_.load(std::memory_order_relaxed) + 1;
    Pf& P = pf_[g & 1];
    P.n = std::min<int>(n, 2 * MAXR * TOPK);
    for (int i = 0; i < P.n; i++) P.xs[i] = xs[i];
    for (int i = 0; i < P.n; i++) {
        bool seen = false;
        for (const uint8_t* b : pf_bases_) seen |= b == xs[i].base;
        if (!seen) pf_bases_.push_back(xs[i].base);
    }
    P.stop = stop;
    P.stopval = stopval;
    mode_[g & 15] = 1;
    bump_gen(g);
    // Non-blocking for caller (workers touch L3 asynchronously until *stop == stopval)!
}

// Pure baseline scalar x86-64 fallback (DSV4_CPU_ISA=scalar or non-AVX2 host — 0 AVX instructions!)
void CpuLane::prefetch_work_scalar(int id, uint64_t g) {
    (void)id; (void)g;
}

void CpuLane::work_scalar(int id, uint64_t g) {
    const int nt = nt_;
    uint64_t bn = barbase_[g & 15];
    auto bar = [&](bool is_last = false) {
        bn++;
        if (id > 0) {
            wdone_[id].v.store(bn, std::memory_order_release);
            if (!is_last) {
                while (bar_go_.load(std::memory_order_acquire) < bn) __builtin_ia32_pause();
            }
        } else {
            for (int w = 1; w < nt; w++)
                while (wdone_[w].v.load(std::memory_order_acquire) < bn) __builtin_ia32_pause();
            if (!is_last) bar_go_.store(bn, std::memory_order_release);
            else done_gen_.store(g, std::memory_order_release);
        }
    };
    const auto t0 = std::chrono::steady_clock::now();
    // Phase 0: prep even/odd FP32 activations
    for (int r = id; r < R_; r += nt) {
        if (x16_)
            mxfp4_cpu::prep_row_bf16_scalar((const uint16_t*)xq_ + (size_t)r * D, D,
                                            &af32e_[(size_t)r * (D / 2)], &af32o_[(size_t)r * (D / 2)]);
        else
            mxfp4_cpu::prep_row_scalar(xq_ + (size_t)r * D, D,
                                       &af32e_[(size_t)r * (D / 2)], &af32o_[(size_t)r * (D / 2)]);
    }
    bar();
    const auto t1 = std::chrono::steady_clock::now();
    // Phase 1: gate & up (multi-row per expert group)
    const int ng = (int)gs_.size() - 1;
    const int r0 = (int)((long long)INTER * id / nt);
    const int r1 = (int)((long long)INTER * (id + 1) / nt);
    for (int gi = 0; gi < ng; gi++) {
        const int g0 = gs_[gi], gn = gs_[gi + 1] - g0;
        const CpuJob& J0 = jobs_[gj_[g0]];
        MatView mv[3];
        expert_views((XFmt)J0.fmt, J0.base, mv);
        for (int m = 0; m < 2; m++) {
            for (int c0 = 0; c0 < gn; c0 += 8) {
                const int M = std::min(8, gn - c0);
                const float *xe[8], *xo[8];
                float* yo[8];
                for (int i = 0; i < M; i++) {
                    const int j = gj_[g0 + c0 + i], r = jobs_[j].row;
                    xe[i] = &af32e_[(size_t)r * (D / 2)];
                    xo[i] = &af32o_[(size_t)r * (D / 2)];
                    yo[i] = &gu_[(size_t)j * 2 * INTER + m * INTER];
                }
                mxfp4_cpu::matvec_scalar(mv[m].q, (const uint8_t*)mv[m].s, D, r0, r1, xe, xo, M, yo);
            }
        }
    }
    bar();
    const auto t2 = std::chrono::steady_clock::now();
    // Phase 2: SwiGLU + q_fp8 + prep down activations
    for (int j = id; j < nj_; j += nt) {
        const float* gg = &gu_[(size_t)j * 2 * INTER];
        float* h = &hs_[(size_t)j * INTER];
        const float w = jobs_[j].w;
        for (int c = 0; c < INTER; c++) {
            const float g_ = std::min(gg[c], CLAMP);
            const float u_ = std::min(std::max(gg[INTER + c], -CLAMP), CLAMP);
            h[c] = w * (g_ / (1.f + std::exp(-g_)) * u_);
        }
        q_fp8_row_sc(h, INTER);
        mxfp4_cpu::prep_row_scalar(h, INTER, &hf32e_[(size_t)j * (INTER / 2)], &hf32o_[(size_t)j * (INTER / 2)]);
    }
    bar();
    const auto t3 = std::chrono::steady_clock::now();
    // Phase 3: down (multi-row per expert group)
    const int d0 = (int)((long long)D * id / nt);
    const int d1 = (int)((long long)D * (id + 1) / nt);
    for (int gi = 0; gi < ng; gi++) {
        const int g0 = gs_[gi], gn = gs_[gi + 1] - g0;
        const CpuJob& J0 = jobs_[gj_[g0]];
        MatView mv[3];
        expert_views((XFmt)J0.fmt, J0.base, mv);
        for (int c0 = 0; c0 < gn; c0 += 8) {
            const int M = std::min(8, gn - c0);
            const float *xe[8], *xo[8];
            float* yo[8];
            for (int i = 0; i < M; i++) {
                const int j = gj_[g0 + c0 + i];
                xe[i] = &hf32e_[(size_t)j * (INTER / 2)];
                xo[i] = &hf32o_[(size_t)j * (INTER / 2)];
                yo[i] = &yj_[(size_t)j * D];
            }
            mxfp4_cpu::matvec_scalar(mv[2].q, (const uint8_t*)mv[2].s, INTER, d0, d1, xe, xo, M, yo);
        }
    }
    bar();
    const auto t4 = std::chrono::steady_clock::now();
    // Phase 4: combine in job order
    for (int r = 0; r < R_; r++) {
        float* yr = y_ + (size_t)r * D;
        for (int c = d0; c < d1; c++) yr[c] = 0.f;
        for (int j = 0; j < nj_; j++)
            if (jobs_[j].row == r) {
                const float* s = &yj_[(size_t)j * D];
                for (int c = d0; c < d1; c++) yr[c] += s[c];
            }
    }
    if (id > 0) {
        bar(true);
    } else {
        for (int w = 1; w < nt; w++)
            while (wdone_[w].v.load(std::memory_order_acquire) < bn + 1) __builtin_ia32_pause();
        const auto t5 = std::chrono::steady_clock::now();
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        last_ms[0] = ms(t0, t1); last_ms[1] = ms(t1, t2); last_ms[2] = ms(t2, t3);
        last_ms[3] = ms(t3, t4); last_ms[4] = ms(t4, t5);
        last_saved = 0.0;
        done_gen_.store(g, std::memory_order_release);
    }
}

std::string CpuLane::prof_report(bool reset) {
    std::string o;
    if (prof_.empty() || prof_[0].n == 0) return o;
    char b[160];
    const double n = (double)prof_[0].n;
    snprintf(b, sizeof b, "%ld runs; per worker ms/run ph1 gate-up | ph3 down | wait:", prof_[0].n);
    o += b;
    for (int i = 0; i < nt_; i++) {
        snprintf(b, sizeof b, " %d:%.3f|%.3f|%.3f", i, prof_[i].ph[1] / n, prof_[i].ph[3] / n, prof_[i].wait / n);
        o += b;
    }
    snprintf(b, sizeof b, "; stolen units per run ph1 %.2f ph3 %.2f", stolen1 / n, stolen3 / n);
    o += b;
    if (const long long ng = sp_groups.load()) {
        snprintf(b, sizeof b, "; sparse groups %lld: w3 rows read %.1f, w2T neurons read %.1f of %d per group", ng,
                 (double)sp_w3.load() / ng, (double)sp_w2.load() / ng, INTER);
        o += b;
    }
    if (reset) {
        for (auto& p : prof_) p = Prof{};
        stolen1 = stolen3 = 0;
        sp_groups = sp_w3 = sp_w2 = 0;
    }
    return o;
}

void CpuLane::reset_prof() {
    for (auto& p : prof_) p = Prof{};
    stolen1.store(0, std::memory_order_relaxed);
    stolen3.store(0, std::memory_order_relaxed);
    pf_cap_hits.store(0, std::memory_order_relaxed);
}

void CpuLane::copy_worker_prof(int& nw, long& runs, double* gu_ms, double* dn_ms, double* busy_ms, double* wait_ms, int max_w) const {
    nw = std::min(nt_, max_w);
    runs = prof_.empty() ? 0 : prof_[0].n;
    for (int i = 0; i < nw; i++) {
        if (gu_ms) gu_ms[i] = prof_[i].ph[1];
        if (dn_ms) dn_ms[i] = prof_[i].ph[3];
        if (busy_ms) busy_ms[i] = prof_[i].ph[0] + prof_[i].ph[1] + prof_[i].ph[2] + prof_[i].ph[3] + prof_[i].ph[4];
        if (wait_ms) wait_ms[i] = prof_[i].wait;
    }
}

// ---------------------------------------------------------------- [dsv4-pf2-cpu] prefill experts on the CPU
bool PfCpu::fmt_ok(int f) {
    const XFmt x = (XFmt)f;
    if (x == XF_FP4) return true;  // Native lossless MXFP4 small-m prefill on CPU!
    return is_gg(x) && is_iq4(mat_fmt(x, 0)) && is_iq4(mat_fmt(x, 1)) && is_iq4(mat_fmt(x, 2));
}

void PfCpu::start(const std::vector<int>& cpus) {
    isa_ = cpu_isa();
    scalar_mode_ = cpu_isa_force_scalar() || (isa_ < 0);
    if (!scalar_mode_) {
        isa_ == 1 ? cpu_avx512::pf_init() : isa_ == 2 ? cpu_skx::pf_init() : cpu_avx2::pf_init();
    }
    const bool pin_on = !getenv("DSV4_CPU_NOPIN") || atoi(getenv("DSV4_CPU_NOPIN")) == 0;
    for (size_t i = 0; i < cpus.size(); i++) th_.emplace_back([this, i, c = cpus[i], pin_on] {
        if (pin_on && c >= 0) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(c, &cs);
            pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }
        worker((int)i);
    });
}
void PfCpu::set_isa(int v) {
    if (v < 0) { scalar_mode_ = true; isa_ = 0; return; }
    scalar_mode_ = false;
    isa_ = cpu_isa_supported(v) ? v : 0;
    isa_ == 1 ? cpu_avx512::pf_init() : isa_ == 2 ? cpu_skx::pf_init() : cpu_avx2::pf_init();
}
void PfCpu::stop() {
    quit_ = true;
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    for (auto& t : th_) t.join();
    th_.clear();
}
void PfCpu::run(const uint16_t* xq, int nj, const Job* jobs, std::function<void()> prep, const int8_t* xe) {
    if (nj > cap_) {
        cap_ = std::max(nj, 2 * cap_);
        dn_.reset(new std::atomic<uint8_t>[cap_]);
    }
    for (int j = 0; j < nj; j++) dn_[j].store(0, std::memory_order_relaxed);
    xq_ = xq;
    xe_ = xe;
    jobs_ = jobs;
    nj_ = nj;
    prep_ = std::move(prep);
    next_.store(0, std::memory_order_relaxed);
    fin_.store(0, std::memory_order_relaxed);
    prep_st_.store(0, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
}
void PfCpu::wait_all() {
    for (int sp = 0; fin_.load(std::memory_order_acquire) < (int)th_.size(); sp++)
        if (sp < 4096) __builtin_ia32_pause(); else std::this_thread::yield();
    busy_ms = busy_ns_.exchange(0) / 1e6;
    wall_ms = wall_ns_.exchange(0) / 1e6;
}

// Scalar / AVX2 INT16 vpmaddwd prefill chunk for native XF_FP4 (1..8 rows per chunk)
static void pf_job_fp4_chunk(const PfCpu::Job& J, int row0, int M, const uint16_t* xq, const int8_t* xe,
                             bool scalar_mode, uint16_t* xg, float* h13) {
    if (M <= 0) return;
    const int* rows = J.rows + row0;
    const float* wt = J.wt + row0;
    float* y_out = J.y + (size_t)row0 * D;
    // Gather input rows to BF16 xg[M][D]
    if (xe) {
        static const std::array<float, 256> g_e4 = [] {
            std::array<float, 256> t{};
            for (int c = 0; c < 256; c++) {
                const int ex = (c >> 3) & 15, mn = c & 7;
                float v = ex ? std::ldexp(1.f + mn / 8.f, ex - 7) : std::ldexp((float)mn, -9);
                if ((c & 127) == 127) v = std::numeric_limits<float>::quiet_NaN();
                t[c] = (c & 128) ? -v : v;
            }
            return t;
        }();
        const uint8_t* pc = (const uint8_t*)xq;
        for (int i = 0; i < M; i++) {
            const uint8_t* cr = pc + (size_t)rows[i] * D;
            const int8_t* er = xe + (size_t)rows[i] * (D / 32);
            uint16_t* o = &xg[(size_t)i * D];
            for (int b = 0; b < D / 32; b++) {
                const float sc = std::ldexp(1.f, er[b]);
                for (int t = 0; t < 32; t++) {
                    const float v = g_e4[cr[b * 32 + t]] * sc;
                    uint32_t u;
                    memcpy(&u, &v, 4);
                    o[b * 32 + t] = (uint16_t)(u >> 16);
                }
            }
        }
    } else {
        for (int i = 0; i < M; i++) memcpy(&xg[(size_t)i * D], xq + (size_t)rows[i] * D, (size_t)D * 2);
    }

    MatView mv[3];
    expert_views(XF_FP4, J.base, mv);
    float* yg[8];
    float* yu[8];
    float* y2[8];
    for (int i = 0; i < M; i++) {
        yg[i] = h13 + (size_t)i * 2 * INTER;
        yu[i] = yg[i] + INTER;
        y2[i] = y_out + (size_t)i * D;
    }

    if (scalar_mode) {
        std::vector<float> xe_f((size_t)M * (D / 2)), xo_f((size_t)M * (D / 2));
        const float *xep[8], *xop[8];
        for (int i = 0; i < M; i++) {
            xep[i] = xe_f.data() + (size_t)i * (D / 2);
            xop[i] = xo_f.data() + (size_t)i * (D / 2);
            mxfp4_cpu::prep_row_bf16_scalar(&xg[(size_t)i * D], D, (float*)xep[i], (float*)xop[i]);
        }
        mxfp4_cpu::matvec_scalar(mv[0].q, (const uint8_t*)mv[0].s, D, 0, INTER, xep, xop, M, yg);
        mxfp4_cpu::matvec_scalar(mv[1].q, (const uint8_t*)mv[1].s, D, 0, INTER, xep, xop, M, yu);
        std::vector<float> he_f((size_t)M * (INTER / 2)), ho_f((size_t)M * (INTER / 2)), htmp(INTER);
        const float *hep[8], *hop[8];
        for (int i = 0; i < M; i++) {
            const float w = wt[i];
            for (int c = 0; c < INTER; c++) {
                const float g_ = std::min(yg[i][c], CLAMP);
                const float u_ = std::min(std::max(yu[i][c], -CLAMP), CLAMP);
                htmp[c] = w * (g_ / (1.f + std::exp(-g_)) * u_);
            }
            q_fp8_row_sc(htmp.data(), INTER);
            hep[i] = he_f.data() + (size_t)i * (INTER / 2);
            hop[i] = ho_f.data() + (size_t)i * (INTER / 2);
            mxfp4_cpu::prep_row_scalar(htmp.data(), INTER, (float*)hep[i], (float*)hop[i]);
        }
        mxfp4_cpu::matvec_scalar(mv[2].q, (const uint8_t*)mv[2].s, INTER, 0, D, hep, hop, M, y2);
        return;
    }

    // Fast AVX2 15-bit INT16 vpmaddwd multi-row single-read path!
    alignas(64) int16_t xeo[8 * D];
    alignas(64) float xsc[8 * (D / 32)];
    const int16_t* xep[8];
    const float* xscp[8];
    for (int i = 0; i < M; i++) {
        xep[i] = xeo + (size_t)i * D;
        xscp[i] = xsc + (size_t)i * (D / 32);
        mxfp4_cpu::quant_row_bf16_i16_avx2(&xg[(size_t)i * D], D, (int16_t*)xep[i], (float*)xscp[i]);
    }
    mxfp4_cpu::matvec_i16_avx2(mv[0].q, (const uint8_t*)mv[0].s, D, 0, INTER, xep, xscp, M, yg, INTER);
    mxfp4_cpu::matvec_i16_avx2(mv[1].q, (const uint8_t*)mv[1].s, D, 0, INTER, xep, xscp, M, yu, INTER);

    alignas(64) int16_t heo[8 * INTER];
    alignas(64) float hsc[8 * (INTER / 32)];
    alignas(64) float htmp[INTER];
    const int16_t* hep[8];
    const float* hscp[8];
    for (int i = 0; i < M; i++) {
        const float w = wt[i];
        for (int c = 0; c < INTER; c++) {
            const float g_ = std::min(yg[i][c], CLAMP);
            const float u_ = std::min(std::max(yu[i][c], -CLAMP), CLAMP);
            htmp[c] = w * (g_ / (1.f + std::exp(-g_)) * u_);
        }
        q_fp8_row_sc(htmp, INTER);
        hep[i] = heo + (size_t)i * INTER;
        hscp[i] = hsc + (size_t)i * (INTER / 32);
        mxfp4_cpu::quant_row_f32_i16_avx2(htmp, INTER, (int16_t*)hep[i], (float*)hscp[i]);
    }
    mxfp4_cpu::matvec_i16_avx2(mv[2].q, (const uint8_t*)mv[2].s, INTER, 0, D, hep, hscp, M, y2, D);
}

static void pf_job_fp4(const PfCpu::Job& J, const uint16_t* xq, const int8_t* xe, bool scalar_mode,
                       uint16_t* xg, float* h13) {
    for (int i0 = 0; i0 < J.m; i0 += 8) {
        pf_job_fp4_chunk(J, i0, std::min(8, J.m - i0), xq, xe, scalar_mode, xg, h13);
    }
}

void PfCpu::worker(int id) {
    (void)id;
    std::vector<uint16_t> xg((size_t)8 * D), hq((size_t)8 * INTER);
    std::vector<float> h13((size_t)8 * 2 * INTER);
    uint64_t seen = 0;
    while (true) {
        uint64_t g;
        int spins = 0;
        while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            if (++spins < 20000) __builtin_ia32_pause();
            else gen_.wait(seen, std::memory_order_acquire);
        }
        seen = g;
        if (quit_) return;
        int ps = 0;
        if (prep_st_.compare_exchange_strong(ps, 1, std::memory_order_acq_rel)) {
            if (prep_) prep_();
            const int64_t t0_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            t_comp0_ns_.store(t0_ns, std::memory_order_release);
            prep_st_.store(2, std::memory_order_release);
        }
        while (prep_st_.load(std::memory_order_acquire) != 2) __builtin_ia32_pause();
        long ns = 0;
        for (int j; (j = next_.fetch_add(1, std::memory_order_relaxed)) < nj_;) {
            const auto t0 = std::chrono::steady_clock::now();
            const Job& J = jobs_[j];
            if (J.fmt == XF_FP4) {
                pf_job_fp4(J, xq_, xe_, scalar_mode_, xg.data(), h13.data());
            } else if (!scalar_mode_) {
                if (isa_ == 1) cpu_avx512::pf_job(J, xq_, xe_, xg.data(), h13.data(), hq.data());
                else if (isa_ == 2) cpu_skx::pf_job(J, xq_, xe_, xg.data(), h13.data(), hq.data());
                else cpu_avx2::pf_job(J, xq_, xe_, xg.data(), h13.data(), hq.data());
            }
            dn_[j].store(1, std::memory_order_release);
            ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        }
        busy_ns_.fetch_add(ns, std::memory_order_relaxed);
        if (fin_.fetch_add(1, std::memory_order_acq_rel) + 1 == (int)th_.size()) {
            const int64_t t1_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            wall_ns_.store(std::max<long>(0L, (long)(t1_ns - t_comp0_ns_.load(std::memory_order_acquire))),
                           std::memory_order_release);
        }
    }
}

}  // namespace dsv4
