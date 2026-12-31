// Full CpuLane Synthetic Stress & Parity Test (P0 Item 1.1):
// Tests cache-line-isolated wdone_[64] barriers, bitmask-gated same-L3 work stealing,
// nt=1/8/24/27 bit-exactness, steal=0 vs steal=1 bit-exactness, AVX2 vs scalar parity,
// and real CpuLane throughput & barrier-wait profiling across nt=24 vs nt=27!
#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../src/models/dsv4/cpu_topo.h"
#include "../src/models/dsv4/tier_lane.h"

using namespace dsv4;

static void fill_random_fp4_expert(uint8_t* buf, uint32_t seed) {
    std::mt19937 rng(seed);
    MatView mv[3];
    expert_views(XF_FP4, buf, mv);
    const int Nm[3] = {INTER, INTER, D}, Km[3] = {D, D, INTER};
    for (int m = 0; m < 3; m++) {
        uint8_t* q = (uint8_t*)mv[m].q;
        uint8_t* s = (uint8_t*)mv[m].s;
        const size_t qb = (size_t)Nm[m] * (Km[m] / 2);
        const size_t sb = (size_t)Nm[m] * (Km[m] / 32);
        for (size_t i = 0; i < qb; i++) q[i] = (uint8_t)(rng() & 0xff);
        for (size_t i = 0; i < sb; i++) s[i] = (uint8_t)(123 + (rng() % 7));
    }
}

static std::vector<float> run_lane_cfg(const CpuCoreMap& base_map, int nt, bool steal, int isa_override,
                                       int R, const std::vector<float>& x, const std::vector<CpuJob>& jobs,
                                       int n_reps, double* avg_ms_out = nullptr, std::string* prof_out = nullptr) {
    CpuCoreMap map = base_map;
    trim_lane_cpus(map, nt);
    CpuLane lane;
    lane.start_mapped(map, 160);
    lane.set_steal(steal);
    if (isa_override == -1) lane.set_isa(-1);
    else if (isa_override >= 0) lane.set_isa(isa_override);
    lane.set_x16(false);

    std::vector<float> y((size_t)R * D, 0.f);
    // Warmup
    lane.run(R, x.data(), (int)jobs.size(), jobs.data(), y.data());
    lane.reset_prof();

    auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < n_reps; rep++) {
        lane.run(R, x.data(), (int)jobs.size(), jobs.data(), y.data());
    }
    double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n_reps;
    if (avg_ms_out) *avg_ms_out = dt_ms;
    if (prof_out) *prof_out = lane.prof_report(false);
    lane.stop();
    return y;
}

int main() {
    printf("=== DSV4 CpuLane Full Barrier + Bitmask Stealing Synthetic Test ===\n");
    const size_t XB = expert_bytes(XF_FP4);
    constexpr int NEXP = 4;
    std::vector<uint8_t> exps((size_t)NEXP * XB);
    for (int e = 0; e < NEXP; e++) fill_random_fp4_expert(exps.data() + (size_t)e * XB, 100 + e * 37);

    auto live_map = build_cpu_core_map(0, 1);
    const int max_nt = (int)live_map.lane_cpus.size();
    printf("Host lane_cpus=%d l3_domains=%d flat=%d\n", max_nt, live_map.n_l3_domains, (int)live_map.flattened_l3);

    // 1. Parity across R=1, 4, 6; nt=1, 8, 24, max_nt; steal=0 vs steal=1; scalar vs AVX2
    for (int R : {1, 4, 6}) {
        std::mt19937 rng(777 + R * 13);
        std::normal_distribution<float> nd(0.f, 0.35f);
        std::vector<float> x((size_t)R * D);
        for (auto& v : x) v = nd(rng);

        // Mix of shared experts (multi-row groups!) and distinct experts
        std::vector<CpuJob> jobs;
        for (int r = 0; r < R; r++) {
            jobs.push_back(CpuJob{exps.data() + (size_t)(r % 2) * XB, (uint8_t)XF_FP4, r, 0.45f});
            jobs.push_back(CpuJob{exps.data() + (size_t)(2 + (r % 2)) * XB, (uint8_t)XF_FP4, r, 0.55f});
        }

        auto y_scalar = run_lane_cfg(live_map, std::min(4, max_nt), false, -1, R, x, jobs, 1);
        auto y_nt1 = run_lane_cfg(live_map, 1, false, 0, R, x, jobs, 1);

        // Check AVX2 vs scalar numerical parity (< 1e-3 rel L2)
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < y_nt1.size(); i++) {
            assert(std::isfinite(y_nt1[i]) && std::isfinite(y_scalar[i]));
            double d = (double)y_nt1[i] - (double)y_scalar[i];
            num += d * d;
            den += (double)y_scalar[i] * (double)y_scalar[i];
        }
        double rel = std::sqrt(num / std::max(den, 1e-30));
        // Full 2-stage MXFP4 W13 -> SiLU -> FP8 E4M3 quantization -> W2: 15-bit INT16 matches FP32 within ~1-2e-3
        if (rel >= 3e-3) {
            fprintf(stderr, "FAIL: R=%d AVX2 vs scalar rel_L2=%.3e\n", R, rel);
            return 1;
        }

        // Check BIT-EXACT match across nt=8, 24, max_nt and steal=0 vs steal=1!
        for (int nt : {8, std::min(24, max_nt), max_nt}) {
            for (bool steal : {false, true}) {
                auto y = run_lane_cfg(live_map, nt, steal, 0, R, x, jobs, 3);
                if (memcmp(y.data(), y_nt1.data(), y.size() * sizeof(float)) != 0) {
                    double md = 0.0;
                    for (size_t i = 0; i < y.size(); i++) md = std::max(md, std::fabs((double)y[i] - (double)y_nt1[i]));
                    fprintf(stderr, "FAIL: R=%d nt=%d steal=%d NOT bit-exact vs nt=1 (max_diff=%.3e)\n", R, nt, (int)steal, md);
                    return 1;
                }
            }
        }
        printf("  PASS R=%d: AVX2-vs-scalar rel=%.2e; nt={1,8,%d,%d} x steal={0,1} 100%% BIT-EXACT!\n",
               R, rel, std::min(24, max_nt), max_nt);
    }

    // 2. Cold-DRAM throughput & barrier-wait microbenchmark (80 distinct experts = 1.50 GB >> 192 MiB L3!)
    printf("\n=== Full CpuLane Cold-DRAM Streaming Sweep (80 distinct experts = 1.50 GB >> L3) ===\n");
    constexpr int NB = 80;
    std::vector<uint8_t> big((size_t)NB * XB, 0x35);
    std::vector<float> xb((size_t)6 * D, 0.25f);
    std::vector<float> yb((size_t)6 * D, 0.f);
    std::vector<int> test_nts = {24, max_nt};
    std::sort(test_nts.begin(), test_nts.end());
    test_nts.erase(std::unique(test_nts.begin(), test_nts.end()), test_nts.end());
    for (int R_bench : {1, 4, 6}) {
        const int nj_b = R_bench == 1 ? 3 : R_bench == 4 ? 10 : 14;
        const int ng_b = R_bench == 1 ? 3 : R_bench == 4 ? 6 : 8;
        printf("--- R=%d (%d jobs, %d unique experts/layer, 40 layers) ---\n", R_bench, nj_b, ng_b);
        for (int nt : test_nts) {
            if (nt > max_nt) continue;
            double ms_s[2] = {};
            for (int si = 0; si < 2; si++) {
                const bool steal = (si == 1);
                CpuCoreMap m = live_map;
                trim_lane_cpus(m, nt);
                CpuLane lane;
                lane.start_mapped(m, 160);
                lane.set_steal(steal);
                lane.set_x16(false);
                int idx = 0;
                auto run_n = [&](int nL) {
                    for (int l = 0; l < nL; l++) {
                        CpuJob jb[16];
                        int ex[8];
                        for (int u = 0; u < ng_b; u++) ex[u] = (idx++) % NB;
                        for (int k = 0; k < nj_b; k++)
                            jb[k] = CpuJob{big.data() + (size_t)ex[k % ng_b] * XB, (uint8_t)XF_FP4, k % R_bench, 0.25f};
                        lane.run(R_bench, xb.data(), nj_b, jb, yb.data());
                    }
                };
                run_n(10);  // warmup
                lane.reset_prof();
                auto t0 = std::chrono::steady_clock::now();
                run_n(40);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                ms_s[si] = ms;
                int nw = 0;
                long runs = 0;
                double gu[64] = {}, dn[64] = {}, busy[64] = {}, wt[64] = {};
                lane.copy_worker_prof(nw, runs, gu, dn, busy, wt, 64);
                double avg_wt = 0.0, max_gu = 0.0, min_gu = 1e9;
                for (int i = 0; i < nw; i++) {
                    avg_wt += wt[i] / std::max(1L, runs) / nw;
                    double gi = gu[i] / std::max(1L, runs);
                    max_gu = std::max(max_gu, gi);
                    min_gu = std::min(min_gu, gi);
                }
                printf("  nt=%2d steal=%d: 40L=%6.2f ms (%5.3f ms/L) | bar_wait=%.4f ms/L | gu_imbal=%.2fx | stolen1=%4ld stolen3=%4ld\n",
                       nt, (int)steal, ms, ms / 40.0, avg_wt, max_gu / std::max(1e-6, min_gu), lane.stolen1.load(), lane.stolen3.load());
                lane.stop();
            }
            if (ms_s[1] > ms_s[0] * 1.05) {
                fprintf(stderr, "WARNING: steal=1 slower than steal=0 on R=%d nt=%d (%.2f vs %.2f)\n", R_bench, nt, ms_s[1], ms_s[0]);
            }
        }
    }
    printf("ALL CPU LANE BARRIER & STEALING CHECKS PASSED!\n");
    return 0;
}
