// Synthetic Unit Test & Persistent-Pool Streaming Benchmark for DSV4 MXFP4 CPU Lane (tier_lane_mxfp4.h)
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "../src/models/dsv4/cpu_topo.h"
#include "../src/models/dsv4/tier_lane_mxfp4.h"

using namespace dsv4;
using namespace dsv4::mxfp4_cpu;

static double check_parity(int N, int K, int M, bool test_subnormal_scale) {
    const int ng = K / 32;
    std::mt19937 rng(42 + N + K + M * 17 + (test_subnormal_scale ? 999 : 0));
    std::vector<uint8_t> q((size_t)N * (K / 2));
    std::vector<uint8_t> s((size_t)N * ng);
    for (auto& b : q) b = (uint8_t)(rng() & 0xff);
    for (size_t i = 0; i < s.size(); i++) {
        if (test_subnormal_scale && (i % 7 == 0)) s[i] = 0;
        else s[i] = (uint8_t)(122 + (rng() % 11));
    }

    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<std::vector<float>> x(M, std::vector<float>(K));
    std::vector<std::vector<float>> xe_f(M, std::vector<float>(K / 2));
    std::vector<std::vector<float>> xo_f(M, std::vector<float>(K / 2));
    std::vector<std::vector<int16_t>> xeo_i(M, std::vector<int16_t>(K));
    std::vector<std::vector<float>> xsc(M, std::vector<float>(ng));

    const float* xe_fp[8];
    const float* xo_fp[8];
    const int16_t* xeo_ip[8];
    const float* xsc_p[8];
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) {
            float v = test_subnormal_scale ? (nd(rng) * 1e20f) : nd(rng);
            if (m == M - 1 && k < 32) v = 0.f;
            x[m][k] = v;
        }
        prep_row_scalar(x[m].data(), K, xe_f[m].data(), xo_f[m].data());
        quant_row_f32_i16_avx2(x[m].data(), K, xeo_i[m].data(), xsc[m].data());
        xe_fp[m] = xe_f[m].data();
        xo_fp[m] = xo_f[m].data();
        xeo_ip[m] = xeo_i[m].data();
        xsc_p[m] = xsc[m].data();
    }

    std::vector<std::vector<float>> y_sc(M, std::vector<float>(N, 0.f));
    std::vector<std::vector<float>> y_f32(M, std::vector<float>(N, 0.f));
    std::vector<std::vector<float>> y_i16(M, std::vector<float>(N, 0.f));
    std::vector<std::vector<float>> y_i16_2r(M, std::vector<float>(N, 0.f));
    float *yp_sc[8], *yp_f32[8], *yp_i16[8], *yp_i16_2r[8];
    for (int m = 0; m < M; m++) {
        yp_sc[m] = y_sc[m].data();
        yp_f32[m] = y_f32[m].data();
        yp_i16[m] = y_i16[m].data();
        yp_i16_2r[m] = y_i16_2r[m].data();
    }

    matvec_scalar(q.data(), s.data(), K, 0, N, xe_fp, xo_fp, M, yp_sc);
    matvec_f32_avx2(q.data(), s.data(), K, 0, N, xe_fp, xo_fp, M, yp_f32, N);
    matvec_i16_avx2(q.data(), s.data(), K, 0, N, xeo_ip, xsc_p, M, yp_i16, N);
    alignas(64) int16_t xp2[8 * 5120];
    alignas(64) float sp2[8 * (5120 / 32)];
    if (M == 1) matvec_i16_packed_2r_avx2(q.data(), s.data(), K, 0, N, xeo_ip[0], xsc_p[0], 1, yp_i16_2r, N);
    else {
        pack_group_major_i16(xeo_ip, xsc_p, K, M, xp2, sp2);
        matvec_i16_packed_2r_avx2(q.data(), s.data(), K, 0, N, xp2, sp2, M, yp_i16_2r, N);
    }

    double ref_l2 = 0.0, d_f32 = 0.0, d_i16 = 0.0, d_2r = 0.0;
    for (int m = 0; m < M; m++) {
        for (int r = 0; r < N; r++) {
            double ref = y_sc[m][r];
            double df = y_f32[m][r] - ref;
            double di = y_i16[m][r] - ref;
            double d2 = y_i16_2r[m][r] - ref;
            if (!std::isfinite(y_f32[m][r]) || !std::isfinite(y_i16[m][r]) || !std::isfinite(y_i16_2r[m][r])) {
                fprintf(stderr, "FAIL: non-finite N=%d K=%d M=%d\n", N, K, M);
                exit(1);
            }
            ref_l2 += ref * ref;
            d_f32 += df * df;
            d_i16 += di * di;
            d_2r += d2 * d2;
        }
    }
    double rel_f32 = std::sqrt(d_f32 / std::max(ref_l2, 1e-30));
    double rel_i16 = std::sqrt(d_i16 / std::max(ref_l2, 1e-30));
    double rel_2r = std::sqrt(d_2r / std::max(ref_l2, 1e-30));
    if (rel_f32 > 1e-5 || rel_i16 > 1e-4 || rel_2r > 1e-4) {
        fprintf(stderr, "FAIL: N=%d K=%d M=%d sub=%d rel_f32=%.3e rel_i16=%.3e rel_2r=%.3e\n",
                N, K, M, (int)test_subnormal_scale, rel_f32, rel_i16, rel_2r);
        exit(1);
    }
    return std::max(rel_i16, rel_2r);
}

// Persistent spin-barrier pool (matches real CpuLane — zero thread-spawn noise!)
static void bench_persistent(const std::vector<int>& cpus, int nt, int M, int mode) {
    // mode: 0 = multi-row packed (ours), 1 = M1-loop over distinct DRAM matrices (realistic DRAM evict),
    //       2 = M1-loop per matrix (L2-hot repeat like bpx03 grouped single-row)
    constexpr int N = 2304, K = 5120, NMAT = 32;  // 32 x 6.267 MB = 200.5 MB (> L3)
    const size_t qb = (size_t)N * (K / 2);
    const size_t sb = (size_t)N * (K / 32);
    const size_t eb = qb + sb;

    static std::vector<uint8_t> weights;
    if (weights.size() != (size_t)NMAT * eb) {
        weights.assign((size_t)NMAT * eb, 0x35);
    }
    std::vector<int16_t> xeo((size_t)M * K, 1024);
    std::vector<float> xsc((size_t)M * (K / 32), 1e-4f);
    const int16_t* xeop[8];
    const float* xscp[8];
    for (int m = 0; m < M; m++) {
        xeop[m] = xeo.data() + (size_t)m * K;
        xscp[m] = xsc.data() + (size_t)m * (K / 32);
    }
    std::vector<int16_t> xp((size_t)M * K);
    std::vector<float> sp((size_t)M * (K / 32));
    pack_group_major_i16(xeop, xscp, K, M, xp.data(), sp.data());
    std::vector<float> out((size_t)NMAT * M * N, 0.f);

    std::atomic<int> gen{0}, done{0};
    std::atomic<bool> quit{false};
    auto worker_fn = [&](int t) {
        if (t < (int)cpus.size()) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(cpus[t], &cs);
            pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }
        const int r0 = (N * t) / nt;
        const int r1 = (N * (t + 1)) / nt;
        int seen = 0;
        while (true) {
            int g;
            while ((g = gen.load(std::memory_order_acquire)) == seen) _mm_pause();
            seen = g;
            if (quit.load(std::memory_order_relaxed)) return;
            if (mode == 0) {
                for (int e = 0; e < NMAT; e++) {
                    const uint8_t* qp = weights.data() + (size_t)e * eb;
                    float* yp[8];
                    for (int m = 0; m < M; m++) yp[m] = out.data() + ((size_t)e * M + m) * N;
                    matvec_i16_packed_avx2(qp, qp + qb, K, r0, r1, xp.data(), sp.data(), M, yp, r1);
                }
            } else if (mode == 3) {
                for (int e = 0; e < NMAT; e++) {
                    const uint8_t* qp = weights.data() + (size_t)e * eb;
                    float* yp[8];
                    for (int m = 0; m < M; m++) yp[m] = out.data() + ((size_t)e * M + m) * N;
                    matvec_i16_packed_2r_avx2(qp, qp + qb, K, r0, r1, xp.data(), sp.data(), M, yp, r1);
                }
            } else if (mode == 1) {
                // Separate DRAM pass per m (true un-grouped M1 cost)
                for (int m = 0; m < M; m++) {
                    for (int e = 0; e < NMAT; e++) {
                        const uint8_t* qp = weights.data() + (size_t)e * eb;
                        float* yp1[1] = {out.data() + ((size_t)e * M + m) * N};
                        matvec_i16_packed_avx2(qp, qp + qb, K, r0, r1, xeop[m], xscp[m], 1, yp1, r1);
                    }
                }
            } else {
                // Grouped per-matrix M1 loop (bpx03 current XF_FP4 behavior: re-reads matrix M times from L2)
                for (int e = 0; e < NMAT; e++) {
                    const uint8_t* qp = weights.data() + (size_t)e * eb;
                    for (int m = 0; m < M; m++) {
                        float* yp1[1] = {out.data() + ((size_t)e * M + m) * N};
                        matvec_i16_packed_avx2(qp, qp + qb, K, r0, r1, xeop[m], xscp[m], 1, yp1, r1);
                    }
                }
            }
            done.fetch_add(1, std::memory_order_release);
        }
    };

    // Pin worker 0 ONLY to cpus[0] during the benchmark (restore affinity after) so it NEVER collides
    // with spin-waiting workers pinned to cpus[1..nt-1]!
    cpu_set_t orig_cs;
    CPU_ZERO(&orig_cs);
    pthread_getaffinity_np(pthread_self(), sizeof(orig_cs), &orig_cs);
    if (!cpus.empty()) {
        cpu_set_t cs0;
        CPU_ZERO(&cs0);
        CPU_SET(cpus[0], &cs0);
        pthread_setaffinity_np(pthread_self(), sizeof(cs0), &cs0);
    }

    std::vector<std::thread> th;
    for (int t = 1; t < nt; t++) th.emplace_back(worker_fn, t);

    auto run_once = [&]() {
        done.store(0, std::memory_order_relaxed);
        int g = gen.load(std::memory_order_relaxed) + 1;
        gen.store(g, std::memory_order_release);
        // worker 0 inline (do NOT pin main thread to preserve OS affinity, or pin temporarily)
        const int r0 = 0, r1 = N / nt;
        if (mode == 0) {
            for (int e = 0; e < NMAT; e++) {
                const uint8_t* qp = weights.data() + (size_t)e * eb;
                float* yp[8];
                for (int m = 0; m < M; m++) yp[m] = out.data() + ((size_t)e * M + m) * N;
                matvec_i16_packed_avx2(qp, qp + qb, K, r0, r1, xp.data(), sp.data(), M, yp, r1);
            }
        } else if (mode == 3) {
            for (int e = 0; e < NMAT; e++) {
                const uint8_t* qp = weights.data() + (size_t)e * eb;
                float* yp[8];
                for (int m = 0; m < M; m++) yp[m] = out.data() + ((size_t)e * M + m) * N;
                matvec_i16_packed_2r_avx2(qp, qp + qb, K, r0, r1, xp.data(), sp.data(), M, yp, r1);
            }
        } else if (mode == 1) {
            for (int m = 0; m < M; m++)
                for (int e = 0; e < NMAT; e++) {
                    const uint8_t* qp = weights.data() + (size_t)e * eb;
                    float* yp1[1] = {out.data() + ((size_t)e * M + m) * N};
                    matvec_i16_packed_avx2(qp, qp + qb, K, r0, r1, xeop[m], xscp[m], 1, yp1, r1);
                }
        } else {
            for (int e = 0; e < NMAT; e++) {
                const uint8_t* qp = weights.data() + (size_t)e * eb;
                for (int m = 0; m < M; m++) {
                    float* yp1[1] = {out.data() + ((size_t)e * M + m) * N};
                    matvec_i16_packed_avx2(qp, qp + qb, K, r0, r1, xeop[m], xscp[m], 1, yp1, r1);
                }
            }
        }
        while (done.load(std::memory_order_acquire) < nt - 1) _mm_pause();
    };

    run_once();
    constexpr int ITERS = 6;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; it++) run_once();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / ITERS;
    quit.store(true, std::memory_order_relaxed);
    gen.fetch_add(1, std::memory_order_release);
    for (auto& t : th) t.join();
    pthread_setaffinity_np(pthread_self(), sizeof(orig_cs), &orig_cs);

    double bytes = (double)NMAT * (double)eb;
    double eff_gb_s = bytes / dt / 1e9;
    double ms_per_expert = (dt * 1e3) * (3.0 / (double)NMAT);
    const char* mname = mode == 0 ? "multi-1r" : mode == 3 ? "multi-2r" : mode == 1 ? "M1-DRAM" : "M1-grouped";
    printf("  nt=%2d M=%d %-11s: %5.2f ms / 200.5MB | eff_BW=%6.1f GB/s | %.3f ms / 18.8MB expert\n",
           nt, M, mname, dt * 1e3, eff_gb_s, ms_per_expert);
}

int main() {
    printf("=== DSV4 MXFP4 CPU Lane Synthetic Parity & Persistent-Pool Benchmark ===\n");
    double worst = 0.0;
    for (int M : {1, 2, 3, 4, 5, 6, 8}) {
        double r1 = check_parity(64, 5120, M, false);
        double r2 = check_parity(64, 2304, M, false);
        double r3 = check_parity(32, 5120, M, true);
        worst = std::max({worst, r1, r2, r3});
        printf("  PASS parity M=%d: W13 rel=%.2e, W2 rel=%.2e, subnormal(e=0) rel=%.2e\n", M, r1, r2, r3);
    }
    printf("ALL PARITY CHECKS PASSED (worst rel_err=%.2e)\n\n", worst);

    auto map = build_cpu_core_map(30, 1);
    printf("=== Wave 6 Multi-Row Sweep (nt=27): 1-row vs 2-row tiled across M=1..6 ===\n");
    for (int M : {1, 2, 3, 4, 5, 6}) {
        bench_persistent(map.lane_cpus, 27, M, 0);
        if (M >= 2) bench_persistent(map.lane_cpus, 27, M, 3);
    }
    printf("\n=== Verify Pass M=6 (nt=27): M1-DRAM vs M1-grouped(bpx03) vs Multi-1r vs Multi-2r ===\n");
    bench_persistent(map.lane_cpus, 27, 6, 1);
    bench_persistent(map.lane_cpus, 27, 6, 2);
    bench_persistent(map.lane_cpus, 27, 6, 0);
    bench_persistent(map.lane_cpus, 27, 6, 3);
    return 0;
}
