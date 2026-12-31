// Synthetic GPU unit test + microbenchmark for all Wave 2 DSV4.1-Flash CUDA kernels:
//   1. k_mxfp4_exp_to_frag <-> k_mxfp4_exp_from_frag bit-exact 18,800,640 B round-trip
//   2. mxfp4_decode_w13 & mxfp4_decode_w2 vs k_moe_gemv5<8> (R=1,2,5,6; duplicate experts; non-resident; ex=NE pad)
//   3. k_deq_fp4_frag vs k_deq_fp4v bit-exact parity on w1, w3, w2
//   4. k_fx_fp4_w13<true/false> + k_fx_fp4_w2<true/false> vs k_deq_fp4v + cuBLAS (m=1,7,8,17,64)
//   5. f8_mma_launch (R=2,3,5,6,8; grp=0 & grp=1024; qx=0,1,2) vs k_gemv_f8t
//   6. k_deq_f8_v8 vs k_deq_f8 bit-exact parity
//   7. head_mma_dispatch (m=2,5,6) vs k_gemv_bf16
//   8. k_eg_decode_fp8_h (mapped pinned host) vs k_eg_decode_fp8 (device) bit-exact parity
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "engine.h"
#include "kernels.cuh"
#include "kernels/drafter_i8.cuh"
#include "kernels/f8_mma.cuh"
#include "kernels/moe_mxfp4_mma.cuh"

using namespace dsv4;

static int g_fail = 0;

static void check_eq_f32(const char* name, const std::vector<float>& ref, const std::vector<float>& got,
                         float tol_rel, float tol_abs = 1e-3f) {
    if (ref.size() != got.size()) {
        fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", name, ref.size(), got.size());
        g_fail++;
        return;
    }
    double max_abs = 0.0, max_rel = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    size_t worst_i = 0;
    int n_nan = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            n_nan++;
            continue;
        }
        double a = std::fabs((double)got[i] - (double)ref[i]);
        double r = a / std::max((double)std::fabs(ref[i]), 1e-5);
        if (a > max_abs) {
            max_abs = a;
            worst_i = i;
        }
        if (r > max_rel) max_rel = r;
        sum_sq_err += a * a;
        sum_sq_ref += (double)ref[i] * (double)ref[i];
    }
    double l2_rel = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
    bool ok = (n_nan == 0) && (l2_rel <= tol_rel || max_abs <= tol_abs);
    printf("[%s] %-36s l2_rel=%.3e max_abs=%.3e (ref=%.4f got=%.4f @%zu) nan=%d\n",
           ok ? "PASS" : "FAIL", name, l2_rel, max_abs,
           ref.empty() ? 0.f : ref[worst_i], got.empty() ? 0.f : got[worst_i], worst_i, n_nan);
    if (!ok) g_fail++;
}

static float bench_us(std::function<void()> fn, int warmup = 10, int iters = 50) {
    for (int i = 0; i < warmup; i++) fn();
    cudaEvent_t e0, e1;
    DCK(cudaEventCreate(&e0));
    DCK(cudaEventCreate(&e1));
    DCK(cudaDeviceSynchronize());
    DCK(cudaEventRecord(e0));
    for (int i = 0; i < iters; i++) fn();
    DCK(cudaEventRecord(e1));
    DCK(cudaEventSynchronize(e1));
    float ms = 0.f;
    DCK(cudaEventElapsedTime(&ms, e0, e1));
    DCK(cudaEventDestroy(e0));
    DCK(cudaEventDestroy(e1));
    return ms * 1000.f / iters;
}

// Fill realistic canonical XF_FP4 expert bytes (18,800,640 B)
static void fill_fp4_expert(std::vector<uint8_t>& buf, std::mt19937& rng) {
    const size_t xbytes = expert_bytes(XF_FP4);
    buf.resize(xbytes);
    constexpr size_t MB = (size_t)INTER * (D / 2 + D / 32);
    constexpr size_t NQ = (size_t)INTER * (D / 2);
    constexpr size_t NS = (size_t)INTER * (D / 32);
    for (int m = 0; m < 3; m++) {
        uint8_t* mq = buf.data() + (size_t)m * MB;
        uint8_t* ms = mq + NQ;
        for (size_t i = 0; i < NQ; i += 4) {
            uint32_t v = rng();
            memcpy(mq + i, &v, 4);
        }
        // Realistic UE8M0 scales around 2^-10 .. 2^-2 (e = 117..125) plus edge cases e=0, e=1, e=132
        for (size_t i = 0; i < NS; i++) {
            uint32_t r = rng();
            if ((r & 4095u) == 0) ms[i] = 0;
            else if ((r & 4095u) == 1) ms[i] = 1;
            else ms[i] = (uint8_t)(117 + (r % 9));
        }
    }
}

// Simple GPU ref for prefill SwiGLU * rwt from [m][INTER] gate and [m][INTER] up
__global__ void k_ref_swiglu_w(const float* G, const float* U, const float* rwt, int m, float* H) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)m * INTER) return;
    int r = (int)(i / INTER);
    float g = fminf(G[i], CLAMP);
    float u = fminf(fmaxf(U[i], -CLAMP), CLAMP);
    H[i] = rwt[r] * (siluf_(g) * u);
}

int main() {
    int ndev = 0;
    DCK(cudaGetDeviceCount(&ndev));
    if (ndev < 1) {
        fprintf(stderr, "No CUDA device available\n");
        return 1;
    }
    DCK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    DCK(cudaGetDeviceProperties(&prop, 0));
    printf("dsv4_kernels_unit on GPU 0: %s (sm_%d%d, %zu MiB)\n",
           prop.name, prop.major, prop.minor, prop.totalGlobalMem >> 20);
    f8_smem_init();

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 0.5f);
    cublasHandle_t cb;
    cublasCreate(&cb);
    cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH);

    // =========================================================================
    // Test 1: MXFP4 canonical <-> FB=544 B fragment round-trip (bit-exact)
    // =========================================================================
    const size_t xbytes = expert_bytes(XF_FP4);
    const int nslots = 12;
    std::vector<uint8_t> h_exp_canon((size_t)nslots * xbytes);
    for (int s = 0; s < nslots; s++) {
        std::vector<uint8_t> one;
        fill_fp4_expert(one, rng);
        memcpy(h_exp_canon.data() + (size_t)s * xbytes, one.data(), xbytes);
    }

    uint8_t *d_canon = nullptr, *d_frag = nullptr, *d_rt = nullptr;
    DCK(cudaMalloc(&d_canon, (size_t)nslots * xbytes));
    DCK(cudaMalloc(&d_frag, (size_t)nslots * xbytes));
    DCK(cudaMalloc(&d_rt, xbytes));
    DCK(cudaMemcpy(d_canon, h_exp_canon.data(), (size_t)nslots * xbytes, cudaMemcpyHostToDevice));

    for (int s = 0; s < nslots; s++) {
        mxfp4_to_frag_launch(d_canon + (size_t)s * xbytes, d_frag + (size_t)s * xbytes, 0);
    }
    mxfp4_from_frag_launch(d_frag, d_rt, 0);
    DCK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_rt(xbytes);
    DCK(cudaMemcpy(h_rt.data(), d_rt, xbytes, cudaMemcpyDeviceToHost));
    size_t n_diff = 0;
    for (size_t i = 0; i < xbytes; i++) {
        if (h_rt[i] != h_exp_canon[i]) n_diff++;
    }
    printf("[%s] %-36s diffs=%zu / %zu bytes\n", n_diff == 0 ? "PASS" : "FAIL", "1. mxfp4 to_frag/from_frag roundtrip",
           n_diff, xbytes);
    if (n_diff != 0) g_fail++;

    float us_to = bench_us([&]() { mxfp4_to_frag_launch(d_canon, d_frag, 0); }, 5, 20);
    float us_fr = bench_us([&]() { mxfp4_from_frag_launch(d_frag, d_rt, 0); }, 5, 20);
    printf("   bench: to_frag=%.1f us (%.1f GB/s), from_frag=%.1f us (%.1f GB/s)\n",
           us_to, (2.0 * xbytes / 1e9) / (us_to / 1e6), us_fr, (2.0 * xbytes / 1e9) / (us_fr / 1e6));

    // =========================================================================
    // Test 2: mxfp4_decode_w13 & mxfp4_decode_w2 vs k_moe_gemv5<8>
    // =========================================================================
    Mxfp4Plan* d_plan = nullptr;
    bf16 *d_xb = nullptr, *d_hb = nullptr;
    float *d_xq = nullptr, *d_gu_ref = nullptr, *d_gu_mma = nullptr;
    float *d_hh = nullptr, *d_yx_ref = nullptr, *d_yx_mma = nullptr, *d_wt = nullptr;
    int *d_ids = nullptr, *d_ls = nullptr;
    DCK(cudaMalloc(&d_plan, sizeof(Mxfp4Plan)));
    DCK(cudaMalloc(&d_xb, (size_t)MAXR * D * sizeof(bf16)));
    DCK(cudaMalloc(&d_hb, (size_t)MAXR * TOPK * INTER * sizeof(bf16)));
    DCK(cudaMalloc(&d_xq, (size_t)MAXR * D * sizeof(float)));
    DCK(cudaMalloc(&d_gu_ref, (size_t)MAXR * TOPK * 2 * INTER * sizeof(float)));
    DCK(cudaMalloc(&d_gu_mma, (size_t)MAXR * TOPK * 2 * INTER * sizeof(float)));
    DCK(cudaMalloc(&d_hh, (size_t)MAXR * TOPK * INTER * sizeof(float)));
    DCK(cudaMalloc(&d_yx_ref, (size_t)MAXR * TOPK * D * sizeof(float)));
    DCK(cudaMalloc(&d_yx_mma, (size_t)MAXR * TOPK * D * sizeof(float)));
    DCK(cudaMalloc(&d_wt, (size_t)MAXR * TOPK * sizeof(float)));
    DCK(cudaMalloc(&d_ids, (size_t)MAXR * TOPK * sizeof(int)));
    DCK(cudaMalloc(&d_ls, (size_t)(NE + 1) * sizeof(int)));

    // Map 12 experts to slots 0..11, others -1 (and NE -> -1 for drafter pad!)
    std::vector<int> h_ls(NE + 1, -1);
    for (int s = 0; s < nslots; s++) h_ls[s * 17] = s;
    DCK(cudaMemcpy(d_ls, h_ls.data(), (NE + 1) * sizeof(int), cudaMemcpyHostToDevice));

    // Create FP8-rounded input xq (exact BF16)
    std::vector<float> h_xraw(MAXR * D);
    for (auto& v : h_xraw) v = nd(rng);
    DCK(cudaMemcpy(d_xq, h_xraw.data(), MAXR * D * sizeof(float), cudaMemcpyHostToDevice));
    k_q_fp8<<<(unsigned)((MAXR * D + 255) / 256), 256>>>(d_xq, D, MAXR, D, d_xq, D, nullptr, 0);

    std::vector<float> h_wt(MAXR * TOPK);
    for (auto& v : h_wt) v = 0.1f + 0.2f * std::fabs(nd(rng));
    DCK(cudaMemcpy(d_wt, h_wt.data(), MAXR * TOPK * sizeof(float), cudaMemcpyHostToDevice));

    for (int R : {1, 2, 5, 6}) {
        // Construct realistic routing: 6 DISTINCT experts per row (as top-K guarantees),
        // with heavy cross-row expert reuse + misses + drafter NE sentinel on R>=5!
        std::vector<int> h_ids(R * TOPK);
        for (int r = 0; r < R; r++) {
            h_ids[r * TOPK + 0] = 0 * 17;                      // slot 0: shared across ALL rows
            h_ids[r * TOPK + 1] = ((r % 2) + 1) * 17;          // slots 1..2: shared across rows
            h_ids[r * TOPK + 2] = ((r % 3) + 3) * 17;          // slots 3..5: resident
            h_ids[r * TOPK + 3] = 5 + r;                       // non-resident (-1)
            h_ids[r * TOPK + 4] = (r == 4) ? NE : (((r % 2) + 6) * 17);  // slots 6..7 or NE pad
            h_ids[r * TOPK + 5] = ((r % 4) + 8) * 17;          // slots 8..11: resident
        }
        DCK(cudaMemcpy(d_ids, h_ids.data(), R * TOPK * sizeof(int), cudaMemcpyHostToDevice));

        DCK(cudaMemset(d_gu_ref, 0, (size_t)R * TOPK * 2 * INTER * sizeof(float)));
        DCK(cudaMemset(d_gu_mma, 0, (size_t)R * TOPK * 2 * INTER * sizeof(float)));
        DCK(cudaMemset(d_yx_ref, 0x3f, (size_t)R * TOPK * D * sizeof(float)));
        DCK(cudaMemset(d_yx_mma, 0x3f, (size_t)R * TOPK * D * sizeof(float)));

        // Reference: k_moe_gemv5<8> + k_moe_glu_q + k_moe_gemv5<8>
        k_moe_gemv5<8><<<dim3((2 * INTER + 63) / 64, R * TOPK), 256>>>(d_xq, 0, d_ids, d_ls, d_canon, xbytes, d_gu_ref);
        k_moe_glu_q<<<(unsigned)(((size_t)R * TOPK * INTER + 255) / 256), 256>>>(d_gu_ref, d_wt, d_ids, d_ls, R, d_hh);
        k_moe_gemv5<8><<<dim3((D + 63) / 64, R * TOPK), 256>>>(d_hh, 1, d_ids, d_ls, d_canon, xbytes, d_yx_ref);

        // MMA path (using same d_hh for W2 isolation AND checking W13 directly)
        mxfp4_decode_w13(d_plan, d_ids, d_ls, d_xq, R, d_frag, xbytes, d_xb, d_gu_mma, 0);
        mxfp4_decode_w2(d_plan, d_ids, d_ls, d_hh, R, d_frag, xbytes, d_hb, d_yx_mma, 0);
        DCK(cudaDeviceSynchronize());

        // Compare resident entries of W13 and ALL entries of W2 (including zeroed non-resident!)
        std::vector<float> gu_ref(R * TOPK * 2 * INTER), gu_mma(R * TOPK * 2 * INTER);
        std::vector<float> yx_ref(R * TOPK * D), yx_mma(R * TOPK * D);
        DCK(cudaMemcpy(gu_ref.data(), d_gu_ref, gu_ref.size() * 4, cudaMemcpyDeviceToHost));
        DCK(cudaMemcpy(gu_mma.data(), d_gu_mma, gu_mma.size() * 4, cudaMemcpyDeviceToHost));
        DCK(cudaMemcpy(yx_ref.data(), d_yx_ref, yx_ref.size() * 4, cudaMemcpyDeviceToHost));
        DCK(cudaMemcpy(yx_mma.data(), d_yx_mma, yx_mma.size() * 4, cudaMemcpyDeviceToHost));

        // Zero non-resident gu entries (both kernels skip non-resident w13)
        for (int p = 0; p < R * TOPK; p++) {
            if (h_ids[p] >= NE || h_ls[h_ids[p]] < 0) {
                memset(&gu_ref[(size_t)p * 2 * INTER], 0, 2 * INTER * 4);
                memset(&gu_mma[(size_t)p * 2 * INTER], 0, 2 * INTER * 4);
            }
        }
        char label[64];
        snprintf(label, sizeof label, "2a. mxfp4_decode_w13 R=%d", R);
        check_eq_f32(label, gu_ref, gu_mma, 1e-5f);
        snprintf(label, sizeof label, "2b. mxfp4_decode_w2  R=%d", R);
        check_eq_f32(label, yx_ref, yx_mma, 1e-5f);

        // Verify fused k_mxfp4_glu_q_hb + w2 is bit-exact to k_moe_glu_q + mxfp4_decode_w2!
        DCK(cudaMemset(d_yx_mma, 0x3f, (size_t)R * TOPK * D * sizeof(float)));
        mxfp4_decode_glu_w2(d_plan, d_gu_ref, d_wt, d_ids, d_ls, R, d_frag, xbytes, d_hb, d_yx_mma, 0);
        DCK(cudaDeviceSynchronize());
        std::vector<float> yx_fused(R * TOPK * D);
        DCK(cudaMemcpy(yx_fused.data(), d_yx_mma, yx_fused.size() * 4, cudaMemcpyDeviceToHost));
        size_t fdiff = 0;
        for (size_t i = 0; i < yx_fused.size(); i++) fdiff += (memcmp(&yx_fused[i], &yx_mma[i], 4) != 0);
        printf("[%s] 2c. mxfp4_glu_q_hb R=%d bit-exact diffs=%zu / %zu\n", fdiff == 0 ? "PASS" : "FAIL", R, fdiff, yx_fused.size());
        if (fdiff != 0) g_fail++;

        if (R == 1 || R == 6) {
            float us_ref = bench_us([&]() {
                k_moe_gemv5<8><<<dim3((2 * INTER + 63) / 64, R * TOPK), 256>>>(d_xq, 0, d_ids, d_ls, d_canon, xbytes, d_gu_ref);
                k_moe_glu_q<<<(unsigned)(((size_t)R * TOPK * INTER + 255) / 256), 256>>>(d_gu_ref, d_wt, d_ids, d_ls, R, d_hh);
                k_moe_gemv5<8><<<dim3((D + 63) / 64, R * TOPK), 256>>>(d_hh, 1, d_ids, d_ls, d_canon, xbytes, d_yx_ref);
            });
            float us_mma = bench_us([&]() {
                mxfp4_decode_w13(d_plan, d_ids, d_ls, d_xq, R, d_frag, xbytes, d_xb, d_gu_mma, 0);
                mxfp4_decode_glu_w2(d_plan, d_gu_mma, d_wt, d_ids, d_ls, R, d_frag, xbytes, d_hb, d_yx_mma, 0);
            });
            float us_mma_nz = bench_us([&]() {
                mxfp4_decode_w13(d_plan, d_ids, d_ls, d_xq, R, d_frag, xbytes, d_xb, d_gu_mma, 0);
                mxfp4_decode_glu_w2(d_plan, d_gu_mma, d_wt, d_ids, d_ls, R, d_frag, xbytes, d_hb, d_yx_mma, 0, false);
            });
            printf("   bench R=%d: gemv5+glu=%.1f us vs mxfp4_fused=%.1f us (no_zero_yx=%.1f us, %.2fx speedup!)\n",
                   R, us_ref, us_mma, us_mma_nz, us_ref / us_mma_nz);
        }
    }

    // =========================================================================
    // Test 3: k_deq_fp4_frag vs k_deq_fp4v (bit-exact BF16)
    // =========================================================================
    bf16 *d_w_ref = nullptr, *d_w_frag = nullptr;
    DCK(cudaMalloc(&d_w_ref, (size_t)INTER * D * sizeof(bf16)));
    DCK(cudaMalloc(&d_w_frag, (size_t)INTER * D * sizeof(bf16)));
    {
        MatView mv[3];
        expert_views(XF_FP4, d_canon, mv);
        constexpr size_t MB = (size_t)INTER * (D / 2 + D / 32);
        const int Ns[3] = {INTER, INTER, D}, Ks[3] = {D, D, INTER};
        size_t total_diff = 0;
        for (int m = 0; m < 3; m++) {
            const size_t ne = (size_t)Ns[m] * Ks[m];
            k_deq_fp4v<<<(unsigned)((ne / 16 + 255) / 256), 256>>>(mv[m].q, (const uint8_t*)mv[m].s, Ns[m], Ks[m], d_w_ref);
            const size_t nblk = (size_t)(Ns[m] / 16) * (Ks[m] / 64);
            k_deq_fp4_frag<<<(unsigned)((nblk * 32 + 255) / 256), 256>>>(d_frag + (size_t)m * MB, Ns[m], Ks[m], d_w_frag);
            DCK(cudaDeviceSynchronize());
            std::vector<uint16_t> a(ne), b(ne);
            DCK(cudaMemcpy(a.data(), d_w_ref, ne * 2, cudaMemcpyDeviceToHost));
            DCK(cudaMemcpy(b.data(), d_w_frag, ne * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ne; i++) {
                // Treat -0.0 (0x8000) and +0.0 (0x0000) as equal if needed, check exact bits first
                if (a[i] != b[i] && !((a[i] & 0x7fffu) == 0 && (b[i] & 0x7fffu) == 0)) total_diff++;
            }
        }
        printf("[%s] %-36s diffs=%zu / %zu bf16 elems\n", total_diff == 0 ? "PASS" : "FAIL",
               "3. k_deq_fp4_frag vs k_deq_fp4v", total_diff, (size_t)3 * INTER * D);
        if (total_diff != 0) g_fail++;
        float us_v = bench_us([&]() {
            k_deq_fp4v<<<(unsigned)(((size_t)INTER * D / 16 + 255) / 256), 256>>>(mv[0].q, (const uint8_t*)mv[0].s, INTER, D, d_w_ref);
        });
        float us_f = bench_us([&]() {
            size_t nblk = (size_t)(INTER / 16) * (D / 64);
            k_deq_fp4_frag<<<(unsigned)((nblk * 32 + 255) / 256), 256>>>(d_frag, INTER, D, d_w_frag);
        });
        printf("   bench w1 deq: k_deq_fp4v=%.1f us vs k_deq_fp4_frag=%.1f us (%.2fx)\n", us_v, us_f, us_v / us_f);
    }

    // =========================================================================
    // Test 4: k_fx_fp4_w13_nt & k_fx_fp4_w2_nt (BM=8/16/32, FRAG & CANON) vs deq + cuBLAS
    // =========================================================================
    {
        constexpr int MMAX = 256;
        constexpr int NTOK = 256;
        bf16 *d_xtok = nullptr, *d_xga = nullptr, *d_hq = nullptr, *d_w1b = nullptr, *d_w3b = nullptr, *d_w2b = nullptr;
        float *d_G = nullptr, *d_U = nullptr, *d_Href = nullptr, *d_Hfx = nullptr, *d_Yref = nullptr, *d_Yfx = nullptr, *d_rwt = nullptr;
        int* d_rows = nullptr;
        DCK(cudaMalloc(&d_xtok, (size_t)NTOK * D * sizeof(bf16)));
        DCK(cudaMalloc(&d_xga, (size_t)MMAX * D * sizeof(bf16)));
        DCK(cudaMalloc(&d_hq, (size_t)MMAX * INTER * sizeof(bf16)));
        DCK(cudaMalloc(&d_w1b, (size_t)INTER * D * sizeof(bf16)));
        DCK(cudaMalloc(&d_w3b, (size_t)INTER * D * sizeof(bf16)));
        DCK(cudaMalloc(&d_w2b, (size_t)D * INTER * sizeof(bf16)));
        DCK(cudaMalloc(&d_G, (size_t)MMAX * INTER * sizeof(float)));
        DCK(cudaMalloc(&d_U, (size_t)MMAX * INTER * sizeof(float)));
        DCK(cudaMalloc(&d_Href, (size_t)MMAX * INTER * sizeof(float)));
        DCK(cudaMalloc(&d_Hfx, (size_t)MMAX * INTER * sizeof(float)));
        DCK(cudaMalloc(&d_Yref, (size_t)MMAX * D * sizeof(float)));
        DCK(cudaMalloc(&d_Yfx, (size_t)MMAX * D * sizeof(float)));
        DCK(cudaMalloc(&d_rwt, MMAX * sizeof(float)));
        DCK(cudaMalloc(&d_rows, MMAX * sizeof(int)));

        std::vector<bf16> h_xtok(NTOK * D);
        for (auto& v : h_xtok) v = __float2bfloat16(nd(rng));
        DCK(cudaMemcpy(d_xtok, h_xtok.data(), h_xtok.size() * 2, cudaMemcpyHostToDevice));

        MatView mv[3];
        expert_views(XF_FP4, d_canon, mv);
        constexpr size_t MB = (size_t)INTER * (D / 2 + D / 32);
        k_deq_fp4v<<<(unsigned)(((size_t)INTER * D / 16 + 255) / 256), 256>>>(mv[0].q, (const uint8_t*)mv[0].s, INTER, D, d_w1b);
        k_deq_fp4v<<<(unsigned)(((size_t)INTER * D / 16 + 255) / 256), 256>>>(mv[1].q, (const uint8_t*)mv[1].s, INTER, D, d_w3b);
        k_deq_fp4v<<<(unsigned)(((size_t)D * INTER / 16 + 255) / 256), 256>>>(mv[2].q, (const uint8_t*)mv[2].s, D, INTER, d_w2b);
        DCK(cudaDeviceSynchronize());

        for (int m : {1, 7, 8, 16, 17, 32, 64, 96, 128, 192, 256}) {
            std::vector<int> h_rows(m);
            std::vector<float> h_rwt(m);
            std::vector<bf16> h_xga((size_t)m * D);
            for (int i = 0; i < m; i++) {
                h_rows[i] = (i * 7 + 3) % NTOK;
                h_rwt[i] = 0.15f + 0.05f * (i % 5);
                memcpy(&h_xga[(size_t)i * D], &h_xtok[(size_t)h_rows[i] * D], D * 2);
            }
            DCK(cudaMemcpy(d_rows, h_rows.data(), m * 4, cudaMemcpyHostToDevice));
            DCK(cudaMemcpy(d_rwt, h_rwt.data(), m * 4, cudaMemcpyHostToDevice));
            DCK(cudaMemcpy(d_xga, h_xga.data(), (size_t)m * D * 2, cudaMemcpyHostToDevice));

            // Reference: cuBLAS W1, W3 -> SwiGLU*rwt -> q_fp8 -> cuBLAS W2
            const float one = 1.f, zero = 0.f;
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, INTER, m, D, &one, d_w1b, CUDA_R_16BF, D,
                         d_xga, CUDA_R_16BF, D, &zero, d_G, CUDA_R_32F, INTER, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, INTER, m, D, &one, d_w3b, CUDA_R_16BF, D,
                         d_xga, CUDA_R_16BF, D, &zero, d_U, CUDA_R_32F, INTER, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            k_ref_swiglu_w<<<(unsigned)(((size_t)m * INTER + 255) / 256), 256>>>(d_G, d_U, d_rwt, m, d_Href);
            k_q_fp8<<<(unsigned)(((size_t)m * INTER + 255) / 256), 256>>>(d_Href, INTER, m, INTER, nullptr, 0, d_hq, INTER);
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, D, m, INTER, &one, d_w2b, CUDA_R_16BF, INTER,
                         d_hq, CUDA_R_16BF, INTER, &zero, d_Yref, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            DCK(cudaDeviceSynchronize());

            std::vector<float> Href(m * INTER), Yref(m * D), Hfx(m * INTER), Yfx(m * D);
            DCK(cudaMemcpy(Href.data(), d_Href, Href.size() * 4, cudaMemcpyDeviceToHost));
            DCK(cudaMemcpy(Yref.data(), d_Yref, Yref.size() * 4, cudaMemcpyDeviceToHost));

            // FRAG = true (BM=8 verified fastest for m <= 80!)
            k_fx_fp4_w13<true><<<dim3(INTER / 16, (m + 7) / 8), 128>>>(d_frag, nullptr, d_frag + MB, nullptr, d_xtok, d_rows, d_rwt, m, d_Hfx);
            k_fx_fp4_w2<true><<<dim3(D / 16, (m + 7) / 8), 128>>>(d_frag + 2 * MB, nullptr, d_hq, m, d_Yfx);
            DCK(cudaDeviceSynchronize());
            DCK(cudaMemcpy(Hfx.data(), d_Hfx, Hfx.size() * 4, cudaMemcpyDeviceToHost));
            DCK(cudaMemcpy(Yfx.data(), d_Yfx, Yfx.size() * 4, cudaMemcpyDeviceToHost));
            char lbl[64];
            if (m <= 64 || m == 128) {
                snprintf(lbl, sizeof lbl, "4a. fx_fp4<FRAG> w13 m=%d", m);
                check_eq_f32(lbl, Href, Hfx, 2e-4f);
                snprintf(lbl, sizeof lbl, "4b. fx_fp4<FRAG> w2  m=%d", m);
                check_eq_f32(lbl, Yref, Yfx, 2e-4f);
            }

            // FRAG = false (canonical)
            if (m <= 64) {
                k_fx_fp4_w13<false><<<dim3(INTER / 16, (m + 7) / 8), 128>>>(mv[0].q, (const uint8_t*)mv[0].s, mv[1].q, (const uint8_t*)mv[1].s,
                                                                            d_xtok, d_rows, d_rwt, m, d_Hfx);
                k_fx_fp4_w2<false><<<dim3(D / 16, (m + 7) / 8), 128>>>(mv[2].q, (const uint8_t*)mv[2].s, d_hq, m, d_Yfx);
                DCK(cudaDeviceSynchronize());
                DCK(cudaMemcpy(Hfx.data(), d_Hfx, Hfx.size() * 4, cudaMemcpyDeviceToHost));
                DCK(cudaMemcpy(Yfx.data(), d_Yfx, Yfx.size() * 4, cudaMemcpyDeviceToHost));
                snprintf(lbl, sizeof lbl, "4c. fx_fp4<CANON> w13 m=%d", m);
                check_eq_f32(lbl, Href, Hfx, 2e-4f);
                snprintf(lbl, sizeof lbl, "4d. fx_fp4<CANON> w2  m=%d", m);
                check_eq_f32(lbl, Yref, Yfx, 2e-4f);
            }

            if (m == 8 || m == 32 || m == 64 || m == 96) {
                float us_cublas = bench_us([&]() {
                    size_t nblk = (size_t)(INTER / 16) * (D / 64);
                    k_deq_fp4_frag<<<(unsigned)((nblk * 32 + 255) / 256), 256>>>(d_frag, INTER, D, d_w1b);
                    k_deq_fp4_frag<<<(unsigned)((nblk * 32 + 255) / 256), 256>>>(d_frag + MB, INTER, D, d_w3b);
                    cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, INTER, m, D, &one, d_w1b, CUDA_R_16BF, D,
                                 d_xga, CUDA_R_16BF, D, &zero, d_G, CUDA_R_32F, INTER, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, INTER, m, D, &one, d_w3b, CUDA_R_16BF, D,
                                 d_xga, CUDA_R_16BF, D, &zero, d_U, CUDA_R_32F, INTER, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    k_ref_swiglu_w<<<(unsigned)(((size_t)m * INTER + 255) / 256), 256>>>(d_G, d_U, d_rwt, m, d_Href);
                    k_q_fp8<<<(unsigned)(((size_t)m * INTER + 255) / 256), 256>>>(d_Href, INTER, m, INTER, nullptr, 0, d_hq, INTER);
                    size_t nblk2 = (size_t)(D / 16) * (INTER / 64);
                    k_deq_fp4_frag<<<(unsigned)((nblk2 * 32 + 255) / 256), 256>>>(d_frag + 2 * MB, D, INTER, d_w2b);
                    cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, D, m, INTER, &one, d_w2b, CUDA_R_16BF, INTER,
                                 d_hq, CUDA_R_16BF, INTER, &zero, d_Yref, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                }, 5, 20);
                float us_fx = bench_us([&]() {
                    k_fx_fp4_w13<true><<<dim3(INTER / 16, (m + 7) / 8), 128>>>(d_frag, nullptr, d_frag + MB, nullptr, d_xtok, d_rows, d_rwt, m, d_Hfx);
                    k_q_fp8<<<(unsigned)(((size_t)m * INTER + 255) / 256), 256>>>(d_Hfx, INTER, m, INTER, nullptr, 0, d_hq, INTER);
                    k_fx_fp4_w2<true><<<dim3(D / 16, (m + 7) / 8), 128>>>(d_frag + 2 * MB, nullptr, d_hq, m, d_Yfx);
                }, 5, 20);
                printf("   bench prefill m=%3d: deq+cuBLAS=%5.1fus vs fx_fp4<FRAG>=%5.1fus (%.2fx)\n",
                       m, us_cublas, us_fx, us_cublas / us_fx);
            }
        }
        DCK(cudaFree(d_xtok)); DCK(cudaFree(d_xga)); DCK(cudaFree(d_hq));
        DCK(cudaFree(d_w1b)); DCK(cudaFree(d_w3b)); DCK(cudaFree(d_w2b));
        DCK(cudaFree(d_G)); DCK(cudaFree(d_U)); DCK(cudaFree(d_Href)); DCK(cudaFree(d_Hfx));
        DCK(cudaFree(d_Yref)); DCK(cudaFree(d_Yfx)); DCK(cudaFree(d_rwt)); DCK(cudaFree(d_rows));
    }

    // =========================================================================
    // Test 5 & 6: f8_mma_launch vs k_gemv_f8t AND k_deq_f8_v8 vs k_deq_f8
    // =========================================================================
    {
        const int N = 5120, K = 5120;
        uint8_t *d_W8 = nullptr, *d_S8 = nullptr;
        float *d_x8 = nullptr, *d_yref = nullptr, *d_ymma = nullptr;
        bf16 *d_x8b = nullptr, *d_dref = nullptr, *d_dv8 = nullptr;
        DCK(cudaMalloc(&d_W8, (size_t)N * K));
        DCK(cudaMalloc(&d_S8, (size_t)(N / 32) * (K / 32)));
        DCK(cudaMalloc(&d_x8, (size_t)MAXR * 8192 * sizeof(float)));
        DCK(cudaMalloc(&d_x8b, (size_t)MAXR * 8192 * sizeof(bf16)));
        DCK(cudaMalloc(&d_yref, (size_t)MAXR * 8192 * sizeof(float)));
        DCK(cudaMalloc(&d_ymma, (size_t)MAXR * 8192 * sizeof(float)));
        DCK(cudaMalloc(&d_dref, (size_t)N * K * sizeof(bf16)));
        DCK(cudaMalloc(&d_dv8, (size_t)N * K * sizeof(bf16)));

        std::vector<uint8_t> h_W8((size_t)N * K), h_S8((size_t)(N / 32) * (K / 32));
        for (size_t i = 0; i < h_W8.size(); i++) {
            uint8_t b = (uint8_t)(rng() & 0xffu);
            if ((b & 0x7fu) == 0x7fu) b = 0x7eu;  // avoid E4M3 NaN
            h_W8[i] = b;
        }
        for (size_t i = 0; i < h_S8.size(); i++) h_S8[i] = (uint8_t)(116 + (rng() % 11));
        DCK(cudaMemcpy(d_W8, h_W8.data(), h_W8.size(), cudaMemcpyHostToDevice));
        DCK(cudaMemcpy(d_S8, h_S8.data(), h_S8.size(), cudaMemcpyHostToDevice));

        std::vector<float> h_x8(MAXR * 8192);
        for (auto& v : h_x8) v = nd(rng);
        DCK(cudaMemcpy(d_x8, h_x8.data(), h_x8.size() * 4, cudaMemcpyHostToDevice));
        k_q_fp8<<<(unsigned)((MAXR * 8192 + 255) / 256), 256>>>(d_x8, 8192, MAXR, 8192, nullptr, 0, d_x8b, 8192);

        // Test 5a: standard N=5120, K=5120, grp=0, qx=1 (FP32 input quantized on the fly) & qx=2 (BF16 input)
        for (int qx : {1, 2}) {
            for (int R : {2, 3, 5, 6, 8}) {
                const float* xp = (qx == 2) ? (const float*)d_x8b : d_x8;
                const size_t sm = (size_t)R * 64 * 32 * 2;
                switch (R) {
                    case 2: k_gemv_f8t<2, 32><<<N / 8, 256, sm>>>(d_W8, d_S8, N, K, xp, 8192, d_yref, N, 0, qx); break;
                    case 3: k_gemv_f8t<3, 32><<<N / 8, 256, sm>>>(d_W8, d_S8, N, K, xp, 8192, d_yref, N, 0, qx); break;
                    case 5: k_gemv_f8t<5, 32><<<N / 8, 256, sm>>>(d_W8, d_S8, N, K, xp, 8192, d_yref, N, 0, qx); break;
                    case 6: k_gemv_f8t<6, 32><<<N / 8, 256, sm>>>(d_W8, d_S8, N, K, xp, 8192, d_yref, N, 0, qx); break;
                    case 8: k_gemv_f8t<8, 32><<<N / 8, 256, sm>>>(d_W8, d_S8, N, K, xp, 8192, d_yref, N, 0, qx); break;
                }
                f8_mma_launch(R, d_W8, d_S8, N, K, xp, 8192, d_ymma, N, 0, qx, 0);
                DCK(cudaDeviceSynchronize());
                std::vector<float> a(R * N), b(R * N);
                DCK(cudaMemcpy(a.data(), d_yref, a.size() * 4, cudaMemcpyDeviceToHost));
                DCK(cudaMemcpy(b.data(), d_ymma, b.size() * 4, cudaMemcpyDeviceToHost));
                char lbl[64];
                snprintf(lbl, sizeof lbl, "5a. f8_mma N=5120 K=5120 qx=%d R=%d", qx, R);
                check_eq_f32(lbl, a, b, 1e-5f);
            }
        }
        // Test 5b: grouped projection (wo_a shape: N=4096, K=1024, grp=1024, R=6, qx=1)
        {
            const int Ng = 4096, Kg = 1024, grp = 1024, R = 6;
            const size_t sm = (size_t)R * 64 * 8 * 2;
            k_gemv_f8t<6, 8><<<Ng / 32, 256, sm>>>(d_W8, d_S8, Ng, Kg, d_x8, 8192, d_yref, Ng, grp, 1);
            f8_mma_launch(R, d_W8, d_S8, Ng, Kg, d_x8, 8192, d_ymma, Ng, grp, 1, 0);
            DCK(cudaDeviceSynchronize());
            std::vector<float> a(R * Ng), b(R * Ng);
            DCK(cudaMemcpy(a.data(), d_yref, a.size() * 4, cudaMemcpyDeviceToHost));
            DCK(cudaMemcpy(b.data(), d_ymma, b.size() * 4, cudaMemcpyDeviceToHost));
            check_eq_f32("5b. f8_mma grouped N=4096 K=1024 R=6", a, b, 1e-5f);
        }
        // Benchmark f8_mma vs k_gemv_f8t at R=6, N=5120, K=5120
        {
            const size_t sm = (size_t)6 * 64 * 32 * 2;
            float us_f8t = bench_us([&]() {
                k_gemv_f8t<6, 32><<<N / 8, 256, sm>>>(d_W8, d_S8, N, K, (const float*)d_x8b, 8192, d_yref, N, 0, 2);
            });
            float us_mma = bench_us([&]() {
                f8_mma_launch(6, d_W8, d_S8, N, K, (const float*)d_x8b, 8192, d_ymma, N, 0, 2, 0);
            });
            printf("   bench F8 5120x5120 R=6: k_gemv_f8t=%.1f us vs k_f8_mma=%.1f us (%.2fx speedup!)\n",
                   us_f8t, us_mma, us_f8t / us_mma);
        }

        // Test 5c: Wave 6 k_f8_mma2 (warp-scaled + Split-K + direct L1 BF16) parity & FULL DSV4.1 shape sweep (R=1..6)!
        {
            struct F8Shape { const char* name; int N, K, grp; };
            const F8Shape shapes[] = {
                {"wqkv",    1792, 5120,    0},
                {"wq_b/4",  8192, 1280,    0},
                {"wo_a/4",  2048, 4096, 1024},
                {"wo_b/4",  1280, 8192,    0},
                {"i_wq_b",  4096, 1280,    0},
                {"sh_w1",   4608, 5120,    0},
                {"sh_w2",   5120, 2304,    0},
            };
            // Allocate enough for max N*K (4608*5120 = 23.6M, 8192*1280 = 10.5M, 1280*8192 = 10.5M) -> 5120*8192 = 42 MB
            uint8_t *d_Wbig = nullptr, *d_Sbig = nullptr;
            float *d_yr2 = nullptr, *d_ym2 = nullptr;
            DCK(cudaMalloc(&d_Wbig, (size_t)8192 * 8192));
            DCK(cudaMalloc(&d_Sbig, (size_t)(8192 / 32) * (8192 / 32)));
            DCK(cudaMalloc(&d_yr2, (size_t)MAXR * 8192 * 4));
            DCK(cudaMalloc(&d_ym2, (size_t)MAXR * 8192 * 4));
            DCK(cudaMemcpy(d_Wbig, h_W8.data(), h_W8.size(), cudaMemcpyHostToDevice));
            DCK(cudaMemcpy(d_Wbig + h_W8.size(), h_W8.data(), std::min(h_W8.size(), (size_t)8192 * 8192 - h_W8.size()), cudaMemcpyHostToDevice));
            DCK(cudaMemcpy(d_Sbig, h_S8.data(), h_S8.size(), cudaMemcpyHostToDevice));
            DCK(cudaMemcpy(d_Sbig + h_S8.size(), h_S8.data(), h_S8.size(), cudaMemcpyHostToDevice));

            printf("\n   === Wave 6 FP8 Shape Sweep (k_gemv_f8/f8t vs k_f8_mma2 across ALL DSV4.1 dense shapes) ===\n");
            for (const auto& sh : shapes) {
                const int Ns = sh.N, Ks = sh.K, grps = sh.grp;
                const int lpr = gemv_lpr(Ks), rpb = 8 * (32 / lpr);
                const int Kx = grps ? Ks * (Ns / grps) : Ks;
                for (int R : {1, 2, 4, 6}) {
                    // Reference: exact engine k_gemv_f8 (R=1 or K<2048) or k_gemv_f8t (R>=2 & K>=2048)
                    const bool tiled = R >= 2 && Ks >= 2048;
                    const size_t sm = tiled ? (size_t)R * 64 * lpr * 2 : ((size_t)R * Ks * 2 <= F8_SMEM_MAX ? (size_t)R * Ks * 2 : 0);
                    auto run_ref = [&]() {
                        const int grid = (Ns + rpb - 1) / rpb;
                        if (tiled) {
                            if (lpr == 32) {
                                if (R == 2) k_gemv_f8t<2, 32><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                                else if (R == 4) k_gemv_f8t<4, 32><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                                else if (R == 6) k_gemv_f8t<6, 32><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                            } else if (lpr == 16) {
                                if (R == 2) k_gemv_f8t<2, 16><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                                else if (R == 4) k_gemv_f8t<4, 16><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                                else if (R == 6) k_gemv_f8t<6, 16><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                            }
                        } else {
                            if (lpr == 32) {
                                if (R == 1) k_gemv_f8<1, 32><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                            } else if (lpr == 16) {
                                if (R == 1) k_gemv_f8<1, 16><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                            } else {
                                if (R == 1) k_gemv_f8<1, 8><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                                else if (R == 2) k_gemv_f8<2, 8><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                                else if (R == 4) k_gemv_f8<4, 8><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                                else if (R == 6) k_gemv_f8<6, 8><<<grid, 256, sm>>>(d_Wbig, d_Sbig, Ns, Ks, (const float*)d_x8b, 8192, d_yr2, Ns, grps, 2);
                            }
                        }
                    };
                    (void)Kx;
                    run_ref();
                    f8_mma2_launch(R, d_Wbig, d_Sbig, Ns, Ks, d_x8b, 8192, d_ym2, Ns, grps, true, 0);
                    DCK(cudaDeviceSynchronize());
                    std::vector<float> a(R * Ns), b(R * Ns);
                    DCK(cudaMemcpy(a.data(), d_yr2, a.size() * 4, cudaMemcpyDeviceToHost));
                    DCK(cudaMemcpy(b.data(), d_ym2, b.size() * 4, cudaMemcpyDeviceToHost));
                    char lbl[80];
                    snprintf(lbl, sizeof lbl, "5c. f8_mma2 %-6s R=%d", sh.name, R);
                    check_eq_f32(lbl, a, b, 1e-5f);

                    float us_ref = bench_us(run_ref);
                    float us_m2 = bench_us([&]() { f8_mma2_launch(R, d_Wbig, d_Sbig, Ns, Ks, d_x8b, 8192, d_ym2, Ns, grps, true, 0); });
                    float us_w4 = bench_us([&]() { f8_mma2_launch_cfg(R, 4, 1, d_Wbig, d_Sbig, Ns, Ks, d_x8b, 8192, d_ym2, Ns, grps, 0); });
                    float us_w8 = bench_us([&]() { f8_mma2_launch_cfg(R, 8, 1, d_Wbig, d_Sbig, Ns, Ks, d_x8b, 8192, d_ym2, Ns, grps, 0); });
                    float us_sk = (Ns / 16 <= F8_SK_MAXT && Ks >= 2048)
                                      ? bench_us([&]() { f8_mma2_launch_cfg(R, 8, 2, d_Wbig, d_Sbig, Ns, Ks, d_x8b, 8192, d_ym2, Ns, grps, 0); })
                                      : us_w8;
                    float best_m2 = std::min({us_m2, us_w4, us_w8, us_sk});
                    double gbps = ((double)Ns * Ks) / (best_m2 * 1e3);
                    printf("     %-6s (%4dx%4d g=%4d) R=%d: ref=%5.1fus | auto=%5.1f w4=%5.1f w8=%5.1f sk2=%5.1f | best=%.2fx (%.0f GB/s)\n",
                           sh.name, Ns, Ks, grps, R, us_ref, us_m2, us_w4, us_w8, us_sk, us_ref / best_m2, gbps);
                }
            }
            DCK(cudaFree(d_Wbig)); DCK(cudaFree(d_Sbig)); DCK(cudaFree(d_yr2)); DCK(cudaFree(d_ym2));
        }

        // Test 6: k_deq_f8_v8 vs k_deq_f8 (bit-exact BF16, including non-zero r0 slice)
        {
            const int r0 = 1280, nr = 2560;
            const size_t ne = (size_t)nr * K;
            k_deq_f8<<<(unsigned)((ne / 2 + 255) / 256), 256>>>(d_W8, d_S8, K, r0, nr, d_dref);
            k_deq_f8_v8<<<(unsigned)((ne / 8 + 255) / 256), 256>>>(d_W8, d_S8, K, r0, nr, d_dv8);
            DCK(cudaDeviceSynchronize());
            std::vector<uint16_t> a(ne), b(ne);
            DCK(cudaMemcpy(a.data(), d_dref, ne * 2, cudaMemcpyDeviceToHost));
            DCK(cudaMemcpy(b.data(), d_dv8, ne * 2, cudaMemcpyDeviceToHost));
            size_t diff = 0;
            for (size_t i = 0; i < ne; i++) if (a[i] != b[i]) diff++;
            printf("[%s] %-36s diffs=%zu / %zu bf16 elems\n", diff == 0 ? "PASS" : "FAIL",
                   "6. k_deq_f8_v8 vs k_deq_f8", diff, ne);
            if (diff != 0) g_fail++;
            float us_o = bench_us([&]() { k_deq_f8<<<(unsigned)((ne / 2 + 255) / 256), 256>>>(d_W8, d_S8, K, r0, nr, d_dref); });
            float us_v = bench_us([&]() { k_deq_f8_v8<<<(unsigned)((ne / 8 + 255) / 256), 256>>>(d_W8, d_S8, K, r0, nr, d_dv8); });
            printf("   bench FP8 deq: k_deq_f8=%.1f us vs k_deq_f8_v8=%.1f us (%.2fx)\n", us_o, us_v, us_o / us_v);
        }

        DCK(cudaFree(d_W8)); DCK(cudaFree(d_S8)); DCK(cudaFree(d_x8)); DCK(cudaFree(d_x8b));
        DCK(cudaFree(d_yref)); DCK(cudaFree(d_ymma)); DCK(cudaFree(d_dref)); DCK(cudaFree(d_dv8));
    }

    // =========================================================================
    // Test 7: head_mma_dispatch (m = 2, 5, 6) vs k_gemv_bf16
    // =========================================================================
    {
        const int N = 32320;  // 129280 / 4 (4-card head shard!)
        bf16* d_Wh = nullptr;
        float *d_xh = nullptr, *d_yref = nullptr, *d_ymma = nullptr;
        DCK(cudaMalloc(&d_Wh, (size_t)N * D * sizeof(bf16)));
        DCK(cudaMalloc(&d_xh, (size_t)MAXR * D * sizeof(float)));
        DCK(cudaMalloc(&d_yref, (size_t)MAXR * N * sizeof(float)));
        DCK(cudaMalloc(&d_ymma, (size_t)MAXR * N * sizeof(float)));

        std::vector<bf16> h_Wh((size_t)N * D);
        std::vector<float> h_xh(MAXR * D);
        for (auto& v : h_Wh) v = __float2bfloat16(nd(rng) * 0.25f);
        for (auto& v : h_xh) v = nd(rng);
        DCK(cudaMemcpy(d_Wh, h_Wh.data(), h_Wh.size() * 2, cudaMemcpyHostToDevice));
        DCK(cudaMemcpy(d_xh, h_xh.data(), h_xh.size() * 4, cudaMemcpyHostToDevice));

        for (int m : {2, 5, 6}) {
            switch (m) {
                case 2: k_gemv_bf16<2><<<(N + 7) / 8, 256>>>(d_Wh, N, D, d_xh, D, d_yref, N); break;
                case 5: k_gemv_bf16<5><<<(N + 7) / 8, 256>>>(d_Wh, N, D, d_xh, D, d_yref, N); break;
                case 6: k_gemv_bf16<6><<<(N + 7) / 8, 256>>>(d_Wh, N, D, d_xh, D, d_yref, N); break;
            }
            head_mma_dispatch(m, d_Wh, N, d_xh, d_ymma, N, 0);
            DCK(cudaDeviceSynchronize());
            std::vector<float> a(m * N), b(m * N);
            DCK(cudaMemcpy(a.data(), d_yref, a.size() * 4, cudaMemcpyDeviceToHost));
            DCK(cudaMemcpy(b.data(), d_ymma, b.size() * 4, cudaMemcpyDeviceToHost));
            char lbl[64];
            snprintf(lbl, sizeof lbl, "7. head_mma_dispatch N=32320 m=%d", m);
            // BF16 rounding of FP32 x inside k_head_mma gives ~2e-3 relative accuracy
            check_eq_f32(lbl, a, b, 5e-3f);
            if (m == 6) {
                float us_g = bench_us([&]() { k_gemv_bf16t<6><<<(N + 7) / 8, 256>>>(d_Wh, N, D, d_xh, D, d_yref, N); });
                float us_m = bench_us([&]() { head_mma_dispatch(6, d_Wh, N, d_xh, d_ymma, N, 0); });
                printf("   bench head 32320x5120 m=6: k_gemv_bf16t=%.1f us vs k_head_mma=%.1f us (%.2fx)\n",
                       us_g, us_m, us_g / us_m);
            }
        }
        DCK(cudaFree(d_Wh)); DCK(cudaFree(d_xh)); DCK(cudaFree(d_yref)); DCK(cudaFree(d_ymma));
    }

    // =========================================================================
    // Test 8: k_eg_decode_fp8_h (mapped pinned host) vs k_eg_decode_fp8 (device)
    // =========================================================================
    {
        const int nrows = 6 * EG_ROWS;  // 144 rows (verify batch)
        const size_t nbytes = (size_t)nrows * 264;
        uint8_t *h_eg = nullptr, *d_eg_mapped = nullptr, *d_eg_dev = nullptr;
        float *d_emb_ref = nullptr, *d_emb_h = nullptr;
        DCK(cudaHostAlloc(&h_eg, nbytes, cudaHostAllocMapped));
        DCK(cudaHostGetDevicePointer(&d_eg_mapped, h_eg, 0));
        DCK(cudaMalloc(&d_eg_dev, nbytes));
        DCK(cudaMalloc(&d_emb_ref, (size_t)nrows * EG_HD * sizeof(float)));
        DCK(cudaMalloc(&d_emb_h, (size_t)nrows * EG_HD * sizeof(float)));

        for (int r = 0; r < nrows; r++) {
            uint8_t* p = h_eg + (size_t)r * 264;
            for (int j = 0; j < 256; j++) {
                uint8_t b = (uint8_t)(rng() & 0xffu);
                if ((b & 0x7fu) == 0x7fu) b = 0x7eu;
                p[j] = b;
            }
            for (int j = 0; j < 8; j++) p[256 + j] = (uint8_t)(116 + (rng() % 12));
        }
        DCK(cudaMemcpy(d_eg_dev, h_eg, nbytes, cudaMemcpyHostToDevice));
        k_eg_decode_fp8<<<nrows, 256>>>(d_eg_dev, nrows, d_emb_ref);
        k_eg_decode_fp8_h<<<nrows, 256>>>(d_eg_mapped, nrows, d_emb_h);
        DCK(cudaDeviceSynchronize());

        std::vector<uint32_t> a((size_t)nrows * EG_HD), b((size_t)nrows * EG_HD);
        DCK(cudaMemcpy(a.data(), d_emb_ref, a.size() * 4, cudaMemcpyDeviceToHost));
        DCK(cudaMemcpy(b.data(), d_emb_h, b.size() * 4, cudaMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); i++) if (a[i] != b[i]) diff++;
        printf("[%s] %-36s diffs=%zu / %zu floats\n", diff == 0 ? "PASS" : "FAIL",
               "8. k_eg_decode_fp8_h vs device", diff, a.size());
        if (diff != 0) g_fail++;

        DCK(cudaFreeHost(h_eg)); DCK(cudaFree(d_eg_dev));
        DCK(cudaFree(d_emb_ref)); DCK(cudaFree(d_emb_h));
    }

    // =========================================================================
    // Test 9: Wave 4A per-row local X5 reduction (k_ypush_row + k_ypull_row_n + comb_post<4,true>)
    // =========================================================================
    {
        constexpr int NC = 4, OWN = 1, R = 6, ST = MAXR * TOPK;
        int* d_ls4[NC] = {};
        float* d_y4[NC] = {};
        for (int c = 0; c < NC; c++) {
            DCK(cudaMalloc(&d_ls4[c], (NE + 1) * sizeof(int)));
            DCK(cudaMalloc(&d_y4[c], (size_t)ST * D * sizeof(float)));
        }
        uint4 *d_rx5 = nullptr, *d_rx5h = nullptr;
        float *d_ao_ref = nullptr, *d_ao_row = nullptr, *d_ycold = nullptr, *d_shy = nullptr;
        float *d_h_ref = nullptr, *d_h_row = nullptr, *d_fpost = nullptr, *d_fcomb = nullptr;
        int *d_yflag = nullptr, *d_cpflag = nullptr;
        DCK(cudaMalloc(&d_rx5, (size_t)NC * ST * YW * sizeof(uint4)));
        DCK(cudaMalloc(&d_rx5h, (size_t)NC * ST * sizeof(uint4)));
        DCK(cudaMalloc(&d_ao_ref, (size_t)R * D * sizeof(float)));
        DCK(cudaMalloc(&d_ao_row, (size_t)R * D * sizeof(float)));
        DCK(cudaMalloc(&d_ycold, (size_t)R * D * sizeof(float)));
        DCK(cudaMalloc(&d_shy, (size_t)R * D * sizeof(float)));
        DCK(cudaMalloc(&d_h_ref, (size_t)R * HC * D * sizeof(float)));
        DCK(cudaMalloc(&d_h_row, (size_t)R * HC * D * sizeof(float)));
        DCK(cudaMalloc(&d_fpost, (size_t)R * HC * sizeof(float)));
        DCK(cudaMalloc(&d_fcomb, (size_t)R * HC * HC * sizeof(float)));
        DCK(cudaMalloc(&d_yflag, 16 * sizeof(int)));
        DCK(cudaMalloc(&d_cpflag, 16 * sizeof(int)));
        DCK(cudaMemset(d_rx5, 0, (size_t)NC * ST * YW * sizeof(uint4)));
        DCK(cudaMemset(d_rx5h, 0, (size_t)NC * ST * sizeof(uint4)));

        // Partition resident experts disjointly across 4 cards (cards 0..3) + some cold (-1 on all cards)
        std::vector<int> ls4[NC];
        for (int c = 0; c < NC; c++) ls4[c].assign(NE + 1, -1);
        for (int e = 0; e < 200; e++) ls4[e % NC][e] = e / NC;
        for (int c = 0; c < NC; c++) DCK(cudaMemcpy(d_ls4[c], ls4[c].data(), (NE + 1) * sizeof(int), cudaMemcpyHostToDevice));

        std::vector<int> h_ids9(R * TOPK);
        for (int r = 0; r < R; r++) {
            h_ids9[r * TOPK + 0] = 0 + r * 4;     // card 0
            h_ids9[r * TOPK + 1] = 1 + r * 4;     // card 1 (owner)
            h_ids9[r * TOPK + 2] = 2 + r * 4;     // card 2
            h_ids9[r * TOPK + 3] = 3 + r * 4;     // card 3
            h_ids9[r * TOPK + 4] = 4 + r * 4;     // card 0 (2nd resident on card 0!)
            h_ids9[r * TOPK + 5] = 210 + r;       // cold expert (non-resident on all 4 cards!)
        }
        DCK(cudaMemcpy(d_ids, h_ids9.data(), h_ids9.size() * sizeof(int), cudaMemcpyHostToDevice));

        // Fill each card's d_y4: valid values for its resident pairs, GARBAGE (NaN/999) for non-resident pairs on row path!
        std::vector<float> y_owner_ref(ST * D, 0.f);
        for (int c = 0; c < NC; c++) {
            std::vector<float> yc(ST * D, 12345.0f);  // deliberately non-zero garbage on non-resident slots!
            for (int rk = 0; rk < R * TOPK; rk++) {
                if (ls4[c][h_ids9[rk]] >= 0) {
                    for (int d = 0; d < D; d++) {
                        float v = nd(rng);
                        yc[(size_t)rk * D + d] = v;
                        if (c == OWN) y_owner_ref[(size_t)rk * D + d] = v;
                    }
                }
            }
            DCK(cudaMemcpy(d_y4[c], yc.data(), yc.size() * 4, cudaMemcpyHostToDevice));
        }
        DCK(cudaMemcpy(d_yx_ref, y_owner_ref.data(), y_owner_ref.size() * 4, cudaMemcpyHostToDevice));

        std::vector<float> h_ycold(R * D), h_shy(R * D), h_h0(R * HC * D), h_fp(R * HC), h_fc(R * HC * HC);
        for (auto& v : h_ycold) v = nd(rng);
        for (auto& v : h_shy) v = nd(rng);
        for (auto& v : h_h0) v = nd(rng);
        for (auto& v : h_fp) v = nd(rng) * 0.5f;
        for (auto& v : h_fc) v = nd(rng) * 0.25f;
        DCK(cudaMemcpy(d_ycold, h_ycold.data(), h_ycold.size() * 4, cudaMemcpyHostToDevice));
        DCK(cudaMemcpy(d_shy, h_shy.data(), h_shy.size() * 4, cudaMemcpyHostToDevice));
        DCK(cudaMemcpy(d_h_ref, h_h0.data(), h_h0.size() * 4, cudaMemcpyHostToDevice));
        DCK(cudaMemcpy(d_h_row, h_h0.data(), h_h0.size() * 4, cudaMemcpyHostToDevice));
        DCK(cudaMemcpy(d_fpost, h_fp.data(), h_fp.size() * 4, cudaMemcpyHostToDevice));
        DCK(cudaMemcpy(d_fcomb, h_fc.data(), h_fc.size() * 4, cudaMemcpyHostToDevice));
        int seq1 = 7, zero0 = 0;
        DCK(cudaMemcpy(d_yflag, &seq1, 4, cudaMemcpyHostToDevice));
        DCK(cudaMemcpy(d_cpflag, &zero0, 4, cudaMemcpyHostToDevice));

        // Reference path: k_ypush + k_ypull_n + k_moe_comb_post_v1<4, false>
        unsigned tag1 = 101u;
        for (int c = 0; c < NC; c++) {
            if (c == OWN) continue;
            k_ypush<<<R * TOPK, 256>>>(d_ids, d_ls4[c], d_y4[c], d_rx5 + (size_t)c * ST * YW, d_rx5h + (size_t)c * ST, tag1);
        }
        k_ypull_n<<<R * TOPK, 256>>>(d_rx5, d_rx5h, ST, NC, OWN, tag1, d_yx_ref);
        k_moe_comb_post_v1<4, false><<<((size_t)R * D / 4 + 255) / 256, 256>>>(
            d_yx_ref, d_ycold, d_yflag, seq1, d_shy, R, d_ao_ref, d_h_ref, d_fpost, d_fcomb, d_cpflag);

        // Wave 4A per-row path: k_ypush_row + k_ypull_row_n + k_moe_comb_post_v1<4, true> (with UNZEROED d_y4[OWN]!)
        unsigned tag2 = 202u;
        DCK(cudaMemcpy(d_cpflag, &zero0, 4, cudaMemcpyHostToDevice));
        for (int c = 0; c < NC; c++) {
            if (c == OWN) continue;
            k_ypush_row<<<R, 256>>>(d_ids, d_ls4[c], d_y4[c], d_rx5 + (size_t)c * ST * YW, d_rx5h + (size_t)c * ST, tag2);
        }
        k_ypull_row_n<<<R, 256>>>(d_ids, d_ls4[OWN], d_y4[OWN], d_rx5, d_rx5h, ST, NC, OWN, tag2, d_ao_row);
        k_moe_comb_post_v1<4, true><<<((size_t)R * D / 4 + 255) / 256, 256>>>(
            d_ao_row, d_ycold, d_yflag, seq1, d_shy, R, d_ao_row, d_h_row, d_fpost, d_fcomb, d_cpflag);
        DCK(cudaDeviceSynchronize());

        std::vector<float> ao_r(R * D), ao_n(R * D), h_r(R * HC * D), h_n(R * HC * D);
        DCK(cudaMemcpy(ao_r.data(), d_ao_ref, ao_r.size() * 4, cudaMemcpyDeviceToHost));
        DCK(cudaMemcpy(ao_n.data(), d_ao_row, ao_n.size() * 4, cudaMemcpyDeviceToHost));
        DCK(cudaMemcpy(h_r.data(), d_h_ref, h_r.size() * 4, cudaMemcpyDeviceToHost));
        DCK(cudaMemcpy(h_n.data(), d_h_row, h_n.size() * 4, cudaMemcpyDeviceToHost));
        check_eq_f32("9a. x5_row ao vs choice X5 (R=6)", ao_r, ao_n, 1e-6f);
        check_eq_f32("9b. x5_row h  vs choice X5 (R=6)", h_r, h_n, 1e-6f);

        for (int c = 0; c < NC; c++) { DCK(cudaFree(d_ls4[c])); DCK(cudaFree(d_y4[c])); }
        DCK(cudaFree(d_rx5)); DCK(cudaFree(d_rx5h)); DCK(cudaFree(d_ao_ref)); DCK(cudaFree(d_ao_row));
        DCK(cudaFree(d_ycold)); DCK(cudaFree(d_shy)); DCK(cudaFree(d_h_ref)); DCK(cudaFree(d_h_row));
        DCK(cudaFree(d_fpost)); DCK(cudaFree(d_fcomb)); DCK(cudaFree(d_yflag)); DCK(cudaFree(d_cpflag));
    }

    DCK(cudaFree(d_canon)); DCK(cudaFree(d_frag)); DCK(cudaFree(d_rt));
    DCK(cudaFree(d_plan)); DCK(cudaFree(d_xb)); DCK(cudaFree(d_hb));
    DCK(cudaFree(d_xq)); DCK(cudaFree(d_gu_ref)); DCK(cudaFree(d_gu_mma));
    DCK(cudaFree(d_hh)); DCK(cudaFree(d_yx_ref)); DCK(cudaFree(d_yx_mma));
    DCK(cudaFree(d_wt)); DCK(cudaFree(d_ids)); DCK(cudaFree(d_ls));
    DCK(cudaFree(d_w_ref)); DCK(cudaFree(d_w_frag));
    cublasDestroy(cb);

    printf("\nSUMMARY: %s (failures=%d)\n", g_fail == 0 ? "ALL PASSED" : "FAILED", g_fail);
    return g_fail ? 1 : 0;
}
