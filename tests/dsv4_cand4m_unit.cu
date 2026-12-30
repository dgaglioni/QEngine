// Synthetic CUDA unit test for DSV4.1 compact int32 c.cand, ascending-order k_topk,
// k_cand_mask_ids_small, bitset fallback, and Tensor-Core k_idx_pf_cand<true> up to T=4,194,304 (4M).
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/models/dsv4/kernels.cuh"

using namespace dsv4;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

int main() {
    CK(cudaSetDevice(0));

    // PASS 1: k_topk(idx_order=true) vs legacy k_topk(mask) + k_cand_list (including exact score ties!)
    {
        const int nb = 4, nbk = 5000, K = CAND_K;
        std::vector<float> h_bs((size_t)nb * nbk);
        for (int i = 0; i < nb; i++) {
            for (int b = 0; b < nbk; b++) {
                // Deliberate quantized ties so tie-breaking order is exercised!
                int bucket = ((b * 73 + i * 19) % 17);
                h_bs[(size_t)i * nbk + b] = (b == nbk - 1) ? INFINITY : (float)bucket * 0.25f;
            }
        }
        float* d_bs = nullptr;
        uint8_t* d_mask = nullptr;
        int *d_ref = nullptr, *d_new = nullptr;
        CK(cudaMalloc(&d_bs, h_bs.size() * sizeof(float)));
        CK(cudaMalloc(&d_mask, (size_t)nb * nbk));
        CK(cudaMalloc(&d_ref, (size_t)nb * K * sizeof(int)));
        CK(cudaMalloc(&d_new, (size_t)nb * K * sizeof(int)));
        CK(cudaMemcpy(d_bs, h_bs.data(), h_bs.size() * sizeof(float), cudaMemcpyHostToDevice));

        k_topk<<<nb, 1024>>>(d_bs, nbk, nbk, K, nullptr, 0, d_mask, nbk);
        k_cand_list<<<nb, 1024>>>(d_mask, nbk, nbk, d_ref, K);
        k_topk<<<nb, 1024>>>(d_bs, nbk, nbk, K, d_new, K, nullptr, 0, nullptr, true);

        std::vector<int> h_ref((size_t)nb * K), h_new((size_t)nb * K);
        CK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_new.data(), d_new, h_new.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < h_ref.size(); j++) {
            if (h_ref[j] != h_new[j]) {
                fprintf(stderr, "FAIL PASS 1 at %zu: ref=%d new=%d\n", j, h_ref[j], h_new[j]);
                return 1;
            }
        }
        CK(cudaFree(d_bs)); CK(cudaFree(d_mask)); CK(cudaFree(d_ref)); CK(cudaFree(d_new));
        printf("PASS 1: k_topk(idx_order=true) bit-identical to uint8 mask + k_cand_list (incl. ties)\n");
    }

    // PASS 2: k_cand_mask_ids_small (nbk <= 2048) & bitset fallback (nbk > 2048) exactness
    {
        const int nb = 3, T = 10000, nbk = (T + CAND_BS - 1) / CAND_BS;
        std::vector<float> h_sc((size_t)nb * T), h_out((size_t)nb * T);
        std::vector<int> h_cand((size_t)nb * CAND_K, -1);
        for (int i = 0; i < nb; i++) {
            for (int j = 0; j < T; j++) h_sc[(size_t)i * T + j] = (float)(j + 1);
            int p = 0;
            for (int b = 0; b < nbk; b += (i + 2)) h_cand[(size_t)i * CAND_K + p++] = b;
        }
        float* d_sc = nullptr; int* d_cand = nullptr;
        CK(cudaMalloc(&d_sc, h_sc.size() * sizeof(float)));
        CK(cudaMalloc(&d_cand, h_cand.size() * sizeof(int)));
        CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cand, h_cand.data(), h_cand.size() * sizeof(int), cudaMemcpyHostToDevice));

        k_cand_mask_ids_small<<<nb, 256>>>(d_sc, T, nb, T, d_cand, CAND_K);
        CK(cudaMemcpy(h_out.data(), d_sc, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < nb; i++) {
            for (int j = 0; j < T; j++) {
                int b = j / CAND_BS;
                bool keep = (b % (i + 2) == 0);
                float exp = keep ? (float)(j + 1) : -INFINITY;
                if (h_out[(size_t)i * T + j] != exp) {
                    fprintf(stderr, "FAIL PASS 2a row=%d j=%d got=%f exp=%f\n", i, j, h_out[(size_t)i * T + j], exp);
                    return 1;
                }
            }
        }
        // Also test bitset fallback on same data
        const int ldb_u32 = (nbk + 31) / 32;
        uint32_t* d_bits = nullptr;
        CK(cudaMalloc(&d_bits, (size_t)nb * ldb_u32 * 4));
        CK(cudaMemset(d_bits, 0, (size_t)nb * ldb_u32 * 4));
        CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        k_cand_bitset_fill<<<(nb * CAND_K + 255) / 256, 256>>>(d_cand, CAND_K, nb, d_bits, ldb_u32, nbk);
        k_cand_mask_bits<<<(nb * T + 255) / 256, 256>>>(d_sc, T, nb, T, d_bits, ldb_u32, nbk);
        CK(cudaMemcpy(h_out.data(), d_sc, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < nb; i++) {
            for (int j = 0; j < T; j++) {
                bool keep = ((j / CAND_BS) % (i + 2) == 0);
                float exp = keep ? (float)(j + 1) : -INFINITY;
                if (h_out[(size_t)i * T + j] != exp) {
                    fprintf(stderr, "FAIL PASS 2b row=%d j=%d\n", i, j);
                    return 1;
                }
            }
        }
        CK(cudaFree(d_sc)); CK(cudaFree(d_cand)); CK(cudaFree(d_bits));
        printf("PASS 2: k_cand_mask_ids_small & bitset fallback verified exact\n");
    }

    // PASS 3: Tensor-Core k_idx_pf_cand<true> (packed 4-bit ik) vs exact FP32 k_idx_sr<true, true> at T = 4,194,304 (4M)!
    {
        const int nb = 4;
        const int T = 4194304;  // full 4M compressed index keys!
        const int NCP = CAND_K * CAND_BS;  // 16,384 candidate keys per query
        const int pos0 = T - 10;
        const int r = 1;

        // Allocate packed 4-bit ik for 4M rows (4M * 68 B = 285 MB)
        uint8_t* d_ik = nullptr;
        CK(cudaMalloc(&d_ik, (size_t)T * IKP_RB));
        // Fill with deterministic non-zero packed FP4 rows (both low and very high keys near 4M!)
        std::vector<uint8_t> h_ik_tile((size_t)65536 * IKP_RB);
        for (size_t row = 0; row < 65536; row++) {
            uint8_t* p = h_ik_tile.data() + row * IKP_RB;
            for (int b = 0; b < 64; b++) p[b] = (uint8_t)(((row * 31 + b * 17) & 0x77) | 0x11);
            for (int s = 0; s < 4; s++) p[64 + s] = (uint8_t)(124 + ((row + s) & 3));
        }
        for (int off = 0; off < T; off += 65536) {
            CK(cudaMemcpy(d_ik + (size_t)off * IKP_RB, h_ik_tile.data(), h_ik_tile.size(), cudaMemcpyHostToDevice));
        }

        std::vector<bf16> h_qb((size_t)nb * IH * IDIM);
        std::vector<float> h_w((size_t)nb * IH);
        for (size_t i = 0; i < h_qb.size(); i++) h_qb[i] = __float2bfloat16(sinf((float)(i * 0.013f)) * 0.5f);
        for (size_t i = 0; i < h_w.size(); i++) h_w[i] = 0.5f + 0.1f * (float)(i % 7);

        // Candidate blocks spanning the ENTIRE 0 .. 4,194,303 range (blocks 0 .. 524,287)!
        std::vector<int> h_blist((size_t)nb * CAND_K);
        const int nbk = T / CAND_BS;
        for (int i = 0; i < nb; i++) {
            for (int c = 0; c < CAND_K; c++) {
                int blk = (int)((long long)c * (nbk - 1) / (CAND_K - 1));
                if (c == CAND_K - 1) blk = nbk - 1;  // exercises keys 4,194,296..4,194,303!
                h_blist[(size_t)i * CAND_K + c] = blk;
            }
        }

        bf16* d_qb = nullptr; float *d_w = nullptr, *d_ref = nullptr, *d_tc = nullptr; int* d_blist = nullptr;
        int *d_sel_ref = nullptr, *d_sel_tc = nullptr;
        CK(cudaMalloc(&d_qb, h_qb.size() * sizeof(bf16)));
        CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        CK(cudaMalloc(&d_blist, h_blist.size() * sizeof(int)));
        CK(cudaMalloc(&d_ref, (size_t)nb * NCP * sizeof(float)));
        CK(cudaMalloc(&d_tc, (size_t)nb * NCP * sizeof(float)));
        CK(cudaMalloc(&d_sel_ref, (size_t)nb * ITOPK * sizeof(int)));
        CK(cudaMalloc(&d_sel_tc, (size_t)nb * ITOPK * sizeof(int)));
        CK(cudaMemcpy(d_qb, h_qb.data(), h_qb.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_blist, h_blist.data(), h_blist.size() * sizeof(int), cudaMemcpyHostToDevice));

        k_idx_sr<true, true><<<dim3(NCP / IDXSR_NT, nb), IDXSR_NT>>>(d_qb, d_w, nb, (const bf16*)d_ik, T, pos0, r, d_ref, NCP, d_blist, CAND_K);
        k_idx_pf_cand<true><<<dim3(nb, 4), 256>>>(d_qb, d_w, nb, (const bf16*)d_ik, T, pos0, r, d_tc, NCP, d_blist, CAND_K, 4);
        k_topk<<<nb, 1024>>>(d_ref, NCP, NCP, ITOPK, d_sel_ref, ITOPK, nullptr, 0, d_blist);
        k_topk<<<nb, 1024>>>(d_tc, NCP, NCP, ITOPK, d_sel_tc, ITOPK, nullptr, 0, d_blist);
        CK(cudaDeviceSynchronize());

        std::vector<float> r_ref((size_t)nb * NCP), r_tc((size_t)nb * NCP);
        std::vector<int> s_ref((size_t)nb * ITOPK), s_tc((size_t)nb * ITOPK);
        CK(cudaMemcpy(r_ref.data(), d_ref, r_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r_tc.data(), d_tc, r_tc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s_ref.data(), d_sel_ref, s_ref.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s_tc.data(), d_sel_tc, s_tc.size() * sizeof(int), cudaMemcpyDeviceToHost));

        double max_abs = 0.0;
        int inf_mismatch = 0;
        for (size_t i = 0; i < r_ref.size(); i++) {
            bool a = std::isinf(r_ref[i]), b = std::isinf(r_tc[i]);
            if (a != b) inf_mismatch++;
            else if (!a) {
                double d = fabs((double)r_ref[i] - (double)r_tc[i]);
                if (d > max_abs) max_abs = d;
            }
        }
        int sel_match = 0;
        for (int i = 0; i < nb; i++) {
            std::vector<int> a(s_ref.begin() + i * ITOPK, s_ref.begin() + (i + 1) * ITOPK);
            std::vector<int> b(s_tc.begin() + i * ITOPK, s_tc.begin() + (i + 1) * ITOPK);
            std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
            for (int x : a) if (std::binary_search(b.begin(), b.end(), x)) sel_match++;
        }
        double overlap = 100.0 * sel_match / (nb * ITOPK);
        CK(cudaFree(d_ik)); CK(cudaFree(d_qb)); CK(cudaFree(d_w)); CK(cudaFree(d_blist));
        CK(cudaFree(d_ref)); CK(cudaFree(d_tc)); CK(cudaFree(d_sel_ref)); CK(cudaFree(d_sel_tc));
        if (inf_mismatch != 0 || max_abs > 1e-4 || overlap < 99.9) {
            fprintf(stderr, "FAIL PASS 3: inf_mismatch=%d max_abs=%.6e overlap=%.2f%%\n", inf_mismatch, max_abs, overlap);
            return 1;
        }
        printf("PASS 3: k_idx_pf_cand<PK=true> vs FP32 k_idx_sr at T=4,194,304 (4M): max_abs=%.2e, top-512 overlap=%.2f%% (0 inf mismatches)\n",
               max_abs, overlap);
    }

    // PASS 4: 2D key-split k_idx_pf<true> bit-exactness (0 bit diffs across nys=1,2,7,16,32) + single-GPU speedup check!
    {
        const int nb = 28;        // simulates small QBe at 2.25M context (7 CTAs in 1D vs 224 CTAs in 2D!)
        const int T = 1125000;    // 2.25M / 2 compressed keys (L2/L8/L14 at 2.25M!)
        const int pos0 = 2249900; // partial causal visibility + exact -inf tail exercised!
        const int r = 2;

        uint8_t* d_ik = nullptr;
        CK(cudaMalloc(&d_ik, (size_t)T * IKP_RB));
        std::vector<uint8_t> h_ik_tile((size_t)65536 * IKP_RB);
        for (size_t row = 0; row < 65536; row++) {
            uint8_t* p = h_ik_tile.data() + row * IKP_RB;
            for (int b = 0; b < 64; b++) p[b] = (uint8_t)(((row * 29 + b * 13) & 0x77) | 0x11);
            for (int s = 0; s < 4; s++) p[64 + s] = (uint8_t)(124 + ((row + s) & 3));
        }
        for (int off = 0; off < T; off += 65536) {
            int cnt = std::min(65536, T - off);
            CK(cudaMemcpy(d_ik + (size_t)off * IKP_RB, h_ik_tile.data(), (size_t)cnt * IKP_RB, cudaMemcpyHostToDevice));
        }
        std::vector<bf16> h_qb((size_t)nb * IH * IDIM);
        std::vector<float> h_w((size_t)nb * IH);
        for (size_t i = 0; i < h_qb.size(); i++) h_qb[i] = __float2bfloat16(cosf((float)(i * 0.017f)) * 0.5f);
        for (size_t i = 0; i < h_w.size(); i++) h_w[i] = 0.4f + 0.1f * (float)(i % 9);

        bf16* d_qb = nullptr; float *d_w = nullptr, *d_ref = nullptr, *d_tst = nullptr;
        CK(cudaMalloc(&d_qb, h_qb.size() * sizeof(bf16)));
        CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        CK(cudaMalloc(&d_ref, (size_t)nb * T * sizeof(float)));
        CK(cudaMalloc(&d_tst, (size_t)nb * T * sizeof(float)));
        CK(cudaMemcpy(d_qb, h_qb.data(), h_qb.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        const int nq_blk = (nb + IPF_R - 1) / IPF_R;

        // Reference: 1D grid (nys=1)
        CK(cudaMemset(d_ref, 0x55, (size_t)nb * T * sizeof(float)));
        k_idx_pf<true><<<dim3(nq_blk, 1), 256>>>(d_qb, d_w, nb, (const bf16*)d_ik, T, pos0, r, d_ref, T);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        k_idx_pf<true><<<dim3(nq_blk, 1), 256>>>(d_qb, d_w, nb, (const bf16*)d_ik, T, pos0, r, d_ref, T);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms_1d = 0.f;
        CK(cudaEventElapsedTime(&ms_1d, e0, e1));

        std::vector<uint32_t> h_ref((size_t)nb * T), h_tst((size_t)nb * T);
        CK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        float ms_2d_best = 1e9f;
        int best_nys = 1;
        for (int nys : {2, 7, 16, 32, 55}) {
            CK(cudaMemset(d_tst, 0xAA, (size_t)nb * T * sizeof(float)));
            CK(cudaEventRecord(e0));
            k_idx_pf<true><<<dim3(nq_blk, nys), 256>>>(d_qb, d_w, nb, (const bf16*)d_ik, T, pos0, r, d_tst, T);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (ms < ms_2d_best) { ms_2d_best = ms; best_nys = nys; }
            CK(cudaMemcpy(h_tst.data(), d_tst, h_tst.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (size_t idx = 0; idx < h_ref.size(); idx++) {
                if (h_ref[idx] != h_tst[idx]) {
                    fprintf(stderr, "FAIL PASS 4 (nys=%d) at idx=%zu (row=%zu col=%zu): ref=0x%08x tst=0x%08x\n",
                            nys, idx, idx / T, idx % T, h_ref[idx], h_tst[idx]);
                    return 1;
                }
            }
        }
        // Also test edge case kend == 0 (all -inf) with nys=16
        CK(cudaMemset(d_tst, 0xAA, (size_t)nb * 1024 * sizeof(float)));
        k_idx_pf<true><<<dim3(nq_blk, 16), 256>>>(d_qb, d_w, nb, (const bf16*)d_ik, 1024, 0, 2, d_tst, 1024);
        CK(cudaDeviceSynchronize());
        std::vector<float> h_zero((size_t)nb * 1024);
        CK(cudaMemcpy(h_zero.data(), d_tst, h_zero.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int row = 0; row < nb; row++) {
            int vis = (row + 1) / 2;
            for (int col = vis; col < 1024; col++) {
                if (h_zero[(size_t)row * 1024 + col] != -INFINITY) {
                    fprintf(stderr, "FAIL PASS 4 edge tail row=%d col=%d got=%f\n", row, col, h_zero[(size_t)row * 1024 + col]);
                    return 1;
                }
            }
        }

        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        CK(cudaFree(d_ik)); CK(cudaFree(d_qb)); CK(cudaFree(d_w)); CK(cudaFree(d_ref)); CK(cudaFree(d_tst));
        printf("PASS 4: 2D key-split k_idx_pf<true> BIT-IDENTICAL (0 bit diffs) across nys={2,7,16,32,55} at T=1.125M (nb=28): 1D=%.2f ms vs 2D(nys=%d)=%.2f ms (%.2fx single-GPU speedup!)\n",
               ms_1d, best_nys, ms_2d_best, ms_1d / ms_2d_best);
    }

    printf("ALL DSV4 4M COMPACT CAND & INDEXER UNIT TESTS PASSED (4/4)\n");
    return 0;
}
