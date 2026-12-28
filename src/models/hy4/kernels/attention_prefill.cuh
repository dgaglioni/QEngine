// [hy4-p2c] Hy4-flash BF16 tensor-core prefill attention for KVW = 576 (512 nope + 64 rope) cache
// rows and arbitrary head count anh (multiple of 32: 1 block/query for DSA NH=32, 2 blocks/query
// for SWA SWA_NH=64). Native sm_86 BF16 MMA (fp32 accumulate): raw 16-B copy of BF16 K/V (zero
// conversion, exact K/V values) and full FP32 exponent range on Q/K/P (no FP16 overflow/underflow).
constexpr int HY4_TC_NH = 32;
constexpr int HY4_TC_TK = 32;
constexpr int HY4_TC_QS = KVW + 8;            // 584 bf16 (1168 B, 16-B aligned)
constexpr int HY4_TC_PS = HY4_TC_TK + 8;      // 40 bf16
constexpr int HY4_TC_SMEM = HY4_TC_NH * HY4_TC_QS * 2 + HY4_TC_TK * HY4_TC_QS * 2 + HY4_TC_NH * HY4_TC_PS * 2;
// Double-buffered Ks[2] for M16_ONLY (94,720 B <= 99 KB sm_86 dynamic smem -> 2-stage cp.async hides KV HBM latency!)
constexpr int HY4_TC_SMEM16 = 16 * HY4_TC_QS * 2 + 2 * HY4_TC_TK * HY4_TC_QS * 2 + 16 * HY4_TC_PS * 2;
static_assert(KVW == 576 && HD == 512, "k_attn_tc2_hy4 assumes Hy4 KVW=576, HD=512");
__device__ __forceinline__ void mma16816_bf16(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// [hy4-opt] Unified Multi-Token Shared-KV Split-K BF16 Tensor Core Attention for Decode/Verify/DFly2.1/DSA Prefill.
// Packs MT = (M16_ONLY ? 16 : 32) / H_PER consecutive tokens x H_PER heads into 16 or 32 MMA rows so tokens share
// every 32-key KV tile in shared memory (2x-4x less KV DRAM reads + 4x Ampere BF16 TC FLOPs vs scalar k_attn_s).
//   - INDEXED == false: contiguous window/causal range [u_lo .. u_hi) with ring mask kmask (SWA, <=2K DSA/DFly2.1).
//   - INDEXED == true:  selected keys sel[t][0..nsel) where token (t0 + nt_live - 1) carries the superset indices
//                       (exact for MT=1 main-model DSA >2K AND MT=4 DFly2.1 >2K).
//   - nsplit == 1 writes final normalized o; nsplit > 1 writes [m, l, O[512]] into part for k_attn_comb.
template <int H_PER, bool INDEXED, bool M16_ONLY>
__global__ void __launch_bounds__(M16_ONLY ? 128 : 256, 1) k_attn_tc_dec(
    const float* __restrict__ q, int m_toks, int pos0, const bf16* __restrict__ kvw,
    const int* __restrict__ sel, int nsel, int ldsel, const float* __restrict__ sink,
    float* __restrict__ o, int nsplit, float* __restrict__ part,
    int wlen, int kmask, int anh) {
    constexpr int M_ROWS = M16_ONLY ? 16 : 32;
    constexpr int NTHREADS = M16_ONLY ? 128 : 256;
    constexpr int MT = M_ROWS / H_PER;
    static_assert(M_ROWS % H_PER == 0, "M_ROWS must be divisible by H_PER");

    constexpr int KS_STAGES = M16_ONLY ? 2 : 1;
    extern __shared__ __align__(16) char tsm[];
    bf16* Qs = (bf16*)tsm;
    bf16* Ks_all = Qs + M_ROWS * HY4_TC_QS;
    bf16* Ps = Ks_all + KS_STAGES * HY4_TC_TK * HY4_TC_QS;
    __shared__ float mrow[M_ROWS], lrow[M_ROWS];
    __shared__ float red[4][M_ROWS];
    __shared__ float alpha_s[M_ROWS];

    const int tg = blockIdx.x, hg = blockIdx.y, sp = blockIdx.z;
    const int t0 = tg * MT;
    const int nt_live = min(MT, m_toks - t0);
    const int h0 = hg * H_PER;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;

    const int u_lo = INDEXED ? 0 : max(0, (pos0 + t0) - wlen + 1);
    const int u_hi = INDEXED ? nsel : (pos0 + t0 + nt_live);
    const int nk_u = INDEXED ? nsel : (u_hi - u_lo);
    const int ntile = (nk_u + HY4_TC_TK - 1) / HY4_TC_TK;
    const int nsp = (nsplit == 1) ? 1 : min(nsplit, max(1, ntile));
    const int tile0 = (sp < nsp) ? (int)((long long)ntile * sp / nsp) : 0;
    const int tile1 = (sp < nsp) ? (int)((long long)ntile * (sp + 1) / nsp) : 0;

    if (t < M_ROWS) {
        mrow[t] = -INFINITY;
        lrow[t] = 0.f;
    }

    const int mt = M16_ONLY ? 0 : (w & 1);
    const int kh = M16_ONLY ? w : (w >> 1);
    const int dh = M16_ONLY ? w : (w >> 1);
    const int r0 = 16 * mt + (lane >> 2);
    float acc[16][4];
#pragma unroll
    for (int a = 0; a < 16; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;

    if (tile0 < tile1) {
        for (int k = t; k < M_ROWS * (KVW / 2); k += NTHREADS) {
            const int row = k / (KVW / 2), c2 = k % (KVW / 2);
            const int dt = row / H_PER, hloc = row % H_PER;
            const int hh = h0 + hloc;
            const float2 v = (dt < nt_live && hh < anh)
                                 ? ((const float2*)(q + ((size_t)(t0 + dt) * anh + hh) * KVW))[c2]
                                 : make_float2(0.f, 0.f);
            *(bf162*)(Qs + row * HY4_TC_QS + 2 * c2) = __float22bfloat162_rn(v);
        }
    }

    const float scale = AT_SCALE;
    auto load_ks_async = [&](int tile, int buf) {
        bf16* Kb = Ks_all + (size_t)buf * HY4_TC_TK * HY4_TC_QS;
        const int part8 = t & 7;
#pragma unroll
        for (int kk_base = 0; kk_base < HY4_TC_TK; kk_base += (NTHREADS >> 3)) {
            const int kk = kk_base + (t >> 3);
            const bf16* src = nullptr;
            if constexpr (INDEXED) {
                const int j = tile * HY4_TC_TK + kk;
                if (j < nsel) {
                    const int rk = sel[(size_t)(t0 + nt_live - 1) * ldsel + j];
                    if (rk >= 0) src = kvw + (size_t)rk * KVW;
                }
            } else {
                const int kp = u_lo + tile * HY4_TC_TK + kk;
                if (kp < u_hi) src = kvw + (size_t)(kp & kmask) * KVW;
            }
            uint4* dst = (uint4*)(Kb + kk * HY4_TC_QS + part8 * 72);
            const uint4* s4 = src ? (const uint4*)(src + part8 * 72) : (const uint4*)kvw;
            const int nb = src ? 16 : 0;
#pragma unroll
            for (int u = 0; u < 9; u++) {
                const unsigned sm = (unsigned)__cvta_generic_to_shared(dst + u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sm), "l"(s4 + u), "r"(nb));
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    if constexpr (KS_STAGES == 2) {
        if (tile0 < tile1) load_ks_async(tile0, 0);
    }
    for (int tile = tile0; tile < tile1; tile++) {
        bf16* Ks;
        if constexpr (KS_STAGES == 2) {
            const int buf = (tile - tile0) & 1;
            if (tile + 1 < tile1) {
                load_ks_async(tile + 1, buf ^ 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            Ks = Ks_all + (size_t)buf * HY4_TC_TK * HY4_TC_QS;
        } else {
            __syncthreads();
            load_ks_async(tile, 0);
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            Ks = Ks_all;
        }
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int ks = 0; ks < KVW / 16; ks++) {
            const int kc = ks * 16 + (lane & 3) * 2;
            uint32_t a[4];
            a[0] = *(const uint32_t*)(Qs + r0 * HY4_TC_QS + kc);
            a[1] = *(const uint32_t*)(Qs + (r0 + 8) * HY4_TC_QS + kc);
            a[2] = *(const uint32_t*)(Qs + r0 * HY4_TC_QS + kc + 8);
            a[3] = *(const uint32_t*)(Qs + (r0 + 8) * HY4_TC_QS + kc + 8);
            const int key = 8 * kh + (lane >> 2);
            uint32_t b[2];
            b[0] = *(const uint32_t*)(Ks + key * HY4_TC_QS + kc);
            b[1] = *(const uint32_t*)(Ks + key * HY4_TC_QS + kc + 8);
            mma16816_bf16(sc, a, b);
        }
        float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int h = e >> 1;
            const int r = r0 + 8 * h;
            const int dt = r / H_PER, hloc = r % H_PER;
            const int key_off = 8 * kh + 2 * (lane & 3) + (e & 1);
            bool ok = (dt < nt_live) && (h0 + hloc < anh);
            if (ok) {
                if constexpr (INDEXED) {
                    const int j = tile * HY4_TC_TK + key_off;
                    ok = (j < nsel) && (sel[(size_t)(t0 + dt) * ldsel + j] >= 0);
                } else {
                    const int kp = u_lo + tile * HY4_TC_TK + key_off;
                    const int t_pos = pos0 + t0 + dt;
                    const int t_lo = max(0, t_pos - wlen + 1);
                    ok = (kp >= t_lo) && (kp <= t_pos);
                }
            }
            const float v = ok ? (sc[e] * scale) : -INFINITY;
            sc[e] = v;
            rmax[h] = fmaxf(rmax[h], v);
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 1));
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 2));
        }
        if ((lane & 3) == 0) {
            red[kh][r0] = rmax[0];
            red[kh][r0 + 8] = rmax[1];
        }
        __syncthreads();
        float mnew[2], rsum[2] = {0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = r0 + 8 * h;
            const float mo = mrow[r];
            mnew[h] = fmaxf(mo, fmaxf(fmaxf(red[0][r], red[1][r]), fmaxf(red[2][r], red[3][r])));
        }
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int h = e >> 1;
            const float pv = (mnew[h] == -INFINITY) ? 0.f : expf(sc[e] - mnew[h]);
            rsum[h] += pv;
            const int key = 8 * kh + 2 * (lane & 3) + (e & 1);
            Ps[(r0 + 8 * h) * HY4_TC_PS + key] = __float2bfloat16_rn(pv);
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 1);
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 2);
        }
        __syncthreads();
        if ((lane & 3) == 0) {
            red[kh][r0] = rsum[0];
            red[kh][r0 + 8] = rsum[1];
        }
        __syncthreads();
        if (kh == 0 && (lane & 3) == 0) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int r = r0 + 8 * h;
                const float mo = mrow[r];
                const float al = (mnew[h] == -INFINITY) ? 1.f : expf(mo - mnew[h]);
                lrow[r] = lrow[r] * al + red[0][r] + red[1][r] + red[2][r] + red[3][r];
                mrow[r] = mnew[h];
                alpha_s[r] = al;
            }
        }
        __syncthreads();
        {
            const float al0 = alpha_s[r0], al1 = alpha_s[r0 + 8];
#pragma unroll
            for (int a = 0; a < 16; a++) {
                acc[a][0] *= al0;
                acc[a][1] *= al0;
                acc[a][2] *= al1;
                acc[a][3] *= al1;
            }
#pragma unroll
            for (int ks = 0; ks < HY4_TC_TK / 16; ks++) {
                const int kc = ks * 16 + (lane & 3) * 2;
                uint32_t a[4];
                a[0] = *(const uint32_t*)(Ps + r0 * HY4_TC_PS + kc);
                a[1] = *(const uint32_t*)(Ps + (r0 + 8) * HY4_TC_PS + kc);
                a[2] = *(const uint32_t*)(Ps + r0 * HY4_TC_PS + kc + 8);
                a[3] = *(const uint32_t*)(Ps + (r0 + 8) * HY4_TC_PS + kc + 8);
                const int lk = ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ld8 = (lane >> 4) * 8;
#pragma unroll
                for (int nt = 0; nt < 16; nt += 2) {
                    const uint32_t ad = (uint32_t)__cvta_generic_to_shared(Ks + lk * HY4_TC_QS + 128 * dh + 8 * nt + ld8);
                    uint32_t b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ad));
                    mma16816_bf16(acc[nt], a, b);
                    mma16816_bf16(acc[nt + 1], a, b + 2);
                }
            }
        }
        if constexpr (KS_STAGES == 2) __syncthreads();
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = r0 + 8 * h;
        const int dt = r / H_PER, hloc = r % H_PER;
        const int hh = h0 + hloc;
        if (dt >= nt_live || hh >= anh) continue;
        if (nsplit == 1) {
            const float mr = mrow[r];
            const float inv = (mr == -INFINITY) ? 0.f : (1.f / (lrow[r] + expf(sink[hh] - mr)));
            float* op = o + ((size_t)(t0 + dt) * anh + hh) * HD + 128 * dh;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int c = 8 * nt + 2 * (lane & 3);
                op[c] = acc[nt][2 * h] * inv;
                op[c + 1] = acc[nt][2 * h + 1] * inv;
            }
        } else {
            float* pp = part + (((size_t)(t0 + dt) * anh + hh) * nsplit + sp) * (HD + 2);
            if (dh == 0 && (lane & 3) == 0) {
                pp[0] = mrow[r];
                pp[1] = lrow[r];
            }
            float* op = pp + 2 + 128 * dh;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int c = 8 * nt + 2 * (lane & 3);
                op[c] = acc[nt][2 * h];
                op[c + 1] = acc[nt][2 * h + 1];
            }
        }
    }
}

// [hy4-opt] Fused causal-window sink-softmax for cuBLAS contiguous prefill attention (SWA & <=2K DSA).
// Input S_f32[M_q][bk_pad] (already scaled by AT_SCALE); outputs normalized P_bf16[M_q][bk_pad] (bk_pad <= 2048).
// Single pass over S_f32 (up to 8 floats/thread in registers, 0 extra global reads/expfs).
__global__ void __launch_bounds__(256) k_pf_attn_softmax_bf16(
    const float* __restrict__ S, bf16* __restrict__ P,
    int bk, int bk_pad, int p0, int k_lo, int wlen, int anh, const float* __restrict__ sink) {
    __shared__ float red[8];
    const int row = blockIdx.x;
    const int dt = row / anh, h = row % anh;
    const int q_pos = p0 + dt;
    const int j_lo = max(0, (q_pos - wlen + 1) - k_lo);
    const int j_hi = min(bk, (q_pos + 1) - k_lo);
    const int t = threadIdx.x;
    const float* srow = S + (size_t)row * bk_pad;
    bf16* prow = P + (size_t)row * bk_pad;

    float vals[8];
    float mx = -INFINITY;
#pragma unroll
    for (int u = 0; u < 8; u++) {
        const int j = t + u * 256;
        if (j < bk_pad) {
            const float v = (j >= j_lo && j < j_hi) ? srow[j] : -INFINITY;
            vals[u] = v;
            mx = fmaxf(mx, v);
        }
    }
    mx = warp_max(mx);
    if ((t & 31) == 0) red[t >> 5] = mx;
    __syncthreads();
    if (t < 32) {
        float w = (t < 8) ? red[t] : -INFINITY;
        w = warp_max(w);
        if (t == 0) red[0] = w;
    }
    __syncthreads();
    const float gmax = red[0];

    float lsum = 0.f;
#pragma unroll
    for (int u = 0; u < 8; u++) {
        const int j = t + u * 256;
        if (j < bk_pad) {
            const float p = (j >= j_lo && j < j_hi && gmax != -INFINITY) ? expf(vals[u] - gmax) : 0.f;
            vals[u] = p;
            lsum += p;
        }
    }
    lsum = warp_sum(lsum);
    if ((t & 31) == 0) red[t >> 5] = lsum;
    __syncthreads();
    if (t < 32) {
        float w = (t < 8) ? red[t] : 0.f;
        w = warp_sum(w);
        if (t == 0) red[0] = (gmax == -INFINITY) ? 0.f : (1.f / (w + expf(sink[h] - gmax)));
    }
    __syncthreads();
    const float inv_den = red[0];
#pragma unroll
    for (int u = 0; u < 8; u++) {
        const int j = t + u * 256;
        if (j < bk_pad) {
            prow[j] = __float2bfloat16_rn(vals[u] * inv_den);
        }
    }
}
__global__ void __launch_bounds__(256, 1) k_attn_tc2_hy4(
    const float* q, int pos0, const bf16* kvw, const bf16* ckv,
    const int* sel, int nsel, int ldsel, const float* sink, float* o,
    int wlen, int anh) {
    extern __shared__ __align__(16) char tsm[];
    bf16* Qs = (bf16*)tsm;                                          // [32][584]
    bf16* Ks = Qs + HY4_TC_NH * HY4_TC_QS;                          // [32][584]
    bf16* Ps = Ks + HY4_TC_TK * HY4_TC_QS;                          // [32][40]
    __shared__ float mrow[HY4_TC_NH], lrow[HY4_TC_NH];
    __shared__ float red[4][HY4_TC_NH];
    __shared__ float alpha_s[HY4_TC_NH];

    const int i = blockIdx.x, h0 = blockIdx.y * HY4_TC_NH;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int p = pos0 + i;
    const int nw = min(wlen, p + 1);
    const int* si = sel ? sel + (size_t)i * ldsel : nullptr;
    const int nk = nw + (si ? (nw == 0 ? min(nsel, p + 1) : nsel) : 0);
    const int ntile = (nk + HY4_TC_TK - 1) / HY4_TC_TK;

    for (int k = t; k < HY4_TC_NH * (KVW / 2); k += 256) {
        const int h = k / (KVW / 2), c2 = k % (KVW / 2);
        const float2 v = (h0 + h < anh) ? ((const float2*)(q + ((size_t)i * anh + h0 + h) * KVW))[c2]
                                        : make_float2(0.f, 0.f);
        *(bf162*)(Qs + h * HY4_TC_QS + 2 * c2) = __float22bfloat162_rn(v);
    }
    if (t < HY4_TC_NH) {
        mrow[t] = -INFINITY;
        lrow[t] = 0.f;
    }

    const float scale = AT_SCALE;
    const int mt = w & 1, kh = w >> 1, dh = w >> 1;
    const int r0 = 16 * mt + (lane >> 2);
    float acc[16][4];
#pragma unroll
    for (int a = 0; a < 16; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;

    for (int tile = 0; tile < ntile; tile++) {
        __syncthreads();
        {   // 32 keys x 576 bf16 raw 16-B copy: 8 threads/key x 9 uint4 (72 bf16) each
            const int kk = t >> 3, part = t & 7;
            const int j = tile * HY4_TC_TK + kk;
            const bf16* src = nullptr;
            if (j < nw) src = kvw + (size_t)(p - nw + 1 + j) * KVW;
            else if (j < nk) {
                int c = si[j - nw];
                if (c >= 0) src = ckv + (size_t)c * KVW;
            }
            uint4* dst = (uint4*)(Ks + kk * HY4_TC_QS + part * 72);
            if (src) {
                const uint4* s4 = (const uint4*)(src + part * 72);
#pragma unroll
                for (int u = 0; u < 9; u++) dst[u] = s4[u];
            } else {
#pragma unroll
                for (int u = 0; u < 9; u++) dst[u] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        // S = Q K^T over full KVW = 576 (512 nope + 64 rope)
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int ks = 0; ks < KVW / 16; ks++) {
            const int kc = ks * 16 + (lane & 3) * 2;
            uint32_t a[4];
            a[0] = *(const uint32_t*)(Qs + r0 * HY4_TC_QS + kc);
            a[1] = *(const uint32_t*)(Qs + (r0 + 8) * HY4_TC_QS + kc);
            a[2] = *(const uint32_t*)(Qs + r0 * HY4_TC_QS + kc + 8);
            a[3] = *(const uint32_t*)(Qs + (r0 + 8) * HY4_TC_QS + kc + 8);
            const int key = 8 * kh + (lane >> 2);
            uint32_t b[2];
            b[0] = *(const uint32_t*)(Ks + key * HY4_TC_QS + kc);
            b[1] = *(const uint32_t*)(Ks + key * HY4_TC_QS + kc + 8);
            mma16816_bf16(sc, a, b);
        }
        float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int key = tile * HY4_TC_TK + 8 * kh + 2 * (lane & 3) + (e & 1);
            const bool ok = key < nk && (key < nw || si[key - nw] >= 0);
            const float v = ok ? sc[e] * scale : -INFINITY;
            sc[e] = v;
            rmax[e >> 1] = fmaxf(rmax[e >> 1], v);
        }
        for (int h = 0; h < 2; h++) {
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 1));
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 2));
        }
        if ((lane & 3) == 0) {
            red[kh][r0] = rmax[0];
            red[kh][r0 + 8] = rmax[1];
        }
        __syncthreads();
        float mnew[2], rsum[2] = {0.f, 0.f};
        for (int h = 0; h < 2; h++) {
            const int r = r0 + 8 * h;
            const float mo = mrow[r];
            mnew[h] = fmaxf(mo, fmaxf(fmaxf(red[0][r], red[1][r]), fmaxf(red[2][r], red[3][r])));
        }
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int h = e >> 1;
            const float pv = mnew[h] == -INFINITY ? 0.f : expf(sc[e] - mnew[h]);
            rsum[h] += pv;
            const int key = 8 * kh + 2 * (lane & 3) + (e & 1);
            Ps[(r0 + 8 * h) * HY4_TC_PS + key] = __float2bfloat16_rn(pv);
        }
        for (int h = 0; h < 2; h++) {
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 1);
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 2);
        }
        __syncthreads();
        if ((lane & 3) == 0) {
            red[kh][r0] = rsum[0];
            red[kh][r0 + 8] = rsum[1];
        }
        __syncthreads();
        if (kh == 0 && (lane & 3) == 0) {
            for (int h = 0; h < 2; h++) {
                const int r = r0 + 8 * h;
                const float mo = mrow[r];
                const float al = mnew[h] == -INFINITY ? 1.f : expf(mo - mnew[h]);
                lrow[r] = lrow[r] * al + red[0][r] + red[1][r] + red[2][r] + red[3][r];
                mrow[r] = mnew[h];
                alpha_s[r] = al;
            }
        }
        __syncthreads();
        // O = alpha O + P V over V = first HD = 512 dims (4 warps x 128 dims)
        {
            const float al0 = alpha_s[r0], al1 = alpha_s[r0 + 8];
#pragma unroll
            for (int a = 0; a < 16; a++) {
                acc[a][0] *= al0;
                acc[a][1] *= al0;
                acc[a][2] *= al1;
                acc[a][3] *= al1;
            }
#pragma unroll
            for (int ks = 0; ks < HY4_TC_TK / 16; ks++) {
                const int kc = ks * 16 + (lane & 3) * 2;
                uint32_t a[4];
                a[0] = *(const uint32_t*)(Ps + r0 * HY4_TC_PS + kc);
                a[1] = *(const uint32_t*)(Ps + (r0 + 8) * HY4_TC_PS + kc);
                a[2] = *(const uint32_t*)(Ps + r0 * HY4_TC_PS + kc + 8);
                a[3] = *(const uint32_t*)(Ps + (r0 + 8) * HY4_TC_PS + kc + 8);
                const int lk = ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ld8 = (lane >> 4) * 8;
#pragma unroll
                for (int nt = 0; nt < 16; nt += 2) {
                    const uint32_t ad = (uint32_t)__cvta_generic_to_shared(Ks + lk * HY4_TC_QS + 128 * dh + 8 * nt + ld8);
                    uint32_t b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ad));
                    mma16816_bf16(acc[nt], a, b);
                    mma16816_bf16(acc[nt + 1], a, b + 2);
                }
            }
        }
    }
    __syncthreads();
    for (int h = 0; h < 2; h++) {
        const int r = r0 + 8 * h;
        if (h0 + r >= anh) continue;
        const float den = lrow[r] + expf(sink[h0 + r] - mrow[r]);
        float* op = o + ((size_t)i * anh + h0 + r) * HD + 128 * dh;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int c = 8 * nt + 2 * (lane & 3);
            op[c] = acc[nt][2 * h] / den;
            op[c + 1] = acc[nt][2 * h + 1] / den;
        }
    }
}

// combine split partials: block per (query, head), 256 threads (2 dims each)
__global__ void k_attn_comb(const float* part, int nsplit, const float* sink, float* o, int h0 = 0, int pos0 = 0,
                            const float* rcos = nullptr, const float* rsin = nullptr, bf16* oq = nullptr,
                            int nh = NH) {
    int i = blockIdx.x, hh = blockIdx.y + h0, t = threadIdx.x;
    const float* pp = part + ((size_t)i * nh + hh) * nsplit * (HD + 2);
    float m = -INFINITY;
    for (int s = 0; s < nsplit; s++) m = fmaxf(m, pp[s * (HD + 2)]);
    float l = 0.f, a0 = 0.f, a1 = 0.f;
    for (int s = 0; s < nsplit; s++) {
        float ms = pp[s * (HD + 2)];
        float f = ms == -INFINITY ? 0.f : expf(ms - m);
        l += pp[s * (HD + 2) + 1] * f;
        a0 += pp[s * (HD + 2) + 2 + 2 * t] * f;
        a1 += pp[s * (HD + 2) + 2 + 2 * t + 1] * f;
    }
    float den = l + expf(sink[hh] - m);
    float* op = o + ((size_t)i * nh + hh) * HD + 2 * t;
    float a = a0 / den, b = a1 / den;
    if (rcos && 2 * t >= HD - RD) {   // R10: inverse rope (k_rope, inverse = 1)
        const int jj = t - (HD - RD) / 2, p = pos0 + i;
        const float c = rcos[(size_t)p * 32 + jj], sn = -rsin[(size_t)p * 32 + jj];
        const float a2 = a * c - b * sn, b2 = a * sn + b * c;
        a = a2;
        b = b2;
    }
    op[0] = a;
    op[1] = b;
    if (oq) q8_pair(a, b, oq + ((size_t)i * nh + hh) * HD + 2 * t);   // R10: the wo_a input, FP8-rounded bf16
}

