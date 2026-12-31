#pragma once
// Lossless Ampere Tensor-Core MXFP4 (E2M1 + UE8M0) MoE Kernels for DeepSeek-V4.1-Flash.
// Ported and adapted from Mistral 5 Flash's verified FB=544 B fragment MMA engine:
// - Exact zero-byte-overhead FB=544 B fragment layout:
//     w1 (2304 x 5120): 144 x 80 x 544 = 6,266,880 B
//     w3 (2304 x 5120): 144 x 80 x 544 = 6,266,880 B
//     w2 (5120 x 2304): 320 x 36 x 544 = 6,266,880 B
//     Total = 18,800,640 B == expert_bytes(XF_FP4) EXACTLY!
// - Lossless E2M1 -> BF16 decode via Marlin shift + fma.rn.bf16x2 * 2^126 (preserves exact 0.5 subnormal!)
//   + mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 + exact FP32 e8m0f scaling (all e=0..254 exact!).
// - Unique-expert grouping (Mxfp4Plan): reads each resident 18.8 MB VRAM expert ONCE across all R <= 8
//   verify / draft rows (up to 6x less HBM2e traffic during DSpark verify and 5x during DSpark draft!).
// - Also includes:
//     * k_mxfp4_to_frag / k_mxfp4_from_frag: exact round-trip conversion for load / admission / swap D2H.
//     * k_deq_fp4_frag: fast prefill BF16 dequant directly from fragment layout (for cuBLAS m > FX_FP4_MAX).
//     * k_fx_fp4_w13 / k_fx_fp4_w2: fused on-the-fly MXFP4 prefill MMA for small-m (m <= 64) experts,
//       eliminating the 70.8 MB BF16 dequant write + read round-trip!
// - Controlled by DSV4_FP4_MMA=1 (default ON; =0 falls back to canonical XF_FP4 + k_moe_gemv5 for exact A/B).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace dsv4 {

constexpr int MX_FB = 544;
constexpr int MX_PLAN_P = MAXR * TOPK;  // 48

struct Mxfp4Plan {
    int nu;
    unsigned int ctr13, ctr2;
    int pad;
    int slot[MX_PLAN_P];         // local VRAM slot of unique resident expert u (-1 past nu)
    int8_t up[MX_PLAN_P][MAXR];  // pair index (r * TOPK + k) of token row r routed to u, or -1
};
static_assert(sizeof(Mxfp4Plan) <= 1024, "Mxfp4Plan fits in 1 KB");

// Exact OCP E2M1 nibbles (at bits 12-15 & 28-31) -> BF16 pair holding value * 2^-126,
// then fma.rn.bf16x2(..., 2^+126, -0.0) recovers exact normal BF16 values 0, +-0.5..+-6 (incl. 0.5 subnormal!).
__device__ __forceinline__ uint32_t mx_e2m1_bf(uint32_t q) {
    return (q & 0x80008000u) | ((q >> 6) & 0x01C001C0u);
}
constexpr uint32_t MX_BF_2P126 = 0x7E807E80u;
__device__ __forceinline__ uint32_t mx_bmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
    return d;
}
__device__ __forceinline__ void mx_mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float mx_e8f(uint32_t e) {
    return e ? __uint_as_float(e << 23) : ldexpf(1.f, -127);
}

// One 64-column chunk (two 32-element UE8M0 groups = four k16 MMA steps) for a lane.
__device__ __forceinline__ void mx_chunk_mma(float* c, uint4 w, uint32_t sw, const bf16* bp, bool ok) {
    const uint32_t q[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int gi = 0; gi < 2; gi++) {
        float t[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int s = 2 * gi + h;
            const uint32_t b0 = ok ? *reinterpret_cast<const uint32_t*>(bp + 16 * s) : 0u;
            const uint32_t b1 = ok ? *reinterpret_cast<const uint32_t*>(bp + 16 * s + 8) : 0u;
            mx_mma16816(t,
                        mx_bmul2(mx_e2m1_bf(q[s]), MX_BF_2P126),
                        mx_bmul2(mx_e2m1_bf(q[s] << 4), MX_BF_2P126),
                        mx_bmul2(mx_e2m1_bf(q[s] << 8), MX_BF_2P126),
                        mx_bmul2(mx_e2m1_bf(q[s] << 12), MX_BF_2P126),
                        b0, b1);
        }
        const float sa = mx_e8f((sw >> (16 * gi)) & 0xffu);
        const float sb = mx_e8f((sw >> (16 * gi + 8)) & 0xffu);
        c[0] = fmaf(t[0], sa, c[0]);
        c[1] = fmaf(t[1], sa, c[1]);
        c[2] = fmaf(t[2], sb, c[2]);
        c[3] = fmaf(t[3], sb, c[3]);
    }
}

// ---------------- Fragment Relayout: Canonical XF_FP4 <-> FB=544 B Fragment Order ----------------

// Convert one MXFP4 matrix W[N][K] (codes [N][K/2] followed by scales [N][K/32]) -> fragment order [N/16][K/64][544 B].
__global__ void k_mxfp4_mat_to_frag(const uint8_t* __restrict__ src_q, const uint8_t* __restrict__ src_s,
                                    uint8_t* __restrict__ dst, int N, int K) {
    constexpr int WPB = MX_FB / 4;  // 136 uint32 words per 544 B block
    const int NCK = K / 64;
    const size_t nwords = (size_t)(N / 16) * NCK * WPB;
    for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < nwords; j += (size_t)gridDim.x * blockDim.x) {
        const size_t blk = j / WPB;
        const int w = (int)(j - blk * WPB);
        const int t = (int)(blk / NCK), c = (int)(blk - (size_t)t * NCK);
        uint32_t out = 0;
        if (w < 128) {
            const int L = w >> 2, stp = w & 3;
            const int ra = t * 16 + (L >> 2), rb = ra + 8;
            const int k0 = c * 64 + stp * 16 + 2 * (L & 3);
            const int rr[8] = {rb, ra, rb, ra, rb, ra, rb, ra};
            const int kk[8] = {k0 + 8, k0 + 8, k0, k0, k0 + 9, k0 + 9, k0 + 1, k0 + 1};
#pragma unroll
            for (int b = 0; b < 8; b++) {
                const uint32_t by = src_q[(size_t)rr[b] * (K / 2) + (kk[b] >> 1)];
                out |= ((kk[b] & 1) ? (by >> 4) : (by & 15u)) << (4 * b);
            }
        } else {
            const int ra = t * 16 + (w - 128), rb = ra + 8;
            const uint32_t v0 = src_s[(size_t)ra * (K / 32) + 2 * c];
            const uint32_t v1 = src_s[(size_t)rb * (K / 32) + 2 * c];
            const uint32_t v2 = src_s[(size_t)ra * (K / 32) + 2 * c + 1];
            const uint32_t v3 = src_s[(size_t)rb * (K / 32) + 2 * c + 1];
            out = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
        }
        reinterpret_cast<uint32_t*>(dst)[j] = out;
    }
}

// Convert one full DSV4 MXFP4 expert (w1 | w3 | w2, 18,800,640 B) from canonical -> fragment layout.
__global__ void k_mxfp4_exp_to_frag(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    constexpr size_t MB = (size_t)INTER * (D / 2 + D / 32);  // 6,266,880 B (same for w1, w3, w2!)
    constexpr int WPB = MX_FB / 4;
    constexpr size_t NW_M = MB / 4;  // 1,566,720 uint32 words per matrix
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < 3 * NW_M;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int mat = (int)(idx / NW_M);
        const size_t j = idx - (size_t)mat * NW_M;
        const int N = (mat == 2) ? D : INTER;
        const int K = (mat == 2) ? INTER : D;
        const int NCK = K / 64;
        const uint8_t* mq = src + (size_t)mat * MB;
        const uint8_t* ms = mq + (size_t)N * (K / 2);
        const size_t blk = j / WPB;
        const int w = (int)(j - blk * WPB);
        const int t = (int)(blk / NCK), c = (int)(blk - (size_t)t * NCK);
        uint32_t out = 0;
        if (w < 128) {
            const int L = w >> 2, stp = w & 3;
            const int ra = t * 16 + (L >> 2), rb = ra + 8;
            const int k0 = c * 64 + stp * 16 + 2 * (L & 3);
            const int rr[8] = {rb, ra, rb, ra, rb, ra, rb, ra};
            const int kk[8] = {k0 + 8, k0 + 8, k0, k0, k0 + 9, k0 + 9, k0 + 1, k0 + 1};
#pragma unroll
            for (int b = 0; b < 8; b++) {
                const uint32_t by = mq[(size_t)rr[b] * (K / 2) + (kk[b] >> 1)];
                out |= ((kk[b] & 1) ? (by >> 4) : (by & 15u)) << (4 * b);
            }
        } else {
            const int ra = t * 16 + (w - 128), rb = ra + 8;
            out = (uint32_t)ms[(size_t)ra * (K / 32) + 2 * c] |
                  ((uint32_t)ms[(size_t)rb * (K / 32) + 2 * c] << 8) |
                  ((uint32_t)ms[(size_t)ra * (K / 32) + 2 * c + 1] << 16) |
                  ((uint32_t)ms[(size_t)rb * (K / 32) + 2 * c + 1] << 24);
        }
        reinterpret_cast<uint32_t*>(dst + (size_t)mat * MB)[j] = out;
    }
}

// Inverse conversion: fragment layout -> canonical XF_FP4 layout (for swap=1 D2H eviction and DSV4_SWAPCHK).
// One thread per 2-element canonical byte (plus scales) -> zero atomics, bit-exact inverse!
__global__ void k_mxfp4_exp_from_frag(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    constexpr size_t MB = (size_t)INTER * (D / 2 + D / 32);
    constexpr size_t NQ = (size_t)INTER * (D / 2);  // 5,898,240 code bytes per matrix
    constexpr size_t NS = (size_t)INTER * (D / 32); // 368,640 scale bytes per matrix
    // Pass 1: code bytes (each thread writes 1 byte = 2 adjacent columns k0, k0+1 of row r)
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < 3 * NQ;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int mat = (int)(idx / NQ);
        const size_t bi = idx - (size_t)mat * NQ;
        const int K = (mat == 2) ? INTER : D;
        const int NCK = K / 64;
        const int row = (int)(bi / (K / 2));
        const int col_even = (int)(bi - (size_t)row * (K / 2)) * 2;
        const int t = row >> 4, r_in = row & 15;
        const int is_hi_row = r_in >> 3, g = r_in & 7;
        const int c = col_even >> 6, col_in = col_even & 63;
        const int stp = col_in >> 4, col16 = col_in & 15;
        const int is_hi8 = col16 >> 3, tq = (col16 & 7) >> 1;
        const int L = (g << 2) | tq;
        const uint32_t* blk = reinterpret_cast<const uint32_t*>(
            src + (size_t)mat * MB + ((size_t)t * NCK + c) * MX_FB);
        const uint32_t word = blk[L * 4 + stp];
        // In word, nibbles b=0..7 map to:
        // b=0:(rb,k0+8), b=1:(ra,k0+8), b=2:(rb,k0), b=3:(ra,k0),
        // b=4:(rb,k0+9), b=5:(ra,k0+9), b=6:(rb,k0+1), b=7:(ra,k0+1)
        const int b_even = (is_hi8 ? 0 : 2) + (is_hi_row ? 0 : 1);
        const int b_odd = b_even + 4;
        const uint8_t lo = (uint8_t)((word >> (4 * b_even)) & 15u);
        const uint8_t hi = (uint8_t)((word >> (4 * b_odd)) & 15u);
        dst[(size_t)mat * MB + bi] = (uint8_t)(lo | (hi << 4));
    }
    // Pass 2: scale bytes
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < 3 * NS;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int mat = (int)(idx / NS);
        const size_t si = idx - (size_t)mat * NS;
        const int K = (mat == 2) ? INTER : D;
        const int NCK = K / 64;
        const int row = (int)(si / (K / 32));
        const int grp = (int)(si - (size_t)row * (K / 32));
        const int t = row >> 4, r_in = row & 15;
        const int is_hi_row = r_in >> 3, g = r_in & 7;
        const int c = grp >> 1, gi = grp & 1;
        const uint32_t* scw = reinterpret_cast<const uint32_t*>(
            src + (size_t)mat * MB + ((size_t)t * NCK + c) * MX_FB + 512);
        const uint32_t sw = scw[g];
        const uint8_t sc = (uint8_t)((sw >> (16 * gi + (is_hi_row ? 8 : 0))) & 0xffu);
        dst[(size_t)mat * MB + NQ + si] = sc;
    }
}

// ---------------- Decode Unique-Expert Grouping + Tensor-Core MMA Kernels ----------------

// Builds Mxfp4Plan on GPU (1 block, 0 host sync) and converts xq[R][D] FP32 -> xb[R][D] BF16 (exact: FP8-rounded).
__global__ void __launch_bounds__(256) k_mxfp4_plan(const int* __restrict__ ids, const int* __restrict__ ls,
                                                    const float* __restrict__ xq, int R,
                                                    Mxfp4Plan* __restrict__ P, bf16* __restrict__ xb) {
    __shared__ int first[NE + 1], sid[MX_PLAN_P], sslot[MX_PLAN_P], su[MX_PLAN_P];
    const int tid = threadIdx.x, n = R * TOPK, n4 = R * (D / 4);
    for (int i = tid; i <= NE; i += 256) first[i] = MX_PLAN_P;
    for (int i = tid; i < MX_PLAN_P * (MAXR / 4); i += 256)
        reinterpret_cast<int*>(&P->up[0][0])[i] = -1;
    // Convert xq -> xb in parallel with shared init (Wave 4F: skip when xq == nullptr because xb is already BF16!)
    if (xq && xb) {
        for (int i = tid; i < n4; i += 256) {
            const float4 v = reinterpret_cast<const float4*>(xq)[i];
            const bf162 a = __floats2bfloat162_rn(v.x, v.y);
            const bf162 b = __floats2bfloat162_rn(v.z, v.w);
            reinterpret_cast<uint2*>(xb)[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&a),
                                                         *reinterpret_cast<const uint32_t*>(&b));
        }
    }
    int ex = NE, sl = -1;
    if (tid < n) {
        ex = ids[tid];
        sl = (ex >= 0 && ex < NE) ? ls[ex] : -1;
        sid[tid] = ex;
        sslot[tid] = sl;
    }
    __syncthreads();
    if (sl >= 0) atomicMin(&first[ex], tid);
    __syncthreads();
    if (tid < 32) {
        int nu = 0;
        for (int p0 = 0; p0 < MX_PLAN_P; p0 += 32) {
            const int p = p0 + tid;
            const bool lead = p < n && sslot[p] >= 0 && first[sid[p]] == p;
            const unsigned b = __ballot_sync(0xffffffffu, lead);
            if (lead) {
                const int u = nu + __popc(b & ((1u << tid) - 1u));
                su[p] = u;
                P->slot[u] = sslot[p];
            }
            nu += __popc(b);
        }
        for (int u = nu + tid; u < MX_PLAN_P; u += 32) P->slot[u] = -1;
        if (tid == 0) {
            P->nu = nu;
            P->ctr13 = 0u;
            P->ctr2 = 0u;
        }
    }
    __syncthreads();
    if (sl >= 0) P->up[su[first[ex]]][tid / TOPK] = (int8_t)tid;
}

// Phase 1: 4-Warp High-Occupancy Work-Stealing Gate + Up (w1 & w3) for all R <= 8 rows in ONE pass per unique resident expert!
// Block: 128 (4 warps split D/64 = 80 chunks -> 20 chunks/warp in 5x4 exact batches; max 8 CTAs/SM occupancy on Ampere!).
// Grid: bounded persistent grid (<= 8 * SM_count) with atomic tile work-stealing -> ZERO empty-CTA launch bloat AND ZERO
// modulo tail-wave imbalance for ANY nu (1..36)!
__global__ void __launch_bounds__(128, 4) k_mxfp4_w13_mma(Mxfp4Plan* __restrict__ P,
                                                          const bf16* __restrict__ xb,
                                                          const uint8_t* __restrict__ slots,
                                                          size_t xbytes, int R, float* __restrict__ gu) {
    const int nu = P->nu;
    if (nu <= 0) return;
    constexpr size_t MB = (size_t)INTER * (D / 2 + D / 32);
    constexpr int NT = INTER / 16;   // 144
    constexpr int N2 = 2 * NT;       // 288
    constexpr int NCK = D / 64;      // 80 (20 chunks/warp x 4 warps = 80 exact)
    const int total = nu * N2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    const bool ok = g < R;
    const bf16* xg = xb + (size_t)(ok ? g : 0) * D + 2 * tq;
    __shared__ float red[4][32][4];
    __shared__ int s_idx;
    while (true) {
        if (threadIdx.x == 0) s_idx = (int)atomicAdd(&P->ctr13, 1u);
        __syncthreads();
        const int idx = s_idx;
        if (idx >= total) return;
        const int u = idx / N2;
        const int bx = idx - u * N2;
        const int slot = P->slot[u];
        if (slot < 0) continue;
        const int mat = bx >= NT ? 1 : 0;
        const int t = mat ? (bx - NT) : bx;
        const uint8_t* tb = slots + (size_t)slot * xbytes + (size_t)mat * MB + (size_t)t * NCK * MX_FB;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int b0 = 0; b0 < NCK; b0 += 16) {
            uint4 wv[4];
            uint32_t sw[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint8_t* bp = tb + (size_t)(b0 + warp + 4 * i) * MX_FB;
                wv[i] = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
                sw[i] = __ldg(reinterpret_cast<const uint32_t*>(bp + 512) + g);
            }
#pragma unroll
            for (int i = 0; i < 4; i++)
                mx_chunk_mma(c, wv[i], sw[i], xg + (b0 + warp + 4 * i) * 64, ok);
        }
#pragma unroll
        for (int q = 0; q < 4; q++) red[warp][lane][q] = c[q];
        __syncthreads();
        if (warp == 0) {
            const int row_base = mat * INTER + t * 16;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int r = 2 * tq + (q & 1);
                if (r >= R) continue;
                const int p = P->up[u][r];
                if (p < 0) continue;
                const int row = row_base + g + (q >> 1) * 8;
                gu[(size_t)p * 2 * INTER + row] = (red[0][lane][q] + red[1][lane][q]) + (red[2][lane][q] + red[3][lane][q]);
            }
        }
        __syncthreads();
    }
}

// Fused GLU + FP8-round + BF16 write into hb (resident) OR optional zero-fill yx (non-resident) in ONE launch!
// When ZERO_YX=false (DSV4_X5_ROW=1), grid is dim3(INTER / 256, R * TOPK) -> 2.2x smaller grid and 0 wasted yx writes!
template <bool ZERO_YX = true>
__global__ void __launch_bounds__(256) k_mxfp4_glu_q_hb(const float* __restrict__ gu,
                                                        const float* __restrict__ w,
                                                        const int* __restrict__ ids,
                                                        const int* __restrict__ ls,
                                                        int R,
                                                        bf16* __restrict__ hb,
                                                        float* __restrict__ yx,
                                                        Mxfp4Plan* __restrict__ P = nullptr) {
    if (P && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) P->ctr2 = 0u;
    const int rk = blockIdx.y;
    const int ex = ids[rk];
    const int sl = (ex >= 0 && ex < NE) ? ls[ex] : -1;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (sl < 0) {
        if constexpr (ZERO_YX) {
            if (c < D) yx[(size_t)rk * D + c] = 0.f;
        }
        return;
    }
    if (c >= INTER) return;
    const float g = fminf(gu[(size_t)rk * 2 * INTER + c], CLAMP);
    const float u = fminf(fmaxf(gu[(size_t)rk * 2 * INTER + INTER + c], -CLAMP), CLAMP);
    const float v = w[rk] * (siluf_(g) * u);
    const float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s8 = pow2ceil_f(am * (1.f / 448.f));
    const float vf = e4m3_rne(fminf(fmaxf(v / s8, -448.f), 448.f)) * s8;
    hb[(size_t)rk * INTER + c] = __float2bfloat16_rn(vf);
}

// Convert d_hh[R * TOPK][INTER] FP32 -> hb[R * TOPK][INTER] BF16 (only for resident pairs) and zero d_yx for non-resident pairs.
__global__ void __launch_bounds__(256) k_mxfp4_h2b_and_zero(const float* __restrict__ hh,
                                                            const int* __restrict__ ids,
                                                            const int* __restrict__ ls,
                                                            int R, bf16* __restrict__ hb,
                                                            float* __restrict__ yx,
                                                            Mxfp4Plan* __restrict__ P = nullptr) {
    if (P && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) P->ctr2 = 0u;
    const int p = blockIdx.y;
    const int ex = ids[p];
    const int sl = (ex >= 0 && ex < NE) ? ls[ex] : -1;
    if (sl >= 0) {
        const float4* src = reinterpret_cast<const float4*>(hh + (size_t)p * INTER);
        uint2* dst = reinterpret_cast<uint2*>(hb + (size_t)p * INTER);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < INTER / 4; i += gridDim.x * blockDim.x) {
            const float4 v = src[i];
            const bf162 a = __floats2bfloat162_rn(v.x, v.y);
            const bf162 b = __floats2bfloat162_rn(v.z, v.w);
            dst[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
        }
    } else {
        float4* yd = reinterpret_cast<float4*>(yx + (size_t)p * D);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D / 4; i += gridDim.x * blockDim.x)
            yd[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

// Phase 2: 4-Warp High-Occupancy Work-Stealing Down (w2) for all R <= 8 rows in ONE pass per unique resident expert!
// Block: 128 (4 warps split INTER/64 = 36 chunks -> 9 chunks/warp = 2x4 + 1 exact!).
// Grid: bounded persistent grid (<= 8 * SM_count) with atomic tile work-stealing -> ZERO empty CTAs & ZERO tail imbalance!
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_mma(Mxfp4Plan* __restrict__ P,
                                                         const bf16* __restrict__ hb,
                                                         const uint8_t* __restrict__ slots,
                                                         size_t xbytes, int R, float* __restrict__ yx) {
    const int nu = P->nu;
    if (nu <= 0) return;
    constexpr size_t W2_OFF = 2ull * (size_t)INTER * (D / 2 + D / 32);  // 12,533,760 B
    constexpr int NT = D / 16;        // 320
    constexpr int NCK = INTER / 64;   // 36 (9 chunks/warp x 4 warps = 36 exact)
    const int total = nu * NT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    __shared__ float red[4][32][4];
    __shared__ int s_idx;
    while (true) {
        if (threadIdx.x == 0) s_idx = (int)atomicAdd(&P->ctr2, 1u);
        __syncthreads();
        const int idx = s_idx;
        if (idx >= total) return;
        const int u = idx / NT;
        const int t = idx - u * NT;
        const int slot = P->slot[u];
        if (slot < 0) continue;
        const uint8_t* tb = slots + (size_t)slot * xbytes + W2_OFF + (size_t)t * NCK * MX_FB;
        const int pg = g < R ? P->up[u][g] : -1;
        const bf16* ag = hb + (size_t)(pg >= 0 ? pg : 0) * INTER + 2 * tq;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int b0 = 0; b0 < 32; b0 += 16) {
            uint4 wv[4];
            uint32_t sw[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint8_t* bp = tb + (size_t)(b0 + warp + 4 * i) * MX_FB;
                wv[i] = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
                sw[i] = __ldg(reinterpret_cast<const uint32_t*>(bp + 512) + g);
            }
#pragma unroll
            for (int i = 0; i < 4; i++)
                mx_chunk_mma(c, wv[i], sw[i], ag + (b0 + warp + 4 * i) * 64, pg >= 0);
        }
        {
            const int ch = 32 + warp;
            const uint8_t* bp = tb + (size_t)ch * MX_FB;
            mx_chunk_mma(c, __ldg(reinterpret_cast<const uint4*>(bp) + lane),
                         __ldg(reinterpret_cast<const uint32_t*>(bp + 512) + g), ag + ch * 64, pg >= 0);
        }
#pragma unroll
        for (int q = 0; q < 4; q++) red[warp][lane][q] = c[q];
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int r = 2 * tq + (q & 1);
                if (r >= R) continue;
                const int p = P->up[u][r];
                if (p < 0) continue;
                const int row = t * 16 + g + (q >> 1) * 8;
                yx[(size_t)p * D + row] = (red[0][lane][q] + red[1][lane][q]) + (red[2][lane][q] + red[3][lane][q]);
            }
        }
        __syncthreads();
    }
}

// ---------------- Prefill: Direct Dequant from Fragment Layout + Fused Small-m MXFP4 MMA ----------------

// Fast prefill dequant of ONE fragment-ordered matrix [N/16][K/64][544 B] -> row-major BF16 [N][K].
// Wave 6: Coalesced shared-memory tile transpose + pure BF16 power-of-2 scaling (exact for all e >= 2,
// exact FP32 fallback for subnormal e <= 1) -> 128-byte coalesced uint4 row-major stores!
// Launch with blockDim = 256 (8 warps = 8 blocks of 16x64 per CTA), grid = cdiv(nblk * 32, 256).
__device__ __forceinline__ uint32_t mx_scale_bf2_exact(uint32_t p, uint32_t e) {
    if (e >= 2u && e <= 252u) {
        const uint32_t s = (e << 7) & 0xFFFFu;
        return mx_bmul2(p, s | (s << 16));
    }
    const float sc = mx_e8f(e);
    const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&p));
    const bf162 r = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__global__ void __launch_bounds__(256) k_deq_fp4_frag(const uint8_t* __restrict__ src, int N, int K,
                                                      bf16* __restrict__ out) {
    __shared__ __align__(16) bf16 sm[8][16][72];  // 72 bf16 = 144 B (16B-aligned for uint4 & 0 bank conflicts)
    const int NCK = K / 64;
    const size_t nblk = (size_t)(N / 16) * NCK;
    const size_t blk = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (blk >= nblk) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    const int t = (int)(blk / NCK), c = (int)(blk - (size_t)t * NCK);
    const uint8_t* bp = src + blk * MX_FB;
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint32_t sw = __ldg(reinterpret_cast<const uint32_t*>(bp + 512) + g);
    const uint32_t q[4] = {w.x, w.y, w.z, w.w};
    const uint32_t ea0 = sw & 0xffu, eb0 = (sw >> 8) & 0xffu;
    const uint32_t ea1 = (sw >> 16) & 0xffu, eb1 = (sw >> 24) & 0xffu;
#pragma unroll
    for (int s = 0; s < 4; s++) {
        const uint32_t ea = (s < 2) ? ea0 : ea1;
        const uint32_t eb = (s < 2) ? eb0 : eb1;
        const int kin = s * 16 + 2 * tq;
        const uint32_t qs = q[s];
        const uint32_t p0 = mx_scale_bf2_exact(mx_bmul2(mx_e2m1_bf(qs), MX_BF_2P126), ea);
        const uint32_t p1 = mx_scale_bf2_exact(mx_bmul2(mx_e2m1_bf(qs << 4), MX_BF_2P126), eb);
        const uint32_t p2 = mx_scale_bf2_exact(mx_bmul2(mx_e2m1_bf(qs << 8), MX_BF_2P126), ea);
        const uint32_t p3 = mx_scale_bf2_exact(mx_bmul2(mx_e2m1_bf(qs << 12), MX_BF_2P126), eb);
        *reinterpret_cast<uint32_t*>(&sm[warp][g][kin]) = p0;
        *reinterpret_cast<uint32_t*>(&sm[warp][g + 8][kin]) = p1;
        *reinterpret_cast<uint32_t*>(&sm[warp][g][kin + 8]) = p2;
        *reinterpret_cast<uint32_t*>(&sm[warp][g + 8][kin + 8]) = p3;
    }
    __syncwarp();
    // 128-byte coalesced row-major uint4 stores (8 adjacent lanes write 1 full 64-bf16 = 128 B row!)
    bf16* dst_base = out + (size_t)(t * 16) * K + c * 64;
#pragma unroll
    for (int it = 0; it < 4; it++) {
        const int idx = it * 32 + lane;
        const int rl = idx >> 3;
        const int cu4 = idx & 7;
        *reinterpret_cast<uint4*>(dst_base + (size_t)rl * K + cu4 * 8) =
            *reinterpret_cast<const uint4*>(&sm[warp][rl][cu4 * 8]);
    }
}

// Fused on-the-fly prefill MXFP4 MMA for small-m (1 <= m <= 80 FRAG / <= 48 CANON) routed experts!
// Eliminates writing 70.8 MB of BF16 dequantized weights to VRAM + re-reading in cuBLAS.
// Works for BOTH canonical XF_FP4 (FRAG=false, e.g. host-staged experts) and FB=544 B fragment slots (FRAG=true)!
// Each block handles ONE 16-row output tile and up to 8 token rows (tile_m = blockIdx.y, rows [8*tile_m, min(m, 8*tile_m+8))).
// For W13 (WHICH=0): gathers xq[rows[r]] directly, computes BOTH w1 and w3, applies exact SwiGLU + q_fp8 -> hq[m][INTER]!
// For W2  (WHICH=1): reads hq[m][INTER], computes w2 -> Y[m][D]!
template <bool FRAG>
__global__ void __launch_bounds__(128) k_fx_fp4_w13(const uint8_t* __restrict__ w1_q, const uint8_t* __restrict__ w1_s,
                                                    const uint8_t* __restrict__ w3_q, const uint8_t* __restrict__ w3_s,
                                                    const bf16* __restrict__ xq, const int* __restrict__ rows,
                                                    const float* __restrict__ rwt, int m,
                                                    float* __restrict__ h_out) {
    const int t = blockIdx.x;  // 0 .. INTER/16 - 1 (144)
    const int m0 = blockIdx.y * 8;
    const int mr = min(8, m - m0);
    if (mr <= 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    constexpr int NCK = D / 64;  // 80
    const bool ok = g < mr;
    const int tok_g = ok ? rows[m0 + g] : 0;
    const bf16* xg = xq + (size_t)tok_g * D + 2 * tq;

    float cg[4] = {0.f, 0.f, 0.f, 0.f};
    float cu[4] = {0.f, 0.f, 0.f, 0.f};

    if constexpr (FRAG) {
        const uint8_t* tb1 = w1_q + (size_t)t * NCK * MX_FB;
        const uint8_t* tb3 = w3_q + (size_t)t * NCK * MX_FB;
        for (int b0 = 0; b0 < NCK; b0 += 16) {
            uint4 w1v[4], w3v[4];
            uint32_t s1v[4], s3v[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const size_t off = (size_t)(b0 + warp + 4 * i) * MX_FB;
                w1v[i] = __ldg(reinterpret_cast<const uint4*>(tb1 + off) + lane);
                s1v[i] = __ldg(reinterpret_cast<const uint32_t*>(tb1 + off + 512) + g);
                w3v[i] = __ldg(reinterpret_cast<const uint4*>(tb3 + off) + lane);
                s3v[i] = __ldg(reinterpret_cast<const uint32_t*>(tb3 + off + 512) + g);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const bf16* bp = xg + (b0 + warp + 4 * i) * 64;
                mx_chunk_mma(cg, w1v[i], s1v[i], bp, ok);
                mx_chunk_mma(cu, w3v[i], s3v[i], bp, ok);
            }
        }
    } else {
        // Canonical XF_FP4 layout: row-major q[N][K/2], s[N][K/32]
        const int ra = t * 16 + g, rb = ra + 8;
        const uint8_t* q1a = w1_q + (size_t)ra * (D / 2);
        const uint8_t* q1b = w1_q + (size_t)rb * (D / 2);
        const uint8_t* s1a = w1_s + (size_t)ra * (D / 32);
        const uint8_t* s1b = w1_s + (size_t)rb * (D / 32);
        const uint8_t* q3a = w3_q + (size_t)ra * (D / 2);
        const uint8_t* q3b = w3_q + (size_t)rb * (D / 2);
        const uint8_t* s3a = w3_s + (size_t)ra * (D / 32);
        const uint8_t* s3b = w3_s + (size_t)rb * (D / 32);
        auto pack_word = [](uint8_t ba0, uint8_t bb0, uint8_t ba8, uint8_t bb8) -> uint32_t {
            // b0=(bb8 lo), b1=(ba8 lo), b2=(bb0 lo), b3=(ba0 lo), b4=(bb8 hi), b5=(ba8 hi), b6=(bb0 hi), b7=(ba0 hi)
            return ((uint32_t)(bb8 & 15u)) | ((uint32_t)(ba8 & 15u) << 4) |
                   ((uint32_t)(bb0 & 15u) << 8) | ((uint32_t)(ba0 & 15u) << 12) |
                   ((uint32_t)(bb8 >> 4) << 16) | ((uint32_t)(ba8 >> 4) << 20) |
                   ((uint32_t)(bb0 >> 4) << 24) | ((uint32_t)(ba0 >> 4) << 28);
        };
        for (int ch = warp; ch < NCK; ch += 4) {
            const int kbase = ch * 64 + 2 * tq;
            uint32_t qw1[4], qw3[4];
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const int k0 = kbase + s * 16;
                qw1[s] = pack_word(__ldg(q1a + (k0 >> 1)), __ldg(q1b + (k0 >> 1)),
                                   __ldg(q1a + ((k0 + 8) >> 1)), __ldg(q1b + ((k0 + 8) >> 1)));
                qw3[s] = pack_word(__ldg(q3a + (k0 >> 1)), __ldg(q3b + (k0 >> 1)),
                                   __ldg(q3a + ((k0 + 8) >> 1)), __ldg(q3b + ((k0 + 8) >> 1)));
            }
            const uint32_t sw1 = (uint32_t)__ldg(s1a + 2 * ch) | ((uint32_t)__ldg(s1b + 2 * ch) << 8) |
                                 ((uint32_t)__ldg(s1a + 2 * ch + 1) << 16) | ((uint32_t)__ldg(s1b + 2 * ch + 1) << 24);
            const uint32_t sw3 = (uint32_t)__ldg(s3a + 2 * ch) | ((uint32_t)__ldg(s3b + 2 * ch) << 8) |
                                 ((uint32_t)__ldg(s3a + 2 * ch + 1) << 16) | ((uint32_t)__ldg(s3b + 2 * ch + 1) << 24);
            const bf16* bp = xg + ch * 64;
            mx_chunk_mma(cg, make_uint4(qw1[0], qw1[1], qw1[2], qw1[3]), sw1, bp, ok);
            mx_chunk_mma(cu, make_uint4(qw3[0], qw3[1], qw3[2], qw3[3]), sw3, bp, ok);
        }
    }

    __shared__ float rg[4][32][4], ru[4][32][4];
#pragma unroll
    for (int q = 0; q < 4; q++) { rg[warp][lane][q] = cg[q]; ru[warp][lane][q] = cu[q]; }
    __syncthreads();
    if (warp) return;
    // Write raw gated+clamped SwiGLU * wt (then a fast 1-launch q_fp8 rounds per 32 across INTER, preserving exact 32-group semantics!)
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const int r = 2 * tq + (q & 1);
        if (r >= mr) continue;
        const int row = t * 16 + g + (q >> 1) * 8;
        const float gv = fminf((rg[0][lane][q] + rg[1][lane][q]) + (rg[2][lane][q] + rg[3][lane][q]), CLAMP);
        const float uv = fminf(fmaxf((ru[0][lane][q] + ru[1][lane][q]) + (ru[2][lane][q] + ru[3][lane][q]), -CLAMP), CLAMP);
        const float hv = rwt[m0 + r] * (siluf_(gv) * uv);
        h_out[(size_t)(m0 + r) * INTER + row] = hv;
    }
}

template <bool FRAG>
__global__ void __launch_bounds__(128) k_fx_fp4_w2(const uint8_t* __restrict__ w2_q, const uint8_t* __restrict__ w2_s,
                                                   const bf16* __restrict__ hq, int m,
                                                   float* __restrict__ Y) {
    const int t = blockIdx.x;  // 0 .. D/16 - 1 (320)
    const int m0 = blockIdx.y * 8;
    const int mr = min(8, m - m0);
    if (mr <= 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    constexpr int NCK = INTER / 64;  // 36
    const bool ok = g < mr;
    const bf16* ag = hq + (size_t)(m0 + (ok ? g : 0)) * INTER + 2 * tq;
    float c[4] = {0.f, 0.f, 0.f, 0.f};

    if constexpr (FRAG) {
        const uint8_t* tb = w2_q + (size_t)t * NCK * MX_FB;
#pragma unroll
        for (int b0 = 0; b0 < 32; b0 += 16) {
            uint4 wv[4];
            uint32_t sw[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint8_t* bp = tb + (size_t)(b0 + warp + 4 * i) * MX_FB;
                wv[i] = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
                sw[i] = __ldg(reinterpret_cast<const uint32_t*>(bp + 512) + g);
            }
#pragma unroll
            for (int i = 0; i < 4; i++)
                mx_chunk_mma(c, wv[i], sw[i], ag + (b0 + warp + 4 * i) * 64, ok);
        }
        {
            const int ch = 32 + warp;
            const uint8_t* bp = tb + (size_t)ch * MX_FB;
            mx_chunk_mma(c, __ldg(reinterpret_cast<const uint4*>(bp) + lane),
                         __ldg(reinterpret_cast<const uint32_t*>(bp + 512) + g), ag + ch * 64, ok);
        }
    } else {
        const int ra = t * 16 + g, rb = ra + 8;
        const uint8_t* qa = w2_q + (size_t)ra * (INTER / 2);
        const uint8_t* qb = w2_q + (size_t)rb * (INTER / 2);
        const uint8_t* sa = w2_s + (size_t)ra * (INTER / 32);
        const uint8_t* sb = w2_s + (size_t)rb * (INTER / 32);
        auto pack_word = [](uint8_t ba0, uint8_t bb0, uint8_t ba8, uint8_t bb8) -> uint32_t {
            return ((uint32_t)(bb8 & 15u)) | ((uint32_t)(ba8 & 15u) << 4) |
                   ((uint32_t)(bb0 & 15u) << 8) | ((uint32_t)(ba0 & 15u) << 12) |
                   ((uint32_t)(bb8 >> 4) << 16) | ((uint32_t)(ba8 >> 4) << 20) |
                   ((uint32_t)(bb0 >> 4) << 24) | ((uint32_t)(ba0 >> 4) << 28);
        };
        for (int ch = warp; ch < NCK; ch += 4) {
            const int kbase = ch * 64 + 2 * tq;
            uint32_t qw[4];
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const int k0 = kbase + s * 16;
                qw[s] = pack_word(__ldg(qa + (k0 >> 1)), __ldg(qb + (k0 >> 1)),
                                  __ldg(qa + ((k0 + 8) >> 1)), __ldg(qb + ((k0 + 8) >> 1)));
            }
            const uint32_t sw = (uint32_t)__ldg(sa + 2 * ch) | ((uint32_t)__ldg(sb + 2 * ch) << 8) |
                                ((uint32_t)__ldg(sa + 2 * ch + 1) << 16) | ((uint32_t)__ldg(sb + 2 * ch + 1) << 24);
            mx_chunk_mma(c, make_uint4(qw[0], qw[1], qw[2], qw[3]), sw, ag + ch * 64, ok);
        }
    }

    __shared__ float red[4][32][4];
#pragma unroll
    for (int q = 0; q < 4; q++) red[warp][lane][q] = c[q];
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const int r = 2 * tq + (q & 1);
        if (r >= mr) continue;
        const int row = t * 16 + g + (q >> 1) * 8;
        Y[(size_t)(m0 + r) * D + row] = (red[0][lane][q] + red[1][lane][q]) + (red[2][lane][q] + red[3][lane][q]);
    }
}

// Host launch wrappers for fragment relayout & decode / verify / draft MXFP4 MMA pass.
// Common Pitfall #28: when bg=true (async decode admissions / seed copies on low-priority cp/cpd),
// cap the grid to clamp(sm_count / 5, 8, 24) CTAs (~16 on RTX 3090, ~24 on 4090/5090/6000 Pro) so
// background relayout never saturates all SMs and preempts high-priority compute streams!
inline int mxfp4_bg_blocks() {
    static int bg_per_dev[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 8 && bg_per_dev[dev] > 0) return bg_per_dev[dev];
    int sms = 80;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    int b = sms / 5;
    if (b < 8) b = 8;
    if (b > 24) b = 24;
    if (dev >= 0 && dev < 8) bg_per_dev[dev] = b;
    return b;
}
inline void mxfp4_to_frag_launch(const uint8_t* src, uint8_t* dst, cudaStream_t st, bool bg = false) {
    const int grid = bg ? mxfp4_bg_blocks() : 2048;
    k_mxfp4_exp_to_frag<<<grid, 256, 0, st>>>(src, dst);
}
inline void mxfp4_from_frag_launch(const uint8_t* src, uint8_t* dst, cudaStream_t st, bool bg = false) {
    const int grid = bg ? mxfp4_bg_blocks() : 2048;
    k_mxfp4_exp_from_frag<<<grid, 256, 0, st>>>(src, dst);
}

inline int& mxfp4_persist_mult_ref() {
    static int mult = 4; // Perf-Tuner L2 tunable multiplier (default 4 CTAs/SM for __launch_bounds__(128, 4))
    return mult;
}
inline int mxfp4_persist_blocks() {
    static int sms_per_dev[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int di = (dev >= 0 && dev < 64) ? dev : 0;
    if (sms_per_dev[di] <= 0) {
        int sms = 80;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 80;
        sms_per_dev[di] = sms;
    }
    return sms_per_dev[di] * std::clamp(mxfp4_persist_mult_ref(), 2, 8);
}

inline void mxfp4_decode_w13(Mxfp4Plan* d_plan, const int* ids, const int* ls,
                             const float* xq, int R, const uint8_t* slots, size_t xbytes,
                             bf16* d_xb, float* d_gu, cudaStream_t st) {
    k_mxfp4_plan<<<1, 256, 0, st>>>(ids, ls, xq, R, d_plan, d_xb);
    const int grid = mxfp4_persist_blocks();
    k_mxfp4_w13_mma<<<grid, 128, 0, st>>>(d_plan, d_xb, slots, xbytes, R, d_gu);
}

inline void mxfp4_decode_w2(Mxfp4Plan* d_plan, const int* ids, const int* ls,
                            const float* hh, int R, const uint8_t* slots, size_t xbytes,
                            bf16* d_hb, float* d_yx, cudaStream_t st) {
    k_mxfp4_h2b_and_zero<<<dim3(8, R * TOPK), 256, 0, st>>>(hh, ids, ls, R, d_hb, d_yx, d_plan);
    const int grid = mxfp4_persist_blocks();
    k_mxfp4_w2_mma<<<grid, 128, 0, st>>>(d_plan, d_hb, slots, xbytes, R, d_yx);
}

inline void mxfp4_decode_glu_w2(Mxfp4Plan* d_plan, const float* d_gu, const float* rw,
                                const int* ids, const int* ls, int R,
                                const uint8_t* slots, size_t xbytes,
                                bf16* d_hb, float* d_yx, cudaStream_t st, bool zero_yx = true) {
    if (zero_yx) {
        k_mxfp4_glu_q_hb<true><<<dim3(D / 256, R * TOPK), 256, 0, st>>>(d_gu, rw, ids, ls, R, d_hb, d_yx, d_plan);
    } else {
        k_mxfp4_glu_q_hb<false><<<dim3(INTER / 256, R * TOPK), 256, 0, st>>>(d_gu, rw, ids, ls, R, d_hb, d_yx, d_plan);
    }
    const int grid = mxfp4_persist_blocks();
    k_mxfp4_w2_mma<<<grid, 128, 0, st>>>(d_plan, d_hb, slots, xbytes, R, d_yx);
}

}  // namespace dsv4
