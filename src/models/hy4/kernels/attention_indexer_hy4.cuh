// ---------------------------------------------------------------- [hy4-p3a] Hy4-flash FlashCompressedIndexer
// Gated 4-to-1 group key compression + 16-head ReLU MQA group scoring + top-511 group expansion + current group tail.
// Matches vLLM FlashCompressedIndexer (hy_v4_flash/nvidia/compressed_indexer.py + indexpool_ops.py + indexpool_prepare.py).
constexpr int XTAIL_RING = 16;                           // >= ICR + MAXR (power of two): safe across speculative rollback
constexpr float HY4_IDX_SCALE = 0.022097086912119606f;   // 16^-0.5 * 128^-0.5 = IH^-0.5 * IDIM^-0.5
static_assert((XTAIL_RING & (XTAIL_RING - 1)) == 0 && XTAIL_RING >= ICR + MAXR, "XTAIL_RING");
static_assert(IH == 16 && IDIM == 128 && ICR == 4 && IGTOPK == 512 && ITOPK == 2048, "Hy4 compressed_indexer geometry");

// Gather newly completed groups [g0, g0 + ng) of ICR=4 token keys each -> raw [ng * ICR][IDIM] fp32.
// Positions < s come from the retained tail ring x_tail; positions >= s come from ktok (rounded via bf16 to match
// FlashCompressedIndexer's keys.bfloat16() boundary). Block = 1 group, 128 threads = IDIM channels.
__global__ void __launch_bounds__(128) k_hy4_idx_gather(const float* __restrict__ ktok, const bf16* __restrict__ x_tail,
                                                        int s, int g0, float* __restrict__ raw) {
    const int gi = blockIdx.x, d = threadIdx.x;
    const int first = (g0 + gi) * ICR;
#pragma unroll
    for (int r = 0; r < ICR; r++) {
        const int pos = first + r;
        float v;
        if (pos < s)
            v = __bfloat162float(x_tail[(size_t)(pos & (XTAIL_RING - 1)) * IDIM + d]);
        else
            v = __bfloat162float(__float2bfloat16_rn(ktok[(size_t)(pos - s) * IDIM + d]));
        raw[((size_t)gi * ICR + r) * IDIM + d] = v;
    }
}

// Retain the last min(n, XTAIL_RING) token keys of [s, s + n) into x_tail[pos & (XTAIL_RING - 1)] as bf16.
// Runs AFTER k_hy4_idx_gather so pre-call carry tokens < s are read before overwrite.
__global__ void __launch_bounds__(128) k_hy4_idx_write_tail(const float* __restrict__ ktok, int s, int n,
                                                            bf16* __restrict__ x_tail) {
    const int nt = min(n, XTAIL_RING);
    const int idx = n - nt + blockIdx.x;
    const int pos = s + idx;
    const int d = threadIdx.x;
    x_tail[(size_t)(pos & (XTAIL_RING - 1)) * IDIM + d] = __float2bfloat16_rn(ktok[(size_t)idx * IDIM + d]);
}

constexpr int IDXSR_NT = 128;
constexpr int IPF_TK = 64, IPF_LD = IDIM + 8;   // smem key pitch 272 B: conflict-free ldmatrix rows
constexpr int XIK_I8_ROW_BYTES = 144;           // 128 B signed int8 + 4 B f32 scale + 12 B pad = 9 uint4s (0-conflict smem stride!)
constexpr int IPF_TK_I8 = 64;
__device__ __forceinline__ void mma16816_bf(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void ipf_mma16832_s8(int32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ipf_ldsm_x4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}

// Decode / small-batch (nb <= MAXR) Hy4 group scoring: score[i][g] = sum_{h=0..15} relu(q_{i,h} . k_g) * (w_{i,h} * HY4_IDX_SCALE),
// masked to -inf for g >= (pos0 + i) / ICR (strictly completed history groups; current group tail is always appended).
// Deterministic fixed butterfly reduction order (exact parity between n=1 decode and multi-row verify passes).
__global__ void __launch_bounds__(IDXSR_NT) k_hy4_idx_sr(const bf16* __restrict__ qb, const float* __restrict__ w, int nb,
                                                         const bf16* __restrict__ ik, int T, int pos0,
                                                         float* __restrict__ score, int lds) {
    __shared__ __align__(16) float qs[IH * IDIM];
    __shared__ float ws[IH];
    const int g = blockIdx.x * IDXSR_NT + threadIdx.x;
    float kf[IDIM];
    if (g < T) {
        const uint4* kp = (const uint4*)(ik + (size_t)g * IDIM);
#pragma unroll
        for (int v = 0; v < IDIM / 8; v++) {
            uint4 u = kp[v];
            const bf16* kb = (const bf16*)&u;
#pragma unroll
            for (int e = 0; e < 8; e++) kf[v * 8 + e] = __bfloat162float(kb[e]);
        }
    }
    for (int i = 0; i < nb; i++) {
        __syncthreads();
        for (int j = threadIdx.x; j < IH * IDIM; j += IDXSR_NT)
            qs[j] = __bfloat162float(qb[(size_t)i * IH * IDIM + j]);
        if (threadIdx.x < IH) ws[threadIdx.x] = w[(size_t)i * IH + threadIdx.x] * HY4_IDX_SCALE;
        __syncthreads();
        if (g >= T) continue;
        const int upper = (pos0 + i) / ICR;
        if (g >= upper) {
            score[(size_t)i * lds + g] = -INFINITY;
            continue;
        }
        float s = 0.f;
        for (int h = 0; h < IH; h++) {
            const float4* q4 = (const float4*)(qs + h * IDIM);
            float p[32];
#pragma unroll
            for (int L = 0; L < 32; L++) {
                const float4 q = q4[L];
                p[L] = q.x * kf[4 * L] + q.y * kf[4 * L + 1] + q.z * kf[4 * L + 2] + q.w * kf[4 * L + 3];
            }
#pragma unroll
            for (int L = 0; L < 16; L++) p[L] += p[L + 16];
#pragma unroll
            for (int L = 0; L < 8; L++) p[L] += p[L + 8];
#pragma unroll
            for (int L = 0; L < 4; L++) p[L] += p[L + 4];
            p[0] += p[2];
            p[1] += p[3];
            p[0] += p[1];
            s += fmaxf(p[0], 0.f) * ws[h];
        }
        score[(size_t)i * lds + g] = s;
    }
}

// Prefill Hy4 group scoring on sm_86 BF16 Tensor Cores (single m16 tile = all IH=16 heads, 8 rows/block, 64 keys/tile).
// 1 warp per query row loops over both 32-key halves -> 2x fewer ik HBM re-reads, zero extra smem/regs, bit-identical!
constexpr int HY4_IPF_R = 8;
__global__ void __launch_bounds__(256, 2) k_hy4_idx_pf(const bf16* __restrict__ qb, const float* __restrict__ w, int nb,
                                                       const bf16* __restrict__ ik, int T, int pos0,
                                                       float* __restrict__ score, int lds) {
    __shared__ __align__(16) bf16 ks[2][IPF_TK * IPF_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int rb = blockIdx.x * HY4_IPF_R, i = rb + warp;
    const int last = min(nb, rb + HY4_IPF_R) - 1;
    const int kend = min(T, (pos0 + last) / ICR);
    const int ntile = (kend + IPF_TK - 1) / IPF_TK;
    const int ns = (int)gridDim.y;
    const int sy = (int)blockIdx.y;
    const int tpb = (ntile + ns - 1) / ns;
    const int t_begin = sy * tpb;
    const int t_end = min(ntile, t_begin + tpb);
    uint32_t a[8][4];
    if (i < nb && t_begin < t_end) {
        const bf16* q = qb + (size_t)i * IH * IDIM;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const int d = 16 * k + 2 * t4;
            a[k][0] = *(const uint32_t*)(q + (size_t)g * IDIM + d);
            a[k][1] = *(const uint32_t*)(q + (size_t)(g + 8) * IDIM + d);
            a[k][2] = *(const uint32_t*)(q + (size_t)g * IDIM + d + 8);
            a[k][3] = *(const uint32_t*)(q + (size_t)(g + 8) * IDIM + d + 8);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 8; k++) a[k][0] = a[k][1] = a[k][2] = a[k][3] = 0u;
    }
    float wv0 = 0.f, wv1 = 0.f;
    if (i < nb && t_begin < t_end) {
        wv0 = w[(size_t)i * IH + g] * HY4_IDX_SCALE;
        wv1 = w[(size_t)i * IH + g + 8] * HY4_IDX_SCALE;
    }
    const int upper = i < nb ? (pos0 + i) / ICR : 0;
    auto load = [&](int tile, int buf) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int ch = tid + 256 * u, kr = ch >> 4, c16 = ch & 15, key = tile * IPF_TK + kr;
            bf16* dst = &ks[buf][kr * IPF_LD + c16 * 8];
            if (key < T) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)),
                             "l"(ik + (size_t)key * IDIM + c16 * 8));
            } else {
                *(uint4*)dst = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    if (t_begin < t_end) load(t_begin, 0);
    for (int tile = t_begin; tile < t_end; tile++) {
        const int buf = (tile - t_begin) & 1;
        if (tile + 1 < t_end) {
            load(tile + 1, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const bf16* kb = &ks[buf][0];
#pragma unroll
        for (int kh = 0; kh < 2; kh++) {
            float acc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int k2 = 0; k2 < 4; k2++) {
                    uint32_t b[4];
                    ipf_ldsm_x4(b, kb + (32 * kh + 8 * nt + (lane & 7)) * IPF_LD + 32 * k2 + 8 * (lane >> 3));
                    mma16816_bf(acc[nt], a[2 * k2], b);
                    mma16816_bf(acc[nt], a[2 * k2 + 1], b + 2);
                }
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float p = fmaxf(acc[nt][e], 0.f) * wv0 + fmaxf(acc[nt][2 + e], 0.f) * wv1;
                    p += __shfl_xor_sync(0xffffffffu, p, 4);
                    p += __shfl_xor_sync(0xffffffffu, p, 8);
                    p += __shfl_xor_sync(0xffffffffu, p, 16);
                    const int j = tile * IPF_TK + 32 * kh + 8 * nt + 2 * t4 + e;
                    if (g == 0 && i < nb && j < T) score[(size_t)i * lds + j] = j < upper ? p : -INFINITY;
                }
        }
        __syncthreads();
    }
    if (sy == ns - 1) {
        for (int rr = 0; rr < HY4_IPF_R && rb + rr < nb; rr++)
            for (int j = ntile * IPF_TK + tid; j < T; j += 256) score[(size_t)(rb + rr) * lds + j] = -INFINITY;
    }
}

// Scalar/fallback Hy4 INT8 group scoring (when HY4_IDX_TC_DEC=0 and HY4_XIK_FMT=i8).
__global__ void __launch_bounds__(IDXSR_NT) k_hy4_idx_sr_i8(const bf16* __restrict__ qb, const float* __restrict__ w, int nb,
                                                            const uint8_t* __restrict__ ik_i8, int T, int pos0,
                                                            float* __restrict__ score, int lds) {
    __shared__ __align__(16) float qs[IH * IDIM];
    __shared__ float ws[IH];
    const int g = blockIdx.x * IDXSR_NT + threadIdx.x;
    float kf[IDIM];
    if (g < T) {
        const uint8_t* kp = ik_i8 + (size_t)g * XIK_I8_ROW_BYTES;
        const float* ksc = reinterpret_cast<const float*>(kp + IDIM);
        const int8_t* kq = reinterpret_cast<const int8_t*>(kp);
#pragma unroll
        for (int grp = 0; grp < 4; grp++) {
            const float sc = ksc[grp];
#pragma unroll
            for (int e = 0; e < 32; e++) kf[grp * 32 + e] = (float)kq[grp * 32 + e] * sc;
        }
    }
    for (int i = 0; i < nb; i++) {
        __syncthreads();
        for (int j = threadIdx.x; j < IH * IDIM; j += IDXSR_NT)
            qs[j] = __bfloat162float(qb[(size_t)i * IH * IDIM + j]);
        if (threadIdx.x < IH) ws[threadIdx.x] = w[(size_t)i * IH + threadIdx.x] * HY4_IDX_SCALE;
        __syncthreads();
        if (g >= T) continue;
        const int upper = (pos0 + i) / ICR;
        if (g >= upper) {
            score[(size_t)i * lds + g] = -INFINITY;
            continue;
        }
        float s = 0.f;
        for (int h = 0; h < IH; h++) {
            const float4* q4 = (const float4*)(qs + h * IDIM);
            float p[32];
#pragma unroll
            for (int L = 0; L < 32; L++) {
                const float4 q = q4[L];
                p[L] = q.x * kf[4 * L] + q.y * kf[4 * L + 1] + q.z * kf[4 * L + 2] + q.w * kf[4 * L + 3];
            }
#pragma unroll
            for (int L = 0; L < 16; L++) p[L] += p[L + 16];
#pragma unroll
            for (int L = 0; L < 8; L++) p[L] += p[L + 8];
#pragma unroll
            for (int L = 0; L < 4; L++) p[L] += p[L + 4];
            p[0] += p[2];
            p[1] += p[3];
            p[0] += p[1];
            s += fmaxf(p[0], 0.f) * ws[h];
        }
        score[(size_t)i * lds + g] = s;
    }
}

// Native sm_86 IMMA (mma.sync.m16n8k32.s32.s8.s8.s32) Hy4 group scoring for per-32-dim symmetric INT8 x_ik (144 B/row):
//   - 2x Tensor Core throughput + 1.78x less HBM/VRAM/RAM traffic than BF16 x_ik
//   - Per-32-dim (4-group) symmetric INT8 scales on both Q and K (separates nope[0..63] and rope[64..127]!)
//   - 144 B/row (9 x uint4) = 0-bank-conflict ldmatrix.x4 smem stride AND carries all 4 f32 key scales in bytes [128..143]
//   - 18 KB smem (2 x 64 x 144 B) -> fits 2+ blocks/SM with default 48 KB smem!
__global__ void __launch_bounds__(256, 2) k_hy4_idx_pf_i8(const bf16* __restrict__ qb, const float* __restrict__ w, int nb,
                                                          const uint8_t* __restrict__ ik_i8, int T, int pos0,
                                                          float* __restrict__ score, int lds) {
    __shared__ __align__(16) uint8_t ks[2][IPF_TK_I8 * XIK_I8_ROW_BYTES];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int rb = blockIdx.x * HY4_IPF_R, i = rb + warp;
    const int last = min(nb, rb + HY4_IPF_R) - 1;
    const int kend = min(T, (pos0 + last) / ICR);
    const int ntile = (kend + IPF_TK_I8 - 1) / IPF_TK_I8;
    const int ns = (int)gridDim.y;
    const int sy = (int)blockIdx.y;
    const int tpb = (ntile + ns - 1) / ns;
    const int t_begin = sy * tpb;
    const int t_end = min(ntile, t_begin + tpb);

    uint32_t a[4][4];
    float qsc0[4] = {}, qsc1[4] = {};
    float wv0 = 0.f, wv1 = 0.f;
    if (i < nb && t_begin < t_end) {
        const bf16* qh0 = qb + ((size_t)i * IH + g) * IDIM;
        const bf16* qh1 = qb + ((size_t)i * IH + (g + 8)) * IDIM;
        wv0 = w[(size_t)i * IH + g] * HY4_IDX_SCALE;
        wv1 = w[(size_t)i * IH + g + 8] * HY4_IDX_SCALE;
        auto pack4 = [](float v0, float v1, float v2, float v3, float inv) -> uint32_t {
            const int i0 = max(-127, min(127, __float2int_rn(v0 * inv)));
            const int i1 = max(-127, min(127, __float2int_rn(v1 * inv)));
            const int i2 = max(-127, min(127, __float2int_rn(v2 * inv)));
            const int i3 = max(-127, min(127, __float2int_rn(v3 * inv)));
            return ((uint32_t)(i0 & 0xFF)) | ((uint32_t)(i1 & 0xFF) << 8) |
                   ((uint32_t)(i2 & 0xFF) << 16) | ((uint32_t)(i3 & 0xFF) << 24);
        };
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int d0 = 32 * k + 4 * t4;
            const int d1 = d0 + 16;
            const uint2 u0a = *reinterpret_cast<const uint2*>(qh0 + d0);
            const uint2 u0b = *reinterpret_cast<const uint2*>(qh0 + d1);
            const uint2 u1a = *reinterpret_cast<const uint2*>(qh1 + d0);
            const uint2 u1b = *reinterpret_cast<const uint2*>(qh1 + d1);
            const bf16* p0a = reinterpret_cast<const bf16*>(&u0a);
            const bf16* p0b = reinterpret_cast<const bf16*>(&u0b);
            const bf16* p1a = reinterpret_cast<const bf16*>(&u1a);
            const bf16* p1b = reinterpret_cast<const bf16*>(&u1b);
            float q0[8], q1[8];
            float mx0 = 0.f, mx1 = 0.f;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                q0[e]     = __bfloat162float(p0a[e]);
                q0[4 + e] = __bfloat162float(p0b[e]);
                q1[e]     = __bfloat162float(p1a[e]);
                q1[4 + e] = __bfloat162float(p1b[e]);
                mx0 = fmaxf(mx0, fmaxf(fabsf(q0[e]), fabsf(q0[4 + e])));
                mx1 = fmaxf(mx1, fmaxf(fabsf(q1[e]), fabsf(q1[4 + e])));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            qsc0[k] = mx0 > 0.f ? (mx0 / 127.f) : 0.f;
            qsc1[k] = mx1 > 0.f ? (mx1 / 127.f) : 0.f;
            const float inv0 = mx0 > 0.f ? (127.f / mx0) : 0.f;
            const float inv1 = mx1 > 0.f ? (127.f / mx1) : 0.f;
            a[k][0] = pack4(q0[0], q0[1], q0[2], q0[3], inv0);
            a[k][1] = pack4(q1[0], q1[1], q1[2], q1[3], inv1);
            a[k][2] = pack4(q0[4], q0[5], q0[6], q0[7], inv0);
            a[k][3] = pack4(q1[4], q1[5], q1[6], q1[7], inv1);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; k++) a[k][0] = a[k][1] = a[k][2] = a[k][3] = 0u;
    }

    const int upper = i < nb ? (pos0 + i) / ICR : 0;
    constexpr int U4_PER_ROW = XIK_I8_ROW_BYTES / 16;  // 9
    constexpr int U4_PER_TILE = IPF_TK_I8 * U4_PER_ROW; // 576
    auto load = [&](int tile, int buf) {
#pragma unroll
        for (int u = 0; u < 3; u++) {
            const int ch = tid + 256 * u;
            if (ch < U4_PER_TILE) {
                const int kr = ch / U4_PER_ROW;
                const int c9 = ch - kr * U4_PER_ROW;
                const int key = tile * IPF_TK_I8 + kr;
                uint4* dst = reinterpret_cast<uint4*>(ks[buf] + kr * XIK_I8_ROW_BYTES) + c9;
                if (key < T) {
                    const uint4* src = reinterpret_cast<const uint4*>(ik_i8 + (size_t)key * XIK_I8_ROW_BYTES) + c9;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                                 ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
                } else {
                    *dst = make_uint4(0, 0, 0, 0);
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    if (t_begin < t_end) load(t_begin, 0);
    for (int tile = t_begin; tile < t_end; tile++) {
        const int buf = (tile - t_begin) & 1;
        if (tile + 1 < t_end) {
            load(tile + 1, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const uint8_t* kb = &ks[buf][0];
#pragma unroll
        for (int kh = 0; kh < 2; kh++) {
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int k_base = 32 * kh + 8 * nt + 2 * t4;
                const float4 ks0 = *reinterpret_cast<const float4*>(kb + (k_base + 0) * XIK_I8_ROW_BYTES + IDIM);
                const float4 ks1 = *reinterpret_cast<const float4*>(kb + (k_base + 1) * XIK_I8_ROW_BYTES + IDIM);
                const float ksc_e0[4] = {ks0.x, ks0.y, ks0.z, ks0.w};
                const float ksc_e1[4] = {ks1.x, ks1.y, ks1.z, ks1.w};
                float acc_f[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int k2 = 0; k2 < 2; k2++) {
                    uint32_t b[4];
                    ipf_ldsm_x4(b, kb + (32 * kh + 8 * nt + (lane & 7)) * XIK_I8_ROW_BYTES + 64 * k2 + 16 * (lane >> 3));
                    int32_t t0[4] = {0, 0, 0, 0};
                    ipf_mma16832_s8(t0, a[2 * k2], b[0], b[1]);
                    const int ka = 2 * k2;
                    acc_f[0] += (float)t0[0] * (qsc0[ka] * ksc_e0[ka]);
                    acc_f[1] += (float)t0[1] * (qsc0[ka] * ksc_e1[ka]);
                    acc_f[2] += (float)t0[2] * (qsc1[ka] * ksc_e0[ka]);
                    acc_f[3] += (float)t0[3] * (qsc1[ka] * ksc_e1[ka]);
                    int32_t t1[4] = {0, 0, 0, 0};
                    ipf_mma16832_s8(t1, a[2 * k2 + 1], b[2], b[3]);
                    const int kb_i = 2 * k2 + 1;
                    acc_f[0] += (float)t1[0] * (qsc0[kb_i] * ksc_e0[kb_i]);
                    acc_f[1] += (float)t1[1] * (qsc0[kb_i] * ksc_e1[kb_i]);
                    acc_f[2] += (float)t1[2] * (qsc1[kb_i] * ksc_e0[kb_i]);
                    acc_f[3] += (float)t1[3] * (qsc1[kb_i] * ksc_e1[kb_i]);
                }
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float p = fmaxf(acc_f[e], 0.f) * wv0 + fmaxf(acc_f[2 + e], 0.f) * wv1;
                    p += __shfl_xor_sync(0xffffffffu, p, 4);
                    p += __shfl_xor_sync(0xffffffffu, p, 8);
                    p += __shfl_xor_sync(0xffffffffu, p, 16);
                    const int j = tile * IPF_TK_I8 + k_base + e;
                    if (g == 0 && i < nb && j < T) {
                        score[(size_t)i * lds + j] = j < upper ? p : -INFINITY;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (sy == ns - 1) {
        for (int rr = 0; rr < HY4_IPF_R && rb + rr < nb; rr++)
            for (int j = ntile * IPF_TK_I8 + tid; j < T; j += 256) score[(size_t)(rb + rr) * lds + j] = -INFINITY;
    }
}

// Expand top-(IGTOPK - 1) = 511 group IDs into 2044 token positions + current group causal tail (1..4 tokens)
// -> sel[i][0..ITOPK-1] (-1 padded). For p < ITOPK, selects all [0..p] verbatim.
__global__ void __launch_bounds__(256) k_hy4_idx_expand(const int* __restrict__ grp_ids, int pos0, int* __restrict__ sel) {
    const int i = blockIdx.x;
    const int p = pos0 + i;
    const int upper = p / ICR;
    int* dst = sel + (size_t)i * ITOPK;
    if (p < ITOPK) {
        for (int j = threadIdx.x; j < ITOPK; j += blockDim.x) dst[j] = j <= p ? j : -1;
        return;
    }
    const int* gi = grp_ids + (size_t)i * IGTOPK;
    constexpr int NHIST = (IGTOPK - 1) * ICR;   // 511 * 4 = 2044
    for (int j = threadIdx.x; j < ITOPK; j += blockDim.x) {
        if (j < NHIST) {
            const int g = gi[j / ICR];
            dst[j] = (g >= 0 && g < upper) ? g * ICR + (j % ICR) : -1;
        } else {
            const int tok = upper * ICR + (j - NHIST);
            dst[j] = tok <= p ? tok : -1;
        }
    }
}

