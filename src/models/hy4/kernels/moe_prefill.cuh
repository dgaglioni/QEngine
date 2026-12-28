// ---------------------------------------------------------------- [hy4-v2] Fused Grouped Prefill W8A16 MoE Kernels
// Replaces the 512-expert serial loop (3,072 launches/layer) with 2 grouped Tensor Core launches/layer.
// Pure W8A16 (16-bit activations, FP32 accumulate, exact clamped SwiGLU + routing weight).
constexpr int PF_TILE_NT = 4;
constexpr int PF_TILE_ROWS = 8 * PF_TILE_NT;  // 32 rows per W8A16 grouped prefill job
constexpr int PF_I8_TB = 64;                  // 64 rows per W8A8 IMMA grouped prefill job (2x fewer slab reloads)

struct PfMoeJob {
    const char* slab;  // resolved VRAM (dpool or pfs_ring) or mapped host slab pointer
    int off;           // start index in c.rows / c.rwt / pf_act
    int cnt;           // rows in [1..PF_TILE_ROWS] or [1..PF_I8_TB]
};

// ---------------------------------------------------------------- [hy4-opt] Grouped W8A8 IMMA Prefill MoE Kernels
// Directly consumes q8_layout.h packed signed-int8 expert slabs with native sm_86 mma.sync.m16n8k32.s32.s8.s8.s32
// (zero weight dequant, 3-stage cp.async shared-memory activation tiling, 128 output rows x 64 tokens per block).
// k_hy4_pf_gu_i8_tp fuses clamped SwiGLU * rwt + G=64 dynamic INT8 activation quantization directly in smem epilogue!
constexpr float HY4_I8_MAGIC = 12582912.f;          // 1.5 * 2^23
constexpr uint32_t HY4_I8_MAGIC_BITS = 0x4B400000u;

__device__ __forceinline__ void hy4_cp_async16(void* smem, const void* gmem, bool pred) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    const int nb = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(nb));
}
__device__ __forceinline__ void hy4_ldmatrix_x4(uint32_t r[4], const void* smem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void hy4_mma_s8(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void hy4_mma_s8_init(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(HY4_I8_MAGIC_BITS));
}
__device__ __forceinline__ int hy4_swz8(int row, int ch) { return row * 8 + (ch ^ (row & 7)); }

// Quantize FP32 Yq8 [n][ELAT] directly to G=64 per-group signed INT8 (q8_layout.h MMA permutation) + {sx, -M*sx} scales.
// Grid: n blocks, Block: 96 threads (ELAT/16 = 96 = 3 full warps, 4 lanes per 64-element group).
__global__ void __launch_bounds__(96) k_hy4_pf_xl_to_i8(
    const float* __restrict__ y_f32, int ldy, int8_t* __restrict__ xq, float* __restrict__ xsc) {
    constexpr int K = ELAT;
    constexpr int GROUPS = K >> 7;
    const int tok = blockIdx.x;
    const int j = threadIdx.x;  // 0..95 (16 elements each)
    const float4* src4 = reinterpret_cast<const float4*>(y_f32 + (size_t)tok * ldy + j * 16);
    float v[16];
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float4 f = src4[i];
        v[4 * i + 0] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 1.f;
    const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
    if ((j & 3) == 0) {
        const int gi = j >> 3;
        const int sub = (j >> 2) & 1;
        *reinterpret_cast<float2*>(xsc + (((size_t)tok * GROUPS + gi) * 2 + sub) * 2) =
            make_float2(sc, -HY4_I8_MAGIC * sc);
    }
    uint32_t o[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const int q0 = __float2int_rn(v[2 * u] * inv),     q1 = __float2int_rn(v[2 * u + 8] * inv);
        const int q2 = __float2int_rn(v[2 * u + 1] * inv), q3 = __float2int_rn(v[2 * u + 9] * inv);
        o[u] = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) |
               ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
    }
    *reinterpret_cast<uint4*>(xq + (size_t)tok * K + j * 16) = make_uint4(o[0], o[1], o[2], o[3]);
}

// Grouped W8A8 IMMA Gate+Up + fused clamped SwiGLU * rwt + inline G=64 INT8 epilogue quantization.
// Grid: dim3(inter_r / 64, n_jobs), Block: 256 (8 warps x 16 rows = 128 weight rows = 64 intermediate channels!).
__global__ void __launch_bounds__(256, 2) k_hy4_pf_gu_i8_tp(
    const PfMoeJob* __restrict__ jobs, int n_jobs,
    const int* __restrict__ rows, const float* __restrict__ rwt,
    int inter_r, size_t gu_s_off,
    const int8_t* __restrict__ xl_q, const float* __restrict__ xl_sc,
    int8_t* __restrict__ pf_act_q, float* __restrict__ pf_act_sc) {
    constexpr int K = ELAT;
    constexpr int GROUPS = K >> 7;  // 12
    constexpr int TB = PF_I8_TB;    // 64
    constexpr int STAGES = 3;

    const int jid = blockIdx.y;
    if (jid >= n_jobs) return;
    const PfMoeJob jb = jobs[jid];
    const int cnt = jb.cnt;
    const int off = jb.off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;

    __shared__ __align__(128) uint4 xs[STAGES][TB * 8];
    __shared__ __align__(16) float ss[STAGES][TB * 4];
    __shared__ int s_tok[TB];
    __shared__ float s_wt[TB];

    if (tid < TB) {
        s_tok[tid] = (tid < cnt) ? rows[off + tid] : rows[off];
        s_wt[tid] = (tid < cnt) ? rwt[off + tid] : 0.f;
    }
    __syncthreads();

    const int rt = blockIdx.x * 8 + warp;  // 8 warps cover 8 x 16 = 128 weight rows (64 gate + 64 up)
    const uint4* wp = reinterpret_cast<const uint4*>(jb.slab) + (size_t)rt * (K >> 5) * 32 + lane;
    const bf16* ws = reinterpret_cast<const bf16*>(jb.slab + gu_s_off) + (size_t)rt * GROUPS * 16;

    auto load_x = [&](int stage, int gi) {
        uint4* xb = xs[stage];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256;
            const int r = idx >> 3, ch = idx & 7;
            const int tok = s_tok[r];
            hy4_cp_async16(&xb[hy4_swz8(r, ch)], xl_q + (size_t)tok * K + gi * 128 + ch * 16, r < cnt);
        }
        if (tid < TB) {
            const int tok = s_tok[tid];
            hy4_cp_async16(&ss[stage][tid * 4], xl_sc + ((size_t)tok * GROUPS + gi) * 4, tid < cnt);
        }
    };

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < GROUPS) load_x(s, s);
        asm volatile("cp.async.commit_group;");
    }

    for (int gi = 0; gi < GROUPS; gi++) {
        uint32_t aw[4][4];
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const uint4 wv = __ldg(wp + (size_t)(gi * 4 + s) * 32);
            aw[s][0] = wv.x; aw[s][1] = wv.y; aw[s][2] = wv.z; aw[s][3] = wv.w;
        }
        const float sw0 = __bfloat162float(ws[gi * 16 + g]);
        const float sw1 = __bfloat162float(ws[gi * 16 + g + 8]);

        asm volatile("cp.async.wait_group %0;" ::"n"(STAGES - 2));
        __syncthreads();
        if (gi + STAGES - 1 < GROUPS) load_x((gi + STAGES - 1) % STAGES, gi + STAGES - 1);
        asm volatile("cp.async.commit_group;");

        const uint4* xb = xs[gi % STAGES];
        const float* sb = ss[gi % STAGES];
#pragma unroll
        for (int jp = 0; jp < 4; jp++) {
            float tmp[2][4];
            uint32_t cc[2][4];
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const int mi = lane >> 3;
                const int r = (jp * 2 + (mi >> 1)) * 8 + (lane & 7);
                const int chn = s * 2 + (mi & 1);
                uint32_t b[4];
                hy4_ldmatrix_x4(b, &xb[hy4_swz8(r, chn)]);
                if ((s & 1) == 0) {
                    hy4_mma_s8_init(cc[0], aw[s], b[0], b[1]);
                    hy4_mma_s8_init(cc[1], aw[s], b[2], b[3]);
                } else {
                    hy4_mma_s8(cc[0], aw[s], b[0], b[1]);
                    hy4_mma_s8(cc[1], aw[s], b[2], b[3]);
                    const int sub = s >> 1;
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = (jp * 2 + h) * 8 + 2 * t;
                        const float2 pa = *reinterpret_cast<const float2*>(sb + (tk * 2 + sub) * 2);
                        const float2 pb = *reinterpret_cast<const float2*>(sb + ((tk + 1) * 2 + sub) * 2);
#pragma unroll
                        for (int e = 0; e < 4; e++) {
                            const float f = __int_as_float(cc[h][e]);
                            const float sx = (e & 1) ? pb.x : pa.x;
                            const float nm = (e & 1) ? pb.y : pa.y;
                            if (sub == 0) tmp[h][e] = fmaf(f, sx, nm);
                            else tmp[h][e] += fmaf(f, sx, nm);
                        }
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                float* a = acc[jp * 2 + h];
                a[0] = fmaf(tmp[h][0], sw0, a[0]);
                a[1] = fmaf(tmp[h][1], sw0, a[1]);
                a[2] = fmaf(tmp[h][2], sw1, a[2]);
                a[3] = fmaf(tmp[h][3], sw1, a[3]);
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    // Reuse xs (24 KB) as s_glu[64][65] (16.6 KB, padded for 0 bank conflicts), then quantize G=64 in-place!
    float* s_glu = reinterpret_cast<float*>(xs);
    constexpr int GLU_LD = 65;
    const int ch_out = warp * 8 + g;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int tk0 = j * 8 + 2 * t;
        const int tk1 = tk0 + 1;
        if (tk0 < cnt) {
            const float gv = fminf(acc[j][0], CLAMP);
            const float uv = fminf(fmaxf(acc[j][2], -CLAMP), CLAMP);
            s_glu[tk0 * GLU_LD + ch_out] = s_wt[tk0] * (siluf_(gv) * uv);
        }
        if (tk1 < cnt) {
            const float gv = fminf(acc[j][1], CLAMP);
            const float uv = fminf(fmaxf(acc[j][3], -CLAMP), CLAMP);
            s_glu[tk1 * GLU_LD + ch_out] = s_wt[tk1] * (siluf_(gv) * uv);
        }
    }
    __syncthreads();

    // 256 threads = 64 tokens x 4 lanes/token -> each 4-lane quad owns 1 complete G=64 group!
    const int tk = tid >> 2;
    const int u4 = tid & 3;
    float v[16];
    float mx = 0.f;
    if (tk < cnt) {
        const float* rowp = s_glu + tk * GLU_LD + u4 * 16;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            v[i] = rowp[i];
            mx = fmaxf(mx, fabsf(v[i]));
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (tk < cnt) {
        const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 1.f;
        const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
        uint32_t o[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int q0 = __float2int_rn(v[2 * u] * inv),     q1 = __float2int_rn(v[2 * u + 8] * inv);
            const int q2 = __float2int_rn(v[2 * u + 1] * inv), q3 = __float2int_rn(v[2 * u + 9] * inv);
            o[u] = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) |
                   ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
        }
        const size_t dst_row = (size_t)(off + tk);
        *reinterpret_cast<uint4*>(pf_act_q + dst_row * inter_r + blockIdx.x * 64 + u4 * 16) =
            make_uint4(o[0], o[1], o[2], o[3]);
        if (u4 == 0) {
            const int d_groups = inter_r >> 7;
            const int d_gi = blockIdx.x >> 1;
            const int d_sub = blockIdx.x & 1;
            *reinterpret_cast<float2*>(pf_act_sc + ((dst_row * d_groups + d_gi) * 2 + d_sub) * 2) =
                make_float2(sc, -HY4_I8_MAGIC * sc);
        }
    }
}

// Grouped W8A8 IMMA Down projection + scatter-add to FP32 aol.
// Grid: dim3(ELAT / 128, n_jobs), Block: 256 (8 warps x 16 rows = 128 output dims/block -> 8x less pf_act reads!).
template <int NG_R>
__global__ void __launch_bounds__(256, 2) k_hy4_pf_dn_i8_tp(
    const PfMoeJob* __restrict__ jobs, int n_jobs,
    const int* __restrict__ rows, int ng_rt, size_t dn_q_off, size_t dn_s_off,
    const int8_t* __restrict__ pf_act_q, const float* __restrict__ pf_act_sc, float* __restrict__ aol) {
    constexpr int TB = PF_I8_TB;
    constexpr int STAGES = 3;

    const int jid = blockIdx.y;
    if (jid >= n_jobs) return;
    const PfMoeJob jb = jobs[jid];
    const int cnt = jb.cnt;
    const int off = jb.off;
    const int ng = NG_R > 0 ? NG_R : ng_rt;
    const int K = ng * 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;

    __shared__ __align__(128) uint4 xs[STAGES][TB * 8];
    __shared__ __align__(16) float ss[STAGES][TB * 4];
    __shared__ int s_tok[TB];

    if (tid < TB) s_tok[tid] = (tid < cnt) ? rows[off + tid] : 0;
    __syncthreads();

    const int rt = blockIdx.x * 8 + warp;
    const uint4* wp = reinterpret_cast<const uint4*>(jb.slab + dn_q_off) + (size_t)rt * (K >> 5) * 32 + lane;
    const bf16* ws = reinterpret_cast<const bf16*>(jb.slab + dn_s_off) + (size_t)rt * ng * 16;

    auto load_x = [&](int stage, int gi) {
        uint4* xb = xs[stage];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256;
            const int r = idx >> 3, ch = idx & 7;
            const int row_i = off + (r < cnt ? r : 0);
            hy4_cp_async16(&xb[hy4_swz8(r, ch)], pf_act_q + (size_t)row_i * K + gi * 128 + ch * 16, r < cnt);
        }
        if (tid < TB) {
            const int row_i = off + (tid < cnt ? tid : 0);
            hy4_cp_async16(&ss[stage][tid * 4], pf_act_sc + ((size_t)row_i * ng + gi) * 4, tid < cnt);
        }
    };

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < ng) load_x(s, s);
        asm volatile("cp.async.commit_group;");
    }

    for (int gi = 0; gi < ng; gi++) {
        uint32_t aw[4][4];
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const uint4 wv = __ldg(wp + (size_t)(gi * 4 + s) * 32);
            aw[s][0] = wv.x; aw[s][1] = wv.y; aw[s][2] = wv.z; aw[s][3] = wv.w;
        }
        const float sw0 = __bfloat162float(ws[gi * 16 + g]);
        const float sw1 = __bfloat162float(ws[gi * 16 + g + 8]);

        asm volatile("cp.async.wait_group %0;" ::"n"(STAGES - 2));
        __syncthreads();
        if (gi + STAGES - 1 < ng) load_x((gi + STAGES - 1) % STAGES, gi + STAGES - 1);
        asm volatile("cp.async.commit_group;");

        const uint4* xb = xs[gi % STAGES];
        const float* sb = ss[gi % STAGES];
#pragma unroll
        for (int jp = 0; jp < 4; jp++) {
            float tmp[2][4];
            uint32_t cc[2][4];
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const int mi = lane >> 3;
                const int r = (jp * 2 + (mi >> 1)) * 8 + (lane & 7);
                const int chn = s * 2 + (mi & 1);
                uint32_t b[4];
                hy4_ldmatrix_x4(b, &xb[hy4_swz8(r, chn)]);
                if ((s & 1) == 0) {
                    hy4_mma_s8_init(cc[0], aw[s], b[0], b[1]);
                    hy4_mma_s8_init(cc[1], aw[s], b[2], b[3]);
                } else {
                    hy4_mma_s8(cc[0], aw[s], b[0], b[1]);
                    hy4_mma_s8(cc[1], aw[s], b[2], b[3]);
                    const int sub = s >> 1;
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = (jp * 2 + h) * 8 + 2 * t;
                        const float2 pa = *reinterpret_cast<const float2*>(sb + (tk * 2 + sub) * 2);
                        const float2 pb = *reinterpret_cast<const float2*>(sb + ((tk + 1) * 2 + sub) * 2);
#pragma unroll
                        for (int e = 0; e < 4; e++) {
                            const float f = __int_as_float(cc[h][e]);
                            const float sx = (e & 1) ? pb.x : pa.x;
                            const float nm = (e & 1) ? pb.y : pa.y;
                            if (sub == 0) tmp[h][e] = fmaf(f, sx, nm);
                            else tmp[h][e] += fmaf(f, sx, nm);
                        }
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                float* a = acc[jp * 2 + h];
                a[0] = fmaf(tmp[h][0], sw0, a[0]);
                a[1] = fmaf(tmp[h][1], sw0, a[1]);
                a[2] = fmaf(tmp[h][2], sw1, a[2]);
                a[3] = fmaf(tmp[h][3], sw1, a[3]);
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");

    const int d0 = rt * 16 + g;
    const int d1 = d0 + 8;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int tk0 = j * 8 + 2 * t;
        const int tk1 = tk0 + 1;
        if (tk0 < cnt) {
            const int tok = s_tok[tk0];
            atomicAdd(&aol[(size_t)tok * ELAT + d0], acc[j][0]);
            atomicAdd(&aol[(size_t)tok * ELAT + d1], acc[j][2]);
        }
        if (tk1 < cnt) {
            const int tok = s_tok[tk1];
            atomicAdd(&aol[(size_t)tok * ELAT + d0], acc[j][1]);
            atomicAdd(&aol[(size_t)tok * ELAT + d1], acc[j][3]);
        }
    }
}

inline void launch_hy4_pf_dn_i8_tp(
    int ng, int n_jobs, const PfMoeJob* jobs, const int* rows,
    size_t dn_q_off, size_t dn_s_off, const int8_t* pf_act_q, const float* pf_act_sc,
    float* aol, cudaStream_t st) {
    if (n_jobs <= 0) return;
    const dim3 grid(ELAT / 128, n_jobs);
    switch (ng) {
        case 1:  k_hy4_pf_dn_i8_tp<1><<<grid, 256, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act_q, pf_act_sc, aol); break;
        case 2:  k_hy4_pf_dn_i8_tp<2><<<grid, 256, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act_q, pf_act_sc, aol); break;
        case 3:  k_hy4_pf_dn_i8_tp<3><<<grid, 256, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act_q, pf_act_sc, aol); break;
        case 4:  k_hy4_pf_dn_i8_tp<4><<<grid, 256, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act_q, pf_act_sc, aol); break;
        case 6:  k_hy4_pf_dn_i8_tp<6><<<grid, 256, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act_q, pf_act_sc, aol); break;
        case 12: k_hy4_pf_dn_i8_tp<12><<<grid, 256, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act_q, pf_act_sc, aol); break;
        default: k_hy4_pf_dn_i8_tp<0><<<grid, 256, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act_q, pf_act_sc, aol); break;
    }
}

// Grid: dim3(inter_r / 8, n_jobs), Block: 128 (4 warps).
__global__ void __launch_bounds__(128, 4) k_hy4_pf_gu_q8_tp(
    const PfMoeJob* __restrict__ jobs, int n_jobs,
    const int* __restrict__ rows, const float* __restrict__ rwt,
    int inter_r, size_t gu_s_off,
    const bf16* __restrict__ xl, bf16* __restrict__ pf_act) {
    constexpr int K = ELAT;
    constexpr int GROUPS = K >> 7;
    constexpr int NWARPS = 4;
    constexpr int GW = GROUPS / NWARPS;

    const int jid = blockIdx.y;
    if (jid >= n_jobs) return;
    const PfMoeJob jb = jobs[jid];
    const int cnt = jb.cnt;
    const int off = jb.off;
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    __shared__ int s_tok[PF_TILE_ROWS];
    __shared__ float s_wt[PF_TILE_ROWS];
    if (threadIdx.x < PF_TILE_ROWS) {
        const int i = threadIdx.x;
        s_tok[i] = (i < cnt) ? rows[off + i] : 0;
        s_wt[i] = (i < cnt) ? rwt[off + i] : 0.f;
    }
    __syncthreads();

    const uint4* qp = reinterpret_cast<const uint4*>(jb.slab) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(jb.slab + gu_s_off) + (size_t)r * GROUPS * 16;
    const int gb = warp * GW;

    const bf16* xr[PF_TILE_NT];
    bool ok[PF_TILE_NT];
#pragma unroll
    for (int j = 0; j < PF_TILE_NT; j++) {
        const int ti = 8 * j + g;
        ok[j] = (ti < cnt);
        xr[j] = xl + (size_t)s_tok[ti] * K + 2 * t;
    }

    float acc[PF_TILE_NT][4];
#pragma unroll
    for (int j = 0; j < PF_TILE_NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        uint4 wv[4];
#pragma unroll
        for (int i = 0; i < 4; i++) wv[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
        const float s0 = __bfloat162float(sp[gi * 16 + g]);
        const float s1 = __bfloat162float(sp[gi * 16 + g + 8]);

        float c[PF_TILE_NT][4];
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;

#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int st = 0; st < 2; st++) {
                const int k0 = gi * 128 + (2 * i + st) * 16;
                const uint32_t wa = (st ? wv[i].z : wv[i].x) ^ 0x80808080u;
                const uint32_t wb = (st ? wv[i].w : wv[i].y) ^ 0x80808080u;
                const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                       hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
#pragma unroll
                for (int j = 0; j < PF_TILE_NT; j++) {
                    hy4_mma_f16(c[j], a, hy4_load_x2_f16(xr[j] + k0, ok[j]),
                                hy4_load_x2_f16(xr[j] + k0 + 8, ok[j]));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) {
            acc[j][0] += c[j][0] * s0;
            acc[j][1] += c[j][1] * s0;
            acc[j][2] += c[j][2] * s1;
            acc[j][3] += c[j][3] * s1;
        }
    }

    __shared__ float red[NWARPS][PF_TILE_ROWS][8][2];
#pragma unroll
    for (int j = 0; j < PF_TILE_NT; j++) {
        const int col0 = 8 * j + 2 * t;
        const int col1 = col0 + 1;
        if (col0 < cnt) {
            red[warp][col0][g][0] = acc[j][0];
            red[warp][col0][g][1] = acc[j][2];
        }
        if (col1 < cnt) {
            red[warp][col1][g][0] = acc[j][1];
            red[warp][col1][g][1] = acc[j][3];
        }
    }
    __syncthreads();

    // All 4 warps participate in epilogue: warp w reduces tile j = w
    const int col0 = 8 * warp + 2 * t;
    const int col1 = col0 + 1;
    if (col0 < cnt) {
        float gv = red[0][col0][g][0] + red[1][col0][g][0] + red[2][col0][g][0] + red[3][col0][g][0];
        float uv = red[0][col0][g][1] + red[1][col0][g][1] + red[2][col0][g][1] + red[3][col0][g][1];
        gv = fminf(gv, CLAMP);
        uv = fminf(fmaxf(uv, -CLAMP), CLAMP);
        pf_act[(size_t)(off + col0) * inter_r + r * 8 + g] = __float2bfloat16(s_wt[col0] * (siluf_(gv) * uv));
    }
    if (col1 < cnt) {
        float gv = red[0][col1][g][0] + red[1][col1][g][0] + red[2][col1][g][0] + red[3][col1][g][0];
        float uv = red[0][col1][g][1] + red[1][col1][g][1] + red[2][col1][g][1] + red[3][col1][g][1];
        gv = fminf(gv, CLAMP);
        uv = fminf(fmaxf(uv, -CLAMP), CLAMP);
        pf_act[(size_t)(off + col1) * inter_r + r * 8 + g] = __float2bfloat16(s_wt[col1] * (siluf_(gv) * uv));
    }
}

// Grid: dim3(ELAT / 16, n_jobs), Block: NWARPS * 32.
template <int NG_R, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 4) k_hy4_pf_dn_q8_tp(
    const PfMoeJob* __restrict__ jobs, int n_jobs,
    const int* __restrict__ rows, int ng_rt, size_t dn_q_off, size_t dn_s_off,
    const bf16* __restrict__ pf_act, float* __restrict__ aol) {
    const int jid = blockIdx.y;
    if (jid >= n_jobs) return;
    const PfMoeJob jb = jobs[jid];
    const int cnt = jb.cnt;
    const int off = jb.off;
    const int ng = NG_R > 0 ? NG_R : ng_rt;
    const int K = ng * 128;
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    __shared__ int s_tok[PF_TILE_ROWS];
    if (threadIdx.x < PF_TILE_ROWS) {
        const int i = threadIdx.x;
        s_tok[i] = (i < cnt) ? rows[off + i] : 0;
    }
    __syncthreads();

    const uint4* qp = reinterpret_cast<const uint4*>(jb.slab + dn_q_off) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(jb.slab + dn_s_off) + (size_t)r * ng * 16;

    const bf16* xr[PF_TILE_NT];
    bool ok[PF_TILE_NT];
#pragma unroll
    for (int j = 0; j < PF_TILE_NT; j++) {
        const int ti = 8 * j + g;
        ok[j] = (ti < cnt);
        xr[j] = pf_act + (size_t)(off + (ok[j] ? ti : 0)) * K + 2 * t;
    }

    float acc[PF_TILE_NT][4];
#pragma unroll
    for (int j = 0; j < PF_TILE_NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    auto do_group = [&](int gi) {
        uint4 wv[4];
#pragma unroll
        for (int i = 0; i < 4; i++) wv[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
        const float s0 = __bfloat162float(sp[gi * 16 + g]);
        const float s1 = __bfloat162float(sp[gi * 16 + g + 8]);

        float c[PF_TILE_NT][4];
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;

#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int st = 0; st < 2; st++) {
                const int k0 = gi * 128 + (2 * i + st) * 16;
                const uint32_t wa = (st ? wv[i].z : wv[i].x) ^ 0x80808080u;
                const uint32_t wb = (st ? wv[i].w : wv[i].y) ^ 0x80808080u;
                const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                       hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
#pragma unroll
                for (int j = 0; j < PF_TILE_NT; j++) {
                    hy4_mma_f16(c[j], a, hy4_load_x2_f16(xr[j] + k0, ok[j]),
                                hy4_load_x2_f16(xr[j] + k0 + 8, ok[j]));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) {
            acc[j][0] += c[j][0] * s0;
            acc[j][1] += c[j][1] * s0;
            acc[j][2] += c[j][2] * s1;
            acc[j][3] += c[j][3] * s1;
        }
    };

    if constexpr (NG_R > 0) {
        constexpr int GW = NG_R / NWARPS;
        const int gb = warp * GW;
#pragma unroll
        for (int a2 = 0; a2 < GW; a2++) do_group(gb + a2);
    } else {
        for (int gi = warp; gi < ng; gi += NWARPS) do_group(gi);
    }

    if constexpr (NWARPS == 1) {
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) {
            const int col0 = 8 * j + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < cnt) {
                const int tok = s_tok[col0];
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g], acc[j][0]);
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g + 8], acc[j][2]);
            }
            if (col1 < cnt) {
                const int tok = s_tok[col1];
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g], acc[j][1]);
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g + 8], acc[j][3]);
            }
        }
    } else {
        __shared__ float red[NWARPS][PF_TILE_ROWS][8][2];
#pragma unroll
        for (int j = 0; j < PF_TILE_NT; j++) {
            const int col0 = 8 * j + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < cnt) {
                red[warp][col0][g][0] = acc[j][0];
                red[warp][col0][g][1] = acc[j][2];
            }
            if (col1 < cnt) {
                red[warp][col1][g][0] = acc[j][1];
                red[warp][col1][g][1] = acc[j][3];
            }
        }
        __syncthreads();
        for (int j = warp; j < PF_TILE_NT; j += NWARPS) {
            const int col0 = 8 * j + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < cnt) {
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int w = 0; w < NWARPS; w++) { s0 += red[w][col0][g][0]; s1 += red[w][col0][g][1]; }
                const int tok = s_tok[col0];
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g], s0);
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g + 8], s1);
            }
            if (col1 < cnt) {
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int w = 0; w < NWARPS; w++) { s0 += red[w][col1][g][0]; s1 += red[w][col1][g][1]; }
                const int tok = s_tok[col1];
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g], s0);
                atomicAdd(&aol[(size_t)tok * ELAT + r * 16 + g + 8], s1);
            }
        }
    }
}

inline void launch_hy4_pf_dn_q8_tp(
    int ng, int n_jobs, const PfMoeJob* jobs, const int* rows,
    size_t dn_q_off, size_t dn_s_off, const bf16* pf_act, float* aol, cudaStream_t st) {
    if (n_jobs <= 0) return;
    const dim3 grid(ELAT / 16, n_jobs);
    switch (ng) {
        case 1:  k_hy4_pf_dn_q8_tp<1, 1><<<grid, 32, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        case 2:  k_hy4_pf_dn_q8_tp<2, 2><<<grid, 64, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        case 3:  k_hy4_pf_dn_q8_tp<3, 3><<<grid, 96, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        case 4:  k_hy4_pf_dn_q8_tp<4, 4><<<grid, 128, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        case 6:  k_hy4_pf_dn_q8_tp<6, 3><<<grid, 96, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        case 12: k_hy4_pf_dn_q8_tp<12, 4><<<grid, 128, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
        default: k_hy4_pf_dn_q8_tp<0, 4><<<grid, 128, 0, st>>>(jobs, n_jobs, rows, ng, dn_q_off, dn_s_off, pf_act, aol); break;
    }
}

// Vocab-parallel partial argmax/NLL kernel (VocabPart is defined in kernels/drafter_dfly2.cuh)
__global__ void k_vocab_part(const float* __restrict__ logits, int vr, int v0,
                             const int* __restrict__ tgt, VocabPart* __restrict__ out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ float mx_s;
    const int row = blockIdx.x;
    const float* r = logits + (size_t)row * vr;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, nw = blockDim.x >> 5;

    float best = -INFINITY;
    int bid = v0;
    for (int j = t; j < vr; j += blockDim.x) {
        const float v = r[j];
        if (v > best || (v == best && (v0 + j) < bid)) {
            best = v;
            bid = v0 + j;
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bid, o);
        if (ov > best || (ov == best && oi < bid)) {
            best = ov;
            bid = oi;
        }
    }
    if (lane == 0) {
        bv[w] = best;
        bi[w] = bid;
    }
    __syncthreads();
    if (w == 0) {
        float wb = lane < nw ? bv[lane] : -INFINITY;
        int wi = lane < nw ? bi[lane] : (1 << 30);
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wb, o);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wb || (ov == wb && oi < wi)) {
                wb = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            mx_s = wb;
            bi[0] = wi;
        }
    }
    __syncthreads();

    float sum_e = 0.f;
    if (tgt) {
        const float M_ = mx_s;
        for (int j = t; j < vr; j += blockDim.x) sum_e += expf(r[j] - M_);
        sum_e = warp_sum(sum_e);
        if (lane == 0) bv[w] = sum_e;
        __syncthreads();
        if (t == 0) {
            float se = 0.f;
            for (int k = 0; k < nw; k++) se += bv[k];
            sum_e = se;
        }
    }
    if (t == 0) {
        VocabPart vp{};
        vp.max_v = mx_s;
        vp.sum_exp = sum_e;
        vp.best_id = bi[0];
        vp.has_tgt = 0;
        vp.tgt_v = 0.f;
        if (tgt) {
            const int tg = tgt[row];
            if (tg >= v0 && tg < v0 + vr) {
                vp.has_tgt = 1;
                vp.tgt_v = r[tg - v0];
            }
        }
        out[row] = vp;
    }
}

