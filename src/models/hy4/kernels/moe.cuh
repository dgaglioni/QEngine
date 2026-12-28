__global__ void k_gather_bf16(const bf16* src, int K, const int* rows, int m, bf16* dst) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)m * K / 8) return;
    int i = (int)(t / (K / 8)), c = (int)(t % (K / 8));
    ((uint4*)(dst + (size_t)i * K))[c] = ((const uint4*)(src + (size_t)rows[i] * K))[c];
}
// prefill GLU: H [m][4608] fp32 -> h [m][2304] fp32 (weighted), then q_fp8 separately
__global__ void k_glu_rows(const float* H, const float* wt, int m, float* h, float lim, int K = INTER) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)m * K) return;
    int i = (int)(t / K), c = (int)(t % K);
    float g = fminf(H[(size_t)i * 2 * K + c], lim);
    float u = fminf(fmaxf(H[(size_t)i * 2 * K + K + c], -lim), lim);
    h[t] = wt[i] * (siluf_(g) * u);
}
// [hy4-f2-glutile] k_glu_rows for a gate_up block in glu_interleave_rows' tile order, which is
// what a whole-expert Q8 slab holds: destination row 16 * t + j is the gate of channel 8 * t + j
// for j < 8, and the up of channel 8 * t + (j - 8) for j >= 8. Inverting that, channel c's gate
// is row 16 * (c / 8) + (c % 8) and its up is eight rows after it. Everything else -- the
// one-sided gate clamp, the two-sided up clamp and the routing weight -- is k_glu_rows exactly.
__global__ void k_glu_rows_tiled(const float* H, const float* wt, int m, float* h, float lim, int K = INTER) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)m * K) return;
    int i = (int)(t / K), c = (int)(t % K);
    const int gr = (c >> 3) * 16 + (c & 7);   // the row holding channel c's gate
    const int ur = gr + 8;                    // its up, eight rows along
    float g = fminf(H[(size_t)i * 2 * K + gr], lim);
    float u = fminf(fmaxf(H[(size_t)i * 2 * K + ur], -lim), lim);
    h[t] = wt[i] * (siluf_(g) * u);
}
// swiglu_limit applies to the routed experts only: the dense layers and the shared experts run
// an unclamped SwiGLU (vllm/models/hy_v4/nvidia/moe.py). k_glu_rows serves both, so its callers
// pass the limit: CLAMP where the rows are routed, NO_CLAMP where they are shared or dense.
constexpr float NO_CLAMP = INFINITY;
// The MLA cache row, stored exact. k_q_fp8 rounds each value to FP8 and then stores it as bf16
// (lossless after that round); W8A16 keeps activations at 16 bits and the cache is bf16 either way,
// so the round would cost precision for no storage saving. Same ring addressing as k_q_fp8: row
// brow + r at (brow + r) & bmask, and bmask = -1 leaves absolute rows alone.
__global__ void k_kv_store(const float* x, int ldx, int n, int K, bf16* ob, int ldb, int brow, int bmask) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * K) return;
    int r = (int)(t / K), d = (int)(t % K);
    ob[(size_t)((brow + r) & bmask) * ldb + d] = __float2bfloat16(x[(size_t)r * ldx + d]);
}
// Gated MLA, elementwise: attn_out * sigmoid(linear_gate(x)) over the V-space rows, in place on x.
// gating_type is "elementwise" for Hy4-flash, so there is no per-head broadcast to do.
__global__ void k_gate_mul(float* x, const float* g, int n, int K, int ld) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * K) return;
    const size_t o = (size_t)(t / K) * ld + (t % K);
    x[o] *= sigmoidf_(g[o]);
}
// [hy4-opt] Fused k_gate_mul + direct BF16 / XH output for downstream W8A16 o_proj (saves 42 k_to_bf16s/pass).
__global__ void k_gate_mul_conv(float* __restrict__ x, const float* __restrict__ g, int n, int K, int ld,
                                bf16* __restrict__ xb, __half* __restrict__ xh) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * K) return;
    const int r = (int)(t / K), c = (int)(t % K);
    const size_t o = (size_t)r * ld + c;
    const float v = x[o] * sigmoidf_(g[o]);
    x[o] = v;
    if (xb) xb[(size_t)r * K + c] = __float2bfloat16(v);
    if (xh) hy4_store_xh(xh + (size_t)r * K, c, v);
}
// out[rows[i]] += Y[i] (one expert at a time in stream order: no two rows of an expert share a token)
// K is the row width: D for a dense / shared row, ELAT where the routed experts sum their own
// output behind the latent (hy4-f2). Defaulted so the existing callers are unchanged, exactly as
// k_glu_rows defaults K to INTER.
__global__ void k_scatter_add(const float* Y, const int* rows, int m, float* out, int K = D) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)m * K) return;
    int i = (int)(t / K), d = (int)(t % K);
    out[(size_t)rows[i] * K + d] += Y[t];
}
__global__ void k_add4(float4* a, const float4* b, size_t n) {   // [hy4-pf9-hsum] a += b, 16 B per thread
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float4 x = a[t];
    const float4 y = b[t];
    x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
    a[t] = x;
}
__global__ void k_add_pair4(float4* dst, const float4* a, const float4* b, size_t n) {   // [hy4-p1] dst = a + b
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const float4 x = a[t], y = b[t];
    dst[t] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
}
__global__ void k_add(float* a, const float* b, size_t n) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) a[t] += b[t];
}

// ---------------------------------------------------------------- [hy4-p2b] Fused W8A16 MoE decode
// Single-launch gate_up + SwiGLU(clamp) + router-weight + bf16 and single-launch down + sum over
// all R * TOPK routed choices. Resolves each expert directly on GPU via d_dslot[e] -> VRAM pool
// slot or mapped pinned host arena (d_host_arena + e * HY4_XQ8_BYTES), eliminating per-layer host
// route syncs and collapsing 80 micro-launches/layer to 3 launches/layer.
// Numerics match gemv_q8_kernel + k_glu_rows_tiled + k_to_bf16s + k_add4 (exact integer weights in
// fp16 via byte_perm, fp32-accumulate mma.m16n8k16, per-128 group bf16 scale, deterministic sum).
constexpr uint32_t HY4_Q8_SEL_LO = 0x4240u, HY4_Q8_SEL_HI = 0x4341u;
constexpr size_t HY4_XQ8_GU_S = (size_t)2 * INTER * ELAT;
constexpr size_t HY4_XQ8_DN_Q = HY4_XQ8_GU_S + (size_t)2 * INTER * (ELAT / 128) * 2;
constexpr size_t HY4_XQ8_DN_S = HY4_XQ8_DN_Q + (size_t)ELAT * INTER;
constexpr size_t HY4_XQ8_BYTES = HY4_XQ8_DN_S + (size_t)ELAT * (INTER / 128) * 2;
static_assert(HY4_XQ8_BYTES == (size_t)NGRP * GRP_BYTES, "hy4 fused Q8 slab size");

__device__ __forceinline__ uint4 hy4_ldg_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t hy4_q8_i2(uint32_t wx, uint32_t sel) {
    uint32_t v = __byte_perm(wx, 0x64u, sel);
    const __half2 h = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void hy4_mma_f16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t hy4_load_x2_f16(const bf16* p, bool ok) {
    if (!ok) return 0u;
    const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(p));
    __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// [hy4-p3b] Deduplicate R * TOPK (<= 128) active routing choices into unique experts for batched W8A16 verify.
// Each unique expert u receives expert ID uexp[u], multiplicity ucnt[u] in [1..MAXR], and choice indices
// uchoice[u * MAXR + 0..ucnt[u]-1]. Dropped choices (rw[c] == 0.f) are skipped here and in k_hy4_moe_sum.
__global__ void __launch_bounds__(128) k_hy4_moe_group_q8(
    const int* __restrict__ rids, const float* __restrict__ rw, int M,
    int* __restrict__ nuniq, int* __restrict__ uexp, int* __restrict__ ucnt, int* __restrict__ uchoice,
    const int* __restrict__ d_dslot = nullptr, int cpu_max_cnt = 0, int cpu_pct = 0,
    uint8_t* __restrict__ u_cpu = nullptr) {
    __shared__ int16_t e2u[NE];
    for (int i = threadIdx.x; i < NE; i += blockDim.x) e2u[i] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nu = 0;
        for (int c = 0; c < M; c++) {
            if (rw[c] == 0.f) continue;
            const int e = rids[c];
            if (e < 0 || e >= NE) continue;
            int u = e2u[e];
            if (u < 0) {
                u = nu++;
                e2u[e] = (int16_t)u;
                uexp[u] = e;
                ucnt[u] = 0;
            }
            const int j = ucnt[u];
            if (j < MAXR) {
                uchoice[u * MAXR + j] = c;
                ucnt[u] = j + 1;
            }
        }
        *nuniq = nu;
        if (u_cpu) {
            int n_elig = 0;
            if (cpu_max_cnt > 0 && cpu_pct > 0) {
                for (int u = 0; u < nu; u++) {
                    const int e = uexp[u];
                    u_cpu[u] = 0;
                    if ((!d_dslot || d_dslot[e] < 0) && ucnt[u] <= cpu_max_cnt) n_elig++;
                }
            } else {
                for (int u = 0; u < nu; u++) u_cpu[u] = 0;
            }
            const int quota = (cpu_pct >= 100) ? n_elig : ((n_elig * cpu_pct + 50) / 100);
            int assigned = 0;
            // [hy4-mreuse] Assign m=1 cold experts to CPU first (highest DDR4 BW efficiency);
            // keep highest-multiplicity (m >= 2) cold experts on GPU where 1 PCIe read computes all m rows.
            for (int tc = 1; tc <= cpu_max_cnt && assigned < quota; tc++) {
                for (int u = 0; u < nu && assigned < quota; u++) {
                    const int e = uexp[u];
                    if ((!d_dslot || d_dslot[e] < 0) && ucnt[u] == tc) {
                        u_cpu[u] = 1;
                        assigned++;
                    }
                }
            }
        }
    }
}

// Deterministic k = 0..TOPK-1 sum of ychoice [R][TOPK][ELAT] -> aol [R][ELAT].
__global__ void k_hy4_moe_sum(const float* __restrict__ ychoice, int R, float* __restrict__ aol,
                              const float* __restrict__ rw = nullptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * ELAT) return;
    const int r = idx / ELAT, d = idx % ELAT;
    const float* base = ychoice + (size_t)r * TOPK * ELAT + d;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; k++)
        if (!rw || rw[r * TOPK + k] != 0.f) s += base[(size_t)k * ELAT];
    aol[idx] = s;
}

