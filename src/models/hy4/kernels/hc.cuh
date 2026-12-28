// ---------------------------------------------------------------- mHC

// mixes for decode rows: m[i][j] = <x_i, fn_j> (x_i = 4 streams flat, 20480), ss[i] = sum x_i^2; block per (row, j)
__global__ void k_hc_dot(const float* x, const float* fn, float* m, float* ss) {
    __shared__ float red[32];
    int i = blockIdx.y, j = blockIdx.x;   // j in 0..24 (24 = sum of squares)
    const float4* xr = (const float4*)(x + (size_t)i * HC * D);
    const float4* fr = (const float4*)(fn + (size_t)(j < NMIX ? j : 0) * HC * D);
    float s = 0.f;
    for (int k = threadIdx.x; k < HC * D / 4; k += blockDim.x) {
        float4 a = xr[k];
        float4 b = j < NMIX ? fr[k] : a;
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) {
            if (j < NMIX) m[(size_t)i * NMIX + j] = t;
            else ss[i] = t;
        }
    }
}
// sum of squares per row (prefill path, the dots come from a GEMM)
__global__ void k_sumsq(const float* x, int K, float* ss) {
    __shared__ float red[32];
    const float4* xr = (const float4*)(x + (size_t)blockIdx.x * K);
    float s = 0.f;
    for (int k = threadIdx.x; k < K / 4; k += blockDim.x) {
        float4 a = xr[k];
        s += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) ss[blockIdx.x] = t;
    }
}
// [hy4-ihc] pre [HC], post [HC]; one warp per row. Hy4's iHC emits 2 * HC mixes and nothing else:
// hc_fn is [2 * HC][HC * D], hc_scale is [2] and hc_base is [2 * HC]. DSV4's are 2 * HC + HC * HC with a
// Sinkhorn-normalised HC x HC comb on the tail, and reading that tail here ran 16 floats past the end of
// both mix and base and one past scale. The reference implementation (vLLM / Hy4-flash HYV4HCPostLayer)
// applies the post gates as
//     y[n][i][d] = post[n][i] * out[n][d] + residual[n][i][d]
// against k_hc_post's
//     h[i][k] = post[k] * out[i] + sum_j comb[j][k] * h[i][j]
// which are the same expression when comb is the identity. So this writes I and computes no comb, leaving
// k_hc_post, k_moe_comb_post and the fused decode kernels untouched. Folding the identity out of those
// multiplies is a later optimisation, not a correctness matter.
__global__ void k_hc_finish(const float* m, const float* ss, const float* scale, const float* base, int n, float* pre,
                            float* post, float* comb) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= n) return;
    float r = rsqrtf(ss[i] / (float)(HC * D) + RMS_EPS);
    const float* mi = m + (size_t)i * NMIX;
    if (lane < HC) {
        pre[i * HC + lane] = sigmoidf_(mi[lane] * r * scale[0] + base[lane]) + HC_EPS;
        post[i * HC + lane] = 2.f * sigmoidf_(mi[HC + lane] * r * scale[1] + base[HC + lane]);
    }
    // comb = I: lane j holds entry (from, to) = (j / HC, j % HC), so the diagonal is j / HC == j % HC
    const int j = lane & 15;
    if (lane < HC * HC) comb[(size_t)i * HC * HC + j] = (j / HC == j % HC) ? 1.f : 0.f;
}
// [hy4-hchead] The head reducer's gates (model.hc_head.*), the shape of the layer reducer's pre gates
// with HC outputs instead of 2 * HC, no post gates, and the layer-norm epsilon:
//     r         = rsqrt(sum(h^2) / (HC * D) + RMS_EPS)         per row, over all HC branches
//     pre[i][j] = sigmoid(mix[i][j] * r * scale[0] + base[j]) + HC_EPS
// One thread per (row, branch); HC is 4, so this is a handful of threads either way.
__global__ void k_hc_head_pre(const float* mix, const float* ss, const float* scale, const float* base, int n,
                              float* pre) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * HC) return;
    const int i = t / HC, j = t % HC;
    const float r = rsqrtf(ss[i] / (float)(HC * D) + RMS_EPS);
    pre[t] = sigmoidf_(mix[(size_t)i * HC + j] * r * scale[0] + base[j]) + HC_EPS;
}
// x[i] = sum_j pre[i][j] h[i][j]
__global__ void k_hc_pre(const float* h, const float* pre, int n, float* x) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * D) return;
    int i = (int)(t / D), d = (int)(t % D);
    const float* hi = h + (size_t)i * HC * D + d;
    const float* p = pre + i * HC;
    x[t] = p[0] * hi[0] + p[1] * hi[D] + p[2] * hi[2 * D] + p[3] * hi[3 * D];
}

// [hy4-hcu] The four hc kernels below cover D in a fixed number of 1024-thread steps, and that
// number was written out as 5 -- DSV4's D of 5120. Hy4's D is 3072, so steps 3 and 4 read every
// layer's norm weight past its end (fatal wherever that overrun meets an unmapped page) and wrote
// each row of x over the start of the next. Derive it from D instead.
constexpr int HCU = D / 1024;
static_assert(D % 1024 == 0, "the hc kernels cover D in HCU steps of one 1024-thread block");
// fused hc_pre + rms: x[i] = rms(sum_j pre[i][j] h[i][j]) * w; one block (1024 threads) per row (round 3)
__global__ void __launch_bounds__(1024) k_hc_pre_rms(const float* h, const float* pre, const float* w, int n, float* x) {
    __shared__ float red[32];
    const int i = blockIdx.x;
    const float* hi = h + (size_t)i * HC * D;
    const float* p = pre + i * HC;
    float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    float v[HCU];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < HCU; u++) {
        int d = threadIdx.x + 1024 * u;
        v[u] = p0 * hi[d] + p1 * hi[D + d] + p2 * hi[2 * D + d] + p3 * hi[3 * D + d];
        ss += v[u] * v[u];
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = warp_sum(red[threadIdx.x]);
        if (threadIdx.x == 0) red[0] = rsqrtf(t / (float)D + RMS_EPS);
    }
    __syncthreads();
    float r = red[0];
#pragma unroll
    for (int u = 0; u < HCU; u++) {
        int d = threadIdx.x + 1024 * u;
        x[(size_t)i * D + d] = v[u] * r * w[d];
    }
}

// h[i][k] = post[i][k] out[i] + sum_j comb[i][j][k] h[i][j]   (in place)
__global__ void k_hc_post(float* h, const float* out, const float* post, const float* comb, int n) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * D) return;
    int i = (int)(t / D), d = (int)(t % D);
    float* hi = h + (size_t)i * HC * D + d;
    float r[4] = {hi[0], hi[D], hi[2 * D], hi[3 * D]};
    float o = out[t];
    const float* c = comb + (size_t)i * 16;
    for (int k = 0; k < 4; k++)
        hi[(size_t)k * D] = post[i * HC + k] * o + (c[0 * 4 + k] * r[0] + c[1 * 4 + k] * r[1] + c[2 * 4 + k] * r[2] +
                                                    c[3 * 4 + k] * r[3]);
}

// ---------------------------------------------------------------- [hy4-opt] Fused Ampere iHC kernels
// Hy4's iHC has comb == I (identity cross-stream matrix) and NMIX = 2 * HC = 8.
// Splitting D = 3072 into IHC_BLK = 12 blocks of 256 threads lets every block read h ONCE for all 8 mixes + ss
// (9x less DRAM traffic than k_hc_dot), fuse post-RMSNorm + iHC update + next hc_dot into 1 launch, and fuse
// partial reduction + hc_finish + hc_pre_rms + BF16/XH pre-conversion into 1 launch.
constexpr int IHC_BLK = 12;
static_assert(D == IHC_BLK * 256, "IHC_BLK * 256 must equal D");
static_assert(NMIX == 8 && HC == 4, "fused iHC kernels specialized for HC=4, NMIX=8");

// Standalone iHC partial dot (used only after embedding / Engram on layers 0, 1, 11, 21, 31).
// Grid: dim3(IHC_BLK, n), blockDim.x = 256. Writes part[(row * IHC_BLK + b) * 9 + 0..8] (8 = sum of squares).
__global__ void __launch_bounds__(256) k_ihc_dot_part(
    const float* __restrict__ h, const float* __restrict__ fn, float* __restrict__ part) {
    __shared__ float sh[8][9];
    const int b = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int d = b * 256 + tid;
    constexpr int HE = HC * D;
    const float* hr = h + (size_t)row * HE;
    float acc[9] = {};
#pragma unroll
    for (int s = 0; s < HC; s++) {
        const int idx = s * D + d;
        const float nx = hr[idx];
        acc[8] = fmaf(nx, nx, acc[8]);
#pragma unroll
        for (int m = 0; m < NMIX; m++) acc[m] = fmaf(fn[(size_t)m * HE + idx], nx, acc[m]);
    }
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int m = 0; m < 9; m++) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) sh[warp][m] = v;
    }
    __syncthreads();
    if (tid < 9) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) tot += sh[w][tid];
        part[((size_t)row * IHC_BLK + b) * 9 + tid] = tot;
    }
}

// Fused post-RMSNorm + identity iHC residual update (no next dot: layers before Engram and final layer 41).
// Grid: dim3(IHC_BLK, n), blockDim.x = 256.
__global__ void __launch_bounds__(256) k_ihc_post_norm(
    float* __restrict__ h, const float* __restrict__ ao, const float* __restrict__ w_onorm,
    const float* __restrict__ post) {
    __shared__ float red[8];
    const int b = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const float* aor = ao + (size_t)row * D;
    const float4* ao4 = reinterpret_cast<const float4*>(aor);
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 3; u++) {
        const float4 v = ao4[tid + u * 256];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = tid < 8 ? red[tid] : 0.f;
        t = warp_sum(t);
        if (tid == 0) red[0] = rsqrtf(t / (float)D + RMS_EPS);
    }
    __syncthreads();
    const float r = red[0];
    const int d = b * 256 + tid;
    const float v = aor[d] * r * w_onorm[d];
    float* hr = h + (size_t)row * HC * D;
    const float* pw = post + (size_t)row * HC;
#pragma unroll
    for (int s = 0; s < HC; s++) hr[s * D + d] += pw[s] * v;
}

// Fused post-RMSNorm + identity iHC residual update + next hc_fn partial dot (eliminates 3 launches & 10x h reads!).
// Grid: dim3(IHC_BLK, n), blockDim.x = 256.
__global__ void __launch_bounds__(256) k_ihc_post_norm_dot(
    float* __restrict__ h, const float* __restrict__ ao, const float* __restrict__ w_onorm,
    const float* __restrict__ post, const float* __restrict__ fn_next, float* __restrict__ part) {
    __shared__ float sh[8][9];
    const int b = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* aor = ao + (size_t)row * D;
    const float4* ao4 = reinterpret_cast<const float4*>(aor);
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 3; u++) {
        const float4 v = ao4[tid + u * 256];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_sum(ss);
    if (lane == 0) sh[warp][0] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = tid < 8 ? sh[tid][0] : 0.f;
        t = warp_sum(t);
        if (tid == 0) sh[0][0] = rsqrtf(t / (float)D + RMS_EPS);
    }
    __syncthreads();
    const float r = sh[0][0];
    const int d = b * 256 + tid;
    const float v = aor[d] * r * w_onorm[d];
    constexpr int HE = HC * D;
    float* hr = h + (size_t)row * HE;
    const float* pw = post + (size_t)row * HC;
    float acc[9] = {};
#pragma unroll
    for (int s = 0; s < HC; s++) {
        const int idx = s * D + d;
        const float nx = hr[idx] + pw[s] * v;
        hr[idx] = nx;
        acc[8] = fmaf(nx, nx, acc[8]);
#pragma unroll
        for (int m = 0; m < NMIX; m++) acc[m] = fmaf(fn_next[(size_t)m * HE + idx], nx, acc[m]);
    }
#pragma unroll
    for (int m = 0; m < 9; m++) {
        const float vm = warp_sum(acc[m]);
        if (lane == 0) sh[warp][m] = vm;
    }
    __syncthreads();
    if (tid < 9) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) tot += sh[w][tid];
        part[((size_t)row * IHC_BLK + b) * 9 + tid] = tot;
    }
}

// Fused partial reduce + iHC gate finish + hc_pre_rms + optional BF16/XH pre-conversion.
// Grid: n blocks of 1024 threads.
__global__ void __launch_bounds__(1024) k_ihc_reduce_finish_pre_rms(
    const float* __restrict__ h, const float* __restrict__ part,
    const float* __restrict__ scale, const float* __restrict__ base,
    const float* __restrict__ w_norm, float* __restrict__ post_out,
    float* __restrict__ x, bf16* __restrict__ x_bf16, __half* __restrict__ x_xh) {
    __shared__ float red[32];
    __shared__ float s_mix[9];
    __shared__ float s_pre[HC];
    const int i = blockIdx.x, tid = threadIdx.x;
    if (tid < 9) {
        float tot = 0.f;
#pragma unroll
        for (int b = 0; b < IHC_BLK; b++) tot += part[((size_t)i * IHC_BLK + b) * 9 + tid];
        s_mix[tid] = tot;
    }
    __syncthreads();
    if (tid < HC) {
        const float rr = rsqrtf(s_mix[8] / (float)(HC * D) + RMS_EPS);
        s_pre[tid] = sigmoidf_(s_mix[tid] * rr * scale[0] + base[tid]) + HC_EPS;
        post_out[(size_t)i * HC + tid] = 2.f * sigmoidf_(s_mix[HC + tid] * rr * scale[1] + base[HC + tid]);
    }
    __syncthreads();
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const float* hi = h + (size_t)i * HC * D;
    float v[HCU];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < HCU; u++) {
        const int d = tid + 1024 * u;
        v[u] = p0 * hi[d] + p1 * hi[D + d] + p2 * hi[2 * D + d] + p3 * hi[3 * D + d];
        ss += v[u] * v[u];
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = warp_sum(red[tid]);
        if (tid == 0) red[0] = rsqrtf(t / (float)D + RMS_EPS);
    }
    __syncthreads();
    const float r = red[0];
    float* xr = x + (size_t)i * D;
    bf16* xbr = x_bf16 ? (x_bf16 + (size_t)i * D) : nullptr;
    __half* xhr = x_xh ? (x_xh + (size_t)i * D) : nullptr;
#pragma unroll
    for (int u = 0; u < HCU; u++) {
        const int d = tid + 1024 * u;
        const float val = v[u] * r * w_norm[d];
        xr[d] = val;
        if (xbr) xbr[d] = __float2bfloat16(val);
        if (xhr) hy4_store_xh(xhr, d, val);
    }
}

// Prefill fused post-RMSNorm + identity iHC residual update (1 block/row so ao is read once, zero comb!).
// Grid: n blocks of 256 threads.
__global__ void __launch_bounds__(256) k_ihc_post_norm_pf(
    float* __restrict__ h, const float* __restrict__ ao, const float* __restrict__ w_onorm,
    const float* __restrict__ post) {
    __shared__ float red[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* aor = ao + (size_t)row * D;
    const float4* ao4 = reinterpret_cast<const float4*>(aor);
    float4 yv[3];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 3; u++) {
        yv[u] = ao4[tid + u * 256];
        ss += yv[u].x * yv[u].x + yv[u].y * yv[u].y + yv[u].z * yv[u].z + yv[u].w * yv[u].w;
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = tid < 8 ? red[tid] : 0.f;
        t = warp_sum(t);
        if (tid == 0) red[0] = rsqrtf(t / (float)D + RMS_EPS);
    }
    __syncthreads();
    const float r = red[0];
    const float4* w4 = reinterpret_cast<const float4*>(w_onorm);
    float4* hr4 = reinterpret_cast<float4*>(h + (size_t)row * HC * D);
    const float* pw = post + (size_t)row * HC;
    const float p0 = pw[0], p1 = pw[1], p2 = pw[2], p3 = pw[3];
    constexpr int D4 = D / 4;
#pragma unroll
    for (int u = 0; u < 3; u++) {
        const int idx4 = tid + u * 256;
        const float4 wv = w4[idx4];
        const float4 v = make_float4(yv[u].x * r * wv.x, yv[u].y * r * wv.y,
                                     yv[u].z * r * wv.z, yv[u].w * r * wv.w);
        float4 h0 = hr4[idx4];
        h0.x += p0 * v.x; h0.y += p0 * v.y; h0.z += p0 * v.z; h0.w += p0 * v.w;
        hr4[idx4] = h0;
        float4 h1 = hr4[D4 + idx4];
        h1.x += p1 * v.x; h1.y += p1 * v.y; h1.z += p1 * v.z; h1.w += p1 * v.w;
        hr4[D4 + idx4] = h1;
        float4 h2 = hr4[2 * D4 + idx4];
        h2.x += p2 * v.x; h2.y += p2 * v.y; h2.z += p2 * v.z; h2.w += p2 * v.w;
        hr4[2 * D4 + idx4] = h2;
        float4 h3 = hr4[3 * D4 + idx4];
        h3.x += p3 * v.x; h3.y += p3 * v.y; h3.z += p3 * v.z; h3.w += p3 * v.w;
        hr4[3 * D4 + idx4] = h3;
    }
}

// [hy4-opt] Standalone prefill iHC dot + sumsq (1 pass over c.h instead of sgemm + k_sumsq, fn is 384 KB L2-resident).
// Grid: n blocks of 256 threads.
__global__ void __launch_bounds__(256) k_ihc_dot_pf(
    const float* __restrict__ h, const float* __restrict__ fn, float* __restrict__ mix_out, float* __restrict__ ss_out) {
    __shared__ float sh[8][9];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    constexpr int D4 = D / 4;
    constexpr int HE4 = HC * D4;
    const float4* hr4 = reinterpret_cast<const float4*>(h + (size_t)row * HC * D);
    const float4* fn4 = reinterpret_cast<const float4*>(fn);
    float acc[9] = {};
#pragma unroll
    for (int u = 0; u < 3; u++) {
        const int idx4 = tid + u * 256;
#pragma unroll
        for (int s = 0; s < HC; s++) {
            const int pos4 = s * D4 + idx4;
            const float4 hv = hr4[pos4];
            acc[8] = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, acc[8]))));
#pragma unroll
            for (int m = 0; m < NMIX; m++) {
                const float4 fv = __ldg(fn4 + (size_t)m * HE4 + pos4);
                acc[m] = fmaf(hv.x, fv.x, fmaf(hv.y, fv.y, fmaf(hv.z, fv.z, fmaf(hv.w, fv.w, acc[m]))));
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 9; m++) {
        const float vm = warp_sum(acc[m]);
        if (lane == 0) sh[warp][m] = vm;
    }
    __syncthreads();
    if (tid < 9) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) tot += sh[w][tid];
        if (tid < NMIX) mix_out[(size_t)row * NMIX + tid] = tot;
        else ss_out[row] = tot;
    }
}

// [hy4-opt] Fused prefill post-RMSNorm + iHC update + next hc_fn 8-mix dot + sumsq.
// Eliminates BOTH sgemm(c.h, hc_fn) AND k_sumsq(c.h) on every fused sublayer (saves 33.8 GB HBM reads / 4K chunk!).
// Grid: n blocks of 256 threads.
__global__ void __launch_bounds__(256) k_ihc_post_norm_dot_pf(
    float* __restrict__ h, const float* __restrict__ ao, const float* __restrict__ w_onorm,
    const float* __restrict__ post, const float* __restrict__ fn_next,
    float* __restrict__ mix_out, float* __restrict__ ss_out) {
    __shared__ float sh[8][9];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float4* ao4 = reinterpret_cast<const float4*>(ao + (size_t)row * D);
    float4 yv[3];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 3; u++) {
        yv[u] = ao4[tid + u * 256];
        ss += yv[u].x * yv[u].x + yv[u].y * yv[u].y + yv[u].z * yv[u].z + yv[u].w * yv[u].w;
    }
    ss = warp_sum(ss);
    if (lane == 0) sh[warp][0] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = tid < 8 ? sh[tid][0] : 0.f;
        t = warp_sum(t);
        if (tid == 0) sh[0][0] = rsqrtf(t / (float)D + RMS_EPS);
    }
    __syncthreads();
    const float r = sh[0][0];
    const float4* w4 = reinterpret_cast<const float4*>(w_onorm);
    float4* hr4 = reinterpret_cast<float4*>(h + (size_t)row * HC * D);
    const float4* fn4 = reinterpret_cast<const float4*>(fn_next);
    const float* pw = post + (size_t)row * HC;
    const float p[HC] = {pw[0], pw[1], pw[2], pw[3]};
    constexpr int D4 = D / 4;
    constexpr int HE4 = HC * D4;
    float acc[9] = {};
#pragma unroll
    for (int u = 0; u < 3; u++) {
        const int idx4 = tid + u * 256;
        const float4 wv = w4[idx4];
        const float4 v = make_float4(yv[u].x * r * wv.x, yv[u].y * r * wv.y,
                                     yv[u].z * r * wv.z, yv[u].w * r * wv.w);
#pragma unroll
        for (int s = 0; s < HC; s++) {
            const int pos4 = s * D4 + idx4;
            float4 hs = hr4[pos4];
            hs.x = fmaf(p[s], v.x, hs.x);
            hs.y = fmaf(p[s], v.y, hs.y);
            hs.z = fmaf(p[s], v.z, hs.z);
            hs.w = fmaf(p[s], v.w, hs.w);
            hr4[pos4] = hs;
            acc[8] = fmaf(hs.x, hs.x, fmaf(hs.y, hs.y, fmaf(hs.z, hs.z, fmaf(hs.w, hs.w, acc[8]))));
#pragma unroll
            for (int m = 0; m < NMIX; m++) {
                const float4 fv = __ldg(fn4 + (size_t)m * HE4 + pos4);
                acc[m] = fmaf(hs.x, fv.x, fmaf(hs.y, fv.y, fmaf(hs.z, fv.z, fmaf(hs.w, fv.w, acc[m]))));
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 9; m++) {
        const float vm = warp_sum(acc[m]);
        if (lane == 0) sh[warp][m] = vm;
    }
    __syncthreads();
    if (tid < 9) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) tot += sh[w][tid];
        if (tid < NMIX) mix_out[(size_t)row * NMIX + tid] = tot;
        else ss_out[row] = tot;
    }
}

// Prefill fused iHC gate finish + hc_pre_rms (consumes sgemm c.mix + k_sumsq c.ss, writes post_out + x; zero comb).
// Grid: n blocks of 1024 threads.
__global__ void __launch_bounds__(1024) k_ihc_finish_pre_rms_pf(
    const float* __restrict__ h, const float* __restrict__ m, const float* __restrict__ ss_in,
    const float* __restrict__ scale, const float* __restrict__ base,
    const float* __restrict__ w_norm, float* __restrict__ post_out, float* __restrict__ x) {
    __shared__ float red[32];
    __shared__ float s_pre[HC];
    const int i = blockIdx.x, tid = threadIdx.x;
    if (tid < HC) {
        const float rr = rsqrtf(ss_in[i] / (float)(HC * D) + RMS_EPS);
        const float* mi = m + (size_t)i * NMIX;
        s_pre[tid] = sigmoidf_(mi[tid] * rr * scale[0] + base[tid]) + HC_EPS;
        post_out[(size_t)i * HC + tid] = 2.f * sigmoidf_(mi[HC + tid] * rr * scale[1] + base[HC + tid]);
    }
    __syncthreads();
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const float* hi = h + (size_t)i * HC * D;
    float v[HCU];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < HCU; u++) {
        const int d = tid + 1024 * u;
        v[u] = p0 * hi[d] + p1 * hi[D + d] + p2 * hi[2 * D + d] + p3 * hi[3 * D + d];
        ss += v[u] * v[u];
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = warp_sum(red[tid]);
        if (tid == 0) red[0] = rsqrtf(t / (float)D + RMS_EPS);
    }
    __syncthreads();
    const float r = red[0];
    float* xr = x + (size_t)i * D;
#pragma unroll
    for (int u = 0; u < HCU; u++) {
        const int d = tid + 1024 * u;
        xr[d] = v[u] * r * w_norm[d];
    }
}

