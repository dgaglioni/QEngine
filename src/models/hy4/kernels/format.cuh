// ---------------------------------------------------------------- scalar helpers

__device__ __forceinline__ float pow2ceil_f(float v) {   // 2^ceil(log2 v), v > 0 (torch.frexp semantics)
    int e;
    float m = frexpf(v, &e);
    if (m == 0.5f) e -= 1;
    return ldexpf(1.f, e);
}
__device__ __forceinline__ float e4m3_rne(float v) {     // v within +-448
    __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    __half_raw h = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
    return __half2float(__half(h));
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.f + expf(-x)); }
// y = x * rsqrt(mean(x^2) + eps) * w, rows of length K (block per row)
__global__ void k_rms(const float* x, int ldx, const float* w, float* y, int ldy, int K) {
    __shared__ float red[32];
    const float* xr = x + (size_t)blockIdx.x * ldx;
    float s = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) s += xr[k] * xr[k];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) red[0] = rsqrtf(t / (float)K + RMS_EPS);
    }
    __syncthreads();
    float r = red[0];
    float* yr = y + (size_t)blockIdx.x * ldy;
    for (int k = threadIdx.x; k < K; k += blockDim.x) yr[k] = xr[k] * r * w[k];
}
// rope on the last 64 dims of each head: x [n][nh][hd] (row stride ldx per token), positions pos0 + i or pos[i]
// compressor / indexer projections) widened exactly (same products: bit-identical to an fp32 copy, half the bytes)
__device__ __forceinline__ float4 ldw4(const float* wr, int c) { return ((const float4*)wr)[c]; }
__device__ __forceinline__ float4 ldw4(const bf16* wr, int c) {
    const uint2 u = ((const uint2*)wr)[c];
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xFFFF0000u));
}
// fp32 (or BF16) weight [N][K] (K % 4 == 0)
template <int R, typename WT = float>
__global__ void k_gemv_f32(const WT* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* y,
                           int ldy) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const WT* wr = W + (size_t)row * K;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int c = lane; c < K / 4; c += 32) {
        float4 w = ldw4(wr, c);
#pragma unroll
        for (int r = 0; r < R; r++) {
            float4 xv = ((const float4*)(x + (size_t)r * ldx))[c];
            acc[r] += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float t = warp_sum(acc[r]);
        if (lane == 0) y[(size_t)r * ldy + row] = t;
    }
}
// fp32 weight [N][K], small N (router, compressor, indexer): KS warps split K per row (8 / KS rows per block), 4 loads
// in flight per lane; the one-warp-per-row kernel above left most SMs idle at N = 384 (48 blocks)
template <int R, int KS, typename WT = float>
__global__ void __launch_bounds__(256) k_gemv_f32k(const WT* __restrict__ W, int N, int K, const float* __restrict__ x,
                                                   int ldx, float* y, int ldy) {
    __shared__ float red[8][R];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (8 / KS) + w / KS, ks = w % KS;
    const int K4 = K / 4, seg = (K4 + KS - 1) / KS, c0 = ks * seg, c1 = min(K4, c0 + seg);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    if (row < N) {
        const WT* wr = W + (size_t)row * K;
        int c = c0 + lane;
        for (; c + 96 < c1; c += 128) {
            float4 wv[4];
#pragma unroll
            for (int u = 0; u < 4; u++) wv[u] = ldw4(wr, c + 32 * u);
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int r = 0; r < R; r++) {
                    float4 xv = ((const float4*)(x + (size_t)r * ldx))[c + 32 * u];
                    acc[r] += wv[u].x * xv.x + wv[u].y * xv.y + wv[u].z * xv.z + wv[u].w * xv.w;
                }
        }
        for (; c < c1; c += 32) {
            float4 wv = ldw4(wr, c);
#pragma unroll
            for (int r = 0; r < R; r++) {
                float4 xv = ((const float4*)(x + (size_t)r * ldx))[c];
                acc[r] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float t = warp_sum(acc[r]);
        if (lane == 0) red[w][r] = t;
    }
    __syncthreads();
    if (ks == 0 && lane < R && row < N) {
        float t = 0.f;
        for (int j = 0; j < KS; j++) t += red[w + j][lane];   // fixed order: deterministic
        y[(size_t)lane * ldy + row] = t;
    }
}
// bf16 -> fp32 (prefill: the BF16 projections widened for the fp32 GEMM)
__global__ void k_bf16_f32(const bf16* a, size_t n, float* o) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) o[t] = __bfloat162float(a[t]);
}
// R23 (review r23 L3): the head GEMVs' 8-term dot (k_gemv_bf16 / k_gemv_bf16s / k_gemv_bf16t): one expression, so
// every head kernel's row is bitwise the one-row head's by construction
__device__ __forceinline__ void bf16x8(const uint4& v, float w[8]) {
    const bf16* b = (const bf16*)&v;
#pragma unroll
    for (int j = 0; j < 8; j++) w[j] = __bfloat162float(b[j]);
}
__device__ __forceinline__ float dot8(const float w[8], const float4 a, const float4 b) {
    return w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w;
}
// bf16 weight [N][K] (head), K % 8 == 0
template <int R>
__global__ void k_gemv_bf16(const bf16* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* y,
                            int ldy) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const uint4* wr = (const uint4*)(W + (size_t)row * K);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int c = lane; c < K / 8; c += 32) {
        const uint4 v = wr[c];
        float w[8];
        bf16x8(v, w);
#pragma unroll
        for (int r = 0; r < R; r++) {
            const float4* xp = (const float4*)(x + (size_t)r * ldx + c * 8);
            const float4 a = xp[0], bq = xp[1];
            acc[r] += dot8(w, a, bq);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float t = warp_sum(acc[r]);
        if (lane == 0) y[(size_t)r * ldy + row] = t;
    }
}

// R23 [hy4-r23-hstore]: k_gemv_bf16 for a y in another card's memory (the head split's slices go straight into the
// last card's logits over PCIe): the block's 8 rows are staged in shared memory and stored as R runs of 8 consecutive
// floats (32 B writes) instead of one 4 B remote store per (row, x row) from lane 0 of each warp, which capped the
// shard at ~2.3 ns per store (cards 0 / 1 at R 3-6: 1.25-1.5x card 2). Loads, lane order and expression are the
// ones of k_gemv_bf16: every row bitwise equal to it (and so to the one-row head).
// RPW rows per warp (x loads shared by the warp's rows; each row's own loads, lane order and expression unchanged):
// 8 RPW rows per block, stored as R runs of 8 RPW floats
template <int R, int RPW = 1>
__global__ void __launch_bounds__(256) k_gemv_bf16s(const bf16* __restrict__ W, int N, int K, const float* __restrict__ x,
                                                    int ldx, float* y, int ldy) {
    constexpr int RB = 8 * RPW;
    __shared__ float ys[R][RB];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, row0 = blockIdx.x * RB + w * RPW;
    if (row0 < N) {
        const uint4* wr[RPW];
#pragma unroll
        for (int q = 0; q < RPW; q++) wr[q] = (const uint4*)(W + (size_t)min(row0 + q, N - 1) * K);
        float acc[RPW][R];
#pragma unroll
        for (int q = 0; q < RPW; q++)
#pragma unroll
            for (int r = 0; r < R; r++) acc[q][r] = 0.f;
        for (int c = lane; c < K / 8; c += 32) {
            uint4 v[RPW];
#pragma unroll
            for (int q = 0; q < RPW; q++) v[q] = wr[q][c];
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float4* xp = (const float4*)(x + (size_t)r * ldx + c * 8);
                const float4 a = xp[0], bq = xp[1];
#pragma unroll
                for (int q = 0; q < RPW; q++) {
                    float wf[8];
                    bf16x8(v[q], wf);
                    acc[q][r] += dot8(wf, a, bq);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < RPW; q++)
#pragma unroll
            for (int r = 0; r < R; r++) {
                float t = warp_sum(acc[q][r]);
                if (lane == 0) ys[r][w * RPW + q] = t;
            }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < R * RB; t += blockDim.x) {
        const int r = t / RB, j = t % RB, rr = blockIdx.x * RB + j;
        if (rr < N) y[(size_t)r * ldy + rr] = ys[r][j];
    }
}

// R20 [hy4-r20-headt]: k_gemv_bf16 with x staged in shared memory per K tile (TW = 1024 columns = 4 chunks of 8 per
// lane) and the 4 weight loads of a tile issued together. Each lane takes the same chunks c = lane + 32 i in the same
// order with the same expression: every row = k_gemv_bf16 bitwise. For R >= 2 (the drafter's 5 rows, verify heads):
// [hy4-rel-q8]: x [n] rows at stride ldx -> bf16 [n][K] at stride ldy
__global__ void k_to_bf16s(const float* x, int ldx, int n, int K, bf16* y, int ldy) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * K) return;
    int i = (int)(t / K), k = (int)(t % K);
    y[(size_t)i * ldy + k] = __float2bfloat16(x[(size_t)i * ldx + k]);
}

// [hy4-opt] Exact XH layout helpers matching src/common/kernels/gemv_h16.cuh (kXhScale=16, kXhClamp=2047)
__device__ __forceinline__ int hy4_xh_pos(int k) {
    return (k & ~63) | (k & 1) | ((k >> 2) & 14) | ((k & 6) << 3);
}
__device__ __forceinline__ __half hy4_to_xh(float v) {
    return __float2half_rn(fminf(fmaxf(v, -2047.f), 2047.f) * (1.f / 16.f));
}
__device__ __forceinline__ void hy4_store_xh(__half* row, int k, float v) {
    row[hy4_xh_pos(k)] = hy4_to_xh(v);
}

// [hy4-opt] Direct FP32 [n][K] -> XH __half [n][ldy] (K % 64 == 0, ldy % 64 == 0)
__global__ void k_to_xh(const float* __restrict__ x, int ldx, int n, int K, __half* __restrict__ y, int ldy) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * K) return;
    const int i = (int)(t / K), k = (int)(t % K);
    hy4_store_xh(y + (size_t)i * ldy, k, x[(size_t)i * ldx + k]);
}

// [hy4-opt] Fused RMSNorm(x [n][D]) -> y (FP32) + optional y_bf16 + optional y_xh (grid=n, block=1024, D=3072=3*1024).
__global__ void __launch_bounds__(1024) k_rms_conv(
    const float* __restrict__ x, int ldx, const float* __restrict__ w,
    float* __restrict__ y, int ldy, bf16* __restrict__ y_bf16, __half* __restrict__ y_xh) {
    __shared__ float red[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* sx = x + (size_t)row * ldx;
    float v0 = sx[tid], v1 = sx[tid + 1024], v2 = sx[tid + 2048];
    float s = v0 * v0 + v1 * v1 + v2 * v2;
    s = warp_sum(s);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    if (tid < 32) {
        float t = warp_sum(red[tid]);
        if (tid == 0) red[0] = rsqrtf(t / (float)D + RMS_EPS);
    }
    __syncthreads();
    const float r = red[0];
    const float o0 = v0 * r * w[tid];
    const float o1 = v1 * r * w[tid + 1024];
    const float o2 = v2 * r * w[tid + 2048];
    if (y) {
        float* dy = y + (size_t)row * ldy;
        dy[tid] = o0;
        dy[tid + 1024] = o1;
        dy[tid + 2048] = o2;
    }
    if (y_bf16) {
        bf16* db = y_bf16 + (size_t)row * D;
        db[tid] = __float2bfloat16(o0);
        db[tid + 1024] = __float2bfloat16(o1);
        db[tid + 2048] = __float2bfloat16(o2);
    }
    if (y_xh) {
        __half* dh = y_xh + (size_t)row * D;
        hy4_store_xh(dh, tid, o0);
        hy4_store_xh(dh, tid + 1024, o1);
        hy4_store_xh(dh, tid + 2048, o2);
    }
}

// [hy4-opt] Fused split + RMSNorm + optional BF16/XH pre-conversion for merged qkv_a_proj ([n][QLR + KVW]).
// Grid: dim3(2, n), blockDim.x = 256.
//   blockIdx.x == 0: RMSNorm(qkv_a[row, 0..QLR-1], w_qnorm) -> qr (FP32) + optional qr_bf16 + optional qr_xh
//   blockIdx.x == 1: RMSNorm(qkv_a[row, QLR..QLR+HD-1], w_kvnorm) -> kv[0..HD-1] + copy k_rope [HD..KVW-1]
__global__ void __launch_bounds__(256) k_qkv_a_rms(
    const float* __restrict__ qkv, int ldqkv,
    const float* __restrict__ w_qnorm, const float* __restrict__ w_kvnorm,
    float* __restrict__ qr, bf16* __restrict__ qr_bf16, __half* __restrict__ qr_xh,
    float* __restrict__ kv) {
    __shared__ float red[8];
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const float* src = qkv + (size_t)row * ldqkv;
    if (blockIdx.x == 0) {
        // QLR = 1024 = 4 * 256
        float v[4];
        float s = 0.f;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int d = tid + u * 256;
            v[u] = src[d];
            s += v[u] * v[u];
        }
        s = warp_sum(s);
        if ((tid & 31) == 0) red[tid >> 5] = s;
        __syncthreads();
        if (tid < 32) {
            float t = tid < 8 ? red[tid] : 0.f;
            t = warp_sum(t);
            if (tid == 0) red[0] = rsqrtf(t / (float)QLR + RMS_EPS);
        }
        __syncthreads();
        const float r = red[0];
        float* qdst = qr + (size_t)row * QLR;
        bf16* qbdst = qr_bf16 ? (qr_bf16 + (size_t)row * QLR) : nullptr;
        __half* qhdst = qr_xh ? (qr_xh + (size_t)row * QLR) : nullptr;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int d = tid + u * 256;
            const float val = v[u] * r * w_qnorm[d];
            qdst[d] = val;
            if (qbdst) qbdst[d] = __float2bfloat16(val);
            if (qhdst) hy4_store_xh(qhdst, d, val);
        }
    } else {
        // HD = 512 = 2 * 256, RD = 64
        const float* ksrc = src + QLR;
        float v0 = ksrc[tid];
        float v1 = ksrc[tid + 256];
        float s = v0 * v0 + v1 * v1;
        s = warp_sum(s);
        if ((tid & 31) == 0) red[tid >> 5] = s;
        __syncthreads();
        if (tid < 32) {
            float t = tid < 8 ? red[tid] : 0.f;
            t = warp_sum(t);
            if (tid == 0) red[0] = rsqrtf(t / (float)HD + RMS_EPS);
        }
        __syncthreads();
        const float r = red[0];
        float* kdst = kv + (size_t)row * KVW;
        kdst[tid] = v0 * r * w_kvnorm[tid];
        kdst[tid + 256] = v1 * r * w_kvnorm[tid + 256];
        if (tid < RD) kdst[HD + tid] = ksrc[HD + tid];
    }
}
// release prep [hy4-rel-q6k]: Engram rows in Q6_K (the GGUF's tables: one 210 B super-block of 256 values per row:
// ql[128] | qh[64] | scales int8[16] | d fp16), each row in its 264 B staging slot -> fp32 [nrows][256]; the value
// order and the fp32 arithmetic of ggml / gguf-py dequantize ((d * scale) * q): bitwise equal
