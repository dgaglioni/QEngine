// DSV4 kernels: head: argmax and NLL of the logits.
// Holds: k_argmax, k_nll; also k_embed (embedding rows into the hc streams, kept here by the order).
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after arch/engram.cuh; not standalone.
// ---------------------------------------------------------------- misc

// embedding rows (bf16 host-pinned table rows copied to dev) -> h [n][4][5120] = row (all 4 streams), pre = e0
__global__ void k_embed(const bf16* rows, int n, float* h, float* pre) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * D) return;
    int i = (int)(t / D), d = (int)(t % D);
    float v = __bfloat162float(rows[t]);
    for (int s = 0; s < HC; s++) h[((size_t)i * HC + s) * D + d] = v;
    if (d < HC) pre[i * HC + d] = d == 0 ? 1.f : 0.f;
}
// Wave 4F: Vectorized uint4 (8 bf16 = 16 B/thread -> 8x fewer mapped PCIe read transactions; bit-exact to k_embed!)
__global__ void k_embed_v4(const bf16* __restrict__ rows, int n, float* __restrict__ h, float* __restrict__ pre) {
    constexpr int D8 = D / 8;
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * D8) return;
    const int i = (int)(t / D8), d8 = (int)(t % D8), d = d8 * 8;
    const uint4 raw = reinterpret_cast<const uint4*>(rows)[t];
    const bf162* bp = reinterpret_cast<const bf162*>(&raw);
    const float2 a0 = __bfloat1622float2(bp[0]), a1 = __bfloat1622float2(bp[1]);
    const float2 a2 = __bfloat1622float2(bp[2]), a3 = __bfloat1622float2(bp[3]);
    const float4 f0 = make_float4(a0.x, a0.y, a1.x, a1.y);
    const float4 f1 = make_float4(a2.x, a2.y, a3.x, a3.y);
#pragma unroll
    for (int s = 0; s < HC; s++) {
        float* dst = h + ((size_t)i * HC + s) * D + d;
        *reinterpret_cast<float4*>(dst) = f0;
        *reinterpret_cast<float4*>(dst + 4) = f1;
    }
    if (d == 0) *reinterpret_cast<float4*>(pre + i * HC) = make_float4(1.f, 0.f, 0.f, 0.f);
}
// Wave 4F: Drafter embed reading ONLY row 0 (10 KB uint4) over PCIe and constant noise rows 1..B-1 from VRAM L1!
__global__ void k_embed_draft(const bf16* __restrict__ row0, const bf16* __restrict__ noise_vram, int B,
                              float* __restrict__ h, float* __restrict__ pre) {
    constexpr int D8 = D / 8;
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)B * D8) return;
    const int i = (int)(t / D8), d8 = (int)(t % D8), d = d8 * 8;
    const uint4 raw = (i == 0) ? reinterpret_cast<const uint4*>(row0)[d8] : reinterpret_cast<const uint4*>(noise_vram)[d8];
    const bf162* bp = reinterpret_cast<const bf162*>(&raw);
    const float2 a0 = __bfloat1622float2(bp[0]), a1 = __bfloat1622float2(bp[1]);
    const float2 a2 = __bfloat1622float2(bp[2]), a3 = __bfloat1622float2(bp[3]);
    const float4 f0 = make_float4(a0.x, a0.y, a1.x, a1.y);
    const float4 f1 = make_float4(a2.x, a2.y, a3.x, a3.y);
#pragma unroll
    for (int s = 0; s < HC; s++) {
        float* dst = h + ((size_t)i * HC + s) * D + d;
        *reinterpret_cast<float4*>(dst) = f0;
        *reinterpret_cast<float4*>(dst + 4) = f1;
    }
    if (d == 0) *reinterpret_cast<float4*>(pre + i * HC) = make_float4(1.f, 0.f, 0.f, 0.f);
}
// argmax over V (first max), block of 1024 per row
__global__ void k_argmax(const float* x, int V_, int* out) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    const float* r = x + (size_t)blockIdx.x * V_;
    float best = -INFINITY;
    int b = 0;
    for (int j = threadIdx.x; j < V_; j += 1024)
        if (r[j] > best) {
            best = r[j];
            b = j;
        }
    bv[threadIdx.x] = best;
    bi[threadIdx.x] = b;
    __syncthreads();
    for (int o = 512; o; o >>= 1) {
        if (threadIdx.x < o) {
            float ov = bv[threadIdx.x + o];
            int oi = bi[threadIdx.x + o];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}
// Wave 4O: Multi-GPU sharded argmax (each card scans its N = V/NC slice -> 8 B/row pair; last card merges NC pairs!)
__global__ void k_argmax_shard(const float* __restrict__ x, int N_, int vocab_off, float* __restrict__ pairs) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    const float* r = x + (size_t)blockIdx.x * N_;
    float best = -INFINITY;
    int b = 0;
    for (int j = threadIdx.x; j < N_; j += 1024) {
        const float v = r[j];
        if (v > best) { best = v; b = j; }
    }
    bv[threadIdx.x] = best;
    bi[threadIdx.x] = b;
    __syncthreads();
    for (int o = 512; o; o >>= 1) {
        if (threadIdx.x < o) {
            const float ov = bv[threadIdx.x + o];
            const int oi = bi[threadIdx.x + o];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        pairs[(size_t)blockIdx.x * 2] = bv[0];
        pairs[(size_t)blockIdx.x * 2 + 1] = __int_as_float(bi[0] + vocab_off);
    }
}
__global__ void k_argmax_merge(const float* __restrict__ gathered, int ngpu, int m, int* __restrict__ out) {
    const int mi = blockIdx.x;
    if (threadIdx.x != 0 || mi >= m) return;
    float best = -INFINITY;
    int bi = 0;
    for (int g = 0; g < ngpu; g++) {
        const float v = gathered[((size_t)g * m + mi) * 2];
        const int id = __float_as_int(gathered[((size_t)g * m + mi) * 2 + 1]);
        if (g == 0 || v > best || (v == best && id < bi)) { best = v; bi = id; }
    }
    out[mi] = bi;
}
// log-softmax NLL of the target per row (ppl check): block per row
__global__ void k_nll(const float* x, int V_, const int* tgt, float* nll) {
    __shared__ float red[32];
    __shared__ float mx_s;
    const float* r = x + (size_t)blockIdx.x * V_;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < V_; j += blockDim.x) m = fmaxf(m, r[j]);
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
        t = warp_max(t);
        if (threadIdx.x == 0) mx_s = t;
    }
    __syncthreads();
    float M_ = mx_s, s = 0.f;
    for (int j = threadIdx.x; j < V_; j += blockDim.x) s += expf(r[j] - M_);
    s = warp_sum(s);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w];
        nll[blockIdx.x] = logf(t) + M_ - r[tgt[blockIdx.x]];
    }
}

