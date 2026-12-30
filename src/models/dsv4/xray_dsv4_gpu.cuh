#pragma once
// Self-contained GPU kernels and mapped buffer lifecycle for DSV4.1 X-Ray diagnostics:
//   1. Multi-GPU %globaltimer barrier-anchored rank skew (DSV4_STAMP=4)
//   2. Item-3 Behavioral Telemetry (DSV4_XRAY_BEH=1):
//      - Per-layer post-FFN hidden-state RMS, abs_max & NaN/Inf sentinel (k_xray_hstate_rms)
//      - Target logit Shannon entropy H(p), top-1 prob & top1-top2 margin (k_xray_logit_stats)
//
// Zero hot-kernel bloat: lives completely outside kernels/*.cuh; compiles to empty no-ops
// when -DDSV4_XRAY_BUILD=0, and allocates/launches 0 bytes/kernels in production (DSV4_XRAY=0).
// Included inside namespace dsv4 by engine.cu after step_launch.cuh.

#if DSV4_XRAY_BUILD

__global__ static void k_stamp_gt(uint64_t* dst) {
    unsigned long long t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *dst = (uint64_t)t;
}

// Single-block (256 threads) reduction over row-0 hidden state h[0..count-1] (HC*D = 20,480 FP32).
// Writes out4[4] = {rms, abs_max, mean, nan_inf_cnt} directly to mapped host memory (~3 us when enabled).
__global__ static void k_xray_hstate_rms(const float* __restrict__ h, int count, float* __restrict__ out4) {
    __shared__ double s_sq[256];
    __shared__ double s_sum[256];
    __shared__ float s_amx[256];
    __shared__ float s_bad[256];
    const int tid = threadIdx.x;
    double lsq = 0.0, lsum = 0.0;
    float lamx = 0.0f, lbad = 0.0f;
    for (int i = tid; i < count; i += 256) {
        const float v = h[i];
        if (!isfinite(v)) {
            lbad += 1.0f;
        } else {
            const double dv = (double)v;
            lsq += dv * dv;
            lsum += dv;
            lamx = fmaxf(lamx, fabsf(v));
        }
    }
    s_sq[tid] = lsq;
    s_sum[tid] = lsum;
    s_amx[tid] = lamx;
    s_bad[tid] = lbad;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_sq[tid] += s_sq[tid + off];
            s_sum[tid] += s_sum[tid + off];
            s_amx[tid] = fmaxf(s_amx[tid], s_amx[tid + off]);
            s_bad[tid] += s_bad[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double inv = count > 0 ? (1.0 / (double)count) : 0.0;
        out4[0] = (float)sqrt(s_sq[0] * inv);
        out4[1] = s_amx[0];
        out4[2] = (float)(s_sum[0] * inv);
        out4[3] = s_bad[0];
    }
}

// 1 block per row (256 threads) exact numerically stable softmax uncertainty kernel over V=129,280 FP32 logits.
// Writes out6[row*6 + 0..5] = {top1_prob, margin(top1-top2), entropy_bits, top1_logit, logit_rms, nan_inf_cnt}.
__global__ static void k_xray_logit_stats(const float* __restrict__ logits, int V, float* __restrict__ out6) {
    __shared__ float s_m1[256];
    __shared__ float s_m2[256];
    __shared__ double s_a[256];
    __shared__ double s_b[256];
    __shared__ float s_bad[256];
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)blockIdx.x * (size_t)V;

    // Pass 1: top-2 logits (for exact margin), sum of squares, and NaN/Inf count
    float m1 = -3.402823466e38f, m2 = -3.402823466e38f, bad = 0.0f;
    double lsq = 0.0;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (!isfinite(v)) {
            bad += 1.0f;
        } else {
            lsq += (double)v * (double)v;
            if (v > m1) { m2 = m1; m1 = v; }
            else if (v > m2) { m2 = v; }
        }
    }
    s_m1[tid] = m1;
    s_m2[tid] = m2;
    s_a[tid] = lsq;
    s_bad[tid] = bad;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float a1 = s_m1[tid], a2 = s_m2[tid];
            const float b1 = s_m1[tid + off], b2 = s_m2[tid + off];
            if (a1 >= b1) {
                s_m1[tid] = a1;
                s_m2[tid] = fmaxf(a2, b1);
            } else {
                s_m1[tid] = b1;
                s_m2[tid] = fmaxf(b2, a1);
            }
            s_a[tid] += s_a[tid + off];
            s_bad[tid] += s_bad[tid + off];
        }
        __syncthreads();
    }
    const float max1 = s_m1[0];
    const float max2 = s_m2[0];
    const double tot_sq = s_a[0];
    const float tot_bad = s_bad[0];
    __syncthreads();

    // Pass 2: exact softmax partition Z = sum exp(d) and weighted sum_de = sum d*exp(d) -> H(p) = ln(Z) - sum_de/Z
    double lz = 0.0, lde = 0.0;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (isfinite(v)) {
            const double d = (double)v - (double)max1;
            const double e = exp(d);
            lz += e;
            lde += d * e;
        }
    }
    s_a[tid] = lz;
    s_b[tid] = lde;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_a[tid] += s_a[tid + off];
            s_b[tid] += s_b[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double Z = fmax(s_a[0], 1e-30);
        const double top1_p = 1.0 / Z;
        const double h_nats = log(Z) - (s_b[0] / Z);
        const double h_bits = fmax(0.0, h_nats * 1.4426950408889634);
        float* o = out6 + (size_t)blockIdx.x * (size_t)XrayState::BEH_LOGIT_FLOATS;
        o[0] = (float)top1_p;
        o[1] = (max2 > -1e37f) ? (max1 - max2) : 0.0f;
        o[2] = (float)h_bits;
        o[3] = max1;
        o[4] = (float)sqrt(tot_sq / (double)(V > 0 ? V : 1));
        o[5] = tot_bad;
    }
}

static inline void xray_stamp_rec(Engine* E, int ki, int l, int slot, cudaStream_t st) {
    if (DSV4_XRAY_UNLIKELY(E->xray.stamp == 4 && E->xray.stamp_dev[ki] && E->xray.stamp_step < XrayState::STAMP_MAX_STEPS)) {
        const size_t idx = (((size_t)E->xray.stamp_step * (size_t)E->xray.stamp_nc + (size_t)ki) * (size_t)NL + (size_t)l) *
                           (size_t)XrayState::STAMP_SLOTS + (size_t)slot;
        k_stamp_gt<<<1, 1, 0, st>>>(E->xray.stamp_dev[ki] + idx);
    }
}

static inline void xray_beh_layer(Engine* E, int card_idx, int l, const float* h, cudaStream_t st) {
    if (DSV4_XRAY_UNLIKELY(E->xray.beh_on && E->xray.beh_layer_dev[card_idx] && l >= 0 && l < NL)) {
        k_xray_hstate_rms<<<1, 256, 0, st>>>(h, HC * D, E->xray.beh_layer_dev[card_idx] + l * XrayState::BEH_LAYER_FLOATS);
    }
}

static inline void xray_beh_logits(Engine* E, int m, const float* d_logits, cudaStream_t st) {
    if (DSV4_XRAY_UNLIKELY(E->xray.beh_on && E->xray.beh_logit_dev && m > 0 && m <= MAXR)) {
        k_xray_logit_stats<<<m, 256, 0, st>>>(d_logits, V, E->xray.beh_logit_dev);
        E->xray.beh_last_rows = m;
    }
}

static void xray_init_gpu(Engine* E) {
    const int NC = (int)E->cards.size();
    if (E->xray.stamp == 4 && !E->xray.stamp_host) {
        E->xray.stamp_nc = NC;
        const size_t nvals = (size_t)XrayState::STAMP_MAX_STEPS * (size_t)NC * (size_t)NL * (size_t)XrayState::STAMP_SLOTS;
        if (cudaHostAlloc((void**)&E->xray.stamp_host, nvals * sizeof(uint64_t), cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
            memset(E->xray.stamp_host, 0, nvals * sizeof(uint64_t));
            for (int k = 0; k < NC; k++) {
                DevGuard dg(E->cards[k].dev);
                DCK(cudaHostGetDevicePointer((void**)&E->xray.stamp_dev[k], E->xray.stamp_host, 0));
            }
            logf_("X-Ray DSV4_STAMP=4: allocated barrier-anchored %%globaltimer buffer (%d steps x %d cards x %d layers -> %s)\n",
                  XrayState::STAMP_MAX_STEPS, NC, NL, E->xray.stamp_dump_path.empty() ? "(no dump path)" : E->xray.stamp_dump_path.c_str());
        } else {
            cudaGetLastError();
            E->xray.stamp_host = nullptr;
            E->xray.stamp = 0;
        }
    }
    if (E->xray.beh_on && !E->xray.beh_layer_host) {
        const size_t lbytes = (size_t)NL * (size_t)XrayState::BEH_LAYER_FLOATS * sizeof(float);
        const size_t gbytes = (size_t)MAXR * (size_t)XrayState::BEH_LOGIT_FLOATS * sizeof(float);
        if (cudaHostAlloc((void**)&E->xray.beh_layer_host, lbytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
            cudaHostAlloc((void**)&E->xray.beh_logit_host, gbytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
            memset(E->xray.beh_layer_host, 0, lbytes);
            memset(E->xray.beh_logit_host, 0, gbytes);
            for (int k = 0; k < NC; k++) {
                DevGuard dg(E->cards[k].dev);
                DCK(cudaHostGetDevicePointer((void**)&E->xray.beh_layer_dev[k], E->xray.beh_layer_host, 0));
            }
            {
                DevGuard dg(E->cards.back().dev);
                DCK(cudaHostGetDevicePointer((void**)&E->xray.beh_logit_dev, E->xray.beh_logit_host, 0));
            }
            logf_("X-Ray DSV4_XRAY_BEH=1: allocated behavioral telemetry buffers (%zu B layer RMS + %zu B logit stats)\n",
                  lbytes, gbytes);
        } else {
            cudaGetLastError();
            if (E->xray.beh_layer_host) { cudaFreeHost(E->xray.beh_layer_host); E->xray.beh_layer_host = nullptr; }
            if (E->xray.beh_logit_host) { cudaFreeHost(E->xray.beh_logit_host); E->xray.beh_logit_host = nullptr; }
            E->xray.beh_on = false;
        }
    }
}

static void xray_free_gpu(Engine* E) {
    if (E->xray.stamp_host) { cudaFreeHost(E->xray.stamp_host); E->xray.stamp_host = nullptr; }
    if (E->xray.beh_layer_host) { cudaFreeHost(E->xray.beh_layer_host); E->xray.beh_layer_host = nullptr; }
    if (E->xray.beh_logit_host) { cudaFreeHost(E->xray.beh_logit_host); E->xray.beh_logit_host = nullptr; }
    for (int k = 0; k < XrayState::STAMP_MAX_CARDS; k++) {
        E->xray.stamp_dev[k] = nullptr;
        E->xray.beh_layer_dev[k] = nullptr;
    }
    E->xray.beh_logit_dev = nullptr;
}

#else

static inline void xray_stamp_rec(Engine*, int, int, int, cudaStream_t) {}
static inline void xray_beh_layer(Engine*, int, int, const float*, cudaStream_t) {}
static inline void xray_beh_logits(Engine*, int, const float*, cudaStream_t) {}
static inline void xray_init_gpu(Engine*) {}
static inline void xray_free_gpu(Engine*) {}

#endif
