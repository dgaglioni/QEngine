#pragma once
// Self-contained GPU kernels and mapped buffer lifecycle for Mistral 5 Flash X-Ray diagnostics:
//   1. Multi-GPU %globaltimer barrier-anchored rank skew (M5_STAMP=4)
//   2. Behavioral & Numerical Health Sentinel (M5_XRAY_BEH=1):
//      - Per-block post-block wide-residual RMS, abs_max & NaN/Inf sentinel (k_m5_xray_hstate_rms)
//      - Exact target-logit Shannon entropy H(p), top-1 prob & top1-top2 margin over VOCAB=262,144
//        (k_m5_xray_logit_stats)
//
// Zero hot-kernel bloat: lives completely outside core kernels; compiles to empty no-ops
// when -DM5_XRAY_BUILD=0 (prod default via -DQE_M5F_XRAY_BUILD=OFF), and allocates/launches
// 0 bytes/kernels at runtime when M5_XRAY=0.
// Included inside namespace m5 by engine.cu.

#include "xray_m5.h"

#if M5_XRAY_BUILD

__global__ static void k_m5_stamp_gt(uint64_t* dst) {
    unsigned long long t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *dst = (uint64_t)t;
}

// Single-block (256 threads) reduction over row-0 wide-residual streams[0..count-1] (NS*D = 16,896 FP32).
// Writes out4[4] = {rms, abs_max, mean, nan_inf_cnt} directly to mapped host memory (~3 us when enabled).
__global__ static void k_m5_xray_hstate_rms(const float* __restrict__ h, int count, float* __restrict__ out4) {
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

// 1 block per row (256 threads) exact 2-pass softmax uncertainty kernel over VOCAB=262,144 FP32 logits.
// Writes out6[row*6 + 0..5] = {top1_prob, margin(top1-top2), entropy_bits, top1_logit, logit_rms, nan_inf_cnt}.
__global__ static void k_m5_xray_logit_stats(const float* __restrict__ logits, int V, float* __restrict__ out6) {
    __shared__ float s_m1[256];
    __shared__ float s_m2[256];
    __shared__ double s_a[256];
    __shared__ double s_b[256];
    __shared__ float s_bad[256];
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)blockIdx.x * (size_t)V;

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
        float* o = out6 + (size_t)blockIdx.x * (size_t)M5XrayState::BEH_LOGIT_FLOATS;
        o[0] = (float)top1_p;
        o[1] = (max2 > -1e37f) ? (max1 - max2) : 0.0f;
        o[2] = (float)h_bits;
        o[3] = max1;
        o[4] = (float)sqrt(tot_sq / (double)(V > 0 ? V : 1));
        o[5] = tot_bad;
    }
}

static inline void m5_xray_stamp_rec(Engine* e, int r, int b, int slot, cudaStream_t st) {
    if (M5_XRAY_UNLIKELY(e->xray.stamp == 4 && e->xray.stamp_dev[r] &&
                         e->xray.stamp_step < M5XrayState::STAMP_MAX_STEPS &&
                         b >= 0 && b < M5XrayState::MAX_BLOCKS)) {
        const size_t idx = (((size_t)e->xray.stamp_step * (size_t)e->xray.stamp_nc + (size_t)r) *
                            (size_t)M5XrayState::MAX_BLOCKS + (size_t)b) * (size_t)M5XrayState::STAMP_SLOTS + (size_t)slot;
        k_m5_stamp_gt<<<1, 1, 0, st>>>(e->xray.stamp_dev[r] + idx);
    }
}

static inline void m5_xray_beh_block(Engine* e, int r, int b, const float* streams, cudaStream_t st) {
    if (M5_XRAY_UNLIKELY(r == 0 && e->xray.beh_on && e->xray.beh_layer_dev[0] &&
                         b >= 0 && b < M5XrayState::MAX_BLOCKS)) {
        k_m5_xray_hstate_rms<<<1, 256, 0, st>>>(streams, NS * D,
                                                e->xray.beh_layer_dev[0] + (size_t)b * M5XrayState::BEH_LAYER_FLOATS);
    }
}

// Compute exact behavioral logit stats on host-assembled full VOCAB logits (mapped into GPU0 when beh_on=1).
static inline void m5_xray_beh_logits_host(Engine* e, int nrows) {
    if (M5_XRAY_UNLIKELY(e->xray.beh_on && e->xray.beh_logit_host && nrows > 0 && nrows <= VMAX)) {
        e->xray.beh_last_rows = nrows;
        for (int row = 0; row < nrows; row++) {
            const float* x = e->h_logits + (size_t)row * VOCAB;
            float m1 = -3.402823466e38f, m2 = -3.402823466e38f, bad = 0.0f;
            double sq = 0.0;
            for (int i = 0; i < VOCAB; i++) {
                const float v = x[i];
                if (!std::isfinite(v)) bad += 1.0f;
                else {
                    sq += (double)v * (double)v;
                    if (v > m1) { m2 = m1; m1 = v; }
                    else if (v > m2) { m2 = v; }
                }
            }
            double Z = 0.0, de = 0.0;
            for (int i = 0; i < VOCAB; i++) {
                const float v = x[i];
                if (std::isfinite(v)) {
                    const double d = (double)v - (double)m1;
                    const double ev = std::exp(d);
                    Z += ev;
                    de += d * ev;
                }
            }
            Z = std::max(Z, 1e-30);
            float* o = e->xray.beh_logit_host + (size_t)row * M5XrayState::BEH_LOGIT_FLOATS;
            o[0] = (float)(1.0 / Z);
            o[1] = (m2 > -1e37f) ? (m1 - m2) : 0.0f;
            o[2] = (float)std::max(0.0, (std::log(Z) - de / Z) * 1.4426950408889634);
            o[3] = m1;
            o[4] = (float)std::sqrt(sq / (double)VOCAB);
            o[5] = bad;
        }
    }
}

static void m5_xray_init_gpu(Engine* e) {
    e->xray.nblocks = e->nb_main;
    e->xray.init_from_env();
    const int R = e->R;
    if (e->xray.stamp == 4 && !e->xray.stamp_host) {
        e->xray.stamp_nc = R;
        const size_t nvals = (size_t)M5XrayState::STAMP_MAX_STEPS * (size_t)R *
                             (size_t)M5XrayState::MAX_BLOCKS * (size_t)M5XrayState::STAMP_SLOTS;
        if (cudaHostAlloc((void**)&e->xray.stamp_host, nvals * sizeof(uint64_t),
                          cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
            memset(e->xray.stamp_host, 0, nvals * sizeof(uint64_t));
            for (int r = 0; r < R; r++) {
                CK(cudaSetDevice(e->rk[r].dev));
                CK(cudaHostGetDevicePointer((void**)&e->xray.stamp_dev[r], e->xray.stamp_host, 0));
            }
        } else {
            cudaGetLastError();
            e->xray.stamp_host = nullptr;
            e->xray.stamp = 0;
        }
    }
    if (e->xray.beh_on && !e->xray.beh_layer_host) {
        const size_t lb = (size_t)M5XrayState::MAX_BLOCKS * M5XrayState::BEH_LAYER_FLOATS * sizeof(float);
        const size_t gb = (size_t)VMAX * M5XrayState::BEH_LOGIT_FLOATS * sizeof(float);
        if (cudaHostAlloc((void**)&e->xray.beh_layer_host, lb, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
            cudaHostAlloc((void**)&e->xray.beh_logit_host, gb, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
            memset(e->xray.beh_layer_host, 0, lb);
            memset(e->xray.beh_logit_host, 0, gb);
            CK(cudaSetDevice(e->rk[0].dev));
            CK(cudaHostGetDevicePointer((void**)&e->xray.beh_layer_dev[0], e->xray.beh_layer_host, 0));
            CK(cudaHostGetDevicePointer((void**)&e->xray.beh_logit_dev, e->xray.beh_logit_host, 0));
        } else {
            cudaGetLastError();
            if (e->xray.beh_layer_host) { cudaFreeHost(e->xray.beh_layer_host); e->xray.beh_layer_host = nullptr; }
            if (e->xray.beh_logit_host) { cudaFreeHost(e->xray.beh_logit_host); e->xray.beh_logit_host = nullptr; }
            e->xray.beh_on = false;
        }
    }
}

static void m5_xray_free_gpu(Engine* e) {
    e->xray.dump_stamps();
    e->xray.close_files();
    if (e->xray.stamp_host) { cudaFreeHost(e->xray.stamp_host); e->xray.stamp_host = nullptr; }
    if (e->xray.beh_layer_host) { cudaFreeHost(e->xray.beh_layer_host); e->xray.beh_layer_host = nullptr; }
    if (e->xray.beh_logit_host) { cudaFreeHost(e->xray.beh_logit_host); e->xray.beh_logit_host = nullptr; }
    for (int k = 0; k < M5XrayState::STAMP_MAX_CARDS; k++) {
        e->xray.stamp_dev[k] = nullptr;
        e->xray.beh_layer_dev[k] = nullptr;
    }
    e->xray.beh_logit_dev = nullptr;
}

#else

static inline void m5_xray_stamp_rec(Engine*, int, int, int, cudaStream_t) {}
static inline void m5_xray_beh_block(Engine*, int, int, const float*, cudaStream_t) {}
static inline void m5_xray_beh_logits_host(Engine*, int) {}
static inline void m5_xray_init_gpu(Engine*) {}
static inline void m5_xray_free_gpu(Engine*) {}

#endif
