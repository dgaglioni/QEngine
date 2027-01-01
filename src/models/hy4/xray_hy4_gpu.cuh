#pragma once
// Self-contained GPU kernels and mapped-host buffer lifecycle for Hy4 / Hy4.1-Flash telemetry:
//   1. Multi-GPU %globaltimer barrier-anchored rank skew (HY4_STAMP=4)
//   2. Behavioral & numerical health telemetry (HY4_XRAY_BEH=1):
//      - 42-layer post-FFN residual-stream RMS, peak abs_max & NaN/Inf sentinel (k_hy4_xray_hstate_rms)
//      - TP-native vocab-sharded target-logit Shannon entropy H(p), top-1 prob & top1-top2 margin
//        (k_hy4_xray_logit_stats_part merged exactly across all N GPUs on host -> zero full-vocab gather!)
//
// Zero hot-kernel bloat: lives completely outside core inference files; compiles to empty no-ops
// when -DHY4_XRAY_BUILD=0, and allocates/launches 0 bytes/kernels in production (HY4_XRAY=0).
// Included inside namespace hy4 by engine.cu.

#if HY4_XRAY_BUILD

__global__ static void k_hy4_stamp_gt(uint64_t* dst) {
    unsigned long long t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *dst = (uint64_t)t;
}

// Single-block (256 threads) reduction over row-0 HyperCloud hidden state h[0..HC*D-1] (12,288 FP32).
// Writes out4[4] = {rms, abs_max, mean, nan_inf_cnt} directly to mapped host memory.
__global__ static void k_hy4_xray_hstate_rms(const float* __restrict__ h, int count, float* __restrict__ out4) {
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
    s_sq[tid] = lsq; s_sum[tid] = lsum; s_amx[tid] = lamx; s_bad[tid] = lbad;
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

// Per-rank partial logit uncertainty kernel over local vocab shard vr (V/ngpu rows per block).
// Writes out8[row*8 + 0..7] = {m1, m2, Z_local, sum_d_exp_local, sum_sq_local, nan_inf_cnt, (float)vr, 0.f}.
// Merged exactly across all ngpu ranks on host with zero full-vocab gather!
__global__ static void k_hy4_xray_logit_stats_part(const float* __restrict__ logits, int vr, float* __restrict__ out8) {
    __shared__ float s_m1[256];
    __shared__ float s_m2[256];
    __shared__ double s_a[256];
    __shared__ double s_b[256];
    __shared__ float s_bad[256];
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)blockIdx.x * (size_t)vr;

    float m1 = -3.402823466e38f, m2 = -3.402823466e38f, bad = 0.0f;
    double lsq = 0.0;
    for (int i = tid; i < vr; i += 256) {
        const float v = row[i];
        if (!isfinite(v)) {
            bad += 1.0f;
        } else {
            lsq += (double)v * (double)v;
            if (v > m1) { m2 = m1; m1 = v; }
            else if (v > m2) { m2 = v; }
        }
    }
    s_m1[tid] = m1; s_m2[tid] = m2; s_a[tid] = lsq; s_bad[tid] = bad;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float a1 = s_m1[tid], a2 = s_m2[tid];
            const float b1 = s_m1[tid + off], b2 = s_m2[tid + off];
            if (a1 >= b1) { s_m1[tid] = a1; s_m2[tid] = fmaxf(a2, b1); }
            else          { s_m1[tid] = b1; s_m2[tid] = fmaxf(b2, a1); }
            s_a[tid] += s_a[tid + off];
            s_bad[tid] += s_bad[tid + off];
        }
        __syncthreads();
    }
    const float max1 = s_m1[0], max2 = s_m2[0];
    const double tot_sq = s_a[0];
    const float tot_bad = s_bad[0];
    __syncthreads();

    double lz = 0.0, lde = 0.0;
    for (int i = tid; i < vr; i += 256) {
        const float v = row[i];
        if (isfinite(v)) {
            const double d = (double)v - (double)max1;
            const double e = exp(d);
            lz += e;
            lde += d * e;
        }
    }
    s_a[tid] = lz; s_b[tid] = lde;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { s_a[tid] += s_a[tid + off]; s_b[tid] += s_b[tid + off]; }
        __syncthreads();
    }
    if (tid == 0) {
        float* o = out8 + (size_t)blockIdx.x * 8;
        o[0] = max1;
        o[1] = max2;
        o[2] = (float)s_a[0];
        o[3] = (float)s_b[0];
        o[4] = (float)tot_sq;
        o[5] = tot_bad;
        o[6] = (float)vr;
        o[7] = 0.0f;
    }
}

static inline void hy4_xray_gpu_ensure(Engine* E) {
    if (!E) return;
    const int ngpu = E->plan.ngpu;
    if (E->xray.stamp == 4 && !E->xray.stamp_host[0]) {
        E->xray.stamp_ngpu = ngpu;
        const size_t bytes = (size_t)Hy4XrayState::STAMP_MAX_STEPS * (size_t)ngpu * (size_t)NL *
                             (size_t)Hy4XrayState::STAMP_SLOTS * sizeof(uint64_t);
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(E->R[r].dev));
            DCK(cudaHostAlloc((void**)&E->xray.stamp_host[r], bytes, cudaHostAllocMapped | cudaHostAllocPortable));
            memset(E->xray.stamp_host[r], 0, bytes);
            DCK(cudaHostGetDevicePointer((void**)&E->xray.stamp_dev[r], E->xray.stamp_host[r], 0));
        }
        DCK(cudaSetDevice(E->R[0].dev));
    }
    if (E->xray.beh_on && !E->xray.beh_layer_host) {
        DCK(cudaSetDevice(E->R[0].dev));
        const size_t lb = (size_t)NL * (size_t)Hy4XrayState::BEH_LAYER_FLOATS * sizeof(float);
        DCK(cudaHostAlloc((void**)&E->xray.beh_layer_host, lb, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(E->xray.beh_layer_host, 0, lb);
        DCK(cudaHostGetDevicePointer((void**)&E->xray.beh_layer_dev, E->xray.beh_layer_host, 0));
        const size_t pb = (size_t)MAXR * 8 * sizeof(float);
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(E->R[r].dev));
            DCK(cudaHostAlloc((void**)&E->xray.beh_logit_part_h[r], pb, cudaHostAllocMapped | cudaHostAllocPortable));
            memset(E->xray.beh_logit_part_h[r], 0, pb);
            DCK(cudaHostGetDevicePointer((void**)&E->xray.beh_logit_part_d[r], E->xray.beh_logit_part_h[r], 0));
        }
        DCK(cudaSetDevice(E->R[0].dev));
    }
}

static inline void hy4_xray_gpu_destroy(Engine* E) {
    if (!E) return;
    E->xray.dump_stamps();
    E->xray.close_files();
    for (int r = 0; r < HY4_MAX_GPUS; r++) {
        if (E->xray.stamp_host[r]) { cudaFreeHost(E->xray.stamp_host[r]); E->xray.stamp_host[r] = nullptr; E->xray.stamp_dev[r] = nullptr; }
        if (E->xray.beh_logit_part_h[r]) { cudaFreeHost(E->xray.beh_logit_part_h[r]); E->xray.beh_logit_part_h[r] = nullptr; E->xray.beh_logit_part_d[r] = nullptr; }
    }
    if (E->xray.beh_layer_host) { cudaFreeHost(E->xray.beh_layer_host); E->xray.beh_layer_host = nullptr; E->xray.beh_layer_dev = nullptr; }
}

static inline void hy4_xray_stamp_rec(Engine* E, int rank, int l, int slot, cudaStream_t st) {
    if (HY4_XRAY_UNLIKELY(E->xray.stamp == 4 && E->xray.stamp_dev[rank] && E->xray.stamp_step < Hy4XrayState::STAMP_MAX_STEPS)) {
        const size_t idx = (((size_t)E->xray.stamp_step * (size_t)E->xray.stamp_ngpu + (size_t)rank) * (size_t)NL + (size_t)l) *
                           (size_t)Hy4XrayState::STAMP_SLOTS + (size_t)slot;
        k_hy4_stamp_gt<<<1, 1, 0, st>>>(E->xray.stamp_dev[rank] + idx);
    }
}

static inline void hy4_xray_beh_layer(Engine* E, int rank, int l, const float* h, cudaStream_t st) {
    if (HY4_XRAY_UNLIKELY(rank == 0 && E->xray.beh_on && E->xray.beh_layer_dev && l >= 0 && l < NL)) {
        k_hy4_xray_hstate_rms<<<1, 256, 0, st>>>(h, HC * D, E->xray.beh_layer_dev + (size_t)l * Hy4XrayState::BEH_LAYER_FLOATS);
    }
}

static inline void hy4_xray_beh_logits_rank(Engine* E, int rank, const float* d_logits, int vr, int m, cudaStream_t st) {
    if (HY4_XRAY_UNLIKELY(E->xray.beh_on && E->xray.beh_logit_part_d[rank] && m >= 1 && m <= MAXR)) {
        k_hy4_xray_logit_stats_part<<<m, 256, 0, st>>>(d_logits, vr, E->xray.beh_logit_part_d[rank]);
    }
}

// Merge per-rank partial logit stats across ngpu cards into exact global {top1_p, margin, H_bits, top1_l, rms, nan}
static inline void hy4_xray_beh_logits_merge(Engine* E, int m, float* out6) {
    if (!HY4_XRAY_UNLIKELY(E->xray.beh_on && out6 && m >= 1 && m <= MAXR)) return;
    const int ngpu = E->plan.ngpu;
    for (int r = 0; r < m; r++) {
        float g1 = -3.402823466e38f, g2 = -3.402823466e38f, bad = 0.0f;
        double sum_sq = 0.0;
        double tot_v = 0.0;
        for (int g = 0; g < ngpu; g++) {
            const float* p = E->xray.beh_logit_part_h[g] + (size_t)r * 8;
            const float a1 = p[0], a2 = p[1];
            if (a1 >= g1) { g2 = std::max(g1, a2); g1 = a1; }
            else          { g2 = std::max(g2, a1); }
            sum_sq += (double)p[4];
            bad += p[5];
            tot_v += (double)p[6];
        }
        double Z = 0.0, de = 0.0;
        for (int g = 0; g < ngpu; g++) {
            const float* p = E->xray.beh_logit_part_h[g] + (size_t)r * 8;
            const double shift = (double)p[0] - (double)g1;
            const double scale = std::exp(shift);
            const double zg = (double)p[2] * scale;
            Z += zg;
            de += ((double)p[3] + (double)p[2] * shift) * scale;
        }
        Z = std::max(Z, 1e-30);
        const double top1_p = 1.0 / Z;
        const double h_nats = std::log(Z) - (de / Z);
        const double h_bits = std::max(0.0, h_nats * 1.4426950408889634);
        float* o = out6 + (size_t)r * Hy4XrayState::BEH_LOGIT_FLOATS;
        o[0] = (float)top1_p;
        o[1] = (g2 > -1e37f) ? (g1 - g2) : 0.0f;
        o[2] = (float)h_bits;
        o[3] = g1;
        o[4] = (float)std::sqrt(sum_sq / std::max(1.0, tot_v));
        o[5] = bad;
    }
}

#else  // HY4_XRAY_BUILD == 0 (Complete compile-time stripping -> 0 B code, 0 B VRAM)

static inline void hy4_xray_gpu_ensure(Engine*) {}
static inline void hy4_xray_gpu_destroy(Engine*) {}
static inline void hy4_xray_stamp_rec(Engine*, int, int, int, cudaStream_t) {}
static inline void hy4_xray_beh_layer(Engine*, int, int, const float*, cudaStream_t) {}
static inline void hy4_xray_beh_logits_rank(Engine*, int, const float*, int, int, cudaStream_t) {}
static inline void hy4_xray_beh_logits_merge(Engine*, int, float*) {}

#endif
