#pragma once
// Qwen3.8-Flash-Next W8A16 X-Ray v2.1 GPU Kernels (100% Compile-Stripped when QFN_W8_XRAY_BUILD == 0!)
// Included inside engine.cu (namespace flash).
//
// Kernels (emitted ONLY when -DQE_QFN_W8_XRAY_BUILD=ON):
//   - k_qfn_stamp_gt          : %globaltimer barrier-anchored multi-GPU rank-skew stamping (FLASH_STAMP=4)
//   - k_qfn_xray_hstate_rms   : Per-layer post-FFN residual FP32 RMS / abs_max / NaN-Inf sentinel (FLASH_XRAY_BEH=1)
//   - k_qfn_xray_logit_stats  : Target head shard partial max1/max2/sum_exp/sum_p_logp/NaN-Inf (FLASH_XRAY_BEH=1)

#if QFN_W8_XRAY_BUILD

__global__ void k_qfn_stamp_gt(XrayStampRec* __restrict__ ring, uint32_t* __restrict__ idx_d,
                               uint32_t cap, uint32_t step, uint16_t site, uint16_t layer) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || !ring || !idx_d || cap == 0) return;
    uint64_t gt = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt));
    const uint32_t pos = atomicAdd(idx_d, 1u) % cap;
    ring[pos].gt_ns = gt;
    ring[pos].step = step;
    ring[pos].site = site;
    ring[pos].layer = layer;
}

__global__ void k_qfn_xray_hstate_rms(const float* __restrict__ R, int nfloats,
                                      XrayLayerBeh* __restrict__ out) {
    __shared__ float s_sq[8];
    __shared__ float s_am[8];
    __shared__ uint32_t s_nf[8];
    float sq = 0.f, am = 0.f;
    uint32_t nf = 0u;
    for (int i = threadIdx.x; i < nfloats; i += blockDim.x) {
        const float v = R[i];
        if (!isfinite(v)) {
            nf++;
        } else {
            const float av = fabsf(v);
            sq += v * v;
            am = fmaxf(am, av);
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, o);
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        nf += __shfl_xor_sync(0xffffffffu, nf, o);
    }
    if (lane == 0) { s_sq[warp] = sq; s_am[warp] = am; s_nf[warp] = nf; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tsq = 0.f, tam = 0.f;
        uint32_t tnf = 0u;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; w++) {
            tsq += s_sq[w];
            tam = fmaxf(tam, s_am[w]);
            tnf += s_nf[w];
        }
        out->sum_sq = tsq;
        out->abs_max = tam;
        out->nan_inf = tnf;
        out->count = (uint32_t)nfloats;
    }
}

// One block per row r in [0, m): computes this card's vocab slice [0, nv) partial statistics for exact TP aggregation.
__global__ void k_qfn_xray_logit_stats(const float* __restrict__ logits, int nv,
                                       XrayLogitRowPartial* __restrict__ out) {
    const int r = blockIdx.x;
    const float* row = logits + (size_t)r * nv;
    __shared__ float s_m1[8], s_m2[8];
    __shared__ double s_se[8], s_sp[8];
    __shared__ uint32_t s_nf[8];

    float m1 = -INFINITY, m2 = -INFINITY;
    uint32_t nf = 0u;
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        const float v = row[i];
        if (!isfinite(v)) {
            if (v != -INFINITY) nf++;
            continue;
        }
        if (v > m1) { m2 = m1; m1 = v; }
        else if (v > m2) { m2 = v; }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om1 = __shfl_xor_sync(0xffffffffu, m1, o);
        const float om2 = __shfl_xor_sync(0xffffffffu, m2, o);
        nf += __shfl_xor_sync(0xffffffffu, nf, o);
        float a = m1, b = m2;
        if (om1 > a) { b = fmaxf(a, om2); a = om1; }
        else if (om1 > b) { b = om1; }
        m1 = a; m2 = b;
    }
    if (lane == 0) { s_m1[warp] = m1; s_m2[warp] = m2; s_nf[warp] = nf; }
    __syncthreads();
    __shared__ float bm1, bm2;
    __shared__ uint32_t bnf;
    if (threadIdx.x == 0) {
        float a = -INFINITY, b = -INFINITY;
        uint32_t tnf = 0u;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; w++) {
            tnf += s_nf[w];
            if (s_m1[w] > a) { b = fmaxf(a, s_m2[w]); a = s_m1[w]; }
            else if (s_m1[w] > b) { b = s_m1[w]; }
        }
        bm1 = a; bm2 = b; bnf = tnf;
    }
    __syncthreads();

    const float mx = bm1;
    double se = 0.0, sp = 0.0;
    if (isfinite(mx)) {
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            const float v = row[i];
            if (!isfinite(v)) continue;
            const double d = (double)v - (double)mx;
            if (d > -40.0) {
                const double e = exp(d);
                se += e;
                sp += d * e;
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        se += __shfl_xor_sync(0xffffffffu, se, o);
        sp += __shfl_xor_sync(0xffffffffu, sp, o);
    }
    if (lane == 0) { s_se[warp] = se; s_sp[warp] = sp; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tse = 0.0, tsp = 0.0;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; w++) { tse += s_se[w]; tsp += s_sp[w]; }
        out[r].max1 = bm1;
        out[r].max2 = bm2;
        out[r].sum_exp = tse;
        out[r].sum_p_logp = tsp;
        out[r].nan_inf = bnf;
        out[r].count = (uint32_t)nv;
    }
}

// Host-side exact TP aggregation of per-rank XrayLogitRowPartial -> H(p) bits, top-1 prob, top1-top2 margin
inline void xray_aggregate_logits(const XrayLogitRowPartial* const* rank_parts, int ng, int m,
                                  double* out_H_bits, double* out_top1, double* out_margin, long* out_nf) {
    constexpr double kInvLn2 = 1.4426950408889634;
    long nf = 0;
    for (int r = 0; r < m && r < kQfnXrayMaxRows; r++) {
        float g1 = -INFINITY, g2 = -INFINITY;
        for (int g = 0; g < ng; g++) {
            if (!rank_parts[g]) continue;
            const auto& p = rank_parts[g][r];
            nf += (long)p.nan_inf;
            if (p.max1 > g1) { g2 = std::max(g1, p.max2); g1 = p.max1; }
            else if (p.max1 > g2) { g2 = p.max1; }
        }
        double Z = 0.0, S = 0.0;
        if (std::isfinite(g1)) {
            for (int g = 0; g < ng; g++) {
                if (!rank_parts[g]) continue;
                const auto& p = rank_parts[g][r];
                if (!std::isfinite(p.max1) || p.sum_exp <= 0.0) continue;
                const double delta = (double)p.max1 - (double)g1;
                if (delta > -40.0) {
                    const double scale = std::exp(delta);
                    // sum_i (v_i - g1) exp(v_i - g1) = scale * (sum_p_logp + delta * sum_exp)
                    Z += scale * p.sum_exp;
                    S += scale * (p.sum_p_logp + delta * p.sum_exp);
                }
            }
        }
        if (Z > 0.0 && std::isfinite(g1)) {
            // H(p) = ln(Z) - S / Z (nats) -> * (1/ln2) bits
            const double H_nats = std::max(0.0, std::log(Z) - S / Z);
            out_H_bits[r] = H_nats * kInvLn2;
            out_top1[r] = std::clamp(1.0 / Z, 0.0, 1.0);
            out_margin[r] = std::isfinite(g2) ? std::max(0.0, (double)g1 - (double)g2) : 0.0;
        } else {
            out_H_bits[r] = 0.0; out_top1[r] = 0.0; out_margin[r] = 0.0;
        }
    }
    if (out_nf) *out_nf = nf;
}

#endif  // QFN_W8_XRAY_BUILD
