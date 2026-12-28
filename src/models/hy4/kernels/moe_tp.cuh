// ---------------------------------------------------------------- [hy4-tp] N-GPU Tensor Parallel Kernels

// On-the-fly exact RoPE using FP64 (double) position * inv_freq -> FP64 sincos:
// maintains <1e-10 rad phase accuracy past 4M+ context (no FP32 angle truncation) while saving
// 537 MB/GPU at 1M and 2.15 GB/GPU at 4M context.
// When rope3 != nullptr ([n][3] int32), applies Hy4 interleaved 3D M-RoPE with mrope_section=[12, 10, 10]:
// pairs 0..29 cycle axes (T, H, W) = j % 3, and pairs 30..31 use T (axis 0).
__global__ void k_rope_otf(float* x, int ldx, int n, int nh, int hd, const double* __restrict__ inv_freq,
                           int pos0, int pstride, int inverse, const int* __restrict__ rope3 = nullptr) {
    const int i = blockIdx.x;
    const int* r3 = rope3 ? (rope3 + (size_t)i * 3) : nullptr;
    const double pd0 = (double)(pos0 + i * pstride);
    for (int t = threadIdx.x; t < nh * 32; t += blockDim.x) {
        const int h = t >> 5, j = t & 31;
        const double pd = r3 ? (double)r3[j < 30 ? (j % 3) : 0] : pd0;
        float* q = x + (size_t)i * ldx + (size_t)h * hd + (hd - RD) + 2 * j;
        double sd, cd;
        sincos(pd * inv_freq[j], &sd, &cd);
        const float c = (float)cd;
        const float s = inverse ? -(float)sd : (float)sd;
        const float a = q[0], b = q[1];
        q[0] = a * c - b * s;
        q[1] = a * s + b * c;
    }
}

// On-the-fly RoPE variant of k_hy4_idx_pool (FP64 phase exact past 4M+ context, zero RoPE table VRAM).
__global__ void __launch_bounds__(128) k_hy4_idx_pool_otf(
    const float* __restrict__ vg,
    const float* __restrict__ ape, const float* __restrict__ knorm,
    const double* __restrict__ inv_freq, int g0, bf16* __restrict__ x_ik,
    int rope_delta = 0, const int* __restrict__ rope3 = nullptr, int r3_base = 0, int r3_n = 0) {
    __shared__ float red[4];
    __shared__ float sh[IDIM];
    const int gi = blockIdx.x, g = g0 + gi, d = threadIdx.x;
    float vl[ICR], lg[ICR];
    float mx = -INFINITY;
#pragma unroll
    for (int r = 0; r < ICR; r++) {
        const size_t row_off = ((size_t)gi * ICR + r) * (2 * IDIM);
        vl[r] = vg[row_off + d];
        lg[r] = vg[row_off + IDIM + d] + ape[(size_t)r * IDIM + d];
        mx = fmaxf(mx, lg[r]);
    }
    float e[ICR], esum = 0.f;
#pragma unroll
    for (int r = 0; r < ICR; r++) {
        e[r] = expf(lg[r] - mx);
        esum += e[r];
    }
    float pooled = 0.f;
    const float inv_e = 1.f / esum;
#pragma unroll
    for (int r = 0; r < ICR; r++) pooled += vl[r] * (e[r] * inv_e);

    float ss = warp_sum(pooled * pooled);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float tot = d < 4 ? red[d] : 0.f;
        tot = warp_sum(tot);
        if (d == 0) red[0] = rsqrtf(tot / (float)IDIM + RMS_EPS);
    }
    __syncthreads();
    float y = __bfloat162float(__float2bfloat16_rn(pooled * red[0] * knorm[d]));
    sh[d] = y;
    __syncthreads();
    if (d >= IDIM - RD) {
        const int jj = (d - (IDIM - RD)) >> 1;
        const int d0 = d & ~1;
        const int gpos = g * ICR;
        const int r3i = gpos - r3_base;
        const double pd = (rope3 && r3i >= 0 && r3i < r3_n)
                              ? (double)rope3[(size_t)r3i * 3 + (jj < 30 ? (jj % 3) : 0)]
                              : (double)(gpos + rope_delta);
        double sd, cd;
        sincos(pd * inv_freq[jj], &sd, &cd);
        const float c = (float)cd, sn = (float)sd;
        const float a = sh[d0], b = sh[d0 + 1];
        y = (d & 1) ? (a * sn + b * c) : (a * c - b * sn);
    }
    x_ik[(size_t)g * IDIM + d] = __float2bfloat16_rn(y);
}

// Symmetric INT8 variant of k_hy4_idx_pool_otf: packs 128 signed int8s + f32 scale + 12B pad = 144 B/row
// (1.78x smaller VRAM/RAM/HBM than BF16, zero FP8, 0-bank-conflict smem stride for IMMA m16n8k32 scoring!).
__global__ void __launch_bounds__(128) k_hy4_idx_pool_otf_i8(
    const float* __restrict__ vg,
    const float* __restrict__ ape, const float* __restrict__ knorm,
    const double* __restrict__ inv_freq, int g0, uint8_t* __restrict__ x_ik_i8,
    int rope_delta = 0, const int* __restrict__ rope3 = nullptr, int r3_base = 0, int r3_n = 0) {
    __shared__ float red[4];
    __shared__ float sh[IDIM];
    const int gi = blockIdx.x, g = g0 + gi, d = threadIdx.x;
    float vl[ICR], lg[ICR];
    float mx = -INFINITY;
#pragma unroll
    for (int r = 0; r < ICR; r++) {
        const size_t row_off = ((size_t)gi * ICR + r) * (2 * IDIM);
        vl[r] = vg[row_off + d];
        lg[r] = vg[row_off + IDIM + d] + ape[(size_t)r * IDIM + d];
        mx = fmaxf(mx, lg[r]);
    }
    float e[ICR], esum = 0.f;
#pragma unroll
    for (int r = 0; r < ICR; r++) {
        e[r] = expf(lg[r] - mx);
        esum += e[r];
    }
    float pooled = 0.f;
    const float inv_e = 1.f / esum;
#pragma unroll
    for (int r = 0; r < ICR; r++) pooled += vl[r] * (e[r] * inv_e);

    float ss = warp_sum(pooled * pooled);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float tot = d < 4 ? red[d] : 0.f;
        tot = warp_sum(tot);
        if (d == 0) red[0] = rsqrtf(tot / (float)IDIM + RMS_EPS);
    }
    __syncthreads();
    float y = __bfloat162float(__float2bfloat16_rn(pooled * red[0] * knorm[d]));
    sh[d] = y;
    __syncthreads();
    if (d >= IDIM - RD) {
        const int jj = (d - (IDIM - RD)) >> 1;
        const int d0 = d & ~1;
        const int gpos = g * ICR;
        const int r3i = gpos - r3_base;
        const double pd = (rope3 && r3i >= 0 && r3i < r3_n)
                              ? (double)rope3[(size_t)r3i * 3 + (jj < 30 ? (jj % 3) : 0)]
                              : (double)(gpos + rope_delta);
        double sd, cd;
        sincos(pd * inv_freq[jj], &sd, &cd);
        const float c = (float)cd, sn = (float)sd;
        const float a = sh[d0], b = sh[d0 + 1];
        y = (d & 1) ? (a * sn + b * c) : (a * c - b * sn);
    }
    // 4 warps = 4 independent 32-dim groups (separates nope[0..31], nope[32..63], rope[64..95], rope[96..127]):
    // packs 128 signed int8s + 4 x f32 scales = 144 B/row with zero __syncthreads()!
    const int grp = d >> 5;
    const float grp_mx = warp_max(fabsf(y));
    const float sc = (grp_mx > 0.f) ? (grp_mx / 127.f) : 0.f;
    const float inv = (grp_mx > 0.f) ? (127.f / grp_mx) : 0.f;
    const int q = max(-127, min(127, __float2int_rn(y * inv)));
    uint8_t* dst = x_ik_i8 + (size_t)g * XIK_I8_ROW_BYTES;
    reinterpret_cast<int8_t*>(dst)[d] = (int8_t)q;
    if ((d & 31) == 0) reinterpret_cast<float*>(dst + IDIM)[grp] = sc;
}

// ---------------------------------------------------------------- Zero-FP8 Symmetric Q8 Host-RAM DSA KV (656 B/row)
// Layout (41 x uint4 = 656 B, 1.76x smaller than 1152 B BF16):
//   [0..511]:   512 signed int8 nope elements (8 groups of 64)
//   [512..527]: 8 BF16 scales (1 per 64-elem nope group)
//   [528..655]: 64 exact BF16 rope elements (untouched rotary phase)
constexpr int KVW_Q8_BYTES = HD + 16 + RD * 2;  // 512 + 16 + 128 = 656 B = 41 x uint4
static_assert(KVW_Q8_BYTES == 656 && (KVW_Q8_BYTES % 16) == 0, "KVW_Q8_BYTES");

__device__ __forceinline__ void kv_q8_unpack_lane72(const uint8_t* src_q8, bf16* dst_bf16, int col) {
    uint4* dp = reinterpret_cast<uint4*>(dst_bf16);
    if (col < 64) {
        const uint2 q8 = reinterpret_cast<const uint2*>(src_q8)[col];
        const float sc = __bfloat162float(reinterpret_cast<const bf16*>(src_q8 + HD)[col >> 3]);
        bf16 out[8];
        const int8_t* qb0 = reinterpret_cast<const int8_t*>(&q8.x);
        const int8_t* qb1 = reinterpret_cast<const int8_t*>(&q8.y);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            out[e]     = __float2bfloat16_rn((float)qb0[e] * sc);
            out[4 + e] = __float2bfloat16_rn((float)qb1[e] * sc);
        }
        dp[col] = *reinterpret_cast<const uint4*>(out);
    } else {
        dp[col] = reinterpret_cast<const uint4*>(src_q8 + HD + 16)[col - 64];
    }
}

// Pack BF16 KV [n][KVW] -> symmetric per-group-64 Q8 [n][656 B] in VRAM before Rank 0 D2H commit.
// Grid: n blocks, Block: 64 threads (8 groups x 8 threads/group, 0 smem, 0 __syncthreads).
__global__ void __launch_bounds__(64) k_kv_pack_q8(const bf16* __restrict__ src_bf16,
                                                   uint8_t* __restrict__ dst_q8, int n) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const int t = threadIdx.x;
    const int g = t >> 3;
    const int l8 = t & 7;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_bf16 + (size_t)r * KVW);
    uint8_t* drow = dst_q8 + (size_t)r * KVW_Q8_BYTES;
    const uint4 u = s4[t];
    const bf16* pb = reinterpret_cast<const bf16*>(&u);
    float v[8];
    float mx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        v[e] = __bfloat162float(pb[e]);
        mx = fmaxf(mx, fabsf(v[e]));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    const bf16 sc_bf = __float2bfloat16_rn(mx > 0.f ? (mx / 127.f) : 0.f);
    const float sc = __bfloat162float(sc_bf);
    const float inv = (sc > 0.f) ? (1.f / sc) : 0.f;
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int e = 0; e < 4; e++) {
        const int q0 = max(-127, min(127, __float2int_rn(v[e] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[4 + e] * inv)));
        w0 |= ((uint32_t)(q0 & 0xFF)) << (8 * e);
        w1 |= ((uint32_t)(q1 & 0xFF)) << (8 * e);
    }
    reinterpret_cast<uint2*>(drow)[t] = make_uint2(w0, w1);
    if (l8 == 0) reinterpret_cast<bf16*>(drow + HD)[g] = sc_bf;
    if (t < 8) reinterpret_cast<uint4*>(drow + HD + 16)[t] = s4[64 + t];
}

__global__ void __launch_bounds__(96) k_kv_copy_q8_to_bf16(
    const uint8_t* __restrict__ src_q8, bf16* __restrict__ dst_bf16, int nrows) {
    const int t = threadIdx.x;
    if (t >= 72) return;
    for (int r = blockIdx.x; r < nrows; r += gridDim.x) {
        kv_q8_unpack_lane72(src_q8 + (size_t)r * KVW_Q8_BYTES, dst_bf16 + (size_t)r * KVW, t);
    }
}

__global__ void __launch_bounds__(96) k_kv_gather_uniq_q8_tp(
    const uint8_t* __restrict__ src_kvw_q8, const bf16* __restrict__ kv_cur, int cur_s, int cur_n,
    const int* __restrict__ uniq, const int* __restrict__ stat, bf16* __restrict__ dst_stage,
    int max_rows = KV_STAGE_ROWS) {
    const int n_u = min(stat[0], max_rows);
    const int t = threadIdx.x;
    if (t >= 72) return;
    for (int j = blockIdx.x; j < n_u; j += gridDim.x) {
        const int row = uniq[j];
        bf16* dst_row = dst_stage + (size_t)j * KVW;
        if (row >= cur_s && row < cur_s + cur_n) {
            reinterpret_cast<uint4*>(dst_row)[t] =
                reinterpret_cast<const uint4*>(kv_cur + (size_t)(row - cur_s) * KVW)[t];
        } else {
            kv_q8_unpack_lane72(src_kvw_q8 + (size_t)row * KVW_Q8_BYTES, dst_row, t);
        }
    }
}

__global__ void __launch_bounds__(96) k_kv_gather_direct_q8_tp(
    const uint8_t* __restrict__ src_kvw_q8, const bf16* __restrict__ kv_cur, int cur_s, int cur_n,
    const int* __restrict__ sel, int nsel, bf16* __restrict__ dst_stage, int* __restrict__ out_sel) {
    const int t = threadIdx.x;
    for (int j = blockIdx.x; j < nsel; j += gridDim.x) {
        const int row = sel[j];
        if (t == 0) out_sel[j] = (row >= 0) ? j : -1;
        if (row >= 0 && t < 72) {
            bf16* dst_row = dst_stage + (size_t)j * KVW;
            if (row >= cur_s && row < cur_s + cur_n) {
                reinterpret_cast<uint4*>(dst_row)[t] =
                    reinterpret_cast<const uint4*>(kv_cur + (size_t)(row - cur_s) * KVW)[t];
            } else {
                kv_q8_unpack_lane72(src_kvw_q8 + (size_t)row * KVW_Q8_BYTES, dst_row, t);
            }
        }
    }
}

__global__ void __launch_bounds__(288) k_kv_dec_grp_gather_q8_tp(
    const uint8_t* __restrict__ src_kvw_q8, const bf16* __restrict__ kv_cur, int cur_s, int cur_n,
    int tail_lo, int tail_cnt,
    const int* __restrict__ uniq, const int* __restrict__ stat, bf16* __restrict__ dst_stage) {
    const int u_grp = stat[0];
    const int t = threadIdx.x;
    const int sub = t / 72;
    const int col = t % 72;
    for (int j = blockIdx.x; j < u_grp; j += gridDim.x) {
        const int row = uniq[j] * ICR + sub;
        bf16* dst_row = dst_stage + (size_t)(j * ICR + sub) * KVW;
        if (row >= cur_s && row < cur_s + cur_n) {
            reinterpret_cast<uint4*>(dst_row)[col] =
                reinterpret_cast<const uint4*>(kv_cur + (size_t)(row - cur_s) * KVW)[col];
        } else {
            kv_q8_unpack_lane72(src_kvw_q8 + (size_t)row * KVW_Q8_BYTES, dst_row, col);
        }
    }
    if (blockIdx.x < tail_cnt && t < 72) {
        const int row = tail_lo + blockIdx.x;
        bf16* dst_row = dst_stage + (size_t)(u_grp * ICR + blockIdx.x) * KVW;
        if (row >= cur_s && row < cur_s + cur_n) {
            reinterpret_cast<uint4*>(dst_row)[t] =
                reinterpret_cast<const uint4*>(kv_cur + (size_t)(row - cur_s) * KVW)[t];
        } else {
            kv_q8_unpack_lane72(src_kvw_q8 + (size_t)row * KVW_Q8_BYTES, dst_row, t);
        }
    }
}

__global__ void __launch_bounds__(96) k_kv_gather_dfly_q8(
    const uint8_t* __restrict__ src_kvw_q8, const int* __restrict__ target_sel,
    int anchor_pos, int use_target_sel, bf16* __restrict__ dst_stage) {
    const int j = blockIdx.x;
    const int row = use_target_sel ? target_sel[j] : j;
    if (row < 0 || row >= anchor_pos) return;
    const int t = threadIdx.x;
    if (t < 72) {
        kv_q8_unpack_lane72(src_kvw_q8 + (size_t)row * KVW_Q8_BYTES, dst_stage + (size_t)j * KVW, t);
    }
}

// Copy `prev` (<= WIN) history rows from an SWA ring buffer [ARING][KVW] into contiguous scratch dst[0..prev).
__global__ void k_swa_ring_in(const bf16* __restrict__ ring, int s, int prev, int kmask, bf16* __restrict__ dst) {
    const int r = blockIdx.x;
    if (r >= prev) return;
    const int src_row = (s - prev + r) & kmask;
    const uint4* sp = reinterpret_cast<const uint4*>(ring + (size_t)src_row * KVW);
    uint4* dp = reinterpret_cast<uint4*>(dst + (size_t)r * KVW);
    for (int i = threadIdx.x; i < KVW / 8; i += blockDim.x) dp[i] = sp[i];
}

// Race-free TP gather of unique KV rows into VRAM kv_stage (persistent grid):
//   - rows in [cur_s, cur_s + cur_n) are read from this rank's local VRAM `kv_cur`
//   - older rows < cur_s are read from shared pinned mapped host `src_kvw` (already committed in earlier steps)
__global__ void k_kv_gather_uniq_tp(
    const bf16* __restrict__ src_kvw, const bf16* __restrict__ kv_cur, int cur_s, int cur_n,
    const int* __restrict__ uniq, const int* __restrict__ stat, bf16* __restrict__ dst_stage,
    int max_rows = KV_STAGE_ROWS) {
    const int n_u = min(stat[0], max_rows);
    const int t = threadIdx.x;
    for (int j = blockIdx.x; j < n_u; j += gridDim.x) {
        const int row = uniq[j];
        const bf16* sbase = (row >= cur_s && row < cur_s + cur_n)
                                ? (kv_cur + (size_t)(row - cur_s) * KVW)
                                : (src_kvw + (size_t)row * KVW);
        const uint4* sp = reinterpret_cast<const uint4*>(sbase);
        uint4* dp = reinterpret_cast<uint4*>(dst_stage + (size_t)j * KVW);
        if (t < KVW / 8) dp[t] = sp[t];
    }
}

// [hy4-opt] Direct zero-dedup KV gather for single-token decode (m == 1: all <= ITOPK entries are already unique!).
__global__ void __launch_bounds__(96) k_kv_gather_direct_tp(
    const bf16* __restrict__ src_kvw, const bf16* __restrict__ kv_cur, int cur_s, int cur_n,
    const int* __restrict__ sel, int nsel, bf16* __restrict__ dst_stage, int* __restrict__ out_sel) {
    const int t = threadIdx.x;
    for (int j = blockIdx.x; j < nsel; j += gridDim.x) {
        const int row = sel[j];
        if (t == 0) out_sel[j] = (row >= 0) ? j : -1;
        if (row >= 0 && t < KVW / 8) {
            const bf16* sbase = (row >= cur_s && row < cur_s + cur_n)
                                    ? (kv_cur + (size_t)(row - cur_s) * KVW)
                                    : (src_kvw + (size_t)row * KVW);
            reinterpret_cast<uint4*>(dst_stage + (size_t)j * KVW)[t] =
                reinterpret_cast<const uint4*>(sbase)[t];
        }
    }
}

// [hy4-opt] Group-level KV dedup + 4-row contiguous burst gather for multi-token decode/verify (1 < m <= MAXR, s >= ITOPK).
// Deduplicates <= m * 511 <= 4088 group IDs in a 16K hash table (4x smaller clear, 4x fewer atomics, 0 overflow),
// then gathers 4 contiguous KV rows (4.6 KB PCIe burst) per unique group + <= 11 tail rows.
constexpr int KV_DEC_HT_SIZE = 16384;
constexpr int KV_DEC_HT_MASK = KV_DEC_HT_SIZE - 1;

__global__ void __launch_bounds__(256) k_kv_dec_grp_clear(int* __restrict__ ht_k, int* __restrict__ stat) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < KV_DEC_HT_SIZE) ht_k[t] = -1;
    if (t == 0) { stat[0] = 0; stat[1] = 0; }
}

__global__ void __launch_bounds__(256) k_kv_dec_grp_insert(
    const int* __restrict__ sel, int m,
    int* __restrict__ ht_k, int* __restrict__ ht_v,
    int* __restrict__ uniq, int* __restrict__ stat) {
    constexpr int NG = IGTOPK - 1;  // 511 history groups per row
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * NG) return;
    const int r = idx / NG, g = idx % NG;
    const int tok0 = sel[(size_t)r * ITOPK + g * ICR];
    if (tok0 < 0) return;
    const int key = tok0 >> 2;
    unsigned h = ((unsigned)key * 2654435761u) & (unsigned)KV_DEC_HT_MASK;
    for (int p = 0; p < 256; p++) {
        const int cur = ht_k[h];
        if (cur == key) return;
        if (cur == -1) {
            const int old = atomicCAS(&ht_k[h], -1, key);
            if (old == key) return;
            if (old == -1) {
                const int slot = atomicAdd(&stat[0], 1);
                uniq[slot] = key;
                ht_v[h] = slot;
                return;
            }
        }
        h = (h + 1u) & (unsigned)KV_DEC_HT_MASK;
    }
}

__global__ void __launch_bounds__(256) k_kv_dec_grp_remap(
    const int* __restrict__ sel, int m, int tail_lo,
    const int* __restrict__ ht_k, const int* __restrict__ ht_v,
    const int* __restrict__ stat, int* __restrict__ out_sel) {
    constexpr int NHIST = (IGTOPK - 1) * ICR;  // 2044
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * ITOPK) return;
    const int tok = sel[idx];
    if (tok < 0) { out_sel[idx] = -1; return; }
    const int col = idx % ITOPK;
    if (col >= NHIST) {
        out_sel[idx] = stat[0] * ICR + (tok - tail_lo);
        return;
    }
    const int key = tok >> 2;
    unsigned h = ((unsigned)key * 2654435761u) & (unsigned)KV_DEC_HT_MASK;
    for (int p = 0; p < 256; p++) {
        if (ht_k[h] == key) {
            out_sel[idx] = ht_v[h] * ICR + (tok & 3);
            return;
        }
        h = (h + 1u) & (unsigned)KV_DEC_HT_MASK;
    }
    out_sel[idx] = -1;
}

__global__ void __launch_bounds__(288) k_kv_dec_grp_gather_tp(
    const bf16* __restrict__ src_kvw, const bf16* __restrict__ kv_cur, int cur_s, int cur_n,
    int tail_lo, int tail_cnt,
    const int* __restrict__ uniq, const int* __restrict__ stat, bf16* __restrict__ dst_stage) {
    const int u_grp = stat[0];
    const int t = threadIdx.x;
    const int sub = t / 72;   // 0..3 (which of the 4 rows in the group)
    const int col = t % 72;   // 0..71 (uint4 index in KVW=576)
    for (int j = blockIdx.x; j < u_grp; j += gridDim.x) {
        const int row = uniq[j] * ICR + sub;
        const bf16* sbase = (row >= cur_s && row < cur_s + cur_n)
                                ? (kv_cur + (size_t)(row - cur_s) * KVW)
                                : (src_kvw + (size_t)row * KVW);
        reinterpret_cast<uint4*>(dst_stage + (size_t)(j * ICR + sub) * KVW)[col] =
            reinterpret_cast<const uint4*>(sbase)[col];
    }
    if (blockIdx.x < tail_cnt && t < 72) {
        const int row = tail_lo + blockIdx.x;
        const bf16* sbase = (row >= cur_s && row < cur_s + cur_n)
                                ? (kv_cur + (size_t)(row - cur_s) * KVW)
                                : (src_kvw + (size_t)row * KVW);
        reinterpret_cast<uint4*>(dst_stage + (size_t)(u_grp * ICR + blockIdx.x) * KVW)[t] =
            reinterpret_cast<const uint4*>(sbase)[t];
    }
}

// SM-based coalesced 16-byte copy from mapped host memory to VRAM (bypasses the single H2D DMA copy engine
// on GeForce GPUs so prefill c.st uploads never head-of-line block behind pfs_copy_layer on c.cp!).
__global__ void k_copy_bytes_sm(const void* __restrict__ src, void* __restrict__ dst, size_t nbytes) {
    const size_t n16 = nbytes >> 4;
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    uint4* dp = reinterpret_cast<uint4*>(dst);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16;
         i += (size_t)gridDim.x * blockDim.x) {
        dp[i] = sp[i];
    }
    const size_t tail = nbytes & 15;
    if (tail && blockIdx.x == 0 && threadIdx.x < tail) {
        const size_t off = n16 << 4;
        reinterpret_cast<uint8_t*>(dst)[off + threadIdx.x] =
            reinterpret_cast<const uint8_t*>(src)[off + threadIdx.x];
    }
}

inline void hy4_sm_h2d(const void* d_host_src, void* dst, size_t nbytes, cudaStream_t st) {
    if (nbytes == 0) return;
    const size_t n16 = (nbytes + 15) >> 4;
    const unsigned nb = (unsigned)std::min<size_t>(256, std::max<size_t>(1, (n16 + 255) / 256));
    k_copy_bytes_sm<<<nb, 256, 0, st>>>(d_host_src, dst, nbytes);
}

// SM-based coalesced 16-byte copy from mapped host KV to VRAM kv_stage for short-context decode
// (bypasses the single H2D copy engine so decode attention never head-of-line blocks behind c.cp admissions).
__global__ void k_kv_copy_bf16(const bf16* __restrict__ src, bf16* __restrict__ dst, size_t n_u4) {
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    uint4* dp = reinterpret_cast<uint4*>(dst);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_u4;
         i += (size_t)gridDim.x * blockDim.x) {
        dp[i] = sp[i];
    }
}

// Split-K BF16 GEMV using 16-byte uint4 loads (bf16x8 + dot8): 2x wider loads than k_gemv_f32k for BF16 weights.
template <int R, int KS>
__global__ void __launch_bounds__(256) k_gemv_bf16k(const bf16* __restrict__ W, int N, int K,
                                                    const float* __restrict__ x, int ldx, float* y, int ldy) {
    __shared__ float red[8][R];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (8 / KS) + w / KS, ks = w % KS;
    const int K8 = K >> 3, seg = (K8 + KS - 1) / KS, c0 = ks * seg, c1 = min(K8, c0 + seg);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    if (row < N) {
        const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * K);
        int c = c0 + lane;
        for (; c + 32 < c1; c += 64) {
            const uint4 v0 = wr[c], v1 = wr[c + 32];
            float w0[8], w1[8];
            bf16x8(v0, w0);
            bf16x8(v1, w1);
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float4* xp0 = reinterpret_cast<const float4*>(x + (size_t)r * ldx + (size_t)c * 8);
                const float4* xp1 = reinterpret_cast<const float4*>(x + (size_t)r * ldx + (size_t)(c + 32) * 8);
                acc[r] += dot8(w0, xp0[0], xp0[1]) + dot8(w1, xp1[0], xp1[1]);
            }
        }
        for (; c < c1; c += 32) {
            const uint4 v0 = wr[c];
            float w0[8];
            bf16x8(v0, w0);
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float4* xp0 = reinterpret_cast<const float4*>(x + (size_t)r * ldx + (size_t)c * 8);
                acc[r] += dot8(w0, xp0[0], xp0[1]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const float t = warp_sum(acc[r]);
        if (lane == 0) red[w][r] = t;
    }
    __syncthreads();
    if (row < N && ks == 0 && lane == 0) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            float s = red[w][r];
#pragma unroll
            for (int u = 1; u < KS; u++) s += red[w + u][r];
            y[(size_t)r * ldy + row] = s;
        }
    }
}

// Fused per-head V projection GEMV for decode / verify (R = 1..MAXR):
//   v[r][h][j] = sum_{k=0..HD-1} a_wv[h][j][k] * o[r][h][k]
// Replaces k_to_bf16s + cublasGemmStridedBatchedEx on decode with 16-byte uint4 loads (zero round-trip).
template <int R>
__global__ void __launch_bounds__(256) k_wv_gemv_bf16(const bf16* __restrict__ W_wv, int anh,
                                                      const float* __restrict__ o, float* __restrict__ v) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= anh * VD) return;
    const int h = row / VD;
    const uint4* wr = reinterpret_cast<const uint4*>(W_wv + (size_t)row * HD);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    // HD = 512 -> HD / 8 = 64 uint4s -> exactly 2 iterations per warp!
#pragma unroll
    for (int c = lane; c < HD / 8; c += 32) {
        const uint4 wv = wr[c];
        float wf[8];
        bf16x8(wv, wf);
#pragma unroll
        for (int r = 0; r < R; r++) {
            const float4* xp = reinterpret_cast<const float4*>(o + ((size_t)r * anh + h) * HD + c * 8);
            acc[r] += dot8(wf, xp[0], xp[1]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const float t = warp_sum(acc[r]);
        if (lane == 0) v[(size_t)r * anh * VD + row] = t;
    }
}

// [hy4-w4b] Deterministic R=1 cold-expert assignment matching Hy4CpuLane::run_layer.
__device__ __forceinline__ bool hy4_r1_on_cpu(
    int choice, int slot, const int* __restrict__ rids, const float* __restrict__ rw,
    const int* __restrict__ d_dslot, int cpu_pct) {
    if (slot >= 0 || cpu_pct <= 0) return false;
    if (cpu_pct >= 100) return true;
    int n_elig = 0, my_idx = 0;
    const int base = (choice / TOPK) * TOPK;
    for (int c = 0; c < TOPK; c++) {
        if (rw[base + c] == 0.f) continue;
        const int e = rids[base + c];
        if (e < 0 || e >= NE) continue;
        if (!d_dslot || d_dslot[e] < 0) {
            if (base + c == choice) my_idx = n_elig;
            n_elig++;
        }
    }
    const int quota = (n_elig * cpu_pct + 50) / 100;
    return my_idx < quota;
}

// TP-sliced W8A16 Gate+Up + clamped SwiGLU + router weight for decode (R = 1..MAXR unbatched).
// Grid: dim3(2 * inter_r / 16, R * TOPK), Block: 128 (4 warps).
__global__ void __launch_bounds__(128, 4) k_hy4_moe_gu_q8_tp(
    const int* __restrict__ rids, const float* __restrict__ rw, const int* __restrict__ d_dslot,
    const char* __restrict__ pool_base, const char* __restrict__ d_host_arena,
    int inter_r, size_t sl_bytes, size_t gu_s_off,
    const bf16* __restrict__ xl, bf16* __restrict__ act, int cpu_pct = 0,
    const int* __restrict__ d_cold_idx = nullptr) {
    constexpr int K = ELAT;
    constexpr int GROUPS = K >> 7;
    constexpr int NWARPS = 4;
    constexpr int GW = GROUPS / NWARPS;
    static_assert(GROUPS % NWARPS == 0, "ELAT groups must divide by 4 warps");

    const int r = blockIdx.x;
    const int choice = blockIdx.y;
    const int row = choice / TOPK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    const float wgt = rw[choice];
    if (wgt == 0.f) {
        if (warp == 0 && t == 0) act[(size_t)choice * inter_r + r * 8 + g] = __float2bfloat16(0.f);
        return;
    }

    const int e = rids[choice];
    const int slot = d_dslot ? d_dslot[e] : -1;
    if (hy4_r1_on_cpu(choice, slot, rids, rw, d_dslot, cpu_pct)) {
        if (warp == 0 && t == 0) act[(size_t)choice * inter_r + r * 8 + g] = __float2bfloat16(0.f);
        return;
    }
    const int cidx = (slot < 0 && d_cold_idx) ? d_cold_idx[e] : e;
    const char* slab = (slot >= 0) ? (pool_base + (size_t)slot * sl_bytes)
                                   : (d_host_arena + (size_t)cidx * sl_bytes);
    const uint4* qp = reinterpret_cast<const uint4*>(slab) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(slab + gu_s_off) + (size_t)r * GROUPS * 16;
    const int gb = warp * GW;

    uint4 wv[GW][4];
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
#pragma unroll
        for (int i = 0; i < 4; i++) wv[a2][i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
        sgv[a2][0] = __bfloat162float(sp[gi * 16 + g]);
        sgv[a2][1] = __bfloat162float(sp[gi * 16 + g + 8]);
    }

    const bool ok = (g == 0);
    const bf16* xr = xl + (size_t)row * K + 2 * t;
    float acc0 = 0.f, acc2 = 0.f;
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int st = 0; st < 2; st++) {
                const int k0 = gi * 128 + (2 * i + st) * 16;
                const uint32_t wa = (st ? wv[a2][i].z : wv[a2][i].x) ^ 0x80808080u;
                const uint32_t wb = (st ? wv[a2][i].w : wv[a2][i].y) ^ 0x80808080u;
                const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                       hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
            }
        acc0 += c[0] * sgv[a2][0];
        acc2 += c[2] * sgv[a2][1];
    }

    __shared__ float red[NWARPS][8][2];
    if (t == 0) {
        red[warp][g][0] = acc0;
        red[warp][g][1] = acc2;
    }
    __syncthreads();
    if (warp == 0 && t == 0) {
        float gv = red[0][g][0] + red[1][g][0] + red[2][g][0] + red[3][g][0];
        float uv = red[0][g][1] + red[1][g][1] + red[2][g][1] + red[3][g][1];
        gv = fminf(gv, CLAMP);
        uv = fminf(fmaxf(uv, -CLAMP), CLAMP);
        act[(size_t)choice * inter_r + r * 8 + g] = __float2bfloat16(wgt * (siluf_(gv) * uv));
    }
}

// TP-sliced expert-batched W8A16 Gate+Up + SwiGLU for multi-row verify (2 <= R <= MAXR).
// Grid: dim3(2 * inter_r / 16, R * TOPK), Block: 128 (4 warps).
__global__ void __launch_bounds__(128, 4) k_hy4_moe_gu_q8_b_tp(
    const int* __restrict__ nuniq, const int* __restrict__ uexp, const int* __restrict__ ucnt,
    const int* __restrict__ uchoice, const float* __restrict__ rw, const int* __restrict__ d_dslot,
    const char* __restrict__ pool_base, const char* __restrict__ d_host_arena,
    int inter_r, size_t sl_bytes, size_t gu_s_off,
    const bf16* __restrict__ xl, bf16* __restrict__ act, const uint8_t* __restrict__ u_cpu = nullptr,
    const int* __restrict__ d_cold_idx = nullptr) {
    constexpr int K = ELAT;
    constexpr int GROUPS = K >> 7;
    constexpr int NWARPS = 4;
    constexpr int GW = GROUPS / NWARPS;

    const int u = blockIdx.y;
    if (u >= *nuniq) return;
    if (u_cpu && u_cpu[u]) return;

    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    const int e = uexp[u];
    const int cnt = ucnt[u];
    const int* uch = uchoice + u * MAXR;

    const int slot = d_dslot ? d_dslot[e] : -1;
    const int cidx = (slot < 0 && d_cold_idx) ? d_cold_idx[e] : e;
    const char* slab = (slot >= 0) ? (pool_base + (size_t)slot * sl_bytes)
                                   : (d_host_arena + (size_t)cidx * sl_bytes);
    const uint4* qp = reinterpret_cast<const uint4*>(slab) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(slab + gu_s_off) + (size_t)r * GROUPS * 16;
    const int gb = warp * GW;

    uint4 wv[GW][4];
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
#pragma unroll
        for (int i = 0; i < 4; i++) wv[a2][i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
        sgv[a2][0] = __bfloat162float(sp[gi * 16 + g]);
        sgv[a2][1] = __bfloat162float(sp[gi * 16 + g + 8]);
    }

    const bool ok = (g < cnt);
    const int my_row = ok ? (uch[g] / TOPK) : 0;
    const bf16* xr = xl + (size_t)my_row * K + 2 * t;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int st = 0; st < 2; st++) {
                const int k0 = gi * 128 + (2 * i + st) * 16;
                const uint32_t wa = (st ? wv[a2][i].z : wv[a2][i].x) ^ 0x80808080u;
                const uint32_t wb = (st ? wv[a2][i].w : wv[a2][i].y) ^ 0x80808080u;
                const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                       hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
            }
        acc0 += c[0] * sgv[a2][0];
        acc1 += c[1] * sgv[a2][0];
        acc2 += c[2] * sgv[a2][1];
        acc3 += c[3] * sgv[a2][1];
    }

    __shared__ float red[NWARPS][MAXR][8][2];
    const int col0 = 2 * t, col1 = 2 * t + 1;
    if (col0 < cnt) {
        red[warp][col0][g][0] = acc0;
        red[warp][col0][g][1] = acc2;
    }
    if (col1 < cnt) {
        red[warp][col1][g][0] = acc1;
        red[warp][col1][g][1] = acc3;
    }
    __syncthreads();
    if (warp == 0) {
        if (col0 < cnt) {
            const int ch = uch[col0];
            float gv = red[0][col0][g][0] + red[1][col0][g][0] + red[2][col0][g][0] + red[3][col0][g][0];
            float uv = red[0][col0][g][1] + red[1][col0][g][1] + red[2][col0][g][1] + red[3][col0][g][1];
            gv = fminf(gv, CLAMP);
            uv = fminf(fmaxf(uv, -CLAMP), CLAMP);
            act[(size_t)ch * inter_r + r * 8 + g] = __float2bfloat16(rw[ch] * (siluf_(gv) * uv));
        }
        if (col1 < cnt) {
            const int ch = uch[col1];
            float gv = red[0][col1][g][0] + red[1][col1][g][0] + red[2][col1][g][0] + red[3][col1][g][0];
            float uv = red[0][col1][g][1] + red[1][col1][g][1] + red[2][col1][g][1] + red[3][col1][g][1];
            gv = fminf(gv, CLAMP);
            uv = fminf(fmaxf(uv, -CLAMP), CLAMP);
            act[(size_t)ch * inter_r + r * 8 + g] = __float2bfloat16(rw[ch] * (siluf_(gv) * uv));
        }
    }
}

// TP-sliced W8A16 Down projection for decode (R = 1..MAXR unbatched).
// Supports arbitrary `ng` in [1..12]; specialized compile-time paths for common divisors (1,2,3,4,6,12)
// and a general dynamic loop when NG_R == 0.
template <int NG_R, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 4) k_hy4_moe_dn_q8_tp(
    const int* __restrict__ rids, const float* __restrict__ rw, const int* __restrict__ d_dslot,
    const char* __restrict__ pool_base, const char* __restrict__ d_host_arena,
    int ng_rt, size_t sl_bytes, size_t dn_q_off, size_t dn_s_off,
    const bf16* __restrict__ act, float* __restrict__ ychoice, int cpu_pct = 0,
    const int* __restrict__ d_cold_idx = nullptr) {
    const int ng = NG_R > 0 ? NG_R : ng_rt;
    const int K = ng * 128;
    const int r = blockIdx.x;
    const int choice = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    if (rw[choice] == 0.f) {
        if (warp == 0 && t == 0) {
            ychoice[(size_t)choice * ELAT + r * 16 + g] = 0.f;
            ychoice[(size_t)choice * ELAT + r * 16 + g + 8] = 0.f;
        }
        return;
    }

    const int e = rids[choice];
    const int slot = d_dslot ? d_dslot[e] : -1;
    if (hy4_r1_on_cpu(choice, slot, rids, rw, d_dslot, cpu_pct)) {
        if (warp == 0 && t == 0) {
            ychoice[(size_t)choice * ELAT + r * 16 + g] = 0.f;
            ychoice[(size_t)choice * ELAT + r * 16 + g + 8] = 0.f;
        }
        return;
    }
    const int cidx = (slot < 0 && d_cold_idx) ? d_cold_idx[e] : e;
    const char* slab = (slot >= 0) ? (pool_base + (size_t)slot * sl_bytes)
                                   : (d_host_arena + (size_t)cidx * sl_bytes);
    const uint4* qp = reinterpret_cast<const uint4*>(slab + dn_q_off) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(slab + dn_s_off) + (size_t)r * ng * 16;

    const bool ok = (g == 0);
    const bf16* xr = act + (size_t)choice * K + 2 * t;
    float acc0 = 0.f, acc2 = 0.f;

    if constexpr (NG_R > 0) {
        constexpr int GW = NG_R / NWARPS;
        const int gb = warp * GW;
        uint4 wv[GW][4];
        float sgv[GW][2];
#pragma unroll
        for (int a2 = 0; a2 < GW; a2++) {
            const int gi = gb + a2;
#pragma unroll
            for (int i = 0; i < 4; i++) wv[a2][i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
            sgv[a2][0] = __bfloat162float(sp[gi * 16 + g]);
            sgv[a2][1] = __bfloat162float(sp[gi * 16 + g + 8]);
        }
#pragma unroll
        for (int a2 = 0; a2 < GW; a2++) {
            const int gi = gb + a2;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int st = 0; st < 2; st++) {
                    const int k0 = gi * 128 + (2 * i + st) * 16;
                    const uint32_t wa = (st ? wv[a2][i].z : wv[a2][i].x) ^ 0x80808080u;
                    const uint32_t wb = (st ? wv[a2][i].w : wv[a2][i].y) ^ 0x80808080u;
                    const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                           hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                    hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
                }
            acc0 += c[0] * sgv[a2][0];
            acc2 += c[2] * sgv[a2][1];
        }
    } else {
        for (int gi = warp; gi < ng; gi += NWARPS) {
            uint4 wv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) wv[i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
            const float s0 = __bfloat162float(sp[gi * 16 + g]);
            const float s1 = __bfloat162float(sp[gi * 16 + g + 8]);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int st = 0; st < 2; st++) {
                    const int k0 = gi * 128 + (2 * i + st) * 16;
                    const uint32_t wa = (st ? wv[i].z : wv[i].x) ^ 0x80808080u;
                    const uint32_t wb = (st ? wv[i].w : wv[i].y) ^ 0x80808080u;
                    const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                           hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                    hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
                }
            acc0 += c[0] * s0;
            acc2 += c[2] * s1;
        }
    }

    if constexpr (NWARPS == 1) {
        if (t == 0) {
            ychoice[(size_t)choice * ELAT + r * 16 + g] = acc0;
            ychoice[(size_t)choice * ELAT + r * 16 + g + 8] = acc2;
        }
    } else {
        __shared__ float red[NWARPS][8][2];
        if (t == 0) {
            red[warp][g][0] = acc0;
            red[warp][g][1] = acc2;
        }
        __syncthreads();
        if (warp == 0 && t == 0) {
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (int w = 0; w < NWARPS; w++) {
                s0 += red[w][g][0];
                s1 += red[w][g][1];
            }
            ychoice[(size_t)choice * ELAT + r * 16 + g] = s0;
            ychoice[(size_t)choice * ELAT + r * 16 + g + 8] = s1;
        }
    }
}

// TP-sliced expert-batched W8A16 Down projection for multi-row verify (2 <= R <= MAXR).
template <int NG_R, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 4) k_hy4_moe_dn_q8_b_tp(
    const int* __restrict__ nuniq, const int* __restrict__ uexp, const int* __restrict__ ucnt,
    const int* __restrict__ uchoice, const int* __restrict__ d_dslot,
    const char* __restrict__ pool_base, const char* __restrict__ d_host_arena,
    int ng_rt, size_t sl_bytes, size_t dn_q_off, size_t dn_s_off,
    const bf16* __restrict__ act, float* __restrict__ ychoice,
    const uint8_t* __restrict__ u_cpu = nullptr, const int* __restrict__ d_cold_idx = nullptr) {
    const int u = blockIdx.y;
    if (u >= *nuniq) return;

    const int ng = NG_R > 0 ? NG_R : ng_rt;
    const int K = ng * 128;
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    const int e = uexp[u];
    const int cnt = ucnt[u];
    const int* uch = uchoice + u * MAXR;

    if (u_cpu && u_cpu[u]) {
        if (warp == 0) {
            const int col0 = 2 * t, col1 = 2 * t + 1;
            if (col0 < cnt) {
                const int ch = uch[col0];
                ychoice[(size_t)ch * ELAT + r * 16 + g] = 0.f;
                ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = 0.f;
            }
            if (col1 < cnt) {
                const int ch = uch[col1];
                ychoice[(size_t)ch * ELAT + r * 16 + g] = 0.f;
                ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = 0.f;
            }
        }
        return;
    }

    const int slot = d_dslot ? d_dslot[e] : -1;
    const int cidx = (slot < 0 && d_cold_idx) ? d_cold_idx[e] : e;
    const char* slab = (slot >= 0) ? (pool_base + (size_t)slot * sl_bytes)
                                   : (d_host_arena + (size_t)cidx * sl_bytes);
    const uint4* qp = reinterpret_cast<const uint4*>(slab + dn_q_off) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(slab + dn_s_off) + (size_t)r * ng * 16;

    const bool ok = (g < cnt);
    const int my_ch = ok ? uch[g] : 0;
    const bf16* xr = act + (size_t)my_ch * K + 2 * t;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    if constexpr (NG_R > 0) {
        constexpr int GW = NG_R / NWARPS;
        const int gb = warp * GW;
        uint4 wv[GW][4];
        float sgv[GW][2];
#pragma unroll
        for (int a2 = 0; a2 < GW; a2++) {
            const int gi = gb + a2;
#pragma unroll
            for (int i = 0; i < 4; i++) wv[a2][i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
            sgv[a2][0] = __bfloat162float(sp[gi * 16 + g]);
            sgv[a2][1] = __bfloat162float(sp[gi * 16 + g + 8]);
        }
#pragma unroll
        for (int a2 = 0; a2 < GW; a2++) {
            const int gi = gb + a2;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int st = 0; st < 2; st++) {
                    const int k0 = gi * 128 + (2 * i + st) * 16;
                    const uint32_t wa = (st ? wv[a2][i].z : wv[a2][i].x) ^ 0x80808080u;
                    const uint32_t wb = (st ? wv[a2][i].w : wv[a2][i].y) ^ 0x80808080u;
                    const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                           hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                    hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
                }
            acc0 += c[0] * sgv[a2][0];
            acc1 += c[1] * sgv[a2][0];
            acc2 += c[2] * sgv[a2][1];
            acc3 += c[3] * sgv[a2][1];
        }
    } else {
        for (int gi = warp; gi < ng; gi += NWARPS) {
            uint4 wv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) wv[i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
            const float s0 = __bfloat162float(sp[gi * 16 + g]);
            const float s1 = __bfloat162float(sp[gi * 16 + g + 8]);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int st = 0; st < 2; st++) {
                    const int k0 = gi * 128 + (2 * i + st) * 16;
                    const uint32_t wa = (st ? wv[i].z : wv[i].x) ^ 0x80808080u;
                    const uint32_t wb = (st ? wv[i].w : wv[i].y) ^ 0x80808080u;
                    const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                           hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                    hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
                }
            acc0 += c[0] * s0;
            acc1 += c[1] * s0;
            acc2 += c[2] * s1;
            acc3 += c[3] * s1;
        }
    }

    const int col0 = 2 * t, col1 = 2 * t + 1;
    if constexpr (NWARPS == 1) {
        if (col0 < cnt) {
            const int ch = uch[col0];
            ychoice[(size_t)ch * ELAT + r * 16 + g] = acc0;
            ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = acc2;
        }
        if (col1 < cnt) {
            const int ch = uch[col1];
            ychoice[(size_t)ch * ELAT + r * 16 + g] = acc1;
            ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = acc3;
        }
    } else {
        __shared__ float red[NWARPS][MAXR][8][2];
        if (col0 < cnt) {
            red[warp][col0][g][0] = acc0;
            red[warp][col0][g][1] = acc2;
        }
        if (col1 < cnt) {
            red[warp][col1][g][0] = acc1;
            red[warp][col1][g][1] = acc3;
        }
        __syncthreads();
        if (warp == 0) {
            if (col0 < cnt) {
                const int ch = uch[col0];
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int w = 0; w < NWARPS; w++) { s0 += red[w][col0][g][0]; s1 += red[w][col0][g][1]; }
                ychoice[(size_t)ch * ELAT + r * 16 + g] = s0;
                ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = s1;
            }
            if (col1 < cnt) {
                const int ch = uch[col1];
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int w = 0; w < NWARPS; w++) { s0 += red[w][col1][g][0]; s1 += red[w][col1][g][1]; }
                ychoice[(size_t)ch * ELAT + r * 16 + g] = s0;
                ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = s1;
            }
        }
    }
}

inline void launch_hy4_moe_dn_q8_tp(
    int ng, int R, const int* rids, const float* rw, const int* d_dslot,
    const char* pool_base, const char* d_host_arena, size_t sl_bytes, size_t dn_q_off, size_t dn_s_off,
    const bf16* act, float* ychoice, cudaStream_t st, int cpu_pct = 0, const int* d_cold_idx = nullptr) {
    const dim3 grid(ELAT / 16, R * TOPK);
    switch (ng) {
        case 1:  k_hy4_moe_dn_q8_tp<1, 1><<<grid, 32, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        case 2:  k_hy4_moe_dn_q8_tp<2, 2><<<grid, 64, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        case 3:  k_hy4_moe_dn_q8_tp<3, 3><<<grid, 96, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        case 4:  k_hy4_moe_dn_q8_tp<4, 4><<<grid, 128, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        case 6:  k_hy4_moe_dn_q8_tp<6, 3><<<grid, 96, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        case 12: k_hy4_moe_dn_q8_tp<12, 4><<<grid, 128, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        default: k_hy4_moe_dn_q8_tp<0, 4><<<grid, 128, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
    }
}

inline void launch_hy4_moe_dn_q8_b_tp(
    int ng, int R, const int* nuniq, const int* uexp, const int* ucnt, const int* uchoice,
    const int* d_dslot, const char* pool_base, const char* d_host_arena,
    size_t sl_bytes, size_t dn_q_off, size_t dn_s_off,
    const bf16* act, float* ychoice, cudaStream_t st, const uint8_t* u_cpu = nullptr,
    const int* d_cold_idx = nullptr) {
    const dim3 grid(ELAT / 16, R * TOPK);
    switch (ng) {
        case 1:  k_hy4_moe_dn_q8_b_tp<1, 1><<<grid, 32, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        case 2:  k_hy4_moe_dn_q8_b_tp<2, 2><<<grid, 64, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        case 3:  k_hy4_moe_dn_q8_b_tp<3, 3><<<grid, 96, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        case 4:  k_hy4_moe_dn_q8_b_tp<4, 4><<<grid, 128, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        case 6:  k_hy4_moe_dn_q8_b_tp<6, 3><<<grid, 96, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        case 12: k_hy4_moe_dn_q8_b_tp<12, 4><<<grid, 128, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        default: k_hy4_moe_dn_q8_b_tp<0, 4><<<grid, 128, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
    }
}

