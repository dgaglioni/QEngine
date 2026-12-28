// ---------------------------------------------------------------- [hy4-p3b] Hy4-flash DFly2 & Hy4.1-flash DFly2.1 drafter
// 5 dense MLA layers (NH=32, QLR=1024, KVW=576, INTER=9216, no iHC) reusing target KV from layers
// {25, 29, 33, 37, 41}.
//   - DFly2   (Hy4):   qw=6 [anchor, MASK x5], slot0 MTP fusion, 5-step hidden_correction (INTER=3072), conf_dim=3072
//   - DFly2.1 (Hy4.1): qw=7 [anchor, MASK x6], fuse012 MTP fusion, sample_from_anchor, batched lm_head +
//                      7-step rank-128 logit_correction (INTER=3072, slot_scale[7]), conf_dim=3200
constexpr int DFLY_NL = 5, DFLY_MAX_N = 7, DFLY_MAX_QW = 7, DFLY_MASK_ID = 120009;
constexpr int DFLY_INTER = 9216, DFLY_HC_INTER = 3072, DFLY_LC_RANK = 128;
constexpr int DFLY_LDSL = ITOPK + DFLY_MAX_QW;   // 2055 = history topk (2048) + up to 7-token causal query block
constexpr int DFLY_TARGETS[DFLY_NL] = {25, 29, 33, 37, 41};

// Build DFly2 causal reuse index rows out[DFLY_QW][DFLY_LDSL] (matches vLLM build_reuse_indices, local_window=0):
//   [0..ITOPK-1]: target_sel filtered to [0, anchor_pos) when use_target_sel != 0, else contiguous [0..anchor_pos-1]
//   [ITOPK..ITOPK+5]: causal query block positions anchor_pos .. anchor_pos + q (-1 above q)
__global__ void __launch_bounds__(256) k_dfly_build_sel(const int* __restrict__ target_sel, int anchor_pos,
                                                        int use_target_sel, int* __restrict__ out) {
    const int q = blockIdx.x;
    int* dst = out + (size_t)q * DFLY_LDSL;
    for (int j = threadIdx.x; j < DFLY_LDSL; j += blockDim.x) {
        if (j < ITOPK) {
            if (use_target_sel) {
                const int v = target_sel[j];
                dst[j] = (v >= 0 && v < anchor_pos) ? v : -1;
            } else {
                dst[j] = j < anchor_pos ? j : -1;
            }
        } else {
            const int off = j - ITOPK;
            dst[j] = off <= q ? (anchor_pos + off) : -1;
        }
    }
}

// [hy4-p4] Hybrid VRAM staging for host-RAM DSA KV (HY4_KV=ram):
//   - Direct bulk H2D/D2H for s + n <= KV_STAGE_ROWS (16384 rows = 18.9 MB/card)
//   - Lock-free GPU dedup + coalesced uint4 gather for indexed decode/verify (n <= MAXR, guaranteed
//     n * ITOPK <= KV_STAGE_ROWS, zero overflow, zero host sync) and >16K prefill mini-blocks (MS=128)
//   - Direct ITOPK-row gather + 6 scratch rows at [ITOPK..ITOPK+5] for DFly2 at any context up to 2M.
constexpr int KV_STAGE_ROWS = 16384;
constexpr int KV_HT_SIZE    = 65536;
constexpr int KV_HT_MASK    = KV_HT_SIZE - 1;
constexpr int KV_STAGE_MS   = 128;
static_assert((KVW * 2) % 16 == 0 && (KVW * 2) / 16 == 72, "k_kv_gather expects 72 uint4s per KV row");
static_assert(MAXR * ITOPK <= KV_STAGE_ROWS, "decode/verify selection must fit in KV_STAGE_ROWS");

__global__ void __launch_bounds__(256) k_kv_dedup_clear(int* __restrict__ ht_k, int* __restrict__ stat) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < KV_HT_SIZE) ht_k[t] = -1;
    if (t == 0) { stat[0] = 0; stat[1] = 0; }
}

__global__ void __launch_bounds__(256) k_kv_dedup_insert(
    const int* __restrict__ sel, int total,
    int* __restrict__ ht_k, int* __restrict__ ht_v,
    int* __restrict__ uniq, int* __restrict__ stat, int max_uniq) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int key = sel[t];
    if (key < 0 || stat[1]) return;
    unsigned h = ((unsigned)key * 2654435761u) & (unsigned)KV_HT_MASK;
    for (int p = 0; p < 256; p++) {
        const int cur = ht_k[h];
        if (cur == key) return;
        if (cur == -1) {
            const int old = atomicCAS(&ht_k[h], -1, key);
            if (old == key) return;
            if (old == -1) {
                const int slot = atomicAdd(&stat[0], 1);
                if (slot < max_uniq) {
                    uniq[slot] = key;
                    ht_v[h] = slot;
                } else {
                    atomicOr(&stat[1], 1);
                }
                return;
            }
        }
        h = (h + 1u) & (unsigned)KV_HT_MASK;
    }
    atomicOr(&stat[1], 1);
}

__global__ void __launch_bounds__(256) k_kv_dedup_remap(
    const int* __restrict__ sel, int total,
    const int* __restrict__ ht_k, const int* __restrict__ ht_v,
    int* __restrict__ out_sel) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int key = sel[t];
    if (key < 0) { out_sel[t] = -1; return; }
    unsigned h = ((unsigned)key * 2654435761u) & (unsigned)KV_HT_MASK;
    for (int p = 0; p < 256; p++) {
        if (ht_k[h] == key) { out_sel[t] = ht_v[h]; return; }
        h = (h + 1u) & (unsigned)KV_HT_MASK;
    }
    out_sel[t] = -1;
}

// Parameterized big-table KV dedup kernels (for zero-extra-VRAM chunk-level staging into pfs_ring[l&1] tail).
// Uses c.kv_stage (18 MiB) as temporary 1M-slot hash table (4 MiB ht_k + 4 MiB ht_v + 2 MiB uniq = 10 MiB <= 18 MiB).
constexpr int KV_BIG_HT_SIZE = 1048576;
constexpr int KV_BIG_HT_MASK = KV_BIG_HT_SIZE - 1;
constexpr int KV_BIG_MAX_UNIQ = 524288;
static_assert((size_t)(KV_BIG_HT_SIZE * 2 + KV_BIG_MAX_UNIQ) * 4 <= (size_t)KV_STAGE_ROWS * KVW * 2,
              "KV_BIG hash table + uniq must fit inside c.kv_stage");

__global__ void __launch_bounds__(256) k_kv_dedup_clear_big(int* __restrict__ ht_k, int* __restrict__ stat) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < KV_BIG_HT_SIZE) ht_k[t] = -1;
    if (t == 0) { stat[0] = 0; stat[1] = 0; }
}

__global__ void __launch_bounds__(256) k_kv_dedup_insert_big(
    const int* __restrict__ sel, int total,
    int* __restrict__ ht_k, int* __restrict__ ht_v,
    int* __restrict__ uniq, int* __restrict__ stat, int max_uniq) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int key = sel[t];
    if (key < 0 || stat[1]) return;
    unsigned h = ((unsigned)key * 2654435761u) & (unsigned)KV_BIG_HT_MASK;
    for (int p = 0; p < 512; p++) {
        const int cur = ht_k[h];
        if (cur == key) return;
        if (cur == -1) {
            const int old = atomicCAS(&ht_k[h], -1, key);
            if (old == key) return;
            if (old == -1) {
                const int slot = atomicAdd(&stat[0], 1);
                if (slot < max_uniq) {
                    uniq[slot] = key;
                    ht_v[h] = slot;
                } else {
                    atomicOr(&stat[1], 1);
                }
                return;
            }
        }
        h = (h + 1u) & (unsigned)KV_BIG_HT_MASK;
    }
    atomicOr(&stat[1], 1);
}

__global__ void __launch_bounds__(256) k_kv_dedup_remap_big_inplace(
    int* sel, int total,
    const int* __restrict__ ht_k, const int* __restrict__ ht_v) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int key = sel[t];
    if (key < 0) return;
    unsigned h = ((unsigned)key * 2654435761u) & (unsigned)KV_BIG_HT_MASK;
    for (int p = 0; p < 512; p++) {
        if (ht_k[h] == key) { sel[t] = ht_v[h]; return; }
        h = (h + 1u) & (unsigned)KV_BIG_HT_MASK;
    }
    sel[t] = -1;
}

__global__ void __launch_bounds__(96) k_kv_gather_dfly(
    const bf16* __restrict__ src_kvw, const int* __restrict__ target_sel,
    int anchor_pos, int use_target_sel, bf16* __restrict__ dst_stage) {
    const int j = blockIdx.x;
    const int row = use_target_sel ? target_sel[j] : j;
    if (row < 0 || row >= anchor_pos) return;
    const int t = threadIdx.x;
    if (t < 72) {
        const uint4* s = (const uint4*)(src_kvw + (size_t)row * KVW);
        uint4* d = (uint4*)(dst_stage + (size_t)j * KVW);
        d[t] = s[t];
    }
}

__global__ void __launch_bounds__(256) k_dfly_build_sel_staged(
    const int* __restrict__ target_sel, int anchor_pos, int use_target_sel, int* __restrict__ out) {
    const int q = blockIdx.x;
    int* dst = out + (size_t)q * DFLY_LDSL;
    for (int j = threadIdx.x; j < DFLY_LDSL; j += blockDim.x) {
        if (j < ITOPK) {
            const int v = use_target_sel ? target_sel[j] : j;
            dst[j] = (v >= 0 && v < anchor_pos) ? j : -1;
        } else {
            const int off = j - ITOPK;
            dst[j] = off <= q ? (ITOPK + off) : -1;
        }
    }
}

// MTP fusion residual: slot0 (g1 == g2 == nullptr) or fuse012 (DFly2.1: slots 0, 1, 2)
__global__ void k_dfly_fuse_012(float* __restrict__ h, const float* __restrict__ g0,
                                const float* __restrict__ g1, const float* __restrict__ g2,
                                const float* __restrict__ fused, int n) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < n) {
        const float f = fused[d];
        h[d] += g0[d] * f;
        if (g1) h[(size_t)n + d] += g1[d] * f;
        if (g2) h[(size_t)2 * n + d] += g2[d] * f;
    }
}

// DFly2.1 LogitCorrection per-slot scalar gate: low[0..127] *= slot_scale[step]
__global__ void __launch_bounds__(128) k_dfly_lc_scale(float* __restrict__ low,
                                                       const float* __restrict__ slot_scale, int step) {
    const int t = threadIdx.x;
    if (t < DFLY_LC_RANK) low[t] *= slot_scale[step];
}

// DFly2.1 rank-128 logit correction projection + residual add into base_logits[0..vr-1]:
//   logits[row] += dot(W[row][0..127], low[0..127])
// W is bf16 [vr][128]; 1 warp = 4 rows (8 threads/row x 16 bf16s = 128, coalesced 128B loads).
__global__ void __launch_bounds__(256) k_dfly_lc_out_add(const bf16* __restrict__ W, int vr,
                                                         const float* __restrict__ low,
                                                         float* __restrict__ logits) {
    __shared__ float s_low[DFLY_LC_RANK];
    const int tid = threadIdx.x;
    if (tid < DFLY_LC_RANK) s_low[tid] = low[tid];
    __syncthreads();

    const int lane = tid & 31;
    const int row = (blockIdx.x * 8 + (tid >> 5)) * 4 + (lane >> 3);
    const int l8 = lane & 7;
    const bool valid = (row < vr);
    float acc = 0.f;
    if (valid) {
        const uint4* wr = (const uint4*)(W + (size_t)row * DFLY_LC_RANK);
#pragma unroll
        for (int p = 0; p < 2; p++) {
            const uint4 v = wr[p * 8 + l8];
            const int k0 = p * 64 + l8 * 8;
            const bf162* b2 = (const bf162*)&v;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 f = __bfloat1622float2(b2[j]);
                acc += f.x * s_low[k0 + 2 * j] + f.y * s_low[k0 + 2 * j + 1];
            }
        }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (valid && l8 == 0) logits[row] += acc;
}

// Vocab-parallel partial summary per row (24 bytes): lets rank 0 compute exact global argmax & NLL
// across all ranks without moving full [m][V] logits over PCIe.
struct VocabPart {
    float max_v;
    float sum_exp;
    float tgt_v;
    int best_id;
    int has_tgt;
    int pad;
};

// [hy4-opt] Fused DFly2.1 rank-128 logit_correction out_proj + base_logits add + block-level argmax.
// Avoids writing & re-reading row_logits[vr] in DRAM and parallelizes argmax across 128 blocks.
// Stage 1: grid=DFLY_VPART_BLKS (128), block=256 (32 rows/iter, 8 threads/row) -> partial[128]
// Stage 2: k_vpart_merge<<<1, 128>>> -> final VocabPart with deterministic tie-breaking (lowest global id).
constexpr int DFLY_VPART_BLKS = 128;

__global__ void __launch_bounds__(256) k_dfly_lc_out_part(
    const bf16* __restrict__ W, int vr, int v0,
    const float* __restrict__ low, const float* __restrict__ base_logits,
    VocabPart* __restrict__ part_out) {
    __shared__ float s_low[DFLY_LC_RANK];
    __shared__ float s_bv[8];
    __shared__ int s_bi[8];
    const int tid = threadIdx.x;
    if (tid < DFLY_LC_RANK) s_low[tid] = low[tid];
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int l8 = lane & 7;
    const int local_r = warp * 4 + (lane >> 3);  // 0..31 within block

    float best = -INFINITY;
    int bid = v0 + vr;
    for (int base = blockIdx.x * 32; base < vr; base += gridDim.x * 32) {
        const int row = base + local_r;
        const bool valid = (row < vr);
        float acc = 0.f;
        if (valid) {
            const uint4* wr = (const uint4*)(W + (size_t)row * DFLY_LC_RANK);
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const uint4 v = wr[p * 8 + l8];
                const int k0 = p * 64 + l8 * 8;
                const bf162* b2 = (const bf162*)&v;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 f = __bfloat1622float2(b2[j]);
                    acc += f.x * s_low[k0 + 2 * j] + f.y * s_low[k0 + 2 * j + 1];
                }
            }
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (valid && l8 == 0) {
            const float val = base_logits[row] + acc;
            const int gid = v0 + row;
            if (val > best || (val == best && gid < bid)) {
                best = val;
                bid = gid;
            }
        }
    }
    // Warp-wide argmax across the 4 active lanes (0, 8, 16, 24)
#pragma unroll
    for (int o = 16; o >= 8; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bid, o);
        if (ov > best || (ov == best && oi < bid)) {
            best = ov;
            bid = oi;
        }
    }
    if (lane == 0) {
        s_bv[warp] = best;
        s_bi[warp] = bid;
    }
    __syncthreads();
    if (warp == 0) {
        float wb = (lane < 8) ? s_bv[lane] : -INFINITY;
        int wi = (lane < 8) ? s_bi[lane] : (1 << 30);
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wb, o);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wb || (ov == wb && oi < wi)) {
                wb = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            part_out[blockIdx.x] = VocabPart{wb, 0.f, 0.f, wi, 0, 0};
        }
    }
}

__global__ void __launch_bounds__(128) k_vpart_merge(const VocabPart* __restrict__ parts, int nparts,
                                                     VocabPart* __restrict__ out) {
    __shared__ float s_bv[4];
    __shared__ int s_bi[4];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    float best = (tid < nparts) ? parts[tid].max_v : -INFINITY;
    int bid = (tid < nparts) ? parts[tid].best_id : (1 << 30);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bid, o);
        if (ov > best || (ov == best && oi < bid)) {
            best = ov;
            bid = oi;
        }
    }
    if (lane == 0) {
        s_bv[warp] = best;
        s_bi[warp] = bid;
    }
    __syncthreads();
    if (warp == 0) {
        float wb = (lane < 4) ? s_bv[lane] : -INFINITY;
        int wi = (lane < 4) ? s_bi[lane] : (1 << 30);
#pragma unroll
        for (int o = 2; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wb, o);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wb || (ov == wb && oi < wi)) {
                wb = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            out[0] = VocabPart{wb, 0.f, 0.f, wi, 0, 0};
        }
    }
}

// Confidence head dot product: out[0] = dot(w[0..D-1], x[0..D-1]) + b[0]
__global__ void __launch_bounds__(256) k_dfly_conf(const float* __restrict__ w, const float* __restrict__ b,
                                                   const float* __restrict__ x, float* __restrict__ out) {
    __shared__ float red[8];
    const int t = threadIdx.x;
    float s = 0.f;
    for (int d = t; d < D; d += 256) s += w[d] * x[d];
    s = warp_sum(s);
    if ((t & 31) == 0) red[t >> 5] = s;
    __syncthreads();
    if (t < 32) {
        float tot = t < 8 ? red[t] : 0.f;
        tot = warp_sum(tot);
        if (t == 0) out[0] = tot + (b ? b[0] : 0.f);
    }
}

// DFly2.1 confidence head with logit correction:
//   out[0] = dot(w[0..D-1], h_row[0..D-1]) + dot(w[D..D+127], low[0..127]) + b[0]
__global__ void __launch_bounds__(256) k_dfly_conf_lc(const float* __restrict__ w, const float* __restrict__ b,
                                                      const float* __restrict__ h_row, const float* __restrict__ low,
                                                      float* __restrict__ out) {
    __shared__ float red[8];
    const int t = threadIdx.x;
    float s = 0.f;
    for (int d = t; d < D; d += 256) s += w[d] * h_row[d];
    if (t < DFLY_LC_RANK) s += w[D + t] * low[t];
    s = warp_sum(s);
    if ((t & 31) == 0) red[t >> 5] = s;
    __syncthreads();
    if (t < 32) {
        float tot = t < 8 ? red[t] : 0.f;
        tot = warp_sum(tot);
        if (t == 0) out[0] = tot + (b ? b[0] : 0.f);
    }
}

// Output head (bf16 [N][D] per card, R <= 8 rows) on tensor cores (mma.m16n8k16 bf16 -> fp32):
// a warp per 16 vocabulary rows over K = D, x rows staged as bf16 in dynamic shared memory.
template <int R>
__global__ void __launch_bounds__(256) k_head_mma(const bf16* __restrict__ W, int N, const float* __restrict__ x,
                                                  float* y, int ldy) {
    constexpr int K = D, SS = K / 32, U = 4, LD = K + 8;   // +8: bank spread of the x loads
    extern __shared__ __align__(16) bf16 xs[];             // [R][LD]
    for (int t = threadIdx.x; t < R * K; t += blockDim.x) {
        const int r = t / K, k = t % K;
        xs[r * LD + k] = __float2bfloat16(x[(size_t)r * K + k]);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const uint4* xg = (const uint4*)(xs + g * LD) + tq;
    for (int row0 = (blockIdx.x * 8 + warp) * 16; row0 < N; row0 += gridDim.x * 8 * 16) {
        const int ra = min(row0 + g, N - 1), rb = min(row0 + g + 8, N - 1);
        const uint4* wa = (const uint4*)(W + (size_t)ra * K) + tq;
        const uint4* wb = (const uint4*)(W + (size_t)rb * K) + tq;
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        for (int s0 = 0; s0 < SS; s0 += U) {
            uint4 A[U], B[U];
#pragma unroll
            for (int u = 0; u < U; u++) A[u] = wa[(s0 + u) * 4], B[u] = wb[(s0 + u) * 4];
#pragma unroll
            for (int u = 0; u < U; u++) {
                const uint4 xv = g < R ? xg[(s0 + u) * 4] : make_uint4(0, 0, 0, 0);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                             "{%0,%1,%2,%3};\n"
                             : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                             : "r"(A[u].x), "r"(B[u].x), "r"(A[u].y), "r"(B[u].y), "r"(xv.x), "r"(xv.y));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                             "{%0,%1,%2,%3};\n"
                             : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                             : "r"(A[u].z), "r"(B[u].z), "r"(A[u].w), "r"(B[u].w), "r"(xv.z), "r"(xv.w));
            }
        }
        const int n0 = 2 * tq, n1 = 2 * tq + 1;
        if (row0 + g < N) {
            if (n0 < R) y[(size_t)n0 * ldy + row0 + g] = c0;
            if (n1 < R) y[(size_t)n1 * ldy + row0 + g] = c1;
        }
        if (row0 + g + 8 < N) {
            if (n0 < R) y[(size_t)n0 * ldy + row0 + g + 8] = c2;
            if (n1 < R) y[(size_t)n1 * ldy + row0 + g + 8] = c3;
        }
    }
}
#ifndef HMMA_GRID
#define HMMA_GRID 82
#endif
template <int R>
inline void head_mma_launch(const bf16* W, int N, const float* x, float* y, int ldy, cudaStream_t st) {
    const size_t sm = (size_t)R * (D + 8) * 2;
    static thread_local int setdev[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    DCHECK(dev >= 0 && dev < 16, "head_mma: device %d", dev);
    if (!setdev[dev]) {
        DCK(cudaFuncSetAttribute(k_head_mma<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
        setdev[dev] = 1;
    }
    k_head_mma<R><<<HMMA_GRID, 256, sm, st>>>(W, N, x, y, ldy);
}

