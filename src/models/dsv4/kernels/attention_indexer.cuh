// DSV4 kernels: compressor and indexer (block scores, candidates, top-k).
// Holds: k_comp_pool2, k_idx_reduce, k_cand_blocks, k_cand_mask, g_topk_old, fkey, k_topk.
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after kernels/attention_prefill.cuh; not standalone.
// ---------------------------------------------------------------- compressor (ratio 2: pool groups of 2 tokens)

// kv, sc [m][512] (m even, rows 2g, 2g+1 = group g) -> lat [m/2][512] = sum_r softmax_r(sc) kv
__global__ void k_comp_pool2(const float* kv, const float* sc, int g, float* lat) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)g * HD) return;
    int gi = (int)(t / HD), d = (int)(t % HD);
    float s0 = sc[(size_t)(2 * gi) * HD + d], s1 = sc[(size_t)(2 * gi + 1) * HD + d];
    float mx = fmaxf(s0, s1);
    float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
    float den = e0 + e1;
    lat[t] = kv[(size_t)(2 * gi) * HD + d] * (e0 / den) + kv[(size_t)(2 * gi + 1) * HD + d] * (e1 / den);
}

// ---------------------------------------------------------------- indexer

// S [nb][32][T] (q.k), w [nb][32] -> score [nb][T] = sum_h relu(S) w_h, -inf where t >= vis(i) = (p + 1) / r
// [dsv4-rel2-p1b] j0: the first key of this tile of T keys (S [nb * IH][T], score columns j0 .. via the pointer)
__global__ void k_idx_reduce(const float* S, const float* w, int nb, int T, int pos0, int r, float* score, int lds,
                             int j0 = 0, const int* p_T = nullptr, const int* p_pos = nullptr) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)nb * T) return;
    int i = (int)(t / T), j = (int)(t % T);
    const int Tl = p_T ? *p_T : T;
    const int p0 = p_pos ? *p_pos : pos0;
    int vis = (p0 + i + 1) / r;
    if (j >= Tl || j0 + j >= vis) {   // [dsv4-pf5-idx] masked: S not read (the hoisted score GEMM stops at the block's visible count)
        score[(size_t)i * lds + j] = -INFINITY;
        return;
    }
    float s = 0.f;
    const float* Si = S + (size_t)i * IH * T + j;
    for (int h = 0; h < IH; h++) s += fmaxf(Si[(size_t)h * T], 0.f) * (w[i * IH + h] * 0.015625f);   // 128^-.5 32^-.5
    score[(size_t)i * lds + j] = s;
}
// candidate source (layer 20): block scores (max over 8), newest visible block pinned +inf -> bscore [nb][nbk]
__global__ void k_cand_blocks(const float* score, int lds, int nb, int T, int pos0, int r, float* bs, int nbk,
                              const int* p_T = nullptr, const int* p_pos = nullptr) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)nb * nbk) return;
    int i = (int)(t / nbk), b = (int)(t % nbk);
    const int Tl = p_T ? *p_T : T;
    const int p0 = p_pos ? *p_pos : pos0;
    const int nbk_l = (Tl + CAND_BS - 1) / CAND_BS;
    if (b >= nbk_l) {
        bs[t] = -INFINITY;
        return;
    }
    float m = -INFINITY;
    for (int j = b * CAND_BS; j < min(Tl, b * CAND_BS + CAND_BS); j++) m = fmaxf(m, score[(size_t)i * lds + j]);
    int vis = (p0 + i + 1) / r;
    int last = max((vis - 1) / CAND_BS, 0);
    bs[t] = b == last ? INFINITY : m;
}
// mask positions outside the selected candidate blocks: cand [nb][CAND_K] compact int32 block IDs
// Small-context fast path (nbk <= CAND_K = 2048): 256-byte shared bitset, 1 CTA per query row.
__global__ void k_cand_mask_ids_small(float* score, int lds, int nb, int T, const int* cand, int ldc) {
    __shared__ uint32_t bits[64];
    const int i = blockIdx.x, t = threadIdx.x;
    if (i >= nb) return;
    if (t < 64) bits[t] = 0u;
    __syncthreads();
    const int* ci = cand + (size_t)i * ldc;
    for (int j = t; j < ldc; j += blockDim.x) {
        const int b = ci[j];
        if (b >= 0 && b < 2048) atomicOr(&bits[b >> 5], 1u << (b & 31));
    }
    __syncthreads();
    float* si = score + (size_t)i * lds;
    for (int j = t; j < T; j += blockDim.x) {
        const int b = j / CAND_BS;
        if (b >= 2048 || !((bits[b >> 5] >> (b & 31)) & 1u)) si[j] = -INFINITY;
    }
}
// Debug fallback (DSV4_NOIDXC=1 with nbk > CAND_K): scatter compact int32 block IDs into 1-bit/block bitset then mask
__global__ void k_cand_bitset_fill(const int* cand, int ldc, int nb, uint32_t* bits, int ldb_u32, int nbk) {
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)nb * ldc) return;
    const int i = (int)(t / ldc), j = (int)(t % ldc);
    const int b = cand[(size_t)i * ldc + j];
    if (b >= 0 && b < nbk) atomicOr(&bits[(size_t)i * ldb_u32 + (b >> 5)], 1u << (b & 31));
}
__global__ void k_cand_mask_bits(float* score, int lds, int nb, int T, const uint32_t* bits, int ldb_u32, int nbk) {
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)nb * T) return;
    const int i = (int)(t / T), j = (int)(t % T);
    const int b = j / CAND_BS;
    if (b >= nbk || !((bits[(size_t)i * ldb_u32 + (b >> 5)] >> (b & 31)) & 1u)) score[(size_t)i * lds + j] = -INFINITY;
}

// top-k per row (deterministic): one block of 1024 threads per row; keys = order-preserving uint of the float;
// radix select of the k-th largest (4 passes x 8 bits), then a stable compaction (index order) of all > threshold
// plus the first equal ones. -inf entries are never taken (out = -1 for the rest). mode 1: out = selection mask
// (uint8 [T]) instead of indices.
#ifndef DSV4_TOPK_OLD_DEF
#define DSV4_TOPK_OLD_DEF
__device__ bool g_topk_old = true;   // R20: the R19 order (review r20 L1); never written since DSV4_IDXSKIP was removed
#endif
__device__ __forceinline__ uint32_t fkey(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// [dsv4-ctx1-cand] bmap (out mode): entry j of row i stands for key bmap[i][j / CAND_BS] * CAND_BS + j % CAND_BS (compact
// candidates; row stride T / CAND_BS). idx_order=true writes selected indices in strict ascending index order
// (bit-identical to mask + k_cand_list).
__global__ void __launch_bounds__(1024) k_topk(const float* sc, int lds, int T, int k, int* out, int ldo,
                                               uint8_t* mask, int ldm, const int* bmap = nullptr, bool idx_order = false,
                                               const int* p_k = nullptr) {
    __shared__ unsigned hist[256];
    __shared__ uint32_t pref_s, need_s;
    __shared__ int cnt_s[1024];
    const float* s = sc + (size_t)blockIdx.x * lds;
    const int t = threadIdx.x;
    const uint32_t NEG = fkey(-INFINITY);
    // count finite entries
    int nfin = 0;
    for (int j = t; j < T; j += 1024) nfin += fkey(s[j]) > NEG;
    cnt_s[t] = nfin;
    __syncthreads();
    for (int o = 512; o; o >>= 1) {
        if (t < o) cnt_s[t] += cnt_s[t + o];
        __syncthreads();
    }
    int total = cnt_s[0];
    __syncthreads();
    const int kl = p_k ? *p_k : k;
    int kk = min(kl, total);
    uint32_t thr = 0;   // take keys > thr and up to (kk - count(> thr)) keys == thr
    int need_eq = 0;
    // R20 [dsv4-r20-idxskip]: every finite entry taken (kk == total): all of them in index order (the threshold's equal
    // keys used to go last); the indexer's short-context skip writes this order without scores
    if (kk > 0 && kk == total && !g_topk_old) {
        thr = NEG;   // "> NEG" = finite, none "== thr" needed
    } else
    if (kk > 0) {
        if (t == 0) {
            pref_s = 0;
            need_s = kk;
        }
        __syncthreads();
        for (int pass = 0; pass < 4; pass++) {
            int sh = 24 - 8 * pass;
            for (int b = t; b < 256; b += 1024) hist[b] = 0;
            __syncthreads();
            uint32_t pref = pref_s;
            uint32_t pmask = pass == 0 ? 0u : (0xFFFFFFFFu << (sh + 8));
            for (int j = t; j < T; j += 1024) {
                uint32_t u = fkey(s[j]);
                if (u > NEG && (u & pmask) == pref) atomicAdd(&hist[(u >> sh) & 255], 1u);
            }
            __syncthreads();
            if (t == 0) {
                uint32_t need = need_s, acc = 0;
                int b = 255;
                for (; b > 0; b--) {
                    if (acc + hist[b] >= need) break;
                    acc += hist[b];
                }
                pref_s = pref | ((uint32_t)b << sh);
                need_s = need - acc;
            }
            __syncthreads();
        }
        thr = pref_s;
        need_eq = need_s;
    }
    // stable compaction: thread t owns the contiguous range [t * per, (t + 1) * per)
    int per = (T + 1023) / 1024;
    int j0 = t * per, j1 = min(T, j0 + per);
    int ngt = 0, neq = 0;
    if (kk > 0)
        for (int j = j0; j < j1; j++) {
            uint32_t u = fkey(s[j]);
            ngt += u > thr;
            neq += u == thr;
        }
    // exclusive scans of ngt and neq (two passes through cnt_s)
    __shared__ int base_gt[1024], base_eq[1024];
    cnt_s[t] = ngt;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        int v = t >= o ? cnt_s[t - o] : 0;
        __syncthreads();
        cnt_s[t] += v;
        __syncthreads();
    }
    base_gt[t] = cnt_s[t] - ngt;
    int ngt_all = cnt_s[1023];
    __syncthreads();
    cnt_s[t] = neq;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        int v = t >= o ? cnt_s[t - o] : 0;
        __syncthreads();
        cnt_s[t] += v;
        __syncthreads();
    }
    base_eq[t] = cnt_s[t] - neq;
    __syncthreads();
    if (mask) {
        uint8_t* mk = mask + (size_t)blockIdx.x * ldm;
        int e = base_eq[t];
        for (int j = j0; j < j1; j++) {
            uint32_t u = kk > 0 ? fkey(s[j]) : 0;
            uint8_t v = 0;
            if (kk > 0 && u > thr) v = 1;
            else if (kk > 0 && u == thr) v = e++ < need_eq;
            mk[j] = v;
        }
        return;
    }
    int* oi = out + (size_t)blockIdx.x * ldo;
    if (idx_order) {
        // Strict ascending index order (bit-identical to uint8 mask + k_cand_list)
        int ntake = 0, e0 = base_eq[t];
        if (kk > 0)
            for (int j = j0; j < j1; j++) {
                uint32_t u = fkey(s[j]);
                if (u > thr) ntake++;
                else if (u == thr) {
                    if (e0 < need_eq) ntake++;
                    e0++;
                }
            }
        cnt_s[t] = ntake;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            int v = t >= o ? cnt_s[t - o] : 0;
            __syncthreads();
            cnt_s[t] += v;
            __syncthreads();
        }
        int p = cnt_s[t] - ntake, e = base_eq[t];
        for (int j = j0; j < j1 && kk > 0; j++) {
            uint32_t u = fkey(s[j]);
            const int jo = bmap ? bmap[(size_t)blockIdx.x * (T / CAND_BS) + j / CAND_BS] * CAND_BS + j % CAND_BS : j;
            if (u > thr) oi[p++] = jo;
            else if (u == thr) {
                if (e < need_eq) oi[p++] = jo;
                e++;
            }
        }
        for (int j = kk + t; j < k; j += 1024) oi[j] = -1;
        return;
    }
    // order in the output: all "> thr" in index order, then the taken "== thr" in index order
    int g = base_gt[t], e = base_eq[t];
    for (int j = j0; j < j1 && kk > 0; j++) {
        uint32_t u = fkey(s[j]);
        const int jo = bmap ? bmap[(size_t)blockIdx.x * (T / CAND_BS) + j / CAND_BS] * CAND_BS + j % CAND_BS : j;
        if (u > thr) oi[g++] = jo;
        else if (u == thr) {
            if (e < need_eq) oi[ngt_all + e] = jo;
            e++;
        }
    }
    for (int j = kk + t; j < k; j += 1024) oi[j] = -1;
}

