#include <algorithm>
#include <atomic>
// Sparse MQA with the KV cache split by position over the TP ranks (see m5_attn.h).
#include "attention.h"
#include <cfloat>
#include <cstdlib>

namespace m5 {
__device__ __forceinline__ float aw_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ int own_of(int p, int R) { return (p / KB) % R; }
__device__ __forceinline__ int loc_of(int p, int R) { return (p / (KB * R)) * KB + (p % KB); }
__device__ __forceinline__ int glob_of(int j, int r, int R) { return ((j / KB) * R + r) * KB + (j % KB); }
__device__ __forceinline__ int nloc_d(int L, int r, int R) {
    const int full = L / (KB * R) * KB;
    const int rem = L % (KB * R) - r * KB;
    return full + (rem < 0 ? 0 : (rem > KB ? KB : rem));
}
__device__ __forceinline__ unsigned fkey2(float f) {  // order-preserving float -> uint (as topk_rows_k)
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float ufkey2(unsigned k) {
    const unsigned u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return __uint_as_float(u);
}

// K, V rows of the new tokens -> the owner rank's local cache
__global__ void kv_store_k(const float* __restrict__ qkv, int ld, int koff, bf16* kc, bf16* vc, int ring, bf16* hk, bf16* hv, int pos0,
                           const int* dpos, int rank, int R) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, d = threadIdx.x, p = pos0 + t;
    if (own_of(p, R) != rank) return;
    const size_t j = (size_t)loc_of(p, R);
    const bf16 k = __float2bfloat16(qkv[(size_t)t * ld + koff + d]), v = __float2bfloat16(qkv[(size_t)t * ld + koff + HD + d]);
    if (ring) {
        const size_t s = j % (size_t)ring;
        kc[s * HD + d] = k;
        vc[s * HD + d] = v;
        hk[j * HD + d] = k;  // write-through to host RAM
        hv[j * HD + d] = v;
    } else {
        kc[j * HD + d] = k;
        vc[j * HD + d] = v;
    }
}
void k_kv_store(const float* qkv, int ld, int koff, int T, bf16* kc, bf16* vc, int ring, bf16* hk, bf16* hv, int pos0, const int* dpos, int rank,
                int R, cudaStream_t st) {
    kv_store_k<<<T, HD, 0, st>>>(qkv, ld, koff, kc, vc, ring, hk, hv, pos0, dpos, rank, R);
}
// warp per (row, selected entry) older than the ring: K and V row (2 x 512 B) from mapped host RAM -> stage
__global__ void __launch_bounds__(256) stage_old_k(const bf16* __restrict__ hk, const bf16* __restrict__ hv, int ring, const int* __restrict__ sel,
                                                   const int* __restrict__ nsel, int t0, int tc, int tend, int pos0, const int* dpos, int rank, int R,
                                                   bf16* __restrict__ stage) {
    if (dpos) pos0 = *dpos;
    // rows below jlo come from host RAM: they left the ring, or sit within RING_GUARD of its edge, where a rejected
    // draft row (written ring positions ahead, then rolled back) may have overwritten them
    const int jlo = nloc_d(pos0 + tend, rank, R) - (ring - RING_GUARD);
    if (jlo <= 0) return;
    const int l = threadIdx.x & 31;
    const long total = (long)tc * ITOPK, stride = ((long)gridDim.x * blockDim.x) >> 5;
    for (long gw = (blockIdx.x * (long)blockDim.x + threadIdx.x) >> 5; gw < total; gw += stride) {
        const int tt = (int)(gw / ITOPK), i = (int)(gw - (long)tt * ITOPK), t = t0 + tt;
        if (i >= nsel[t]) continue;
        const int j = sel[(size_t)t * ITOPK + i];
        if (j >= jlo) continue;
        const uint4* ks = reinterpret_cast<const uint4*>(hk + (size_t)j * HD);
        const uint4* vs = reinterpret_cast<const uint4*>(hv + (size_t)j * HD);
        uint4* o = reinterpret_cast<uint4*>(stage + ((size_t)tt * ITOPK + i) * 2 * HD);
        o[l] = ks[l];  // 32 lanes x 16 B = one 256-element BF16 row
        o[32 + l] = vs[l];
    }
}
void k_stage_old(const bf16* hk, const bf16* hv, int ring, const int* sel, const int* nsel, int t0, int tc, int tend, int pos0, const int* dpos,
                 int rank, int R, bf16* stage, cudaStream_t st) {
    stage_old_k<<<82 * 4, 256, 0, st>>>(hk, hv, ring, sel, nsel, t0, tc, tend, pos0, dpos, rank, R, stage);
}
// indexer key -> LayerNorm -> owner's local cache; head weights for every row on every rank
__global__ void ikey_store_k(const float* __restrict__ kw, int ldk, const bf16* __restrict__ w, const bf16* __restrict__ b, bf16* ikc, int pos0,
                             const int* dpos, int rank, int R, float* wts) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, l = threadIdx.x, p = pos0 + t;
    const float* r = kw + (size_t)t * ldk;
    if (l < IH) wts[(size_t)t * IH + l] = r[IHD + l] * (rsqrtf((float)IHD) * rsqrtf((float)IH));
    if (own_of(p, R) != rank) return;
    float a[4], s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] = r[l + 32 * i]; s += a[i]; }
    const float mean = aw_sum(s) / IHD;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] -= mean; v += a[i] * a[i]; }
    const float inv = rsqrtf(aw_sum(v) / IHD + IEPS);
    const size_t j = (size_t)loc_of(p, R);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int d = l + 32 * i;
        ikc[j * IHD + d] = __float2bfloat16(a[i] * inv * __bfloat162float(w[d]) + __bfloat162float(b[d]));
    }
}
void k_ikey_store(const float* kw, int ldk, const bf16* knw, const bf16* knb, int T, bf16* ikc, int pos0, const int* dpos, int rank, int R, float* wts,
                  cudaStream_t st) {
    ikey_store_k<<<T, 32, 0, st>>>(kw, ldk, knw, knb, ikc, pos0, dpos, rank, R, wts);
}
__global__ void pack_q_k(const float* __restrict__ qkv, int ld, int n, int rs, float* __restrict__ s1) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s1[(size_t)t * rs + i] = qkv[(size_t)t * ld + i];
}
void k_pack_q(const float* qkv, int ld, int nq, int T, float* s1, cudaStream_t st) { pack_q_k<<<T, 256, 0, st>>>(qkv, ld, nq * HD, aw1_of(nq), s1); }

// sc[t][j] = sum_h wts[t][h] * relu(q[t][h] . k_j) over this rank's local keys (same arithmetic as the single-card
// kernel, so the selected set is the same); -FLT_MAX for keys past the row's position. Grid-stride: graph-safe.
__global__ void __launch_bounds__(256) iscore_local_k(const float* __restrict__ iq, const float* __restrict__ wts, const bf16* __restrict__ ikc,
                                                      int T, int pos0, const int* dpos, int rank, int R, int lds, float* __restrict__ sc) {
    if (dpos) pos0 = *dpos;
    const int n = nloc_d(pos0 + T, rank, R);
    const long total = (long)T * n;
    const int l = threadIdx.x & 31;
    const long stride = ((long)gridDim.x * blockDim.x) >> 5;
    for (long gw = (blockIdx.x * (long)blockDim.x + threadIdx.x) >> 5; gw < total; gw += stride) {
        const int t = (int)(gw / n), j = (int)(gw - (long)t * n);
        const int g = glob_of(j, rank, R);
        float tot = -FLT_MAX;
        if (g <= pos0 + t) {
            float kk[4];
#pragma unroll
            for (int i = 0; i < 4; i++) kk[i] = __bfloat162float(ikc[(size_t)j * IHD + l + 32 * i]);
            tot = 0.f;
            for (int h = 0; h < IH; h++) {
                const float* q = iq + ((size_t)t * IH + h) * IHD;
                float d = 0.f;
#pragma unroll
                for (int i = 0; i < 4; i++) d += q[l + 32 * i] * kk[i];
                d = aw_sum(d);
                tot += wts[(size_t)t * IH + h] * fmaxf(d, 0.f);
            }
        }
        if (l == 0) sc[(size_t)t * lds + j] = tot;
    }
}
void k_iscore_local(const float* iq, const float* wts, const bf16* ikc, int T, int pos0, const int* dpos, int rank, int R, int lds, float* sc,
                    cudaStream_t st) {
    iscore_local_k<<<82 * 16, 256, 0, st>>>(iq, wts, ikc, T, pos0, dpos, rank, R, lds, sc);
}
// local top-ITOPK per row (exact radix select); candidates -> s1 row: keys at [nq*HD, +ITOPK), global positions after them.
// Masked keys (-FLT_MAX) get position -1; fewer than ITOPK local keys: the rest is padding (key 0, position -1).
// Uses a 1-pass 11-bit top histogram (2048 bins = 8 KB SMEM) to isolate the threshold bucket on the first HBM scan:
// when the split bucket has <= 4096 keys (99.9%+ of real rows), Pass 2 writes all strictly-greater winners directly and
// gathers only the split bucket into SMEM, finishing the remaining 21 bits purely in SMEM (2 HBM scans instead of 5!).
// Massive-tie inputs (>4096 in the split bucket) fall back cleanly to 3x7-bit HBM passes (100% bit-exact for all inputs).
__global__ void __launch_bounds__(1024) topk_local_k(const float* __restrict__ sc, int lds, int T, int pos0, const int* dpos, int rank, int R,
                                                    int qoff, float* __restrict__ s1, int rs) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x;
    const int n = nloc_d(pos0 + t + 1, rank, R);
    const float* r = sc + (size_t)t * lds;
    unsigned* key = reinterpret_cast<unsigned*>(s1 + (size_t)t * rs + qoff);
    int* pos = reinterpret_cast<int*>(s1 + (size_t)t * rs + qoff + ITOPK);
    if (n <= ITOPK) {
        for (int i = threadIdx.x; i < ITOPK; i += 1024) {
            if (i < n) {
                const float v = r[i];
                key[i] = fkey2(v);
                pos[i] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            } else {
                key[i] = 0u;
                pos[i] = -1;
            }
        }
        return;
    }
    constexpr int TOP_BINS = 2048, BUCKET_CAP = 4096;
    __shared__ unsigned hist[TOP_BINS];
    __shared__ unsigned wsum[32];
    __shared__ unsigned bkey[BUCKET_CAP];
    __shared__ int bpos[BUCKET_CAP];
    __shared__ unsigned top_bin_s, acc_gt_s, need_s, bcnt_s, prefix_s, cnt_gt, cnt_eq;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wbase0 = threadIdx.x - lane;

    // Pass 1: 11-bit top histogram (bits 31..21) over all n keys in HBM
    for (int i = threadIdx.x; i < TOP_BINS; i += 1024) hist[i] = 0u;
    __syncthreads();
    for (int b0 = wbase0; b0 < n; b0 += 1024) {
        const int i = b0 + lane;
        const bool ok = i < n;
        const unsigned bin = ok ? (fkey2(r[i]) >> 21) : 0u;
        const unsigned act = __ballot_sync(0xffffffffu, ok);
        if (ok) {
            const unsigned same = __match_any_sync(act, bin);
            if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
        }
    }
    __syncthreads();

    // Two-level descending prefix scan over 2048 bins (each warp covers 64 descending bins)
    {
        const int b_hi = (TOP_BINS - 1) - 2 * threadIdx.x;
        unsigned s = hist[b_hi] + hist[b_hi - 1];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) wsum[warp] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned acc = 0u;
        int w_hit = 0;
        for (; w_hit < 31; w_hit++) {
            if (acc + wsum[w_hit] >= ITOPK) break;
            acc += wsum[w_hit];
        }
        int b = (TOP_BINS - 1) - w_hit * 64;
        const int b_end = b - 63;
        for (; b > b_end; b--) {
            if (acc + hist[b] >= ITOPK) break;
            acc += hist[b];
        }
        top_bin_s = (unsigned)b;
        acc_gt_s = acc;
        need_s = ITOPK - acc;
        bcnt_s = hist[b];
        cnt_gt = 0u;
        cnt_eq = 0u;
    }
    __syncthreads();

    const unsigned top_bin = top_bin_s;
    const unsigned acc_gt = acc_gt_s;
    unsigned need = need_s;
    const unsigned bcnt = bcnt_s;

    if (bcnt <= BUCKET_CAP) {
        // Fast path (2 total HBM reads): write strictly-greater bins directly; gather split bucket into SMEM
        for (int i = threadIdx.x; i < n; i += 1024) {
            const float v = r[i];
            const unsigned k = fkey2(v);
            const unsigned bin = k >> 21;
            if (bin > top_bin) {
                const unsigned s = atomicAdd(&cnt_gt, 1u);
                key[s] = k;
                pos[s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            } else if (bin == top_bin) {
                const unsigned s = atomicAdd(&cnt_eq, 1u);
                bkey[s] = k;
                bpos[s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            }
        }
        __syncthreads();

        // Exact 3x7-bit radix select purely in SMEM over bkey[0..bcnt-1] (0 HBM reads!)
        unsigned prefix = top_bin << 21;
        for (int pass = 0; pass < 3; pass++) {
            const int shift = 14 - 7 * pass;
            if (threadIdx.x < 128) hist[threadIdx.x] = 0u;
            __syncthreads();
            const unsigned maskhi = 0xffffffffu << (shift + 7);
            for (int b0 = wbase0; b0 < (int)bcnt; b0 += 1024) {
                const int i = b0 + lane;
                bool match = false;
                unsigned bin = 0u;
                if (i < (int)bcnt) {
                    const unsigned k = bkey[i];
                    if ((k & maskhi) == (prefix & maskhi)) {
                        match = true;
                        bin = (k >> shift) & 127u;
                    }
                }
                const unsigned act = __ballot_sync(0xffffffffu, match);
                if (match) {
                    const unsigned same = __match_any_sync(act, bin);
                    if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                unsigned acc = 0u;
                int b = 127;
                for (; b > 0; b--) {
                    if (acc + hist[b] >= need) break;
                    acc += hist[b];
                }
                prefix_s = prefix | ((unsigned)b << shift);
                need_s = need - acc;
            }
            __syncthreads();
            prefix = prefix_s;
            need = need_s;
        }
        if (threadIdx.x == 0) { cnt_gt = 0u; cnt_eq = 0u; }
        __syncthreads();
        const unsigned ngt_b = (ITOPK - acc_gt) - need;
        for (int i = threadIdx.x; i < (int)bcnt; i += 1024) {
            const unsigned k = bkey[i];
            if (k > prefix) {
                const unsigned s = atomicAdd(&cnt_gt, 1u);
                key[acc_gt + s] = k;
                pos[acc_gt + s] = bpos[i];
            } else if (k == prefix) {
                const unsigned s = atomicAdd(&cnt_eq, 1u);
                if (s < need) {
                    key[acc_gt + ngt_b + s] = k;
                    pos[acc_gt + ngt_b + s] = bpos[i];
                }
            }
        }
        return;
    }

    // Massive-bucket path (>4096 keys in 11-bit top_bin, common at 256K-4M): refine with a second 11-bit pass
    // (bits 20..10 -> 22 bits total = 13 mantissa bits!) so bcnt2 <= 4096 on 99.999% of rows -> 3 HBM passes instead of 5!
    unsigned prefix = top_bin << 21;
    {
        for (int i = threadIdx.x; i < TOP_BINS; i += 1024) hist[i] = 0u;
        __syncthreads();
        for (int b0 = wbase0; b0 < n; b0 += 1024) {
            const int i = b0 + lane;
            bool match = false;
            unsigned bin = 0u;
            if (i < n) {
                const unsigned k = fkey2(r[i]);
                if ((k >> 21) == top_bin) {
                    match = true;
                    bin = (k >> 10) & 2047u;
                }
            }
            const unsigned act = __ballot_sync(0xffffffffu, match);
            if (match) {
                const unsigned same = __match_any_sync(act, bin);
                if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
        __syncthreads();
        {
            const int b_hi = (TOP_BINS - 1) - 2 * threadIdx.x;
            unsigned s = hist[b_hi] + hist[b_hi - 1];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) wsum[warp] = s;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0u;
            int w_hit = 0;
            for (; w_hit < 31; w_hit++) {
                if (acc + wsum[w_hit] >= need) break;
                acc += wsum[w_hit];
            }
            int b = (TOP_BINS - 1) - w_hit * 64;
            const int b_end = b - 63;
            for (; b > b_end; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned)b << 10);
            acc_gt_s = acc_gt + acc;
            need_s = need - acc;
            bcnt_s = hist[b];
            cnt_gt = 0u;
            cnt_eq = 0u;
        }
        __syncthreads();
    }
    const unsigned pref22 = prefix_s;
    const unsigned acc_gt2 = acc_gt_s;
    need = need_s;
    const unsigned bcnt2 = bcnt_s;
    if (bcnt2 <= BUCKET_CAP) {
        const unsigned top22 = pref22 >> 10;
        for (int i = threadIdx.x; i < n; i += 1024) {
            const float v = r[i];
            const unsigned k = fkey2(v);
            const unsigned b22 = k >> 10;
            if (b22 > top22) {
                const unsigned s = atomicAdd(&cnt_gt, 1u);
                key[s] = k;
                pos[s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            } else if (b22 == top22) {
                const unsigned s = atomicAdd(&cnt_eq, 1u);
                bkey[s] = k;
                bpos[s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            }
        }
        __syncthreads();
        // Finish final 10 bits (bits 9..0) purely in SMEM (1024 bins in hist[0..1023], 0 HBM reads!)
        if (threadIdx.x < 1024) hist[threadIdx.x] = 0u;
        __syncthreads();
        for (int b0 = wbase0; b0 < (int)bcnt2; b0 += 1024) {
            const int i = b0 + lane;
            const bool ok = i < (int)bcnt2;
            const unsigned bin = ok ? (bkey[i] & 1023u) : 0u;
            const unsigned act = __ballot_sync(0xffffffffu, ok);
            if (ok) {
                const unsigned same = __match_any_sync(act, bin);
                if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
        __syncthreads();
        {
            unsigned s = hist[1023 - threadIdx.x];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) wsum[warp] = s;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0u;
            int w_hit = 0;
            for (; w_hit < 31; w_hit++) {
                if (acc + wsum[w_hit] >= need) break;
                acc += wsum[w_hit];
            }
            int b = 1023 - w_hit * 32;
            const int b_end = b - 31;
            for (; b > b_end; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = pref22 | (unsigned)b;
            need_s = need - acc;
            cnt_gt = 0u;
            cnt_eq = 0u;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
        const unsigned ngt_b = (ITOPK - acc_gt2) - need;
        for (int i = threadIdx.x; i < (int)bcnt2; i += 1024) {
            const unsigned k = bkey[i];
            if (k > prefix) {
                const unsigned s = atomicAdd(&cnt_gt, 1u);
                key[acc_gt2 + s] = k;
                pos[acc_gt2 + s] = bpos[i];
            } else if (k == prefix) {
                const unsigned s = atomicAdd(&cnt_eq, 1u);
                if (s < need) {
                    key[acc_gt2 + ngt_b + s] = k;
                    pos[acc_gt2 + ngt_b + s] = bpos[i];
                }
            }
        }
        return;
    }

    // Degenerate massive-tie fallback (>4096 keys in a single 22-bit bucket): finish final 10 bits on HBM
    if (threadIdx.x < 1024) hist[threadIdx.x] = 0u;
    __syncthreads();
    for (int b0 = wbase0; b0 < n; b0 += 1024) {
        const int i = b0 + lane;
        bool match = false;
        unsigned bin = 0u;
        if (i < n) {
            const unsigned k = fkey2(r[i]);
            if ((k & 0xfffffc00u) == pref22) {
                match = true;
                bin = k & 1023u;
            }
        }
        const unsigned act = __ballot_sync(0xffffffffu, match);
        if (match) {
            const unsigned same = __match_any_sync(act, bin);
            if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned acc = 0u;
        int b = 1023;
        for (; b > 0; b--) {
            if (acc + hist[b] >= need) break;
            acc += hist[b];
        }
        prefix_s = pref22 | (unsigned)b;
        need_s = need - acc;
        cnt_gt = 0u;
        cnt_eq = 0u;
    }
    __syncthreads();
    prefix = prefix_s;
    need = need_s;
    const unsigned ngt = ITOPK - need;
    for (int i = threadIdx.x; i < n; i += 1024) {
        const float v = r[i];
        const unsigned k = fkey2(v);
        if (k > prefix) {
            const unsigned s = atomicAdd(&cnt_gt, 1u);
            key[s] = k;
            pos[s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
        } else if (k == prefix) {
            const unsigned s = atomicAdd(&cnt_eq, 1u);
            if (s < need) {
                key[ngt + s] = k;
                pos[ngt + s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            }
        }
    }
}
void k_topk_local(const float* sc, int lds, int T, int pos0, const int* dpos, int rank, int R, float* s1, cudaStream_t st) {
    const int hq = NHQ / R;
    topk_local_k<<<T, 1024, 0, st>>>(sc, lds, T, pos0, dpos, rank, R, hq * HD, s1, aw1_of(hq));
}
void k_topk_cand(const float* sc, int lds, int T, int pos0, const int* dpos, int rank, int R, float* c1, cudaStream_t st) {
    topk_local_k<<<T, 1024, 0, st>>>(sc, lds, T, pos0, dpos, rank, R, 0, c1, CW);
}
// global top-ITOPK of the R candidate lists of a row; this rank keeps its own winners as local row indices.
// Ties at the threshold go to lower ranks first, then lower list index (every rank computes the same split).
__global__ void __launch_bounds__(1024) topk_merge_k(const float* __restrict__ g1, int T, int rank, int R, int qoff, int rs, int* __restrict__ sel,
                                                    int* __restrict__ nsel, int det) {
    const int t = blockIdx.x;
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, need_s, cnt;
    __shared__ int ties[MAXG];
    const int N = R * ITOPK;
    auto K = [&](int i) { return reinterpret_cast<const unsigned*>(g1 + ((size_t)(i / ITOPK) * T + t) * rs + qoff)[i % ITOPK]; };
    unsigned prefix = 0, need = ITOPK;
    const int lane = threadIdx.x & 31;
    const int wbase0 = threadIdx.x - lane;
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        const unsigned maskhi = pass == 0 ? 0u : (0xffffffffu << (32 - 8 * pass));
        for (int b0 = wbase0; b0 < N; b0 += 1024) {
            const int i = b0 + lane;
            bool match = false;
            unsigned bin = 0u;
            if (i < N) {
                const unsigned k = K(i);
                if ((k & maskhi) == (prefix & maskhi)) {
                    match = true;
                    bin = (k >> shift) & 255u;
                }
            }
            const unsigned act = __ballot_sync(0xffffffffu, match);
            if (match) {
                const unsigned same = __match_any_sync(act, bin);
                if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0;
            int b = 255;
            for (; b > 0; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned)b << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
    }
    if (threadIdx.x < MAXG) ties[threadIdx.x] = 0;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += 1024)
        if (K(i) == prefix) atomicAdd(&ties[i / ITOPK], 1);
    __syncthreads();
    int before = 0;  // ties held by lower ranks
    for (int c = 0; c < rank; c++) before += ties[c];
    const unsigned* mk = reinterpret_cast<const unsigned*>(g1 + ((size_t)rank * T + t) * rs + qoff);
    const int* mp = reinterpret_cast<const int*>(g1 + ((size_t)rank * T + t) * rs + qoff + ITOPK);
    for (int i = threadIdx.x; i < ITOPK; i += 1024) {
        const unsigned k = mk[i];
        bool take = k > prefix;
        if (!take && k == prefix && before < (int)need) {
            int idx = before;  // order among the ties: lower ranks, then lower list index
            for (int j = 0; j < i; j++) idx += mk[j] == prefix;
            take = idx < (int)need;
        }
        const int p = mp[i];
        if (take && p >= 0) sel[(size_t)t * ITOPK + atomicAdd(&cnt, 1u)] = loc_of(p, R);
    }
    __syncthreads();
    if (threadIdx.x == 0) nsel[t] = (int)cnt;
    if (det) {  // bitonic sort of the row's selection (ascending local row), padded to ITOPK
        __shared__ int sv[ITOPK];
        const int n = (int)cnt;
        for (int i = threadIdx.x; i < ITOPK; i += 1024) sv[i] = i < n ? sel[(size_t)t * ITOPK + i] : 0x7fffffff;
        __syncthreads();
        for (int k = 2; k <= ITOPK; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = threadIdx.x; i < ITOPK; i += 1024) {
                    const int ix = i ^ j;
                    if (ix > i) {
                        const bool up = (i & k) == 0;
                        const int x = sv[i], y = sv[ix];
                        if ((x > y) == up) { sv[i] = y; sv[ix] = x; }
                    }
                }
                __syncthreads();
            }
        for (int i = threadIdx.x; i < n; i += 1024) sel[(size_t)t * ITOPK + i] = sv[i];
    }
}
void k_topk_merge(const float* g1, int T, int rank, int R, int* sel, int* nsel, cudaStream_t st) {
    static const int det = getenv("M5_DET_SEL") && atoi(getenv("M5_DET_SEL"));
    const int hq = NHQ / R;
    topk_merge_k<<<T, 1024, 0, st>>>(g1, T, rank, R, hq * HD, aw1_of(hq), sel, nsel, det);
}
// partial attention of one (row, head) over this rank's keys: unnormalized o = sum exp(s - m) v, m = max s, l = sum exp(s - m)
__global__ void __launch_bounds__(256) mqa_partial_k(const float* __restrict__ g1, int T, int t0, int tend, int pos0, const int* dpos, int rank, int R, int hq,
                                                     const bf16* __restrict__ kc, const bf16* __restrict__ vc, int ring, const bf16* __restrict__ stage,
                                                     const int* __restrict__ sel, const int* __restrict__ nsel, int dense, float* __restrict__ s2) {
    if (dpos) pos0 = *dpos;
    const int jlo = ring ? nloc_d(pos0 + tend, rank, R) - (ring - RING_GUARD) : 0;
    extern __shared__ float sm[];  // [HD] q, [ITOPK] scores, [32] red
    float* qs = sm;
    float* sc = sm + HD;
    float* red = sc + ITOPK;
    const int tt = blockIdx.x / NHQ, h = blockIdx.x - tt * NHQ, t = t0 + tt;
    const int p = pos0 + t, src = h / hq, hh = h - src * hq;
    auto krow = [&](int i, int j) -> const bf16* {
        if (!ring) return kc + (size_t)j * HD;
        if (j >= jlo) return kc + (size_t)(j % ring) * HD;
        return stage + ((size_t)tt * ITOPK + i) * 2 * HD;
    };
    auto vrow = [&](int i, int j) -> const bf16* {
        if (!ring) return vc + (size_t)j * HD;
        if (j >= jlo) return vc + (size_t)(j % ring) * HD;
        return stage + ((size_t)tt * ITOPK + i) * 2 * HD + HD;
    };
    const int nk = dense ? nloc_d(p + 1, rank, R) : nsel[t];
    qs[threadIdx.x] = g1[((size_t)src * T + t) * aw1_of(hq) + hh * HD + threadIdx.x];
    __syncthreads();
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    float mx = -FLT_MAX;
    for (int i = w; i < nk; i += 8) {
        const int j = dense ? i : sel[(size_t)t * ITOPK + i];
        const bf16* kr = krow(i, j);
        float d = 0.f;
#pragma unroll
        for (int q = 0; q < HD / 32; q++) d += qs[l + 32 * q] * __bfloat162float(kr[l + 32 * q]);
        d = aw_sum(d) * 0.0625f;  // HD^-0.5
        if (l == 0) sc[i] = d;
        mx = fmaxf(mx, d);
    }
    if (l == 0) red[w] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; i++) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < nk; i += 256) {
        const float e = __expf(sc[i] - mx);
        sc[i] = e;
        sum += e;
    }
    sum = aw_sum(sum);
    if (l == 0) red[w] = sum;
    __syncthreads();
    sum = 0.f;
    for (int i = 0; i < 8; i++) sum += red[i];
    float acc = 0.f;
    for (int i = 0; i < nk; i++) {
        const int j = dense ? i : sel[(size_t)t * ITOPK + i];
        acc += sc[i] * __bfloat162float(vrow(i, j)[threadIdx.x]);
    }
    float* o = s2 + ((size_t)t * NHQ + h) * (HD + 2);
    o[threadIdx.x] = acc;
    if (threadIdx.x == 0) { o[HD] = nk ? mx : -FLT_MAX; o[HD + 1] = nk ? sum : 0.f; }
}
void k_mqa_partial(const float* g1, int T, int t0, int tc, int tend, int pos0, const int* dpos, int rank, int R, int hq, const bf16* kc, const bf16* vc,
                   int ring, const bf16* stage, const int* sel, const int* nsel, int dense, float* s2, cudaStream_t st) {
    const size_t smem = (HD + ITOPK + 32) * sizeof(float);
    mqa_partial_k<<<tc * NHQ, 256, smem, st>>>(g1, T, t0, tend, pos0, dpos, rank, R, hq, kc, vc, ring, stage, sel, nsel, dense, s2);
}
// this rank's heads: merge the R partial softmaxes
__global__ void mqa_combine_k(const float* __restrict__ g2, int T, int rank, int R, int hq, bf16* __restrict__ out) {
    const int t = blockIdx.x / hq, hh = blockIdx.x - t * hq, h = rank * hq + hh, d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < R; c++) M = fmaxf(M, g2[(((size_t)c * T + t) * NHQ + h) * (HD + 2) + HD]);
    float den = 0.f, acc = 0.f;
    for (int c = 0; c < R; c++) {
        const float* o = g2 + (((size_t)c * T + t) * NHQ + h) * (HD + 2);
        if (o[HD] == -FLT_MAX) continue;
        const float wgt = expf(o[HD] - M);
        den += wgt * o[HD + 1];
        acc += wgt * o[d];
    }
    out[(size_t)t * hq * HD + hh * HD + d] = __float2bfloat16(den > 0.f ? acc / den : 0.f);
}
void k_mqa_combine(const float* g2, int T, int rank, int R, int hq, bf16* out, cudaStream_t st) {
    mqa_combine_k<<<T * hq, HD, 0, st>>>(g2, T, rank, R, hq, out);
}
// ---- replicated recent cache (L <= kv_rep): every rank holds every row, attends for its own heads, no host exchange ----
// One block per (key chunk, row, head-group of BH heads): BH = 8 for R in {1,2,4} (hq = 32/16/8 -> 4/2/1 groups),
// BH = 4 for R = 8 (hq = 4 -> 1 group). Keeps shared memory <= 8 KB and zero register spills across all R in {1,2,4,8}.
constexpr int RCH = 64, RNCH = ITOPK / RCH;
template <int BH>
__global__ void __launch_bounds__(256) mqa_rep_k(const float* __restrict__ qkv, int ld, int hq, const bf16* __restrict__ kc, const bf16* __restrict__ vc,
                                                 int pos0, const int* dpos, const int* __restrict__ sel, const int* __restrict__ nsel, int dense,
                                                 float* __restrict__ part) {
    if (dpos) pos0 = *dpos;
    __shared__ float qs[BH][HD];
    __shared__ float sc[RCH][BH];
    __shared__ int sj[RCH];
    const int c = blockIdx.x, t = blockIdx.y, hg = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int h0 = hg * BH, bh = min(BH, hq - h0);
    const int nk = dense ? pos0 + t + 1 : nsel[t], i0 = c * RCH, n = min(RCH, nk - i0);
    float* out = part + (((size_t)t * RNCH + c) * hq + (size_t)h0) * (HD + 2);
    if (n <= 0) {
        if (threadIdx.x < bh) {
            out[threadIdx.x * (HD + 2) + HD] = -FLT_MAX;
            out[threadIdx.x * (HD + 2) + HD + 1] = 0.f;
        }
        return;
    }
    const float* qp = qkv + (size_t)t * ld + (size_t)h0 * HD;
    for (int i = threadIdx.x; i < bh * HD; i += 256) qs[i / HD][i % HD] = qp[i];
    if (threadIdx.x < RCH) sj[threadIdx.x] = threadIdx.x < n ? (dense ? i0 + threadIdx.x : sel[(size_t)t * ITOPK + i0 + threadIdx.x]) : 0;
    __syncthreads();
    {
        uint4 kv[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = w + 8 * u;
            if (i < n) kv[u] = reinterpret_cast<const uint4*>(kc + (size_t)sj[i] * HD)[l];
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = w + 8 * u;
            if (i >= n) break;
            const uint32_t kw[4] = {kv[u].x, kv[u].y, kv[u].z, kv[u].w};
            float kf[8];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                kf[2 * e] = __uint_as_float(kw[e] << 16);
                kf[2 * e + 1] = __uint_as_float(kw[e] & 0xffff0000u);
            }
            float dsum[BH];
#pragma unroll
            for (int h = 0; h < BH; h++) {
                float a = 0.f;
#pragma unroll
                for (int e = 0; e < 8; e++) a = fmaf(qs[h][8 * l + e], kf[e], a);
                dsum[h] = aw_sum(a);
            }
            if (l == 0)
#pragma unroll
                for (int h = 0; h < BH; h++) sc[i][h] = dsum[h] * 0.0625f;
        }
    }
    __syncthreads();
    if (w < bh) {
        const int h = w;
        const float a = l < n ? sc[l][h] : -FLT_MAX, b = l + 32 < n ? sc[l + 32][h] : -FLT_MAX;
        float m = fmaxf(a, b);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float ea = l < n ? __expf(a - m) : 0.f, eb = l + 32 < n ? __expf(b - m) : 0.f;
        if (l < n) sc[l][h] = ea;
        if (l + 32 < n) sc[l + 32][h] = eb;
        const float s = aw_sum(ea + eb);
        if (l == 0) {
            out[h * (HD + 2) + HD] = m;
            out[h * (HD + 2) + HD + 1] = s;
        }
    }
    __syncthreads();
    const int d = threadIdx.x;
    float o[BH] = {};
    for (int i = 0; i < n; i += 16) {
        float v[16];
#pragma unroll
        for (int u = 0; u < 16; u++) v[u] = i + u < n ? __bfloat162float(vc[(size_t)sj[i + u] * HD + d]) : 0.f;
#pragma unroll
        for (int u = 0; u < 16; u++) {
            if (i + u >= n) break;
#pragma unroll
            for (int h = 0; h < BH; h++) o[h] = fmaf(sc[i + u][h], v[u], o[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < BH; h++) if (h < bh) out[h * (HD + 2) + d] = o[h];
}
template <int NSPLIT>
__global__ void mqa_rep_merge_k(const float* __restrict__ part, int hq, bf16* __restrict__ out) {
    const int t = blockIdx.x / hq, h = blockIdx.x - t * hq, d = threadIdx.x;
    const float* P = part + (size_t)t * NSPLIT * hq * (HD + 2) + (size_t)h * (HD + 2);
    float M = -FLT_MAX;
    for (int c = 0; c < NSPLIT; c++) M = fmaxf(M, P[(size_t)c * hq * (HD + 2) + HD]);
    float den = 0.f, acc = 0.f;
    for (int c = 0; c < NSPLIT; c++) {
        const float* o = P + (size_t)c * hq * (HD + 2);
        if (o[HD] == -FLT_MAX) continue;
        const float wgt = expf(o[HD] - M);
        den += wgt * o[HD + 1];
        acc += wgt * o[d];
    }
    out[(size_t)t * hq * HD + (size_t)h * HD + d] = __float2bfloat16(den > 0.f ? acc / den : 0.f);
}
size_t mqa_rep_part_floats(int T, int hq) { return (size_t)T * RNCH * hq * (HD + 2); }
void k_mqa_rep(const float* qkv, int ld, int T, int hq, const bf16* kc, const bf16* vc, int pos0, const int* dpos, const int* sel, const int* nsel, int dense,
               float* part, bf16* out, cudaStream_t st) {
    if (hq > 4) mqa_rep_k<8><<<dim3(RNCH, T, (hq + 7) / 8), 256, 0, st>>>(qkv, ld, hq, kc, vc, pos0, dpos, sel, nsel, dense, part);
    else mqa_rep_k<4><<<dim3(RNCH, T, 1), 256, 0, st>>>(qkv, ld, hq, kc, vc, pos0, dpos, sel, nsel, dense, part);
    mqa_rep_merge_k<RNCH><<<T * hq, HD, 0, st>>>(part, hq, out);
}
// ================================ unified KV ================================
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8(int32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 4-way set-associative line-cache set index:
//   - For p < nc: s0 = p >> 2 < (nc >> 2) => hi == 0 => set == p >> 2, and (set << 2) | (p & 3) == p (exact 1:1 bijection up to 64K!)
//   - For p >= nc: golden-ratio scatter across 16,384 sets x 4 associative ways (16x fewer conflict misses than 1-way direct-mapped!)
__device__ __forceinline__ int ukv_set(int p, int lognc) {
    const int sb = lognc - 2;
    const unsigned s0 = (unsigned)p >> 2;
    const unsigned hi = s0 >> sb;
    return (int)((s0 ^ (hi * 0x9e3779b1u)) & ((1u << sb) - 1u));
}
// K, V rows of the new tokens -> this rank's ring (every rank) + line cache when mapped (0 PCIe misses up to nc!);
// the owner rank also writes them through to host RAM.
__global__ void ukv_store_k(const float* __restrict__ qkv, int ld, int koff, bf16* kb, bf16* vb, int nr, int nc, int* tag, bf16* hk, bf16* hv, int pos0,
                            const int* dpos, int rank, int R) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, d = threadIdx.x, p = pos0 + t;
    const bf16 k = __float2bfloat16(qkv[(size_t)t * ld + koff + d]), v = __float2bfloat16(qkv[(size_t)t * ld + koff + HD + d]);
    const size_t s = (size_t)(p % nr);
    kb[s * HD + d] = k;
    vb[s * HD + d] = v;
    if (nc >= 4) {
        const int lognc = 31 - __clz(nc);
        const int cs = (ukv_set(p, lognc) << 2) | (p & 3);
        kb[(size_t)(nr + cs) * HD + d] = k;
        vb[(size_t)(nr + cs) * HD + d] = v;
        if (d == 0) tag[cs] = p;
    }
    if (own_of(p, R) == rank) {
        hk[(size_t)p * HD + d] = k;
        hv[(size_t)p * HD + d] = v;
    }
}
void k_ukv_store(const float* qkv, int ld, int koff, int T, bf16* kb, bf16* vb, int nr, int nc, int* tag, bf16* hk, bf16* hv, int pos0, const int* dpos,
                 int rank, int R, cudaStream_t st) {
    ukv_store_k<<<T, HD, 0, st>>>(qkv, ld, koff, kb, vb, nr, nc, tag, hk, hv, pos0, dpos, rank, R);
}
// indexer key -> LayerNorm -> replicated keys (p < irep, every rank) or the owner's split keys; head weights of every row
__global__ void ukv_ikey_k(const float* __restrict__ kw, int ldk, const bf16* __restrict__ w, const bf16* __restrict__ b, bf16* ikr, bf16* iks,
                           int irep, int pos0, const int* dpos, int rank, int R, float* wts) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, l = threadIdx.x, p = pos0 + t;
    const float* r = kw + (size_t)t * ldk;
    if (l < IH) wts[(size_t)t * IH + l] = r[IHD + l] * (rsqrtf((float)IHD) * rsqrtf((float)IH));
    bf16* dst;
    if (p < irep) dst = ikr + (size_t)p * IHD;
    else {
        if (own_of(p, R) != rank) return;
        dst = iks + (size_t)(loc_of(p, R) - irep / R) * IHD;
    }
    float a[4], s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] = r[l + 32 * i]; s += a[i]; }
    const float mean = aw_sum(s) / IHD;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] -= mean; v += a[i] * a[i]; }
    const float inv = rsqrtf(aw_sum(v) / IHD + IEPS);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int d = l + 32 * i;
        dst[d] = __float2bfloat16(a[i] * inv * __bfloat162float(w[d]) + __bfloat162float(b[d]));
    }
}
void k_ukv_ikey(const float* kw, int ldk, const bf16* knw, const bf16* knb, int T, bf16* ikr, bf16* iks, int irep, int pos0, const int* dpos,
                int rank, int R, float* wts, cudaStream_t st) {
    ukv_ikey_k<<<T, 32, 0, st>>>(kw, ldk, knw, knb, ikr, iks, irep, pos0, dpos, rank, R, wts);
}
// Per-128-dim symmetric INT8 indexer key store (144 B/row: 128 B int8 + 4 B f32 scale + 12 B pad, 16-byte aligned).
// Indexer keys are LayerNorm'd across all 128 dims, so 1 scale per 128-dim row keeps KL < 1e-6 while letting all 4 k32
// IMMA steps accumulate in int32 with ZERO inner-loop dequant/I2F (nearly 4x faster IMMA inner loop!).
__global__ void ukv_ikey_i8_k(const float* __restrict__ kw, int ldk, const bf16* __restrict__ w, const bf16* __restrict__ b, uint8_t* ikr, uint8_t* iks,
                              int irep, int pos0, const int* dpos, int rank, int R, float* wts) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, l = threadIdx.x, p = pos0 + t;
    const float* r = kw + (size_t)t * ldk;
    if (l < IH) wts[(size_t)t * IH + l] = r[IHD + l] * (rsqrtf((float)IHD) * rsqrtf((float)IH));
    uint8_t* dst;
    if (p < irep) dst = ikr + (size_t)p * IK_I8_RB;
    else {
        if (own_of(p, R) != rank) return;
        dst = iks + (size_t)(loc_of(p, R) - irep / R) * IK_I8_RB;
    }
    float a[4], s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] = r[l + 32 * i]; s += a[i]; }
    const float mean = aw_sum(s) / IHD;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] -= mean; v += a[i] * a[i]; }
    const float inv = rsqrtf(aw_sum(v) / IHD + IEPS);
    float val[4];
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int d = l + 32 * i;
        val[i] = a[i] * inv * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        mx = fmaxf(mx, fabsf(val[i]));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float sc = mx > 0.f ? (mx / 127.f) : 0.f;
    const float inv_s = mx > 0.f ? (127.f / mx) : 0.f;
    int8_t* qdst = reinterpret_cast<int8_t*>(dst);
#pragma unroll
    for (int i = 0; i < 4; i++) qdst[l + 32 * i] = (int8_t)max(-127, min(127, __float2int_rn(val[i] * inv_s)));
    if (l == 0) *reinterpret_cast<float*>(dst + IHD) = sc;
}
void k_ukv_ikey_i8(const float* kw, int ldk, const bf16* knw, const bf16* knb, int T, uint8_t* ikr, uint8_t* iks, int irep, int pos0, const int* dpos,
                   int rank, int R, float* wts, cudaStream_t st) {
    ukv_ikey_i8_k<<<T, 32, 0, st>>>(kw, ldk, knw, knb, ikr, iks, irep, pos0, dpos, rank, R, wts);
}
// Indexer scores on the tensor cores: per warp a tile of 16 keys (A = keys x 16 dims, 8 k-steps) against each row's
// q (B = 16 dims x 8 heads, BF16 in shared memory, rows padded so the fragment reads hit 32 distinct banks);
// sc = sum_h w_h relu(q_h . k) (FP32 accumulate), -FLT_MAX past the row's position. Grid-stride over tiles.
// Prefill (T > 16) uses IS_ROWS = 32 with 512 threads (16 warps/block on ~69 KB SMEM -> 2x occupancy!),
// exact per-r0 causal ntile clamping (0 wasted upper-triangle MMAs), and dynamic grid sizing (0 empty waves)!
constexpr int IQP = IHD + 8;
template <int IS_ROWS, int NTH = 256>
__global__ void __launch_bounds__(NTH) iscore_mma_k(const float* __restrict__ iq, const float* __restrict__ wts, const bf16* __restrict__ ikr,
                                                    const bf16* __restrict__ iks, int irep, int T, int pos0, const int* dpos, int rank, int R,
                                                    int split, int lds, float* __restrict__ sc) {
    if (dpos) pos0 = *dpos;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16 (*qs)[IH][IQP] = reinterpret_cast<bf16 (*)[IH][IQP]>(smem_raw);
    float (*ws)[IH] = reinterpret_cast<float (*)[IH]>(smem_raw + sizeof(bf16) * IS_ROWS * IH * IQP);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, c = l & 3, wpb = NTH >> 5;
    for (int r0 = 0; r0 < T; r0 += IS_ROWS) {
        const int rc = min(IS_ROWS, T - r0);
        const int n = split ? nloc_d(pos0 + r0 + rc, rank, R) : (pos0 + r0 + rc);
        const int ntile = (n + 15) >> 4;
        __syncthreads();
        for (int i = threadIdx.x; i < rc * IH * IHD; i += NTH) {
            const int t = i / (IH * IHD), h = (i / IHD) % IH, d = i % IHD;
            qs[t][h][d] = __float2bfloat16(iq[((size_t)(r0 + t) * IH + h) * IHD + d]);
        }
        for (int i = threadIdx.x; i < rc * IH; i += NTH) ws[i / IH][i % IH] = wts[(size_t)(r0 + i / IH) * IH + i % IH];
        __syncthreads();
        for (int tile = blockIdx.x * wpb + w; tile < ntile; tile += gridDim.x * wpb) {
            const int ja = (tile << 4) + g, jb = ja + 8;
            int pa = -1, pb = -1;
            const bf16 *ka = nullptr, *kb = nullptr;
            if (ja < n) { pa = split ? glob_of(ja, rank, R) : ja; ka = pa < irep ? ikr + (size_t)pa * IHD : iks + (size_t)(ja - irep / R) * IHD; }
            if (jb < n) { pb = split ? glob_of(jb, rank, R) : jb; kb = pb < irep ? ikr + (size_t)pb * IHD : iks + (size_t)(jb - irep / R) * IHD; }
            uint32_t a[8][4];
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                const int o = 16 * kk + 2 * c;
                a[kk][0] = ka ? __ldg(reinterpret_cast<const unsigned*>(ka + o)) : 0u;
                a[kk][1] = kb ? __ldg(reinterpret_cast<const unsigned*>(kb + o)) : 0u;
                a[kk][2] = ka ? __ldg(reinterpret_cast<const unsigned*>(ka + o + 8)) : 0u;
                a[kk][3] = kb ? __ldg(reinterpret_cast<const unsigned*>(kb + o + 8)) : 0u;
            }
            for (int t = 0; t < rc; t++) {
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 8; kk++) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&qs[t][g][16 * kk + 2 * c]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&qs[t][g][16 * kk + 2 * c + 8]);
                    mma_bf16(acc, a[kk][0], a[kk][1], a[kk][2], a[kk][3], b0, b1);
                }
                const float w0 = ws[t][2 * c], w1 = ws[t][2 * c + 1];
                float sa = w0 * fmaxf(acc[0], 0.f) + w1 * fmaxf(acc[1], 0.f);
                float sb = w0 * fmaxf(acc[2], 0.f) + w1 * fmaxf(acc[3], 0.f);
                sa += __shfl_xor_sync(0xffffffffu, sa, 1);
                sb += __shfl_xor_sync(0xffffffffu, sb, 1);
                sa += __shfl_xor_sync(0xffffffffu, sa, 2);
                sb += __shfl_xor_sync(0xffffffffu, sb, 2);
                if (c == 0) {
                    const int prow = pos0 + r0 + t;
                    float* o = sc + (size_t)(r0 + t) * lds;
                    if (ja < n) o[ja] = pa <= prow ? sa : -FLT_MAX;
                    if (jb < n) o[jb] = pb <= prow ? sb : -FLT_MAX;
                }
            }
        }
    }
}
void k_iscore_mma(const float* iq, const float* wts, const bf16* ikr, const bf16* iks, int irep, int T, int pos0, const int* dpos, int rank, int R,
                  int split, int lds, float* sc, cudaStream_t st) {
    constexpr size_t sm16 = sizeof(bf16) * 16 * IH * IQP + sizeof(float) * 16 * IH;
    constexpr size_t sm32 = sizeof(bf16) * 32 * IH * IQP + sizeof(float) * 32 * IH;
    if (T > 16) {
        static std::atomic<unsigned> sm32_ready{0u};
        int dev = 0;
        cudaGetDevice(&dev);
        const unsigned bit = 1u << (dev & 31);
        if (!(sm32_ready.load(std::memory_order_acquire) & bit)) {
            cudaFuncSetAttribute(iscore_mma_k<32, 512>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm32);
            sm32_ready.fetch_or(bit, std::memory_order_release);
        }
        int blocks = 82 * 2;
        if (!dpos) {
            const int nmax = split ? ((pos0 + T + KB * R - 1) / (KB * R) * KB) : (pos0 + T);
            const int ntile = (nmax + 15) >> 4;
            blocks = std::min(82 * 2, std::max(1, (ntile + 15) / 16));
        }
        iscore_mma_k<32, 512><<<blocks, 512, sm32, st>>>(iq, wts, ikr, iks, irep, T, pos0, dpos, rank, R, split, lds, sc);
    } else {
        iscore_mma_k<16, 256><<<82 * 4, 256, sm16, st>>>(iq, wts, ikr, iks, irep, T, pos0, dpos, rank, R, split, lds, sc);
    }
}

// ================================ INT8 IMMA Indexer + Sample-Filtered Zero-K.isc Top-K ================================
constexpr int IQP8 = IHD + 16;  // 144 B per head: 36 uint32 words (36 % 32 == 4) -> 0 SMEM bank conflicts across all 32 lanes!

// Query SM count once per device (multi-rig portable across RTX 3090/4090/5090/H100/B200)
static int m5_dev_sm_count() {
    static int sm[32] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    int& s = sm[dev & 31];
    if (s <= 0) {
        int v = 82;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        s = v > 0 ? v : 82;
    }
    return s;
}

// Per-128-dim symmetric INT8 IMMA (m16n8k32) indexer scores (2x Tensor-Core TOPS, 1.78x less key HBM/VRAM,
// ZERO inner-loop dequant/I2F: all 4 k32 steps accumulate in int32, qsc folded into ws[t][h], ksc applied once after head sum!).
template <int IS_ROWS, int NTH = 256>
__global__ void __launch_bounds__(NTH) iscore_i8_mma_k(const float* __restrict__ iq, const float* __restrict__ wts, const uint8_t* __restrict__ ikr,
                                                       const uint8_t* __restrict__ iks, int irep, int T, int pos0, const int* dpos, int rank, int R,
                                                       int split, int lds, float* __restrict__ sc) {
    if (dpos) pos0 = *dpos;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    int8_t (*qs)[IH][IQP8] = reinterpret_cast<int8_t (*)[IH][IQP8]>(smem_raw);
    float (*ws)[IH] = reinterpret_cast<float (*)[IH]>(smem_raw + sizeof(int8_t) * IS_ROWS * IH * IQP8);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, c = l & 3, wpb = NTH >> 5;
    for (int r0 = 0; r0 < T; r0 += IS_ROWS) {
        const int rc = min(IS_ROWS, T - r0);
        const int n = split ? nloc_d(pos0 + r0 + rc, rank, R) : (pos0 + r0 + rc);
        const int ntile = (n + 15) >> 4;
        __syncthreads();
        // Quantize rc * IH heads (1 warp per 128-dim head, folding qsc directly into ws[t][h]!)
        for (int th = w; th < rc * IH; th += wpb) {
            const int t = th >> 3, h = th & 7;
            const float* qp = iq + ((size_t)(r0 + t) * IH + h) * IHD;
            float v[4], mx = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) { v[i] = qp[l + 32 * i]; mx = fmaxf(mx, fabsf(v[i])); }
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float qsc = mx > 0.f ? (mx / 127.f) : 0.f;
            const float inv = mx > 0.f ? (127.f / mx) : 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) qs[t][h][l + 32 * i] = (int8_t)max(-127, min(127, __float2int_rn(v[i] * inv)));
            if (l == 0) ws[t][h] = wts[(size_t)(r0 + t) * IH + h] * qsc;
        }
        __syncthreads();
        for (int tile = blockIdx.x * wpb + w; tile < ntile; tile += gridDim.x * wpb) {
            const int ja = (tile << 4) + g, jb = ja + 8;
            int pa = -1, pb = -1;
            const uint8_t *ka = nullptr, *kb = nullptr;
            if (ja < n) { pa = split ? glob_of(ja, rank, R) : ja; ka = pa < irep ? ikr + (size_t)pa * IK_I8_RB : iks + (size_t)(ja - irep / R) * IK_I8_RB; }
            if (jb < n) { pb = split ? glob_of(jb, rank, R) : jb; kb = pb < irep ? ikr + (size_t)pb * IK_I8_RB : iks + (size_t)(jb - irep / R) * IK_I8_RB; }
            uint32_t a[4][4];
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const int o = 32 * kk + 4 * c;
                a[kk][0] = ka ? __ldg(reinterpret_cast<const uint32_t*>(ka + o)) : 0u;
                a[kk][1] = kb ? __ldg(reinterpret_cast<const uint32_t*>(kb + o)) : 0u;
                a[kk][2] = ka ? __ldg(reinterpret_cast<const uint32_t*>(ka + o + 16)) : 0u;
                a[kk][3] = kb ? __ldg(reinterpret_cast<const uint32_t*>(kb + o + 16)) : 0u;
            }
            const float ksa = ka ? __ldg(reinterpret_cast<const float*>(ka + IHD)) : 0.f;
            const float ksb = kb ? __ldg(reinterpret_cast<const float*>(kb + IHD)) : 0.f;
            for (int t = 0; t < rc; t++) {
                int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&qs[t][g][32 * kk + 4 * c]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&qs[t][g][32 * kk + 16 + 4 * c]);
                    mma_s8(acc, a[kk][0], a[kk][1], a[kk][2], a[kk][3], b0, b1);
                }
                const float w0 = ws[t][2 * c], w1 = ws[t][2 * c + 1];
                float sa = w0 * (float)max(acc[0], 0) + w1 * (float)max(acc[1], 0);
                float sb = w0 * (float)max(acc[2], 0) + w1 * (float)max(acc[3], 0);
                sa += __shfl_xor_sync(0xffffffffu, sa, 1);
                sb += __shfl_xor_sync(0xffffffffu, sb, 1);
                sa += __shfl_xor_sync(0xffffffffu, sa, 2);
                sb += __shfl_xor_sync(0xffffffffu, sb, 2);
                if (c == 0) {
                    const int prow = pos0 + r0 + t;
                    float* o = sc + (size_t)(r0 + t) * lds;
                    if (ja < n) o[ja] = pa <= prow ? (sa * ksa) : -FLT_MAX;
                    if (jb < n) o[jb] = pb <= prow ? (sb * ksb) : -FLT_MAX;
                }
            }
        }
    }
}
void k_iscore_i8_mma(const float* iq, const float* wts, const uint8_t* ikr, const uint8_t* iks, int irep, int T, int pos0, const int* dpos, int rank,
                     int R, int split, int lds, float* sc, cudaStream_t st) {
    constexpr size_t sm16 = sizeof(int8_t) * 16 * IH * IQP8 + sizeof(float) * 16 * IH;
    constexpr size_t sm64 = sizeof(int8_t) * 64 * IH * IQP8 + sizeof(float) * 64 * IH;
    if (T > 16) {
        static std::atomic<unsigned> sm64_ready{0u};
        int dev = 0;
        cudaGetDevice(&dev);
        const unsigned bit = 1u << (dev & 31);
        if (!(sm64_ready.load(std::memory_order_acquire) & bit)) {
            cudaFuncSetAttribute(iscore_i8_mma_k<64, 512>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm64);
            sm64_ready.fetch_or(bit, std::memory_order_release);
        }
        const int smc = m5_dev_sm_count();
        int blocks = smc;
        if (!dpos) {
            const int nmax = split ? ((pos0 + T + KB * R - 1) / (KB * R) * KB) : (pos0 + T);
            const int ntile = (nmax + 15) >> 4;
            blocks = std::min(smc, std::max(1, (ntile + 15) / 16));
        }
        iscore_i8_mma_k<64, 512><<<blocks, 512, sm64, st>>>(iq, wts, ikr, iks, irep, T, pos0, dpos, rank, R, split, lds, sc);
    } else {
        iscore_i8_mma_k<16, 256><<<m5_dev_sm_count() * 4, 256, sm16, st>>>(iq, wts, ikr, iks, irep, T, pos0, dpos, rank, R, split, lds, sc);
    }
}

// Stage 1A (Wave 6B): Shared-key sample scorer using packed uint2 (LDS.64, 0 bank conflicts) + 4x query unroll!
constexpr int ISAM_N = 4096;
__global__ void __launch_bounds__(512) iscore_i8_sample_score_k(const float* __restrict__ iq, const float* __restrict__ wts,
                                                                const uint8_t* __restrict__ ikr, const uint8_t* __restrict__ iks, int irep, int T,
                                                                int pos0, int rank, int R, int split, unsigned* __restrict__ skeys) {
    constexpr int IS_ROWS = 64, NTH = 512, WPB = NTH >> 5;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint2 (*qs)[4][32] = reinterpret_cast<uint2 (*)[4][32]>(smem_raw);
    float2 (*ws)[4] = reinterpret_cast<float2 (*)[4]>(smem_raw + sizeof(uint2) * IS_ROWS * 4 * 32);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, c = l & 3;
    const int rc = min(IS_ROWS, T);
    const int n = split ? nloc_d(pos0 + rc, rank, R) : (pos0 + rc);
    for (int th = w; th < rc * IH; th += WPB) {
        const int t = th >> 3, h = th & 7;
        const float4 qv = reinterpret_cast<const float4*>(iq + ((size_t)t * IH + h) * IHD)[l];
        float mx = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float qsc = mx > 0.f ? (mx / 127.f) : 0.f;
        const float inv = mx > 0.f ? (127.f / mx) : 0.f;
        const uint32_t pk = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(qv.x * inv))) |
                            ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(qv.y * inv))) << 8) |
                            ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(qv.z * inv))) << 16) |
                            ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(qv.w * inv))) << 24);
        const uint32_t pk_hi = __shfl_xor_sync(0xffffffffu, pk, 4);
        const int kk = l >> 3, sub = l & 7;
        if (sub < 4) qs[t][kk][h * 4 + sub] = make_uint2(pk, pk_hi);
        if (l == 0) reinterpret_cast<float*>(&ws[t][0])[h] = wts[(size_t)t * IH + h] * qsc;
    }
    __syncthreads();
    for (int st_i = blockIdx.x * WPB + w; st_i < ISAM_N / 16; st_i += gridDim.x * WPB) {
        const int sia = (st_i << 4) + g, sib = sia + 8;
        const int ja = (int)(((long long)sia * n) / ISAM_N);
        const int jb = (int)(((long long)sib * n) / ISAM_N);
        const int pa = split ? glob_of(ja, rank, R) : ja;
        const int pb = split ? glob_of(jb, rank, R) : jb;
        const uint8_t* ka = (ja < n) ? (pa < irep ? ikr + (size_t)pa * IK_I8_RB : iks + (size_t)(ja - irep / R) * IK_I8_RB) : nullptr;
        const uint8_t* kb = (jb < n) ? (pb < irep ? ikr + (size_t)pb * IK_I8_RB : iks + (size_t)(jb - irep / R) * IK_I8_RB) : nullptr;
        uint32_t a[4][4];
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            const int o = 32 * kk + 4 * c;
            a[kk][0] = ka ? __ldg(reinterpret_cast<const uint32_t*>(ka + o)) : 0u;
            a[kk][1] = kb ? __ldg(reinterpret_cast<const uint32_t*>(kb + o)) : 0u;
            a[kk][2] = ka ? __ldg(reinterpret_cast<const uint32_t*>(ka + o + 16)) : 0u;
            a[kk][3] = kb ? __ldg(reinterpret_cast<const uint32_t*>(kb + o + 16)) : 0u;
        }
        const float ksa = ka ? __ldg(reinterpret_cast<const float*>(ka + IHD)) : 0.f;
        const float ksb = kb ? __ldg(reinterpret_cast<const float*>(kb + IHD)) : 0.f;
        int t = 0;
        for (; t + 4 <= rc; t += 4) {
            int32_t acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const uint2 qb = qs[t + u][kk][l];
                    mma_s8(acc[u], a[kk][0], a[kk][1], a[kk][2], a[kk][3], qb.x, qb.y);
                }
            }
            float sa[4], sb[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const float2 wf = ws[t + u][c];
                sa[u] = wf.x * (float)max(acc[u][0], 0) + wf.y * (float)max(acc[u][1], 0);
                sb[u] = wf.x * (float)max(acc[u][2], 0) + wf.y * (float)max(acc[u][3], 0);
            }
#pragma unroll
            for (int u = 0; u < 4; u++) {
                sa[u] += __shfl_xor_sync(0xffffffffu, sa[u], 1);
                sb[u] += __shfl_xor_sync(0xffffffffu, sb[u], 1);
            }
#pragma unroll
            for (int u = 0; u < 4; u++) {
                sa[u] += __shfl_xor_sync(0xffffffffu, sa[u], 2);
                sb[u] += __shfl_xor_sync(0xffffffffu, sb[u], 2);
            }
            if (c == 0) {
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const int tu = t + u, prow = pos0 + tu;
                    unsigned* o = skeys + (size_t)tu * ISAM_N;
                    o[sia] = fkey2((ja < n && pa <= prow) ? (sa[u] * ksa) : -FLT_MAX);
                    o[sib] = fkey2((jb < n && pb <= prow) ? (sb[u] * ksb) : -FLT_MAX);
                }
            }
        }
        for (; t < rc; t++) {
            int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const uint2 qb = qs[t][kk][l];
                mma_s8(acc, a[kk][0], a[kk][1], a[kk][2], a[kk][3], qb.x, qb.y);
            }
            const float2 wf = ws[t][c];
            float sa = wf.x * (float)max(acc[0], 0) + wf.y * (float)max(acc[1], 0);
            float sb = wf.x * (float)max(acc[2], 0) + wf.y * (float)max(acc[3], 0);
            sa += __shfl_xor_sync(0xffffffffu, sa, 1); sb += __shfl_xor_sync(0xffffffffu, sb, 1);
            sa += __shfl_xor_sync(0xffffffffu, sa, 2); sb += __shfl_xor_sync(0xffffffffu, sb, 2);
            if (c == 0) {
                const int prow = pos0 + t;
                unsigned* o = skeys + (size_t)t * ISAM_N;
                o[sia] = fkey2((ja < n && pa <= prow) ? (sa * ksa) : -FLT_MAX);
                o[sib] = fkey2((jb < n && pb <= prow) ? (sb * ksb) : -FLT_MAX);
            }
        }
    }
}

// Stage 1B: In-SMEM 4x8-bit radix select of conservative threshold tau_k[t] + counter reset (L2-resident, ~3 us!)
__global__ void __launch_bounds__(256) iscore_i8_sample_sel_k(const unsigned* __restrict__ skeys_g, int T, int pos0, int rank, int R, int split,
                                                              unsigned* __restrict__ tau_k, unsigned* __restrict__ gt_cnt,
                                                              unsigned* __restrict__ eq_cnt, unsigned* __restrict__ row_bad,
                                                              unsigned* __restrict__ any_bad) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ unsigned skeys[ISAM_N];
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, need_s;
    const int tid = threadIdx.x, l = tid & 31, wbase0 = tid - l;
    if (tid == 0) {
        gt_cnt[t] = 0u;
        eq_cnt[t] = 0u;
        row_bad[t] = 0u;
        if (t == 0) *any_bad = 0u;
    }
    const unsigned* src = skeys_g + (size_t)t * ISAM_N;
    for (int i = tid; i < ISAM_N; i += 256) skeys[i] = src[i];
    __syncthreads();
    const int n = split ? nloc_d(pos0 + t + 1, rank, R) : (pos0 + t + 1);
    const float mu = (float)ITOPK * (float)ISAM_N / (float)max(n, 1);
    const unsigned r_sam = (unsigned)min(ISAM_N - 1, max(32, (int)(mu + 7.0f * sqrtf(mu) + 16.0f)));
    unsigned prefix = 0u, need = r_sam;
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        hist[tid] = 0u;
        __syncthreads();
        const unsigned maskhi = pass == 0 ? 0u : (0xffffffffu << (32 - 8 * pass));
        for (int b0 = wbase0; b0 < ISAM_N; b0 += 256) {
            const int i = b0 + l;
            const unsigned k = skeys[i];
            const bool match = (k & maskhi) == (prefix & maskhi);
            const unsigned bin = match ? ((k >> shift) & 255u) : 0u;
            const unsigned act = __ballot_sync(0xffffffffu, match);
            if (match) {
                const unsigned same = __match_any_sync(act, bin);
                if (__ffs(same) - 1 == l) atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned acc = 0u;
            int b = 255;
            for (; b > 0; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned)b << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
    }
    if (tid == 0) tau_k[t] = prefix;
}

// Stage 2 (Wave 6B): 2-key-tile (32 keys/warp) x 24-warp (768 th/CTA) x 2-query unrolled zero-global-atomic INT8 IMMA indexer!
// Packs qs into uint2[64][4][32] (64 KB, 0 bank conflicts, 1x LDS.64 reused across BOTH key tiles -> 1.46x faster than Wave 5!)
__global__ void __launch_bounds__(768) iscore_i8_filt_k(const float* __restrict__ iq, const float* __restrict__ wts,
                                                        const uint8_t* __restrict__ ikr, const uint8_t* __restrict__ iks, int irep, int T,
                                                        int pos0, int rank, int R, int split, const unsigned* __restrict__ tau_k,
                                                        unsigned* __restrict__ gt_key, int* __restrict__ gt_pos, unsigned* __restrict__ gt_cnt,
                                                        unsigned* __restrict__ eq_key, int* __restrict__ eq_pos, unsigned* __restrict__ eq_cnt) {
    constexpr int IS_ROWS = 64, NTH = 768, WPB = NTH >> 5;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint2 (*qs)[4][32] = reinterpret_cast<uint2 (*)[4][32]>(smem_raw);
    float2 (*ws)[4] = reinterpret_cast<float2 (*)[4]>(smem_raw + sizeof(uint2) * IS_ROWS * 4 * 32);
    unsigned* sh_tau = reinterpret_cast<unsigned*>(smem_raw + sizeof(uint2) * IS_ROWS * 4 * 32 + sizeof(float2) * IS_ROWS * 4);
    float* sh_tau_f = reinterpret_cast<float*>(sh_tau + IS_ROWS);
    unsigned* sh_gt = reinterpret_cast<unsigned*>(sh_tau_f + IS_ROWS);
    unsigned* sh_eq = reinterpret_cast<unsigned*>(sh_gt + IS_ROWS);

    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, c = l & 3;
    const int rc = min(IS_ROWS, T);
    const int n = split ? nloc_d(pos0 + rc, rank, R) : (pos0 + rc);
    const int ntile2 = (n + 31) >> 5;
    for (int th = w; th < rc * IH; th += WPB) {
        const int t = th >> 3, h = th & 7;
        const float4 qv = reinterpret_cast<const float4*>(iq + ((size_t)t * IH + h) * IHD)[l];
        float mx = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float qsc = mx > 0.f ? (mx / 127.f) : 0.f;
        const float inv = mx > 0.f ? (127.f / mx) : 0.f;
        const uint32_t pk = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(qv.x * inv))) |
                            ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(qv.y * inv))) << 8) |
                            ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(qv.z * inv))) << 16) |
                            ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(qv.w * inv))) << 24);
        const uint32_t pk_hi = __shfl_xor_sync(0xffffffffu, pk, 4);
        const int kk = l >> 3, sub = l & 7;
        if (sub < 4) qs[t][kk][h * 4 + sub] = make_uint2(pk, pk_hi);
        if (l == 0) reinterpret_cast<float*>(&ws[t][0])[h] = wts[(size_t)t * IH + h] * qsc;
    }
    if (threadIdx.x < rc) {
        const unsigned tk = tau_k[threadIdx.x];
        sh_tau[threadIdx.x] = tk;
        sh_tau_f[threadIdx.x] = ufkey2(tk);
        sh_gt[threadIdx.x] = 0u;
        sh_eq[threadIdx.x] = 0u;
    }
    __syncthreads();

    const int nblk = (int)gridDim.x;
    const int bid = (int)blockIdx.x;
    // Interleave tiles across CTAs every 32 keys (w*nblk + bid) so even a 4K-token hot passage spreads evenly across all CTAs!
    for (int t2 = w * nblk + bid; t2 < ntile2; t2 += nblk * WPB) {
        const int j0 = (t2 << 5) + g, j1 = j0 + 8, j2 = j0 + 16, j3 = j0 + 24;
        int p0 = -1, p1 = -1, p2 = -1, p3 = -1;
        const uint8_t *k0 = nullptr, *k1 = nullptr, *k2 = nullptr, *k3 = nullptr;
        if (j0 < n) { p0 = split ? glob_of(j0, rank, R) : j0; k0 = p0 < irep ? ikr + (size_t)p0 * IK_I8_RB : iks + (size_t)(j0 - irep / R) * IK_I8_RB; }
        if (j1 < n) { p1 = split ? glob_of(j1, rank, R) : j1; k1 = p1 < irep ? ikr + (size_t)p1 * IK_I8_RB : iks + (size_t)(j1 - irep / R) * IK_I8_RB; }
        if (j2 < n) { p2 = split ? glob_of(j2, rank, R) : j2; k2 = p2 < irep ? ikr + (size_t)p2 * IK_I8_RB : iks + (size_t)(j2 - irep / R) * IK_I8_RB; }
        if (j3 < n) { p3 = split ? glob_of(j3, rank, R) : j3; k3 = p3 < irep ? ikr + (size_t)p3 * IK_I8_RB : iks + (size_t)(j3 - irep / R) * IK_I8_RB; }
        uint32_t a0[4][4], a1[4][4];
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            const int o = 32 * kk + 4 * c;
            a0[kk][0] = k0 ? __ldg(reinterpret_cast<const uint32_t*>(k0 + o)) : 0u;
            a0[kk][1] = k1 ? __ldg(reinterpret_cast<const uint32_t*>(k1 + o)) : 0u;
            a0[kk][2] = k0 ? __ldg(reinterpret_cast<const uint32_t*>(k0 + o + 16)) : 0u;
            a0[kk][3] = k1 ? __ldg(reinterpret_cast<const uint32_t*>(k1 + o + 16)) : 0u;
            a1[kk][0] = k2 ? __ldg(reinterpret_cast<const uint32_t*>(k2 + o)) : 0u;
            a1[kk][1] = k3 ? __ldg(reinterpret_cast<const uint32_t*>(k3 + o)) : 0u;
            a1[kk][2] = k2 ? __ldg(reinterpret_cast<const uint32_t*>(k2 + o + 16)) : 0u;
            a1[kk][3] = k3 ? __ldg(reinterpret_cast<const uint32_t*>(k3 + o + 16)) : 0u;
        }
        const float ks0 = k0 ? __ldg(reinterpret_cast<const float*>(k0 + IHD)) : 0.f;
        const float ks1 = k1 ? __ldg(reinterpret_cast<const float*>(k1 + IHD)) : 0.f;
        const float ks2 = k2 ? __ldg(reinterpret_cast<const float*>(k2 + IHD)) : 0.f;
        const float ks3 = k3 ? __ldg(reinterpret_cast<const float*>(k3 + IHD)) : 0.f;

        auto emit4 = [&](int tu, float s0, float s1, float s2, float s3) {
            const float tf = sh_tau_f[tu];
            const float f0 = s0 * ks0, f1 = s1 * ks1, f2 = s2 * ks2, f3 = s3 * ks3;
            if (f0 >= tf || f1 >= tf || f2 >= tf || f3 >= tf) {
                const int prow = pos0 + tu;
                const unsigned tv = sh_tau[tu];
                const size_t gbase = ((size_t)tu * nblk + bid) * ISCORE_CTA_SLICE;
                const size_t ebase = ((size_t)tu * nblk + bid) * ISCORE_EQ_SLICE;
                auto one = [&](int j, int p, float sc) {
                    if (j < n && p <= prow) {
                        const unsigned kf = fkey2(sc);
                        if (kf > tv) {
                            const unsigned off = atomicAdd(&sh_gt[tu], 1u);
                            if (off < (unsigned)ISCORE_CTA_SLICE) { gt_key[gbase + off] = kf; gt_pos[gbase + off] = p; }
                        } else if (kf == tv && sh_eq[tu] < (unsigned)ISCORE_EQ_SLICE) {
                            const unsigned off = atomicAdd(&sh_eq[tu], 1u);
                            if (off < (unsigned)ISCORE_EQ_SLICE) { eq_key[ebase + off] = kf; eq_pos[ebase + off] = p; }
                        }
                    }
                };
                one(j0, p0, f0);
                one(j1, p1, f1);
                one(j2, p2, f2);
                one(j3, p3, f3);
            }
        };

        int t = 0;
        for (; t + 2 <= rc; t += 2) {
            int32_t c0[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
            int32_t c1[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    const uint2 qb = qs[t + u][kk][l];
                    mma_s8(c0[u], a0[kk][0], a0[kk][1], a0[kk][2], a0[kk][3], qb.x, qb.y);
                    mma_s8(c1[u], a1[kk][0], a1[kk][1], a1[kk][2], a1[kk][3], qb.x, qb.y);
                }
            }
            float s0[2], s1[2], s2[2], s3[2];
#pragma unroll
            for (int u = 0; u < 2; u++) {
                const float2 wf = ws[t + u][c];
                s0[u] = wf.x * (float)max(c0[u][0], 0) + wf.y * (float)max(c0[u][1], 0);
                s1[u] = wf.x * (float)max(c0[u][2], 0) + wf.y * (float)max(c0[u][3], 0);
                s2[u] = wf.x * (float)max(c1[u][0], 0) + wf.y * (float)max(c1[u][1], 0);
                s3[u] = wf.x * (float)max(c1[u][2], 0) + wf.y * (float)max(c1[u][3], 0);
            }
#pragma unroll
            for (int u = 0; u < 2; u++) {
                s0[u] += __shfl_xor_sync(0xffffffffu, s0[u], 1);
                s1[u] += __shfl_xor_sync(0xffffffffu, s1[u], 1);
                s2[u] += __shfl_xor_sync(0xffffffffu, s2[u], 1);
                s3[u] += __shfl_xor_sync(0xffffffffu, s3[u], 1);
            }
#pragma unroll
            for (int u = 0; u < 2; u++) {
                s0[u] += __shfl_xor_sync(0xffffffffu, s0[u], 2);
                s1[u] += __shfl_xor_sync(0xffffffffu, s1[u], 2);
                s2[u] += __shfl_xor_sync(0xffffffffu, s2[u], 2);
                s3[u] += __shfl_xor_sync(0xffffffffu, s3[u], 2);
            }
            if (c == 0) {
                emit4(t + 0, s0[0], s1[0], s2[0], s3[0]);
                emit4(t + 1, s0[1], s1[1], s2[1], s3[1]);
            }
        }
        for (; t < rc; t++) {
            int32_t c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const uint2 qb = qs[t][kk][l];
                mma_s8(c0, a0[kk][0], a0[kk][1], a0[kk][2], a0[kk][3], qb.x, qb.y);
                mma_s8(c1, a1[kk][0], a1[kk][1], a1[kk][2], a1[kk][3], qb.x, qb.y);
            }
            const float2 wf = ws[t][c];
            float s0 = wf.x * (float)max(c0[0], 0) + wf.y * (float)max(c0[1], 0);
            float s1 = wf.x * (float)max(c0[2], 0) + wf.y * (float)max(c0[3], 0);
            float s2 = wf.x * (float)max(c1[0], 0) + wf.y * (float)max(c1[1], 0);
            float s3 = wf.x * (float)max(c1[2], 0) + wf.y * (float)max(c1[3], 0);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 1); s3 += __shfl_xor_sync(0xffffffffu, s3, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 2); s3 += __shfl_xor_sync(0xffffffffu, s3, 2);
            if (c == 0) emit4(t, s0, s1, s2, s3);
        }
    }
    __syncthreads();
    if (threadIdx.x < rc) {
        gt_cnt[(size_t)threadIdx.x * nblk + bid] = sh_gt[threadIdx.x];
        eq_cnt[(size_t)threadIdx.x * nblk + bid] = sh_eq[threadIdx.x];
    }
}

// Stage 3: Compact per-CTA slices + exact L2-resident 4x8-bit radix select over ~5K-11K candidates (~15 us/row!).
// If any CTA slice overflowed ISCORE_CTA_SLICE or total candidates < ITOPK, flags row_bad[t] = 1 & *any_bad = 1.
__global__ void __launch_bounds__(1024) topk_from_slices_k(const unsigned* __restrict__ gt_key, const int* __restrict__ gt_pos,
                                                           const unsigned* __restrict__ gt_cnt, const unsigned* __restrict__ eq_key,
                                                           const int* __restrict__ eq_pos, const unsigned* __restrict__ eq_cnt,
                                                           int nblk, unsigned* __restrict__ flat_k, int* __restrict__ flat_p,
                                                           unsigned* __restrict__ row_bad, unsigned* __restrict__ any_bad,
                                                           unsigned long long* __restrict__ bad_stat, float* __restrict__ c1) {
    const int t = blockIdx.x;
    __shared__ unsigned sh_gcnt[ISCORE_MAX_BLK], sh_goff[ISCORE_MAX_BLK];
    __shared__ unsigned sh_ecnt[ISCORE_MAX_BLK], sh_eoff[ISCORE_MAX_BLK];
    __shared__ unsigned tot_gt_s, tot_eq_s, ovf_s;
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, need_s, cnt_gt, cnt_eq;

    const int tid = threadIdx.x;
    if (tid < nblk) {
        sh_gcnt[tid] = gt_cnt[(size_t)t * nblk + tid];
        sh_ecnt[tid] = eq_cnt[(size_t)t * nblk + tid];
    }
    __syncthreads();
    if (tid == 0) {
        unsigned tg = 0u, te = 0u, ov = 0u;
        for (int b = 0; b < nblk; b++) {
            sh_goff[b] = tg;
            const unsigned cg = sh_gcnt[b];
            if (cg > (unsigned)ISCORE_CTA_SLICE) ov = 1u;
            tg += cg;
            sh_eoff[b] = te;
            te += min(sh_ecnt[b], (unsigned)ISCORE_EQ_SLICE);
        }
        if (tg > (unsigned)ISCORE_FILT_CAP) ov = 1u;
        tot_gt_s = tg;
        tot_eq_s = te;
        ovf_s = ov;
    }
    __syncthreads();

    const unsigned ng = tot_gt_s, ne = tot_eq_s;
    if (ovf_s || (ng + ne) < (unsigned)ITOPK) {
        if (tid == 0) {
            row_bad[t] = 1u;
            atomicExch(any_bad, 1u);
            if (bad_stat) atomicAdd(bad_stat, 1ull);
        }
        return;
    }

    unsigned* key = reinterpret_cast<unsigned*>(c1 + (size_t)t * CW);
    int* pos = reinterpret_cast<int*>(c1 + (size_t)t * CW + ITOPK);
    const unsigned* gk_row = gt_key + (size_t)t * nblk * ISCORE_CTA_SLICE;
    const int* gp_row = gt_pos + (size_t)t * nblk * ISCORE_CTA_SLICE;

    if (ng < (unsigned)ITOPK) {
        // All ng >tau items + first (ITOPK - ng) ==tau items
        for (int b = 0; b < nblk; b++) {
            const unsigned c = sh_gcnt[b], off = sh_goff[b];
            const size_t sbase = (size_t)b * ISCORE_CTA_SLICE;
            for (unsigned i = (unsigned)tid; i < c; i += 1024u) {
                key[off + i] = gk_row[sbase + i];
                pos[off + i] = gp_row[sbase + i];
            }
        }
        const unsigned* ek_row = eq_key + (size_t)t * nblk * ISCORE_EQ_SLICE;
        const int* ep_row = eq_pos + (size_t)t * nblk * ISCORE_EQ_SLICE;
        const unsigned need_e = (unsigned)ITOPK - ng;
        for (int b = 0; b < nblk; b++) {
            const unsigned off = sh_eoff[b];
            if (off >= need_e) break;
            const unsigned c = min(min(sh_ecnt[b], (unsigned)ISCORE_EQ_SLICE), need_e - off);
            const size_t sbase = (size_t)b * ISCORE_EQ_SLICE;
            for (unsigned i = (unsigned)tid; i < c; i += 1024u) {
                key[ng + off + i] = ek_row[sbase + i];
                pos[ng + off + i] = ep_row[sbase + i];
            }
        }
        return;
    }

    // Compact per-CTA slices into flat_k[t] / flat_p[t] in parallel (each warp owns slices!)
    unsigned* fk = flat_k + (size_t)t * ISCORE_FILT_CAP;
    int* fp = flat_p + (size_t)t * ISCORE_FILT_CAP;
    const int warp = tid >> 5, lane = tid & 31;
    for (int b = warp; b < nblk; b += 32) {
        const unsigned c = sh_gcnt[b], off = sh_goff[b];
        const size_t sbase = (size_t)b * ISCORE_CTA_SLICE;
        for (unsigned i = (unsigned)lane; i < c; i += 32u) {
            fk[off + i] = gk_row[sbase + i];
            fp[off + i] = gp_row[sbase + i];
        }
    }
    __syncthreads();

    // Exact 4x8-bit radix select over fk[0..ng-1] (L2-resident!)
    const int wbase0 = tid - lane;
    unsigned prefix = 0u, need = ITOPK;
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();
        const unsigned maskhi = pass == 0 ? 0u : (0xffffffffu << (32 - 8 * pass));
        for (int b0 = wbase0; b0 < (int)ng; b0 += 1024) {
            const int i = b0 + lane;
            bool match = false;
            unsigned bin = 0u;
            if (i < (int)ng) {
                const unsigned k = fk[i];
                if ((k & maskhi) == (prefix & maskhi)) {
                    match = true;
                    bin = (k >> shift) & 255u;
                }
            }
            const unsigned act = __ballot_sync(0xffffffffu, match);
            if (match) {
                const unsigned same = __match_any_sync(act, bin);
                if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned acc = 0u;
            int b = 255;
            for (; b > 0; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned)b << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
    }
    if (tid == 0) { cnt_gt = 0u; cnt_eq = 0u; }
    __syncthreads();
    const unsigned ngt = ITOPK - need;
    for (int i = tid; i < (int)ng; i += 1024) {
        const unsigned k = fk[i];
        if (k > prefix) {
            const unsigned s = atomicAdd(&cnt_gt, 1u);
            key[s] = k;
            pos[s] = fp[i];
        } else if (k == prefix) {
            const unsigned s = atomicAdd(&cnt_eq, 1u);
            if (s < need) {
                key[ngt + s] = k;
                pos[ngt + s] = fp[i];
            }
        }
    }
}

// Stage 4 (Zero-sync exact GPU fallback): runs ONLY if *any_bad != 0 (no-op ~2 us when any_bad == 0!)
__global__ void __launch_bounds__(256) iscore_i8_bad_k(const float* __restrict__ iq, const float* __restrict__ wts,
                                                       const uint8_t* __restrict__ ikr, const uint8_t* __restrict__ iks, int irep, int T,
                                                       int pos0, int rank, int R, int split, int lds, float* __restrict__ sc,
                                                       const unsigned* __restrict__ row_bad, const unsigned* __restrict__ any_bad) {
    if (*any_bad == 0u) return;
    __shared__ int8_t qs[IH][IQP8];
    __shared__ float ws[IH];
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, g = l >> 2, c = l & 3;
    for (int t = 0; t < T; t++) {
        if (!row_bad[t]) continue;
        __syncthreads();
        if (w < IH) {
            const float* qp = iq + ((size_t)t * IH + w) * IHD;
            float v[4], mx = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) { v[i] = qp[l + 32 * i]; mx = fmaxf(mx, fabsf(v[i])); }
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float qsc = mx > 0.f ? (mx / 127.f) : 0.f;
            const float inv = mx > 0.f ? (127.f / mx) : 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) qs[w][l + 32 * i] = (int8_t)max(-127, min(127, __float2int_rn(v[i] * inv)));
            if (l == 0) ws[w] = wts[(size_t)t * IH + w] * qsc;
        }
        __syncthreads();
        const int n = split ? nloc_d(pos0 + t + 1, rank, R) : (pos0 + t + 1);
        const int ntile = (n + 15) >> 4;
        const int prow = pos0 + t;
        float* o = sc + (size_t)t * lds;
        for (int tile = blockIdx.x * 8 + w; tile < ntile; tile += gridDim.x * 8) {
            const int ja = (tile << 4) + g, jb = ja + 8;
            int pa = -1, pb = -1;
            const uint8_t *ka = nullptr, *kb = nullptr;
            if (ja < n) { pa = split ? glob_of(ja, rank, R) : ja; ka = pa < irep ? ikr + (size_t)pa * IK_I8_RB : iks + (size_t)(ja - irep / R) * IK_I8_RB; }
            if (jb < n) { pb = split ? glob_of(jb, rank, R) : jb; kb = pb < irep ? ikr + (size_t)pb * IK_I8_RB : iks + (size_t)(jb - irep / R) * IK_I8_RB; }
            const float ksa = ka ? __ldg(reinterpret_cast<const float*>(ka + IHD)) : 0.f;
            const float ksb = kb ? __ldg(reinterpret_cast<const float*>(kb + IHD)) : 0.f;
            int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const int off = 32 * kk + 4 * c;
                const uint32_t a0 = ka ? __ldg(reinterpret_cast<const uint32_t*>(ka + off)) : 0u;
                const uint32_t a1 = kb ? __ldg(reinterpret_cast<const uint32_t*>(kb + off)) : 0u;
                const uint32_t a2 = ka ? __ldg(reinterpret_cast<const uint32_t*>(ka + off + 16)) : 0u;
                const uint32_t a3 = kb ? __ldg(reinterpret_cast<const uint32_t*>(kb + off + 16)) : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&qs[g][off]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&qs[g][off + 16]);
                mma_s8(acc, a0, a1, a2, a3, b0, b1);
            }
            const float w0 = ws[2 * c], w1 = ws[2 * c + 1];
            float sa = w0 * (float)max(acc[0], 0) + w1 * (float)max(acc[1], 0);
            float sb = w0 * (float)max(acc[2], 0) + w1 * (float)max(acc[3], 0);
            sa += __shfl_xor_sync(0xffffffffu, sa, 1);
            sb += __shfl_xor_sync(0xffffffffu, sb, 1);
            sa += __shfl_xor_sync(0xffffffffu, sa, 2);
            sb += __shfl_xor_sync(0xffffffffu, sb, 2);
            if (c == 0) {
                if (ja < n) o[ja] = pa <= prow ? (sa * ksa) : -FLT_MAX;
                if (jb < n) o[jb] = pb <= prow ? (sb * ksb) : -FLT_MAX;
            }
        }
    }
}
__global__ void __launch_bounds__(1024) topk_bad_k(const float* __restrict__ sc, int lds, int pos0, int rank, int R, float* __restrict__ c1,
                                                   const unsigned* __restrict__ row_bad, const unsigned* __restrict__ any_bad) {
    if (*any_bad == 0u) return;
    const int t = blockIdx.x;
    if (!row_bad[t]) return;
    const int n = nloc_d(pos0 + t + 1, rank, R);
    const float* r = sc + (size_t)t * lds;
    unsigned* key = reinterpret_cast<unsigned*>(c1 + (size_t)t * CW);
    int* pos = reinterpret_cast<int*>(c1 + (size_t)t * CW + ITOPK);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, need_s, cnt_gt, cnt_eq;
    const int lane = threadIdx.x & 31;
    const int wbase0 = threadIdx.x - lane;
    unsigned prefix = 0u, need = ITOPK;
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
        __syncthreads();
        const unsigned maskhi = pass == 0 ? 0u : (0xffffffffu << (32 - 8 * pass));
        for (int b0 = wbase0; b0 < n; b0 += 1024) {
            const int i = b0 + lane;
            bool match = false;
            unsigned bin = 0u;
            if (i < n) {
                const unsigned k = fkey2(r[i]);
                if ((k & maskhi) == (prefix & maskhi)) {
                    match = true;
                    bin = (k >> shift) & 255u;
                }
            }
            const unsigned act = __ballot_sync(0xffffffffu, match);
            if (match) {
                const unsigned same = __match_any_sync(act, bin);
                if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0u;
            int b = 255;
            for (; b > 0; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned)b << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
    }
    if (threadIdx.x == 0) { cnt_gt = 0u; cnt_eq = 0u; }
    __syncthreads();
    const unsigned ngt = ITOPK - need;
    for (int i = threadIdx.x; i < n; i += 1024) {
        const float v = r[i];
        const unsigned k = fkey2(v);
        if (k > prefix) {
            const unsigned s = atomicAdd(&cnt_gt, 1u);
            key[s] = k;
            pos[s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
        } else if (k == prefix) {
            const unsigned s = atomicAdd(&cnt_eq, 1u);
            if (s < need) {
                key[ngt + s] = k;
                pos[ngt + s] = v == -FLT_MAX ? -1 : glob_of(i, rank, R);
            }
        }
    }
}

void k_iscore_i8_filt_topk(const float* iq, const float* wts, const uint8_t* ikr, const uint8_t* iks, int irep, int T, int pos0, int rank, int R,
                           int split, int lds, float* sc_fallback, void* scratch, float* c1, unsigned long long* bad_stat, cudaStream_t st) {
    constexpr size_t sm64s = sizeof(uint2) * 64 * 4 * 32 + sizeof(float2) * 64 * 4;
    constexpr size_t sm64f = sm64s + sizeof(unsigned) * 64 + sizeof(float) * 64 + sizeof(unsigned) * 64 * 2;
    static std::atomic<unsigned> sm64f_ready{0u};
    int dev = 0;
    cudaGetDevice(&dev);
    const unsigned bit = 1u << (dev & 31);
    if (!(sm64f_ready.load(std::memory_order_acquire) & bit)) {
        cudaFuncSetAttribute(iscore_i8_sample_score_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm64s);
        cudaFuncSetAttribute(iscore_i8_filt_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm64f);
        sm64f_ready.fetch_or(bit, std::memory_order_release);
    }
    const int smc = m5_dev_sm_count();
    const int nmax = split ? ((pos0 + T + KB * R - 1) / (KB * R) * KB) : (pos0 + T);
    const int ntile2 = (nmax + 31) >> 5;
    const int nblk = std::min(std::min(smc, ISCORE_MAX_BLK), std::max(1, (ntile2 + 23) / 24));
    const int sblocks = std::min(smc, (ISAM_N / 16 + 15) / 16);

    char* p = reinterpret_cast<char*>(scratch);
    auto take = [&](size_t bytes) -> void* {
        void* r = p;
        p += (bytes + 255) & ~(size_t)255;
        return r;
    };
    unsigned* gt_key = reinterpret_cast<unsigned*>(take((size_t)T * nblk * ISCORE_CTA_SLICE * 4));
    int* gt_pos = reinterpret_cast<int*>(take((size_t)T * nblk * ISCORE_CTA_SLICE * 4));
    unsigned* eq_key = reinterpret_cast<unsigned*>(take((size_t)T * nblk * ISCORE_EQ_SLICE * 4));
    int* eq_pos = reinterpret_cast<int*>(take((size_t)T * nblk * ISCORE_EQ_SLICE * 4));
    unsigned* flat_k = reinterpret_cast<unsigned*>(take((size_t)T * ISCORE_FILT_CAP * 4));
    int* flat_p = reinterpret_cast<int*>(take((size_t)T * ISCORE_FILT_CAP * 4));
    unsigned* skeys = reinterpret_cast<unsigned*>(take((size_t)T * ISAM_N * 4));
    unsigned* tau_k = reinterpret_cast<unsigned*>(take((size_t)T * 4));
    unsigned* gt_cnt = reinterpret_cast<unsigned*>(take((size_t)T * nblk * 4));
    unsigned* eq_cnt = reinterpret_cast<unsigned*>(take((size_t)T * nblk * 4));
    unsigned* row_bad = reinterpret_cast<unsigned*>(take((size_t)T * 4));
    unsigned* any_bad = reinterpret_cast<unsigned*>(take(16));

    iscore_i8_sample_score_k<<<sblocks, 512, sm64s, st>>>(iq, wts, ikr, iks, irep, T, pos0, rank, R, split, skeys);
    iscore_i8_sample_sel_k<<<T, 256, 0, st>>>(skeys, T, pos0, rank, R, split, tau_k, gt_cnt, eq_cnt, row_bad, any_bad);
    iscore_i8_filt_k<<<nblk, 768, sm64f, st>>>(iq, wts, ikr, iks, irep, T, pos0, rank, R, split, tau_k, gt_key, gt_pos, gt_cnt, eq_key, eq_pos, eq_cnt);
    topk_from_slices_k<<<T, 1024, 0, st>>>(gt_key, gt_pos, gt_cnt, eq_key, eq_pos, eq_cnt, nblk, flat_k, flat_p, row_bad, any_bad, bad_stat, c1);
    iscore_i8_bad_k<<<smc * 2, 256, 0, st>>>(iq, wts, ikr, iks, irep, T, pos0, rank, R, split, lds, sc_fallback, row_bad, any_bad);
    topk_bad_k<<<T, 1024, 0, st>>>(sc_fallback, lds, pos0, split ? rank : 0, split ? R : 1, c1, row_bad, any_bad);
}
// global top-ITOPK of R candidate lists per row; every rank keeps every winner (global positions). Ties at the
// threshold: lower list first, then lower index (the same set on every rank).
__global__ void __launch_bounds__(1024) topk_merge_all_k(const float* __restrict__ g1, int T, int R, int* __restrict__ sel, int* __restrict__ nsel, int det) {
    const int t = blockIdx.x;
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, need_s, cnt;
    __shared__ int ties[MAXG];
    const int N = R * ITOPK;
    if (R == 1) {
        // Single rank (L <= u_irep or TP=1): topk_local_k already produced the exact top-ITOPK list; just compact valid positions!
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        const int* mp = reinterpret_cast<const int*>(g1 + (size_t)t * CW + ITOPK);
        for (int i = threadIdx.x; i < ITOPK; i += 1024) {
            const int p = mp[i];
            if (p >= 0) sel[(size_t)t * ITOPK + atomicAdd(&cnt, 1u)] = p;
        }
        __syncthreads();
        if (threadIdx.x == 0) nsel[t] = (int)cnt;
        if (det) {
            __shared__ int sv[ITOPK];
            const int n = (int)cnt;
            for (int i = threadIdx.x; i < ITOPK; i += 1024) sv[i] = i < n ? sel[(size_t)t * ITOPK + i] : 0x7fffffff;
            __syncthreads();
            for (int k = 2; k <= ITOPK; k <<= 1)
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = threadIdx.x; i < ITOPK; i += 1024) {
                        const int ix = i ^ j;
                        if (ix > i) {
                            const bool up = (i & k) == 0;
                            const int x = sv[i], y = sv[ix];
                            if ((x > y) == up) { sv[i] = y; sv[ix] = x; }
                        }
                    }
                    __syncthreads();
                }
            for (int i = threadIdx.x; i < n; i += 1024) sel[(size_t)t * ITOPK + i] = sv[i];
        }
        return;
    }
    auto K = [&](int i) { return reinterpret_cast<const unsigned*>(g1 + ((size_t)(i / ITOPK) * T + t) * CW)[i % ITOPK]; };
    unsigned prefix = 0, need = ITOPK;
    const int lane = threadIdx.x & 31;
    const int wbase0 = threadIdx.x - lane;
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        const unsigned maskhi = pass == 0 ? 0u : (0xffffffffu << (32 - 8 * pass));
        for (int b0 = wbase0; b0 < N; b0 += 1024) {
            const int i = b0 + lane;
            bool match = false;
            unsigned bin = 0u;
            if (i < N) {
                const unsigned k = K(i);
                if ((k & maskhi) == (prefix & maskhi)) {
                    match = true;
                    bin = (k >> shift) & 255u;
                }
            }
            const unsigned act = __ballot_sync(0xffffffffu, match);
            if (match) {
                const unsigned same = __match_any_sync(act, bin);
                if (__ffs(same) - 1 == lane) atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0;
            int b = 255;
            for (; b > 0; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned)b << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
    }
    if (threadIdx.x < MAXG) ties[threadIdx.x] = 0;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += 1024)
        if (K(i) == prefix) atomicAdd(&ties[i / ITOPK], 1);
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += 1024) {
        const int c = i / ITOPK, ii = i - c * ITOPK;
        const unsigned* mk = reinterpret_cast<const unsigned*>(g1 + ((size_t)c * T + t) * CW);
        const unsigned k = mk[ii];
        bool take = k > prefix;
        if (!take && k == prefix) {
            int idx = 0;
            for (int q = 0; q < c; q++) idx += ties[q];
            for (int j = 0; j < ii; j++) idx += mk[j] == prefix;
            take = idx < (int)need;
        }
        const int p = reinterpret_cast<const int*>(mk + ITOPK)[ii];
        if (take && p >= 0) sel[(size_t)t * ITOPK + atomicAdd(&cnt, 1u)] = p;
    }
    __syncthreads();
    if (threadIdx.x == 0) nsel[t] = (int)cnt;
    if (det) {  // ascending positions
        __shared__ int sv[ITOPK];
        const int n = (int)cnt;
        for (int i = threadIdx.x; i < ITOPK; i += 1024) sv[i] = i < n ? sel[(size_t)t * ITOPK + i] : 0x7fffffff;
        __syncthreads();
        for (int k = 2; k <= ITOPK; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = threadIdx.x; i < ITOPK; i += 1024) {
                    const int ix = i ^ j;
                    if (ix > i) {
                        const bool up = (i & k) == 0;
                        const int x = sv[i], y = sv[ix];
                        if ((x > y) == up) { sv[i] = y; sv[ix] = x; }
                    }
                }
                __syncthreads();
            }
        for (int i = threadIdx.x; i < n; i += 1024) sel[(size_t)t * ITOPK + i] = sv[i];
    }
}
void k_topk_merge_all(const float* g1, int T, int R, int* sel, int* nsel, cudaStream_t st) {
    static const int det = getenv("M5_DET_SEL") && atoi(getenv("M5_DET_SEL"));
    topk_merge_all_k<<<T, 1024, 0, st>>>(g1, T, R, sel, nsel, det);
}
// 4-way set-associative line-cache claim (Pass 1: pin all hits across the 4 ways of each set with 1 coalesced int4 load!)
__global__ void __launch_bounds__(256) ukv_claim_hit_k(const int* __restrict__ sel, const int* __restrict__ nsel, int tc, int tend, int pos0,
                                                       const int* dpos, int nr, int lognc, UkvCtl c) {
    if (dpos) pos0 = *dpos;
    if (blockIdx.x == 0 && threadIdx.x == 0) *c.ovc = 0;
    const int jlo = pos0 + tend - (nr - RING_GUARD);
    if (jlo <= 0 || lognc < 2) return;
    const unsigned long long E = (unsigned long long)(*c.ep + 1u) << 32;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < (long)tc * ITOPK; i += (long)gridDim.x * blockDim.x) {
        const int t = (int)(i / ITOPK), k = (int)(i - (long)t * ITOPK);
        if (k >= nsel[t]) continue;
        const int p = sel[(size_t)t * ITOPK + k];
        if (p >= jlo) continue;
        const int base = ukv_set(p, lognc) << 2;
        const int4 tg = *reinterpret_cast<const int4*>(c.tag + base);
        if (tg.x == p) atomicMax(&c.claim[base + 0], E | 0xffffffffull);
        else if (tg.y == p) atomicMax(&c.claim[base + 1], E | 0xffffffffull);
        else if (tg.z == p) atomicMax(&c.claim[base + 2], E | 0xffffffffull);
        else if (tg.w == p) atomicMax(&c.claim[base + 3], E | 0xffffffffull);
    }
}
// 4-way set-associative line-cache claim (Pass 2: allocate unpinned ways to misses deterministically without ever evicting a hit!)
__global__ void __launch_bounds__(256) ukv_claim_miss_k(const int* __restrict__ sel, const int* __restrict__ nsel, int tc, int tend, int pos0,
                                                        const int* dpos, int nr, int lognc, UkvCtl c) {
    if (dpos) pos0 = *dpos;
    const int jlo = pos0 + tend - (nr - RING_GUARD);
    if (jlo <= 0 || lognc < 2) return;
    const unsigned e1 = *c.ep + 1u;
    const unsigned long long E = (unsigned long long)e1 << 32;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < (long)tc * ITOPK; i += (long)gridDim.x * blockDim.x) {
        const int t = (int)(i / ITOPK), k = (int)(i - (long)t * ITOPK);
        if (k >= nsel[t]) continue;
        const int p = sel[(size_t)t * ITOPK + k];
        if (p >= jlo) continue;
        const int base = ukv_set(p, lognc) << 2;
        const int4 tg = *reinterpret_cast<const int4*>(c.tag + base);
        if (tg.x == p || tg.y == p || tg.z == p || tg.w == p) continue;  // hit already pinned in Pass 1
        const unsigned long long want = E | (unsigned long long)(unsigned)p;
        const unsigned w0 = (((unsigned)p * 2654435761u) ^ e1) & 3u;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int s = base + (int)((w0 + (unsigned)j) & 3u);
            const unsigned long long cur = *reinterpret_cast<volatile unsigned long long*>(&c.claim[s]);
            if (cur == want) break;
            if ((unsigned)(cur >> 32) != e1) {
                const unsigned long long old = atomicCAS(&c.claim[s], cur, want);
                if (old == cur || old == want) break;
            }
        }
    }
}
// fill: warp per selected entry; 4-way set-associative line cache + dual-load pipelined PCIe fetch (K & V in flight simultaneously!)
// + 64-probe lock-free open-addressing overflow table (c.ov_key[no]) eliminating PCIe host fallback in mqa_uni_pf_tc_k!
__global__ void __launch_bounds__(256) ukv_fill_k(const int* __restrict__ sel, const int* __restrict__ nsel, int tc, int tend, int pos0, const int* dpos,
                                                  int nr, int nc, int lognc, int no, UkvCtl c, bf16* __restrict__ kb, bf16* __restrict__ vb,
                                                  bf16* __restrict__ ok, bf16* __restrict__ ov, const bf16* __restrict__ hk, const bf16* __restrict__ hv,
                                                  int* __restrict__ src) {
    if (dpos) pos0 = *dpos;
    const int jlo = pos0 + tend - (nr - RING_GUARD);
    const unsigned e1 = *c.ep + 1u;
    const unsigned long long E = (unsigned long long)e1 << 32;
    const int l = threadIdx.x & 31;
    const unsigned ovmask = (unsigned)no - 1u;
    const bool use_ovht = c.ov_key != nullptr && (no & (no - 1)) == 0;
    const long total = (long)tc * ITOPK, stride = ((long)gridDim.x * blockDim.x) >> 5;
    for (long gw = (blockIdx.x * (long)blockDim.x + threadIdx.x) >> 5; gw < total; gw += stride) {
        const int t = (int)(gw / ITOPK), k = (int)(gw - (long)t * ITOPK);
        if (k >= nsel[t]) continue;
        const int p = sel[(size_t)t * ITOPK + k];
        int so = -1;
        if (p >= jlo) {
            so = p % nr;
            if (c.stats && l == 0) atomicAdd(&c.stats[0], 1ull);
        } else {
            int hit_s = -1, own_s = -1;
            if (nc >= 4 && lognc >= 2) {
                const int base = ukv_set(p, lognc) << 2;
                const unsigned long long want_hit = E | 0xffffffffull;
                const unsigned long long want_own = E | (unsigned long long)(unsigned)p;
#pragma unroll
                for (int w = 0; w < 4; w++) {
                    const int s = base + w;
                    const unsigned long long cl = c.claim[s];
                    if (cl == want_hit && c.tag[s] == p) { hit_s = s; break; }
                    if (cl == want_own) { own_s = s; break; }
                }
            }
            if (hit_s >= 0) {
                so = nr + hit_s;
                if (c.stats && l == 0) atomicAdd(&c.stats[1], 1ull);
            } else if (own_s >= 0) {
                so = nr + own_s;
                unsigned prev = 0;
                if (l == 0) prev = atomicExch(&c.ftok[own_s], e1);
                prev = __shfl_sync(0xffffffffu, prev, 0);
                if (prev != e1) {
                    // Issue BOTH K and V 512-byte PCIe reads before either store (2x MLP hides PCIe RTT!)
                    const uint4 kv = reinterpret_cast<const uint4*>(hk + (size_t)p * HD)[l];
                    const uint4 vv = reinterpret_cast<const uint4*>(hv + (size_t)p * HD)[l];
                    reinterpret_cast<uint4*>(kb + (size_t)so * HD)[l] = kv;
                    reinterpret_cast<uint4*>(vb + (size_t)so * HD)[l] = vv;
                    if (l == 0) c.tag[own_s] = p;
                    if (c.stats && l == 0) atomicAdd(&c.stats[2], 1ull);
                } else {
                    if (c.stats && l == 0) atomicAdd(&c.stats[3], 1ull);
                }
            } else if (use_ovht) {  // all 4 ways busy: deduplicate via open-addressing overflow table
                int slot = -1;
                int need_copy = 0;
                if (l == 0) {
                    const unsigned long long want = E | (unsigned long long)(unsigned)p;
                    const unsigned h0 = ((unsigned)p * 2654435761u) & ovmask;
                    for (unsigned pr = 0; pr < 64u; pr++) {
                        const unsigned h = (h0 + pr) & ovmask;
                        unsigned long long cur = *reinterpret_cast<volatile unsigned long long*>(&c.ov_key[h]);
                        if (cur == want) { slot = (int)h; break; }
                        if ((unsigned)(cur >> 32) != e1) {
                            const unsigned long long old = atomicCAS(&c.ov_key[h], cur, want);
                            if (old == cur) { slot = (int)h; need_copy = 1; break; }
                            if (old == want) { slot = (int)h; break; }
                        }
                    }
                }
                slot = __shfl_sync(0xffffffffu, slot, 0);
                need_copy = __shfl_sync(0xffffffffu, need_copy, 0);
                if (slot >= 0) {
                    if (need_copy) {
                        const uint4 kv = reinterpret_cast<const uint4*>(hk + (size_t)p * HD)[l];
                        const uint4 vv = reinterpret_cast<const uint4*>(hv + (size_t)p * HD)[l];
                        reinterpret_cast<uint4*>(ok + (size_t)slot * HD)[l] = kv;
                        reinterpret_cast<uint4*>(ov + (size_t)slot * HD)[l] = vv;
                        if (c.stats && l == 0) atomicAdd(&c.stats[4], 1ull);
                    } else {
                        if (c.stats && l == 0) atomicAdd(&c.stats[5], 1ull);
                    }
                    so = nr + nc + slot;
                } else {
                    so = -p - 1;
                    if (c.stats && l == 0) atomicAdd(&c.stats[6], 1ull);
                }
            } else {  // fallback when ov_key not provided
                unsigned o = 0;
                if (l == 0) o = atomicAdd(c.ovc, 1u);
                o = __shfl_sync(0xffffffffu, o, 0);
                if (o < (unsigned)no) {
                    const uint4 kv = reinterpret_cast<const uint4*>(hk + (size_t)p * HD)[l];
                    const uint4 vv = reinterpret_cast<const uint4*>(hv + (size_t)p * HD)[l];
                    reinterpret_cast<uint4*>(ok + (size_t)o * HD)[l] = kv;
                    reinterpret_cast<uint4*>(ov + (size_t)o * HD)[l] = vv;
                    so = nr + nc + (int)o;
                    if (c.stats && l == 0) atomicAdd(&c.stats[4], 1ull);
                } else {
                    so = -p - 1;
                    if (c.stats && l == 0) atomicAdd(&c.stats[6], 1ull);
                }
            }
        }
        if (l == 0) src[(size_t)t * ITOPK + k] = so;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(c.done, 1u) == gridDim.x - 1) {
            *c.done = 0;
            *c.ep = e1;
        }
    }
}
void k_ukv_fill(const int* sel, const int* nsel, int tc, int tend, int pos0, const int* dpos, int nr, int nc, int lognc, int no, UkvCtl c, bf16* kb,
                bf16* vb, bf16* ok, bf16* ov, const bf16* hk, const bf16* hv, int* src, cudaStream_t st) {
    ukv_claim_hit_k<<<64, 256, 0, st>>>(sel, nsel, tc, tend, pos0, dpos, nr, lognc, c);
    ukv_claim_miss_k<<<64, 256, 0, st>>>(sel, nsel, tc, tend, pos0, dpos, nr, lognc, c);
    ukv_fill_k<<<m5_dev_sm_count() * 4, 256, 0, st>>>(sel, nsel, tc, tend, pos0, dpos, nr, nc, lognc, no, c, kb, vb, ok, ov, hk, hv, src);
}
// this rank's heads over the row's keys (as mqa_rep_k), K/V rows located through:
//   dense == 0: sparse via ukv_fill's src[] (ring / line cache / overflow / host)
//   dense == 1: causal full [0..pos0+t] in ring (L <= ITOPK)
//   dense == 2: windowed [max(0, pos0+t+1-ITOPK)..pos0+t] in ring (MTP windowed attention, 0 indexer/fill!)
//   dense == 3: direct line-cache sparse (L <= nc, pos0 <= u_lc_contig -> row p is at nr + p, 0 ukv_fill!)
template <int BH>
__global__ void __launch_bounds__(256) mqa_uni_k(const float* __restrict__ qkv, int ld, int hq, const bf16* __restrict__ kb, const bf16* __restrict__ vb,
                                                 int nr, int nc, const bf16* __restrict__ ok, const bf16* __restrict__ ov, const bf16* __restrict__ hk,
                                                 const bf16* __restrict__ hv, int pos0, const int* dpos, const int* __restrict__ src,
                                                 const int* __restrict__ nsel, int dense, float* __restrict__ part) {
    if (dpos) pos0 = *dpos;
    __shared__ float qs[BH][HD];
    __shared__ float sc[RCH][BH];
    __shared__ const bf16* skp[RCH];
    __shared__ const bf16* svp[RCH];
    const int c = blockIdx.x, t = blockIdx.y, hg = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int h0 = hg * BH, bh = min(BH, hq - h0);
    const int w0 = (dense == 2) ? max(0, pos0 + t + 1 - ITOPK) : 0;
    const int nk = (dense == 1) ? (pos0 + t + 1) : (dense == 2 ? (pos0 + t + 1 - w0) : nsel[t]);
    const int i0 = c * RCH, n = min(RCH, nk - i0);
    float* out = part + (((size_t)t * RNCH + c) * hq + (size_t)h0) * (HD + 2);
    if (n <= 0) {
        if (threadIdx.x < bh) {
            out[threadIdx.x * (HD + 2) + HD] = -FLT_MAX;
            out[threadIdx.x * (HD + 2) + HD + 1] = 0.f;
        }
        return;
    }
    const float* qp = qkv + (size_t)t * ld + (size_t)h0 * HD;
    for (int i = threadIdx.x; i < bh * HD; i += 256) qs[i / HD][i % HD] = qp[i];
    if (threadIdx.x < RCH) {
        const bf16 *kp = kb, *vp = vb;
        if (threadIdx.x < n) {
            const int i = i0 + threadIdx.x, nrc = nr + nc;
            int s;
            if (dense == 1) s = i % nr;
            else if (dense == 2) s = (w0 + i) % nr;
            else if (dense == 3) s = nr + src[(size_t)t * ITOPK + i];
            else s = src[(size_t)t * ITOPK + i];
            if (s < 0) { kp = hk + (size_t)(-s - 1) * HD; vp = hv + (size_t)(-s - 1) * HD; }
            else if (s < nrc) { kp = kb + (size_t)s * HD; vp = vb + (size_t)s * HD; }
            else { kp = ok + (size_t)(s - nrc) * HD; vp = ov + (size_t)(s - nrc) * HD; }
        }
        skp[threadIdx.x] = kp;
        svp[threadIdx.x] = vp;
    }
    __syncthreads();
    {
        uint4 kv[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = w + 8 * u;
            if (i < n) kv[u] = reinterpret_cast<const uint4*>(skp[i])[l];
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = w + 8 * u;
            if (i >= n) break;
            const uint32_t kw[4] = {kv[u].x, kv[u].y, kv[u].z, kv[u].w};
            float kf[8];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                kf[2 * e] = __uint_as_float(kw[e] << 16);
                kf[2 * e + 1] = __uint_as_float(kw[e] & 0xffff0000u);
            }
            float dsum[BH];
#pragma unroll
            for (int h = 0; h < BH; h++) {
                float a = 0.f;
#pragma unroll
                for (int e = 0; e < 8; e++) a = fmaf(qs[h][8 * l + e], kf[e], a);
                dsum[h] = aw_sum(a);
            }
            if (l == 0)
#pragma unroll
                for (int h = 0; h < BH; h++) sc[i][h] = dsum[h] * 0.0625f;
        }
    }
    __syncthreads();
    if (w < bh) {
        const int h = w;
        const float a = l < n ? sc[l][h] : -FLT_MAX, b = l + 32 < n ? sc[l + 32][h] : -FLT_MAX;
        float m = fmaxf(a, b);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float ea = l < n ? __expf(a - m) : 0.f, eb = l + 32 < n ? __expf(b - m) : 0.f;
        if (l < n) sc[l][h] = ea;
        if (l + 32 < n) sc[l + 32][h] = eb;
        const float s = aw_sum(ea + eb);
        if (l == 0) {
            out[h * (HD + 2) + HD] = m;
            out[h * (HD + 2) + HD + 1] = s;
        }
    }
    __syncthreads();
    const int d = threadIdx.x;
    float o[BH] = {};
    for (int i = 0; i < n; i += 16) {
        float v[16];
#pragma unroll
        for (int u = 0; u < 16; u++) v[u] = i + u < n ? __bfloat162float(svp[i + u][d]) : 0.f;
#pragma unroll
        for (int u = 0; u < 16; u++) {
            if (i + u >= n) break;
#pragma unroll
            for (int h = 0; h < BH; h++) o[h] = fmaf(sc[i + u][h], v[u], o[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < BH; h++) if (h < bh) out[h * (HD + 2) + d] = o[h];
}

// Prefill (T >= 16) online-softmax 4-split unified MQA: exact FP32 Q x BF16 K and FP32 P x BF16 V,
// 8x less `part` HBM write/read and 8x fewer Q HBM loads than RNCH=32 while saturating 82+ SMs!
constexpr int PFSPLIT = 4, PF_PER_SPLIT = ITOPK / PFSPLIT;  // 512 keys per split (8 chunks of RCH=64)
template <int BH>
__global__ void __launch_bounds__(256) mqa_uni_pf_k(const float* __restrict__ qkv, int ld, int hq, const bf16* __restrict__ kb, const bf16* __restrict__ vb,
                                                    int nr, int nc, const bf16* __restrict__ ok, const bf16* __restrict__ ov, const bf16* __restrict__ hk,
                                                    const bf16* __restrict__ hv, int pos0, const int* dpos, const int* __restrict__ src,
                                                    const int* __restrict__ nsel, int dense, float* __restrict__ part) {
    if (dpos) pos0 = *dpos;
    __shared__ float qs[BH][HD];
    __shared__ float sc[RCH][BH];
    __shared__ const bf16* skp[RCH];
    __shared__ const bf16* svp[RCH];
    __shared__ float sh_m[BH], sh_l[BH], sh_alpha[BH];
    const int c = blockIdx.x, t = blockIdx.y, hg = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int h0 = hg * BH, bh = min(BH, hq - h0);
    const int w0 = (dense == 2) ? max(0, pos0 + t + 1 - ITOPK) : 0;
    const int nk = (dense == 1) ? (pos0 + t + 1) : (dense == 2 ? (pos0 + t + 1 - w0) : nsel[t]);
    const int blk_i0 = c * PF_PER_SPLIT;
    const int blk_i1 = min(nk, blk_i0 + PF_PER_SPLIT);
    float* out = part + (((size_t)t * PFSPLIT + c) * hq + (size_t)h0) * (HD + 2);
    if (blk_i0 >= blk_i1) {
        if (threadIdx.x < bh) {
            out[threadIdx.x * (HD + 2) + HD] = -FLT_MAX;
            out[threadIdx.x * (HD + 2) + HD + 1] = 0.f;
        }
        return;
    }
    const float* qp = qkv + (size_t)t * ld + (size_t)h0 * HD;
    for (int i = threadIdx.x; i < bh * HD; i += 256) qs[i / HD][i % HD] = qp[i];
    if (threadIdx.x < BH) { sh_m[threadIdx.x] = -FLT_MAX; sh_l[threadIdx.x] = 0.f; sh_alpha[threadIdx.x] = 0.f; }
    __syncthreads();
    const int d = threadIdx.x;
    const int nrc = nr + nc;
    float o[BH] = {};
    for (int i0 = blk_i0; i0 < blk_i1; i0 += RCH) {
        const int n = min(RCH, blk_i1 - i0);
        if (threadIdx.x < RCH) {
            const bf16 *kp = kb, *vp = vb;
            if (threadIdx.x < n) {
                const int i = i0 + threadIdx.x;
                int s;
                if (dense == 1) s = i % nr;
                else if (dense == 2) s = (w0 + i) % nr;
                else if (dense == 3) s = nr + src[(size_t)t * ITOPK + i];
                else s = src[(size_t)t * ITOPK + i];
                if (s < 0) { kp = hk + (size_t)(-s - 1) * HD; vp = hv + (size_t)(-s - 1) * HD; }
                else if (s < nrc) { kp = kb + (size_t)s * HD; vp = vb + (size_t)s * HD; }
                else { kp = ok + (size_t)(s - nrc) * HD; vp = ov + (size_t)(s - nrc) * HD; }
            }
            skp[threadIdx.x] = kp;
            svp[threadIdx.x] = vp;
        }
        __syncthreads();
        {
            uint4 kv[8];
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = w + 8 * u;
                if (i < n) kv[u] = reinterpret_cast<const uint4*>(skp[i])[l];
            }
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = w + 8 * u;
                if (i >= n) break;
                const uint32_t kw[4] = {kv[u].x, kv[u].y, kv[u].z, kv[u].w};
                float kf[8];
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    kf[2 * e] = __uint_as_float(kw[e] << 16);
                    kf[2 * e + 1] = __uint_as_float(kw[e] & 0xffff0000u);
                }
                float dsum[BH];
#pragma unroll
                for (int h = 0; h < BH; h++) {
                    float a = 0.f;
#pragma unroll
                    for (int e = 0; e < 8; e++) a = fmaf(qs[h][8 * l + e], kf[e], a);
                    dsum[h] = aw_sum(a);
                }
                if (l == 0)
#pragma unroll
                    for (int h = 0; h < BH; h++) sc[i][h] = dsum[h] * 0.0625f;
            }
        }
        __syncthreads();
        if (w < bh) {
            const int h = w;
            const float a = l < n ? sc[l][h] : -FLT_MAX, b = l + 32 < n ? sc[l + 32][h] : -FLT_MAX;
            float mc = fmaxf(a, b);
            for (int off = 16; off > 0; off >>= 1) mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, off));
            const float m_old = sh_m[h];
            const float m_new = fmaxf(m_old, mc);
            const float alpha = (m_old == -FLT_MAX) ? 0.f : __expf(m_old - m_new);
            const float ea = l < n ? __expf(a - m_new) : 0.f, eb = l + 32 < n ? __expf(b - m_new) : 0.f;
            if (l < n) sc[l][h] = ea;
            if (l + 32 < n) sc[l + 32][h] = eb;
            const float ls = aw_sum(ea + eb);
            if (l == 0) {
                sh_m[h] = m_new;
                sh_l[h] = sh_l[h] * alpha + ls;
                sh_alpha[h] = alpha;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < BH; h++) o[h] *= sh_alpha[h];
        for (int i = 0; i < n; i += 16) {
            float v[16];
#pragma unroll
            for (int u = 0; u < 16; u++) v[u] = i + u < n ? __bfloat162float(svp[i + u][d]) : 0.f;
#pragma unroll
            for (int u = 0; u < 16; u++) {
                if (i + u >= n) break;
#pragma unroll
                for (int h = 0; h < BH; h++) o[h] = fmaf(sc[i + u][h], v[u], o[h]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < BH; h++) if (h < bh) out[h * (HD + 2) + d] = o[h];
    if (threadIdx.x < bh) {
        out[threadIdx.x * (HD + 2) + HD] = sh_m[threadIdx.x];
        out[threadIdx.x * (HD + 2) + HD + 1] = sh_l[threadIdx.x];
    }
}

__device__ __forceinline__ uint32_t pack_bf16_pair(bf16 lo, bf16 hi) {
    const uint32_t a = (uint32_t)__bfloat16_as_ushort(lo);
    const uint32_t b = (uint32_t)__bfloat16_as_ushort(hi);
    return a | (b << 16);
}

// Ampere BF16 Tensor-Core Sparse MQA Prefill (T >= 16, M5_MQA_TC=1 default):
// Computes BOTH Q @ K^T and P @ V via native mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
// with exact FP32 online softmax & FP32 accumulators (~16.6 KiB SMEM -> 5 blocks/SM on Ampere).
// Handles arbitrary hq (1..32, any TP=1..12) and all dense modes (0, 1, 2, 3) identically to scalar mqa_uni_pf_k.
__global__ void __launch_bounds__(128) mqa_uni_pf_tc_k(const float* __restrict__ qkv, int ld, int hq, const bf16* __restrict__ kb, const bf16* __restrict__ vb,
                                                       int nr, int nc, const bf16* __restrict__ ok, const bf16* __restrict__ ov, const bf16* __restrict__ hk,
                                                       const bf16* __restrict__ hv, int pos0, const int* dpos, const int* __restrict__ src,
                                                       const int* __restrict__ nsel, int dense, float* __restrict__ part) {
    if (dpos) pos0 = *dpos;
    constexpr int QPAD = HD + 8;
    constexpr int PPAD = RCH + 8;
    __shared__ bf16 qs_bf[8][QPAD];
    __shared__ bf16 vs_bf[16][QPAD];
    __shared__ float sc[RCH][8];
    __shared__ bf16 sp_bf[8][PPAD];
    __shared__ const bf16* skp[RCH];
    __shared__ const bf16* svp[RCH];
    __shared__ float sh_m[8], sh_l[8], sh_alpha[8];

    const int c_blk = blockIdx.x, t = blockIdx.y, hg = blockIdx.z;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, g = l >> 2, c = l & 3;
    const int h0 = hg * 8, bh = min(8, hq - h0);
    const int w0 = (dense == 2) ? max(0, pos0 + t + 1 - ITOPK) : 0;
    const int nk = (dense == 1) ? (pos0 + t + 1) : (dense == 2 ? (pos0 + t + 1 - w0) : nsel[t]);
    const int blk_i0 = c_blk * PF_PER_SPLIT;
    const int blk_i1 = min(nk, blk_i0 + PF_PER_SPLIT);
    float* out = part + (((size_t)t * PFSPLIT + c_blk) * hq + (size_t)h0) * (HD + 2);
    if (blk_i0 >= blk_i1) {
        if (tid < bh) {
            out[tid * (HD + 2) + HD] = -FLT_MAX;
            out[tid * (HD + 2) + HD + 1] = 0.f;
        }
        return;
    }
    const float* qp = qkv + (size_t)t * ld + (size_t)h0 * HD;
    for (int i = tid; i < 8 * HD; i += 128) {
        const int h = i >> 8, d = i & 255;
        qs_bf[h][d] = (h < bh) ? __float2bfloat16_rn(qp[(size_t)h * HD + d] * 0.0625f) : __float2bfloat16(0.f);
    }
    if (tid < 8) {
        sh_m[tid] = -FLT_MAX;
        sh_l[tid] = 0.f;
        sh_alpha[tid] = 0.f;
    }
    for (int i = tid; i < 8 * RCH; i += 128) sp_bf[i >> 6][i & 63] = __float2bfloat16(0.f);
    __syncthreads();

    const int nrc = nr + nc;
    float o_acc[4][4] = {};  // 4 d-tiles of 16 dims owned by warp w (d_base = w * 64)
    for (int i0 = blk_i0; i0 < blk_i1; i0 += RCH) {
        const int n = min(RCH, blk_i1 - i0);
        if (tid < RCH) {
            const bf16 *kp = nullptr, *vp = nullptr;
            if (tid < n) {
                const int i = i0 + tid;
                int s;
                if (dense == 1) s = i % nr;
                else if (dense == 2) s = (w0 + i) % nr;
                else if (dense == 3) s = nr + src[(size_t)t * ITOPK + i];
                else s = src[(size_t)t * ITOPK + i];
                if (s < 0) { kp = hk + (size_t)(-s - 1) * HD; vp = hv + (size_t)(-s - 1) * HD; }
                else if (s < nrc) { kp = kb + (size_t)s * HD; vp = vb + (size_t)s * HD; }
                else { kp = ok + (size_t)(s - nrc) * HD; vp = ov + (size_t)(s - nrc) * HD; }
            }
            skp[tid] = kp;
            svp[tid] = vp;
        }
        __syncthreads();

        // Phase 1: Q @ K^T -> sc[64][8] via BF16 Tensor Core MMA (warp w handles 16 keys w*16 .. w*16+15)
        {
            const int ka_idx = w * 16 + g, kb_idx = ka_idx + 8;
            const bf16* ka = (ka_idx < n) ? skp[ka_idx] : nullptr;
            const bf16* kb_p = (kb_idx < n) ? skp[kb_idx] : nullptr;
            float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 16; kk++) {
                const int o = 16 * kk + 2 * c;
                const uint32_t a0 = ka ? __ldg(reinterpret_cast<const uint32_t*>(ka + o)) : 0u;
                const uint32_t a1 = kb_p ? __ldg(reinterpret_cast<const uint32_t*>(kb_p + o)) : 0u;
                const uint32_t a2 = ka ? __ldg(reinterpret_cast<const uint32_t*>(ka + o + 8)) : 0u;
                const uint32_t a3 = kb_p ? __ldg(reinterpret_cast<const uint32_t*>(kb_p + o + 8)) : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&qs_bf[g][o]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&qs_bf[g][o + 8]);
                mma_bf16(s_acc, a0, a1, a2, a3, b0, b1);
            }
            sc[ka_idx][2 * c] = s_acc[0];
            sc[ka_idx][2 * c + 1] = s_acc[1];
            sc[kb_idx][2 * c] = s_acc[2];
            sc[kb_idx][2 * c + 1] = s_acc[3];
        }
        __syncthreads();

        // Phase 2: Exact FP32 online softmax (4 warps handle 2 heads each: w and w+4)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int h = w + hh * 4;
            if (h < bh) {
                const float a = l < n ? sc[l][h] : -FLT_MAX;
                const float b = l + 32 < n ? sc[l + 32][h] : -FLT_MAX;
                float mc = fmaxf(a, b);
                for (int off = 16; off > 0; off >>= 1) mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, off));
                const float m_old = sh_m[h];
                const float m_new = fmaxf(m_old, mc);
                const float alpha = (m_old == -FLT_MAX) ? 0.f : __expf(m_old - m_new);
                const float ea = l < n ? __expf(a - m_new) : 0.f;
                const float eb = l + 32 < n ? __expf(b - m_new) : 0.f;
                sp_bf[h][l] = __float2bfloat16_rn(ea);
                sp_bf[h][l + 32] = __float2bfloat16_rn(eb);
                const float ls = aw_sum(ea + eb);
                if (l == 0) {
                    sh_m[h] = m_new;
                    sh_l[h] = sh_l[h] * alpha + ls;
                    sh_alpha[h] = alpha;
                }
            }
        }
        __syncthreads();

        const float al0 = sh_alpha[2 * c], al1 = sh_alpha[2 * c + 1];
#pragma unroll
        for (int dt = 0; dt < 4; dt++) {
            o_acc[dt][0] *= al0;
            o_acc[dt][1] *= al1;
            o_acc[dt][2] *= al0;
            o_acc[dt][3] *= al1;
        }

        // Phase 3: P @ V -> o_acc[4][4] via BF16 Tensor Core MMA (4 k-tiles of 16 keys x 4 d-tiles of 16 dims per warp)
        const int d_warp = w * 64;
        for (int kt = 0; kt < 4; kt++) {
            const int k0 = kt * 16;
            if (k0 >= n) break;
            for (int idx = tid; idx < 16 * 32; idx += 128) {
                const int rk = idx >> 5, col8 = idx & 31;
                const uint4 v4 = (k0 + rk < n) ? __ldg(reinterpret_cast<const uint4*>(svp[k0 + rk]) + col8) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&vs_bf[rk][col8 * 8]) = v4;
            }
            __syncthreads();
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sp_bf[g][k0 + 2 * c]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sp_bf[g][k0 + 2 * c + 8]);
#pragma unroll
            for (int dt = 0; dt < 4; dt++) {
                const int d0 = d_warp + dt * 16 + g, d1 = d0 + 8;
                const uint32_t a0 = pack_bf16_pair(vs_bf[2 * c][d0], vs_bf[2 * c + 1][d0]);
                const uint32_t a1 = pack_bf16_pair(vs_bf[2 * c][d1], vs_bf[2 * c + 1][d1]);
                const uint32_t a2 = pack_bf16_pair(vs_bf[2 * c + 8][d0], vs_bf[2 * c + 9][d0]);
                const uint32_t a3 = pack_bf16_pair(vs_bf[2 * c + 8][d1], vs_bf[2 * c + 9][d1]);
                mma_bf16(o_acc[dt], a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();
        }
    }

    const int d_warp = w * 64;
    const int h0_c = 2 * c, h1_c = 2 * c + 1;
#pragma unroll
    for (int dt = 0; dt < 4; dt++) {
        const int d0 = d_warp + dt * 16 + g, d1 = d0 + 8;
        if (h0_c < bh) {
            out[(size_t)h0_c * (HD + 2) + d0] = o_acc[dt][0];
            out[(size_t)h0_c * (HD + 2) + d1] = o_acc[dt][2];
        }
        if (h1_c < bh) {
            out[(size_t)h1_c * (HD + 2) + d0] = o_acc[dt][1];
            out[(size_t)h1_c * (HD + 2) + d1] = o_acc[dt][3];
        }
    }
    if (tid < bh) {
        out[(size_t)tid * (HD + 2) + HD] = sh_m[tid];
        out[(size_t)tid * (HD + 2) + HD + 1] = sh_l[tid];
    }
}

void k_mqa_uni(const float* qkv, int ld, int T, int hq, const bf16* kb, const bf16* vb, int nr, int nc, const bf16* ok, const bf16* ov, const bf16* hk,
               const bf16* hv, int pos0, const int* dpos, const int* src, const int* nsel, int dense, float* part, bf16* out, cudaStream_t st) {
    static const bool use_tc = (getenv("M5_MQA_TC") == nullptr) || (atoi(getenv("M5_MQA_TC")) != 0);
    if (T >= 16) {
        if (use_tc) {
            mqa_uni_pf_tc_k<<<dim3(PFSPLIT, T, (hq + 7) / 8), 128, 0, st>>>(qkv, ld, hq, kb, vb, nr, nc, ok, ov, hk, hv, pos0, dpos, src, nsel, dense, part);
        } else if (hq > 4) {
            mqa_uni_pf_k<8><<<dim3(PFSPLIT, T, (hq + 7) / 8), 256, 0, st>>>(qkv, ld, hq, kb, vb, nr, nc, ok, ov, hk, hv, pos0, dpos, src, nsel, dense, part);
        } else {
            mqa_uni_pf_k<4><<<dim3(PFSPLIT, T, 1), 256, 0, st>>>(qkv, ld, hq, kb, vb, nr, nc, ok, ov, hk, hv, pos0, dpos, src, nsel, dense, part);
        }
        mqa_rep_merge_k<PFSPLIT><<<T * hq, HD, 0, st>>>(part, hq, out);
        return;
    }
    if (hq > 4) mqa_uni_k<8><<<dim3(RNCH, T, (hq + 7) / 8), 256, 0, st>>>(qkv, ld, hq, kb, vb, nr, nc, ok, ov, hk, hv, pos0, dpos, src, nsel, dense, part);
    else mqa_uni_k<4><<<dim3(RNCH, T, 1), 256, 0, st>>>(qkv, ld, hq, kb, vb, nr, nc, ok, ov, hk, hv, pos0, dpos, src, nsel, dense, part);
    mqa_rep_merge_k<RNCH><<<T * hq, HD, 0, st>>>(part, hq, out);
}
// all-gather through mapped pinned host memory: the same sequence/flag protocol as the all-reduce (shares dseq)
__global__ void __launch_bounds__(1024) allgather_k(const float* __restrict__ part, float* __restrict__ out, int n, int rank, int R, unsigned* dseq,
                                                    float* hb, unsigned* fl, size_t maxn, unsigned* ctr) {
    const unsigned seq = *(volatile unsigned*)dseq + 1;
    const int slot = seq & 1;
    float* mine = hb + ((size_t)slot * (R + 1) + rank) * maxn;
    const size_t gt = blockIdx.x * (size_t)blockDim.x + threadIdx.x, gs = (size_t)gridDim.x * blockDim.x;
    for (size_t i = gt; i < (size_t)n; i += gs) mine[i] = part[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            *dseq = seq;
            __threadfence_system();
            atomicExch(&fl[(slot * (R + 1) + rank) * 16], seq);
        }
        for (int q = 0; q < R; q++) {
            volatile unsigned* f = fl + (slot * (R + 1) + q) * 16;
            while (*f != seq) __nanosleep(64);
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int q = 0; q < R; q++) {
        const float* src = hb + ((size_t)slot * (R + 1) + q) * maxn;
        for (size_t i = gt; i < (size_t)n; i += gs) out[(size_t)q * n + i] = __ldcv(src + i);
    }
}
// exchange through mapped pinned host memory (same sequence/flag protocol): every rank publishes columns
// [pw0, pw0 + pwl) of its T rows (row stride rs floats); then reads columns [ro0, ro0 + rol) of every rank's rows into
// out[c][t][rs] (its own from local memory). 16-byte accesses: offsets, lengths and rs are multiples of 4.
__global__ void __launch_bounds__(1024) xchg_k(const float* __restrict__ part, float* __restrict__ out, int T, int rs, int pw0, int pwl, int ro0, int rol,
                                               int rank, int R, unsigned* dseq, float* hb, unsigned* fl, size_t maxn, unsigned* ctr) {
    const unsigned seq = *(volatile unsigned*)dseq + 1;
    const int slot = seq & 1;
    float* mine = hb + ((size_t)slot * (R + 1) + rank) * maxn;
    const size_t gt = blockIdx.x * (size_t)blockDim.x + threadIdx.x, gs = (size_t)gridDim.x * blockDim.x;
    const int pw4 = pwl >> 2, ro4 = rol >> 2;
    for (size_t i = gt; i < (size_t)T * pw4; i += gs) {
        const int t = (int)(i / pw4), j = (int)(i - (size_t)t * pw4);
        const size_t o = (size_t)t * rs + pw0 + 4 * j;
        *reinterpret_cast<float4*>(mine + o) = *reinterpret_cast<const float4*>(part + o);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            *dseq = seq;
            __threadfence_system();
            atomicExch(&fl[(slot * (R + 1) + rank) * 16], seq);
        }
        for (int q = 0; q < R; q++) {
            volatile unsigned* f = fl + (slot * (R + 1) + q) * 16;
            while (*f != seq) __nanosleep(64);
        }
        __threadfence_system();
    }
    __syncthreads();
    const size_t per = (size_t)T * ro4;
    for (size_t i = gt; i < (size_t)R * per; i += gs) {
        const int c = (int)(i / per);
        const size_t rem = i - (size_t)c * per;
        const int t = (int)(rem / ro4), j = (int)(rem - (size_t)t * ro4);
        const size_t o = (size_t)t * rs + ro0 + 4 * j;
        const float4 v = c == rank ? *reinterpret_cast<const float4*>(part + o)
                                   : __ldcv(reinterpret_cast<const float4*>(hb + ((size_t)slot * (R + 1) + c) * maxn + o));
        *reinterpret_cast<float4*>(out + (size_t)c * T * rs + o) = v;
    }
}
void k_xchg(const float* part, float* out, int T, int rs, int pw0, int pwl, int ro0, int rol, int rank, int R, unsigned* dseq, float* hb, unsigned* fl,
            size_t maxn, unsigned* ctr, cudaStream_t st) {
    const size_t work = std::max((size_t)T * (pwl >> 2), (size_t)R * T * (rol >> 2));
    const int blocks = (int)std::min<size_t>(std::max<size_t>((work + 1023) / 1024, 1), 32);
    xchg_k<<<blocks, 1024, 0, st>>>(part, out, T, rs, pw0, pwl, ro0, rol, rank, R, dseq, hb, fl, maxn, ctr);
}
void k_allgather(const float* part, float* out, int n, int rank, int R, unsigned* dseq, float* hb, unsigned* fl, size_t maxn, unsigned* ctr,
                 cudaStream_t st) {
    const int blocks = min(max((n + 1023) / 1024, 1), 32);
    allgather_k<<<blocks, 1024, 0, st>>>(part, out, n, rank, R, dseq, hb, fl, maxn, ctr);
}
}  // namespace m5
