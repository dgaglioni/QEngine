// ---------------------------------------------------------------- router

// logits [n][384] -> ids [n][6] (top-6 of sqrt(softplus) + bias, descending), w [n][6] = s / sum * 1.5;
// warp per row
// slot / margin (R7 cache-aware routing, decode): a chosen expert without a VRAM slot (slot[e] < 0) is replaced by the
// best resident expert not chosen yet if its choice score (score + bias) is within `margin` of the chosen one's
__global__ void k_route(const float* logits, const float* bias, int n, int* ids, float* w, const int* slot = nullptr,
                        float margin = -1.f, const int* dslot = nullptr, float dropw = 0.f) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= n) return;
    float sv[NE / 32], cv[NE / 32];
    for (int j = 0; j < NE / 32; j++) {
        int e = j * 32 + lane;
        // Hy4-flash: moe_router_use_sigmoid = true (DSV4 used sqrt(softplus))
        sv[j] = 1.f / (1.f + expf(-logits[(size_t)i * NE + e]));
        cv[j] = sv[j] + bias[e];
    }
    int sel[TOPK];
    float ss[TOPK], cs[TOPK], sum = 0.f;
    for (int k = 0; k < TOPK; k++) {
        float best = -INFINITY;
        int be = 1 << 30;
        for (int j = 0; j < NE / 32; j++) {
            int e = j * 32 + lane;
            if (cv[j] > best || (cv[j] == best && e < be)) {
                best = cv[j];
                be = e;
            }
        }
        for (int o = 16; o; o >>= 1) {
            float ob = __shfl_xor_sync(0xffffffffu, best, o);
            int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
            }
        }
        if (be >= NE) {   // review r8 L1: NaN / -inf logits row: a valid id (k), weight from sv (no out-of-bounds reads)
            be = k;
            best = -INFINITY;
        }
        sel[k] = be;
        cs[k] = best;
        int jj = be / 32;
        float sc = __shfl_sync(0xffffffffu, sv[jj], be & 31);
        ss[k] = sc;
        if ((be & 31) == lane) cv[jj] = -INFINITY;
    }
    if (slot && margin >= 0.f) {
        margin = fminf(margin, 1e30f);   // review r7 L9: +inf would let an already chosen (-inf) expert through
        bool res[NE / 32];   // resident: an FP4 slot, or a cb3 pool slot (review r7 L7)
        for (int j = 0; j < NE / 32; j++) res[j] = slot[j * 32 + lane] >= 0 || (dslot && dslot[j * 32 + lane] >= 0);
        for (int k = 0; k < TOPK; k++) {
            if (sel[k] >= NE) continue;   // review r7 L9: degenerate (all NaN / -inf) row
            if (slot[sel[k]] >= 0 || (dslot && dslot[sel[k]] >= 0)) continue;
            float best = -INFINITY;
            int be = 1 << 30;
            for (int j = 0; j < NE / 32; j++) {
                int e = j * 32 + lane;
                if (res[j] && (cv[j] > best || (cv[j] == best && e < be))) {
                    best = cv[j];
                    be = e;
                }
            }
            for (int o = 16; o; o >>= 1) {
                float ob = __shfl_xor_sync(0xffffffffu, best, o);
                int oe = __shfl_xor_sync(0xffffffffu, be, o);
                if (ob > best || (ob == best && oe < be)) {
                    best = ob;
                    be = oe;
                }
            }
            if (be >= NE || best < cs[k] - margin) continue;
            sel[k] = be;
            int jj = be / 32;
            ss[k] = __shfl_sync(0xffffffffu, sv[jj], be & 31);
            if ((be & 31) == lane) cv[jj] = -INFINITY;
        }
    }
    for (int k = 0; k < TOPK; k++) sum += ss[k];
    if (lane == 0) {
        float wk[TOPK];
        for (int k = 0; k < TOPK; k++) wk[k] = ss[k] / (sum + 1e-20f) * RSF;
        if (dropw > 0.f && wk[TOPK - 1] < dropw) {   // R8 adaptive top-k: last two choices left out if below dropw
            wk[TOPK - 1] = 0.f;
            if (TOPK >= 2 && wk[TOPK - 2] < dropw) wk[TOPK - 2] = 0.f;
        }
        for (int k = 0; k < TOPK; k++) {
            ids[i * TOPK + k] = sel[k];
            w[i * TOPK + k] = wk[k];
        }
    }
}

// R10: the decode routing tail in one launch (rows n <= MAXR) instead of k_route + q_fp8 + a D2H copy + k_flag.
// Blocks 0 .. n-1: routing of row i with 384 threads: the rank of every expert under the total order (choice score
// desc, id asc) is counted directly, which selects exactly what k_route's six argmax rounds select (same values, same
// tie rule); cache-aware swaps take the residents in the same order; weights summed in the same order (bit-identical).
// Blocks n ..: q_fp8 of x (as k_q_fp8). Each output goes to the device pointer and, when given, the host-mapped one
// (the CPU lane reads it there: no copy). The last block to finish raises flag = seq after a system fence.
__device__ __forceinline__ unsigned long long warp_max64(unsigned long long v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        unsigned long long w = __shfl_xor_sync(0xffffffffu, v, o);
        v = w > v ? w : v;
    }
    return v;
}
// [hy4-p1] top TOPK keys of a block's NE keys (one per thread, NE % 32 == 0, 0 = none) -> out[0..TOPK) in order.
// Generalized from DSV4's 384-thread / 12*6=72-entry reduction (which silently dropped experts 192..511 at NE=512, TOPK=16).
__device__ __forceinline__ void topk_keys(unsigned long long key, unsigned long long* s_w, unsigned long long* out) {
    static_assert(NE % 32 == 0, "k_route_pub requires NE to be a multiple of 32");
    constexpr int NW = NE / 32;
    constexpr int NLOC = NW * TOPK;
    constexpr int P = (NLOC + 31) / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned long long kk = key;
    for (int r = 0; r < TOPK; r++) {   // warp-local top TOPK
        const unsigned long long m = warp_max64(kk);
        if (lane == 0) s_w[warp * TOPK + r] = m;
        if (kk == m) kk = 0;
    }
    __syncthreads();
    if (warp == 0) {   // global top TOPK among all NW * TOPK warp-local winners
        unsigned long long v[P];
#pragma unroll
        for (int p = 0; p < P; p++) {
            const int idx = lane + p * 32;
            v[p] = idx < NLOC ? s_w[idx] : 0ull;
        }
        for (int r = 0; r < TOPK; r++) {
            unsigned long long l = v[0];
#pragma unroll
            for (int p = 1; p < P; p++) l = v[p] > l ? v[p] : l;
            const unsigned long long m = warp_max64(l);
            if (lane == 0) out[r] = m;
#pragma unroll
            for (int p = 0; p < P; p++)
                if (v[p] == m) v[p] = 0;
        }
    }
    __syncthreads();
}
