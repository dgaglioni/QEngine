// DSV4 engine: attention. Lines 6856-8124 of src/dsv4/dsv4.cu before the R5 split.
// Holds: compressor, indexer, decode / prefill attention splits (attn_split, attn_pfsplit), rings, attention().
// A piece of engine.cu, included there inside namespace dsv4 after step_engram.cuh; not a standalone header.
// compressor (kv-source layer l) on x [n] at positions s..: appends compressed rows + index keys to the source cache
// on this card and broadcasts them to the other cards
static void compressor(Engine* E, Card& c, const Layer& W, int l, int s, int n) {
    const int si = src_index(l), r = W.ratio;
    float* kvb = c.kvt;                          // [n + 1][512]
    float* scb = c.kvt + (size_t)(E->o.chunk + 1) * HD;
    int off = r == 2 ? E->tail_n[si] : 0;
    if (W.cq_wkv.sq) linq(c, W.cq_wkv, c.x, D, n, kvb + (size_t)off * HD, HD);   // [dsv4-rel-q8]
    else lin32(c, W.c_wkv, HD, D, c.x, D, n, kvb + (size_t)off * HD, HD);
    if (r == 2) {
        if (W.cq_wgate.sq) linq(c, W.cq_wgate, c.x, D, n, scb + (size_t)off * HD, HD);
        else lin32(c, W.c_wgate, HD, D, c.x, D, n, scb + (size_t)off * HD, HD);
        if (off) {
            DCK(cudaMemcpyAsync(kvb, c.tail_kv[si], HD * 4, cudaMemcpyDeviceToDevice, c.st));
            DCK(cudaMemcpyAsync(scb, c.tail_sc[si], HD * 4, cudaMemcpyDeviceToDevice, c.st));
        }
    }
    int m = n + off;
    // [dsv4-srv-pesnap] the snapshot position P is odd: its tail row is the input row of position P - 1 (rows here are
    // positions s - off ..); eager prefill only (snap_req is set inside prefill, captures are cancelled there)
    if (E->snap_req >= 0 && r == 2 && !tl_cap && (E->snap_req & 1)) {
        const int q = E->snap_req - 1 - (s - off);
        if (q >= 0 && q < m) {
            DCK(cudaMemcpyAsync(c.snap_kv[si], kvb + (size_t)q * HD, HD * 4, cudaMemcpyDeviceToDevice, c.st));
            DCK(cudaMemcpyAsync(c.snap_sc[si], scb + (size_t)q * HD, HD * 4, cudaMemcpyDeviceToDevice, c.st));
            E->snap_got[si] = 1;
        }
    }
    if (E->dspark && r == 2 && n <= MAXR) {   // DSpark rollback: keep this pass's input rows (positions s - off ..)
        DCK(cudaMemcpyAsync(c.sv_kv[si], kvb, (size_t)m * HD * 4, cudaMemcpyDeviceToDevice, c.st));
        DCK(cudaMemcpyAsync(c.sv_sc[si], scb, (size_t)m * HD * 4, cudaMemcpyDeviceToDevice, c.st));
        E->sv_base[si] = s - off;
        E->sv_m[si] = m;
    }
    int ng = r == 2 ? m / 2 : m;
    int g0 = r == 2 ? (s - off) / 2 : s;
    if (r == 2) {
        if (m % 2) {
            DCK(cudaMemcpyAsync(c.tail_kv[si], kvb + (size_t)(m - 1) * HD, HD * 4, cudaMemcpyDeviceToDevice, c.st));
            DCK(cudaMemcpyAsync(c.tail_sc[si], scb + (size_t)(m - 1) * HD, HD * 4, cudaMemcpyDeviceToDevice, c.st));
        }
        E->tail_n[si] = m % 2;
    }
    const bool via_x1 = E->asplit && n <= MAXR && !W.dspark;   // = attention()'s split condition
    c.cx_l = l;
    c.cx_g0 = g0;
    c.cx_ng = ng;
    if (ng == 0) return;
    float* lat = (float*)c.phase;                // [ng][512]
    float* ikf = lat + (size_t)ng * HD;          // [ng][128]
    float* lat2 = ikf + (size_t)ng * IDIM;       // [ng][512]
    if (r == 2) k_comp_pool2<<<cdiv((size_t)ng * HD, 256), 256, 0, c.st>>>(kvb, scb, ng, lat2);
    else DCK(cudaMemcpyAsync(lat2, kvb, (size_t)ng * HD * 4, cudaMemcpyDeviceToDevice, c.st));
    rms(c.st, lat2, HD, W.c_norm, lat, HD, ng, HD);
    // index keys
    lin32(c, W.i_wk, IDIM, HD, lat, HD, ng, ikf, IDIM);
    rms(c.st, ikf, IDIM, W.i_knorm, ikf, IDIM, ng, IDIM);
    rope(c.st, ikf, IDIM, ng, 1, IDIM, 1, g0 * r, r, 0, tl_mr_cap ? &c.d_sctx->g0_r[si] : nullptr);
    if (E_kvpk) q_fp4_pk(c.st, ikf, IDIM, ng, IDIM, 32, 0,
                         (uint8_t*)(tl_mr_cap ? c.src[si].ik : ik_rowp(c.src[si].ik, g0)), IKP_RB,
                         tl_mr_cap ? &c.d_sctx->g0[si] : nullptr);
    else q_fp4(c.st, ikf, IDIM, ng, IDIM, 32, 0,
               tl_mr_cap ? c.src[si].ik : (c.src[si].ik + (size_t)g0 * IDIM), IDIM,
               tl_mr_cap ? &c.d_sctx->g0[si] : nullptr);
    // compressed KV
    rope(c.st, lat, HD, ng, 1, HD, 1, g0 * r, r, 0, tl_mr_cap ? &c.d_sctx->g0_r[si] : nullptr);
    if (E_kvpk) q_fp4_pk(c.st, lat, HD, ng, HD, 16, 1,
                         (uint8_t*)(tl_mr_cap ? c.src[si].ckv : kv_rowp(c.src[si].ckv, g0)), KVPK_RB,
                         tl_mr_cap ? &c.d_sctx->g0[si] : nullptr);
    else q_fp4(c.st, lat, HD, ng, HD, 16, 1,
               tl_mr_cap ? c.src[si].ckv : (c.src[si].ckv + (size_t)g0 * HD), HD,
               tl_mr_cap ? &c.d_sctx->g0[si] : nullptr);
    E->tc[si] = g0 + ng;
    // broadcast the new rows to the cards that hold later consumers
    for (auto& o2 : E->cards) {
        if (via_x1) break;   // review r10 M2: in attn_split's X1
        if (&o2 == &c || (o2.l1 <= l && !E->asplit)) continue;   // R8 split: every card attends
        if (E->vg_nopeer) {
            // Non-P2P local-only CUDA VMM: cudaMemcpyDefault rejects cross-GPU VMM without peer access;
            // explicit cudaMemcpyPeerAsync names src/dst devices so the driver stages cleanly through host memory.
            DCK(cudaMemcpyPeerAsync(kv_rowp(o2.src[si].ckv, g0), o2.dev, kv_rowp(c.src[si].ckv, g0), c.dev,
                                    (size_t)ng * kv_row_b(), c.st));
            DCK(cudaMemcpyPeerAsync(ik_rowp(o2.src[si].ik, g0), o2.dev, ik_rowp(c.src[si].ik, g0), c.dev,
                                    (size_t)ng * ik_row_b(), c.st));
        } else {
            // (UVA copies over P2P: capturable in the decode step graph, R10)
            DCK(cudaMemcpyAsync(kv_rowp(o2.src[si].ckv, g0), kv_rowp(c.src[si].ckv, g0), (size_t)ng * kv_row_b(),
                                cudaMemcpyDefault, c.st));
            DCK(cudaMemcpyAsync(ik_rowp(o2.src[si].ik, g0), ik_rowp(c.src[si].ik, g0), (size_t)ng * ik_row_b(),
                                cudaMemcpyDefault, c.st));
        }
    }
}

// [dsv4-pf5-idx] the indexer's per-64-query work hoisted (prefill): i_wq_b / i_wproj prepared once, the projections over
// many 64-query blocks as one cublasLt call with the 64-block algorithm, scores / reduce / top-k over QBe-query blocks.
// Same per-block shapes' algorithms and per-row kernels: bit-identical to the 64-query loop. Off DSV4_NOIDXH=1
static const bool E_idxh_off = getenv("DSV4_NOIDXH") != nullptr;
static bool lt_init(Card& k);
static bool lt_gemm(Card& k, const bf16* X, int ldx, const bf16* W, int ldw, float* C, int ldc, int n, int N, int K, int Nref,
                    bool check_only = false, int nref = 0, int ldc_ref = 0);
// the hoisted path's Lt shapes validated once per (rows, N, nref) (a failure: the loop)
static const bool E_idxt_off = getenv("DSV4_NOIDXT") != nullptr;   // causal trim of the score GEMM off
// [dsv4-ctx1-sr] decode (<= MAXR rows): fused index score-reduce from IDXSR_MINT keys (microbench: break-even ~3,072, slower than the old
// pair at 600 keys, 1.4x at 4,096, 4.5x from 20K); DSV4_NOIDXSR=1 off. [dsv4-ctx1-cand] candidates only past layer 20
// when the source holds more than CAND_K blocks; DSV4_NOIDXC=1 off
static const bool E_idxsr_off = getenv("DSV4_NOIDXSR") != nullptr;
static const bool E_idxc_off = getenv("DSV4_NOIDXC") != nullptr;
// [dsv4-ctx2-idxf] prefill (hoisted indexer): index scores on tensor cores fused with the head reduce (k_idx_pf, no S
// tensor; order-only); DSV4_NOIDXPF=1 = cuBLAS score GEMM + k_idx_reduce
static const bool E_idxpf_off = getenv("DSV4_NOIDXPF") != nullptr;
// [dsv4-kvpack] the packed index rows are read by k_idx_pf / k_idx_score, not by the cuBLAS GEMM path: packed = fused
static const bool E_idxpf_on = !E_idxpf_off || E_kvpk;
static inline int idxsr_mint_val() {
    if (const char* e = getenv("DSV4_IDXSR_MINT"); e && *e) return std::max(0, atoi(e));
    if (active_wisdom().active && active_wisdom().p.idxsr_mint > 0) return active_wisdom().p.idxsr_mint;
    return 3072;
}
// [dsv4-rel2-p1b] ldc_run > 0: the run writes a key tile of ldc_run columns (N's algorithm, Nrun <= ldc_run columns)
static bool idxh_check(Card& c, int rows, int N, int K, int nref, int Nrun = 0, int ldc_run = 0) {
    if (Nrun <= 0) Nrun = N;
    if (ldc_run <= 0) ldc_run = N;
    static std::map<std::pair<const Card*, std::array<int, 6>>, bool> ok;   // review pf5 L3: per Card (a reload re-checks)
    if (ok.size() > 8192) ok.clear();   // review pf5 L2: bounded (a re-check only costs host time)
    const auto key = std::make_pair((const Card*)&c, std::array<int, 6>{rows, N, K, nref, Nrun, ldc_run});
    auto f = ok.find(key);
    if (f != ok.end() && c.lt_algo.count({N, nref, K, K, K, N, 0})) return f->second;
    // (X / W / C pointers unused by the check; the ld's are the call's: x K, w K, c ldc_run; the algorithm N's)
    const bool r = lt_gemm(c, nullptr, K, nullptr, K, nullptr, ldc_run, rows, Nrun, K, N, true, nref, N);
    if (!r) logf_("indexer hoist: cublasLt shape check failed (rows %d N %d K %d ref %d): 64-query loop\n", rows, N, K, nref);
    return ok[key] = r;
}
static size_t al256(size_t b) { return (b + 255) & ~(size_t)255; }
// 2D key-split for k_idx_pf: keeps all SMs saturated even when QBe is small at 1M-4M context
// (targets >= 384 CTAs per GPU for 3090/4090/5090/6000 Pro while keeping >= 8 key tiles per CTA; bit-exact to nys=1).
static inline int idx_pf_ksplit(int nb, int T) {
    static const bool ks_off = getenv("DSV4_NOIDXKSPLIT") != nullptr;
    if (ks_off) return 1;
    const int nq_blk = std::max(1, (nb + IPF_R - 1) / IPF_R);
    const int max_tiles = std::max(1, (T + IPF_TK - 1) / IPF_TK);
    const int target_ctas = active_wisdom().active ? std::clamp(active_wisdom().p.idx_ksplit_target_ctas, 192, 1024) : 384;
    return std::max(1, std::min({(target_ctas + nq_blk - 1) / nq_blk, std::max(1, max_tiles / 8), 64}));
}
static const bool E_idxshard_off = getenv("DSV4_NOIDXSHARD") != nullptr;
// returns false when the hoisted path can't run for this call (nothing enqueued)
static bool indexer_hoist(Engine* E, Card& c, const Layer& W, int l, int s, int n, int si, int T, int k, int r, int nbk) {
    constexpr int QB = 64, QP = 512, NQ = IH * IDIM;
    const F8& Wq = W.i_wq_b;
    if (E_idxh_off || n <= QB || Wq.si || Wq.N != NQ || Wq.K != QLR || (size_t)NQ * QLR > c.deq_elems ||
        (size_t)IH * D * 2 > c.deq_elems || !lt_init(c))
        return false;
    // During indexer(), pfx_schedule() has not run yet and layer l-1's moe_prefill() already joined all pfx slots on k.st,
    // so the entire phase region (c.phase_bytes, ~1.03 GB at chunk=16K) is free on every card.
    DCHECK(E->pfx_l < 0, "indexer_hoist with live pfx");
    const size_t budget = c.phase_bytes;
    const size_t b_qib = al256((size_t)n * NQ * 2), b_wi = al256((size_t)n * IH * 4), b_qi = al256((size_t)QP * NQ * 4);
    const size_t used = b_qib + b_wi + b_qi;
    const int TKh = std::min(T, idx_tk(E->o.maxctx));   // [dsv4-rel2-p1b] score key tile (= T up to IDX_TK keys)
    const bool fz = E_idxpf_on;   // [dsv4-ctx2-idxf] fused tensor-core scores: no S
    const bool cand_only = fz && (l > CAND_SRC) && (nbk > CAND_K) && !E_idxc_off;
    constexpr int NCP = CAND_K * CAND_BS;
    const size_t per = cand_only ? (size_t)NCP * 4
                                 : ((fz ? 0 : (size_t)IH * TKh * 4) + (size_t)T * 4 + (size_t)nbk * 4);
    const int qstep = fz ? IPF_R : QB;
    if (used + 3 * 256 + per * qstep > budget) return false;
    int QBe = (int)std::min<size_t>((budget - used - 3 * 256) / per / qstep * qstep,
                                    (size_t)(n + qstep - 1) / qstep * qstep);
    if (cand_only) QBe = std::min(QBe, 512);
    const int nfull = n / QB * QB, ntail = n - nfull;
    for (int b0 = 0; b0 < nfull; b0 += QP)
        if (!idxh_check(c, std::min(QP, nfull - b0), NQ, QLR, QB)) return false;
    // causal trim: a block's score GEMM stops at its last row's visible count (the columns past it are -inf in the
    // reduce, which no longer reads them); T's algorithm on the first Nb rows of W (= the asplit share rule)
    // (rounded up to 8: with T a multiple of 4 the heuristic's kernel needs an aligned row count, tests/test_idx_lt.cu)
    auto ncols = [&](int b0, int nb) { return std::min(T, (std::max(1, (s + b0 + nb) / r) + 7) / 8 * 8); };
    for (int b0 = 0; b0 < nfull && !fz; b0 += QBe) {
        const int nbf = std::min(QBe, nfull - b0), nc = E_idxt_off ? T : ncols(b0, nbf);
        for (int t0 = 0; t0 < nc; t0 += TKh)   // [dsv4-rel2-p1b] each tile's run shape (ldc = its width) with T's algorithm
            if (!idxh_check(c, nbf * IH, T, IDIM, QB * IH, std::min(TKh, nc - t0), std::min(TKh, T - t0))) return false;
    }
    char* p = c.phase;
    bf16* qib = (bf16*)p;                    // [n][4096]
    float* wi = (float*)(p + b_qib);         // [n][32]
    float* qi = (float*)(p + b_qib + b_wi);  // [QP][4096]
    float* S = (float*)(p + used);           // [QBe * 32][TKh] (none when fused)
    float* sc = (float*)((char*)S + (fz ? 0 : al256((size_t)QBe * IH * TKh * 4)));   // [QBe][cand_only ? NCP : T]
    float* bs = cand_only ? nullptr : (float*)((char*)sc + al256((size_t)QBe * T * 4));   // [QBe][nbk]
    DCHECK((cand_only ? ((char*)sc + (size_t)QBe * NCP * 4) : ((char*)bs + (size_t)QBe * nbk * 4)) <= c.phase + budget,
           "indexer hoist region");
    cudaStream_t st = c.st;
    // i_wq_b over the full 64-blocks: linq's prefill input conversion (all rows at once: per-row ops), weights once
    if (nfull > 0) {
        if (Wq.sq) {
            k_to_bf16s<<<cdiv((size_t)nfull * QLR, 256), 256, 0, st>>>(c.qr, QLR, nfull, QLR, c.xb, QLR);
            k_deq_q8<<<cdiv((size_t)NQ * QLR / 2, 256), 256, 0, st>>>((const int8_t*)Wq.w, Wq.sq, QLR, 0, NQ, c.deq);
        } else {
            q_fp8(st, c.qr, QLR, nfull, QLR, nullptr, 0, c.xb, QLR);
            k_deq_f8_v8<<<cdiv((size_t)NQ * QLR / 8, 256), 256, 0, st>>>(Wq.w, Wq.s, QLR, 0, NQ, c.deq);
        }
        for (int b0 = 0; b0 < nfull; b0 += QP) {
            const int m = std::min(QP, nfull - b0);
            DCHECK(lt_gemm(c, c.xb + (size_t)b0 * QLR, QLR, c.deq, QLR, qi, NQ, m, NQ, QLR, NQ, false, QB), "indexer hoist: Lt");
            rope(st, qi, NQ, m, IH, IDIM, 1, s + b0, 1, 0);
            q_fp4(st, qi, NQ, m, NQ, 32, 0, qib + (size_t)b0 * NQ, NQ);
        }
    }
    if (ntail > 0) {   // the last block exactly as the loop runs it (GEMV path at <= MAXR rows)
        linq(c, Wq, c.qr + (size_t)nfull * QLR, QLR, ntail, qi, NQ);
        rope(st, qi, NQ, ntail, IH, IDIM, 1, s + nfull, 1, 0);
        q_fp4(st, qi, NQ, ntail, NQ, 32, 0, qib + (size_t)nfull * NQ, NQ);
    }
    // i_wproj: widened once (lin32's prefill path), one sgemm per 64-block as the loop (the tail via lin32: GEMV at <= MAXR)
    k_bf16_f32<<<cdiv((size_t)IH * D, 256), 256, 0, st>>>(W.i_wproj, (size_t)IH * D, (float*)c.deq);
    for (int b0 = 0; b0 < nfull; b0 += QB)
        sgemm(c.blas, c.x + (size_t)b0 * D, D, (const float*)c.deq, D, wi + (size_t)b0 * IH, IH, QB, IH, D);
    if (ntail > 0) lin32(c, W.i_wproj, IH, D, c.x + (size_t)nfull * D, D, ntail, wi + (size_t)nfull * IH, IH);

    // Multi-GPU equal-area query-sharded full-sequence prefill indexer (L2, L8, L14, L20; P2P & non-P2P):
    // Every card already holds an exact synchronized replica of src[si].ik (updated by compressor() on c.st).
    // Equal-area contiguous cuts balance causal visible-key FLOPs 1/NC per card (even on chunk 0!) and keep the
    // largest row slice on the owner (minimum PCIe bytes), yielding bit-identical c.sel & c.cand at ~4x-8x speed!
    const int NC = (int)E->cards.size();
    const int oi = W.card;
    bool shard = !E_idxshard_off && fz && !cand_only && l <= CAND_SRC && NC > 1 && E->asplit && n >= 256 && T >= 16384;
    int cuts[MAXCARDS + 1] = {};
    int slot_of[MAXCARDS] = {};
    if (shard) {
        cuts[0] = 0;
        cuts[NC] = n;
        const double s0 = (double)s, s1 = (double)(s + n);
        const double a0 = s0 * s0, da = s1 * s1 - a0;
        for (int ci = 1; ci < NC; ci++) {
            double pos = sqrt(a0 + da * (double)ci / (double)NC) - s0;
            int cut = (int)llround(pos / (double)IPF_R) * IPF_R;
            cuts[ci] = std::clamp(cut, cuts[ci - 1], n);
        }
        // Owner gets slot 0 (largest row count at low s -> zero copy); peers get slots 1..NC-1
        slot_of[oi] = 0;
        int ns = 1;
        for (int j = 0; j < NC; j++)
            if (j != oi) slot_of[j] = ns++;
        // Verify every participating peer has enough phase_bytes for its slice + at least IPF_R score rows
        for (int j = 0; j < NC && shard; j++) {
            if (j == oi) continue;
            const int sl = slot_of[j], mj = cuts[sl + 1] - cuts[sl];
            if (mj <= 0) continue;
            const size_t pb_qib = al256((size_t)mj * NQ * 2);
            const size_t pb_wi = al256((size_t)mj * IH * 4);
            const size_t pb_sel = al256((size_t)mj * ITOPK * 4);
            const size_t pb_cand = (l == CAND_SRC) ? al256((size_t)mj * CAND_K * sizeof(int)) : 0;
            if (pb_qib + pb_wi + pb_sel + pb_cand + 3 * 256 + per * IPF_R > E->cards[j].phase_bytes) shard = false;
        }
    }
    if (shard) {
        auto xcp = [&](void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, cudaStream_t s_cp) {
            // Explicit cudaMemcpyPeerAsync works on both P2P and non-P2P local-only CUDA VMM (c.sel/c.cand in borrowed c.slots).
            DCK(cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, s_cp));
        };
        DCK(cudaEventRecord(c.ev_idx0, st));
        // Enqueue peers first so all NC-1 peers start DMA + TC compute immediately while owner enqueues its slice
        for (int j = 0; j < NC; j++) {
            if (j == oi) continue;
            const int sl = slot_of[j], r0 = cuts[sl], mj = cuts[sl + 1] - r0;
            if (mj <= 0) continue;
            Card& kc = E->cards[j];
            DevGuard dg(kc.dev);
            DCK(cudaStreamWaitEvent(kc.st, c.ev_idx0, 0));
            const size_t pb_qib = al256((size_t)mj * NQ * 2);
            const size_t pb_wi = al256((size_t)mj * IH * 4);
            const size_t pb_sel = al256((size_t)mj * ITOPK * 4);
            const size_t pb_cand = (l == CAND_SRC) ? al256((size_t)mj * CAND_K * sizeof(int)) : 0;
            const size_t p_used = pb_qib + pb_wi + pb_sel + pb_cand;
            const int QBe_j = (int)std::min<size_t>((kc.phase_bytes - p_used - 3 * 256) / per / IPF_R * IPF_R,
                                                    (size_t)(mj + IPF_R - 1) / IPF_R * IPF_R);
            char* kp = kc.phase;
            bf16* p_qib = (bf16*)kp;
            float* p_wi = (float*)(kp + pb_qib);
            int* p_sel = (int*)(kp + pb_qib + pb_wi);
            int* p_cand = (l == CAND_SRC) ? (int*)(kp + pb_qib + pb_wi + pb_sel) : nullptr;
            float* p_sc = (float*)(kp + p_used);
            float* p_bs = (float*)((char*)p_sc + al256((size_t)QBe_j * T * 4));
            DCHECK((char*)p_bs + (size_t)QBe_j * nbk * 4 <= kc.phase + kc.phase_bytes, "peer indexer hoist region");
            xcp(p_qib, kc.dev, qib + (size_t)r0 * NQ, c.dev, (size_t)mj * NQ * 2, kc.st);
            xcp(p_wi, kc.dev, wi + (size_t)r0 * IH, c.dev, (size_t)mj * IH * 4, kc.st);
            for (int b0 = 0; b0 < mj; b0 += QBe_j) {
                const int nb = std::min(QBe_j, mj - b0);
                const int nks = idx_pf_ksplit(nb, T);
                KR_idx_pf<<<dim3(cdiv(nb, IPF_R), nks), 256, 0, kc.st>>>(
                    p_qib + (size_t)b0 * NQ, p_wi + (size_t)b0 * IH, nb, kc.src[si].ik, T, s + r0 + b0, r, p_sc, T);
                if (l == CAND_SRC) {
                    k_cand_blocks<<<cdiv((size_t)nb * nbk, 256), 256, 0, kc.st>>>(p_sc, T, nb, T, s + r0 + b0, r, p_bs, nbk);
                    k_topk<<<nb, 1024, 0, kc.st>>>(p_bs, nbk, nbk, CAND_K, p_cand + (size_t)b0 * CAND_K, CAND_K, nullptr, 0, nullptr, true);
                }
                k_topk<<<nb, 1024, 0, kc.st>>>(p_sc, T, T, k, p_sel + (size_t)b0 * ITOPK, ITOPK, nullptr, 0);
            }
            xcp(c.sel + (size_t)r0 * ITOPK, c.dev, p_sel, kc.dev, (size_t)mj * ITOPK * 4, kc.st);
            if (l == CAND_SRC)
                xcp(c.cand + (size_t)r0 * CAND_K, c.dev, p_cand, kc.dev, (size_t)mj * CAND_K * sizeof(int), kc.st);
            DCK(cudaEventRecord(kc.ev_idx1, kc.st));
        }
        // Owner computes its own slice [0, cuts[1]) in parallel on c.st (without touching qib / wi)
        DCK(cudaSetDevice(c.dev));
        const int m0 = cuts[1];
        for (int b0 = 0; b0 < m0; b0 += QBe) {
            const int nb = std::min(QBe, m0 - b0);
            const int nks = idx_pf_ksplit(nb, T);
            KR_idx_pf<<<dim3(cdiv(nb, IPF_R), nks), 256, 0, st>>>(
                qib + (size_t)b0 * NQ, wi + (size_t)b0 * IH, nb, c.src[si].ik, T, s + b0, r, sc, T);
            if (l == CAND_SRC) {
                k_cand_blocks<<<cdiv((size_t)nb * nbk, 256), 256, 0, st>>>(sc, T, nb, T, s + b0, r, bs, nbk);
                k_topk<<<nb, 1024, 0, st>>>(bs, nbk, nbk, CAND_K, c.cand + (size_t)b0 * CAND_K, CAND_K, nullptr, 0, nullptr, true);
            }
            k_topk<<<nb, 1024, 0, st>>>(sc, T, T, k, c.sel + (size_t)b0 * ITOPK, ITOPK, nullptr, 0);
        }
        for (int j = 0; j < NC; j++) {
            if (j == oi) continue;
            const int sl = slot_of[j];
            if (cuts[sl + 1] > cuts[sl]) DCK(cudaStreamWaitEvent(st, E->cards[j].ev_idx1, 0));
        }
        return true;
    }

    // scores, reduce, candidates, top-k over QBe-query blocks (single-GPU path)
    for (int b0 = 0; b0 < n; b0 += QBe) {
        const int nb = std::min(QBe, n - b0);
        if (cand_only) {
            constexpr int NC_CAND = 4;
            KR_idx_pf_cand<<<dim3(nb, NC_CAND), 256, 0, st>>>(
                qib + (size_t)b0 * NQ, wi + (size_t)b0 * IH, nb, c.src[si].ik, T, s + b0, r, sc, NCP,
                c.cand + (size_t)b0 * CAND_K, CAND_K, NC_CAND);
            k_topk<<<nb, 1024, 0, st>>>(sc, NCP, NCP, k, c.sel + (size_t)b0 * ITOPK, ITOPK, nullptr, 0,
                                        c.cand + (size_t)b0 * CAND_K);
            continue;
        }
        const int nbf = std::min(nb, std::max(0, nfull - b0));
        const int nc = nbf > 0 ? (E_idxt_off ? T : ncols(b0, nbf)) : 0;
        if (fz) KR_idx_pf<<<dim3(cdiv(nb, IPF_R), idx_pf_ksplit(nb, T)), 256, 0, st>>>(
            qib + (size_t)b0 * NQ, wi + (size_t)b0 * IH, nb, c.src[si].ik, T, s + b0, r, sc, T);
        for (int t0 = 0; t0 < T && !fz; t0 += TKh) {   // [dsv4-rel2-p1b] key tiles (one = the old calls)
            const int tn = std::min(TKh, T - t0);
            const bf16* ikt = c.src[si].ik + (size_t)t0 * IDIM;
            if (nc > t0)
                DCHECK(lt_gemm(c, qib + (size_t)b0 * NQ, IDIM, ikt, IDIM, S, tn, nbf * IH, std::min(tn, nc - t0), IDIM, T,
                               false, QB * IH, T), "indexer hoist: Lt");
            if (nb > nbf)
                gemm_bf16(c.blas, qib + (size_t)(b0 + nbf) * NQ, IDIM, ikt, IDIM, S + (size_t)nbf * IH * tn, tn,
                          (nb - nbf) * IH, tn, IDIM);
            k_idx_reduce<<<cdiv((size_t)nb * tn, 256), 256, 0, st>>>(S, wi + (size_t)b0 * IH, nb, tn, s + b0, r, sc + t0, T, t0);
        }
        if (l == CAND_SRC) {
            k_cand_blocks<<<cdiv((size_t)nb * nbk, 256), 256, 0, st>>>(sc, T, nb, T, s + b0, r, bs, nbk);
            k_topk<<<nb, 1024, 0, st>>>(bs, nbk, nbk, CAND_K, c.cand + (size_t)b0 * CAND_K, CAND_K, nullptr, 0, nullptr, true);
        } else if (l > CAND_SRC) {
            if (nbk <= CAND_K) {
                k_cand_mask_ids_small<<<nb, 256, 0, st>>>(sc, T, nb, T, c.cand + (size_t)b0 * CAND_K, CAND_K);
            } else {
                const int ldb_u32 = (nbk + 31) / 32;
                uint32_t* bits = (uint32_t*)bs;
                DCK(cudaMemsetAsync(bits, 0, (size_t)nb * ldb_u32 * 4, st));
                k_cand_bitset_fill<<<cdiv((size_t)nb * CAND_K, 256), 256, 0, st>>>(c.cand + (size_t)b0 * CAND_K, CAND_K, nb, bits, ldb_u32, nbk);
                k_cand_mask_bits<<<cdiv((size_t)nb * T, 256), 256, 0, st>>>(sc, T, nb, T, bits, ldb_u32, nbk);
            }
        }
        k_topk<<<nb, 1024, 0, st>>>(sc, T, T, k, c.sel + (size_t)b0 * ITOPK, ITOPK, nullptr, 0);
    }
    return true;
}

// indexer (index-source layer l): selection of compressed positions for queries s..s+n-1 into c.sel ([n][512]);
// layer 20 also writes the compact candidate block IDs c.cand ([n][CAND_K])
static void indexer(Engine* E, Card& c, const Layer& W, int l, int s, int n, int* kout) {
    const int src = kv_src_of(l), si = src_index(src), r = W.ratio;
    const int T = tl_mr_cap ? (r == 2 ? tl_mr_tcap2 : tl_mr_tcap1) : E->tc[si];
    const int k = tl_mr_cap ? ITOPK : std::min(ITOPK, (s + n) / r);
    const int* p_T = tl_mr_cap ? &c.d_sctx->tc[si] : nullptr;
    const int* p_pos = tl_mr_cap ? &c.d_sctx->s : nullptr;
    const int* p_k = tl_mr_cap ? &c.d_sctx->nsel[si] : nullptr;
    *kout = k;
    if (k <= 0 || T == 0) {
        *kout = 0;
        return;
    }
    const int nbk = (T + CAND_BS - 1) / CAND_BS;
    if (n > MAXR && indexer_hoist(E, c, W, l, s, n, si, T, k, r, nbk)) return;
    const int QB = idx_qb(E->o.maxctx);
    const size_t nbk_max = (size_t)E->o.maxctx / CAND_BS + 1;
    const int TKm = idx_tk(E->o.maxctx);              // [dsv4-rel2-p1b] key tile capacity
    const size_t s_rows = E_kvpk ? (size_t)MAXR : (size_t)QB;
    float* S = (float*)c.phase;                       // [s_rows * 32][TKm]
    float* sc = S + s_rows * IH * TKm;                // [QB][maxctx]
    float* bs = sc + (size_t)QB * E->o.maxctx;        // [QB][nbk_max]
    float* qi = bs + (size_t)QB * nbk_max;            // [QB][4096]
    bf16* qib = (bf16*)(qi + (size_t)QB * 4096);      // [QB][4096]
    float* wi = (float*)(qib + (size_t)QB * 4096);    // [QB][32]
    // [dsv4-ctx1-sr] / [dsv4-ctx1-cand] decode rows: fused score-reduce (no S) from IDXSR_MINT keys; layers past the
    // candidate source with more blocks than CAND_K score only their candidates directly from compact c.cand!
    if (n <= MAXR && !E_idxsr_off && T >= idxsr_mint_val()) {
        const bf16* iqrb = (qrb_on() && E->asplit && !W.dspark) ? c.qrb : nullptr;
        linq(c, W.i_wq_b, c.qr, QLR, n, qi, IH * IDIM, 0, iqrb);
        rope(c.st, qi, IH * IDIM, n, IH, IDIM, 1, s, 1, 0, p_pos);
        q_fp4(c.st, qi, IH * IDIM, n, IH * IDIM, 32, 0, qib, IH * IDIM);
        lin32(c, W.i_wproj, IH, D, c.x, D, n, wi, IH);
        const bf16* ik = c.src[si].ik;
        if (l > CAND_SRC && nbk > CAND_K && !E_idxc_off) {
            constexpr int NCP = CAND_K * CAND_BS;
            static_assert(NCP % IDXSR_NT == 0, "k_idx_sr grid NCP / IDXSR_NT covers every candidate key");   // review ctx1 L9 / rel9 L6
            float* scc = S;          // [n][NCP]
            DCHECK((size_t)n * NCP <= s_rows * IH * TKm, "idx cand ws");
            KR_idx_sr_cand<<<dim3(NCP / IDXSR_NT, n), IDXSR_NT, 0, c.st>>>(qib, wi, n, ik, T, s, r, scc, NCP, c.cand, CAND_K, p_T, p_pos);
            k_topk<<<n, 1024, 0, c.st>>>(scc, NCP, NCP, k, c.sel, ITOPK, nullptr, 0, c.cand, false, p_k);
            return;
        }
        KR_idx_sr_all<<<cdiv(T, IDXSR_NT), IDXSR_NT, 0, c.st>>>(qib, wi, n, ik, T, s, r, sc, T, nullptr, 0, p_T, p_pos);
        if (l == CAND_SRC) {
            k_cand_blocks<<<cdiv((size_t)n * nbk, 256), 256, 0, c.st>>>(sc, T, n, T, s, r, bs, nbk, p_T, p_pos);
            k_topk<<<n, 1024, 0, c.st>>>(bs, nbk, nbk, CAND_K, c.cand, CAND_K, nullptr, 0, nullptr, true);
        } else if (l > CAND_SRC) {
            if (nbk <= CAND_K) {
                k_cand_mask_ids_small<<<n, 256, 0, c.st>>>(sc, T, n, T, c.cand, CAND_K);
            } else {
                const int ldb_u32 = (nbk + 31) / 32;
                uint32_t* bits = (uint32_t*)bs;
                DCK(cudaMemsetAsync(bits, 0, (size_t)n * ldb_u32 * 4, c.st));
                k_cand_bitset_fill<<<cdiv((size_t)n * CAND_K, 256), 256, 0, c.st>>>(c.cand, CAND_K, n, bits, ldb_u32, nbk);
                k_cand_mask_bits<<<cdiv((size_t)n * T, 256), 256, 0, c.st>>>(sc, T, n, T, bits, ldb_u32, nbk);
            }
        }
        k_topk<<<n, 1024, 0, c.st>>>(sc, T, T, k, c.sel, ITOPK, nullptr, 0, nullptr, false, p_k);
        return;
    }
    for (int b0 = 0; b0 < n; b0 += QB) {
        int nb = std::min(QB, n - b0);
        const bf16* iqrb = (n <= MAXR && b0 == 0 && qrb_on() && E->asplit && !W.dspark) ? c.qrb : nullptr;
        linq(c, W.i_wq_b, c.qr + (size_t)b0 * QLR, QLR, nb, qi, IH * IDIM, 0, iqrb);
        rope(c.st, qi, IH * IDIM, nb, IH, IDIM, 1, s + b0, 1, 0, p_pos);
        q_fp4(c.st, qi, IH * IDIM, nb, IH * IDIM, 32, 0, qib, IH * IDIM);
        lin32(c, W.i_wproj, IH, D, c.x + (size_t)b0 * D, D, nb, wi, IH);
        if (n > MAXR && E_idxpf_on && l > CAND_SRC && nbk > CAND_K && !E_idxc_off) {
            constexpr int NCP = CAND_K * CAND_BS;
            constexpr int NC_CAND = 4;
            KR_idx_pf_cand<<<dim3(nb, NC_CAND), 256, 0, c.st>>>(
                qib, wi, nb, c.src[si].ik, T, s + b0, r, sc, NCP, c.cand + (size_t)b0 * CAND_K, CAND_K, NC_CAND);
            k_topk<<<nb, 1024, 0, c.st>>>(sc, NCP, NCP, k, c.sel + (size_t)b0 * ITOPK, ITOPK, nullptr, 0,
                                          c.cand + (size_t)b0 * CAND_K);
            continue;
        }
        // scale 128^-0.5 * 32^-0.5 = 1/64 folded into the reduce input below
        // [dsv4-rel2-p1b] over key tiles of TKm x s_rows / nb (one tile = the whole T up to TKm keys)
        const int tk = (int)std::min<size_t>((size_t)T, (size_t)TKm * s_rows / nb);
        // review ctx1 M1: prefill rows here (a fallback of the hoist, chunks of 9..64 rows) score as the hoist does
        if (n > MAXR && E_idxpf_on)
            KR_idx_pf<<<cdiv(nb, IPF_R), 256, 0, c.st>>>(qib, wi, nb, c.src[si].ik, T, s + b0, r, sc, T);
        for (int t0 = 0; t0 < T && !(n > MAXR && E_idxpf_on); t0 += tk) {
            const int tn = std::min(tk, T - t0);
            const bf16* ikt = ik_rowp(c.src[si].ik, t0);
            if (n <= MAXR)   // fixed summation order for any row count: a verify pass matches one-row steps exactly
                KR_idx_score<<<cdiv(tn, 8), 256, 0, c.st>>>(qib, nb * IH, ikt, tn, S, p_T);
            else
                gemm_bf16(c.blas, qib, IDIM, ikt, IDIM, S, tn, nb * IH, tn, IDIM);
            k_idx_reduce<<<cdiv((size_t)nb * tn, 256), 256, 0, c.st>>>(S, wi, nb, tn, s + b0, r, sc + t0, T, t0, p_T, p_pos);
        }
        if (l == CAND_SRC) {
            k_cand_blocks<<<cdiv((size_t)nb * nbk, 256), 256, 0, c.st>>>(sc, T, nb, T, s + b0, r, bs, nbk, p_T, p_pos);
            k_topk<<<nb, 1024, 0, c.st>>>(bs, nbk, nbk, CAND_K, c.cand + (size_t)b0 * CAND_K, CAND_K, nullptr, 0, nullptr, true);
        } else if (l > CAND_SRC) {
            if (nbk <= CAND_K) {
                k_cand_mask_ids_small<<<nb, 256, 0, c.st>>>(sc, T, nb, T, c.cand + (size_t)b0 * CAND_K, CAND_K);
            } else {
                const int ldb_u32 = (nbk + 31) / 32;
                uint32_t* bits = (uint32_t*)bs;
                DCK(cudaMemsetAsync(bits, 0, (size_t)nb * ldb_u32 * 4, c.st));
                k_cand_bitset_fill<<<cdiv((size_t)nb * CAND_K, 256), 256, 0, c.st>>>(c.cand + (size_t)b0 * CAND_K, CAND_K, nb, bits, ldb_u32, nbk);
                k_cand_mask_bits<<<cdiv((size_t)nb * T, 256), 256, 0, c.st>>>(sc, T, nb, T, bits, ldb_u32, nbk);
            }
        }
        k_topk<<<nb, 1024, 0, c.st>>>(sc, T, T, k, c.sel + (size_t)b0 * ITOPK, ITOPK, nullptr, 0, nullptr, false, p_k);
    }
}

// ---- R8 attention split (decode, n <= MAXR): the owner computes q low rank, window KV, compressor and indexer as
// before, then sends qr, the new window rows and the selection to the other cards (X1); every card runs wq_b,
// attention and wo_a for its wo_a groups, the o2 slices are all-gathered (X2), every card runs its wo_b rows, and the
// owner gathers them (X3). Each output element is computed by the same kernel arithmetic as unsplit: bit-identical.
static XSeg xseg(std::initializer_list<std::tuple<void*, int, int, int, int>> segs) {   // (base, ld, width, r0, rmask) in u32
    XSeg g{};
    int tot = 0;
    for (auto& t : segs) {
        g.p[g.nseg] = (uint32_t*)std::get<0>(t);
        g.r0p[g.nseg] = nullptr;
        g.ld[g.nseg] = std::get<1>(t);
        g.w[g.nseg] = std::get<2>(t);
        g.r0[g.nseg] = std::get<3>(t);
        g.rmask[g.nseg] = std::get<4>(t);
        g.nr[g.nseg] = 1 << 30;
        tot += g.w[g.nseg++];
    }
    g.wpr = (tot + 2) / 3;
    g.tot = tot;
    return g;
}
// R11: one more segment of nr rows (rows >= nr of the message carry zeros there and store nothing)
static void xseg_add(XSeg& g, void* p, int ld, int w, int nr, const int* r0p = nullptr) {
    DCHECK(g.nseg < 5, "XSeg segments");
    g.p[g.nseg] = (uint32_t*)p;
    g.r0p[g.nseg] = r0p;
    g.ld[g.nseg] = ld;
    g.w[g.nseg] = w;
    g.r0[g.nseg] = 0;
    g.rmask[g.nseg] = -1;
    g.nr[g.nseg++] = nr;
    g.tot += w;
    g.wpr = (g.tot + 2) / 3;
}
static void xpush(Card& c, const XSeg& g, int n, uint4* d0, uint4* d1, unsigned tag) {
    k_xpush<<<cdiv((size_t)n * g.wpr, 128), 128, 0, c.st>>>(g, n, d0, d1, tl_mr_cap ? (tag & 511u) : tag,
                                                            tl_mr_cap ? &c.d_sctx->xseq : nullptr);
    xgate_push(c, d0, tag);
    xgate_push(c, d1, tag);
    xlog(c, "push", tag);
}
static void xpull(Card& c, const XSeg& g, int n, const uint4* src, unsigned tag) {
    xgate_pull(c, src, tag);
    k_xpull<<<cdiv((size_t)n * g.wpr, 128), 128, 0, c.st>>>(g, n, src, tl_mr_cap ? (tag & 511u) : tag,
                                                            tl_mr_cap ? &c.d_sctx->xseq : nullptr);
    xlog(c, "pull from the owner", tag);
}
// the same message to every peer of the list (two: k_xpush's pair; more: k_xpush_n)
struct PeerDst {
    uint4* p[MAXCARDS] = {};
    int n = 0;
    void add(uint4* d) {   // (a ring all cards share is written once: xalloc_shared)
        for (int i = 0; i < n; i++)
            if (p[i] == d) return;
        DCHECK(n < MAXCARDS, "more peers than cards");
        p[n++] = d;
    }
};
static_assert(sizeof(PeerDst::p) / sizeof(uint4*) >= MAXCARDS - 1 && sizeof(XDst::p) / sizeof(uint4*) >= MAXCARDS - 1 &&
              sizeof(XSrcs::m) / sizeof(XSrc) >= MAXCARDS - 1, "room for every peer");
static void xpush_all(Card& c, const XSeg& g, int n, const PeerDst& d, unsigned tag) {
    if (d.n <= 0 || g.wpr <= 0) return;
    if (d.n == 1) {
        xpush(c, g, n, d.p[0], nullptr, tag);
        return;
    }
    if (d.n == 2) {
        xpush(c, g, n, d.p[0], d.p[1], tag);
        return;
    }
    XDst x{};
    for (int i = 0; i < d.n; i++) x.p[i] = d.p[i];
    x.n = d.n;
    k_xpush_n<<<cdiv((size_t)n * g.wpr, 128), 128, 0, c.st>>>(g, n, x, tl_mr_cap ? (tag & 511u) : tag,
                                                              tl_mr_cap ? &c.d_sctx->xseq : nullptr);
    for (int i = 0; i < d.n; i++) xgate_push(c, d.p[i], tag);
    xlog(c, "push to all", tag);
}
static bool E_xp2_off = getenv("DSV4_NOXPULL2") != nullptr;   // R10: one launch for the two peers' pulls
static void xpull2(Card& c, const XSeg& g1, const uint4* s1, const XSeg& g2, const uint4* s2, int n, unsigned tag) {
    if (E_xp2_off) {
        xpull(c, g1, n, s1, tag);
        xpull(c, g2, n, s2, tag);
        return;
    }
    xgate_pull(c, s1, tag);
    xgate_pull(c, s2, tag);
    const unsigned nb1 = cdiv((size_t)n * g1.wpr, 128), nb2 = cdiv((size_t)n * g2.wpr, 128);
    k_xpull2<<<nb1 + nb2, 128, 0, c.st>>>(g1, s1, g2, s2, n, (int)nb1, tl_mr_cap ? (tag & 511u) : tag,
                                          tl_mr_cap ? &c.d_sctx->xseq : nullptr);
    xlog(c, "pull from the others", tag);
}
// one message from every other card `j` with non-empty segment (seg(j).wpr > 0); 0: no-op, 1: xpull, 2: xpull2, 3+: k_xpull_n
template <class S, class P>
static void xpull_all(Card& c, int nc, int self, int n, unsigned tag, S seg, P src) {
    int js[MAXCARDS], nj = 0;
    XSeg gs[MAXCARDS];
    for (int j = 0; j < nc; j++) {
        if (j == self) continue;
        XSeg sj = seg(j);
        if (sj.wpr <= 0) continue;   // e.g. NC > OG (=8) cards with ng == 0 do not send X2
        js[nj] = j;
        gs[nj] = sj;
        nj++;
    }
    if (nj == 0) return;
    if (nj == 1) {
        xpull(c, gs[0], n, src(js[0]), tag);
        return;
    }
    if (nj == 2) {
        xpull2(c, gs[0], src(js[0]), gs[1], src(js[1]), n, tag);
        return;
    }
    XSrcs x{};
    unsigned nb = 0;
    for (int i = 0; i < nj; i++) {
        x.m[i].g = gs[i];
        x.m[i].src = src(js[i]);
        x.m[i].b0 = (int)nb;
        nb += cdiv((size_t)n * x.m[i].g.wpr, 128);
        xgate_pull(c, x.m[i].src, tag);
    }
    x.n = nj;
    k_xpull_n<<<nb, 128, 0, c.st>>>(x, n, tl_mr_cap ? (tag & 511u) : tag,
                                    tl_mr_cap ? &c.d_sctx->xseq : nullptr);
    xlog(c, "pull from the others", tag);
}
// [dsv4-dec2-attl] (review dec2 M1) DSV4_NOATTL=1: the R10 attention kernel k_attn_o (same values)
static const bool E_attl_off = getenv("DSV4_NOATTL") != nullptr;
// [dsv4-dec3-atts] k_attn_s (2 blocks per SM, same values) when every block has at most one 32-key tile (nk = an upper
// bound on every row's keys: overestimating only picks k_attn; decode / verify rows always: nk <= WIN + ITOPK);
// DSV4_NOATTS=1 off
static const bool E_atts_off = getenv("DSV4_NOATTS") != nullptr;
static auto attn_kern(int nk = 1 << 30, int nsplit = 1) {
    if (E_attl_off) return KR_attn_o;
    return !E_atts_off && (long long)nsplit * AT_KT >= nk ? KR_attn_s : KR_attn;
}
// [dsv4-dec2-x2q] X2 as wo_b's int8 input (Q8_0 wo_b, decode rows; DSV4_NOX2Q=1 off: fp32 o2 columns)
static const bool E_x2q_off = getenv("DSV4_NOX2Q") != nullptr;
// Wave 2: native FP8 X2 as FP8-rounded BF16 (2x less P2P traffic, bit-exact to wo_b's q_fp8; DSV4_X2_BF16=0 off)
static const bool E_x2bf_on = !getenv("DSV4_X2_BF16") || atoi(getenv("DSV4_X2_BF16")) != 0;
// (review dec2 L2 / L3: one decision per layer for sender and receivers: every share's wo_b Q8_0 / FP8 and
// every card's scratch allocated; cards with ng == 0 when NC > OG simply skip stage 0/1 and X2 push)
static bool x2q_on(const Engine* E, const Layer& W, int n) {
    if (E_x2q_off || n > MAXR) return false;
    bool any_ng = false;
    for (int j = 0; j < (int)E->cards.size(); j++) {
        if (!W.ash[j].wo_b.sq || !E->cards[j].d_di8) return false;
        any_ng |= W.ash[j].ng > 0;
    }
    return any_ng;
}
static bool x2bf_on(const Engine* E, const Layer& W, int n) {
    if (!E_x2bf_on || E_fuse_off || n > MAXR) return false;
    if (!E_f8_mma && E_f8t_off && (size_t)n * OG * OLR * 2 > F8_SMEM_MAX) return false;
    bool any_ng = false;
    for (int j = 0; j < (int)E->cards.size(); j++) {
        if (!W.ash[j].wo_b.s || W.ash[j].wo_b.sq || W.ash[j].wo_b.si) return false;
        any_ng |= W.ash[j].ng > 0;
    }
    return any_ng;
}
// (k_stamp_gt and xray_stamp_rec live in self-contained xray_dsv4_gpu.cuh)

// [dsv4-200-chainA] X1a (default on since [d14-defaults], DSV4_X1A=0 = off): in a decode / verify pass the owner
// runs wq_a alone (the rows of the fused [wq_a; wkv] GEMV: k_gemv_i8 / linq compute every output row with the same lane
// / chunk order whatever N is) and the q-norm blocks of k_kv_tail, pushes the bf16 qr to the peers (tag + 5) and
// enqueues their stage 0 (wq_b share) at once; wkv, the window-KV tail, compressor and indexer follow on the owner and X1
// then carries only the window rows, the selection and the compressed rows (pulled by the peers before stage 1).
// Same kernels on the same values in another order: bit-identical by construction (gate: frozen-tier md5 + tfcmp).
// nsys dec8 n8a (R 1, median layer): the peers start wq_b at 38.7 us after the owner's X1 push at 33-37, and the owner
// waits 15.3 us for their X2 (xpull2); at index / compressor layers they also wait for the whole indexer.
// Default on since [d14-defaults]; DSV4_X1A=0 = off. Without the P2P split it does nothing (warned only when set).
static const bool E_x1a_on = seedtier::env_switch(getenv("DSV4_X1A"), true);
static const bool E_x1a_set = seedtier::env_switch(getenv("DSV4_X1A"), false);
static inline unsigned asplit_tag(const Engine* E, int l) { return (E->xseq * 64u + (unsigned)l) * 8u + 1u; }
static bool x1a_on(const Engine* E, const Layer& W, int n) {
    if (E_x1a_on && E_x1a_set && !W.dspark && n <= MAXR) {   // review dsv4_200 L1: say once when the flag cannot act
        static std::atomic<bool> told{false};
        const bool ok = E->asplit && !E->hostx && W.wqkv.w && !E_kvt_off && !E_wqkv_off && !E_qkv1_off && !W.wq_a.si &&
                        E->cards.size() >= 3 && E->cards[0].rx1a;
        if (!ok && !told.exchange(true))
            fprintf(stderr, "warning: DSV4_X1A=1 ignored (needs the P2P attention split, the fused [wq_a; wkv] path)\n");
    }
    return E_x1a_on && E->asplit && !E->hostx && n <= MAXR && !W.dspark && W.wqkv.w && !E_kvt_off &&
           !E_wqkv_off && !E_qkv1_off && !W.wq_a.si && E->cards.size() >= 3 && E->cards[0].rx1a;
}
// R9: one card's share in 3 stages (0: wq_b; 1: rope, attention, wo_a, X2 push; 2: X2 pulls, wo_b, X3 push); attn_split
// issues each stage on all cards before the next, so no card waits for the host to enqueue another card's whole share
// (nsys R9: the owner's share started ~65 us after its X1 push)
static void attn_share(Engine* E, Card& k, int ki, const Layer& W, int l, int s, int n, int nsel, int kind,
                       const bf16* kvw, int kmask, unsigned tag, int stage) {
    const Layer::AShare& A = W.ash[ki];
    const int NC = (int)E->cards.size();
    cudaStream_t st = k.st;
    const int SQ = 512;
    float* q = (float*)k.phase;
    float* o = q + (size_t)SQ * NH * HD;
    float* o2 = o + (size_t)SQ * NH * HD;
    const int h0 = A.g0 * AT_HG, nh = A.ng * AT_HG;
    if (stage == 0) {
        if (A.ng <= 0) return;   // NC > OG (=8): cards with 0 head groups skip wq_b
        // review r15 L3 / N5: with qrb a peer's fp32 qr is stale: linq must have taken the bf16 input
        const bool qu = linq(k, A.wq_b, k.qr, QLR, n, q + (size_t)h0 * HD, NH * HD, 0, qrb_on() ? k.qrb : nullptr);
        DCHECK(!qrb_on() || qu, "wq_b: linq did not take the bf16 qr (n %d)", n);
        xlog(k, "wq_b", tag);
        return;
    }
    if (stage == 1) {
        if (A.ng <= 0) return;   // NC > OG (=8): cards with 0 head groups skip attention, wo_a, and X2 push
        const bool rf = !E_rf_off;   // R10: both ropes inside the attention kernels
        if (!rf) rope(st, q + (size_t)h0 * HD, NH * HD, n, nh, HD, kind, s, 1, 0, tl_mr_cap ? &k.d_sctx->s : nullptr);
        const int nk = std::min(WIN, s + n) + nsel;
        const int nsplit = tl_mr_cap ? (W.ratio == 0 ? 4 : (W.ratio == 2 ? tl_mr_ns2 : tl_mr_ns1))
                                     : std::max(1, std::min(32, (nk + AT_KT - 1) / AT_KT));
        const int nk_kern = tl_mr_cap ? (nsplit * AT_KT) : nk;
        const int si_k = W.ratio ? src_index(kv_src_of(l)) : 0;
        const SrcCache* sc = W.ratio ? &k.src[si_k] : nullptr;
        bf16* oq = rf && n <= MAXR && !E_oq_off ? k.d_obf : nullptr;   // Wave 4A: wo_a input quantized by attention store for ALL R=1..MAXR!
        attn_kern(nk_kern, nsplit)<<<dim3(n, A.ng, nsplit), 256, AT_SMEM, st>>>(q, s, kvw, sc ? sc->ckv : nullptr, nsel ? k.sel : nullptr, nsel,
                                                           ITOPK, A.sink, o, nsplit, k.part, W.ratio, -1, WIN, A.g0, kmask,
                                                           rf ? kind : -1, oq,
                                                           tl_mr_cap ? &k.d_sctx->s : nullptr,
                                                           (tl_mr_cap && W.ratio) ? &k.d_sctx->nsel[si_k] : nullptr);
        if (nsplit > 1)
            k_attn_comb<<<dim3(n, nh), 256, 0, st>>>(k.part, nsplit, A.sink, o, h0, s, rf ? kind : -1, oq,
                                                     tl_mr_cap ? &k.d_sctx->s : nullptr);
        xlog(k, "attention", tag);
        if (!rf) rope(st, o + (size_t)h0 * HD, NH * HD, n, nh, HD, kind, s, 1, 1);
        linq(k, A.wo_a, o + (size_t)A.g0 * AT_HG * HD, NH * HD, n, o2 + (size_t)A.g0 * OLR, OG * OLR, OLR,
             oq ? oq + (size_t)h0 * HD : nullptr, nullptr, NH * HD);
        if (n <= MAXR) xray_stamp_rec(E, ki, l, 0, st);
        // X2: my o2 columns to the other cards
        PeerDst dst;
        for (int j = 0; j < NC; j++)
            if (j != ki) dst.add(E->cards[j].rx2 + (size_t)ki * MAXR * x2w_of(NC));
        if (x2q_on(E, W, n)) {   // [dsv4-dec2-x2q]: my columns as wo_b's int8 input (k_q8r's values), sent int8 + scales
            int8_t* q = k.d_di8 + (size_t)A.g0 * OLR;
            float* qs = k.d_di8s + (size_t)A.g0 * OLR / 32;
            const int kc = A.ng * OLR;
            k_q8rs<<<cdiv((size_t)n * kc, 256), 256, 0, st>>>(o2 + (size_t)A.g0 * OLR, OG * OLR, n, kc, q, OG * OLR, qs,
                                                              OG * OLR / 32);
            xpush_all(k, xseg({{q, OG * OLR / 4, kc / 4, 0, -1}, {qs, OG * OLR / 32, kc / 32, 0, -1}}), n, dst, tag + 1);
            return;
        }
        if (x2bf_on(E, W, n)) {   // Wave 4E: fused q_fp8 + FP8-rounded BF16 X2 LL12 push (-160 launches/pass, bit-exact!)
            const int kc = A.ng * OLR;
            if (kc % 96 == 0 && dst.n > 0) {
                XDst xd{};
                for (int i = 0; i < dst.n; i++) xd.p[i] = dst.p[i];
                xd.n = dst.n;
                const unsigned t2 = tag + 1u;
                k_qfp8_xpush_n<<<n * (kc / 96), 96, 0, st>>>(
                    o2 + (size_t)A.g0 * OLR, OG * OLR, n, kc,
                    k.xb + (size_t)A.g0 * OLR, OG * OLR, xd,
                    tl_mr_cap ? (t2 & 511u) : t2,
                    tl_mr_cap ? &k.d_sctx->xseq : nullptr);
                for (int i = 0; i < dst.n; i++) xgate_push(k, dst.p[i], t2);
                xlog(k, "qfp8+x2 push", t2);
                return;
            }
            q_fp8(st, o2 + (size_t)A.g0 * OLR, OG * OLR, n, kc, nullptr, 0, k.xb + (size_t)A.g0 * OLR, OG * OLR);
            xpush_all(k, xseg({{k.xb + (size_t)A.g0 * OLR, OG * OLR / 2, kc / 2, 0, -1}}), n, dst, tag + 1);
            return;
        }
        xpush_all(k, xseg({{o2 + (size_t)A.g0 * OLR, OG * OLR, A.ng * OLR, 0, -1}}), n, dst, tag + 1);
        return;
    }
    const bool x2q = x2q_on(E, W, n);
    const bool x2b = !x2q && x2bf_on(E, W, n);
    // theirs into mine (R10: all peers with ng > 0 in one launch); [dsv4-dec2-x2q]: int8; Wave 2: FP8-rounded BF16
    xpull_all(k, NC, ki, n, tag + 1, [&](int j) {
        const Layer::AShare& B = W.ash[j];
        if (B.ng <= 0) return XSeg{};
        if (x2q)
            return xseg({{k.d_di8 + (size_t)B.g0 * OLR, OG * OLR / 4, B.ng * OLR / 4, 0, -1},
                         {k.d_di8s + (size_t)B.g0 * OLR / 32, OG * OLR / 32, B.ng * OLR / 32, 0, -1}});
        if (x2b)
            return xseg({{k.xb + (size_t)B.g0 * OLR, OG * OLR / 2, B.ng * OLR / 2, 0, -1}});
        return xseg({{o2 + (size_t)B.g0 * OLR, OG * OLR, B.ng * OLR, 0, -1}});
    }, [&](int j) { return k.rx2 + (size_t)j * MAXR * x2w_of(NC); });
    if (n <= MAXR) xray_stamp_rec(E, ki, l, 1, st);
    const bool own = ki == W.card;
    float* y = own ? k.ao + A.n0 : k.d_ysl;
    if (x2q)   // the whole int8 input is in place: the GEMV without its k_q8r (same values)
        i8_linear(st, (const int8_t*)A.wo_b.w, A.wo_b.sq, A.wo_b.N, A.wo_b.K, 0, nullptr, 0, n, y, own ? D : wob_max(NC), k.d_di8,
                  k.d_di8s, (size_t)MAXR * NH * HD, true);
    else if (x2b) {
        const bool used = linq(k, A.wo_b, o2, OG * OLR, n, y, own ? D : wob_max(NC), 0, k.xb);
        DCHECK(used, "wo_b: linq did not take BF16 X2 (n %d)", n);
    } else
    linq(k, A.wo_b, o2, OG * OLR, n, y, own ? D : wob_max(NC));
    if (!own)   // X3: my wo_b rows to the owner
        xpush(k, xseg({{k.d_ysl, wob_max(NC), A.nn, 0, -1}}), n, E->cards[W.card].rx3 + (size_t)ki * MAXR * x3w_of(NC), nullptr, tag + 2);
}
static bool E_astage_off = getenv("DSV4_NOASTAGE") != nullptr;   // R9: old order (each card's whole share in turn)
// Wave 2.2b: overlap owner's wq_b on prio_hi side stream c.sxc beside wkv + kv_tail + X1 push on non-kv/non-idx layers
// (eliminates ~20 us/layer owner X2 lag across 32 layers = ~0.64 ms/pass; 100% bit-identical; DSV4_OWNER_WQB_OVL=0 off).
static const bool E_own_wqb_ovl = seedtier::env_switch(getenv("DSV4_OWNER_WQB_OVL"), true);
// [dsv4-200-chainA] X1a: the owner's bf16 qr to the peers with ng > 0 (tag + 5), then each peer's stage 0 (pull, wq_b share)
static void x1a_push(Engine* E, Card& c, const Layer& W, int l, int s, int n, int kind) {
    const unsigned tag = asplit_tag(E, l) + 5u;
    const int oi = W.card, NC = (int)E->cards.size();
    if (NC <= 1) return;
    PeerDst dst;
    for (int j = 0; j < NC; j++)
        if (j != oi && W.ash[j].ng > 0) dst.add(E->cards[j].rx1a);
    if (dst.n == 0) return;
    // review dsv4_200 H1: the GGUF mode runs with qrb off (fp32 qr): send qr in X1's format
    void* q1 = qrb_on() ? (void*)c.qrb : (void*)c.qr;
    const int qw1 = qrb_on() ? QLR / 2 : QLR;
    xpush_all(c, xseg({{q1, qw1, qw1, 0, -1}}), n, dst, tag);
    for (int j = 0; j < NC; j++) {
        if (j == oi || W.ash[j].ng <= 0) continue;
        Card& k = E->cards[j];
        DCK(cudaSetDevice(k.dev));
        xpull(k, xseg({{qrb_on() ? (void*)k.qrb : (void*)k.qr, qw1, qw1, 0, -1}}), n, k.rx1a, tag);
        attn_share(E, k, j, W, l, s, n, 0, kind, W.ash[j].ring, ARING - 1, asplit_tag(E, l), 0);
    }
    DCK(cudaSetDevice(c.dev));
}
static void attn_split(Engine* E, Card& c, const Layer& W, int l, int s, int n, int nsel, int kind, bool own_wqb_ovl = false) {
    const unsigned tag = asplit_tag(E, l);   // X1..X3 = + 0..2; R9 X4 / X5 = + 3 / + 4; [dsv4-200-chainA] X1a + 5
    const int oi = W.card, NC = (int)E->cards.size();
    if (NC <= 1) return;
    const bool x1a = x1a_on(E, W, n);   // (the same decision as attention()'s: the peers' stage 0 is already queued)
    // X1 from the owner: qr [n][1280] fp32, window rows [n][512] bf16 (= 256 u32), selection [n][512] when used
    // ([dsv4-200-chainA] X1a: without qr)
    void* q1 = qrb_on() ? (void*)c.qrb : (void*)c.qr;
    const int qw1 = qrb_on() ? QLR / 2 : QLR;
    XSeg g1 = x1a ? (nsel ? xseg({{W.kvw, HD / 2, HD / 2, s, W.kmask}, {c.sel, ITOPK, ITOPK, 0, -1}})
                          : xseg({{W.kvw, HD / 2, HD / 2, s, W.kmask}}))
            : nsel ? xseg({{q1, qw1, qw1, 0, -1}, {W.kvw, HD / 2, HD / 2, s, W.kmask}, {c.sel, ITOPK, ITOPK, 0, -1}})
                   : xseg({{q1, qw1, qw1, 0, -1}, {W.kvw, HD / 2, HD / 2, s, W.kmask}});
    if (tl_mr_cap) g1.r0p[x1a ? 0 : 1] = &c.d_sctx->s;
    // review r10 M2: a kv source's new compressed rows (ckv, index keys) ride in X1 (LL12: data and tag in one store),
    // not as a CE copy published only by later LL12 words
    const bool cx = is_kv_src(l) && W.ratio;
    const int csi = cx ? src_index(l) : 0, cng = cx && c.cx_l == l ? c.cx_ng : 0, cg0 = cx && c.cx_l == l ? c.cx_g0 : 0;
    if (cx) {
        if (E_kvpk) {
            xseg_add(g1, tl_mr_cap ? (void*)c.src[csi].ckv : (void*)kv_rowp(c.src[csi].ckv, cg0), KVPK_RB / 4, KVPK_RB / 4, cng,
                     tl_mr_cap ? &c.d_sctx->g0[csi] : nullptr);
            xseg_add(g1, tl_mr_cap ? (void*)c.src[csi].ik : (void*)ik_rowp(c.src[csi].ik, cg0), IKP_RB / 4, IKP_RB / 4, cng,
                     tl_mr_cap ? &c.d_sctx->g0[csi] : nullptr);
        } else {
            xseg_add(g1, tl_mr_cap ? (void*)c.src[csi].ckv : (void*)(c.src[csi].ckv + (size_t)cg0 * HD), HD / 2, HD / 2, cng,
                     tl_mr_cap ? &c.d_sctx->g0[csi] : nullptr);
            xseg_add(g1, tl_mr_cap ? (void*)c.src[csi].ik : (void*)(c.src[csi].ik + (size_t)cg0 * IDIM), IDIM / 2, IDIM / 2, cng,
                     tl_mr_cap ? &c.d_sctx->g0[csi] : nullptr);
        }
    }
    PeerDst dst;
    for (int j = 0; j < NC; j++)
        if (j != oi) dst.add(E->cards[j].rx1);
    xpush_all(c, g1, n, dst, tag);
    auto share = [&](int j, int stage) {
        Card& k = E->cards[j];
        DCK(cudaSetDevice(k.dev));
        const Layer::AShare& A = W.ash[j];
        if (x1a && j != oi && stage == 0) return;   // [dsv4-200-chainA] queued by x1a_push
        if (own_wqb_ovl && j == oi && stage == 0) return;   // Wave 2.2b: already running on c.sxc beside wkv + kv_tail + X1
        if (own_wqb_ovl && j == oi && stage == 1) DCK(cudaStreamWaitEvent(k.st, k.ev_oxe, 0));
        if (stage == (x1a ? 1 : 0) && j != oi) {
            void* qp = qrb_on() ? (void*)k.qrb : (void*)k.qr;
            XSeg gp = x1a ? (nsel ? xseg({{A.ring, HD / 2, HD / 2, s, ARING - 1}, {k.sel, ITOPK, ITOPK, 0, -1}})
                                  : xseg({{A.ring, HD / 2, HD / 2, s, ARING - 1}}))
                    : nsel ? xseg({{qp, qw1, qw1, 0, -1}, {A.ring, HD / 2, HD / 2, s, ARING - 1}, {k.sel, ITOPK, ITOPK, 0, -1}})
                           : xseg({{qp, qw1, qw1, 0, -1}, {A.ring, HD / 2, HD / 2, s, ARING - 1}});
            if (tl_mr_cap) gp.r0p[x1a ? 0 : 1] = &k.d_sctx->s;
            if (cx) {
                if (E_kvpk) {
                    xseg_add(gp, tl_mr_cap ? (void*)k.src[csi].ckv : (void*)kv_rowp(k.src[csi].ckv, cg0), KVPK_RB / 4, KVPK_RB / 4, cng,
                             tl_mr_cap ? &k.d_sctx->g0[csi] : nullptr);
                    xseg_add(gp, tl_mr_cap ? (void*)k.src[csi].ik : (void*)ik_rowp(k.src[csi].ik, cg0), IKP_RB / 4, IKP_RB / 4, cng,
                             tl_mr_cap ? &k.d_sctx->g0[csi] : nullptr);
                } else {
                    xseg_add(gp, tl_mr_cap ? (void*)k.src[csi].ckv : (void*)(k.src[csi].ckv + (size_t)cg0 * HD), HD / 2, HD / 2, cng,
                             tl_mr_cap ? &k.d_sctx->g0[csi] : nullptr);
                    xseg_add(gp, tl_mr_cap ? (void*)k.src[csi].ik : (void*)(k.src[csi].ik + (size_t)cg0 * IDIM), IDIM / 2, IDIM / 2, cng,
                             tl_mr_cap ? &k.d_sctx->g0[csi] : nullptr);
                }
            }
            xpull(k, gp, n, k.rx1, tag);
        }
        attn_share(E, k, j, W, l, s, n, nsel, kind, j == oi ? W.kvw : A.ring, j == oi ? W.kmask : ARING - 1, tag, stage);
    };
    int ord[MAXCARDS];   // stages 0, 1: owner first; stage 2: the others first (the owner then waits for their X3)
    share_order(NC, oi, ord);
    if (E_astage_off) {
        for (int i = 1; i < NC; i++)
            for (int stg = 0; stg < 3; stg++) share(ord[i], stg);
        for (int stg = 0; stg < 3; stg++) share(oi, stg);
    } else {
        for (int stg = 0; stg < 2; stg++)
            for (int i = 0; i < NC; i++) share(ord[i], stg);
        for (int i = 1; i < NC; i++) share(ord[i], 2);
        share(oi, 2);
    }
    DCK(cudaSetDevice(c.dev));
    // X3: the other cards' wo_b rows into c.ao (R10: one launch)
    xpull_all(c, NC, oi, n, tag + 2, [&](int j) { return xseg({{c.ao + W.ash[j].n0, D, W.ash[j].nn, 0, -1}}); },
              [&](int j) { return c.rx3 + (size_t)j * MAXR * x3w_of(NC); });
}
// [dsv4-rel2-p1] (see kv_bytes)
static void kv_alloc(Engine* E, Layer& W, bool main) {
    if (!g_kring) {
        W.kvw = (bf16*)dmalloc((size_t)E->o.maxctx * HD * 2);
        W.kmask = -1;
        return;
    }
    static_assert((ARING & (ARING - 1)) == 0 && ARING >= WIN + MAXR, "ARING");
    W.kvw = (bf16*)dmalloc((size_t)ARING * HD * 2);
    W.kvsnap = (bf16*)dmalloc((size_t)ARING * HD * 2);
    DCK(cudaMemset(W.kvw, 0, (size_t)ARING * HD * 2));
    DCK(cudaMemset(W.kvsnap, 0, (size_t)ARING * HD * 2));
    W.kmask = ARING - 1;
    if (main) W.kvs = (bf16*)dmalloc((size_t)(E->o.chunk + WIN) * HD * 2);
}
// the base a prefill call (n > MAXR) addresses window rows by absolute position: the scratch shifted by its first
// position (ring mode, between kv_in and kv_out), else the [maxctx] rows
static inline bf16* kv_pf(const Layer& W) {
    if (!W.kvs) return W.kvw;
    DCHECK(W.kvs_on, "window K/V scratch used outside a prefill call (layer %d)", W.lid);
    return W.kvs - (ptrdiff_t)W.kvs_p0 * HD;
}
// copy positions [a, b) (b - a <= ARING) between the ring (row p & mask) and an absolute base, in <= 2 pieces
static void kv_ring_copy(cudaStream_t st, bf16* ring, bf16* abs_base, int a, int b, bool to_ring) {
    for (int p = a; p < b;) {
        const int r = p & (ARING - 1), m = std::min(b - p, ARING - r);
        bf16* rp = ring + (size_t)r * HD;
        bf16* ap = abs_base + (size_t)p * HD;
        DCK(cudaMemcpyAsync(to_ring ? rp : ap, to_ring ? ap : rp, (size_t)m * HD * 2, cudaMemcpyDeviceToDevice, st));
        p += m;
    }
}
// before layer l's part of a prefill call of rows [s, s + n): the WIN positions before s from the ring into the
// scratch head (the call's rows follow them); after it: the last ARING positions back into the ring
static void kv_in(Engine* E, int l, int s, int n) {
    Layer& W = E->L[l];
    if (!W.kvs) return;
    DCHECK(n <= E->o.chunk && !W.kvs_on, "kv_in: layer %d rows %d (chunk %d)", l, n, E->o.chunk);
    W.kvs_p0 = s - WIN;
    W.kvs_on = true;
    if (s > 0) kv_ring_copy(E->cards[W.card].st, W.kvw, kv_pf(W), std::max(0, s - WIN), s, false);
}
static void kv_out(Engine* E, int l, int s, int n) {
    Layer& W = E->L[l];
    if (!W.kvs) return;
    kv_ring_copy(E->cards[W.card].st, W.kvw, kv_pf(W), std::max(std::max(0, s - WIN), s + n - ARING), s + n, true);
    W.kvs_on = false;
}
// R8: after a prefill chunk that ran unsplit, the other cards' window rings get the last ARING window rows
static void ring_sync(Engine* E) {
    if (!E->asplit || E->pos == 0) return;
    const int p1 = E->pos, p0 = std::max(0, p1 - ARING);
    for (int l = 0; l < NL; l++) {
        Layer& W = E->L[l];
        Card& c = E->cards[W.card];
        DCK(cudaSetDevice(c.dev));
        for (int j = 0; j < (int)E->cards.size(); j++) {
            if (j == W.card) continue;
            for (int a = p0; a < p1;) {
                int r = a % ARING, m = std::min(p1 - a, ARING - r);
                DCK(cudaMemcpyPeerAsync(W.ash[j].ring + (size_t)r * HD, E->cards[j].dev, W.kvw + (size_t)(a & W.kmask) * HD, c.dev,
                                        (size_t)m * HD * 2, c.st));
                a += m;
            }
        }
    }
    for (auto& c : E->cards) {
        DCK(cudaSetDevice(c.dev));
        DCK(cudaStreamSynchronize(c.st));
    }
}

// ---- [dsv4-pf4-asplit] prefill attention split over the cards (n > MAXR, Q8_0 shares). The owner computes q low rank,
// window KV, compressor and indexer as before; the other cards pull qr (bf16, the conversion the Q8_0 linq does), the
// window rows and the selection; every card runs wq_b, rope, attention (k_attn_tc3 on its heads), rope, wo_a on its head
// groups, then the o2 columns (bf16, the wo_b input conversion) are all-gathered, every card runs its wo_b rows, the owner
// pulls them into c.ao. wo_a per group = the unsplit call; wq_b / wo_b on a share's rows run cublasLt with the algorithm
// the heuristic picks for the unsplit slice (= cublasGemmEx's choice: bit-identical, tests/test_asplit_gemm.cu). Off
// DSV4_NOPFAS=1; DSV4_PFAS_MIN (512) rows at least.
static bool E_pfas_off = getenv("DSV4_NOPFAS") != nullptr;
static const bool E_pfxd_off = getenv("DSV4_NOPFXD") != nullptr;   // [dsv4-pf4-pfxd] off: the predictor before the attention
static bool g_pfx_defer = false;
static bool pfas_ok(Engine* E, const Layer& W, int n);
static bool pfas_may(const Engine* E, int l, int n) { return pfas_ok((Engine*)E, E->L[l], n); }
static void pfx_predict(Engine* E, Card& c, const Layer& W, int n);
static inline int pfas_min_val() {
    if (const char* e = getenv("DSV4_PFAS_MIN"); e && *e) return std::max(MAXR + 1, atoi(e));
    if (active_wisdom().active && active_wisdom().p.pfas_min > MAXR) return active_wisdom().p.pfas_min;
    return 512;
}
constexpr size_t LT_WS = (size_t)4 << 20;
static const bool E_tc5_off = getenv("DSV4_NOTC5") != nullptr;  // [dsv4-pf13-attnsrc] off: k_attn_tc3 (same values)
static const bool E_x1b_off = getenv("DSV4_NOX1B") != nullptr;   // [dsv4-pf5-x1b] off: X1 in one piece before the shares
// [dsv4-pf14-owb] owner-side wo_b from DSV4_PFWOB_MIN rows (DSV4_NOPFWOB=1 off: every card its wo_b rows + fp32 ao pulls)
static const bool E_pfwob_off = getenv("DSV4_NOPFWOB") != nullptr;
static inline int pfwob_min_val() {
    if (const char* e = getenv("DSV4_PFWOB_MIN"); e && *e) return atoi(e);
    if (active_wisdom().active && active_wisdom().p.pfwob_min > 0) return active_wisdom().p.pfwob_min;
    return 2048;
}
// C[n][N] (ldc) = X . W^T with the algorithm for the reference shape (Nref rows; same n, K, ld's)
// review pf4 M2: lt_algo() / lt_check() run in pfas_ok for every shape of the chunk (a failure turns the split off for it);
// lt_gemm itself then only runs validated (algorithm, shape) pairs
// cublasLt handle + workspace of a card (once; the attention split and the indexer hoist); false: none (callers degrade)
static bool lt_init(Card& k) {
    if (k.lt && k.lt_ws) return true;
    DevGuard dg(k.dev);
    if (!k.lt && cublasLtCreate(&k.lt) != CUBLAS_STATUS_SUCCESS) {
        k.lt = nullptr;
        return false;
    }
    if (!k.lt_ws && cudaMalloc(&k.lt_ws, LT_WS) != cudaSuccess) {
        k.lt_ws = nullptr;
        cudaGetLastError();
        return false;
    }
    return true;
}
// [dsv4-pf5-idx] nref > 0: the algorithm of the reference shape with nref columns (tokens) runs on n columns (the
// indexer's 64-query block shape over many blocks: bit-identical, tests/test_idx_lt.cu)
// [dsv4-rel2-p1b] ldc_ref > 0: the algorithm is the one of the C layout ldc_ref (a key tile written with its own ldc)
static bool lt_gemm(Card& k, const bf16* X, int ldx, const bf16* W, int ldw, float* C, int ldc, int n, int N, int K, int Nref,
                    bool check_only, int nref, int ldc_ref) {
    if (nref <= 0) nref = n;
    const int ldc_run = ldc;
    if (ldc_ref <= 0) ldc_ref = ldc;
    auto mk = [&](int m, int n, cublasLtMatmulDesc_t& op, cublasLtMatrixLayout_t& a, cublasLtMatrixLayout_t& b,
                  cublasLtMatrixLayout_t& c, int ldc) {
        DCHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "lt desc");
        cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t);
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof nn);
        cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, K, m, ldw);
        cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, K, n, ldx);
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, m, n, ldc);
    };
    auto fr = [](cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t c) {
        cublasLtMatmulDescDestroy(op);
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(c);
    };
    const std::array<int, 7> key{Nref, nref, K, ldx, ldw, ldc_ref, 0};
    if (k.lt_algo.size() > 8192) k.lt_algo.clear();   // review pf5 L2: bounded (the heuristic is asked again)
    auto it = k.lt_algo.find(key);
    if (it == k.lt_algo.end()) {
        cublasLtMatmulDesc_t op;
        cublasLtMatrixLayout_t a, b, c;
        mk(Nref, nref, op, a, b, c, ldc_ref);
        cublasLtMatmulPreference_t pr;
        cublasLtMatmulPreferenceCreate(&pr);
        size_t wl = LT_WS;
        cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wl, sizeof wl);
        cublasLtMatmulHeuristicResult_t r[1];
        int nr = 0;
        auto st = cublasLtMatmulAlgoGetHeuristic(k.lt, op, a, b, c, c, pr, 1, r, &nr);
        cublasLtMatmulPreferenceDestroy(pr);
        fr(op, a, b, c);
        if (st != CUBLAS_STATUS_SUCCESS || nr <= 0) {
            logf_("cublasLt heuristic %d (N %d n %d K %d)\n", (int)st, Nref, n, K);
            return false;
        }
        it = k.lt_algo.emplace(key, r[0].algo).first;
    }
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, c;
    mk(N, n, op, a, b, c, ldc_run);
    if (check_only) {
        cublasLtMatmulHeuristicResult_t hr;
        const auto st = cublasLtMatmulAlgoCheck(k.lt, op, a, b, c, c, &it->second, &hr);
        fr(op, a, b, c);
        if (st != CUBLAS_STATUS_SUCCESS || hr.workspaceSize > LT_WS) {
            logf_("cublasLt algorithm check %d (N %d of %d, n %d K %d)\n", (int)st, N, Nref, n, K);
            return false;
        }
        return true;
    }
    const float al = 1.f, be = 0.f;
    auto r = cublasLtMatmul(k.lt, op, &al, W, a, X, b, &be, C, c, C, c, &it->second, k.lt_ws, LT_WS, k.st);
    DCHECK(r == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul %d (N %d of %d, n %d K %d)", (int)r, N, Nref, n, K);
    fr(op, a, b, c);
    return true;
}
// rows [grow0, grow0 + Wsh.N) of a Q8_0 matrix of Nfull rows (share Wsh) on card k: the unsplit linq's row slices cut to
// the share, each with its slice's algorithm; y = the full output (row r at y + r). review pf4 L7: the share is
// dequantized once per layer (pfas_deq, the pieces back to back at wd) and its GEMMs run per sub-block (pfas_gemm)
static void pfas_deq(Card& k, const F8& Wsh, bf16* wd) {
    if (Wsh.sq)
        k_deq_q8<<<cdiv((size_t)Wsh.N * Wsh.K / 2, 256), 256, 0, k.st>>>((const int8_t*)Wsh.w, Wsh.sq, Wsh.K, 0, Wsh.N, wd);
    else
        k_deq_f8_v8<<<cdiv((size_t)Wsh.N * Wsh.K / 8, 256), 256, 0, k.st>>>(Wsh.w, Wsh.s, Wsh.K, 0, Wsh.N, wd);
}
static bool pfas_gemm(Card& k, const F8& Wsh, const bf16* wd, int grow0, int Nfull, int slice, const bf16* X, int ldx, int m,
                      float* y, int ldy, bool check_only = false) {
    for (int s0 = 0; s0 < Nfull; s0 += slice) {
        const int s1 = std::min(Nfull, s0 + slice), a = std::max(s0, grow0), b = std::min(s1, grow0 + Wsh.N);
        if (a >= b) continue;
        if (!lt_gemm(k, X, ldx, wd + (size_t)(a - grow0) * Wsh.K, Wsh.K, y + a, ldy, m, b - a, Wsh.K, s1 - s0, check_only))
            return false;
    }
    return true;
}
static bool pfas_ok(Engine* E, const Layer& W, int n) {
    // [dsv4-pd2] NC = 2 (DSV4_PD2=0: not): 2 cards' shares are 32 heads (4 groups); without tc5<32> they would fall
    // through the dispatch's tc5<24> and compute the wrong head range
    if (E_pfas_off || !E->asplit || E->hostx || W.dspark || n < pfas_min_val() || n > 64 * 512 || !E->o.attn_tc || E_attn2_off ||
        E->cards.size() < (E_pd2 ? 2 : 3))   // (review pf4 M1: not in the no-P2P host-exchange mode)
        return false;
    const int NC = (int)E->cards.size();
    for (int j = 0; j < NC; j++) {
        const Layer::AShare& A = W.ash[j];
        if ((!A.wq_b.sq && !A.wq_b.s) || (!A.wo_a.sq && !A.wo_a.s) || (!A.wo_b.sq && !A.wo_b.s) || !E->cards[j].big) return false;
        if (A.ng * AT_HG != 16 && A.ng * AT_HG != 24 && A.ng * AT_HG != 32) return false;   // the k_attn_tc3 / tc5 instances ([dsv4-pd2] 32: NC=2)
    }
    for (auto& k : E->cards) {
        if (k.as_init) continue;
        DevGuard dg(k.dev);
        bool ok = lt_init(k);
        for (auto& e : k.ev_as) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        k.ev_x1.assign(65, nullptr);
        for (auto& e : k.ev_x1) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        k.ev_ab.assign(3 * 64, nullptr);
        for (auto& e : k.ev_ab) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        ok = ok && cudaStreamCreateWithFlags(&k.ass, cudaStreamNonBlocking) == cudaSuccess;
        // review pf4 L3: the function attribute is per device
        ok = ok && cudaFuncSetAttribute(KR_attn_tc3_16, cudaFuncAttributeMaxDynamicSharedMemorySize, tc3_smem<1, 16>()) == cudaSuccess;
        ok = ok && cudaFuncSetAttribute(KR_attn_tc3_24, cudaFuncAttributeMaxDynamicSharedMemorySize, tc3_smem<2, 24>()) == cudaSuccess;
        ok = ok && cudaFuncSetAttribute(KR_attn_tc5_16, cudaFuncAttributeMaxDynamicSharedMemorySize, tc5_smem<16>()) == cudaSuccess;
        ok = ok && cudaFuncSetAttribute(KR_attn_tc5_24, cudaFuncAttributeMaxDynamicSharedMemorySize, tc5_smem<24>()) == cudaSuccess;
        ok = ok && cudaFuncSetAttribute(KR_attn_tc5_32, cudaFuncAttributeMaxDynamicSharedMemorySize, tc5_smem<32>()) == cudaSuccess;   // [dsv4-pd2] 52.25 KB < 99 KB
        if (!ok) {   // review pf4 L5: degrade (the split stays off; what was created is kept, a few MB)
            cudaGetLastError();
            logf_("prefill attention split: no cublasLt / workspace / events on card %d: off\n", k.dev);
            E_pfas_off = true;
            return false;
        }
        k.as_init = true;
    }
    // review pf4 M2: every (algorithm, share shape) of this chunk validated once (cached per n); a failure: unsplit
    static std::map<std::pair<int, int>, bool> okn;   // (n, owner card): the shares' row ranges depend on the owner
    auto f = okn.find({n, W.card});
    if (f != okn.end()) return f->second;
    bool ok = true;
    const Card& co = E->cards[W.card];
    const int slq = std::max<int>(32, (int)std::min<size_t>(NH * HD, co.deq_elems / QLR) / 32 * 32);
    const int slb = std::max<int>(32, (int)std::min<size_t>(D, co.deq_elems / (OG * OLR)) / 32 * 32);
    for (int j = 0; j < NC && ok; j++) {
        Card& k = E->cards[j];
        DevGuard dg(k.dev);
        const Layer::AShare& A = W.ash[j];
        for (int m : {std::min(n, 512), n % 512}) {
            if (m <= 0) continue;
            ok = ok && pfas_gemm(k, A.wq_b, nullptr, A.g0 * AT_HG * HD, NH * HD, slq, nullptr, QLR, m, nullptr, NH * HD, true);
            ok = ok && pfas_gemm(k, A.wo_b, nullptr, A.n0, D, slb, nullptr, OG * OLR, m, nullptr, D, true);
        }
    }
    if (!ok) logf_("prefill attention split: off for %d rows (cublasLt check)\n", n);
    okn[{n, W.card}] = ok;
    return ok;
}
// [dsv4-pf14-owb] the owner runs the whole wo_b on the unsplit linq's row slices (one GEMM per slice and sub-block; a share's
// sub-range on the slice's algorithm gives the same values, tests/test_asplit_gemm.cu): validated once per (n, owner);
// a failure keeps the per-card wo_b (the split stays on)
static bool pfwob_ok(Engine* E, const Layer& W, int n) {
    if (E_pfwob_off || E_x1b_off || n < pfwob_min_val()) return false;   // (n <= 64 x 512: pfas_ok)
    Card& c = E->cards[W.card];
    if (!c.stg_w[2] || !c.stg_s[2]) return false;
    for (size_t j = 0; j < E->cards.size(); j++)
        if (!W.ash[j].wo_b.sq && !W.ash[j].wo_b.s) return false;
    static std::map<std::pair<int, int>, bool> okn;
    auto f = okn.find({n, W.card});
    if (f != okn.end()) return f->second;
    // the full matrix bf16 in the owner's attention region (q, o: dead after its share), below the prefetch slots
    static_assert((size_t)D * OG * OLR * 2 <= (size_t)2 * 512 * 32768 * 4, "owner-side wo_b: bf16 matrix over q / o");
    bool ok = true;
    const int slb = std::max<int>(32, (int)std::min<size_t>(D, c.deq_elems / (OG * OLR)) / 32 * 32);
    F8 full = W.ash[W.card].wo_b;
    full.N = D;
    DevGuard dg(c.dev);
    for (int m : {std::min(n, 512), n % 512})
        if (m > 0) ok = ok && pfas_gemm(c, full, nullptr, 0, D, slb, nullptr, OG * OLR, m, nullptr, D, true);
    if (!ok) logf_("prefill owner-side wo_b: off for %d rows (cublasLt check)\n", n);
    okn[{n, W.card}] = ok;
    return ok;
}
static void attn_pfsplit(Engine* E, Card& c, const Layer& W, int l, int s, int n, int nsel, int kind, bool pf) {
    const int oi = W.card, SQ = 512, NC = (int)E->cards.size();
    const int p0 = std::max(0, s - (WIN - 1));
    const SrcCache* scs[MAXCARDS] = {};
    // the unsplit linq's row slices (owner's dequant scratch)
    const int slq = std::max<int>(32, (int)std::min<size_t>(NH * HD, c.deq_elems / QLR) / 32 * 32);
    const int slb = std::max<int>(32, (int)std::min<size_t>(D, c.deq_elems / (OG * OLR)) / 32 * 32);
    const bool fp8_sh = W.ash[oi].wq_b.s != nullptr;   // Native FP8 shares require exact q_fp8 activation rounding!
    bf16* xqo = (bf16*)c.ao;   // owner: bf16 qr in c.ao (free until wo_b)
    if (fp8_sh) q_fp8(c.st, c.qr, QLR, n, QLR, nullptr, 0, xqo, QLR);
    else k_to_bf16s<<<cdiv((size_t)n * QLR, 256), 256, 0, c.st>>>(c.qr, QLR, n, QLR, xqo, QLR);
    DCK(cudaEventRecord(c.ev_as[0], c.st));
    if (g_pfx_defer) pfx_predict(E, c, W, n);   // [dsv4-pf4-pfxd]
    g_pfx_defer = false;
    if (c.ev_stg) DCK(cudaEventRecord(c.ev_stg, c.st));   // [dsv4-pf3-pfx]: its copies start now (no staging)
    if (pf) pf_rec(E, W.card, 0, c.st, l, PK_STG);
    int lidx = l;
    while (lidx > 0 && !is_idx_src(lidx)) lidx--;
    const long tag = (long)E->nfwd * 64 + lidx;
    c.sel_tag = tag;
    const size_t kwo = ((size_t)n * QLR + 127) / 128 * 128;   // remote: window rows after the bf16 qr in k.qr
    const bool x1b = !E_x1b_off && (n + SQ - 1) / SQ <= 64;
    const bool owb = x1b && pfwob_ok(E, W, n);   // [dsv4-pf14-owb]
    if (owb) {   // the helpers' wo_b rows into the owner's wo_b staging (its inbound link is idle during X1)
        DCK(cudaSetDevice(c.dev));
        DCK(cudaStreamWaitEvent(c.ass, c.ev_as[0], 0));   // after this card's earlier reads of the staging (its stream)
        const int K = OG * OLR;
        for (int j = 0; j < NC; j++) {
            if (j == oi) continue;
            const F8& B = W.ash[j].wo_b;
            DCK(cudaMemcpyPeerAsync(c.stg_w[2] + (size_t)W.ash[j].n0 * K, c.dev, B.w, E->cards[j].dev, (size_t)B.N * K, c.ass));
            if (B.sq)
                DCK(cudaMemcpyPeerAsync(c.stg_s[2] + (size_t)W.ash[j].n0 * (K / 32) * 2, c.dev, B.sq, E->cards[j].dev,
                                        (size_t)B.N * (K / 32) * 2, c.ass));
            else
                DCK(cudaMemcpyPeerAsync(c.stg_s[2] + (size_t)(W.ash[j].n0 / 32) * (K / 32), c.dev, B.s, E->cards[j].dev,
                                        (size_t)(B.N / 32) * (K / 32), c.ass));
        }
        DCK(cudaEventRecord(c.ev_as[2], c.ass));
        if (c.stg_l != l) c.stg_l = -1;   // the staging no longer holds another layer's full matrices
    }
    for (int j = 0; j < NC; j++) {
        Card& k = E->cards[j];
        scs[j] = W.ratio ? &k.src[src_index(kv_src_of(l))] : nullptr;
        if (j == oi) continue;
        DevGuard dg(k.dev);
        if (x1b) {   // [dsv4-pf5-x1b] X1 by sub-block on the exchange stream: qr rows, the window rows up to the block's end,
            // the selection rows; after this card's earlier reads of k.qr / k.sel (its compute stream)
            DCK(cudaEventRecord(k.ev_x1[64], k.st));
            DCK(cudaStreamWaitEvent(k.ass, k.ev_x1[64], 0));
            DCK(cudaStreamWaitEvent(k.ass, c.ev_as[0], 0));
            const bool sl = nsel && k.sel_tag != tag;
            for (int b0 = 0, b = 0; b0 < n; b0 += SQ, b++) {
                const int m = std::min(SQ, n - b0);
                DCK(cudaMemcpyPeerAsync((bf16*)k.qr + (size_t)b0 * QLR, k.dev, xqo + (size_t)b0 * QLR, c.dev, (size_t)m * QLR * 2, k.ass));
                const int lo = b ? s + b0 : p0, hi = s + b0 + m;   // window positions [lo, hi)
                DCK(cudaMemcpyPeerAsync((bf16*)k.qr + kwo + (size_t)(lo - p0) * HD, k.dev, kv_pf(W) + (size_t)lo * HD, c.dev,
                                        (size_t)(hi - lo) * HD * 2, k.ass));
                if (sl)
                    DCK(cudaMemcpyPeerAsync(k.sel + (size_t)b0 * ITOPK, k.dev, c.sel + (size_t)b0 * ITOPK, c.dev,
                                            (size_t)m * ITOPK * 4, k.ass));
                DCK(cudaEventRecord(k.ev_x1[b], k.ass));
            }
            if (sl) k.sel_tag = tag;
            continue;
        }
        DCK(cudaStreamWaitEvent(k.st, c.ev_as[0], 0));
        DCK(cudaMemcpyPeerAsync(k.qr, k.dev, xqo, c.dev, (size_t)n * QLR * 2, k.st));
        DCK(cudaMemcpyPeerAsync((bf16*)k.qr + kwo, k.dev, kv_pf(W) + (size_t)p0 * HD, c.dev, (size_t)(s + n - p0) * HD * 2, k.st));
        if (nsel && k.sel_tag != tag) {
            DCK(cudaMemcpyPeerAsync(k.sel, k.dev, c.sel, c.dev, (size_t)n * ITOPK * 4, k.st));
            k.sel_tag = tag;
        }
    }
    int ord[MAXCARDS], no = 0;   // the other cards first (theirs is the larger share at 3 cards), the owner last
    for (int j = 0; j < NC; j++)
        if (j != oi) ord[no++] = j;
    ord[no] = oi;
    for (int jj = 0; jj < NC; jj++) {
        const int j = ord[jj];
        Card& k = E->cards[j];
        DevGuard dg(k.dev);
        const Layer::AShare& A = W.ash[j];
        const int h0 = A.g0 * AT_HG, nh = A.ng * AT_HG;
        const bool own = j == oi;
        const bf16* xq = own ? xqo : (const bf16*)k.qr;
        const bf16* kvp = own ? kv_pf(W) : (const bf16*)k.qr + kwo - (size_t)p0 * HD;
        const int* selp = own ? c.sel : k.sel;
        float* q = (float*)k.phase;
        float* o = q + (size_t)SQ * NH * HD;
        float* o2 = o + (size_t)SQ * NH * HD;
        bf16* ob = (bf16*)q;   // wo_a input (bf16 of o) over the dead q, the unsplit layout [m][NH * HD]
        // review pf4 L7: the share's wq_b and wo_a dequantized once per layer (15.7 M + 12.6 M of the 33.5 M deq elements)
        bf16* wqd = k.deq;
        bf16* wad = k.deq + ((size_t)A.wq_b.N * A.wq_b.K + 127) / 128 * 128;
        DCHECK((size_t)(wad - k.deq) + (size_t)A.wo_a.N * A.wo_a.K <= k.deq_elems, "attention split: dequant scratch");
        if (pf && !own && !x1b) pf_rec(E, j, 0, k.st, l, PK_RWAIT, PK_STG);   // [dsv4-pf5-bal] X1 landed
        pfas_deq(k, A.wq_b, wqd);
        pfas_deq(k, A.wo_a, wad);
        for (int b0 = 0; b0 < n; b0 += SQ) {
            const int m = std::min(SQ, n - b0);
            if (x1b && !own) {
                DCK(cudaStreamWaitEvent(k.st, k.ev_x1[b0 / SQ], 0));
                if (pf && b0 == 0) pf_rec(E, j, 0, k.st, l, PK_RWAIT, PK_STG);   // X1 block 0 landed (review pf5 L5)
            }
            pfas_gemm(k, A.wq_b, wqd, h0 * HD, NH * HD, slq, xq + (size_t)b0 * QLR, QLR, m, q, NH * HD);
            rope(k.st, q + (size_t)h0 * HD, NH * HD, m, nh, HD, kind, s + b0, 1, 0);
            const int* sp = nsel ? selp + (size_t)b0 * ITOPK : nullptr;
            const bf16* ck = scs[j] ? scs[j]->ckv : nullptr;
            if (E_tc5_off && nh == 16)
                KR_attn_tc3_16<<<m, 256, tc3_smem<1, 16>(), k.st>>>(q, s + b0, kvp, ck, sp, nsel, ITOPK, A.sink, o, h0);
            else if (E_tc5_off)
                KR_attn_tc3_24<<<m, 256, tc3_smem<2, 24>(), k.st>>>(q, s + b0, kvp, ck, sp, nsel, ITOPK, A.sink, o, h0);
            else if (nh == 16)   // [dsv4-pf13-attnsrc] transposed core, bit-identical to k_attn_tc3
                KR_attn_tc5_16<<<m, 256, tc5_smem<16>(), k.st>>>(q, s + b0, kvp, ck, sp, nsel, ITOPK, A.sink, o, h0);
            else if (nh == 24)
                KR_attn_tc5_24<<<m, 256, tc5_smem<24>(), k.st>>>(q, s + b0, kvp, ck, sp, nsel, ITOPK, A.sink, o, h0);
            else   // [dsv4-pd2] nh == 32 (two cards' shares: no tc3 instance for 32 heads; still tc5)
                KR_attn_tc5_32<<<m, 256, tc5_smem<32>(), k.st>>>(q, s + b0, kvp, ck, sp, nsel, ITOPK, A.sink, o, h0);
            rope(k.st, o + (size_t)h0 * HD, NH * HD, m, nh, HD, kind, s + b0, 1, 1);
            if (fp8_sh) q_fp8(k.st, o + (size_t)h0 * HD, NH * HD, m, nh * HD, nullptr, 0, ob + (size_t)h0 * HD, NH * HD);
            else k_to_bf16s<<<cdiv((size_t)m * nh * HD, 256), 256, 0, k.st>>>(o + (size_t)h0 * HD, NH * HD, m, nh * HD,
                                                                       ob + (size_t)h0 * HD, NH * HD);
            for (int g = A.g0; g < A.g0 + A.ng; g++) {   // = linq's grouped call, group by group (slice = the group)
                const int K = A.wo_a.K;
                gemm_bf16(k.blas, ob + (size_t)g * K, NH * HD, wad + (size_t)(g - A.g0) * OLR * K, K, o2 + (size_t)g * OLR,
                          OG * OLR, m, OLR, K);
            }
            if (fp8_sh)
                q_fp8(k.st, o2 + (size_t)A.g0 * OLR, OG * OLR, m, A.ng * OLR, nullptr, 0,
                      k.xb + (size_t)b0 * OG * OLR + (size_t)A.g0 * OLR, OG * OLR);
            else
                k_to_bf16s<<<cdiv((size_t)m * A.ng * OLR, 256), 256, 0, k.st>>>(o2 + (size_t)A.g0 * OLR, OG * OLR, m, A.ng * OLR,
                                                                          k.xb + (size_t)b0 * OG * OLR + (size_t)A.g0 * OLR, OG * OLR);
            DCK(cudaEventRecord(k.ev_ab[3 * (b0 / SQ)], k.st));
        }
        DCK(cudaEventRecord(k.ev_as[1], k.st));
        if (pf && !own) pf_rec(E, j, 0, k.st, l, PK_REXP, PK_ATT);
    }
    if (owb) {   // [dsv4-pf14-owb] only the owner gathers o2 (by sub-block) and runs the whole wo_b into c.ao
        const int nb = (n + SQ - 1) / SQ, K = OG * OLR;
        DCK(cudaSetDevice(c.dev));
        for (int b = 0; b < nb; b++) {
            const int b0 = b * SQ, m = std::min(SQ, n - b0);
            for (int i = 0; i < NC; i++) {
                if (i == oi) continue;
                const Layer::AShare& B = W.ash[i];
                DCK(cudaStreamWaitEvent(c.ass, E->cards[i].ev_ab[3 * b], 0));
                const size_t off = (size_t)b0 * K + (size_t)B.g0 * OLR;
                DCK(cudaMemcpy2DAsync(c.xb + off, (size_t)K * 2, E->cards[i].xb + off, (size_t)K * 2, (size_t)B.ng * OLR * 2, m,
                                      cudaMemcpyDefault, c.ass));
            }
            DCK(cudaEventRecord(c.ev_ab[3 * b + 1], c.ass));
        }
        if (pf) pf_rec(E, W.card, 0, c.st, l, PK_WOA);
        for (int j = 0; j < NC; j++) {   // a helper's o2 columns stay until the owner pulled them (k.xb is reused after)
            if (j == oi) continue;
            Card& k = E->cards[j];
            DevGuard dg(k.dev);
            DCK(cudaStreamWaitEvent(k.st, c.ev_ab[3 * (nb - 1) + 1], 0));
            if (pf) pf_rec(E, j, 0, k.st, l, PK_REXP, PK_WOB);   // (review pf14 L4: owb = the wait for the owner's pulls only)
        }
        DCK(cudaSetDevice(c.dev));
        // the full wo_b bf16 over the owner's dead q / o (its share is done on this stream): own rows from its share first,
        // then the helpers' rows from the staging (review pf14 L5: the dequant overlaps the staging / X1 tails)
        bf16* wd = (bf16*)c.phase;
        for (int jj = 0; jj < NC; jj++) {
            const int j = jj == 0 ? oi : ord[jj - 1];
            const Layer::AShare& A = W.ash[j];
            if (jj == 1) DCK(cudaStreamWaitEvent(c.st, c.ev_as[2], 0));   // the helpers' rows landed
            if (A.wo_b.sq) {
                const int8_t* w = j == oi ? (const int8_t*)A.wo_b.w : (const int8_t*)c.stg_w[2] + (size_t)A.n0 * K;
                const __half* sq = j == oi ? A.wo_b.sq : (const __half*)c.stg_s[2] + (size_t)A.n0 * (K / 32);
                k_deq_q8<<<cdiv((size_t)A.nn * K / 2, 256), 256, 0, c.st>>>(w, sq, K, 0, A.nn, wd + (size_t)A.n0 * K);
            } else {
                const uint8_t* w = j == oi ? A.wo_b.w : c.stg_w[2] + (size_t)A.n0 * K;
                const uint8_t* sc = j == oi ? A.wo_b.s : c.stg_s[2] + (size_t)(A.n0 / 32) * (K / 32);
                k_deq_f8_v8<<<cdiv((size_t)A.nn * K / 8, 256), 256, 0, c.st>>>(w, sc, K, 0, A.nn, wd + (size_t)A.n0 * K);
            }
        }
        for (int i = 0; i < NC; i++)   // the others' X1 pulls read xqo (c.ao), which wo_b overwrites
            if (i != oi) DCK(cudaStreamWaitEvent(c.st, E->cards[i].ev_x1[(n - 1) / SQ], 0));
        F8 full = W.ash[oi].wo_b;
        full.N = D;
        for (int b = 0; b < nb; b++) {
            const int b0 = b * SQ, m = std::min(SQ, n - b0);
            DCK(cudaStreamWaitEvent(c.st, c.ev_ab[3 * b + 1], 0));
            // review pf14 L2: a skipped GEMM (heuristic failure after an algorithm-cache reset) must not pass silently
            DCHECK(pfas_gemm(c, full, wd, 0, D, slb, c.xb + (size_t)b0 * K, K, m, c.ao + (size_t)b0 * D, D),
                   "owner-side wo_b GEMM (%d rows)", m);
        }
        if (pf) pf_rec(E, W.card, 0, c.st, l, PK_WOB);
        return;
    }
    {   // the exchanges per sub-block on each card's exchange stream, beside the shares / wo_b
        const int nb = (n + SQ - 1) / SQ;
        for (int jj = 0; jj < NC; jj++) {   // o2 all-gather by sub-block
            const int j = ord[jj];
            Card& k = E->cards[j];
            DevGuard dg(k.dev);
            for (int b = 0; b < nb; b++) {
                const int b0 = b * SQ, m = std::min(SQ, n - b0);
                for (int i = 0; i < NC; i++) {
                    if (i == j) continue;
                    const Layer::AShare& B = W.ash[i];
                    DCK(cudaStreamWaitEvent(k.ass, E->cards[i].ev_ab[3 * b], 0));
                    const size_t off = (size_t)b0 * OG * OLR + (size_t)B.g0 * OLR;
                    DCK(cudaMemcpy2DAsync(k.xb + off, (size_t)OG * OLR * 2, E->cards[i].xb + off, (size_t)OG * OLR * 2,
                                          (size_t)B.ng * OLR * 2, m, cudaMemcpyDefault, k.ass));
                }
                DCK(cudaEventRecord(k.ev_ab[3 * b + 1], k.ass));
            }
        }
        if (pf) pf_rec(E, W.card, 0, c.st, l, PK_WOA);
        for (int jj = 0; jj < NC; jj++) {   // wo_b by sub-block as its o2 rows arrive
            const int j = ord[jj];
            Card& k = E->cards[j];
            DevGuard dg(k.dev);
            const Layer::AShare& A = W.ash[j];
            if (j == oi && x1b)   // [dsv4-pf5-x1b] the others' X1 pulls read xqo (c.ao), which this wo_b overwrites
                for (int i = 0; i < NC; i++)
                    if (i != oi) DCK(cudaStreamWaitEvent(k.st, E->cards[i].ev_x1[(n - 1) / SQ], 0));
            pfas_deq(k, A.wo_b, k.deq);   // (after this card's wo_a on its stream)
            for (int b = 0; b < nb; b++) {
                const int b0 = b * SQ, m = std::min(SQ, n - b0);
                DCK(cudaStreamWaitEvent(k.st, k.ev_ab[3 * b + 1], 0));
                pfas_gemm(k, A.wo_b, k.deq, A.n0, D, slb, k.xb + (size_t)b0 * OG * OLR, OG * OLR, m, k.ao + (size_t)b0 * D, D);
                DCK(cudaEventRecord(k.ev_ab[3 * b + 2], k.st));
            }
            if (pf && j != oi) pf_rec(E, j, 0, k.st, l, PK_REXP, PK_WOB);
            for (int i = 0; i < NC; i++)   // the others' pulls of my o2 columns are done before my stream goes on
                if (i != j) DCK(cudaStreamWaitEvent(k.st, E->cards[i].ev_ab[3 * (nb - 1) + 1], 0));
        }
        DCK(cudaSetDevice(c.dev));
        // review pf4 H1: the pulls overwrite c.ao, which holds the owner's bf16 qr (xqo) until its last sub-block's wq_b
        DCK(cudaStreamWaitEvent(c.ass, c.ev_as[1], 0));
        if (x1b)   // review pf5 H1: the others' X1 pulls read xqo (c.ao) until their last block; the ao pulls overwrite it
            for (int i = 0; i < NC; i++)
                if (i != oi) DCK(cudaStreamWaitEvent(c.ass, E->cards[i].ev_x1[(n - 1) / SQ], 0));
        for (int b = 0; b < nb; b++) {   // the other cards' wo_b rows into c.ao by sub-block
            const int b0 = b * SQ, m = std::min(SQ, n - b0);
            for (int j = 0; j < NC; j++) {
                if (j == oi) continue;
                const Layer::AShare& B = W.ash[j];
                DCK(cudaStreamWaitEvent(c.ass, E->cards[j].ev_ab[3 * b + 2], 0));
                DCK(cudaMemcpy2DAsync(c.ao + (size_t)b0 * D + B.n0, (size_t)D * 4, E->cards[j].ao + (size_t)b0 * D + B.n0,
                                      (size_t)D * 4, (size_t)B.nn * 4, m, cudaMemcpyDefault, c.ass));
            }
        }
        DCK(cudaEventRecord(c.ev_as[3], c.ass));
        DCK(cudaStreamWaitEvent(c.st, c.ev_as[3], 0));
        if (pf) pf_rec(E, W.card, 0, c.st, l, PK_WOB);
        return;
    }
}

static void x1a_push(Engine* E, Card& c, const Layer& W, int l, int s, int n, int kind);
// the attention sub-block of layer l for tokens s..s+n-1 (normed input in c.x) -> c.ao [n][5120]
static void attention(Engine* E, Card& c, const Layer& W, int l, int s, int n, int* selk) {
    cudaStream_t st = c.st;
    // review r15 L2 + Wave 4H: bf16 qr for attn_split AND native FP8 drafter stages (fuses q_fp8 into k_kv_tail!)
    const bool qb = qrb_on() && n <= MAXR && ((E->asplit && !W.dspark) || (W.dspark && !W.wq_b.si && !W.wq_b.sq));
    const int kind = W.ratio ? 1 : 0;
    // [dsv4-rel2-p1] window rows: a prefill call addresses the scratch by absolute position, a pass (<= MAXR rows) the
    // ring (row p & kmask)
    DCHECK(!W.dspark || n <= MAXR, "drafter stage with %d rows", n);
    bf16* const kvb = n > MAXR ? kv_pf(W) : W.kvw;
    const int kvm = n > MAXR ? -1 : W.kmask;
    // q low rank; decode (R8): x quantized once for wq_a and wkv (both quantized it in every GEMV block: 25 + 21 us
    // per layer for 9 MB of weights)
    const bf16* xq1 = nullptr;
    if (n <= MAXR && !E_qkv1_off && !W.wq_a.si) {   // R23 (review r22 L2): the int8 drafter linears quantize x themselves
        const bool dr_fused = W.dspark && tl_dr_cap && !E_hcf_off && !E_hcfr_off && !E_hcfr4_off;
        if (!(n == 1 && !E_hcf_off) && !(hcfr_on(n) && !W.dspark) && !dr_fused)   // (R10/R20/W4D: fused mHC wrote xq1)
            q_fp8(st, c.x, D, n, D, nullptr, 0, c.xb + (size_t)MAXR * 32768, D);   // past the region linq's own q_fp8 uses
        xq1 = c.xb + (size_t)MAXR * 32768;
    }
    bool own_wqb_ovl = false;
    const int* p_pos_a = tl_mr_cap ? &c.d_sctx->s : (tl_dr_cap ? &c.d_dctx->s : nullptr);
    if (xq1 && x1a_on(E, W, n)) {   // [dsv4-200-chainA] X1a: q first, pushed, then the window KV
        float* y = c.f32tmp + (size_t)MAXR * D;   // [n][1280] (the fused path's scratch)
        linq(c, W.wq_a, c.x, D, n, y, QLR, 0, xq1);
        k_kv_tail<<<n, 256, 0, st>>>(nullptr, QLR, W.kv_norm, kind, s, kvb, 0, y, W.q_norm, c.qr,
                                     qb ? c.qrb : nullptr, s, kvm, p_pos_a);   // n = 0: every block is a q-norm block (row = block)
        x1a_push(E, c, W, l, s, n, kind);
        if (E_own_wqb_ovl && (!tl_cap || tl_mr_cap) && c.sxc && c.ev_ox && c.ev_oxe && !is_kv_src(l) && !is_idx_src(l) &&
            W.ash[W.card].ng > 0) {
            const Layer::AShare& A = W.ash[W.card];
            const int h0 = A.g0 * AT_HG;
            float* q = (float*)c.phase;
            DCK(cudaEventRecord(c.ev_ox, st));
            DCK(cudaStreamWaitEvent(c.sxc, c.ev_ox, 0));
            const bool qu = linq(c, A.wq_b, c.qr, QLR, n, q + (size_t)h0 * HD, NH * HD, 0,
                                 qrb_on() ? c.qrb : nullptr, c.sxc);
            DCHECK(!qrb_on() || qu, "wq_b ovl: linq did not take the bf16 qr (n %d)", n);
            DCK(cudaEventRecord(c.ev_oxe, c.sxc));
            own_wqb_ovl = true;
        }
        float* kv = c.ao;   // temporary [n][512] (ao is written at the end), as the unfused path
        linq(c, W.wkv, c.x, D, n, kv, HD, 0, xq1);
        k_kv_tail<<<n, 256, 0, st>>>(kv, HD, W.kv_norm, kind, s, kvb, 0, nullptr, nullptr, nullptr,
                                     nullptr, s, kvm, p_pos_a);
    } else if (xq1 && W.wqkv.w && !E_kvt_off && !E_wqkv_off) {   // R10: wq_a + wkv as one GEMV (same rows, bit-identical)
        // review r10 H1: past linq's own x scratch (c.f32tmp[0 .. n*5120) for n >= 5 rows or E_fuse_off)
        float* y = c.f32tmp + (size_t)MAXR * D;   // [n][1792]
        linq(c, W.wqkv, c.x, D, n, y, QLR + HD, 0, xq1);
        // q norm (blocks n ..) and the window-KV tail (blocks 0 .. n - 1) in one launch
        k_kv_tail<<<2 * n, 256, 0, st>>>(y + QLR, QLR + HD, W.kv_norm, kind, s, kvb,
                                         n, y, W.q_norm, c.qr, qb ? c.qrb : nullptr, s, kvm, p_pos_a);
    } else {
    linq(c, W.wq_a, c.x, D, n, c.qr, QLR, 0, xq1);
    rms(st, c.qr, QLR, W.q_norm, c.qr, QLR, n, QLR);
    if (qb) q_fp8(st, c.qr, QLR, n, QLR, nullptr, 0, c.qrb, QLR);   // R15: the bf16 qr for wq_b / X1
    // window kv (FP8-rounded, bf16 exact) for all n
    {
        float* kv = c.ao;   // temporary [n][512] (ao is written at the end)
        linq(c, W.wkv, c.x, D, n, kv, HD, 0, xq1);
        if (n <= MAXR && !E_kvt_off)   // R10: rms + rope + q_fp8 in one launch (bit-identical)
            k_kv_tail<<<n, 256, 0, st>>>(kv, HD, W.kv_norm, kind, s, kvb, 0, nullptr, nullptr,
                                         nullptr, nullptr, s, kvm, p_pos_a);
        else {
        rms(st, kv, HD, W.kv_norm, kv, HD, n, HD);
        rope(st, kv, HD, n, 1, HD, kind, s, 1, 0);
        q_fp8(st, kv, HD, n, HD, nullptr, 0, kvb, HD, s, kvm);
        }
    }
    }
    if (n <= MAXR) PP(l, 3, st);
    const bool pf = n > MAXR && !W.dspark && pf_on();   // [dsv4-pf-pprof]
    if (pf) pf_rec(E, W.card, 0, st, l, PK_QKV);
    if (W.dspark) DPT("att q_a/kv + norms", st);
    const SrcCache* sc = nullptr;
    if (W.ratio) {
        int src = kv_src_of(l);
        if (is_kv_src(l)) compressor(E, c, W, l, s, n);
        if (is_idx_src(l)) indexer(E, c, W, l, s, n, selk);
        sc = &c.src[src_index(src)];
    }
    if (n <= MAXR) PP(l, 4, st);
    if (pf) pf_rec(E, W.card, 0, st, l, PK_CMPIDX);
    const int nsel = W.ratio ? *selk : 0;
    if (E->asplit && n <= MAXR && !W.dspark) {
        attn_split(E, c, W, l, s, n, nsel, kind, own_wqb_ovl);
        if (n <= MAXR) PP(l, 5, st);
        if (n <= MAXR) PP(l, 6, st);
        return;
    }
    if (n > MAXR && pfas_ok(E, W, n)) {   // [dsv4-pf4-asplit]
        attn_pfsplit(E, c, W, l, s, n, nsel, kind, pf);
        return;
    }
    // R8 split: prefill gathers the full matrices of this layer from the cards' shares into the staging buffer
    F8 wq_b = W.wq_b, wo_a = W.wo_a, wo_b = W.wo_b;
    if (E->asplit && !W.dspark) {
        F8* f[3] = {&wq_b, &wo_a, &wo_b};
        if (c.stg_l != l) {
            for (int j = 0; j < (int)E->cards.size(); j++) {
                const Layer::AShare& A = W.ash[j];
                const F8* sl[3] = {&A.wq_b, &A.wo_a, &A.wo_b};
                const int r0[3] = {A.g0 * AT_HG * HD, A.g0 * OLR, A.n0};
                for (int i = 0; i < 3; i++) {
                    if (sl[i]->N <= 0) continue;   // NC > OG (=8): cards with ng == 0 hold no wq_b/wo_a rows
                    const int K = f[i]->K;
                    DCK(cudaMemcpyPeerAsync(c.stg_w[i] + (size_t)r0[i] * K, c.dev, sl[i]->w, E->cards[j].dev,
                                            (size_t)sl[i]->N * K, st));
                    if (sl[i]->sq)   // [dsv4-rel-q8]
                        DCK(cudaMemcpyPeerAsync(c.stg_s[i] + (size_t)r0[i] * (K / 32) * 2, c.dev, sl[i]->sq, E->cards[j].dev,
                                                (size_t)sl[i]->N * (K / 32) * 2, st));
                    else
                        DCK(cudaMemcpyPeerAsync(c.stg_s[i] + (size_t)(r0[i] / 32) * (K / 32), c.dev, sl[i]->s, E->cards[j].dev,
                                                (size_t)(sl[i]->N / 32) * (K / 32), st));
                }
            }
            c.stg_l = l;
        }
        if (c.ev_stg) DCK(cudaEventRecord(c.ev_stg, st));   // [dsv4-pf3-pfx]
        if (pf) pf_rec(E, W.card, 0, st, l, PK_STG);
        int j_ng = 0;
        for (int j = 0; j < (int)E->cards.size(); j++)
            if (W.ash[j].ng > 0) { j_ng = j; break; }
        const F8* sh[3] = {&W.ash[j_ng].wq_b, &W.ash[j_ng].wo_a, &W.ash[0].wo_b};   // (Q8_0 or FP8: as the shares)
        for (int i = 0; i < 3; i++) {
            f[i]->w = c.stg_w[i];
            if (sh[i]->sq) f[i]->sq = (const __half*)c.stg_s[i];
            else f[i]->s = c.stg_s[i];
        }
    }
    // attention in sub-blocks of queries
    const int SQ = 512;
    float* q = (float*)c.phase;
    float* o = q + (size_t)SQ * NH * HD;
    float* o2 = o + (size_t)SQ * NH * HD;
    for (int b0 = 0; b0 < n; b0 += SQ) {
        int m = std::min(SQ, n - b0);
        const bool rf_d = !E_rf_off && m <= MAXR;
        bf16* oq_d = rf_d && !E_oq_off && !wo_a.sq && !wo_a.si ? c.d_obf : nullptr;
        linq(c, wq_b, c.qr + (size_t)b0 * QLR, QLR, m, q, NH * HD, 0, qb ? c.qrb + (size_t)b0 * QLR : nullptr);
        if (!rf_d) rope(st, q, NH * HD, m, NH, HD, kind, s + b0, 1, 0);
        if (pf) pf_rec(E, W.card, 0, st, l, PK_WQB);
        if (W.dspark) DPT("att wq_b + rope", st);
        int nsplit = 1, nk_a = 1 << 30;   // nk_a [dsv4-dec3-atts]: an upper bound on every row's keys (unknown: k_attn)
        const int kend = W.dspark ? (tl_dr_cap ? (n - 1) : (s + n - 1)) : -1, wlen = W.dspark ? WIN + n : WIN;
        if (m <= MAXR) {   // grid split of the last row (the largest); each row uses its own inside the kernel
            int nk = (W.dspark ? (tl_dr_cap ? (WIN + n) : std::min(wlen, s + n)) : std::min(WIN, s + b0 + m)) + nsel;
            nsplit = std::max(1, std::min(32, (nk + AT_KT - 1) / AT_KT));
            nk_a = nk;
        }
        if (m > MAXR && E->o.attn_tc) {
            if (E_attn2_off)
                KR_attn_tc<<<m, 256, TC_SMEM, st>>>(q, s + b0, kvb, sc ? sc->ckv : nullptr,
                                               nsel ? c.sel + (size_t)b0 * ITOPK : nullptr, nsel, ITOPK, W.sink, o);
            else   // [dsv4-pf-attn2]: the same output, 2.3x faster (bank-conflict-free fragments, ldmatrix.trans for V)
                KR_attn_tc2<<<m, 256, TC2_SMEM, st>>>(q, s + b0, kvb, sc ? sc->ckv : nullptr,
                                               nsel ? c.sel + (size_t)b0 * ITOPK : nullptr, nsel, ITOPK, W.sink, o);
        } else
        attn_kern(nk_a, nsplit)<<<dim3(m, NH / AT_HG, nsplit), 256, AT_SMEM, st>>>(
            q, s + b0, kvb, sc ? sc->ckv : nullptr, nsel ? c.sel + (size_t)b0 * ITOPK : nullptr, nsel, ITOPK, W.sink, o,
            nsplit, c.part, W.ratio, kend, wlen, 0, kvm, rf_d ? kind : -1, oq_d, p_pos_a, nullptr);
        if (nsplit > 1) k_attn_comb<<<dim3(m, NH), 256, 0, st>>>(c.part, nsplit, W.sink, o, 0, s + b0, rf_d ? kind : -1, oq_d, p_pos_a);
        if (!rf_d) rope(st, o, NH * HD, m, NH, HD, kind, s + b0, 1, 1);
        if (pf) pf_rec(E, W.card, 0, st, l, PK_ATT);
        if (W.dspark) DPT("att core + rope", st);
        if (n <= MAXR) PP(l, 5, st);
        // o: q_fp8 fused into attention store for m <= MAXR (Wave 4A)
        linq(c, wo_a, o, NH * HD, m, o2, OG * OLR, OLR, oq_d, nullptr, NH * HD);
        if (pf) pf_rec(E, W.card, 0, st, l, PK_WOA);
        if (W.dspark) DPT("att wo_a", st);
        linq(c, wo_b, o2, OG * OLR, m, c.ao + (size_t)b0 * D, D);
        if (pf) pf_rec(E, W.card, 0, st, l, PK_WOB);
        if (W.dspark) DPT("att wo_b", st);
    }
    if (n <= MAXR) PP(l, 6, st);
    // sel buffer note: rows [0, n) * ITOPK hold the selection used by the following non-index layers
    (void)nsel;
}

