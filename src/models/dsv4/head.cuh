// DSV4 engine: LM head. Lines 11735-11874 of src/dsv4/dsv4.cu before the R5 split.
// Holds: head_gemv (incl. tensor-core drafter rows), head_rows.
// A piece of engine.cu, included there inside namespace dsv4 after step_graph.cuh; not a standalone header.
// logits of rows [0, n) of the last card's final streams (rows idx) -> argmax / nll
// logits [m][V] of the normed rows x [m][5120] on the last card into its d_logits; R9 head split: the other cards get x
// (peer copy), run their rows and write them straight into the last card's buffer
// R22 [dsv4-r22-hmma]: the drafter's head rows (draft = true, m >= 2) on tensor cores; DSV4_NOHMMA=1 off
// Wave 2: DSV4_HEAD_MMA_TGT=1 (opt-in) also uses tensor-core head MMA for target verify passes (m >= 2)
static const bool g_hmma = getenv("DSV4_NOHMMA") == nullptr;
static const bool g_hmma_tgt = seedtier::env_switch(getenv("DSV4_HEAD_MMA_TGT"), true);
static inline int head_mma_min_r_val() {
    if (active_wisdom().active) return std::clamp(active_wisdom().p.head_mma_min_r, 2, 7);
    return 5;
}
static inline bool head_mma_draft_on() {
    if (active_wisdom().active) return active_wisdom().p.head_mma_draft;
    return true;
}
static void head_gemv(Engine* E, const float* x, int m, bool draft) {
    Card& c = E->cards.back();
    const bool tc = g_hmma && m >= 2 && m <= MAXR && ((draft && head_mma_draft_on()) || (g_hmma_tgt && m >= head_mma_min_r_val()));
    HProf* hq = nullptr;   // R23 DSV4_HPROF
    if (E_hprof && !tl_cap && E->hsplit) {
        hq = &g_hp[g_hpi];
        g_hpi ^= 1;
        hp_read(*hq);   // the call before the previous one: long done
        hq->kind = draft ? 1 : 0;
        hq->m = m;
        hq->nc = (int)E->cards.size();
        for (int k = 0; k < hq->nc; k++)
            if (!hq->e[k][0]) {
                DevGuard dg(E->cards[k].dev);
                DCK(cudaEventCreate(&hq->e[k][0]));
                DCK(cudaEventCreate(&hq->e[k][1]));
            }
    }
    if (E->head_q.sq || E->head_qk[0].sq) {   // [dsv4-rel-q8]: Q8_0 head, dp4a (x int8 per 32)
        if (!E->hsplit) {
            linq(c, E->head_q, x, D, m, c.d_logits, V);
            return;
        }
        const int NCq = (int)E->cards.size(), lastq = NCq - 1;
        static const bool nohosthead = getenv("DSV4_NOHOSTHEAD") != nullptr;   // repro switch (race hunt)
        if (E->hostx && !nohosthead) {   // [dsv4-rel-hostx]: no staged peer copies (each one blocks): x to mapped host memory, read in
            // place by the other cards; their slices D2H, then H2D into the last card's logits (all async)
            if (!E->h_hx)
                DCK(cudaHostAlloc((void**)&E->h_hx, (size_t)MAXR * D * 4, cudaHostAllocPortable | cudaHostAllocMapped));
            for (int k = 0; k < lastq; k++)
                if (!E->h_hl[k])
                    DCK(cudaHostAlloc((void**)&E->h_hl[k], (size_t)MAXR * (E->hr[k + 1] - E->hr[k]) * 4, cudaHostAllocPortable));
            DCK(cudaMemcpyAsync(E->h_hx, x, (size_t)m * D * 4, cudaMemcpyDeviceToHost, c.st));
            DCK(cudaEventRecord(E->ev_hx, c.st));
            for (int k = 0; k < lastq; k++) {
                Card& p = E->cards[k];
                DevGuard dg(p.dev);
                DCK(cudaStreamWaitEvent(p.st, E->ev_hx, 0));
                const int N = E->hr[k + 1] - E->hr[k];
                // Wave 6b (non-P2P): copy tiny x (<=120 KB) once into local VRAM p.d_hx instead of repeated PCIe reads!
                DCK(cudaMemcpyAsync(p.d_hx, E->h_hx, (size_t)m * D * 4, cudaMemcpyHostToDevice, p.st));
                linq(p, E->head_qk[k], p.d_hx, D, m, p.d_logits, N);
                DCK(cudaMemcpyAsync(E->h_hl[k], p.d_logits, (size_t)m * N * 4, cudaMemcpyDeviceToHost, p.st));
                DCK(cudaEventRecord(E->ev_hd[k], p.st));
            }
            linq(c, E->head_qk[lastq], x, D, m, c.d_logits + E->hr[lastq], V);
            for (int k = 0; k < lastq; k++) {
                const int N = E->hr[k + 1] - E->hr[k];
                DCK(cudaStreamWaitEvent(c.st, E->ev_hd[k], 0));
                DCK(cudaMemcpy2DAsync(c.d_logits + E->hr[k], (size_t)V * 4, E->h_hl[k], (size_t)N * 4, (size_t)N * 4, m,
                                      cudaMemcpyHostToDevice, c.st));
            }
            return;
        }
        for (int k = 0; k < lastq; k++) {
            if (E->vg_nopeer) DCK(cudaMemcpyPeerAsync(E->cards[k].d_hx, E->cards[k].dev, x, c.dev, (size_t)m * D * 4, c.st));
            else DCK(cudaMemcpyAsync(E->cards[k].d_hx, x, (size_t)m * D * 4, cudaMemcpyDefault, c.st));
            DCK(cudaEventRecord(E->ev_hx_k[k], c.st));
        }
        for (int k = 0; k < lastq; k++) {   // slices computed on their card, then whole rows copied (no 4 B remote stores)
            Card& p = E->cards[k];
            DevGuard dg(p.dev);
            DCK(cudaStreamWaitEvent(p.st, E->ev_hx_k[k], 0));
            const int N = E->hr[k + 1] - E->hr[k];
            if (hq) DCK(cudaEventRecord(hq->e[k][0], p.st));
            linq(p, E->head_qk[k], p.d_hx, D, m, p.d_logits, N);
            DCK(cudaMemcpy2DAsync(c.d_logits + E->hr[k], (size_t)V * 4, p.d_logits, (size_t)N * 4, (size_t)N * 4, m,
                                  cudaMemcpyDefault, p.st));
            if (hq) DCK(cudaEventRecord(hq->e[k][1], p.st));
            DCK(cudaEventRecord(E->ev_hd[k], p.st));
        }
        if (hq) DCK(cudaEventRecord(hq->e[lastq][0], c.st));
        linq(c, E->head_qk[lastq], x, D, m, c.d_logits + E->hr[lastq], V);
        if (hq) DCK(cudaEventRecord(hq->e[lastq][1], c.st));
        for (int k = 0; k < lastq; k++) DCK(cudaStreamWaitEvent(c.st, E->ev_hd[k], 0));
        return;
    }
    if (!E->hsplit) {
        if (tc) head_mma_dispatch(m, E->head, V, x, c.d_logits, V, c.st);
        else
        GEMV_DISPATCH(k_gemv_bf16, m, cdiv(V, 8), c.st, E->head, V, D, x, D, c.d_logits, V);
        return;
    }
    const int NC = (int)E->cards.size(), last = NC - 1;
    static const bool nohosthead_bf = getenv("DSV4_NOHOSTHEAD") != nullptr;
    if (E->hostx && !nohosthead_bf) {   // Wave 2: no-P2P BF16 head split through mapped/pinned host memory (all async!)
        if (!E->h_hx)
            DCK(cudaHostAlloc((void**)&E->h_hx, (size_t)MAXR * D * 4, cudaHostAllocPortable | cudaHostAllocMapped));
        for (int k = 0; k < last; k++)
            if (!E->h_hl[k])
                DCK(cudaHostAlloc((void**)&E->h_hl[k], (size_t)MAXR * (E->hr[k + 1] - E->hr[k]) * 4, cudaHostAllocPortable));
        DCK(cudaMemcpyAsync(E->h_hx, x, (size_t)m * D * 4, cudaMemcpyDeviceToHost, c.st));
        DCK(cudaEventRecord(E->ev_hx, c.st));
        for (int k = 0; k < last; k++) {
            Card& p = E->cards[k];
            DevGuard dg(p.dev);
            DCK(cudaStreamWaitEvent(p.st, E->ev_hx, 0));
            const int N = E->hr[k + 1] - E->hr[k];
            // Wave 6b (non-P2P): copy tiny x (<=120 KB) once into local VRAM p.d_hx so all 4040 blocks read fast VRAM!
            DCK(cudaMemcpyAsync(p.d_hx, E->h_hx, (size_t)m * D * 4, cudaMemcpyHostToDevice, p.st));
            if (tc) {
                head_mma_dispatch(m, E->head_k[k], N, p.d_hx, p.d_logits, N, p.st);
            } else if (m >= 2) {
                GEMV_DISPATCH(k_gemv_bf16t, m, cdiv(N, 8), p.st, E->head_k[k], N, D, p.d_hx, D, p.d_logits, N);
            } else {
                GEMV_DISPATCH(k_gemv_bf16, m, cdiv(N, 8), p.st, E->head_k[k], N, D, p.d_hx, D, p.d_logits, N);
            }
            DCK(cudaMemcpyAsync(E->h_hl[k], p.d_logits, (size_t)m * N * 4, cudaMemcpyDeviceToHost, p.st));
            DCK(cudaEventRecord(E->ev_hd[k], p.st));
        }
        const int N = V - E->hr[last];
        if (tc) head_mma_dispatch(m, E->head_k[last], N, x, c.d_logits + E->hr[last], V, c.st);
        else head_rows_gemv(m, E->head_k[last], N, x, c.d_logits + E->hr[last], c.st);
        for (int k = 0; k < last; k++) {
            const int Nk = E->hr[k + 1] - E->hr[k];
            DCK(cudaStreamWaitEvent(c.st, E->ev_hd[k], 0));
            DCK(cudaMemcpy2DAsync(c.d_logits + E->hr[k], (size_t)V * 4, E->h_hl[k], (size_t)Nk * 4, (size_t)Nk * 4, m,
                                  cudaMemcpyHostToDevice, c.st));
        }
        return;
    }
    for (int k = 0; k < last; k++) {
        if (E->vg_nopeer) DCK(cudaMemcpyPeerAsync(E->cards[k].d_hx, E->cards[k].dev, x, c.dev, (size_t)m * D * 4, c.st));
        else DCK(cudaMemcpyAsync(E->cards[k].d_hx, x, (size_t)m * D * 4, cudaMemcpyDefault, c.st));
        DCK(cudaEventRecord(E->ev_hx_k[k], c.st));
    }
    for (int k = 0; k < last; k++) {
        Card& p = E->cards[k];
        DevGuard dg(p.dev);
        DCK(cudaStreamWaitEvent(p.st, E->ev_hx_k[k], 0));
        const int N = E->hr[k + 1] - E->hr[k];
        // R23 (review r22 M1): drafter heads only, never inside a capture (target heads / the look-ahead graph)
        const bool hp = draft && !tl_cap && g_dn >= 0;
        if (hp) {
            if (!g_dhe[k][0]) { DCK(cudaEventCreate(&g_dhe[k][0])); DCK(cudaEventCreate(&g_dhe[k][1])); }
            DCK(cudaEventRecord(g_dhe[k][0], p.st));
            g_dhon = true;
        }
        if (hq) DCK(cudaEventRecord(hq->e[k][0], p.st));
        // Wave 2.3: compute locally into p.d_logits (stride N) then coalesce via one cudaMemcpy2DAsync over P2P
        // (eliminates scattered 4-byte PCIe BAR1 remote stores from k_head_mma / k_gemv_bf16, cutting HEAD_CARD_SKEW!).
        static const bool no_loc_head = getenv("DSV4_NOLOCHEAD") != nullptr;
        if (!no_loc_head && p.d_logits) {
            if (tc) head_mma_dispatch(m, E->head_k[k], N, p.d_hx, p.d_logits, N, p.st);
            else head_rows_gemv(m, E->head_k[k], N, p.d_hx, p.d_logits, p.st, N);
            DCK(cudaMemcpy2DAsync(c.d_logits + E->hr[k], (size_t)V * 4, p.d_logits, (size_t)N * 4, (size_t)N * 4, m,
                                  cudaMemcpyDefault, p.st));
        } else {
            if (tc) head_mma_dispatch(m, E->head_k[k], N, p.d_hx, c.d_logits + E->hr[k], V, p.st);
            else head_rows_gemv(m, E->head_k[k], N, p.d_hx, c.d_logits + E->hr[k], p.st);
        }
        if (hq) DCK(cudaEventRecord(hq->e[k][1], p.st));
        if (hp) DCK(cudaEventRecord(g_dhe[k][1], p.st));
        DCK(cudaEventRecord(E->ev_hd[k], p.st));
    }
    const int N = V - E->hr[last];
    if (hq) DCK(cudaEventRecord(hq->e[last][0], c.st));
    if (tc) head_mma_dispatch(m, E->head_k[last], N, x, c.d_logits + E->hr[last], V, c.st);
    else head_rows_gemv(m, E->head_k[last], N, x, c.d_logits + E->hr[last], c.st);
    if (hq) DCK(cudaEventRecord(hq->e[last][1], c.st));
    for (int k = 0; k < last; k++) DCK(cudaStreamWaitEvent(c.st, E->ev_hd[k], 0));
}

// Wave 4O: Multi-GPU sharded head + local top-64 (or greedy argmax) on every card!
// Eliminates the 0.8-2.3 MB P2P/host logit copy AND runs topk/argmax 4x-parallel over V/NC per card (copies only 1-3 KB
// pairs for sampling or 16-48 B for greedy!). Bit-for-bit identical probabilities/draws/argmax; works on P2P & non-P2P.
static inline bool shard_topk_enabled() {
    if (getenv("DSV4_NOSHARDTOPK") != nullptr) return false;
    if (active_wisdom().active) return active_wisdom().p.use_sharded_head;
    return true;
}
static void head_gemv_sharded(Engine* E, const float* x, int m, bool topk_mode, float* dst_pairs) {
    Card& c = E->cards.back();
    const int NC = (int)E->cards.size(), last = NC - 1;
    const bool q8 = E->head_q.sq || E->head_qk[0].sq;
    const bool tc = !q8 && g_hmma && g_hmma_tgt && m >= head_mma_min_r_val() && m <= MAXR;
    const size_t pair_floats = topk_mode ? (size_t)m * 64 * 2 : (size_t)m * 2;
    const size_t pair_bytes = pair_floats * 4;
    static const bool nohosthead = getenv("DSV4_NOHOSTHEAD") != nullptr;
    const bool use_host = E->hostx && !nohosthead;
    if (use_host) {
        if (!E->h_hx) DCK(cudaHostAlloc((void**)&E->h_hx, (size_t)MAXR * D * 4, cudaHostAllocPortable | cudaHostAllocMapped));
        for (int k = 0; k < last; k++) {
            if (!E->h_hpairs[k]) DCK(cudaHostAlloc((void**)&E->h_hpairs[k], (size_t)MAXR * 64 * 2 * 4, cudaHostAllocPortable));
        }
        DCK(cudaMemcpyAsync(E->h_hx, x, (size_t)m * D * 4, cudaMemcpyDeviceToHost, c.st));
        DCK(cudaEventRecord(E->ev_hx, c.st));
    } else {
        for (int k = 0; k < last; k++) {
            if (E->vg_nopeer) DCK(cudaMemcpyPeerAsync(E->cards[k].d_hx, E->cards[k].dev, x, c.dev, (size_t)m * D * 4, c.st));
            else DCK(cudaMemcpyAsync(E->cards[k].d_hx, x, (size_t)m * D * 4, cudaMemcpyDefault, c.st));
            DCK(cudaEventRecord(E->ev_hx_k[k], c.st));
        }
    }
    auto run_shard = [&](Card& p, int k, const float* xin, float* lg_out, float* pr_out) {
        const int N = E->hr[k + 1] - E->hr[k];
        if (q8) linq(p, E->head_qk[k], xin, D, m, lg_out, N);
        else if (tc) head_mma_dispatch(m, E->head_k[k], N, xin, lg_out, N, p.st);
        else head_rows_gemv(m, E->head_k[k], N, xin, lg_out, p.st, N);
        if (topk_mode) samp_topk_shard(lg_out, N, m, E->hr[k], pr_out, p.st);
        else k_argmax_shard<<<m, 1024, 0, p.st>>>(lg_out, N, E->hr[k], pr_out);
    };
    for (int k = 0; k < last; k++) {
        Card& p = E->cards[k];
        DevGuard dg(p.dev);
        DCK(cudaStreamWaitEvent(p.st, use_host ? E->ev_hx : E->ev_hx_k[k], 0));
        if (use_host) DCK(cudaMemcpyAsync(p.d_hx, E->h_hx, (size_t)m * D * 4, cudaMemcpyHostToDevice, p.st));
        run_shard(p, k, p.d_hx, p.d_logits, p.d_hpairs);
        if (use_host) DCK(cudaMemcpyAsync(E->h_hpairs[k], p.d_hpairs, pair_bytes, cudaMemcpyDeviceToHost, p.st));
        else DCK(cudaMemcpyAsync(dst_pairs + (size_t)k * pair_floats, p.d_hpairs, pair_bytes, cudaMemcpyDefault, p.st));
        DCK(cudaEventRecord(E->ev_hd[k], p.st));
    }
    run_shard(c, last, x, c.d_logits, dst_pairs + (size_t)last * pair_floats);
    for (int k = 0; k < last; k++) {
        DCK(cudaStreamWaitEvent(c.st, E->ev_hd[k], 0));
        if (use_host) DCK(cudaMemcpyAsync(dst_pairs + (size_t)k * pair_floats, E->h_hpairs[k], pair_bytes, cudaMemcpyHostToDevice, c.st));
    }
}

static void head_rows(Engine* E, int row0, int n, int* argmax_out, const int* tgt, float* nll, bool allow_shard = false) {
    Card& c = E->cards.back();
    DCK(cudaSetDevice(c.dev));
    const int NC = (int)E->cards.size();
    const bool can_shard_greedy = allow_shard && E->hsplit && NC >= 2 && NC <= MAXCARDS && shard_topk_enabled() && !nll &&
                                  !E->xray.beh_on && !E_hprof && argmax_out && c.d_hpairs;
    const bool can_shard_samp = can_shard_greedy && NC <= 8;   // shared common/kernels/sample.cu row_probs uses int head[8]
    for (int i0 = 0; i0 < n; i0 += MAXR) {
        int m = std::min(MAXR, n - i0);
        float* xx = c.f32tmp2;
        k_hc_pre_rms<<<m, 1024, 0, c.st>>>(c.h + (size_t)(row0 + i0) * HC * D,
                                           c.pre + (size_t)(row0 + i0) * HC, E->fnorm, m, xx);
        if (can_shard_samp && E->samp_on && E->samp) {
            head_gemv_sharded(E, xx, m, true, samp_pairs_ptr(E->samp));
            samp_rows_sharded(E->samp, NC, m, c.d_tok, c.st);
            DCK(cudaMemcpyAsync(argmax_out + i0, c.d_tok, m * 4, cudaMemcpyDeviceToHost, c.st));
            DCK(cudaStreamSynchronize(c.st));
            continue;
        }
        if (can_shard_greedy && !E->samp_on) {
            head_gemv_sharded(E, xx, m, false, c.d_hpairs);
            k_argmax_merge<<<m, 32, 0, c.st>>>(c.d_hpairs, NC, m, c.d_tok);
            DCK(cudaMemcpyAsync(argmax_out + i0, c.d_tok, m * 4, cudaMemcpyDeviceToHost, c.st));
            DCK(cudaStreamSynchronize(c.st));
            continue;
        }
        head_gemv(E, xx, m);
        if (DSV4_XRAY_UNLIKELY(E->xray.beh_on && !tl_cap)) xray_beh_logits(E, m, c.d_logits, c.st);
        if (argmax_out && E->samp_on && !nll) {   // [dsv4-rel-sample]: one sampled token per row
            samp_rows(E->samp, c.d_logits, V, m, c.d_tok, c.st);
            DCK(cudaMemcpyAsync(argmax_out + i0, c.d_tok, m * 4, cudaMemcpyDeviceToHost, c.st));
        } else if (argmax_out) {
            k_argmax<<<m, 1024, 0, c.st>>>(c.d_logits, V, c.d_tok);
            DCK(cudaMemcpyAsync(argmax_out + i0, c.d_tok, m * 4, cudaMemcpyDeviceToHost, c.st));
        }
        if (nll) {
            DCK(cudaMemcpyAsync(c.d_tok + MAXR, tgt + i0, m * 4, cudaMemcpyHostToDevice, c.st));
            k_nll<<<m, 1024, 0, c.st>>>(c.d_logits, V, c.d_tok + MAXR, c.d_nll);
            DCK(cudaMemcpyAsync(nll + i0, c.d_nll, m * 4, cudaMemcpyDeviceToHost, c.st));
        }
        if (argmax_out || nll) DCK(cudaStreamSynchronize(c.st));
    }
}

// Wave 4O: Speculative sampled target verify head (uses 4-GPU sharded top-k + 1-3 KB gather when eligible!)
static void head_rows_accept(Engine* E, int R, const int* in_tokens, int nd, int pos) {
    Card& c = E->cards.back();
    DCK(cudaSetDevice(c.dev));
    const int NC = (int)E->cards.size();
    float* xx = c.f32tmp2;
    k_hc_pre_rms<<<R, 1024, 0, c.st>>>(c.h, c.pre, E->fnorm, R, xx);
    const bool can_shard = E->hsplit && NC >= 2 && NC <= 8 && shard_topk_enabled() && !E->xray.beh_on && !E_hprof && c.d_hpairs;
    if (can_shard) {
        head_gemv_sharded(E, xx, R, true, samp_pairs_ptr(E->samp));
        samp_accept_sharded(E->samp, NC, in_tokens, nd, pos, EOS, -1, E->h_emit, c.st);
    } else {
        head_gemv(E, xx, R);
        if (DSV4_XRAY_UNLIKELY(E->xray.beh_on && !tl_cap)) xray_beh_logits(E, R, c.d_logits, c.st);
        samp_accept(E->samp, c.d_logits, V, in_tokens, nd, pos, EOS, -1, E->h_emit, c.st);
    }
    DCK(cudaStreamSynchronize(c.st));
}

