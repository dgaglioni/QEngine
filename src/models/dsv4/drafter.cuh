// DSV4 engine: DSpark draft head, verify, rollback. Lines 12519-12793 of src/dsv4/dsv4.cu before the R5 split.
// Holds: draft_window, moe_draft, dacc_score, draft_block, rollback.
// A piece of engine.cu, included there inside namespace dsv4 after prefill.cuh; not a standalone header.
// ---------------------------------------------------------------- DSpark: draft head, verify, rollback

// the draft stages' window KV for the captured main positions mh_pos0 .. + mh_n - 1:
// main_x = main_norm(main_proj(cat of the 3 target layers' stream means)); per stage kv_norm(wkv(main_x)), rope, FP8
static void draft_window(Engine* E) {
    NvR nvw("draft window");
    Card& c = E->cards.back();
    DCK(cudaSetDevice(c.dev));
    cudaStream_t st = c.st;
    g_dn = -1;   // R22 profile: a window not followed by a block (plain steps) is dropped at the next window
    dp_open(st);
    const bool use_dgw = !E_dgraph_off && !E_drprof && !g_lchk && c.d_dctx && E->h_dctx &&
                         (c.st == c.est) && E->mh_n >= 1 && E->mh_n <= MAXR;
    if (use_dgw) {
        const int m = E->mh_n;
        DraftCtx* hd = &E->h_dctx[E->dctx_i++ & 3];
        hd->win_p = E->mh_pos0;
        DCK(cudaMemcpyAsync(&c.d_dctx->win_p, &hd->win_p, sizeof(int), cudaMemcpyHostToDevice, st));
        if (!E->dg_win[m] || E->dg_win_gen[m] != E->mrg_gen) {
            if (E->dg_win[m]) { DCK(cudaGraphExecDestroy(E->dg_win[m])); E->dg_win[m] = nullptr; }
            std::swap(c.st, c.cst);
            DCK(cudaStreamBeginCapture(c.st, cudaStreamCaptureModeRelaxed));
            linq(c, E->mp, c.d_mh, 3 * D, m, c.d_mx, D);
            rms(c.st, c.d_mx, D, E->mnorm, c.d_mx, D, m, D);
            for (int k = 0; k < 3; k++) {
                Layer& W = E->M[k];
                float* kv = c.ao;
                linq(c, W.wkv, c.d_mx, D, m, kv, HD);
                if (!E_fuse_off) {
                    k_kv_tail<<<m, 256, 0, c.st>>>(kv, HD, W.kv_norm, 0, 0, W.kvw, 0, nullptr, nullptr, nullptr, nullptr,
                                                   0, W.kmask, &c.d_dctx->win_p);
                } else {
                    rms(c.st, kv, HD, W.kv_norm, kv, HD, m, HD);
                    rope(c.st, kv, HD, m, 1, HD, 0, 0, 1, 0, &c.d_dctx->win_p);
                    q_fp8(c.st, kv, HD, m, HD, nullptr, 0, W.kvw, HD, 0, W.kmask, &c.d_dctx->win_p);
                }
            }
            cudaGraph_t gw = nullptr;
            DCK(cudaStreamEndCapture(c.st, &gw));
            std::swap(c.st, c.cst);
            DCK(cudaGraphInstantiate(&E->dg_win[m], gw, 0));
            DCK(cudaGraphDestroy(gw));
            if (!E_gup_off) DCK(cudaGraphUpload(E->dg_win[m], st));
            E->dg_win_gen[m] = E->mrg_gen;
        }
        DCK(cudaGraphLaunch(E->dg_win[m], st));
        E->mh_n = 0;
        return;
    }
    for (int i0 = 0; i0 < E->mh_n; i0 += MAXR) {
        int m = std::min(MAXR, E->mh_n - i0), p = E->mh_pos0 + i0;
        linq(c, E->mp, c.d_mh + (size_t)i0 * 3 * D, 3 * D, m, c.d_mx, D);
        rms(st, c.d_mx, D, E->mnorm, c.d_mx, D, m, D);
        DPT("window main_proj + norm", st);
        for (int k = 0; k < 3; k++) {
            Layer& W = E->M[k];
            float* kv = c.ao;
            linq(c, W.wkv, c.d_mx, D, m, kv, HD);
            if (!E_fuse_off) {
                k_kv_tail<<<m, 256, 0, st>>>(kv, HD, W.kv_norm, 0, p, W.kvw, 0, nullptr, nullptr, nullptr, nullptr,
                                             p, W.kmask, nullptr);
            } else {
                rms(st, kv, HD, W.kv_norm, kv, HD, m, HD);
                rope(st, kv, HD, m, 1, HD, 0, p, 1, 0);
                q_fp8(st, kv, HD, m, HD, nullptr, 0, W.kvw, HD, p, W.kmask);
            }
        }
    }
    E->mh_n = 0;
    DPT("window kv x3", st);
}

// MoE of a draft stage: 128 experts top-3, all in VRAM (no host part)
static const bool dmoe_g = getenv("DSV4_NODMOEG") == nullptr;
static const bool E_gahead_off = getenv("DSV4_NOGAHEAD") != nullptr;   // R19: no speculative capture in draft_block
// R22 [dsv4-r22-dshs]: the drafter's shared expert on the side stream beside its routed experts; DSV4_NODSHS=1 off
static const bool g_dshs = getenv("DSV4_NODSHS") == nullptr;
static void moe_draft(Engine* E, Card& c, Layer& W, int R) {
    cudaStream_t st = c.st;
    // Wave 5: side-stream shared expert works for BOTH INT8 and native FP8 weights (linq uses dedicated c.xbs / c.f32s!)
    const bool shs = g_dshs && !E_shs_off;
    bf16* dr_xqs = (tl_dr_cap && !E_hcf_off && !E_hcfr_off && !E_hcfr4_off && !W.sh_w1.si) ? c.d_xqs : nullptr;
    if (shs) {   // needs only c.x, joined before the combine
        DCK(cudaEventRecord(c.ev_s0, st));
        DCK(cudaStreamWaitEvent(c.st2, c.ev_s0, 0));
        linq(c, W.sh_w1, c.x, D, R, c.d_shg, 2 * INTER, 0, dr_xqs, c.st2);
        if (!W.sh_w2.si && !W.sh_w2.sq && !E_fuse_off && !E_gluq_off) {
            k_glu_rows_q<<<cdiv((size_t)R * INTER, 256), 256, 0, c.st2>>>(c.d_shg, c.ones, R, c.xbs);
            linq(c, W.sh_w2, c.d_shg + (size_t)R * 2 * INTER, INTER, R, c.d_shy, D, 0, c.xbs, c.st2);
        } else {
            k_glu_rows<<<cdiv((size_t)R * INTER, 256), 256, 0, c.st2>>>(c.d_shg, c.ones, R, c.d_shg + (size_t)R * 2 * INTER);
            linq(c, W.sh_w2, c.d_shg + (size_t)R * 2 * INTER, INTER, R, c.d_shy, D, 0, nullptr, c.st2);
        }
        DCK(cudaEventRecord(c.ev_s1, c.st2));
    }
    float* logits = c.f32tmp2;
    lin32(c, W.gate_w, DS_NE, D, c.x, D, R, logits, DS_NE);
    DPT("moe gate", st);
    int* rids = (int*)c.d_rpack;
    float* rw = (float*)(rids + MAXR * TOPK);
    float* xq = rw + MAXR * TOPK;
    k_route_d<<<cdiv((size_t)R * 32, 256), 256, 0, st>>>(logits, W.gate_b, R, rids, rw);
    if (g_dn >= 0 && R == 5) {   // R22 profile: distinct experts per stage
        if (!g_drids) { DCK(cudaHostAlloc(&g_drids, 3 * 48 * 4, cudaHostAllocPortable)); memset(g_drids, 0, 3 * 48 * 4); }
        const int k = W.lid - NL;
        DCK(cudaMemcpyAsync(g_drids + 48 * k, rids, 5 * TOPK * 4, cudaMemcpyDeviceToHost, st));
        g_drids[48 * k + 47] = 1;
    }
    const size_t XB = expert_bytes(XF_FP4);
    if (W.xcb3 && c.d_dq8) {   // R22 [dsv4-r22-dmoe8]: x int8 per 32 straight from c.x (no FP8 rounding first)
        const size_t XB3 = expert_bytes(XF_CB3);
        int8_t* hq = c.d_dq8 + (size_t)MAXR * D;
        float* hs = c.d_dq8s + (size_t)MAXR * D / 32;
        gg_q8x_launch(c.x, R * D, c.d_dq8, c.d_dq8s, st);
        DPT("moe route + q", st);
        lchk_pre();   // (R23, review r22 L5: DSV4_LCHECK=1)
        // pair-major grid: choices of one row band in the same wave (shared experts from L2)
        k_dmoe8<4, 10, true, false, true><<<dim3(TOPK * R, 2 * INTER / 64), 256, 0, st>>>(c.d_dq8, c.d_dq8s, 0, rids, W.d_slot,
                                                                                          W.xslots, XB3, c.d_cb, c.d_gu);
        lchk("k_dmoe8 gate/up");
        DPT("moe cb3 gate/up", st);
        k_moe_glu<<<cdiv((size_t)R * TOPK * INTER, 256), 256, 0, st>>>(c.d_gu, rw, rids, W.d_slot, R, c.d_hh, nullptr);
        gg_q8x_launch(c.d_hh, R * TOPK * INTER, hq, hs, st);
        DCK(cudaMemsetAsync(c.d_yx, 0, (size_t)R * TOPK * D * 4, st));   // padding rows
        DPT("moe glu + q + memset", st);
        k_dmoe8<2, 9, true, false, true><<<dim3(TOPK * R, D / 128), 256, 0, st>>>(hq, hs, 1, rids, W.d_slot, W.xslots, XB3,
                                                                                  c.d_cb, c.d_yx);
        lchk("k_dmoe8 down");
        DPT("moe cb3 down", st);
    } else if (W.xcb3) {   // R8: cb3 drafter experts (the slot table is the identity, padding id -> -1)
        q_fp8(st, c.x, D, R, D, xq, D, nullptr, 0);
        DPT("moe route + q", st);
        const size_t XB3 = expert_bytes(XF_CB3);
        if (dmoe_g)   // R19 [dsv4-r19-dmoe]: x staged in shared memory as bf16 (bit-identical), DSV4_NODMOEG=1 off
            k_moe_cb3s<8><<<dim3(2 * INTER / 32, TOPK * R), 256, 0, st>>>(xq, 0, rids, W.d_slot, W.xslots, XB3, c.d_cb, c.d_gu);
        else
        k_moe_cb3<8><<<dim3(2 * INTER / 32, TOPK * R), 256, 0, st>>>(xq, 0, rids, W.d_slot, W.xslots, XB3, c.d_cb, c.d_gu);
        DPT("moe cb3 gate/up", st);
        k_moe_glu<<<cdiv((size_t)R * TOPK * INTER, 256), 256, 0, st>>>(c.d_gu, rw, rids, W.d_slot, R, c.d_hh, nullptr);
        q_fp8(st, c.d_hh, INTER, R * TOPK, INTER, c.d_hh, INTER, nullptr, 0);
        DCK(cudaMemsetAsync(c.d_yx, 0, (size_t)R * TOPK * D * 4, st));   // padding rows (the FP4 down zeroes them itself)
        DPT("moe glu + q + memset", st);
        if (dmoe_g)
            k_moe_cb3s<2><<<dim3(D / 128, TOPK * R), 256, 0, st>>>(c.d_hh, 1, rids, W.d_slot, W.xslots, XB3, c.d_cb, c.d_yx);
        else
        k_moe_cb3<2><<<dim3(D / 128, TOPK * R), 256, 0, st>>>(c.d_hh, 1, rids, W.d_slot, W.xslots, XB3, c.d_cb, c.d_yx);
        DPT("moe cb3 down", st);
    } else if (E->fp4_mma) {
        if (!dr_xqs) q_fp8(st, c.x, D, R, D, xq, D, nullptr, 0);
        DPT("moe route + q", st);
        mxfp4_decode_w13(c.d_mx_plan, rids, W.d_slot, dr_xqs ? nullptr : xq, R, W.xslots, XB, dr_xqs ? dr_xqs : c.d_mx_xb, c.d_gu, st);
        if (E->xray.on) E->xray.mxfp4_mma_calls.fetch_add(1, std::memory_order_relaxed);
        DPT("moe fp4 mma gate/up", st);
        mxfp4_decode_glu_w2(c.d_mx_plan, c.d_gu, rw, rids, W.d_slot, R, W.xslots, XB, c.d_mx_hb, c.d_yx, st, /*zero_yx=*/false);
        DPT("moe fp4 mma glu + down", st);
    } else {
    q_fp8(st, c.x, D, R, D, xq, D, nullptr, 0);
    k_moe_gemv5<8><<<dim3(2 * INTER / 64, TOPK * R), 256, 0, st>>>(xq, 0, rids, W.d_slot, W.xslots, XB, c.d_gu);
    k_moe_glu<<<cdiv((size_t)R * TOPK * INTER, 256), 256, 0, st>>>(c.d_gu, rw, rids, W.d_slot, R, c.d_hh, nullptr);
    q_fp8(st, c.d_hh, INTER, R * TOPK, INTER, c.d_hh, INTER, nullptr, 0);
    k_moe_gemv5<8><<<dim3(D / 64, TOPK * R), 256, 0, st>>>(c.d_hh, 1, rids, W.d_slot, W.xslots, XB, c.d_yx);
    }
    if (shs) {
        DCK(cudaStreamWaitEvent(st, c.ev_s1, 0));
        DPT("shared expert join (side stream)", st);
    } else {
    linq(c, W.sh_w1, c.x, D, R, c.d_shg, 2 * INTER, 0, dr_xqs);   // [w1; w3]: g in columns 0 .. 2303, u in 2304 .. 4607
    DPT("shared w1w3 fp8", st);
    if (!W.sh_w2.si && !W.sh_w2.sq && !E_fuse_off && !E_gluq_off) {
        k_glu_rows_q<<<cdiv((size_t)R * INTER, 256), 256, 0, st>>>(c.d_shg, c.ones, R, c.xb);
        linq(c, W.sh_w2, c.d_shg + (size_t)R * 2 * INTER, INTER, R, c.d_shy, D, 0, c.xb);
    } else {
        k_glu_rows<<<cdiv((size_t)R * INTER, 256), 256, 0, st>>>(c.d_shg, c.ones, R, c.d_shg + (size_t)R * 2 * INTER);
        linq(c, W.sh_w2, c.d_shg + (size_t)R * 2 * INTER, INTER, R, c.d_shy, D);
    }
    DPT("shared glu + w2 fp8", st);
    }
    k_moe_comb_d<<<cdiv((size_t)R * D, 256), 256, 0, st>>>(c.d_yx, c.d_shy, R, c.ao);
    DPT("moe comb", st);
}

// R22 drafter acceptance gate (DSV4_DACC=1, opt-in): every call is a one-row step followed by a full draft block, so
// the target's text does not depend on the drafter; each block (position s, drafts for s + 1 .. s + 5, confidences) is
// scored against the realised tokens at the next reset / exit: mean leading matches of the full block, of the tau-gated
// block (= accepted drafts per pass of the gated policy), gate length, conditional acceptance per row
static const bool g_dacc = getenv("DSV4_DACC") != nullptr;
struct DaccBlk { int s; int d[5]; float c[5]; };
static std::vector<DaccBlk> g_dacc_b;
static void dacc_score(Engine* E) {
    if (!g_dacc || g_dacc_b.empty()) return;
    const std::vector<int>& h = E->toks;
    long n = 0, sl = 0, sg = 0, sn = 0, tried[5] = {}, ok[5] = {};
    for (const DaccBlk& b : g_dacc_b) {
        if (b.s + 5 >= (int)h.size()) continue;
        int L = 0;
        while (L < 5 && b.d[L] == h[b.s + 1 + L]) L++;
        for (int i = 0; i <= std::min(L, 4); i++) { tried[i]++; ok[i] += i < L; }
        float cp = 1.f;
        int k = 0;
        while (k < 5 && (cp *= 1.f / (1.f + expf(-b.c[k]))) >= E->o.dspark_tau) k++;
        n++; sl += L; sg += std::min(L, k); sn += k;
    }
    if (n) logf_("DACC %ld blocks: full-block accepted %.4f, gated (tau %.2f) accepted %.4f, gate length %.4f; per row "
                 "conditional %.3f %.3f %.3f %.3f %.3f\n", n, (double)sl / n, E->o.dspark_tau, (double)sg / n, (double)sn / n,
                 tried[0] ? (double)ok[0] / tried[0] : 0, tried[1] ? (double)ok[1] / tried[1] : 0,
                 tried[2] ? (double)ok[2] / tried[2] : 0, tried[3] ? (double)ok[3] / tried[3] : 0,
                 tried[4] ? (double)ok[4] / tried[4] : 0);
    g_dacc_b.clear();
}

static void dgraph_clear(Engine* E) {
    if (E->cards.empty()) return;
    Card& c = E->cards.back();
    DevGuard dg(c.dev);
    for (auto& e : E->dg_body) {
        if (e.body) { cudaGraphExecDestroy(e.body); e.body = nullptr; }
    }
    E->dg_body.clear();
    if (E->dg_tail) { cudaGraphExecDestroy(E->dg_tail); E->dg_tail = nullptr; }
    E->dg_tail_gen = -1;
    for (int m = 0; m <= MAXR; m++) {
        if (E->dg_win[m]) { cudaGraphExecDestroy(E->dg_win[m]); E->dg_win[m] = nullptr; }
        E->dg_win_gen[m] = -1;
    }
}

// draft block: row 0 = tok at position s, rows 1..4 = the noise token; 3 stages, then head + Markov bias
// (sequential over the block: each row's bias uses the previous row's draft) -> E->drafts [5], E->dconf [5]
static void draft_block(Engine* E, int s, int tok, std::function<void()> overlap_cb = nullptr) {
    NvR nvb("draft block");
    constexpr int B = 5;
    Card& c = E->cards.back();
    DCK(cudaSetDevice(c.dev));
    cudaStream_t st = c.st;
    dp_open(st);
    emb_row(E, tok, E->h_demb);
    if (!E->demb_noise_init) {
        for (int i = 1; i < B; i++) memcpy(E->h_demb + (size_t)i * D, E->h_noise.data(), (size_t)D * 2);
        // Wave 4F: keep constant noise row in VRAM (c.d_demb + D) once so k_embed_draft reads ONLY row 0 (10 KB) over PCIe!
        DCK(cudaMemcpyAsync(c.d_demb + D, E->h_noise.data(), (size_t)D * 2, cudaMemcpyHostToDevice, st));
        E->demb_noise_init = true;
    }
    float* xx = c.f32tmp2;                 // [5][5120] collapsed streams (confidence input)
    float* xn = c.f32tmp2 + (size_t)B * D;  // normed (head input)
    static const bool head2 = getenv("DSV4_HEAD2") != nullptr;   // R22 diagnostic: the head again, timed apart
    const bool use_dg = !E_dgraph_off && !E_drprof && !E_rf_off && !g_lchk && !head2 && E->mk_q &&
                        c.d_dctx && E->h_dctx && (c.st == c.est);
    if (use_dg) {
        // Wave 4B: Static parameterized CUDA graph for DSpark 3-stage body (~70 kernels -> 1 launch) + Markov/conf/D2H tail (~10 kernels -> 1 launch)!
        c.pre = c.pre_base;
        c.fpre = c.fpre_base;
        DraftCtx* hd = &E->h_dctx[E->dctx_i++ & 3];
        hd->s = s;
        hd->tok = tok;
        DCK(cudaMemcpyAsync(c.d_dctx, hd, 2 * sizeof(int), cudaMemcpyHostToDevice, st));
        const int nsplit = 5;   // constant upper bound for WIN+B=133 keys (extra splits exit in 0 iters, 1 single graph EVER!)
        DGraphKey dk{nsplit, E->mrg_gen};
        cudaGraphExec_t body_ex = nullptr;
        for (auto& e : E->dg_body) {
            if (e.key == dk) { body_ex = e.body; break; }
        }
        if (!body_ex) {
            std::swap(c.st, c.cst);
            std::swap(c.st2, c.cst2);
            tl_dr_cap = true;
            const bool dr_hcf = !E_hcf_off && !E_hcfr_off && !E_hcfr4_off && !E->M[0].wq_a.si;
            DCK(cudaStreamBeginCapture(c.st, cudaStreamCaptureModeRelaxed));
            if (E_embm_off) DCK(cudaMemcpyAsync(c.d_demb, E->h_demb, (size_t)D * 2, cudaMemcpyHostToDevice, c.st));
            k_embed_draft<<<cdiv((size_t)B * (D / 8), 256), 256, 0, c.st>>>(
                E_embm_off ? c.d_demb : E->h_demb, c.d_demb + D, B, c.h, c.pre);
            int selk = 0;
            for (int k = 0; k < 3; k++) {
                Layer& W = E->M[k];
                if (dr_hcf) {
                    if (k == 0) {
                        hc_fused_r6_launch<false>(
                            c.h, nullptr, nullptr, nullptr, W.hc_fn[0], W.hc_scale[0], W.hc_base[0],
                            c.mix, c.ss, c.apre, c.apost, c.acomb, c.pre, W.attn_norm, c.x,
                            (unsigned*)c.d_cnt + 4, B, E_qkv1_off ? nullptr : c.xb + (size_t)MAXR * 32768, c.st, !E_hcfr6_off);
                    } else {
                        // Wave 4O: Fuse prior stage's FFN k_hc_post directly into stage k's attention hc_fused_r6<true>!
                        hc_fused_r6_launch<true>(
                            c.h, c.ao, c.fpost, c.fcomb, W.hc_fn[0], W.hc_scale[0], W.hc_base[0],
                            c.mix, c.ss, c.apre, c.apost, c.acomb, c.pre, W.attn_norm, c.x,
                            (unsigned*)c.d_cnt + 4, B, E_qkv1_off ? nullptr : c.xb + (size_t)MAXR * 32768, c.st, !E_hcfr6_off);
                    }
                    attention(E, c, W, W.lid, s, B, &selk);
                    hc_fused_r6_launch<true>(
                        c.h, c.ao, c.apost, c.acomb, W.hc_fn[1], W.hc_scale[1], W.hc_base[1],
                        c.mix, c.ss, c.fpre, c.fpost, c.fcomb, c.apre, W.ffn_norm, c.x,
                        (unsigned*)c.d_cnt + 4, B, c.d_xqs, c.st, !E_hcfr6_off);
                    moe_draft(E, c, W, B);
                    if (k == 2) k_hc_post<<<cdiv((size_t)B * D, 256), 256, 0, c.st>>>(c.h, c.ao, c.fpost, c.fcomb, B);
                } else {
                    hc_mixes(c, W, 0, c.h, B, c.apre, c.apost, c.acomb);
                    k_hc_pre_rms<<<B, 1024, 0, c.st>>>(c.h, c.pre, W.attn_norm, B, c.x);
                    attention(E, c, W, W.lid, s, B, &selk);
                    k_hc_post<<<cdiv((size_t)B * D, 256), 256, 0, c.st>>>(c.h, c.ao, c.apost, c.acomb, B);
                    hc_mixes(c, W, 1, c.h, B, c.fpre, c.fpost, c.fcomb);
                    k_hc_pre_rms<<<B, 1024, 0, c.st>>>(c.h, c.apre, W.ffn_norm, B, c.x);
                    moe_draft(E, c, W, B);
                    k_hc_post<<<cdiv((size_t)B * D, 256), 256, 0, c.st>>>(c.h, c.ao, c.fpost, c.fcomb, B);
                }
                std::swap(c.pre, c.fpre);
            }
            k_hc_pre_rms_both<<<B, 1024, 0, c.st>>>(c.h, c.pre, E->dnorm, B, xx, xn);
            cudaGraph_t gb = nullptr;
            DCK(cudaStreamEndCapture(c.st, &gb));
            tl_dr_cap = false;
            std::swap(c.st, c.cst);
            std::swap(c.st2, c.cst2);
            c.pre = c.pre_base;
            c.fpre = c.fpre_base;
            DCK(cudaGraphInstantiate(&body_ex, gb, 0));
            DCK(cudaGraphDestroy(gb));
            if (!E_gup_off) DCK(cudaGraphUpload(body_ex, st));
            E->dg_body.push_back({dk, body_ex});
            E->dg_caps++;
        } else {
            E->dg_hits++;
        }
        DCK(cudaGraphLaunch(body_ex, st));
        std::swap(c.pre, c.fpre);   // mirror 3 odd stage swaps
        head_gemv(E, xn, B, true);
        if (!E->dg_tail || E->dg_tail_gen != E->mrg_gen) {
            if (E->dg_tail) { DCK(cudaGraphExecDestroy(E->dg_tail)); E->dg_tail = nullptr; }
            DCK(cudaStreamBeginCapture(c.cst, cudaStreamCaptureModeRelaxed));
            k_mk_init<<<1, 32, 0, c.cst>>>(c.d_dtok, 0, c.d_mkey, &c.d_dctx->tok);
            const int mkg = markov8_grid(c.dev);
            for (int i = 0; i < B; i++)
                k_markov8<<<mkg, 256, 0, c.cst>>>(E->mk_q, E->mk_s, E->mk_emb, i, c.d_dtok, c.d_mkey,
                                                  c.d_logits + (size_t)i * V, c.d_embf, V);
            k_mk_last<<<1, 32, 0, c.cst>>>(c.d_dtok, c.d_mkey, B);
            k_conf<<<B, 256, 0, c.cst>>>(xx, c.d_embf, E->conf_w, c.d_conf);
            DCK(cudaMemcpyAsync(c.h_dout, c.d_dtok + 1, B * 4, cudaMemcpyDeviceToHost, c.cst));
            DCK(cudaMemcpyAsync(c.h_dout + 64, c.d_conf, B * 4, cudaMemcpyDeviceToHost, c.cst));
            cudaGraph_t gt = nullptr;
            DCK(cudaStreamEndCapture(c.cst, &gt));
            DCK(cudaGraphInstantiate(&E->dg_tail, gt, 0));
            DCK(cudaGraphDestroy(gt));
            if (!E_gup_off) DCK(cudaGraphUpload(E->dg_tail, st));
            E->dg_tail_gen = E->mrg_gen;
        }
        DCK(cudaGraphLaunch(E->dg_tail, st));
        if (overlap_cb) {
            overlap_cb();
            DCK(cudaSetDevice(c.dev));
        }
        DCK(cudaStreamSynchronize(st));
        memcpy(E->drafts, c.h_dout, B * 4);
        memcpy(E->dconf, c.h_dout + 64, B * 4);
        if (g_dacc) {
            DaccBlk b{s, {}, {}};
            for (int i = 0; i < B; i++) b.d[i] = E->drafts[i], b.c[i] = E->dconf[i];
            g_dacc_b.push_back(b);
        }
        E->have_draft = true;
        return;
    }
    if (E_embm_off) DCK(cudaMemcpyAsync(c.d_demb, E->h_demb, (size_t)D * 2, cudaMemcpyHostToDevice, st));
    k_embed_draft<<<cdiv((size_t)B * (D / 8), 256), 256, 0, st>>>(
        E_embm_off ? c.d_demb : E->h_demb, c.d_demb + D, B, c.h, c.pre);   // Wave 4F: uint4 row-0 + VRAM noise
    int selk = 0;
    for (int k = 0; k < 3; k++) {
        Layer& W = E->M[k];
        DPT(k == 0 ? "embed" : "hc post (ffn)", st);
        hc_mixes(c, W, 0, c.h, B, c.apre, c.apost, c.acomb);
        k_hc_pre_rms<<<B, 1024, 0, st>>>(c.h, c.pre, W.attn_norm, B, c.x);
        DPT("hc mixes + pre (attn)", st);
        attention(E, c, W, W.lid, s, B, &selk);
        k_hc_post<<<cdiv((size_t)B * D, 256), 256, 0, st>>>(c.h, c.ao, c.apost, c.acomb, B);
        hc_mixes(c, W, 1, c.h, B, c.fpre, c.fpost, c.fcomb);
        k_hc_pre_rms<<<B, 1024, 0, st>>>(c.h, c.apre, W.ffn_norm, B, c.x);
        DPT("hc post + mixes + pre (ffn)", st);
        moe_draft(E, c, W, B);
        k_hc_post<<<cdiv((size_t)B * D, 256), 256, 0, st>>>(c.h, c.ao, c.fpost, c.fcomb, B);
        std::swap(c.pre, c.fpre);
    }
    DPT("hc post (ffn)", st);
    k_hc_pre_rms_both<<<B, 1024, 0, st>>>(c.h, c.pre, E->dnorm, B, xx, xn);
    DPT("head pre + norm", st);
    head_gemv(E, xn, B, true);
    DPT("output head (3 cards)", st);
    if (head2) {
        head_gemv(E, xn, B, true);
        DPT("output head again (diagnostic)", st);
    }
    if (E->mk_q) {   // R22 [dsv4-r22-mk8]
        lchk_pre();
        k_mk_init<<<1, 32, 0, st>>>(c.d_dtok, tok, c.d_mkey);
        const int mkg = markov8_grid(c.dev);
        for (int i = 0; i < B; i++)
            k_markov8<<<mkg, 256, 0, st>>>(E->mk_q, E->mk_s, E->mk_emb, i, c.d_dtok, c.d_mkey, c.d_logits + (size_t)i * V,
                                           c.d_embf, V);
        k_mk_last<<<1, 32, 0, st>>>(c.d_dtok, c.d_mkey, B);
        lchk("k_markov8");
    } else
    k_set_int<<<1, 1, 0, st>>>(c.d_dtok, tok);
    for (int i = 0; i < B && !E->mk_q; i++) {
        k_markov<<<cdiv(V, 8), 256, 0, st>>>(E->mk_head, E->mk_emb, c.d_dtok + i, c.d_logits + (size_t)i * V,
                                            c.d_embf + i * 256);
        k_argmax<<<1, 1024, 0, st>>>(c.d_logits + (size_t)i * V, V, c.d_dtok + i + 1);
    }
    DPT("markov + argmax x5", st);
    k_conf<<<B, 256, 0, st>>>(xx, c.d_embf, E->conf_w, c.d_conf);
    DCK(cudaMemcpyAsync(c.h_dout, c.d_dtok + 1, B * 4, cudaMemcpyDeviceToHost, st));
    DCK(cudaMemcpyAsync(c.h_dout + 64, c.d_conf, B * 4, cudaMemcpyDeviceToHost, st));
    DPT("conf + D2H", st);
    if (g_dn >= 0) g_denq += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_dt0).count();
    // R19 [dsv4-r19-gahead]: with the step graph, the graph of the next one-row step (pos) is captured on the enqueue
    // thread while this block runs (its kernels are all queued on the real stream; the decode thread only waits below):
    // a gated-out call or a plain step then launches it without the ~12 ms synchronous capture; an eager pass cancels it
    if (overlap_cb) {
        overlap_cb();
        DCK(cudaSetDevice(c.dev));
    }
    if (E->graph && !E_gahead_off && E->pos + 1 < E->o.maxctx && !E->cap_pending) {
        const Engine::GSlot& G = E->gs[E->pos & 1];
        const bool have = G.ready && G.s == E->pos && G.nfwd == E->nfwd && G.seq == E->seq + 1;
        if (!have) {
            const int sp = E->pos;
            E->cap_cancel.store(false, std::memory_order_release);
            E->enq_job = [E, sp] { cap_step(E, sp, true); };
            E->enq_done.store(0, std::memory_order_relaxed);
            E->cap_pending = true;
            E->cap_spec = true;
            E->enq_go.fetch_add(1, std::memory_order_release);
            E->enq_go.notify_one();
            E->g_ahead++;
        }
    }
    DCK(cudaStreamSynchronize(st));
    dp_close();
    memcpy(E->drafts, c.h_dout, B * 4);
    memcpy(E->dconf, c.h_dout + 64, B * 4);
    if (g_dacc) {
        DaccBlk b{s, {}, {}};
        for (int i = 0; i < B; i++) b.d[i] = E->drafts[i], b.c[i] = E->dconf[i];
        g_dacc_b.push_back(b);
    }
    E->have_draft = true;
}

// keep the first L positions of the sequence after a verify pass: compressor tails / compressed row counts back to
// L (ratio-2 tail row from the saved pass input), tokens (Engram hashes) truncated; window KV and compressed rows
// past L are rewritten by the next pass before anyone reads them
static void rollback(Engine* E, int L) {
    // [dsv4-pf15-cone]: after a coned prefill the upper layers' window K/V is valid only on its last positions
    DCHECK(L >= E->cone_min, "rollback to %d inside a coned prefill (valid from %d): re-prefill needed", L, E->cone_min);
    const int srcs[4] = {2, 8, 14, 20};
    for (int si = 0; si < 4; si++) {
        if (ratio_of(srcs[si]) == 1) {
            E->tc[si] = std::min(E->tc[si], L);
            continue;
        }
        E->tc[si] = std::min(E->tc[si], L / 2);
        int odd = L % 2;
        if (odd && E->tail_n[si] == 1 && E->sv_base[si] + E->sv_m[si] - 1 == L - 1) {
            E->tail_n[si] = 1;   // the tail already holds position L - 1
            continue;
        }
        E->tail_n[si] = odd;
        if (odd) {
            int row = L - 1 - E->sv_base[si];
            DCHECK(row >= 0 && row < E->sv_m[si], "rollback: source %d row %d of %d", srcs[si], row, E->sv_m[si]);
            Card& c = E->cards[E->L[srcs[si]].card];
            DCK(cudaSetDevice(c.dev));
            DCK(cudaMemcpyAsync(c.tail_kv[si], c.sv_kv[si] + (size_t)row * HD, HD * 4, cudaMemcpyDeviceToDevice, c.st));
            DCK(cudaMemcpyAsync(c.tail_sc[si], c.sv_sc[si] + (size_t)row * HD, HD * 4, cudaMemcpyDeviceToDevice, c.st));
        }
    }
    E->toks.resize(L);
    E->pos = L;
    DCK(cudaSetDevice(E->cards.back().dev));
}

