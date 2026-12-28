// ---------------------------------------------------------------- TP-sharded DFly2 & DFly2.1 speculative drafter

static void dfly_save_target_h(Engine* E, int row_idx, int src_row) {
    if (!E->dfly_on) return;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        DCK(cudaMemcpyAsync(c.dfly.target_h, c.head_x + (size_t)row_idx * D, (size_t)D * 4,
                            cudaMemcpyDeviceToDevice, c.st));
    });
    E->dfly_have_h = true;
    E->dfly_src_row = src_row;
    E->dfly_have_draft = false;
}

static void dfly_draft_tp(Engine* E, int anchor_pos, int anchor_tok, int src_row,
                          int max_n_override = -1, float tau_override = -1.f) {
    const int ngpu = E->plan.ngpu;
    const bool v21 = E->dfly_v21;
    const int qw = E->dfly_qw;
    const int max_n = E->dfly_max_n;
    const int n_draft = std::clamp(max_n_override > 0 ? max_n_override : E->o.dspark_n, 1, max_n);
    const float eff_tau = (tau_override >= 0.f) ? tau_override : E->o.dspark_tau;
    DCHECK(anchor_pos >= 1 && anchor_pos + qw <= E->o.maxctx,
           "dfly_draft_tp: anchor_pos %d out of range [1, %d]", anchor_pos, E->o.maxctx - qw);
    DCHECK(src_row >= 0 && src_row < MAXR, "dfly_draft_tp: src_row %d", src_row);

    // Stage [anchor_tok, MASK x (qw - 1)] embeddings on host
    memcpy(E->dfly_h_emb, E->embed + (size_t)anchor_tok * D, (size_t)D * 2);
    for (int r = 1; r < qw; r++)
        memcpy(E->dfly_h_emb + (size_t)r * D, E->dfly_mask_emb.data(), (size_t)D * 2);

    const bool early_tau = (eff_tau > 0.f || E->df_opt) && (E->R[0].dfly.conf_w != nullptr);
    const bool use_df_opt = E->df_opt && (E->R[0].dfly.conf_w != nullptr);
    float cp = 1.f;
    float exp_tok = 1.f;
    const float t_fixed = std::max(5.f, E->df_t_base_ms + E->df_t_5l_ms);
    const float t_row = std::max(1.5f, E->df_t_row_ms);
    float best_tps = 1.f / t_fixed;
    int drafted = 0;
    E->dfly_stop = false;
    auto t5l_0 = clk::now();
    double t5l_ms = 0.0;

    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        RankDFly& D2 = c.dfly;
        cudaStream_t st = c.st;

        // 1. Upload [anchor, MASK x (qw - 1)] -> D2.h [qw][D] fp32
        DCK(cudaMemcpyAsync(D2.d_emb, E->dfly_h_emb, (size_t)qw * D * 2, cudaMemcpyHostToDevice, st));
        k_bf16_f32<<<cdiv((size_t)qw * D, 256), 256, 0, st>>>(D2.d_emb, (size_t)qw * D, D2.h);

        // 2. MTP fusion: slot0 (DFly2) or fuse012 (DFly2.1)
        rms(st, D2.h, D, D2.f_enorm, D2.comb, D, 1, D);
        rms(st, D2.target_h, D, D2.f_hnorm, D2.comb + D, D, 1, D);
        lin32_pre(c, E->q8_h16, D2.f_eh, D, 2 * D, D2.comb, 2 * D, nullptr, nullptr, 1, D2.ao, D, st);
        k_dfly_fuse_012<<<cdiv((size_t)D, 256), 256, 0, st>>>(D2.h, D2.f_gate, D2.f_gate1, D2.f_gate2, D2.ao, D);

        // 3. 5 TP-sharded dense MLA + SwiGLU layers reusing target KV from {25, 29, 33, 37, 41}
        const int anh = c.rp.dsa_nh;
        const int df_inter = c.rp.dfly_inter;
        const unsigned nhg = cdiv((size_t)anh, AT_HG);
        float* q = (float*)c.phase;
        float* o = q + (size_t)qw * anh * KVW;
        float* v = o + (size_t)qw * anh * HD;
        const bool host_kv = E->kv_in_ram;

        for (int i = 0; i < DFLY_NL; i++) {
            const RankDFlyLayer& DL = D2.L[i];
            const RankLayer& TW = c.L[DFLY_TARGETS[i]];
            const uint8_t* const kvw_h = TW.d_kvw_host;
            bf16* const kvw_i = host_kv ? reinterpret_cast<bf16*>(TW.d_kvw_host) : TW.kvw;
            const int* const tsel_i = TW.x_ver_sel;

            // Pre-norm MLA projections (merged qkv_a + fused norms + q8_h16/w4h) — CUDA-graphed
            float* kv = D2.ao;  // [qw][KVW] fits inside [qw][D]
            run_dec_graph(E, rank, c.g_dfly_pre[i], st, [&] {
                k_rms_conv<<<qw, 1024, 0, st>>>(
                    D2.h, D, DL.attn_norm, D2.x, D,
                    E->q8_h16 ? nullptr : D2.x_bf16, E->q8_h16 ? D2.x_xh : nullptr);
                if (DL.a_wqkv_a.valid()) {
                    lin32_pre(c, E->q8_h16, DL.a_wqkv_a, QLR + KVW, D, D2.x, D,
                              E->q8_h16 ? nullptr : D2.x_bf16, E->q8_h16 ? D2.x_xh : nullptr,
                              qw, D2.qkv_a, QLR + KVW, st);
                    k_qkv_a_rms<<<dim3(2, qw), 256, 0, st>>>(
                        D2.qkv_a, QLR + KVW, DL.a_qnorm, DL.a_kvnorm, D2.qr,
                        E->q8_h16 ? nullptr : D2.qr_bf16, E->q8_h16 ? D2.qr_xh : nullptr, kv);
                } else {
                    lin32_pre(c, E->q8_h16, DL.a_wq_a, QLR, D, D2.x, D,
                              E->q8_h16 ? nullptr : D2.x_bf16, E->q8_h16 ? D2.x_xh : nullptr, qw, D2.qr, QLR, st);
                    rms(st, D2.qr, QLR, DL.a_qnorm, D2.qr, QLR, qw, QLR);
                    if (E->q8_h16) k_to_xh<<<cdiv((size_t)qw * QLR, 256), 256, 0, st>>>(D2.qr, QLR, qw, QLR, D2.qr_xh, QLR);
                    else k_to_bf16s<<<cdiv((size_t)qw * QLR, 256), 256, 0, st>>>(D2.qr, QLR, qw, QLR, D2.qr_bf16, QLR);
                    lin32_pre(c, E->q8_h16, DL.a_wkv_a, KVW, D, D2.x, D,
                              E->q8_h16 ? nullptr : D2.x_bf16, E->q8_h16 ? D2.x_xh : nullptr, qw, kv, KVW, st);
                    rms(st, kv, KVW, DL.a_kvnorm, kv, KVW, qw, HD);
                }
                lin32_pre(c, E->q8_h16, DL.a_wq_abs, anh * KVW, QLR, D2.qr, QLR,
                          E->q8_h16 ? nullptr : D2.qr_bf16, E->q8_h16 ? D2.qr_xh : nullptr, qw, q, anh * KVW, st);
            });
            rope(st, kv, KVW, qw, 1, KVW, c.rope_inv[1], anchor_pos + E->rope_delta, 1, 0);
            rope(st, q, anh * KVW, qw, anh, KVW, c.rope_inv[1], anchor_pos + E->rope_delta, 1, 0);

            static const bool g_tc_dec = !(getenv("HY4_TC_DEC") && atoi(getenv("HY4_TC_DEC")) == 0);
            int nsplit = 1;
            if (anchor_pos + qw <= ITOPK) {
                bf16* kv_use = kvw_i;
                if (host_kv) {
                    if (E->kv_q8) {
                        k_kv_copy_q8_to_bf16<<<std::min(anchor_pos, 512), 96, 0, st>>>(kvw_h, c.kv_stage, anchor_pos);
                    } else {
                        const size_t n_u4 = (size_t)anchor_pos * (KVW / 8);
                        k_kv_copy_bf16<<<(unsigned)std::min<size_t>(256, cdiv(n_u4, 256)), 256, 0, st>>>(
                            kvw_i, c.kv_stage, n_u4);
                    }
                    k_kv_store<<<cdiv((size_t)qw * KVW, 256), 256, 0, st>>>(
                        kv, KVW, qw, KVW, c.kv_stage, KVW, anchor_pos, -1);
                    kv_use = c.kv_stage;
                } else {
                    k_kv_store<<<cdiv((size_t)qw * KVW, 256), 256, 0, st>>>(
                        kv, KVW, qw, KVW, kvw_i, KVW, anchor_pos, -1);
                }
                const int nk = anchor_pos + qw;
                if (g_tc_dec && E->o.attn_tc && anh <= 8) {
                    const int n_mt = (int)cdiv((size_t)qw, 4);
                    const int nt_k = (nk + HY4_TC_TK - 1) / HY4_TC_TK;
                    nsplit = std::clamp(std::min(nt_k, std::max(1, 82 / std::max(1, n_mt))), 1, 32);
                    k_attn_tc_dec<8, false, false><<<dim3(n_mt, 1, nsplit), 256, HY4_TC_SMEM, st>>>(
                        q, qw, anchor_pos, kv_use, nullptr, 0, ITOPK, DL.a_sink, o, nsplit, c.part, ITOPK, -1, anh);
                } else {
                    nsplit = std::max(1, std::min(32, (nk + AT_KT - 1) / AT_KT));
                    const auto kern = ((long long)nsplit * AT_KT >= nk) ? k_attn_s : k_attn;
                    kern<<<dim3(qw, nhg, nsplit), 256, AT_SMEM, st>>>(
                        q, anchor_pos, kv_use, nullptr, nullptr, 0, ITOPK, DL.a_sink, o,
                        nsplit, c.part, 0, -1, ITOPK, 0, -1, nullptr, nullptr, nullptr, anh);
                }
            } else {
                const int use_tsel = anchor_pos > ITOPK ? 1 : 0;
                bf16* kv_use = kvw_i;
                if (host_kv) {
                    if (E->kv_q8)
                        k_kv_gather_dfly_q8<<<ITOPK, 96, 0, st>>>(
                            kvw_h, tsel_i + (size_t)src_row * ITOPK, anchor_pos, use_tsel, c.kv_stage);
                    else
                        k_kv_gather_dfly<<<ITOPK, 96, 0, st>>>(
                            kvw_i, tsel_i + (size_t)src_row * ITOPK, anchor_pos, use_tsel, c.kv_stage);
                    k_kv_store<<<cdiv((size_t)qw * KVW, 256), 256, 0, st>>>(
                        kv, KVW, qw, KVW, c.kv_stage, KVW, ITOPK, -1);
                    k_dfly_build_sel_staged<<<qw, 256, 0, st>>>(
                        tsel_i + (size_t)src_row * ITOPK, anchor_pos, use_tsel, D2.d_sel);
                    kv_use = c.kv_stage;
                } else {
                    k_kv_store<<<cdiv((size_t)qw * KVW, 256), 256, 0, st>>>(
                        kv, KVW, qw, KVW, kvw_i, KVW, anchor_pos, -1);
                    k_dfly_build_sel<<<qw, 256, 0, st>>>(
                        tsel_i + (size_t)src_row * ITOPK, anchor_pos, use_tsel, D2.d_sel);
                }
                const int nk = DFLY_LDSL;
                if (g_tc_dec && E->o.attn_tc && anh <= 8) {
                    const int n_mt = (int)cdiv((size_t)qw, 4);
                    const int nt_k = (nk + HY4_TC_TK - 1) / HY4_TC_TK;
                    nsplit = std::clamp(std::min(nt_k, std::max(1, 82 / std::max(1, n_mt))), 1, 32);
                    k_attn_tc_dec<8, true, false><<<dim3(n_mt, 1, nsplit), 256, HY4_TC_SMEM, st>>>(
                        q, qw, anchor_pos, kv_use, D2.d_sel, DFLY_LDSL, DFLY_LDSL, DL.a_sink, o,
                        nsplit, c.part, 0, -1, anh);
                } else {
                    nsplit = std::max(1, std::min(32, (nk + AT_KT - 1) / AT_KT));
                    const auto kern = ((long long)nsplit * AT_KT >= nk) ? k_attn_s : k_attn;
                    kern<<<dim3(qw, nhg, nsplit), 256, AT_SMEM, st>>>(
                        q, anchor_pos, kv_use, kv_use, D2.d_sel, DFLY_LDSL, DFLY_LDSL, DL.a_sink, o,
                        nsplit, c.part, 0, -1, 0, 0, -1, nullptr, nullptr, nullptr, anh);
                }
            }
            if (nsplit > 1)
                k_attn_comb<<<dim3(qw, anh), 256, 0, st>>>(
                    c.part, nsplit, DL.a_sink, o, 0, 0, nullptr, nullptr, nullptr, anh);

            // Fused V projection + gate + local o_proj -> AllReduce + post_proj_norm + fused GLU MLP (+ final_norm on last)
            run_dec_graph(E, rank, c.g_dfly_post[i], st, [&] {
                if (qw == 7) k_wv_gemv_bf16<7><<<cdiv((size_t)anh * VD, 8), 256, 0, st>>>(DL.a_wv, anh, o, v);
                else         k_wv_gemv_bf16<6><<<cdiv((size_t)anh * VD, 8), 256, 0, st>>>(DL.a_wv, anh, o, v);
                float* g = o;
                lin32_pre(c, E->q8_h16, DL.a_wgate, anh * VD, D, D2.x, D,
                          E->q8_h16 ? nullptr : D2.x_bf16, E->q8_h16 ? D2.x_xh : nullptr, qw, g, anh * VD, st);
                if (DL.a_wo.is_w8()) {
                    k_gate_mul_conv<<<cdiv((size_t)qw * anh * VD, 256), 256, 0, st>>>(
                        v, g, qw, anh * VD, anh * VD,
                        E->q8_h16 ? nullptr : c.w8_x1, E->q8_h16 ? c.w8_xh1 : nullptr);
                    lin32_pre(c, E->q8_h16, DL.a_wo, D, anh * VD, v, anh * VD,
                              E->q8_h16 ? nullptr : c.w8_x1, E->q8_h16 ? c.w8_xh1 : nullptr, qw, D2.ao, D, st);
                } else {
                    k_gate_mul<<<cdiv((size_t)qw * anh * VD, 256), 256, 0, st>>>(v, g, qw, anh * VD, anh * VD);
                    lin32(c, DL.a_wo, D, anh * VD, v, anh * VD, qw, D2.ao, D);
                }
                E->comm.allreduce_f32(rank, D2.ao, D2.ao, qw * D, st);
                rms(st, D2.ao, D, DL.a_onorm, D2.ao, D, qw, D);
                k_add<<<cdiv((size_t)qw * D, 256), 256, 0, st>>>(D2.h, D2.ao, (size_t)qw * D);

                k_rms_conv<<<qw, 1024, 0, st>>>(
                    D2.h, D, DL.ffn_norm, D2.x, D,
                    E->q8_h16 ? nullptr : D2.x_bf16, E->q8_h16 ? D2.x_xh : nullptr);
                if (DL.m_d_gu.valid() && DL.m_d_down.is_w8()) {
                    bf16* gu_bf = reinterpret_cast<bf16*>(D2.mlp_gu);
                    const size_t xh_off = (((size_t)qw * df_inter * 2) + 255) & ~(size_t)255;
                    __half* gu_xh = E->q8_h16 ? reinterpret_cast<__half*>(reinterpret_cast<char*>(D2.mlp_gu) + xh_off) : nullptr;
                    lin32_pre(c, E->q8_h16, DL.m_d_gu, 2 * df_inter, D, D2.x, D,
                              E->q8_h16 ? nullptr : D2.x_bf16, E->q8_h16 ? D2.x_xh : nullptr, qw,
                              reinterpret_cast<float*>(gu_bf), df_inter, st, gu_xh, df_inter);
                    lin32_pre(c, E->q8_h16, DL.m_d_down, D, df_inter, nullptr, df_inter,
                              E->q8_h16 ? nullptr : gu_bf, gu_xh, qw, D2.ao, D, st);
                } else {
                    lin32_pre(c, E->q8_h16, DL.m_d_gate, df_inter, D, D2.x, D,
                              E->q8_h16 ? nullptr : D2.x_bf16, E->q8_h16 ? D2.x_xh : nullptr, qw, D2.mlp_gu, 2 * df_inter, st);
                    lin32_pre(c, E->q8_h16, DL.m_d_up, df_inter, D, D2.x, D,
                              E->q8_h16 ? nullptr : D2.x_bf16, E->q8_h16 ? D2.x_xh : nullptr, qw, D2.mlp_gu + df_inter, 2 * df_inter, st);
                    k_glu_rows<<<cdiv((size_t)qw * df_inter, 256), 256, 0, st>>>(
                        D2.mlp_gu, c.ones, qw, D2.mlp_act, NO_CLAMP, df_inter);
                    lin32_pre(c, E->q8_h16, DL.m_d_down, D, df_inter, D2.mlp_act, df_inter, nullptr, nullptr, qw, D2.ao, D, st);
                }
                E->comm.allreduce_f32(rank, D2.ao, D2.ao, qw * D, st);
                k_add<<<cdiv((size_t)qw * D, 256), 256, 0, st>>>(D2.h, D2.ao, (size_t)qw * D);
                if (i == DFLY_NL - 1) rms(st, D2.h, D, D2.final_norm, D2.h, D, qw, D);
            });
        }

        // 5. Sequential correction + fused 1-sync vocab-parallel readout & early stopping:
        //    - DFly2.1: ONE batched lm_head over D2.h[0..n_draft-1] -> c.d_logits[0..n_draft-1], then per-step
        //               rank-128 logit_correction (slot_scale[step]) + 7.7 MB/GPU out_proj add + conf_lc + argmax.
        //    - DFly2:   per-step hidden_correction on D2.h[step + 1] + per-step lm_head + conf + argmax.
        const int hc_inter = c.rp.dfly_hc_inter;
        if (v21) {
            head_rows_gemv_local(n_draft, c.head, c.rp.vr, D2.h, c.d_logits, st);
        }
        for (int step = 0; step < n_draft; step++) {
            if (v21) {
                run_dec_graph(E, rank, c.g_dfly_hc[step], st, [&] {
                    k_bf16_f32<<<cdiv((size_t)D, 256), 256, 0, st>>>(D2.d_emb, (size_t)D, D2.ao);
                    rms(st, D2.h + (size_t)step * D, D, D2.hc_hnorm, D2.comb, D, 1, D);
                    rms(st, D2.ao, D, D2.hc_enorm, D2.comb + D, D, 1, D);
                    if (D2.hc_gu_w.valid() && D2.hc_down.is_w8()) {
                        bf16* hc_bf = reinterpret_cast<bf16*>(D2.hc_gu);
                        const size_t xh_off = (((size_t)hc_inter * 2) + 255) & ~(size_t)255;
                        __half* hc_xh = E->q8_h16 ? reinterpret_cast<__half*>(reinterpret_cast<char*>(D2.hc_gu) + xh_off) : nullptr;
                        lin32_pre(c, E->q8_h16, D2.hc_gu_w, 2 * hc_inter, 2 * D, D2.comb, 2 * D, nullptr, nullptr, 1,
                                  reinterpret_cast<float*>(hc_bf), hc_inter, st, hc_xh, hc_inter);
                        lin32_pre(c, E->q8_h16, D2.hc_down, DFLY_LC_RANK, hc_inter, nullptr, hc_inter,
                                  E->q8_h16 ? nullptr : hc_bf, hc_xh, 1, D2.lc_low, DFLY_LC_RANK, st);
                    } else {
                        lin32_pre(c, E->q8_h16, D2.hc_gate, hc_inter, 2 * D, D2.comb, 2 * D, nullptr, nullptr, 1, D2.hc_gu, 2 * hc_inter, st);
                        lin32_pre(c, E->q8_h16, D2.hc_up, hc_inter, 2 * D, D2.comb, 2 * D, nullptr, nullptr, 1, D2.hc_gu + hc_inter, 2 * hc_inter, st);
                        k_glu_rows<<<cdiv((size_t)hc_inter, 256), 256, 0, st>>>(
                            D2.hc_gu, c.ones, 1, D2.hc_act, NO_CLAMP, hc_inter);
                        lin32_pre(c, E->q8_h16, D2.hc_down, DFLY_LC_RANK, hc_inter, D2.hc_act, hc_inter, nullptr, nullptr, 1, D2.lc_low, DFLY_LC_RANK, st);
                    }
                    E->comm.allreduce_f32(rank, D2.lc_low, D2.lc_low, DFLY_LC_RANK, st);
                    if (D2.lc_slot_scale) k_dfly_lc_scale<<<1, 128, 0, st>>>(D2.lc_low, D2.lc_slot_scale, step);
                    if (rank == 0 && D2.conf_w)
                        k_dfly_conf_lc<<<1, 256, 0, st>>>(D2.conf_w, D2.conf_b, D2.h + (size_t)step * D,
                                                          D2.lc_low, D2.d_conf + step);
                    const float* row_logits = c.d_logits + (size_t)step * c.rp.vr;
                    k_dfly_lc_out_part<<<DFLY_VPART_BLKS, 256, 0, st>>>(
                        D2.lc_out, c.rp.vr, c.rp.v0, D2.lc_low, row_logits, D2.d_vpart_tmp);
                    k_vpart_merge<<<1, DFLY_VPART_BLKS, 0, st>>>(D2.d_vpart_tmp, DFLY_VPART_BLKS, c.d_vpart);
                });
            } else {
                run_dec_graph(E, rank, c.g_dfly_hc[step], st, [&] {
                    k_bf16_f32<<<cdiv((size_t)D, 256), 256, 0, st>>>(D2.d_emb, (size_t)D, D2.ao);
                    rms(st, D2.h + (size_t)(step + 1) * D, D, D2.hc_hnorm, D2.comb, D, 1, D);
                    rms(st, D2.ao, D, D2.hc_enorm, D2.comb + D, D, 1, D);
                    if (D2.hc_gu_w.valid() && D2.hc_down.is_w8()) {
                        bf16* hc_bf = reinterpret_cast<bf16*>(D2.hc_gu);
                        const size_t xh_off = (((size_t)hc_inter * 2) + 255) & ~(size_t)255;
                        __half* hc_xh = E->q8_h16 ? reinterpret_cast<__half*>(reinterpret_cast<char*>(D2.hc_gu) + xh_off) : nullptr;
                        lin32_pre(c, E->q8_h16, D2.hc_gu_w, 2 * hc_inter, 2 * D, D2.comb, 2 * D, nullptr, nullptr, 1,
                                  reinterpret_cast<float*>(hc_bf), hc_inter, st, hc_xh, hc_inter);
                        lin32_pre(c, E->q8_h16, D2.hc_down, D, hc_inter, nullptr, hc_inter,
                                  E->q8_h16 ? nullptr : hc_bf, hc_xh, 1, D2.corr, D, st);
                    } else {
                        lin32_pre(c, E->q8_h16, D2.hc_gate, hc_inter, 2 * D, D2.comb, 2 * D, nullptr, nullptr, 1, D2.hc_gu, 2 * hc_inter, st);
                        lin32_pre(c, E->q8_h16, D2.hc_up, hc_inter, 2 * D, D2.comb, 2 * D, nullptr, nullptr, 1, D2.hc_gu + hc_inter, 2 * hc_inter, st);
                        k_glu_rows<<<cdiv((size_t)hc_inter, 256), 256, 0, st>>>(
                            D2.hc_gu, c.ones, 1, D2.hc_act, NO_CLAMP, hc_inter);
                        lin32_pre(c, E->q8_h16, D2.hc_down, D, hc_inter, D2.hc_act, hc_inter, nullptr, nullptr, 1, D2.corr, D, st);
                    }
                    E->comm.allreduce_f32(rank, D2.corr, D2.corr, D, st);
                    k_add<<<cdiv((size_t)D, 256), 256, 0, st>>>(D2.corr, D2.h + (size_t)(step + 1) * D, (size_t)D);
                    if (rank == 0 && D2.conf_w)
                        k_dfly_conf<<<1, 256, 0, st>>>(D2.conf_w, D2.conf_b, D2.corr, D2.d_conf + step);
                });
                head_rows_gemv_local(1, c.head, c.rp.vr, D2.corr, c.d_logits, st);
                k_vocab_part<<<1, 1024, 0, st>>>(c.d_logits, c.rp.vr, c.rp.v0, nullptr, c.d_vpart);
            }

            // Fused 1-sync: D2H argmax + conf together
            DCK(cudaMemcpyAsync(c.h_vpart, c.d_vpart, sizeof(VocabPart), cudaMemcpyDeviceToHost, st));
            if (rank == 0 && D2.conf_w) {
                DCK(cudaMemcpyAsync(D2.h_conf + step, D2.d_conf + step, 4, cudaMemcpyDeviceToHost, st));
            }
            DCK(cudaStreamSynchronize(st));
            if (step == 0 && rank == 0) t5l_ms = ms_since(t5l_0);
            E->comm.bar.wait(rank);
            if (rank == 0) {
                if (D2.conf_w) {
                    E->dconf[step] = D2.h_conf[step];
                    const float p = 1.f / (1.f + expf(-D2.h_conf[step]));
                    cp *= p;
                    if (use_df_opt) {
                        const float cand_exp = exp_tok + cp;
                        const float cand_tps = cand_exp / (t_fixed + (float)(step + 1) * t_row);
                        if (cand_tps <= best_tps) {
                            E->dfly_stop = true;
                        } else {
                            exp_tok = cand_exp;
                            best_tps = cand_tps;
                        }
                    } else if (early_tau && cp < eff_tau) {
                        E->dfly_stop = true;
                    }
                } else {
                    E->dconf[step] = 10.f;
                }
                if (!E->dfly_stop) {
                    float best_v = -INFINITY;
                    int best_id = 0;
                    for (int g = 0; g < ngpu; g++) {
                        const VocabPart& vp = E->R[g].h_vpart[0];
                        if (vp.max_v > best_v || (vp.max_v == best_v && vp.best_id < best_id)) {
                            best_v = vp.max_v;
                            best_id = vp.best_id;
                        }
                    }
                    E->drafts[step] = best_id;
                    drafted = step + 1;
                    if (step + 1 < n_draft) memcpy(E->dfly_h_emb, E->embed + (size_t)best_id * D, (size_t)D * 2);
                }
            }
            E->comm.bar.wait(rank);
            if (E->dfly_stop) break;
            if (step + 1 < n_draft) {
                DCK(cudaMemcpyAsync(D2.d_emb, E->dfly_h_emb, (size_t)D * 2, cudaMemcpyHostToDevice, st));
            }
        }
    });
    if (t5l_ms > 0.5 && t5l_ms < 40.0) {
        E->df_t_5l_ms = 0.90f * E->df_t_5l_ms + 0.10f * (float)t5l_ms;
    }

    if (early_tau) {
        for (int step = drafted; step < n_draft; step++) E->dconf[step] = -100.f;
    }
    E->dfly_draft_nd = drafted;
    E->dfly_have_draft = true;
    E->dfly_draft_pos = anchor_pos;
    E->dfly_draft_anchor = anchor_tok;
}

