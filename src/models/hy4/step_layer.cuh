static void layer_fwd_rank(Engine* E, int rank, int l, int s, int n) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const bool pr = (rank == 0 && n == 1 && g_prof.on);

    const bool pfp = g_pf_prof.on && rank == 0 && n > MAXR;
    if (pr) g_prof.rec(l, 0, st);
    if (E->eg_on && is_engram(l)) {
        clk::time_point te0{};
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            te0 = clk::now();
        }
        engram_rank(E, rank, l, s, n);
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            g_pf_prof.eg_ms += ms_since(te0);
        }
    }
    if (pr) g_prof.rec(l, 1, st);

    if (n <= MAXR) {
        const bool prev_fused = (l > 0) && !(E->eg_on && is_engram(l));
        const bool fuse_next = (l + 1 < NL) && !(E->eg_on && is_engram(l + 1));
        const float* w_fnorm = is_dense(l) ? W.m_d_norm : W.m_cnorm;
        auto emit_attn_pre = [&] {
            if (!prev_fused) {
                k_ihc_dot_part<<<dim3(IHC_BLK, n), 256, 0, st>>>(c.h, W.hc_fn[0], c.hc_part);
            }
            k_ihc_reduce_finish_pre_rms<<<n, 1024, 0, st>>>(
                c.h, c.hc_part, W.hc_scale[0], W.hc_base[0], W.attn_norm, c.apost, c.x,
                E->q8_h16 ? nullptr : c.x_bf16, E->q8_h16 ? c.x_xh : nullptr);
            if (W.a_wqkv_a.valid()) {
                lin32_pre(c, E->q8_h16, W.a_wqkv_a, QLR + KVW, D, c.x, D, c.x_bf16, c.x_xh,
                          n, c.qkv_a, QLR + KVW, st);
                k_qkv_a_rms<<<dim3(2, n), 256, 0, st>>>(
                    c.qkv_a, QLR + KVW, W.a_qnorm, W.a_kvnorm, c.qr,
                    E->q8_h16 ? nullptr : c.qr_bf16, E->q8_h16 ? c.qr_xh : nullptr, c.ao);
            } else {
                lin32_pre(c, E->q8_h16, W.a_wq_a, QLR, D, c.x, D, c.x_bf16, c.x_xh, n, c.qr, QLR, st);
                rms(st, c.qr, QLR, W.a_qnorm, c.qr, QLR, n, QLR);
                if (E->q8_h16) k_to_xh<<<cdiv((size_t)n * QLR, 256), 256, 0, st>>>(c.qr, QLR, n, QLR, c.qr_xh, QLR);
                else k_to_bf16s<<<cdiv((size_t)n * QLR, 256), 256, 0, st>>>(c.qr, QLR, n, QLR, c.qr_bf16, QLR);
                lin32_pre(c, E->q8_h16, W.a_wkv_a, KVW, D, c.x, D, c.x_bf16, c.x_xh, n, c.ao, KVW, st);
                rms(st, c.ao, KVW, W.a_kvnorm, c.ao, KVW, n, HD);
            }
        };
        auto emit_ffn_post = [&] {
            if (fuse_next) {
                k_ihc_post_norm_dot<<<dim3(IHC_BLK, n), 256, 0, st>>>(
                    c.h, c.ao, w_fnorm, c.fpost, c.L[l + 1].hc_fn[0], c.hc_part);
            } else {
                k_ihc_post_norm<<<dim3(IHC_BLK, n), 256, 0, st>>>(c.h, c.ao, w_fnorm, c.fpost);
            }
        };

        if (E->graphs_on && !g_prof.on) {
            hy4_xray_stamp_rec(E, rank, l, 0, st);
            // [B2] Graph 1: position-independent attention pre-projections (fused iHC -> merged qkv_a + fused norms)
            run_dec_graph(E, rank, c.g_layer_pre[l][n - 1], st, emit_attn_pre);
            // Position-dependent attention core (RoPE, KV store, DSA indexer, attention scores -> o)
            attention_rank(E, rank, l, s, n, true, true);
            hy4_xray_stamp_rec(E, rank, l, 1, st);
            // [B2/W4B] Post-attention + FFN/MoE tail
            const int anh = W.anh;
            const int SQ = MAXR;
            float* q = (float*)c.phase;
            float* o = q + (size_t)SQ * anh * KVW;
            float* v = o + (size_t)SQ * anh * HD;
            auto emit_attn_out_and_ffn_pre = [&] {
                const unsigned nb_wv = cdiv((size_t)anh * VD, 8);
                switch (n) {
                    case 1: k_wv_gemv_bf16<1><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                    case 2: k_wv_gemv_bf16<2><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                    case 3: k_wv_gemv_bf16<3><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                    case 4: k_wv_gemv_bf16<4><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                    case 5: k_wv_gemv_bf16<5><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                    case 6: k_wv_gemv_bf16<6><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                    case 7: k_wv_gemv_bf16<7><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                    default: k_wv_gemv_bf16<8><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                }
                float* g = o;
                lin32_pre(c, E->q8_h16, W.a_wgate, anh * VD, D, c.x, D, c.x_bf16, c.x_xh, n, g, anh * VD, st);
                if (W.a_wo.is_w8()) {
                    k_gate_mul_conv<<<cdiv((size_t)n * anh * VD, 256), 256, 0, st>>>(
                        v, g, n, anh * VD, anh * VD, E->q8_h16 ? nullptr : c.w8_x1, E->q8_h16 ? c.w8_xh1 : nullptr);
                    lin32_pre(c, E->q8_h16, W.a_wo, D, anh * VD, v, anh * VD,
                              E->q8_h16 ? nullptr : c.w8_x1, E->q8_h16 ? c.w8_xh1 : nullptr, n, c.ao, D, st);
                } else {
                    k_gate_mul<<<cdiv((size_t)n * anh * VD, 256), 256, 0, st>>>(v, g, n, anh * VD, anh * VD);
                    lin32(c, W.a_wo, D, anh * VD, v, anh * VD, n, c.ao, D);
                }
                E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
                k_ihc_post_norm_dot<<<dim3(IHC_BLK, n), 256, 0, st>>>(
                    c.h, c.ao, W.a_onorm, c.apost, W.hc_fn[1], c.hc_part);
                k_ihc_reduce_finish_pre_rms<<<n, 1024, 0, st>>>(
                    c.h, c.hc_part, W.hc_scale[1], W.hc_base[1], W.ffn_norm, c.fpost, c.x,
                    E->q8_h16 ? nullptr : c.x_bf16, E->q8_h16 ? c.x_xh : nullptr);
            };
            if (use_cpu_lane_for(E, l, n)) {
                run_dec_graph(E, rank, c.g_layer_mid[l][n - 1], st, [&] {
                    emit_attn_out_and_ffn_pre();
                    moe_decode_stage_a(E, rank, l, n);
                });
                if (rank == 0) DCK(cudaEventRecord(c.ev_xl_ready, st));
                run_dec_graph(E, rank, c.g_layer_hot[l][n - 1], st, [&] {
                    moe_decode_stage_b(E, rank, l, n);
                });
                if (rank == 0) moe_decode_cpu_rank0(E, l, n);
                if (E->ar_early) {
                    E->comm.bar.wait(rank);
                    if (E->step_last_nc > 0) {
                        DCK(cudaMemcpyAsync(c.q8.d_cpu_aol, E->h_cpu_aol, (size_t)n * ELAT * 4, cudaMemcpyHostToDevice, st));
                        run_dec_graph(E, rank, c.g_layer_end[l][n - 1], st, [&] {
                            moe_decode_stage_c(E, rank, l, n);
                            emit_ffn_post();
                        });
                    } else {
                        run_dec_graph(E, rank, c.g_layer_end_zero[l][n - 1], st, [&] {
                            if (n == 1 && g_prof.on) {
                                if (rank == 0) g_prof.rec(l, 4, st);
                                g_prof.rec_moe(rank, l, 1, st);
                            }
                            emit_ffn_post();
                        });
                    }
                } else {
                    run_dec_graph(E, rank, c.g_layer_end[l][n - 1], st, [&] {
                        moe_decode_stage_c(E, rank, l, n);
                        emit_ffn_post();
                    });
                }
                verify_cpu_layer_diag(E, rank, l, n);
            } else {
                run_dec_graph(E, rank, c.g_layer_post[l][n - 1], st, [&] {
                    emit_attn_out_and_ffn_pre();
                    if (is_dense(l)) dense_mlp_rank(E, rank, l, n);
                    else moe_decode_rank(E, rank, l, n);
                    emit_ffn_post();
                });
            }
            hy4_xray_stamp_rec(E, rank, l, 3, st);
            hy4_xray_beh_layer(E, rank, l, c.h, st);
            return;
        }

        // Eager decode path (bit-identical kernel sequence to graph path for tfgr/snapchk & HY4_TP_PROF!)
        hy4_xray_stamp_rec(E, rank, l, 0, st);
        emit_attn_pre();
        attention_rank(E, rank, l, s, n, true, false);
        hy4_xray_stamp_rec(E, rank, l, 1, st);
        k_ihc_post_norm_dot<<<dim3(IHC_BLK, n), 256, 0, st>>>(
            c.h, c.ao, W.a_onorm, c.apost, W.hc_fn[1], c.hc_part);
        if (pr) g_prof.rec(l, 3, st);
        if (n == 1 && g_prof.on) g_prof.rec_moe(rank, l, 0, st);
        k_ihc_reduce_finish_pre_rms<<<n, 1024, 0, st>>>(
            c.h, c.hc_part, W.hc_scale[1], W.hc_base[1], W.ffn_norm, c.fpost, c.x,
            E->q8_h16 ? nullptr : c.x_bf16, E->q8_h16 ? c.x_xh : nullptr);
        if (is_dense(l)) dense_mlp_rank(E, rank, l, n);
        else moe_decode_rank(E, rank, l, n);
        emit_ffn_post();
        hy4_xray_stamp_rec(E, rank, l, 3, st);
        hy4_xray_beh_layer(E, rank, l, c.h, st);
        if (pr) g_prof.rec(l, 5, st);
        return;
    }

    // Prefill path (n > MAXR): fused post-RMSNorm + iHC update + next 8-mix dot + sumsq (zero sgemm/k_sumsq on c.h!)
    const bool sp_pf = g_sub.on && rank == 0;
    const bool pf_prev_fused = (l > 0) && !(E->eg_on && is_engram(l));
    const bool pf_fuse_next = (l + 1 < NL) && !(E->eg_on && is_engram(l + 1));
    clk::time_point ta0{};
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        ta0 = clk::now();
    }
    {
        SubScoped _t_ia(sp_pf, st, &g_sub.pf_ihc_a);
        if (!pf_prev_fused) {
            k_ihc_dot_pf<<<n, 256, 0, st>>>(c.h, W.hc_fn[0], c.mix, c.ss);
        }
        k_ihc_finish_pre_rms_pf<<<n, 1024, 0, st>>>(
            c.h, c.mix, c.ss, W.hc_scale[0], W.hc_base[0], W.attn_norm, c.apost, c.x);
    }
    attention_rank(E, rank, l, s, n);
    {
        SubScoped _t_iap(sp_pf, st, &g_sub.pf_ihc_a);
        k_ihc_post_norm_dot_pf<<<n, 256, 0, st>>>(c.h, c.ao, W.a_onorm, c.apost, W.hc_fn[1], c.mix, c.ss);
    }
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        g_pf_prof.attn_ms += ms_since(ta0);
    }

    clk::time_point tm0{};
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        tm0 = clk::now();
    }
    {
        SubScoped _t_im(sp_pf, st, &g_sub.pf_ihc_m);
        k_ihc_finish_pre_rms_pf<<<n, 1024, 0, st>>>(
            c.h, c.mix, c.ss, W.hc_scale[1], W.hc_base[1], W.ffn_norm, c.fpost, c.x);
    }
    if (is_dense(l)) dense_mlp_rank(E, rank, l, n);
    else moe_prefill_rank(E, rank, l, n);
    {
        SubScoped _t_imp(sp_pf, st, &g_sub.pf_ihc_m);
        const float* w_fnorm = is_dense(l) ? W.m_d_norm : W.m_cnorm;
        if (pf_fuse_next) {
            k_ihc_post_norm_dot_pf<<<n, 256, 0, st>>>(
                c.h, c.ao, w_fnorm, c.fpost, c.L[l + 1].hc_fn[0], c.mix, c.ss);
        } else {
            k_ihc_post_norm_pf<<<n, 256, 0, st>>>(c.h, c.ao, w_fnorm, c.fpost);
        }
    }
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        g_pf_prof.moe_ms += ms_since(tm0);
    }
}

// ---------------------------------------------------------------- vocab-parallel output head

static void head_rows_gemv_local(int m, const bf16* W, int vr, const float* x, float* y, cudaStream_t st) {
    if (m == 1) {
        k_gemv_bf16<1><<<cdiv(vr, 8), 256, 0, st>>>(W, vr, D, x, D, y, vr);
        return;
    }
    switch (m) {
        case 2: k_gemv_bf16s<2, 1><<<cdiv(vr, 8), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 3: k_gemv_bf16s<3, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 4: k_gemv_bf16s<4, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 5: k_gemv_bf16s<5, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 6: k_gemv_bf16s<6, 2><<<cdiv(vr, 16), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 7: k_gemv_bf16s<7, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 8: k_gemv_bf16s<8, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        default: DCHECK(false, "head_rows_gemv_local: bad m=%d", m);
    }
}

// Upload per-rank top-64 sampling pairs to Rank 0's d_spairs_all (supports arbitrary ngpu 1..12;
// folds all ranks into 1 merged top-64 list per row in pinned c0.h_spairs_merged if ngpu > 8 so
// sample.cu's head[8] never overflows and the async H2D source stays live until c0.st syncs).
static int upload_spairs_to_rank0(Engine* E, int m) {
    const int ngpu = E->plan.ngpu;
    RankState& c0 = E->R[0];
    DCK(cudaSetDevice(c0.dev));
    const size_t rb = (size_t)m * SAMP_TOPK * 2 * 4;
    if (ngpu <= 8) {
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaMemcpyAsync((char*)c0.d_spairs_all + (size_t)r * rb, E->R[r].h_spairs, rb,
                                cudaMemcpyHostToDevice, c0.st));
        }
        return ngpu;
    }
    // Fold ngpu > 8 into 1 merged top-64 list per row in pinned host memory (tiny: <= 12 * 8 * 64 pairs)
    float* const merged = c0.h_spairs_merged;
    for (int row = 0; row < m; row++) {
        int hd[HY4_MAX_GPUS] = {};
        for (int k = 0; k < SAMP_TOPK; k++) {
            int best = -1;
            float bv = -FLT_MAX;
            for (int g = 0; g < ngpu; g++) {
                if (hd[g] >= SAMP_TOPK) continue;
                const float v = E->R[g].h_spairs[((size_t)row * SAMP_TOPK + hd[g]) * 2];
                if (best < 0 || v > bv) { best = g; bv = v; }
            }
            float* dst = merged + ((size_t)row * SAMP_TOPK + k) * 2;
            if (best < 0) {
                dst[0] = -FLT_MAX;
                dst[1] = 0.f;
            } else {
                const float* src = E->R[best].h_spairs + ((size_t)row * SAMP_TOPK + hd[best]) * 2;
                memcpy(dst, src, 2 * sizeof(float));
                hd[best]++;
            }
        }
    }
    DCK(cudaMemcpyAsync(c0.d_spairs_all, merged, rb, cudaMemcpyHostToDevice, c0.st));
    return 1;
}

static void head_eval(Engine* E, int row0, int n, int* tok_out, const int* tgt, float* nll_out, float* logits_out,
                      bool allow_sample) {
    const int ngpu = E->plan.ngpu;
    const bool use_samp = allow_sample && tok_out && E->samp_on && !nll_out;

    for (int i0 = 0; i0 < n; i0 += MAXR) {
        const int m = std::min(MAXR, n - i0);
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            cudaStream_t st = c.st;
            const float* hptr = c.h + (size_t)(row0 + i0) * HC * D;

            // HyperCloud head reduction + final RMSNorm + vocab-parallel lm_head shard
            k_sumsq<<<m, 256, 0, st>>>(hptr, HC * D, c.ss);
            sgemm(c.blas, hptr, HC * D, c.hc_head_fn, HC * D, c.mix, HC, m, HC, HC * D);
            k_hc_head_pre<<<cdiv((size_t)m * HC, 256), 256, 0, st>>>(
                c.mix, c.ss, c.hc_head_scale, c.hc_head_base, m, c.hpre);
            k_hc_pre<<<cdiv((size_t)m * D, 256), 256, 0, st>>>(hptr, c.hpre, m, c.head_x);
            rms(st, c.head_x, D, c.fnorm, c.head_x, D, m, D);
            head_rows_gemv_local(m, c.head, c.rp.vr, c.head_x, c.d_logits, st);
            hy4_xray_beh_logits_rank(E, rank, c.d_logits, c.rp.vr, m, st);

            if (logits_out) {
                for (int r = 0; r < m; r++) {
                    DCK(cudaMemcpyAsync(logits_out + (size_t)(i0 + r) * V + c.rp.v0,
                                        c.d_logits + (size_t)r * c.rp.vr,
                                        (size_t)c.rp.vr * 4, cudaMemcpyDeviceToHost, st));
                }
            }
            if (use_samp) {
                samp_topk_local(c.d_logits, c.rp.vr, m, c.rp.v0, c.d_spairs, st);
                DCK(cudaMemcpyAsync(c.h_spairs, c.d_spairs, (size_t)m * SAMP_TOPK * 2 * 4,
                                    cudaMemcpyDeviceToHost, st));
            }
            if ((tok_out && !use_samp) || nll_out) {
                if (nll_out) DCK(cudaMemcpyAsync(c.d_tgt, tgt + i0, (size_t)m * 4, cudaMemcpyHostToDevice, st));
                k_vocab_part<<<m, 1024, 0, st>>>(c.d_logits, c.rp.vr, c.rp.v0, nll_out ? c.d_tgt : nullptr, c.d_vpart);
                DCK(cudaMemcpyAsync(c.h_vpart, c.d_vpart, (size_t)m * sizeof(VocabPart), cudaMemcpyDeviceToHost, st));
            }
            if (rank == 0 && n == 1 && g_prof.on) g_prof.rec_head(st);
            DCK(cudaStreamSynchronize(st));
        });

        // Merge across ranks on host (Rank 0)
        if (use_samp) {
            RankState& c0 = E->R[0];
            const int eff_ng = upload_spairs_to_rank0(E, m);
            samp_merge_rows(E->samp, c0.d_spairs_all, eff_ng, m, c0.d_tok, c0.st);
            DCK(cudaMemcpyAsync(E->h_samp_tok, c0.d_tok, (size_t)m * 4, cudaMemcpyDeviceToHost, c0.st));
            DCK(cudaStreamSynchronize(c0.st));
            for (int r = 0; r < m; r++) tok_out[i0 + r] = E->h_samp_tok[r];
        } else if (tok_out || nll_out) {
            for (int r = 0; r < m; r++) {
                float best_v = -INFINITY;
                int best_id = 0;
                float gmax = -INFINITY;
                float tgt_v = 0.f;
                for (int g = 0; g < ngpu; g++) {
                    const VocabPart& vp = E->R[g].h_vpart[r];
                    if (vp.max_v > best_v || (vp.max_v == best_v && vp.best_id < best_id)) {
                        best_v = vp.max_v;
                        best_id = vp.best_id;
                    }
                    if (vp.max_v > gmax) gmax = vp.max_v;
                    if (vp.has_tgt) tgt_v = vp.tgt_v;
                }
                if (tok_out) tok_out[i0 + r] = best_id;
                if (nll_out) {
                    double se = 0.0;
                    for (int g = 0; g < ngpu; g++) {
                        const VocabPart& vp = E->R[g].h_vpart[r];
                        se += (double)vp.sum_exp * exp((double)vp.max_v - (double)gmax);
                    }
                    nll_out[i0 + r] = (float)(log(se) + (double)gmax - (double)tgt_v);
                }
            }
        }
    }
}

static void run_forward_block(Engine* E, int s, int n, bool async_engram, const int* chunk_rope3 = nullptr) {
    DCHECK((n <= MAXR) ? !E->pf_ws_borrowed : E->pf_ws_borrowed,
           "run_forward_block: workspace slab mismatch (n=%d, pf_ws_borrowed=%d)", n, (int)E->pf_ws_borrowed);
    // Stage token embeddings (and optional 3D M-RoPE positions) on host
    for (int i = 0; i < n; i++) {
        const int tok = E->toks[s + i];
        if (tok >= IMG_TOKEN) {
            DCHECK(E->mm_emb && E->mm_cursor < E->mm_count,
                   "hy4-tp: mm_emb underflow at pos %d (cursor=%d count=%d)", s + i, E->mm_cursor, E->mm_count);
            memcpy(E->h_emb + (size_t)i * D, E->mm_emb + (size_t)E->mm_cursor * D, (size_t)D * 2);
            E->mm_cursor++;
        } else {
            DCHECK(tok >= 0 && tok < V, "token id %d out of [0, %d)", tok, V);
            memcpy(E->h_emb + (size_t)i * D, E->embed + (size_t)tok * D, (size_t)D * 2);
        }
    }
    if (chunk_rope3) memcpy(E->h_rope3, chunk_rope3, (size_t)n * 3 * 4);
    if (async_engram && E->eg_on && n <= EG_SUB) E->eg_async.start(E, s, n);

    // [hy4-v2] Configure double-buffered prefill staging ring (reclaiming borrowed tail slots only for large chunks)
    bool evicted_layer[NL] = {};
    E->pf_use_pfs = (n >= E->pfs_borrow_min_n) && !E->pf_legacy && !E->all_vram && (E->pfs_cap > 0);
    E->pf_use_lookahead = E->pf_use_pfs && (n >= E->pfs_min_n);
    if (E->pf_use_pfs) {
        E->pf_used_pfs_any = true;
        evict_slot_range_host(E, E->base_slots_total, E->pfs_end_slot, evicted_layer);
    }

    if (g_pf_prof.on && n > MAXR) g_pf_prof.begin();
    if (g_sub.on && n > MAXR) {
        g_sub.dc_flush();
        g_sub.pf_begin();
    }
    const clk::time_point tpf_x0 = (HY4_XRAY_UNLIKELY(E->xray.on) && n > MAXR) ? clk::now() : clk::time_point{};
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        if (chunk_rope3) {
            if (n > MAXR && c.d_h_rope3) hy4_sm_h2d(c.d_h_rope3, c.d_rope3, (size_t)n * 3 * 4, c.st);
            else DCK(cudaMemcpyAsync(c.d_rope3, E->h_rope3, (size_t)n * 3 * 4, cudaMemcpyHostToDevice, c.st));
            c.d_rope3_cur = c.d_rope3;
        } else {
            c.d_rope3_cur = nullptr;
        }
        if (n > MAXR && c.d_h_emb) hy4_sm_h2d(c.d_h_emb, c.d_emb, (size_t)n * D * 2, c.st);
        else DCK(cudaMemcpyAsync(c.d_emb, E->h_emb, (size_t)n * D * 2, cudaMemcpyHostToDevice, c.st));
        k_embed<<<cdiv((size_t)n * D, 256), 256, 0, c.st>>>(c.d_emb, n, c.h, c.pre);
        if (E->pf_use_pfs) {
            for (int l = 1; l < NL; l++) {
                if (evicted_layer[l])
                    k_evict_range<<<1, NE, 0, c.st>>>(c.L[l].d_dslot, E->base_slots_total, E->pfs_end_slot);
            }
            DCK(cudaEventRecord(c.pfs_free[0], c.st));
            DCK(cudaEventRecord(c.pfs_free[1], c.st));
            c.pfs_used[0] = 0;
            c.pfs_used[1] = 0;
            if (E->pf_use_lookahead) {
                pfs_copy_layer(E, rank, 1);
                if (NL > 2) pfs_copy_layer(E, rank, 2);
            }
        }
        for (int l = 0; l < NL; l++) layer_fwd_rank(E, rank, l, s, n);
        if (E->pf_use_pfs) {
            DCK(cudaStreamWaitEvent(c.st, c.pfs_rdy[0], 0));
            DCK(cudaStreamWaitEvent(c.st, c.pfs_rdy[1], 0));
        }
    });
    E->pf_use_pfs = false;
    E->pf_use_lookahead = false;
    if (E->cpu_lane_on) E->cpu_lane.abort_prefetch();
#if HY4_XRAY_BUILD
    if (HY4_XRAY_UNLIKELY(E->xray.on && n > MAXR)) {
        DCK(cudaSetDevice(E->R[0].dev));
        DCK(cudaStreamSynchronize(E->R[0].st));
        E->xray.pf_chunks++;
        E->xray.pf_toks += n;
        E->xray.pf_wall_ms += ms_since(tpf_x0);
    }
#endif
    if (g_pf_prof.on && n > MAXR) {
        DCK(cudaSetDevice(E->R[0].dev));
        DCK(cudaStreamSynchronize(E->R[0].st));
        g_pf_prof.finish(s, n);
    }
    if (g_sub.on) {
        if (n > MAXR) g_sub.pf_finish(s, n);
        else g_sub.dc_step_end(s, n);
    }
    if (async_engram && E->eg_on && n <= EG_SUB) E->eg_async.wait_all();
}

