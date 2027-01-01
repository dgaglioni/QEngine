
static int decode_impl(Engine* E, int t, StepTimes* tm, float* logits_out, bool allow_sample) {
    ensure_dec_thread_pinned(E);
    static const bool prof_env = getenv("HY4_TP_PROF") && atoi(getenv("HY4_TP_PROF")) != 0;
    if (prof_env) {
        g_prof.on = true;
        g_prof.ensure(E->plan);
    }
    auto t0 = clk::now();
    DCHECK(E->pos + 1 <= E->o.maxctx, "decode: pos %d exceeds maxctx %d", E->pos, E->o.maxctx);
    dyn_apply_all(E, false);

    const int s = E->pos;
    E->toks.push_back(t);
    E->pos++;
    E->lk_pre_ready = false;

    E->step_wait_route_ms = 0.0;
    E->step_cpu_ms = 0.0;
    E->step_lane_bytes = 0;
    E->step_nucold = 0;
#if HY4_XRAY_BUILD
    if (HY4_XRAY_UNLIKELY(E->xray.on)) E->xray.begin_step_layers();
#endif
    ensure_x_ik_capacity(E, E->pos);
    run_forward_block(E, s, 1, true);
    auto th0 = clk::now();
    int next_tok = 0;
    head_eval(E, 0, 1, &next_tok, nullptr, nullptr, logits_out, allow_sample);
    const double head_wall_ms = ms_since(th0);
    dfly_save_target_h(E, 0, 0);
    maybe_capture_cp_decode(E, s, E->pos);

    auto td0 = clk::now();
    record_decode_routes(E, 1);
    StepTimes local_tm;
    StepTimes* tm_use = tm ? tm : (HY4_XRAY_UNLIKELY(E->xray.on) ? &local_tm : nullptr);
    if (E->o.dyn && !E->all_vram) dyn_update_decode(E, 1, tm_use);
    const double dyn_ms = ms_since(td0);
    double head_ms = 0.0;
    if (g_prof.on) g_prof.finish(dyn_ms, &head_ms);
    const double wall_ms = ms_since(t0);
#if HY4_XRAY_BUILD
    if (HY4_XRAY_UNLIKELY(E->xray.on || E->xray.futrec_fp != nullptr)) {
        if (E->xray.futrec_fp) {
            const int sid = (int)E->xray.total_passes;
            for (int l = 1; l < NL; l++) {
                const int* hds = (E->total_pool_slots > 0) ? E->dyn[l].h_dslot.data() : nullptr;
                E->xray.record_futrec(sid, l, 1, 1, E->h_dec_rids[l], hds);
            }
        }
        if (E->xray.on) {
            float beh6[Hy4XrayState::BEH_LOGIT_FLOATS] = {};
            if (E->xray.beh_on) hy4_xray_beh_logits_merge(E, 1, beh6);
            E->xray.record_step(1, 1, E->pos, wall_ms, 0.0, E->step_wait_route_ms, E->step_cpu_ms,
                                head_wall_ms, dyn_ms, tm_use ? tm_use->ncold : 0, tm_use ? tm_use->nhot : 0,
                                E->step_lane_bytes, false, false, E->xray.beh_on ? beh6 : nullptr);
            if (E->xray.dump_every > 0 && (E->xray.total_passes % E->xray.dump_every) == 0)
                E->xray.dump_to_file(nullptr);
        }
    }
#endif

    if (tm) {
        tm->total += wall_ms;
        tm->wait_route += E->step_wait_route_ms;
        tm->cpu += E->step_cpu_ms;
        tm->lane_bytes += (double)E->step_lane_bytes;
        tm->host_bytes += (double)E->step_lane_bytes;
        tm->nucold += E->step_nucold;
        tm->head += (head_ms > 0.0 ? head_ms : head_wall_ms);
        tm->rows += 1;
        tm->plain += 1;
    }
    return next_tok;
}

int decode(Engine* E, int t, StepTimes* tm) { return decode_impl(E, t, tm, nullptr, true); }
int decode_logits(Engine* E, int t, float* out) { return decode_impl(E, t, nullptr, out, false); }
int decode_logits_plain(Engine* E, int t, float* out) {
    E->dfly_have_draft = false;
    return decode_impl(E, t, nullptr, out, false);
}

// Wave 4C: Prompt Lookup n-gram suffix matcher (longest recent match >= lk_min in last 256K tokens).
static int lookup_find(const Engine* E, int t, int* out, int maxd) {
    const int Lmin = E->lk_min;
    if (Lmin <= 0 || maxd <= 0) return 0;
    const std::vector<int>& h = E->toks;
    const int H = (int)h.size();
    if (H < Lmin + 1) return 0;
    const int t_prev = h[H - 1];
    const int jlo = std::max(Lmin - 1, H - 1 - 262144);
    int bj = -1, bl = 0;
    for (int j = H - 2; j >= jlo; j--) {
        if (h[j] != t) continue;
        if (Lmin >= 2 && h[j - 1] != t_prev) continue;
        int L = (Lmin >= 2) ? 2 : 1;
        while (L < 32 && j - L >= 0 && h[j - L] == h[H - L]) L++;
        if (L > bl) {
            bl = L;
            bj = j;
            if (L >= 32) break;
        }
    }
    if (bl < Lmin) return 0;
    const int nd = std::min(maxd, std::max(2, bl));
    int k = 0;
    for (int i = bj + 1; i < H && k < nd; i++) {
        if (h[i] < 0 || h[i] >= V) break;
        out[k++] = h[i];
        if (h[i] == EOS) break;
    }
    return k;
}

static int decode_spec_tp(Engine* E, int t, std::vector<int>& out, StepTimes* tm, int cap) {
    ensure_dec_thread_pinned(E);
    DCHECK(t >= 0 && t < V, "decode_spec: token id %d", t);
    if (cap == 1 || E->pos + 2 > E->o.maxctx) {
        out.push_back(decode_impl(E, t, tm, nullptr, true));
        if (tm) tm->npass += 1;
        return 1;
    }

    int max_lk = std::min(MAXR - 1, E->o.maxctx - E->pos - 1);
    if (cap > 0) max_lk = std::min(max_lk, cap - 1);

    int lk[MAXR] = {};
    int nlk = 0;
    bool lk_from_pre = false;
    if (E->lk_min > 0 && max_lk > 0) {
        if (E->lk_pre_ready && E->lk_pre_pos == E->pos && E->lk_pre_anchor == t) {
            nlk = std::min(E->lk_pre_nd, max_lk);
            for (int j = 0; j < nlk; j++) lk[j] = E->lk_pre_drafts[j];
            lk_from_pre = true;
        } else if (E->lk_hold > 0) {
            E->lk_hold--;
        } else {
            nlk = lookup_find(E, t, lk, max_lk);
        }
    }
    E->lk_pre_ready = false;

    bool dfly_can = E->dfly_on && E->dfly_have_h && E->pos >= 1 && E->pos + E->dfly_qw <= E->o.maxctx;
    if (dfly_can && E->dfly_adapt && E->dfly_skip_cd > 0) {
        E->dfly_skip_cd--;
        // Lift EMA above the 1.45 cooldown floor once cooldown ends so the recovery probe gets a fair shot
        // (stays < 1.95 so the probe still uses conservative n<=2 / tau+0.20).
        if (E->dfly_skip_cd == 0 && E->dfly_acc_ema < 1.55f) E->dfly_acc_ema = 1.55f;
        dfly_can = false;
    }
    const bool dfly_ready = dfly_can && E->dfly_have_draft && E->dfly_draft_pos == E->pos && E->dfly_draft_anchor == t;
    const bool lk_direct = (nlk > 0) && (!dfly_can || (!dfly_ready && (lk_from_pre || nlk >= 3)));

    const int eff_dspark_n = (E->dfly_adapt && E->dfly_acc_ema < 1.95f) ? std::min(E->o.dspark_n, 2) : E->o.dspark_n;
    const float eff_dspark_tau =
        (E->dfly_adapt && E->dfly_acc_ema < 1.95f && E->o.dspark_tau > 0.f)
            ? std::min(0.85f, E->o.dspark_tau + 0.20f)
            : E->o.dspark_tau;

    auto t0 = clk::now();
    double draft_ms = 0.0;
    bool use_lk = false;
    int nd = 0;
    const int* dd = E->drafts;

    if (lk_direct) {
        use_lk = true;
        dd = lk;
        nd = nlk;
    } else if (dfly_can) {
        if (!dfly_ready) {
            auto td0 = clk::now();
            dfly_draft_tp(E, E->pos, t, E->dfly_src_row, eff_dspark_n, eff_dspark_tau);
            draft_ms += ms_since(td0);
        }
        int nd_dfly = std::clamp(eff_dspark_n, 1, E->dfly_max_n);
        nd_dfly = std::min(nd_dfly, E->dfly_draft_nd);
        if (E->dfopt.enabled && E->R[0].dfly.conf_w != nullptr) {
            nd_dfly = E->dfopt.pick_k(E->dconf, nd_dfly, (double)E->df_t_5l_ms);
        } else if (!E->df_opt && eff_dspark_tau > 0.f) {
            float cp = 1.f;
            int k = 0;
            while (k < nd_dfly && (cp *= (1.f / (1.f + expf(-E->dconf[k])))) >= eff_dspark_tau) k++;
            nd_dfly = k;
        }
        if (cap > 0) nd_dfly = std::min(nd_dfly, cap - 1);
        if (nlk > nd_dfly && (nd_dfly == 0 || lk[0] == E->drafts[0])) {
            use_lk = true;
            dd = lk;
            nd = nlk;
        } else {
            use_lk = false;
            dd = E->drafts;
            nd = nd_dfly;
        }
    } else if (nlk > 0) {
        use_lk = true;
        dd = lk;
        nd = nlk;
    } else {
        out.push_back(decode_impl(E, t, tm, nullptr, true));
        if (tm) tm->npass += 1;
        return 1;
    }

    if (cap > 0) nd = std::min(nd, cap - 1);
    nd = std::min(nd, std::min(MAXR - 1, E->o.maxctx - E->pos - 1));
    const int R = nd + 1;
    const int s = E->pos;
    DCHECK(s + R <= E->o.maxctx, "decode_spec: pos %d + %d > maxctx %d", s, R, E->o.maxctx);

    dyn_apply_all(E, false);
    E->toks.push_back(t);
    for (int j = 0; j < nd; j++) E->toks.push_back(dd[j]);
    E->pos = s + R;

    E->step_wait_route_ms = 0.0;
    E->step_cpu_ms = 0.0;
    E->step_lane_bytes = 0;
    E->step_nucold = 0;
#if HY4_XRAY_BUILD
    if (HY4_XRAY_UNLIKELY(E->xray.on)) E->xray.begin_step_layers();
#endif
    ensure_x_ik_capacity(E, s + R);
    auto tv0 = clk::now();
    run_forward_block(E, s, R, true);
    const double ver_ms = ms_since(tv0);
    if (ver_ms > 4.0 && ver_ms < 250.0) {
        if (R == 1) {
            E->df_t_base_ms = 0.90f * E->df_t_base_ms + 0.10f * (float)ver_ms;
        } else {
            const float est_row = ((float)ver_ms - E->df_t_base_ms) / (float)(R - 1);
            if (est_row > 1.5f && est_row < 60.f) E->df_t_row_ms = 0.90f * E->df_t_row_ms + 0.10f * est_row;
        }
    }

    auto th0 = clk::now();
    int g[MAXR] = {};
    int a = 0;
    if (E->samp_on) {
        // Compute vocab-parallel logits + local top-64 pairs on all ranks, then exact speculative acceptance on Rank 0
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            cudaStream_t st = c.st;
            k_sumsq<<<R, 256, 0, st>>>(c.h, HC * D, c.ss);
            sgemm(c.blas, c.h, HC * D, c.hc_head_fn, HC * D, c.mix, HC, R, HC, HC * D);
            k_hc_head_pre<<<cdiv((size_t)R * HC, 256), 256, 0, st>>>(
                c.mix, c.ss, c.hc_head_scale, c.hc_head_base, R, c.hpre);
            k_hc_pre<<<cdiv((size_t)R * D, 256), 256, 0, st>>>(c.h, c.hpre, R, c.head_x);
            rms(st, c.head_x, D, c.fnorm, c.head_x, D, R, D);
            head_rows_gemv_local(R, c.head, c.rp.vr, c.head_x, c.d_logits, st);
            hy4_xray_beh_logits_rank(E, rank, c.d_logits, c.rp.vr, R, st);
            samp_topk_local(c.d_logits, c.rp.vr, R, c.rp.v0, c.d_spairs, st);
            DCK(cudaMemcpyAsync(c.h_spairs, c.d_spairs, (size_t)R * SAMP_TOPK * 2 * 4,
                                cudaMemcpyDeviceToHost, st));
            DCK(cudaStreamSynchronize(st));
        });
        RankState& c0 = E->R[0];
        const int eff_ng = upload_spairs_to_rank0(E, R);
        int in_toks[MAXR + 1];
        in_toks[0] = t;
        for (int j = 0; j < nd; j++) in_toks[j + 1] = dd[j];
        samp_merge_accept(E->samp, c0.d_spairs_all, eff_ng, in_toks, nd, s, EOS, -1, E->h_emit, c0.st);
        DCK(cudaStreamSynchronize(c0.st));
        a = E->h_emit[0] - 1;
        DCHECK(a >= 0 && a <= nd, "decode_spec: sampled acceptance %d of %d", a, nd);
        for (int j = 0; j <= a; j++) g[j] = E->h_emit[1 + j];
    } else {
        head_eval(E, 0, R, g, nullptr, nullptr, nullptr, false);
        while (a < nd && dd[a] == g[a]) a++;
    }
    const double head_ms = ms_since(th0);

    if (use_lk) {
        E->lk_passes++;
        E->lk_verified += nd;
        E->lk_accepted += a;
        if (a == 0) E->lk_hold = 8;
    } else if (E->dfly_adapt && nd > 0) {
        E->dfly_acc_ema = 0.80f * E->dfly_acc_ema + 0.20f * (float)(a + 1);
        if (E->dfly_acc_ema < 1.45f) E->dfly_skip_cd = 12;
    }

    for (int j = 0; j < a; j++)
        if (g[j] == EOS) { a = j; break; }
    for (int j = 0; j <= a; j++) out.push_back(g[j]);

    // Update dynamic LFU ONLY on the (a + 1) accepted rows (deferred after DFly2 when HY4_BG_BOUND=1 to avoid PCIe clash!)
    if (E->dfopt.enabled) {
        E->dfopt.observe(R, ver_ms, use_lk ? 0 : nd, a, use_lk ? nullptr : E->dconf, false);
        E->df_t_base_ms = (float)E->dfopt.a;
        E->df_t_row_ms = (float)E->dfopt.b;
    }
    StepTimes local_tm;
    StepTimes* tm_use = tm ? tm : (HY4_XRAY_UNLIKELY(E->xray.on) ? &local_tm : nullptr);
    auto tc0 = clk::now();
    record_decode_routes(E, a + 1);
    if (!E->bg_bound && E->o.dyn && !E->all_vram) dyn_update_decode(E, a + 1, tm_use);
    double commit_ms = ms_since(tc0);

    // Zero-copy exact rollback to s + a + 1 (linear DSA KV/x_ik + 16-slot x_tail + 1024-slot SWA ring)
    E->toks.resize((size_t)(s + a + 1));
    E->pos = s + a + 1;
    maybe_capture_cp_decode(E, s, E->pos);

    // Save post-final_norm hidden state of last accepted row `a` on all ranks, then pre-draft next step
    dfly_save_target_h(E, a, a);
    auto td1 = clk::now();
    if (g[a] != EOS && (cap <= 0 || a + 1 < cap)) {
        int next_nlk = 0;
        if (E->lk_min > 0 && E->lk_hold == 0) {
            const int next_max = std::min(MAXR - 1, E->o.maxctx - E->pos - 1);
            if (next_max > 0) next_nlk = lookup_find(E, g[a], E->lk_pre_drafts, next_max);
        }
        if (next_nlk >= 3 || (!E->dfly_on && next_nlk >= 1)) {
            E->lk_pre_ready = true;
            E->lk_pre_pos = E->pos;
            E->lk_pre_anchor = g[a];
            E->lk_pre_nd = next_nlk;
            if (E->dfly_on) E->lk_dfly_skipped++;
        } else if (E->dfly_on && !(E->dfly_adapt && E->dfly_skip_cd > 0) && E->pos + E->dfly_qw <= E->o.maxctx) {
            const int next_n = (E->dfly_adapt && E->dfly_acc_ema < 1.95f) ? std::min(E->o.dspark_n, 2) : E->o.dspark_n;
            const float next_tau =
                (E->dfly_adapt && E->dfly_acc_ema < 1.95f && E->o.dspark_tau > 0.f)
                    ? std::min(0.85f, E->o.dspark_tau + 0.20f)
                    : E->o.dspark_tau;
            dfly_draft_tp(E, E->pos, g[a], a, next_n, next_tau);
        }
    }
    draft_ms += ms_since(td1);
    if (E->bg_bound && E->o.dyn && !E->all_vram) {
        auto tc1 = clk::now();
        dyn_update_decode(E, a + 1, tm_use);
        commit_ms += ms_since(tc1);
    }
    const double wall_ms = ms_since(t0);
#if HY4_XRAY_BUILD
    if (HY4_XRAY_UNLIKELY(E->xray.on || E->xray.futrec_fp != nullptr)) {
        if (E->xray.futrec_fp) {
            const int sid = (int)E->xray.total_passes;
            for (int l = 1; l < NL; l++) {
                const int* hds = (E->total_pool_slots > 0) ? E->dyn[l].h_dslot.data() : nullptr;
                E->xray.record_futrec(sid, l, R, a + 1, E->h_dec_rids[l], hds);
            }
        }
        if (E->xray.on) {
            float beh6[MAXR * Hy4XrayState::BEH_LOGIT_FLOATS] = {};
            if (E->xray.beh_on) hy4_xray_beh_logits_merge(E, R, beh6);
            E->xray.record_step(R, a + 1, E->pos, wall_ms, draft_ms, E->step_wait_route_ms, E->step_cpu_ms,
                                head_ms, commit_ms, tm_use ? tm_use->ncold : 0, tm_use ? tm_use->nhot : 0,
                                E->step_lane_bytes, true, use_lk, E->xray.beh_on ? beh6 : nullptr);
            if (E->xray.dump_every > 0 && (E->xray.total_passes % E->xray.dump_every) == 0)
                E->xray.dump_to_file(nullptr);
        }
    }
#endif

    if (tm) {
        tm->wait_route += E->step_wait_route_ms;
        tm->cpu += E->step_cpu_ms;
        tm->lane_bytes += (double)E->step_lane_bytes;
        tm->host_bytes += (double)E->step_lane_bytes;
        tm->nucold += E->step_nucold;
        tm->head += head_ms;
        tm->draft += draft_ms;
        tm->commit += commit_ms;
        tm->total += wall_ms;
        tm->npass += 1;
        tm->nacc += a;
        tm->rows = R;
        tm->plain = (nd == 0) ? 1 : 0;
    }
    return a + 1;
}

int decode_spec(Engine* E, int t, std::vector<int>& out, StepTimes* tm, int cap) {
    if (E->dfly_on || E->lk_min > 0) return decode_spec_tp(E, t, out, tm, cap);
    const int nxt = decode_impl(E, t, tm, nullptr, true);
    out.push_back(nxt);
    if (tm) tm->npass++;
    return 1;
}

void forward_rows(Engine* E, const int* t, int n, float* out) {
    ensure_dec_thread_pinned(E);
    DCHECK(n >= 1 && n <= MAXR, "forward_rows: n=%d out of [1..%d]", n, MAXR);
    DCHECK(E->pos + n <= E->o.maxctx, "forward_rows: pos %d + %d > maxctx %d", E->pos, n, E->o.maxctx);
    dyn_apply_all(E, false);

    const int s = E->pos;
    for (int i = 0; i < n; i++) E->toks.push_back(t[i]);
    E->pos += n;

    ensure_x_ik_capacity(E, E->pos);
    run_forward_block(E, s, n, true);
    head_eval(E, 0, n, nullptr, nullptr, nullptr, out, false);
    dfly_save_target_h(E, n - 1, n - 1);
    maybe_capture_cp_decode(E, s, E->pos);
    if (E->o.dyn && !E->all_vram) dyn_update_decode(E, n, nullptr);
}

void reset(Engine* E) {
    E->eg_async.wait_all();
    pf_ws_release(E);
    dyn_apply_all(E, true);
    shrink_x_ik_to_base(E);
    verify_pool_integrity(E, "post_reset");
    if (!E->route_dump_path.empty() && E->route_toks >= 512) dump_route_counts(E, true);
    E->pos = 0;
    E->toks.clear();
    E->rope_delta = 0;
    E->mm_active = false;
    E->mm_emb = nullptr;
    E->mm_count = 0;
    E->mm_cursor = 0;
    E->mm_rope3 = nullptr;
    E->mm_rope_n = 0;
    E->mm_rope_delta = 0;
    E->snap_mark_pos = -1;
    E->snap_saved_pos = -1;
    E->cps.clear();
    E->dfly_have_h = false;
    E->dfly_have_draft = false;
    E->dfly_draft_pos = -1;
    E->dfly_draft_anchor = -1;
    E->dfly_draft_nd = 0;
    E->dfly_acc_ema = 2.5f;
    E->dfly_skip_cd = 0;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    E->lk_pre_pos = -1;
    E->lk_pre_anchor = -1;
    E->lk_pre_nd = 0;
}

void set_sampling(Engine* E, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    E->samp_on = (temperature > 0.f);
    if (E->samp_on && E->samp) {
        RankState& c0 = E->R[0];
        DCK(cudaSetDevice(c0.dev));
        samp_set(E->samp, temperature, top_p, top_k, min_p, seed, c0.st);
        DCK(cudaStreamSynchronize(c0.st));
    }
}

double tier_reset(Engine* E) {
    if (E->total_pool_slots <= 0 || E->all_vram) return -1.0;
    auto t0 = clk::now();
    dyn_apply_all(E, true);
    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        // Preserve static prior-pinned slots [0 .. n_static-1] (they are not in W.h_arena); reset dynamic slots only.
        for (int j = D_.n_static; j < D_.nslots; j++) {
            const int ve = D_.dyn_e[j];
            if (ve >= 0 && D_.h_dslot[ve] == D_.slot_ids[j]) D_.h_dslot[ve] = -1;
            D_.dyn_e[j] = -1;
            D_.pend_e[j] = -1;
        }
        D_.score.assign(NE, 0.f);
        D_.score_fast.assign(NE, 0.f);
        D_.score_slow.assign(NE, 0.f);
        D_.score_t.assign(NE, 0);
        D_.miss_t.assign(NE, -1000000);
        D_.pend_ops.clear();
    }
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        for (int l = 1; l < NL; l++) {
            DCK(cudaMemcpyAsync(c.L[l].d_dslot, E->dyn[l].h_dslot.data(), NE * 4, cudaMemcpyHostToDevice, c.st));
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->dyn_clock = 0;
    return ms_since(t0);
}

// ---- Performance Tuner & Zero-Reload Telemetry / Probe API ----

void xray_reset(Engine* E) {
    if (!E) return;
    E->xray.reset();
}

std::string xray_dump(Engine* E) {
    if (!E) return "{}";
#if HY4_XRAY_BUILD
    return E->xray.dump_json();
#else
    return "{\"xray_build\":false}\n";
#endif
}

void xray_set_trace(Engine* E, const std::string& path) {
    if (!E) return;
#if HY4_XRAY_BUILD
    E->xray.open_jsonl(path);
    if (!path.empty()) E->xray.on = true;
#else
    (void)path;
#endif
}

void xray_set_tier_freeze(Engine* E, bool on) {
    if (!E) return;
#if HY4_XRAY_BUILD
    E->xray.tier_freeze = on;
#else
    (void)on;
#endif
}

// Probe B: Time `n_passes` forced-R verify passes at the current sequence position with tier frozen,
// rolling back `pos` / `toks` after each pass so state stays invariant. Returns median wall ms/pass.
double verify_fixed_r(Engine* E, int R_rows, int n_passes) {
    if (!E || R_rows < 1 || R_rows > MAXR || n_passes < 1) return -1.0;
    if (E->pos + R_rows > E->o.maxctx) return -1.0;
    ensure_dec_thread_pinned(E);
    dyn_apply_all(E, true);
    const int saved_pos = E->pos;
    const size_t saved_toks = E->toks.size();
#if HY4_XRAY_BUILD
    const bool saved_freeze = E->xray.tier_freeze;
    E->xray.tier_freeze = true;
#endif
    int dummy_toks[MAXR];
    for (int i = 0; i < R_rows; i++) dummy_toks[i] = (saved_toks > 0) ? E->toks[saved_toks - 1] : 1;
    std::vector<double> samples;
    samples.reserve(n_passes);
    for (int p = 0; p < n_passes + 2; p++) {
        E->pos = saved_pos;
        E->toks.resize(saved_toks);
        for (int i = 0; i < R_rows; i++) E->toks.push_back(dummy_toks[i]);
        E->pos = saved_pos + R_rows;
        ensure_x_ik_capacity(E, E->pos);
        auto t0 = clk::now();
        run_forward_block(E, saved_pos, R_rows, true);
        int g[MAXR] = {};
        head_eval(E, 0, R_rows, g, nullptr, nullptr, nullptr, false);
        const double ms = ms_since(t0);
        if (p >= 2) samples.push_back(ms);
    }
    E->pos = saved_pos;
    E->toks.resize(saved_toks);
    E->dfly_have_draft = false;
#if HY4_XRAY_BUILD
    E->xray.tier_freeze = saved_freeze;
#endif
    return qe_pt::median_val(samples);
}

// Probe C: Live zero-reload environment hot-reload for rapid A/B sweeps (drops CUDA graphs whenever ANY
// graph-baked knob changes, and cleanly restores startup/L2 defaults when an env var is unset!).
void reload_knobs(Engine* E) {
    if (!E) return;
    if (!E->reload_base_saved) {
        E->reload_base_saved = true;
        E->rb_q8_h16 = E->q8_h16;
        E->rb_ar_early = E->ar_early;
        E->rb_graphs_on = E->graphs_on;
        E->rb_cpu_pct_r1 = E->cpu_pct_r1;
        E->rb_cpu_pct_batch = E->cpu_pct_batch;
        E->rb_cpu_max_cnt_r1 = E->cpu_max_cnt_r1;
        E->rb_cpu_max_cnt_batch = E->cpu_max_cnt_batch;
        E->rb_cpu_spin_us = E->wisdom.valid ? E->wisdom.plan.cpu_spin_us : 5000;
        E->rb_l3_cap_mb = E->wisdom.valid ? E->wisdom.plan.l3_cap_mb : 24;
        E->rb_bar_touch = E->wisdom.valid ? E->wisdom.plan.bar_touch : true;
        E->rb_bg_bound = E->bg_bound;
        E->rb_admit_step_cap = E->admit_step_cap;
        E->rb_dual_ema = E->dual_ema;
        E->rb_dyn_decay = E->o.dyn_decay;
        E->rb_dyn_margin = E->o.dyn_margin;
        E->rb_dyn_window = E->o.dyn_window;
        E->rb_dfly_adapt = E->dfly_adapt;
        E->rb_pf_hybrid = E->pf_hybrid;
        E->rb_pf_adapt = E->pf_adapt;
        E->rb_pf_cpu_max_m = E->pf_cpu_max_m;
        E->rb_df_opt = E->df_opt;
        E->rb_df_opt_mode = E->dfopt.mode;
        E->rb_df_kmin = E->dfopt.k_min;
    }
    auto env_bool = [](const char* k, bool def) -> bool {
        const char* s = getenv(k);
        return (s && *s) ? (atoi(s) != 0) : def;
    };
    auto env_int = [](const char* k, int def) -> int {
        const char* s = getenv(k);
        return (s && *s) ? atoi(s) : def;
    };
    auto env_flt = [](const char* k, float def) -> float {
        const char* s = getenv(k);
        return (s && *s) ? (float)atof(s) : def;
    };

    bool need_drop_graphs = false;
    auto upd_graph_b = [&](bool& field, bool v) {
        if (v != field) { field = v; need_drop_graphs = true; }
    };
    auto upd_graph_i = [&](int& field, int v) {
        if (v != field) { field = v; need_drop_graphs = true; }
    };
    upd_graph_b(E->q8_h16, env_bool("HY4_Q8_H16", E->rb_q8_h16));
    upd_graph_b(E->ar_early, env_bool("HY4_AR_EARLY", E->rb_ar_early));
    upd_graph_b(E->graphs_on, env_bool("HY4_GRAPH", E->rb_graphs_on));
    upd_graph_i(E->cpu_pct_r1, std::clamp(env_int("HY4_CPU_PCT_R1", E->rb_cpu_pct_r1), 0, 100));
    upd_graph_i(E->cpu_pct_batch, std::clamp(env_int("HY4_CPU_PCT_BATCH", E->rb_cpu_pct_batch), 0, 100));
    upd_graph_i(E->cpu_max_cnt_r1, std::clamp(env_int("HY4_CPU_MAX_CNT_R1", E->rb_cpu_max_cnt_r1), 0, MAXR));
    upd_graph_i(E->cpu_max_cnt_batch, std::clamp(env_int("HY4_CPU_MAX_CNT_BATCH", E->rb_cpu_max_cnt_batch), 0, MAXR));

    E->cpu_lane.set_spin_us(env_int("HY4_CPU_SPIN_US", E->rb_cpu_spin_us));
    E->cpu_lane.set_l3_cap_mb(env_int("HY4_CPU_PF_MAX_MB", E->rb_l3_cap_mb), true);
    E->cpu_lane.set_btouch(env_bool("HY4_CPU_BTOUCH", E->rb_bar_touch));
    E->bg_bound = env_bool("HY4_BG_BOUND", E->rb_bg_bound);
    E->admit_step_cap = std::clamp(env_int("HY4_ADMIT_STEP_CAP", E->rb_admit_step_cap), 1, NL * 2);
    E->dual_ema = env_bool("HY4_DUAL_EMA", E->rb_dual_ema);
    E->o.dyn_decay = std::clamp(env_flt("HY4_DYN_DECAY", E->rb_dyn_decay), 0.50f, 0.9999f);
    E->o.dyn_margin = std::max(0.0f, env_flt("HY4_DYN_MARGIN", E->rb_dyn_margin));
    E->o.dyn_window = env_int("HY4_DYN_WINDOW", E->rb_dyn_window);
    E->dfly_adapt = env_bool("HY4_DFLY_ADAPT", E->rb_dfly_adapt);
    E->pf_hybrid = env_bool("HY4_PF_HYBRID", E->rb_pf_hybrid);
    E->pf_adapt = env_bool("HY4_PF_ADAPT", E->rb_pf_adapt);
    E->pf_cpu_max_m = std::clamp(env_int("HY4_PF_CPU_MAX_M", E->rb_pf_cpu_max_m), 1, CPU_PF_MAX_M);
    if (const char* s = getenv("HY4_DF_OPT"); s && *s) {
        const int v = atoi(s);
        E->df_opt = (v != 0);
        E->dfopt.enabled = (v != 0);
        E->dfopt.mode = (v == 2) ? 2 : (v != 0 ? 1 : 0);
    } else {
        E->df_opt = E->rb_df_opt;
        E->dfopt.enabled = E->rb_df_opt;
        E->dfopt.mode = E->rb_df_opt_mode;
    }
    E->dfopt.k_min = std::clamp(env_int("HY4_DF_KMIN", E->rb_df_kmin), 0, 7);
    if (const char* s = getenv("HY4_CHECK_POOL"); s && *s) E->check_pool = (atoi(s) != 0);
    if (const char* s = getenv("HY4_CPU_VERIFY"); s && *s) E->cpu_verify = (atoi(s) != 0);
    if (need_drop_graphs) drop_dec_graphs(E);
    E->xray.init_from_env();
    hy4_xray_gpu_ensure(E);
}

// Opt-in startup CUDA Graph warmup (HY4_WARMUP_GRAPHS=1): pre-captures decode graphs for R = 1, 2, 4, 6
// (and R = 8 if DFly2.1) at pos=0 with tier frozen, then resets pos=0 so first real decode step has 0 capture jitter.
static void warmup_decode_graphs(Engine* E) {
    if (!E || !E->graphs_on) return;
    auto t0 = clk::now();
    const int rs_v21[5] = {1, 2, 4, 6, 8};
    const int rs_v20[4] = {1, 2, 4, 6};
    const int* rs = E->dfly_v21 ? rs_v21 : rs_v20;
    const int nr = E->dfly_v21 ? 5 : 4;
    for (int i = 0; i < nr; i++) {
        const int r = rs[i];
        if (r <= MAXR && r < E->o.maxctx) (void)verify_fixed_r(E, r, 1);
    }
    reset(E);
    logf_("hy4-tp: startup CUDA Graph warmup completed in %.1f ms\n", ms_since(t0));
}

