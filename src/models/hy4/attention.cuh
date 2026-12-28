// ---------------------------------------------------------------- forward sub-blocks (per rank)

// Opt-in per-stage decode profiler (HY4_TP_PROF=1, zero overhead when unset)
struct TpProf {
    bool on = false;
    bool init_done = false;
    int ngpu = 1;
    int devs[HY4_MAX_GPUS] = {};
    cudaEvent_t ev[NL][6] = {};
    cudaEvent_t ev_moe[HY4_MAX_GPUS][NL][2] = {};
    cudaEvent_t ev_head = nullptr;
    double wsum[7] = {};  // 0:engram, 1:attn, 2:ar_attn, 3:moe, 4:ar_moe, 5:head, 6:dyn_host
    double wmoe[HY4_MAX_GPUS] = {};
    long wsteps = 0;
    long total_steps = 0;

    void ensure(const Hy4Plan& plan) {
        if (init_done) return;
        ngpu = plan.ngpu;
        for (int r = 0; r < ngpu; r++) {
            devs[r] = plan.r[r].dev;
            DCK(cudaSetDevice(devs[r]));
            if (r == 0) {
                for (int l = 0; l < NL; l++)
                    for (int k = 0; k < 6; k++) DCK(cudaEventCreate(&ev[l][k]));
                DCK(cudaEventCreate(&ev_head));
            }
            for (int l = 0; l < NL; l++) {
                DCK(cudaEventCreate(&ev_moe[r][l][0]));
                DCK(cudaEventCreate(&ev_moe[r][l][1]));
            }
        }
        DCK(cudaSetDevice(devs[0]));
        init_done = true;
    }
    void rec(int l, int k, cudaStream_t st) {
        if (on && init_done) DCK(cudaEventRecord(ev[l][k], st));
    }
    void rec_moe(int rank, int l, int k, cudaStream_t st) {
        if (on && init_done) DCK(cudaEventRecord(ev_moe[rank][l][k], st));
    }
    void rec_head(cudaStream_t st) {
        if (on && init_done) DCK(cudaEventRecord(ev_head, st));
    }
    void flush() {
        if (!on || !init_done || wsteps == 0) return;
        const double inv = 1.0 / (double)wsteps;
        std::string rstr;
        for (int r = 0; r < ngpu; r++) {
            char buf[32];
            snprintf(buf, sizeof(buf), "%sr%d=%.2f", r ? " " : "", r, wmoe[r] * inv);
            rstr += buf;
        }
        logf_("HY4_TP_PROF (steps %ld..%ld, %ld avg ms): engram %.2f | attn %.2f | ar_attn %.2f | moe %.2f | ar_moe %.2f | head %.2f | dyn %.2f | sum %.2f | moe_ranks[%s]\n",
              total_steps - wsteps + 1, total_steps, wsteps,
              wsum[0] * inv, wsum[1] * inv, wsum[2] * inv, wsum[3] * inv, wsum[4] * inv,
              wsum[5] * inv, wsum[6] * inv,
              (wsum[0] + wsum[1] + wsum[2] + wsum[3] + wsum[4] + wsum[5] + wsum[6]) * inv,
              rstr.c_str());
        for (int k = 0; k < 7; k++) wsum[k] = 0.0;
        for (int r = 0; r < ngpu; r++) wmoe[r] = 0.0;
        wsteps = 0;
    }
    void finish(double dyn_ms, double* head_out = nullptr) {
        if (!on || !init_done) return;
        DCK(cudaSetDevice(devs[0]));
        double e = 0, a = 0, aa = 0, m = 0, am = 0;
        for (int l = 0; l < NL; l++) {
            float dt = 0;
            cudaEventElapsedTime(&dt, ev[l][0], ev[l][1]); e += dt;
            cudaEventElapsedTime(&dt, ev[l][1], ev[l][2]); a += dt;
            cudaEventElapsedTime(&dt, ev[l][2], ev[l][3]); aa += dt;
            cudaEventElapsedTime(&dt, ev[l][3], ev[l][4]); m += dt;
            cudaEventElapsedTime(&dt, ev[l][4], ev[l][5]); am += dt;
        }
        float hd = 0;
        cudaEventElapsedTime(&hd, ev[NL - 1][5], ev_head);
        if (head_out) *head_out = hd;
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(devs[r]));
            double mr = 0;
            for (int l = 0; l < NL; l++) {
                float dt = 0;
                cudaEventElapsedTime(&dt, ev_moe[r][l][0], ev_moe[r][l][1]);
                mr += dt;
            }
            wmoe[r] += mr;
        }
        DCK(cudaSetDevice(devs[0]));
        wsum[0] += e; wsum[1] += a; wsum[2] += aa; wsum[3] += m; wsum[4] += am;
        wsum[5] += hd; wsum[6] += dyn_ms;
        wsteps++;
        total_steps++;
        if (wsteps == 64) flush();
    }
    ~TpProf() { flush(); }
};
static TpProf g_prof;

// Opt-in per-chunk prefill stage profiler (HY4_PF_PROF=1, zero overhead when unset)
struct PfProf {
    bool on = false;
    double eg_ms = 0, idx_ms = 0, kv_ms = 0, attn_ms = 0, moe_ms = 0;
    long kv_batches = 0, kv_retries = 0, kv_fallbacks = 0, kv_uniq_tot = 0;
    clk::time_point t_start{};

    PfProf() {
        const char* s = getenv("HY4_PF_PROF");
        on = s && atoi(s) != 0;
    }
    void begin() {
        eg_ms = idx_ms = kv_ms = attn_ms = moe_ms = 0.0;
        kv_batches = kv_retries = kv_fallbacks = kv_uniq_tot = 0;
        t_start = clk::now();
    }
    void finish(int s, int n) {
        const double tot_ms = ms_since(t_start);
        const double attn_net = std::max(0.0, attn_ms - idx_ms - kv_ms);
        const double kv_gb = (double)kv_uniq_tot * KVW * 2.0 / 1e9;
        const double avg_u = kv_batches > 0 ? (double)kv_uniq_tot / (double)kv_batches : 0.0;
        logf_("HY4_PF_PROF pos=%d+%d: %.2f s (%.0f tok/s) [idx=%.2f kv_stage=%.2f attn=%.2f moe=%.2f eg=%.2f s] | "
              "kv: batches=%ld retries=%ld fallbacks=%ld avg_uniq=%.0f (%.2f GB)\n",
              s, n, tot_ms / 1e3, n / std::max(1e-6, tot_ms / 1e3),
              idx_ms / 1e3, kv_ms / 1e3, attn_net / 1e3, moe_ms / 1e3, eg_ms / 1e3,
              kv_batches, kv_retries, kv_fallbacks, avg_u, kv_gb);
    }
};
static PfProf g_pf_prof;

// Opt-in fine-grained sub-stage profiler (HY4_SUB_PROF=1, zero overhead when unset).
// Times rank-0 GPU sub-stages across prefill chunks and decode/verify passes without touching CUDA graphs.
struct SubProf {
    bool on = false;
    // Prefill buckets (ms per chunk)
    double pf_ihc_a = 0, pf_wqkv = 0, pf_idx_tok = 0, pf_idx_sc = 0, pf_idx_tk = 0, pf_idx_bc = 0;
    double pf_kv = 0, pf_wqabs = 0, pf_swa = 0, pf_dsa = 0, pf_wv = 0, pf_wgwo = 0, pf_ar_a = 0;
    double pf_ihc_m = 0, pf_mgate = 0, pf_mxlsh = 0, pf_msort = 0, pf_pres = 0, pf_pwait = 0, pf_pcold = 0;
    double pf_mup = 0, pf_ar_m = 0;
    // Decode/verify buckets (ms summed over passes, flushed every 16 passes)
    double dc_idx_tok = 0, dc_idx_sc = 0, dc_idx_tk = 0, dc_idx_bc = 0;
    double dc_kv = 0, dc_wqabs = 0, dc_swa = 0, dc_dsa = 0, dc_kvstore = 0;
    int dc_passes = 0, dc_last_s = 0, dc_last_n = 0;

    SubProf() {
        const char* s = getenv("HY4_SUB_PROF");
        on = s && atoi(s) != 0;
    }
    void pf_begin() {
        pf_ihc_a = pf_wqkv = pf_idx_tok = pf_idx_sc = pf_idx_tk = pf_idx_bc = 0;
        pf_kv = pf_wqabs = pf_swa = pf_dsa = pf_wv = pf_wgwo = pf_ar_a = 0;
        pf_ihc_m = pf_mgate = pf_mxlsh = pf_msort = pf_pres = pf_pwait = pf_pcold = 0;
        pf_mup = pf_ar_m = 0;
    }
    void pf_finish(int s, int n) {
        logf_("HY4_SUB_PF pos=%d+%d: ATTN[ihc=%.0f wqkv=%.0f idx(t=%.0f s=%.0f tk=%.0f bc=%.0f) kv=%.0f "
              "wqabs=%.0f swa=%.0f dsa=%.0f wv=%.0f wgwo=%.0f ar=%.0f] | "
              "MOE[ihc=%.0f gate=%.0f xlsh=%.0f sort=%.0f res=%.0f pwait=%.0f cold=%.0f up=%.0f ar=%.0f] ms\n",
              s, n, pf_ihc_a, pf_wqkv, pf_idx_tok, pf_idx_sc, pf_idx_tk, pf_idx_bc, pf_kv,
              pf_wqabs, pf_swa, pf_dsa, pf_wv, pf_wgwo, pf_ar_a,
              pf_ihc_m, pf_mgate, pf_mxlsh, pf_msort, pf_pres, pf_pwait, pf_pcold, pf_mup, pf_ar_m);
    }
    void dc_step_end(int s, int n) {
        if (!on) return;
        dc_passes++;
        dc_last_s = s;
        dc_last_n = n;
        if (dc_passes == 16) dc_flush();
    }
    void dc_flush() {
        if (!on || dc_passes == 0) return;
        const double inv = 1.0 / (double)dc_passes;
        logf_("HY4_SUB_DEC (avg %d passes, pos~%d n=%d): kvstore=%.2f idx(tok=%.2f sc=%.2f tk=%.2f bc=%.2f) "
              "kv_st=%.2f wqabs=%.2f swa=%.2f dsa=%.2f | sum=%.2f ms\n",
              dc_passes, dc_last_s, dc_last_n,
              dc_kvstore * inv, dc_idx_tok * inv, dc_idx_sc * inv, dc_idx_tk * inv, dc_idx_bc * inv,
              dc_kv * inv, dc_wqabs * inv, dc_swa * inv, dc_dsa * inv,
              (dc_kvstore + dc_idx_tok + dc_idx_sc + dc_idx_tk + dc_idx_bc + dc_kv + dc_wqabs + dc_swa + dc_dsa) * inv);
        dc_idx_tok = dc_idx_sc = dc_idx_tk = dc_idx_bc = 0;
        dc_kv = dc_wqabs = dc_swa = dc_dsa = dc_kvstore = 0;
        dc_passes = 0;
    }
};
static SubProf g_sub;

struct SubScoped {
    bool active;
    cudaStream_t st;
    double* dst;
    clk::time_point t0;
    SubScoped(bool on, cudaStream_t s, double* d) : active(on), st(s), dst(d) {
        if (active) {
            DCK(cudaStreamSynchronize(st));
            t0 = clk::now();
        }
    }
    ~SubScoped() {
        if (active) {
            DCK(cudaStreamSynchronize(st));
            *dst += ms_since(t0);
        }
    }
};

template <typename Fn>
static void run_dec_graph(Engine* E, int rank, RankState::DecGraphSlot& g, cudaStream_t st, Fn&& fn) {
    if (!E->graphs_on || g_prof.on || g.state == 3) {
        fn();
        return;
    }
    if (g.state == 2) {
        if (g.n_ar > 0) E->comm.graph_replay_prepare(rank, g.n_ar, st);
        DCK(cudaGraphLaunch(g.exec, st));
        return;
    }
    if (g.state == 0) {
        g.state = 1;
        fn();
        return;
    }
    cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) {
        g.state = 3;
        fn();
        return;
    }
    E->comm.graph_capture_begin(rank);
    fn();
    const int n_ar = E->comm.graph_capture_end(rank);
    cudaGraph_t gr = nullptr;
    ce = cudaStreamEndCapture(st, &gr);
    if (ce != cudaSuccess || !gr) {
        if (gr) cudaGraphDestroy(gr);
        g.state = 3;
        fn();
        return;
    }
    cudaGraphExec_t ex = nullptr;
    ce = cudaGraphInstantiate(&ex, gr, 0);
    cudaGraphDestroy(gr);
    if (ce != cudaSuccess || !ex) {
        g.state = 3;
        fn();
        return;
    }
    g.exec = ex;
    g.n_ar = n_ar;
    g.state = 2;
    if (g.n_ar > 0) E->comm.graph_replay_prepare(rank, g.n_ar, st);
    DCK(cudaGraphLaunch(g.exec, st));
}

static void engram_rank(Engine* E, int rank, int l, int s, int n) {
    const int li = eg_slot(l);
    DCHECK(li >= 0, "engram_rank: layer %d not Engram", l);
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    const EgShared& EG = E->eg[li];
    constexpr int COLS = EG_NS * EG_ROWS;
    const int eg_stride = (n <= MAXR) ? MAXR : EG_SUB;
    float* emb = (float*)c.phase;
    float* kv = emb + (size_t)eg_stride * EG_DIM;
    const bool prefetched = (n <= EG_SUB) && E->eg_async.matches(E, s, n);

    for (int i0 = 0; i0 < n; i0 += EG_SUB) {
        const int m = std::min(EG_SUB, n - i0);
        if (!prefetched) {
            DCK(cudaEventSynchronize(c.ev_eg[li]));
            E->comm.bar.wait(rank);
            if (rank == 0) gather_engram_block(E, li, s + i0, m);
        } else if (rank == 0) {
            E->eg_async.wait_layer(li);
        }
        E->comm.bar.wait(rank);

        // Use SM copy from mapped host staging during prefill (bypasses H2D DMA queue behind pfs_copy_layer!)
        const size_t st_b = (size_t)m * COLS * EG_HD * (EG.is_i8 ? 1 : 2);
        if (n > MAXR && W.e_hstage_d) {
            hy4_sm_h2d(W.e_hstage_d, W.e_dstage, st_b, c.st);
            if (EG.is_i8 && EG.use_scale && W.e_dsstage && W.e_hsstage_d)
                hy4_sm_h2d(W.e_hsstage_d, W.e_dsstage, (size_t)m * COLS * 2, c.st);
            hy4_sm_h2d(W.e_hlive_d, W.e_dlive, (size_t)m, c.st);
        } else {
            DCK(cudaMemcpyAsync(W.e_dstage, EG.h_stage, st_b, cudaMemcpyHostToDevice, c.st));
            if (EG.is_i8 && EG.use_scale && W.e_dsstage && EG.h_sstage)
                DCK(cudaMemcpyAsync(W.e_dsstage, EG.h_sstage, (size_t)m * COLS * 2, cudaMemcpyHostToDevice, c.st));
            DCK(cudaMemcpyAsync(W.e_dlive, EG.h_live, (size_t)m, cudaMemcpyHostToDevice, c.st));
        }
        DCK(cudaEventRecord(c.ev_eg[li], c.st));

        if (EG.is_i8)
            k_eg_rows_i8<<<m * COLS, 128, 0, c.st>>>((const int8_t*)W.e_dstage,
                                                     EG.use_scale ? W.e_dsstage : nullptr, W.e_hnorm, m, emb);
        else
            k_eg_rows<<<m * COLS, 128, 0, c.st>>>((const bf16*)W.e_dstage, W.e_hnorm, m, emb);
        lin32_pre(c, E->q8_h16, W.e_kv, (HC + 1) * D, EG_DIM, emb, EG_DIM, nullptr, nullptr, m, kv, (HC + 1) * D);
        k_eg_gate<<<dim3(m, HC), 256, 0, c.st>>>(kv, W.e_kvb, W.e_qk, W.e_sc, W.e_gamma,
                                                 W.e_dlive, c.h + (size_t)i0 * HC * D);
    }
}

static void hy4_indexer_rank(Engine* E, int rank, int l, int s, int n, int* selk) {
    static const bool g_noidx = getenv("HY4_NOIDX") && atoi(getenv("HY4_NOIDX")) != 0;
    if (g_noidx) {
        *selk = 0;
        return;
    }
    DCHECK(s + n <= E->o.maxctx, "hy4_indexer: pos %d > maxctx %d (layer %d)", s + n, E->o.maxctx, l);
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const int owner = E->plan.idx_owner[l];

    const bool sp_pf = g_sub.on && rank == 0 && n > MAXR;
    const bool sp_dc = g_sub.on && rank == 0 && n <= MAXR;
    if (rank == owner) {
        SubScoped _t_itok(sp_pf || sp_dc, st, sp_pf ? &g_sub.pf_idx_tok : &g_sub.dc_idx_tok);
        if (E->xik_vmm_on) {
            DCHECK((size_t)((s + n) / ICR) * E->x_ik_row_bytes() <= W.x_ik_vmm.mapped,
                   "hy4_indexer: x_ik VMM under-mapped at pos %d (mapped %zu B, layer %d)",
                   s + n, W.x_ik_vmm.mapped, l);
        }
        // Step 1: token keys -> gated 4-to-1 group pooling -> RMSNorm -> DSA RoPE -> W.x_ik + W.x_tail
        const size_t ik_row_b = E->x_ik_row_bytes();
        const int KB = (n <= MAXR) ? MAXR : 2048;
        float* ktok = (float*)c.phase;
        float* raw = ktok + (size_t)KB * IDIM;
        float* vg = raw + (size_t)(KB + ICR) * IDIM;  // [ng * ICR][2 * IDIM] merged value + gate
        for (int t0 = 0; t0 < n; t0 += KB) {
            const int m = std::min(KB, n - t0);
            const int sp = s + t0;
            lin32(c, W.x_wk_tok, IDIM, D, c.x + (size_t)t0 * D, D, m, ktok, IDIM);
            rms(st, ktok, IDIM, W.x_knorm_tok, ktok, IDIM, m, IDIM);
            const int g0 = sp / ICR;
            const int g1 = (sp + m) / ICR;
            const int ng = g1 - g0;
            if (ng > 0) {
                k_hy4_idx_gather<<<ng, IDIM, 0, st>>>(ktok, W.x_tail, sp, g0, raw);
                sgemm(c.blas, raw, IDIM, W.x_kvg, IDIM, vg, 2 * IDIM, ng * ICR, 2 * IDIM, IDIM);
                if (E->xik_i8) {
                    k_hy4_idx_pool_otf_i8<<<ng, IDIM, 0, st>>>(vg, W.x_ape, W.x_knorm, c.rope_inv[1], g0, W.x_ik,
                                                               E->rope_delta, c.d_rope3_cur, s, n);
                } else {
                    k_hy4_idx_pool_otf<<<ng, IDIM, 0, st>>>(vg, W.x_ape, W.x_knorm, c.rope_inv[1], g0,
                                                            reinterpret_cast<bf16*>(W.x_ik),
                                                            E->rope_delta, c.d_rope3_cur, s, n);
                }
                if (E->h_x_ik[l]) {
                    DCK(cudaMemcpyAsync(E->h_x_ik[l] + (size_t)g0 * ik_row_b, W.x_ik + (size_t)g0 * ik_row_b,
                                        (size_t)ng * ik_row_b, cudaMemcpyDeviceToHost, st));
                }
            }
            const int nt = std::min(m, XTAIL_RING);
            k_hy4_idx_write_tail<<<nt, IDIM, 0, st>>>(ktok, sp, m, W.x_tail);
        }
    }

    // Step 2: <= ITOPK context needs no pruning and no broadcast
    if (s + n <= ITOPK) {
        *selk = 0;
        return;
    }

    // Step 3: score & select top 511 history groups -> exchange grp_all[n][IGTOPK] (4x smaller than c.sel!) ->
    // expand locally on every rank into c.sel[n][ITOPK].
    static const bool g_idx_split = !(getenv("HY4_IDX_SPLIT") && atoi(getenv("HY4_IDX_SPLIT")) == 0);
    static const bool g_idx_tc_dec = !(getenv("HY4_IDX_TC_DEC") && atoi(getenv("HY4_IDX_TC_DEC")) == 0);
    const int ngpu = E->plan.ngpu;
    const bool shard = E->idx_shard && ngpu > 1 && n >= ngpu * 16;
    const int T = (s + n) / ICR;

    if (shard) {
        if (rank == owner) DCK(cudaStreamSynchronize(st));
        E->comm.bar.wait(rank);
    }

    int* const grp_all = reinterpret_cast<int*>(c.phase);
    const size_t grp_all_bytes = ((size_t)n * IGTOPK * 4 + 255) & ~(size_t)255;

    if (shard || rank == owner) {
        const int q0 = shard ? (n * rank) / ngpu : 0;
        const int q1 = shard ? (n * (rank + 1)) / ngpu : n;
        const int qn = q1 - q0;
        if (qn > 0) {
            const size_t ik_row_b = E->x_ik_row_bytes();
            const uint8_t* ik_ptr = W.x_ik;
            if (rank != owner) {
                if (W.d_x_ik_host) {
                    const size_t n_u4 = (size_t)T * (ik_row_b / 16);
                    k_kv_copy_bf16<<<(unsigned)std::min<size_t>(256, cdiv(n_u4, 256)), 256, 0, st>>>(
                        reinterpret_cast<const bf16*>(W.d_x_ik_host), reinterpret_cast<bf16*>(c.ik_buf), n_u4);
                } else {
                    DCK(cudaMemcpyAsync(c.ik_buf, E->h_x_ik[l], (size_t)T * ik_row_b, cudaMemcpyHostToDevice, st));
                }
                ik_ptr = c.ik_buf;
            }
            const size_t avail_b = c.phase_bytes > grp_all_bytes ? (c.phase_bytes - grp_all_bytes) : 0;
            const size_t row_bytes = (size_t)IH * IDIM * 6 + (size_t)IH * 4 + (size_t)T * 4 + 2048;
            const int QB = std::max(1, std::min({qn, 64, (int)(avail_b / std::max<size_t>(row_bytes, 1))}));
            char* ptr = c.phase + grp_all_bytes;
            auto take = [&](size_t bytes) -> void* {
                void* r = ptr;
                ptr += (bytes + 255) & ~(size_t)255;
                return r;
            };
            float* qi = (float*)take((size_t)QB * IH * IDIM * 4);
            bf16* qib = (bf16*)take((size_t)QB * IH * IDIM * 2);
            float* wi = (float*)take((size_t)QB * IH * 4);
            float* sc = (float*)take((size_t)QB * T * 4);
            DCHECK(ptr <= c.phase + c.phase_bytes, "hy4_indexer phase overflow (layer %d T=%d QB=%d)", l, T, QB);
            const int ntile_max = (T + (E->xik_i8 ? IPF_TK_I8 : IPF_TK) - 1) / (E->xik_i8 ? IPF_TK_I8 : IPF_TK);
            for (int b0 = q0; b0 < q1; b0 += QB) {
                const int nb = std::min(QB, q1 - b0);
                const int pos0 = s + b0;
                if (pos0 + nb <= ITOPK) continue;  // k_hy4_idx_expand fills [0..p] without reading grp_all
                lin32(c, W.x_wq, IH * IDIM, QLR, c.qr + (size_t)b0 * QLR, QLR, nb, qi, IH * IDIM);
                rope(st, qi, IH * IDIM, nb, IH, IDIM, c.rope_inv[1], pos0 + E->rope_delta, 1, 0,
                     c.d_rope3_cur ? (c.d_rope3_cur + (size_t)b0 * 3) : nullptr);
                k_to_bf16s<<<cdiv((size_t)nb * IH * IDIM, 256), 256, 0, st>>>(qi, IH * IDIM, nb, IH * IDIM, qib, IH * IDIM);
                lin32(c, W.x_wproj, IH, D, c.x + (size_t)b0 * D, D, nb, wi, IH);
                {
                    SubScoped _t_sc(sp_pf || sp_dc, st, sp_pf ? &g_sub.pf_idx_sc : &g_sub.dc_idx_sc);
                    if (n <= MAXR && !g_idx_tc_dec) {
                        if (E->xik_i8)
                            k_hy4_idx_sr_i8<<<cdiv(T, IDXSR_NT), IDXSR_NT, 0, st>>>(qib, wi, nb, ik_ptr, T, pos0, sc, T);
                        else
                            k_hy4_idx_sr<<<cdiv(T, IDXSR_NT), IDXSR_NT, 0, st>>>(
                                qib, wi, nb, reinterpret_cast<const bf16*>(ik_ptr), T, pos0, sc, T);
                    } else {
                        const int bx = (int)cdiv((size_t)nb, HY4_IPF_R);
                        const int ns = g_idx_split ? std::max(1, std::min({std::max(1, ntile_max / 2), (int)cdiv(328, bx), 32})) : 1;
                        if (E->xik_i8)
                            k_hy4_idx_pf_i8<<<dim3(bx, ns), 256, 0, st>>>(qib, wi, nb, ik_ptr, T, pos0, sc, T);
                        else
                            k_hy4_idx_pf<<<dim3(bx, ns), 256, 0, st>>>(
                                qib, wi, nb, reinterpret_cast<const bf16*>(ik_ptr), T, pos0, sc, T);
                    }
                }
                {
                    SubScoped _t_tk(sp_pf || sp_dc, st, sp_pf ? &g_sub.pf_idx_tk : &g_sub.dc_idx_tk);
                    k_topk<<<nb, 1024, 0, st>>>(sc, T, T, IGTOPK - 1, grp_all + (size_t)b0 * IGTOPK, IGTOPK, nullptr, 0);
                }
            }
        }
    }

    // Exchange compact grp_all[n][IGTOPK] across all peers (4x smaller than c.sel!), then expand locally
    {
        SubScoped _t_bc(sp_pf || sp_dc, st, sp_pf ? &g_sub.pf_idx_bc : &g_sub.dc_idx_bc);
        if (shard) {
            int off_e[HY4_MAX_GPUS] = {};
            int cnt_e[HY4_MAX_GPUS] = {};
            for (int g = 0; g < ngpu; g++) {
                const int g0 = (n * g) / ngpu;
                const int g1 = (n * (g + 1)) / ngpu;
                off_e[g] = g0 * IGTOPK;
                cnt_e[g] = (g1 - g0) * IGTOPK;
            }
            E->comm.allgather_i32_slices(rank, grp_all, off_e, cnt_e, st);
        } else {
            E->comm.bcast_i32(rank, owner, grp_all, grp_all, n * IGTOPK, st);
        }
        k_hy4_idx_expand<<<n, 256, 0, st>>>(grp_all, s, c.sel);
    }
    if (W.x_ver_sel) {
        const int nrows = n <= MAXR ? n : 1;
        const int* src_sel = n <= MAXR ? c.sel : (c.sel + (size_t)(n - 1) * ITOPK);
        DCK(cudaMemcpyAsync(W.x_ver_sel, src_sel, (size_t)nrows * ITOPK * 4, cudaMemcpyDeviceToDevice, st));
    }
    *selk = ITOPK;
}

static void attention_rank(Engine* E, int rank, int l, int s, int n, bool skip_pre = false, bool skip_post = false) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const bool dsa = is_dsa(l);
    const int anh = W.anh;
    const int kind = dsa ? 1 : 0;

    // 1. Replicated q_a + kv_a projections, norms, and k_rope
    const bool host_kv = dsa && E->kv_in_ram;
    const bool stage_direct = host_kv && (s + n <= KV_STAGE_ROWS) && (n > MAXR || s + n <= ITOPK);
    bf16* kvb = nullptr;
    int kvm = -1;
    int att_pos0 = s;

    const bool sp_pf = g_sub.on && rank == 0 && n > MAXR;
    const bool sp_dc = g_sub.on && rank == 0 && n <= MAXR;

    {
        SubScoped _t_qkv(sp_pf || sp_dc, st, sp_pf ? &g_sub.pf_wqkv : &g_sub.dc_kvstore);
        float* kv = c.ao;  // temporary [n][KVW]
        if (!skip_pre) {
            if (W.a_wqkv_a.valid()) {
                float* qkv_buf = (n <= MAXR) ? c.qkv_a : (float*)c.phase;
                DCHECK((n <= MAXR) || ((size_t)n * (QLR + KVW) * 4 <= c.phase_bytes),
                       "attention_rank: qkv_a phase overflow n=%d", n);
                lin32_pre(c, E->q8_h16, W.a_wqkv_a, QLR + KVW, D, c.x, D,
                          (n <= MAXR && !E->q8_h16) ? c.x_bf16 : nullptr,
                          (n <= MAXR && E->q8_h16) ? c.x_xh : nullptr,
                          n, qkv_buf, QLR + KVW, st);
                k_qkv_a_rms<<<dim3(2, n), 256, 0, st>>>(
                    qkv_buf, QLR + KVW, W.a_qnorm, W.a_kvnorm, c.qr,
                    (n <= MAXR && !E->q8_h16) ? c.qr_bf16 : nullptr,
                    (n <= MAXR && E->q8_h16) ? c.qr_xh : nullptr, kv);
            } else {
                lin32_pre(c, E->q8_h16, W.a_wq_a, QLR, D, c.x, D,
                          (n <= MAXR && !E->q8_h16) ? c.x_bf16 : nullptr,
                          (n <= MAXR && E->q8_h16) ? c.x_xh : nullptr, n, c.qr, QLR, st);
                rms(st, c.qr, QLR, W.a_qnorm, c.qr, QLR, n, QLR);
                if (n <= MAXR) {
                    if (E->q8_h16) k_to_xh<<<cdiv((size_t)n * QLR, 256), 256, 0, st>>>(c.qr, QLR, n, QLR, c.qr_xh, QLR);
                    else k_to_bf16s<<<cdiv((size_t)n * QLR, 256), 256, 0, st>>>(c.qr, QLR, n, QLR, c.qr_bf16, QLR);
                }
                lin32_pre(c, E->q8_h16, W.a_wkv_a, KVW, D, c.x, D,
                          (n <= MAXR && !E->q8_h16) ? c.x_bf16 : nullptr,
                          (n <= MAXR && E->q8_h16) ? c.x_xh : nullptr, n, kv, KVW, st);
                rms(st, kv, KVW, W.a_kvnorm, kv, KVW, n, HD);
            }
        }
        rope(st, kv, KVW, n, 1, KVW, c.rope_inv[kind], s + E->rope_delta, 1, 0, c.d_rope3_cur);

        if (!dsa) {
            if (n > MAXR) {
                // SWA prefill: copy live [s - prev .. s) out of W.kvw BEFORE touching W.kvw, write all n
                // new rows to linear scratch c.kvs, then persist only the last min(n, ARING) rows into W.kvw
                // so prev is never clobbered and no two threads race on the same ring slot when n > ARING.
                const int prev = std::min(s, WIN);
                if (prev > 0) k_swa_ring_in<<<prev, 128, 0, st>>>(W.kvw, s, prev, W.kmask, c.kvs);
                k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, c.kvs, KVW, prev, -1);
                const int keep = std::min(n, ARING);
                const int off = n - keep;
                k_kv_store<<<cdiv((size_t)keep * KVW, 256), 256, 0, st>>>(
                    kv + (size_t)off * KVW, KVW, keep, KVW, W.kvw, KVW, s + off, W.kmask);
                kvb = c.kvs;
                kvm = -1;
                att_pos0 = prev;
            } else {
                // SWA decode / verify (n <= MAXR << ARING - WIN): safe direct ring update
                k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, W.kvw, KVW, s, W.kmask);
                kvb = W.kvw;
                kvm = W.kmask;
                att_pos0 = s;
            }
        } else if (stage_direct) {
            if (s > 0) {
                // SM coalesced copy from mapped host KV avoids H2D copy-engine blocking behind c.cp (both decode & prefill!)
                if (E->kv_q8) {
                    k_kv_copy_q8_to_bf16<<<std::min(s, 512), 96, 0, st>>>(W.d_kvw_host, c.kv_stage, s);
                } else {
                    const size_t n_u4 = (size_t)s * (KVW / 8);
                    k_kv_copy_bf16<<<(unsigned)std::min<size_t>(256, cdiv(n_u4, 256)), 256, 0, st>>>(
                        reinterpret_cast<const bf16*>(W.d_kvw_host), c.kv_stage, n_u4);
                }
            }
            k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, c.kv_stage, KVW, s, -1);
            if (rank == 0) {
                if (E->kv_q8) {
                    k_kv_pack_q8<<<n, 64, 0, st>>>(c.kv_stage + (size_t)s * KVW, c.kv_q8_pack, n);
                    DCK(cudaMemcpyAsync(E->h_kvw[l] + (size_t)s * KVW_Q8_BYTES, c.kv_q8_pack,
                                        (size_t)n * KVW_Q8_BYTES, cudaMemcpyDeviceToHost, st));
                } else {
                    DCK(cudaMemcpyAsync(E->h_kvw[l] + (size_t)s * KVW * 2, c.kv_stage + (size_t)s * KVW,
                                        (size_t)n * KVW * 2, cudaMemcpyDeviceToHost, st));
                }
            }
            kvb = c.kv_stage;
            kvm = -1;
            att_pos0 = s;
        } else if (host_kv) {
            // Race-free host KV: every rank keeps current [s..s+n) in local VRAM c.kv_cur;
            // rank 0 commits c.kv_cur -> E->h_kvw[l] D2H (strictly visible after this layer's AllReduce).
            k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, c.kv_cur, KVW, 0, -1);
            if (rank == 0) {
                if (E->kv_q8) {
                    k_kv_pack_q8<<<n, 64, 0, st>>>(c.kv_cur, c.kv_q8_pack, n);
                    DCK(cudaMemcpyAsync(E->h_kvw[l] + (size_t)s * KVW_Q8_BYTES, c.kv_q8_pack,
                                        (size_t)n * KVW_Q8_BYTES, cudaMemcpyDeviceToHost, st));
                } else {
                    DCK(cudaMemcpyAsync(E->h_kvw[l] + (size_t)s * KVW * 2, c.kv_cur,
                                        (size_t)n * KVW * 2, cudaMemcpyDeviceToHost, st));
                }
            }
            kvb = reinterpret_cast<bf16*>(W.d_kvw_host);
            kvm = -1;
            att_pos0 = s;
        } else {
            k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, W.kvw, KVW, s, -1);
            kvb = W.kvw;
            kvm = -1;
            att_pos0 = s;
        }
    }

    // 2. DSA FlashCompressedIndexer (owned by idx_owner[l], broadcast c.sel when s + n > ITOPK)
    const bool pfp = g_pf_prof.on && rank == 0 && n > MAXR;
    int hy4_nsel = 0;
    if (dsa) {
        clk::time_point ti0{};
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            ti0 = clk::now();
        }
        hy4_indexer_rank(E, rank, l, s, n, &hy4_nsel);
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            g_pf_prof.idx_ms += ms_since(ti0);
        }
    }
    const bool use_sel = hy4_nsel > 0;
    const int wlen_eff = use_sel ? 0 : (dsa ? std::min(ITOPK, s + n) : WIN);
    if (host_kv && !stage_direct && !use_sel) {
        // Only reachable with HY4_NOIDX=1 past 16K context: ensure rank 0's D2H landed before peer reads
        if (rank == 0) DCK(cudaStreamSynchronize(st));
        E->comm.bar.wait(rank);
    }

    // 3. Local-head attention sub-blocks
    const int SQ = (n <= MAXR) ? MAXR : std::min(ATT_SQ, E->o.chunk);
    float* q = (float*)c.phase;
    float* o = q + (size_t)SQ * anh * KVW;
    float* v = o + (size_t)SQ * anh * HD;

    // [hy4-kv-big] Zero-extra-VRAM chunk-level KV staging into the unused tail [pfs_used[buf]..pfs_cap) of
    // pfs_ring[l & 1] (~250-320 MB = 218K-280K KV rows!), using c.kv_stage (18 MiB) as a 1M-slot dedup hash table
    // and remapping c.sel in-place. Eliminates mini-batch halving, PCIe KV thrashing, and fragmented attn grids!
    const bool g_kv_big = E->kv_big_stage;
    const int pfs_buf_id = l & 1;
    const int pfs_used_slots = (E->pf_use_pfs && E->pf_use_lookahead) ? c.pfs_used[pfs_buf_id] : 0;
    const int pfs_free_slots = (E->pf_use_pfs && !E->all_vram && E->pfs_cap > pfs_used_slots)
                                   ? (E->pfs_cap - pfs_used_slots) : 0;
    const int big_cap = (g_kv_big && pfs_free_slots > 0)
                            ? std::min(KV_BIG_MAX_UNIQ, (int)(((size_t)pfs_free_slots * c.rp.sl_bytes) / ((size_t)KVW * 2)))
                            : 0;
    const bool use_big_stage = (n > MAXR && E->o.attn_tc && host_kv && !stage_direct && use_sel && big_cap >= 32768);
    bf16* const big_stage_buf = use_big_stage
                                    ? reinterpret_cast<bf16*>(
                                          c.pfs_buf(pfs_buf_id, E->base_slots_total, E->pfs_cap) +
                                          (size_t)pfs_used_slots * c.rp.sl_bytes)
                                    : nullptr;
    int* const big_ht_k = reinterpret_cast<int*>(c.kv_stage);
    int* const big_ht_v = big_ht_k + KV_BIG_HT_SIZE;
    int* const big_uniq = big_ht_v + KV_BIG_HT_SIZE;
    int big_staged_end = 0;
    int big_cur_span = n;
    bool big_used_ring = false;

    // [hy4-kv-adapt] Fallback adaptive host-RAM KV staging into c.deq (32 MB = 29,127 KV rows) when big_stage off.
    static const bool g_kv_adapt = !(getenv("HY4_KV_STAGE_ADAPT") && atoi(getenv("HY4_KV_STAGE_ADAPT")) == 0);
    const int deq_cap = (int)(c.deq_elems / KVW);
    const bool use_deq_stage = g_kv_adapt && (deq_cap > KV_STAGE_ROWS) &&
                               ((size_t)deq_cap * 4 <= (size_t)KV_STAGE_ROWS * KVW * 2);
    const int stage_cap = use_deq_stage ? std::min(deq_cap, KV_HT_SIZE / 2) : KV_STAGE_ROWS;
    bf16* const stage_buf = use_deq_stage ? c.deq : c.kv_stage;
    int* const uniq_buf = use_deq_stage ? reinterpret_cast<int*>(c.kv_stage) : c.kv_uniq;
    int cur_ms = KV_STAGE_MS;

    for (int b0 = 0; b0 < n; b0 += SQ) {
        const int m = std::min(SQ, n - b0);
        // Chunk-level big KV staging before lin32(a_wq_abs) when advancing past previous staged span
        bool b0_in_big = false;
        if (use_big_stage) {
            if (b0 < big_staged_end) {
                b0_in_big = true;
            } else {
                clk::time_point tk0{};
                if (pfp || sp_pf) {
                    DCK(cudaStreamSynchronize(st));
                    tk0 = clk::now();
                }
                int span = std::min(big_cur_span, n - b0);
                // Keep span a multiple of SQ whenever span >= SQ so every inner b0 block aligns cleanly
                if (span > SQ) span = (span / SQ) * SQ;
                int* const sel_span = c.sel + (size_t)b0 * ITOPK;
                bool ok = false;
                for (;;) {
                    const int total = span * ITOPK;
                    k_kv_dedup_clear_big<<<cdiv(KV_BIG_HT_SIZE, 256), 256, 0, st>>>(big_ht_k, c.kv_stat);
                    k_kv_dedup_insert_big<<<cdiv(total, 256), 256, 0, st>>>(
                        sel_span, total, big_ht_k, big_ht_v, big_uniq, c.kv_stat, big_cap);
                    DCK(cudaMemcpyAsync(c.h_kv_stat, c.kv_stat, 8, cudaMemcpyDeviceToHost, st));
                    DCK(cudaStreamSynchronize(st));
                    if (c.h_kv_stat[1] == 0 && c.h_kv_stat[0] <= big_cap) {
                        ok = true;
                        break;
                    }
                    if (span <= SQ) break;
                    span = std::max(SQ, (span >> 1) / SQ * SQ);
                    big_cur_span = span;
                    if (pfp) g_pf_prof.kv_retries++;
                }
                if (ok) {
                    const int total = span * ITOPK;
                    k_kv_dedup_remap_big_inplace<<<cdiv(total, 256), 256, 0, st>>>(sel_span, total, big_ht_k, big_ht_v);
                    if (c.h_kv_stat[0] > 0) {
                        if (E->kv_q8)
                            k_kv_gather_uniq_q8_tp<<<c.h_kv_stat[0], 96, 0, st>>>(
                                W.d_kvw_host, c.kv_cur, s, n, big_uniq, c.kv_stat, big_stage_buf, big_cap);
                        else
                            k_kv_gather_uniq_tp<<<c.h_kv_stat[0], 96, 0, st>>>(
                                reinterpret_cast<const bf16*>(W.d_kvw_host), c.kv_cur, s, n, big_uniq, c.kv_stat,
                                big_stage_buf, big_cap);
                    }
                    big_staged_end = b0 + span;
                    b0_in_big = true;
                    big_used_ring = true;
                    if (pfp) {
                        DCK(cudaStreamSynchronize(st));
                        g_pf_prof.kv_ms += ms_since(tk0);
                        g_pf_prof.kv_batches++;
                        g_pf_prof.kv_uniq_tot += c.h_kv_stat[0];
                    }
                    if (sp_pf) {
                        if (!pfp) DCK(cudaStreamSynchronize(st));
                        g_sub.pf_kv += ms_since(tk0);
                    }
                    if (span < n && c.h_kv_stat[0] * 5 <= big_cap * 2) {
                        big_cur_span = std::min(n, span << 1);
                    }
                } else if (pfp) {
                    DCK(cudaStreamSynchronize(st));
                    g_pf_prof.kv_ms += ms_since(tk0);
                }
            }
        }

        {
            SubScoped _t_qa(sp_pf || sp_dc, st, sp_pf ? &g_sub.pf_wqabs : &g_sub.dc_wqabs);
            if (m <= MAXR) {
                lin32_pre(c, E->q8_h16, W.a_wq_abs, anh * KVW, QLR, c.qr, QLR,
                          E->q8_h16 ? nullptr : c.qr_bf16, E->q8_h16 ? c.qr_xh : nullptr, m, q, anh * KVW, st);
            } else {
                lin32(c, W.a_wq_abs, anh * KVW, QLR, c.qr + (size_t)b0 * QLR, QLR, m, q, anh * KVW);
            }
            rope(st, q, anh * KVW, m, anh, KVW, c.rope_inv[kind], s + b0 + E->rope_delta, 1, 0,
                 c.d_rope3_cur ? (c.d_rope3_cur + (size_t)b0 * 3) : nullptr);
        }

        const int* sel_eff = use_sel ? (c.sel + (size_t)b0 * ITOPK) : nullptr;
        const bf16* ckv_eff = use_sel ? kvb : nullptr;
        int nsplit = 1, nk_a = 1 << 30;
        if (m <= MAXR) {
            const int nk = use_sel ? hy4_nsel : std::min(wlen_eff, att_pos0 + b0 + m);
            nsplit = std::max(1, std::min(32, (nk + AT_KT - 1) / AT_KT));
            nk_a = nk;
        }

        if (m > MAXR && E->o.attn_tc) {
            SubScoped _t_at(sp_pf, st, dsa ? &g_sub.pf_dsa : &g_sub.pf_swa);
            static const bool g_swa_gemm = !(getenv("HY4_SWA_GEMM") && atoi(getenv("HY4_SWA_GEMM")) == 0);
            const unsigned nht = cdiv((size_t)anh, HY4_TC_NH);
            if (!use_sel && kvm == -1 && g_swa_gemm && wlen_eff <= 2048 && c.deq_elems >= (size_t)2 * 1024 * 1024) {
                // [hy4-opt] Contiguous BQ-blocked cuBLAS BF16 TC QK/PV GEMM + 1-pass causal-window sink-softmax!
                // Reuses each KV block across up to BQ=256 queries (30 SWA layers + <=2K DSA), using c.deq (32 MiB)
                // with zero extra VRAM allocation.
                const size_t deq_bytes = c.deq_elems * 2;
                int bq_cap = std::min(256, std::max(16, 4096 / std::max(1, anh)));
                while (bq_cap > 16) {
                    const int bk_max = ((std::min(wlen_eff + bq_cap, 2048)) + 7) & ~7;
                    const size_t q_b = ((size_t)bq_cap * anh * KVW * 2 + 255) & ~(size_t)255;
                    const size_t s_b = ((size_t)bq_cap * anh * bk_max * 4 + 255) & ~(size_t)255;
                    const size_t p_b = ((size_t)bq_cap * anh * bk_max * 2 + 255) & ~(size_t)255;
                    if (q_b + s_b + p_b <= deq_bytes) break;
                    bq_cap >>= 1;
                }
                const float alpha_s = AT_SCALE, one_f = 1.f, beta0 = 0.f;
                for (int q0 = 0; q0 < m; q0 += bq_cap) {
                    const int bq = std::min(bq_cap, m - q0);
                    const int p0 = att_pos0 + b0 + q0;
                    const int k_lo = std::max(0, p0 - wlen_eff + 1);
                    const int k_hi = p0 + bq;
                    const int bk = k_hi - k_lo;
                    const int bk_pad = (bk + 7) & ~7;
                    if (bk_pad > 2048) {
                        k_attn_tc2_hy4<<<dim3(bq, nht), 256, HY4_TC_SMEM, st>>>(
                            q + (size_t)q0 * anh * KVW, p0, kvb, ckv_eff, nullptr, 0, ITOPK, W.a_sink,
                            o + (size_t)q0 * anh * HD, wlen_eff, anh);
                        continue;
                    }
                    const int mq = bq * anh;
                    char* dp = reinterpret_cast<char*>(c.deq);
                    const size_t q_b = ((size_t)mq * KVW * 2 + 255) & ~(size_t)255;
                    const size_t s_b = ((size_t)mq * bk_pad * 4 + 255) & ~(size_t)255;
                    const size_t p_b = ((size_t)mq * bk_pad * 2 + 255) & ~(size_t)255;
                    if (q_b + s_b + p_b > deq_bytes) {
                        k_attn_tc2_hy4<<<dim3(bq, nht), 256, HY4_TC_SMEM, st>>>(
                            q + (size_t)q0 * anh * KVW, p0, kvb, ckv_eff, nullptr, 0, ITOPK, W.a_sink,
                            o + (size_t)q0 * anh * HD, wlen_eff, anh);
                        continue;
                    }
                    bf16* Q_bf = reinterpret_cast<bf16*>(dp);
                    float* S_f32 = reinterpret_cast<float*>(dp + q_b);
                    bf16* P_bf = reinterpret_cast<bf16*>(dp + q_b + s_b);
                    k_to_bf16s<<<cdiv((size_t)mq * KVW, 256), 256, 0, st>>>(
                        q + (size_t)q0 * anh * KVW, KVW, mq, KVW, Q_bf, KVW);
                    DCHECK(cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, bk, mq, KVW, &alpha_s,
                                        kvb + (size_t)k_lo * KVW, CUDA_R_16BF, KVW, Q_bf, CUDA_R_16BF, KVW, &beta0,
                                        S_f32, CUDA_R_32F, bk_pad, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) ==
                               CUBLAS_STATUS_SUCCESS,
                           "hy4-tp pf attn QK GEMM layer %d rank %d", l, rank);
                    k_pf_attn_softmax_bf16<<<mq, 256, 0, st>>>(
                        S_f32, P_bf, bk, bk_pad, p0, k_lo, wlen_eff, anh, W.a_sink);
                    DCHECK(cublasGemmEx(c.blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, mq, bk, &one_f,
                                        kvb + (size_t)k_lo * KVW, CUDA_R_16BF, KVW, P_bf, CUDA_R_16BF, bk_pad, &beta0,
                                        o + (size_t)q0 * anh * HD, CUDA_R_32F, HD, CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
                           "hy4-tp pf attn PV GEMM layer %d rank %d", l, rank);
                }
            } else if (b0_in_big) {
                if (anh <= 16) {
                    k_attn_tc_dec<16, true, true><<<dim3(m, 1, 1), 128, HY4_TC_SMEM16, st>>>(
                        q, m, att_pos0 + b0, big_stage_buf, sel_eff, hy4_nsel, ITOPK, W.a_sink, o, 1, nullptr,
                        wlen_eff, -1, anh);
                } else {
                    k_attn_tc2_hy4<<<dim3(m, nht), 256, HY4_TC_SMEM, st>>>(
                        q, att_pos0 + b0, big_stage_buf, big_stage_buf, sel_eff, hy4_nsel, ITOPK, W.a_sink, o, wlen_eff, anh);
                }
            } else if (host_kv && !stage_direct && use_sel) {
                for (int q0 = 0; q0 < m; ) {
                    int mm = std::min(cur_ms, m - q0);
                    const int* sel_q = sel_eff + (size_t)q0 * ITOPK;
                    clk::time_point tk0{};
                    if (pfp) {
                        DCK(cudaStreamSynchronize(st));
                        tk0 = clk::now();
                    }
                    bool staged = false;
                    for (;;) {
                        const int total = mm * ITOPK;
                        k_kv_dedup_clear<<<cdiv(KV_HT_SIZE, 256), 256, 0, st>>>(c.kv_ht_k, c.kv_stat);
                        k_kv_dedup_insert<<<cdiv(total, 256), 256, 0, st>>>(
                            sel_q, total, c.kv_ht_k, c.kv_ht_v, uniq_buf, c.kv_stat, stage_cap);
                        DCK(cudaMemcpyAsync(c.h_kv_stat, c.kv_stat, 8, cudaMemcpyDeviceToHost, st));
                        DCK(cudaStreamSynchronize(st));
                        if (c.h_kv_stat[1] == 0 && c.h_kv_stat[0] <= stage_cap) {
                            staged = true;
                            break;
                        }
                        if (!g_kv_adapt || mm <= 1) break;
                        mm = std::max(1, mm >> 1);
                        cur_ms = mm;
                        if (pfp) g_pf_prof.kv_retries++;
                    }
                    const bf16* kv_q = kvb;
                    const bf16* ckv_q = ckv_eff;
                    const int* sel_use = sel_q;
                    if (staged) {
                        const int total = mm * ITOPK;
                        k_kv_dedup_remap<<<cdiv(total, 256), 256, 0, st>>>(
                            sel_q, total, c.kv_ht_k, c.kv_ht_v, c.kv_sel);
                        if (c.h_kv_stat[0] > 0) {
                            if (E->kv_q8)
                                k_kv_gather_uniq_q8_tp<<<c.h_kv_stat[0], 96, 0, st>>>(
                                    W.d_kvw_host, c.kv_cur, s, n, uniq_buf, c.kv_stat, stage_buf, stage_cap);
                            else
                                k_kv_gather_uniq_tp<<<c.h_kv_stat[0], 96, 0, st>>>(
                                    reinterpret_cast<const bf16*>(W.d_kvw_host), c.kv_cur, s, n, uniq_buf, c.kv_stat,
                                    stage_buf, stage_cap);
                        }
                        kv_q = stage_buf;
                        ckv_q = stage_buf;
                        sel_use = c.kv_sel;
                        if (pfp) g_pf_prof.kv_uniq_tot += c.h_kv_stat[0];
                        if (g_kv_adapt && mm == cur_ms && cur_ms < KV_STAGE_MS &&
                            c.h_kv_stat[0] * 5 <= stage_cap * 2) {
                            cur_ms = std::min(KV_STAGE_MS, cur_ms << 1);
                        }
                    } else if (pfp) {
                        g_pf_prof.kv_fallbacks++;
                    }
                    if (pfp) {
                        DCK(cudaStreamSynchronize(st));
                        g_pf_prof.kv_ms += ms_since(tk0);
                        g_pf_prof.kv_batches++;
                    }
                    if (anh <= 16) {
                        k_attn_tc_dec<16, true, true><<<dim3(mm, 1, 1), 128, HY4_TC_SMEM16, st>>>(
                            q + (size_t)q0 * anh * KVW, mm, att_pos0 + b0 + q0, kv_q, sel_use,
                            hy4_nsel, ITOPK, W.a_sink, o + (size_t)q0 * anh * HD, 1, nullptr, wlen_eff, -1, anh);
                    } else {
                        k_attn_tc2_hy4<<<dim3(mm, nht), 256, HY4_TC_SMEM, st>>>(
                            q + (size_t)q0 * anh * KVW, att_pos0 + b0 + q0, kv_q, ckv_q, sel_use,
                            hy4_nsel, ITOPK, W.a_sink, o + (size_t)q0 * anh * HD, wlen_eff, anh);
                    }
                    q0 += mm;
                }
            } else {
                if (use_sel && anh <= 16) {
                    k_attn_tc_dec<16, true, true><<<dim3(m, 1, 1), 128, HY4_TC_SMEM16, st>>>(
                        q, m, att_pos0 + b0, kvb, sel_eff, hy4_nsel, ITOPK, W.a_sink, o, 1, nullptr, wlen_eff, -1, anh);
                } else {
                    k_attn_tc2_hy4<<<dim3(m, nht), 256, HY4_TC_SMEM, st>>>(
                        q, att_pos0 + b0, kvb, ckv_eff, sel_eff, hy4_nsel, ITOPK, W.a_sink, o, wlen_eff, anh);
                }
            }
        } else {
            const bf16* kvb_run = kvb;
            const bf16* ckv_run = ckv_eff;
            const int* sel_run = sel_eff;
            if (host_kv && !stage_direct && use_sel && m <= MAXR) {
                SubScoped _t_kv(sp_dc, st, &g_sub.dc_kv);
                static const bool g_kv_grp_dedup = !(getenv("HY4_KV_GRP_DEDUP") && atoi(getenv("HY4_KV_GRP_DEDUP")) == 0);
                if (m == 1) {
                    // Single-token decode: all <= ITOPK selected rows are strictly unique -> zero hash table overhead!
                    if (E->kv_q8)
                        k_kv_gather_direct_q8_tp<<<std::min(hy4_nsel, 512), 96, 0, st>>>(
                            W.d_kvw_host, c.kv_cur, s, n, sel_eff, hy4_nsel, c.kv_stage, c.kv_sel);
                    else
                        k_kv_gather_direct_tp<<<std::min(hy4_nsel, 512), 96, 0, st>>>(
                            reinterpret_cast<const bf16*>(W.d_kvw_host), c.kv_cur, s, n, sel_eff, hy4_nsel, c.kv_stage,
                            c.kv_sel);
                } else if (g_kv_grp_dedup && s >= ITOPK) {
                    // Multi-token verify (s >= ITOPK): 4x smaller group-level dedup + 4-row contiguous PCIe burst gather!
                    const int tail_lo = (s / ICR) * ICR;
                    const int tail_cnt = (s + m) - tail_lo;
                    k_kv_dec_grp_clear<<<cdiv(KV_DEC_HT_SIZE, 256), 256, 0, st>>>(c.kv_ht_k, c.kv_stat);
                    k_kv_dec_grp_insert<<<cdiv(m * (IGTOPK - 1), 256), 256, 0, st>>>(
                        sel_eff, m, c.kv_ht_k, c.kv_ht_v, c.kv_uniq, c.kv_stat);
                    k_kv_dec_grp_remap<<<cdiv(m * ITOPK, 256), 256, 0, st>>>(
                        sel_eff, m, tail_lo, c.kv_ht_k, c.kv_ht_v, c.kv_stat, c.kv_sel);
                    if (E->kv_q8)
                        k_kv_dec_grp_gather_q8_tp<<<512, 288, 0, st>>>(
                            W.d_kvw_host, c.kv_cur, s, n, tail_lo, tail_cnt, c.kv_uniq, c.kv_stat, c.kv_stage);
                    else
                        k_kv_dec_grp_gather_tp<<<512, 288, 0, st>>>(
                            reinterpret_cast<const bf16*>(W.d_kvw_host), c.kv_cur, s, n, tail_lo, tail_cnt, c.kv_uniq,
                            c.kv_stat, c.kv_stage);
                } else {
                    const int total = m * ITOPK;
                    k_kv_dedup_clear<<<cdiv(KV_HT_SIZE, 256), 256, 0, st>>>(c.kv_ht_k, c.kv_stat);
                    k_kv_dedup_insert<<<cdiv(total, 256), 256, 0, st>>>(
                        sel_eff, total, c.kv_ht_k, c.kv_ht_v, c.kv_uniq, c.kv_stat, KV_STAGE_ROWS);
                    k_kv_dedup_remap<<<cdiv(total, 256), 256, 0, st>>>(
                        sel_eff, total, c.kv_ht_k, c.kv_ht_v, c.kv_sel);
                    if (E->kv_q8)
                        k_kv_gather_uniq_q8_tp<<<std::min(total, 512), 96, 0, st>>>(
                            W.d_kvw_host, c.kv_cur, s, n, c.kv_uniq, c.kv_stat, c.kv_stage);
                    else
                        k_kv_gather_uniq_tp<<<std::min(total, 512), 96, 0, st>>>(
                            reinterpret_cast<const bf16*>(W.d_kvw_host), c.kv_cur, s, n, c.kv_uniq, c.kv_stat,
                            c.kv_stage);
                }
                kvb_run = c.kv_stage;
                ckv_run = c.kv_stage;
                sel_run = c.kv_sel;
            }
            SubScoped _t_atd(sp_dc, st, dsa ? &g_sub.dc_dsa : &g_sub.dc_swa);
            static const bool g_tc_dec = !(getenv("HY4_TC_DEC") && atoi(getenv("HY4_TC_DEC")) == 0);
            if (g_tc_dec && E->o.attn_tc && m <= MAXR) {
                int sp_tc = nsplit;
                if (!use_sel) {
                    if (anh <= 8) {
                        const int mt = (m <= 2) ? 2 : 4;
                        const int n_mt = (int)cdiv((size_t)m, (size_t)mt);
                        const int nk_u = std::min(wlen_eff + mt - 1, att_pos0 + b0 + m);
                        const int nt_k = (nk_u + HY4_TC_TK - 1) / HY4_TC_TK;
                        sp_tc = std::clamp(std::min(nt_k, std::max(1, 82 / std::max(1, n_mt))), 1, 32);
                        if (mt == 2) {
                            k_attn_tc_dec<8, false, true><<<dim3(n_mt, 1, sp_tc), 128, HY4_TC_SMEM16, st>>>(
                                q, m, att_pos0 + b0, kvb_run, nullptr, 0, ITOPK, W.a_sink, o, sp_tc, c.part,
                                wlen_eff, kvm, anh);
                        } else {
                            k_attn_tc_dec<8, false, false><<<dim3(n_mt, 1, sp_tc), 256, HY4_TC_SMEM, st>>>(
                                q, m, att_pos0 + b0, kvb_run, nullptr, 0, ITOPK, W.a_sink, o, sp_tc, c.part,
                                wlen_eff, kvm, anh);
                        }
                    } else {
                        const int mt = (m == 1) ? 1 : 2;
                        const int n_mt = (int)cdiv((size_t)m, (size_t)mt);
                        const int n_hg = (int)cdiv((size_t)anh, 16);
                        const int nk_u = std::min(wlen_eff + mt - 1, att_pos0 + b0 + m);
                        const int nt_k = (nk_u + HY4_TC_TK - 1) / HY4_TC_TK;
                        sp_tc = std::clamp(std::min(nt_k, std::max(1, 82 / std::max(1, n_mt * n_hg))), 1, 32);
                        if (mt == 1) {
                            k_attn_tc_dec<16, false, true><<<dim3(n_mt, n_hg, sp_tc), 128, HY4_TC_SMEM16, st>>>(
                                q, m, att_pos0 + b0, kvb_run, nullptr, 0, ITOPK, W.a_sink, o, sp_tc, c.part,
                                wlen_eff, kvm, anh);
                        } else {
                            k_attn_tc_dec<16, false, false><<<dim3(n_mt, n_hg, sp_tc), 256, HY4_TC_SMEM, st>>>(
                                q, m, att_pos0 + b0, kvb_run, nullptr, 0, ITOPK, W.a_sink, o, sp_tc, c.part,
                                wlen_eff, kvm, anh);
                        }
                    }
                } else {
                    const int n_hg = (int)cdiv((size_t)anh, 16);
                    const int nt_k = (hy4_nsel + HY4_TC_TK - 1) / HY4_TC_TK;
                    sp_tc = std::clamp(std::min(nt_k, std::max(1, 82 / std::max(1, m * n_hg))), 1, 32);
                    k_attn_tc_dec<16, true, true><<<dim3(m, n_hg, sp_tc), 128, HY4_TC_SMEM16, st>>>(
                        q, m, att_pos0 + b0, ckv_run, sel_run, hy4_nsel, ITOPK, W.a_sink, o, sp_tc, c.part,
                        0, -1, anh);
                }
                if (sp_tc > 1)
                    k_attn_comb<<<dim3(m, anh), 256, 0, st>>>(c.part, sp_tc, W.a_sink, o, 0, 0, nullptr, nullptr, nullptr, anh);
            } else {
                const unsigned nhg = cdiv((size_t)anh, AT_HG);
                const auto kern = ((long long)nsplit * AT_KT >= nk_a) ? k_attn_s : k_attn;
                kern<<<dim3(m, nhg, nsplit), 256, AT_SMEM, st>>>(
                    q, att_pos0 + b0, kvb_run, ckv_run, sel_run, hy4_nsel, ITOPK, W.a_sink, o,
                    nsplit, c.part, 0, -1, wlen_eff, 0, kvm, nullptr, nullptr, nullptr, anh);
                if (nsplit > 1)
                    k_attn_comb<<<dim3(m, anh), 256, 0, st>>>(c.part, nsplit, W.a_sink, o, 0, 0, nullptr, nullptr, nullptr, anh);
            }
        }

        if (skip_post) continue;

        // Per-head V projection (fused 16B GEMV on decode, strided batched cuBLAS on prefill), gate, local o_proj
        if (m <= MAXR) {
            const unsigned nb_wv = cdiv((size_t)anh * VD, 8);
            switch (m) {
                case 1: k_wv_gemv_bf16<1><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 2: k_wv_gemv_bf16<2><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 3: k_wv_gemv_bf16<3><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 4: k_wv_gemv_bf16<4><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 5: k_wv_gemv_bf16<5><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 6: k_wv_gemv_bf16<6><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 7: k_wv_gemv_bf16<7><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                default: k_wv_gemv_bf16<8><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
            }
        } else {
            SubScoped _t_wv(sp_pf, st, &g_sub.pf_wv);
            bf16* ob = (bf16*)q;
            k_to_bf16s<<<cdiv((size_t)m * anh * HD, 256), 256, 0, st>>>(o, anh * HD, m, anh * HD, ob, anh * HD);
            const float one = 1.f, zero = 0.f;
            DCHECK(cublasGemmStridedBatchedEx(
                       c.blas, CUBLAS_OP_T, CUBLAS_OP_N, VD, m, HD, &one, W.a_wv, CUDA_R_16BF, HD, (long long)VD * HD,
                       ob, CUDA_R_16BF, anh * HD, HD, &zero, v, CUDA_R_32F, anh * VD, VD, anh,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
                   "hy4-tp kv_b V layer %d rank %d", l, rank);
        }
        float* g = o;
        if (m <= MAXR) {
            lin32_pre(c, E->q8_h16, W.a_wgate, anh * VD, D, c.x, D,
                      E->q8_h16 ? nullptr : c.x_bf16, E->q8_h16 ? c.x_xh : nullptr, m, g, anh * VD, st);
            if (W.a_wo.is_w8()) {
                k_gate_mul_conv<<<cdiv((size_t)m * anh * VD, 256), 256, 0, st>>>(
                    v, g, m, anh * VD, anh * VD, E->q8_h16 ? nullptr : c.w8_x1, E->q8_h16 ? c.w8_xh1 : nullptr);
                lin32_pre(c, E->q8_h16, W.a_wo, D, anh * VD, v, anh * VD,
                          E->q8_h16 ? nullptr : c.w8_x1, E->q8_h16 ? c.w8_xh1 : nullptr, m, c.ao, D, st);
            } else {
                k_gate_mul<<<cdiv((size_t)m * anh * VD, 256), 256, 0, st>>>(v, g, m, anh * VD, anh * VD);
                lin32(c, W.a_wo, D, anh * VD, v, anh * VD, m, c.ao, D);
            }
        } else {
            SubScoped _t_wgwo(sp_pf, st, &g_sub.pf_wgwo);
            lin32(c, W.a_wgate, anh * VD, D, c.x + (size_t)b0 * D, D, m, g, anh * VD);
            k_gate_mul<<<cdiv((size_t)m * anh * VD, 256), 256, 0, st>>>(v, g, m, anh * VD, anh * VD);
            lin32(c, W.a_wo, D, anh * VD, v, anh * VD, m, c.ao + (size_t)b0 * D, D);
        }
    }

    if (big_used_ring && !E->pf_use_lookahead) {
        DCK(cudaEventRecord(c.pfs_free[pfs_buf_id], st));
    }

    if (skip_post) return;

    // 4. AllReduce partial o_proj across all ranks (W.a_onorm is fused into k_ihc_post_norm* in step_layer.cuh!)
    if (rank == 0 && n == 1 && g_prof.on) g_prof.rec(l, 2, st);
    {
        SubScoped _t_ar(sp_pf, st, &g_sub.pf_ar_a);
        E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
    }
}

static void dense_mlp_rank(Engine* E, int rank, int l, int n) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const int d_inter = c.rp.d_inter;
    const int SQ = std::min(ATT_SQ, E->o.chunk);
    for (int b0 = 0; b0 < n; b0 += SQ) {
        const int m = std::min(SQ, n - b0);
        if (W.m_d_gu.valid()) {
            bf16* hb = reinterpret_cast<bf16*>(c.phase);
            if (m <= MAXR) {
                const size_t xh_off = (((size_t)m * d_inter * 2) + 255) & ~(size_t)255;
                __half* hxh = E->q8_h16 ? reinterpret_cast<__half*>(c.phase + xh_off) : nullptr;
                lin32_pre(c, E->q8_h16, W.m_d_gu, 2 * d_inter, D, c.x, D,
                          E->q8_h16 ? nullptr : c.x_bf16, E->q8_h16 ? c.x_xh : nullptr,
                          m, reinterpret_cast<float*>(hb), d_inter, st, hxh, d_inter);
                lin32_pre(c, E->q8_h16, W.m_d_down, D, d_inter, nullptr, d_inter,
                          E->q8_h16 ? nullptr : hb, hxh, m, c.ao, D, st);
            } else {
                lin32_pre(c, false, W.m_d_gu, 2 * d_inter, D, c.x + (size_t)b0 * D, D,
                          nullptr, nullptr, m, reinterpret_cast<float*>(hb), d_inter, st);
                lin32_pre(c, false, W.m_d_down, D, d_inter, nullptr, d_inter,
                          hb, nullptr, m, c.ao + (size_t)b0 * D, D, st);
            }
        } else {
            float* H = (float*)c.phase;
            float* h = H + (size_t)m * 2 * d_inter;
            lin32_pre(c, E->q8_h16, W.m_d_gate, d_inter, D, c.x + (size_t)b0 * D, D,
                      (m <= MAXR && !E->q8_h16) ? c.x_bf16 : nullptr,
                      (m <= MAXR && E->q8_h16) ? c.x_xh : nullptr, m, H, 2 * d_inter, st);
            lin32_pre(c, E->q8_h16, W.m_d_up, d_inter, D, c.x + (size_t)b0 * D, D,
                      (m <= MAXR && !E->q8_h16) ? c.x_bf16 : nullptr,
                      (m <= MAXR && E->q8_h16) ? c.x_xh : nullptr, m, H + d_inter, 2 * d_inter, st);
            k_glu_rows<<<cdiv((size_t)m * d_inter, 256), 256, 0, st>>>(H, c.ones, m, h, NO_CLAMP, d_inter);
            lin32_pre(c, E->q8_h16, W.m_d_down, D, d_inter, h, d_inter, nullptr, nullptr, m, c.ao + (size_t)b0 * D, D, st);
        }
    }
    if (n == 1 && g_prof.on) {
        if (rank == 0) g_prof.rec(l, 4, st);
        g_prof.rec_moe(rank, l, 1, st);
    }
    E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
}

