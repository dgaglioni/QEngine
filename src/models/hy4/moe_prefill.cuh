// ---------------------------------------------------------------- MoE prefill & decode (per rank)

static void moe_prefill_rank(Engine* E, int rank, int l, int n) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const int e_inter = c.rp.e_inter;
    const int sh_inter = c.rp.sh_inter;
    const size_t slb = c.rp.sl_bytes;
    const bool use_grouped = !E->pf_legacy && (E->all_vram || E->pf_use_pfs);
    static const bool g_pf_moe_i8 = !(getenv("HY4_PF_MOE_I8") && atoi(getenv("HY4_PF_MOE_I8")) == 0);
    static const bool pf_grouped_only = !(getenv("HY4_PF_GROUPED_ONLY") && atoi(getenv("HY4_PF_GROUPED_ONLY")) == 0);
    const bool use_pf_i8 = use_grouped && g_pf_moe_i8 && pf_grouped_only && ((e_inter & 63) == 0);
    const bool do_pf_hybrid = E->pf_hybrid && use_grouped && !E->all_vram && E->cpu_lane_on &&
                              n >= 128 && E->pf_cpu_max_m > 0;
    const bool sp_pf = g_sub.on && rank == 0;

    // 1. Rank 0 computes router in FP32 and async-D2Hs ids/weights; all ranks overlap xl_down + shared expert
    if (rank == 0) {
        SubScoped _t_mg(sp_pf, st, &g_sub.pf_mgate);
        float* logits = (float*)c.phase;
        lin32(c, W.m_gate, NE, D, c.x, D, n, logits, NE, nullptr, true);
        k_route<<<cdiv((size_t)n * 32, 256), 256, 0, st>>>(logits, W.m_gate_b, n, c.rows, c.rwt);
        DCK(cudaMemcpyAsync(E->h_pids, c.rows, (size_t)n * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaMemcpyAsync(E->h_rw, c.rwt, (size_t)n * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaEventRecord(c.ev_s0, st));
    }

    // Carve phase buffers cleanly after router logits are consumed (stream-ordered behind k_route)
    char* p = c.phase;
    auto align256 = [](char* q) -> char* { return (char*)(((uintptr_t)q + 255) & ~(uintptr_t)255); };
    float* aol = nullptr;
    float* Yq8 = nullptr;
    float* H = nullptr;
    float* hf = nullptr;
    bf16* hq = nullptr;
    bf16* xl = nullptr;
    bf16* pf_act = nullptr;
    int8_t* xl_q = nullptr;
    float* xl_sc = nullptr;
    int8_t* pf_act_q = nullptr;
    float* pf_act_sc = nullptr;

    if (use_pf_i8) {
        aol   = (float*)p;                                    p = align256(p + (size_t)n * ELAT * 4);
        xl_q  = (int8_t*)p;                                   p = align256(p + (size_t)n * ELAT);
        xl_sc = (float*)p;                                    p = align256(p + (size_t)n * (ELAT >> 7) * 4 * 4);
        char* tail_p = p;
        // Phase A scratch (xl_down + shared expert) overlaps Phase B scratch (pf_act_q + pf_act_sc) cleanly on stream `st`
        Yq8 = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * ELAT * 4);
        H   = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * 2 * sh_inter * 4);
        hf  = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * sh_inter * 4);
        DCHECK(tail_p <= c.phase + c.phase_bytes, "moe_prefill i8 phaseA overflow layer %d n %d", l, n);
        pf_act_q  = (int8_t*)p;                               p = align256(p + (size_t)n * TOPK * e_inter);
        pf_act_sc = (float*)p;                                p = align256(p + (size_t)n * TOPK * (e_inter >> 7) * 4 * 4);
        DCHECK(p <= c.phase + c.phase_bytes, "moe_prefill i8 phaseB overflow layer %d n %d", l, n);
    } else if (use_grouped) {
        aol = (float*)p;                                      p = align256(p + (size_t)n * ELAT * 4);
        xl  = (bf16*)p;                                       p = align256(p + (size_t)n * ELAT * 2);
        char* tail_p = p;
        // Phase A scratch (xl_down + shared expert) overlaps Phase B scratch (pf_act) cleanly on stream `st`
        Yq8 = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * ELAT * 4);
        H   = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * 2 * sh_inter * 4);
        hf  = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * sh_inter * 4);
        DCHECK(tail_p <= c.phase + c.phase_bytes, "moe_prefill grp phaseA overflow layer %d n %d", l, n);
        pf_act = (bf16*)p;
        DCHECK(align256((char*)(pf_act + (size_t)n * TOPK * e_inter)) <= c.phase + c.phase_bytes,
               "moe_prefill grp phaseB overflow layer %d n %d", l, n);
    } else {
        aol = (float*)p;                                      p = align256(p + (size_t)n * ELAT * 4);
        Yq8 = (float*)p;                                      p = align256(p + (size_t)n * ELAT * 4);
        H   = (float*)p;                                      p = align256(p + (size_t)n * 2 * e_inter * 4);
        hf  = (float*)p;                                      p = align256(p + (size_t)n * e_inter * 4);
        hq  = (bf16*)p;                                       p = align256(p + (size_t)n * e_inter * 2);
        xl  = (bf16*)p;                                       p = align256(p + (size_t)n * ELAT * 2);
        DCHECK(p <= c.phase + c.phase_bytes, "moe_prefill phase overflow layer %d n %d", l, n);
    }

    // Latent down projection (D -> ELAT) + direct INT8 or BF16 conversion + zero routed accumulator
    {
        SubScoped _t_xsh(sp_pf, st, &g_sub.pf_mxlsh);
        lin32(c, W.m_xl_down, ELAT, D, c.x, D, n, Yq8, ELAT);
        if (use_pf_i8) {
            k_hy4_pf_xl_to_i8<<<n, 96, 0, st>>>(Yq8, ELAT, xl_q, xl_sc);
            if (do_pf_hybrid && rank == 0) {
                k_to_bf16s<<<cdiv((size_t)n * ELAT, 256), 256, 0, st>>>(Yq8, ELAT, n, ELAT, c.xb, ELAT);
            }
        } else {
            k_to_bf16s<<<cdiv((size_t)n * ELAT, 256), 256, 0, st>>>(Yq8, ELAT, n, ELAT, xl, ELAT);
        }
        if (do_pf_hybrid && rank == 0) {
            if (!E->h_pf_xl) {
                DCK(cudaHostAlloc(&E->h_pf_xl, (size_t)E->o.chunk * ELAT * 2, cudaHostAllocPortable));
                DCK(cudaHostAlloc(&E->h_pf_aol, (size_t)E->o.chunk * ELAT * 4, cudaHostAllocPortable));
            }
            const bf16* src_xl = use_pf_i8 ? c.xb : xl;
            DCK(cudaMemcpyAsync(E->h_pf_xl, src_xl, (size_t)n * ELAT * 2, cudaMemcpyDeviceToHost, st));
            DCK(cudaEventRecord(c.ev_xl_ready, st));
        }
        DCK(cudaMemsetAsync(aol, 0, (size_t)n * ELAT * 4, st));

        // Sharded shared expert partial -> c.ao [n][D]
        if (W.m_sh_gu.valid()) {
            bf16* sh_bf = reinterpret_cast<bf16*>(H);
            lin32_pre(c, false, W.m_sh_gu, 2 * sh_inter, D, c.x, D, nullptr, nullptr, n,
                      reinterpret_cast<float*>(sh_bf), sh_inter, st);
            lin32_pre(c, false, W.m_sh_down, D, sh_inter, nullptr, sh_inter, sh_bf, nullptr, n, c.ao, D, st);
        } else {
            lin32(c, W.m_sh_gate, sh_inter, D, c.x, D, n, H, 2 * sh_inter);
            lin32(c, W.m_sh_up, sh_inter, D, c.x, D, n, H + sh_inter, 2 * sh_inter);
            k_glu_rows<<<cdiv((size_t)n * sh_inter, 256), 256, 0, st>>>(H, c.ones, n, hf, NO_CLAMP, sh_inter);
            lin32(c, W.m_sh_down, D, sh_inter, hf, sh_inter, n, c.ao, D);
        }
    }

    // 2. Rank 0 waits only on router D2H event (overlapping CPU histogram/sort with GPU xl_down + shared expert!)
    if (rank == 0) {
        clk::time_point ts0 = sp_pf ? clk::now() : clk::time_point{};
        DCK(cudaEventSynchronize(c.ev_s0));
        DynLayer& D_ = E->dyn[l];
        E->pf_cnt.assign(NE, 0);
        for (int i = 0; i < n * TOPK; i++) E->pf_cnt[E->h_pids[i]]++;
        for (int e = 0; e < NE; e++) E->pf_prompt_cnt[l][e] += (uint64_t)E->pf_cnt[e];
        if (!E->route_dump_path.empty()) {
            for (int e = 0; e < NE; e++) E->route_cnt[l][e] += (uint64_t)E->pf_cnt[e];
            if (l == 1) E->route_toks += (uint64_t)n;
        }

        if (E->o.dyn && !E->all_vram && !D_.score.empty()) {
            const int t = E->dyn_clock;
            const float rate = n >= 64 ? 64.f / (float)n : 1.f;
            for (int e = 0; e < NE; e++) {
                if (E->pf_cnt[e]) {
                    const float dt = (float)(t - D_.score_t[e]);
                    const float add = rate * (float)E->pf_cnt[e];
                    D_.score[e] = D_.score[e] * powf(E->o.dyn_decay, dt) + add;
                    if (!D_.score_fast.empty()) {
                        D_.score_fast[e] = D_.score_fast[e] * powf(0.85f, dt) + add;
                        D_.score_slow[e] = D_.score_slow[e] * powf(0.96f, dt) + add;
                    }
                    D_.score_t[e] = t;
                }
            }
        }

        E->pf_order.clear();
        for (int e = 0; e < NE; e++)
            if (E->pf_cnt[e]) E->pf_order.push_back(e);

        // Warm seeding targets permanent dynamic slots ONLY when pfs_ring is active,
        // and always skips borrowed pf_ws slots and unmapped VMM tail slots.
        E->pf_seed_slot.assign(NE, -1);
        const int seed_hi = E->pf_use_pfs ? D_.base_slots : D_.nslots;
        if (E->o.dyn && !E->all_vram && D_.n_static < seed_hi) {
            const int t = E->dyn_clock;
            auto sc_e = [&](int e) { return D_.score[e] * powf(E->o.dyn_decay, (float)(t - D_.score_t[e])); };
            std::vector<int> freev, cs;
            for (int j = D_.n_static; j < seed_hi; j++)
                if (slot_usable_for_cache(E, D_.slot_ids[j]) && D_.dyn_e[j] < 0 && D_.pend_e[j] < 0) freev.push_back(j);
            for (int e = 0; e < NE; e++)
                if (E->pf_cnt[e] && D_.h_dslot[e] < 0) cs.push_back(e);
            std::sort(cs.begin(), cs.end(), [&](int a, int b) {
                return E->pf_cnt[a] != E->pf_cnt[b] ? E->pf_cnt[a] > E->pf_cnt[b] : a < b;
            });
            const size_t nfree = std::min(freev.size(), cs.size());
            for (size_t i = 0; i < nfree; i++) E->pf_seed_slot[cs[i]] = freev[i];

            if (n >= 64 && E->o.dyn_window >= 0 && nfree < cs.size()) {
                std::vector<int> rem(cs.begin() + nfree, cs.end());
                std::sort(rem.begin(), rem.end(), [&](int a, int b) {
                    const float sa = sc_e(a), sb = sc_e(b);
                    return sa != sb ? sa > sb : (E->pf_cnt[a] != E->pf_cnt[b] ? E->pf_cnt[a] > E->pf_cnt[b] : a < b);
                });
                std::vector<int> victs;
                for (int j = D_.n_static; j < seed_hi; j++)
                    if (slot_usable_for_cache(E, D_.slot_ids[j]) && D_.dyn_e[j] >= 0 && D_.pend_e[j] < 0) victs.push_back(j);
                std::sort(victs.begin(), victs.end(), [&](int a, int b) {
                    const float sa = sc_e(D_.dyn_e[a]), sb = sc_e(D_.dyn_e[b]);
                    return sa != sb ? sa < sb : a < b;
                });
                std::vector<char> vused(victs.size(), 0);
                for (int e : rem) {
                    if (E->pf_cnt[e] < 2) continue;
                    const float se = sc_e(e);
                    for (size_t vi = 0; vi < victs.size(); vi++) {
                        if (vused[vi]) continue;
                        const int j = victs[vi];
                        const int ve = D_.dyn_e[j];
                        if (se <= sc_e(ve) + 0.5f) break;
                        if (!use_grouped && E->pf_cnt[ve] > 0 && ve > e) continue;  // legacy ascending-order stream safety
                        E->pf_seed_slot[e] = j;
                        vused[vi] = 1;
                        break;
                    }
                }
            }
        }

        E->pf_base.assign(NE, 0);
        int acc = 0;
        for (int e : E->pf_order) {
            E->pf_base[e] = acc;
            acc += E->pf_cnt[e];
        }
        E->pf_acc = acc;
        std::vector<int> fill(NE, 0);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < TOPK; k++) {
                const int e = E->h_pids[i * TOPK + k];
                const int p_idx = E->pf_base[e] + fill[e]++;
                E->h_rows[p_idx] = i;
                E->h_wts[p_idx] = E->h_rw[i * TOPK + k];
            }
        }
        if (sp_pf) g_sub.pf_msort += ms_since(ts0);
    }
    E->comm.bar.wait(rank);

    // 3. Every rank executes its 1/N expert slices (SM copy bypasses H2D DMA queue behind pfs_copy_layer!)
    const DynLayer& D_ro = E->dyn[l];
    std::vector<int> seeded_e;
    hy4_sm_h2d(c.d_h_rows, c.rows, (size_t)E->pf_acc * 4, st);
    hy4_sm_h2d(c.d_h_wts, c.rwt, (size_t)E->pf_acc * 4, st);

    if (use_grouped) {
        static const int pf_gemm_min_m = [] {
            const char* s = getenv("HY4_PF_GEMM_MIN_M");
            return (s && *s) ? std::max(1, atoi(s)) : 33;
        }();
        const int job_tile_rows = use_pf_i8 ? PF_I8_TB : PF_TILE_ROWS;
        const int buf = l & 1;
        // Start on-demand cold copy on c.cp BEFORE launching VRAM-resident experts so PCIe DMA overlaps compute!
        if (!E->all_vram && E->pf_use_pfs && !E->pf_use_lookahead) {
            pfs_copy_ondemand(E, rank, l);
        }

        const uint8_t* const pfs_base =
            (!E->all_vram && E->pf_use_pfs) ? c.pfs_buf(buf, E->base_slots_total, E->pfs_cap) : nullptr;
        auto resolve_slab = [&](int e) -> const char* {
            const int res_gslot = D_ro.h_dslot[e];
            if (res_gslot >= 0) return (const char*)(c.dpool + (size_t)res_gslot * slb);
            const int ps = pfs_base ? c.pfs_map[buf][e] : -1;
            if (ps >= 0) return (const char*)(pfs_base + (size_t)ps * slb);
            return W.d_arena + (size_t)D_ro.h_cold_idx[e] * slb;
        };

        // [hy4-opt] Split grouped jobs into VRAM-resident [0..n_res_jobs) and cold [n_res_jobs..n_jobs):
        // launch resident experts IMMEDIATELY BEFORE waiting on c.pfs_rdy[buf] so PCIe cold H2D overlaps 100%!
        // When HY4_PF_HYBRID=1, partition small-m cold experts (m <= pf_cpu_max_m) to Hy4CpuLane in parallel!
        std::vector<PrefillColdExp> cpu_pf_exps;
        uint8_t is_cpu_exp[NE] = {};
        if (do_pf_hybrid) {
            int n_cold_tot = 0;
            for (int e : E->pf_order) if (D_ro.h_dslot[e] < 0) n_cold_tot++;
            const int max_cpu_exps = std::min(CPU_PF_MAX_EXPS, (n_cold_tot * 2) / 5);
            if (max_cpu_exps > 0) {
                cpu_pf_exps.reserve(max_cpu_exps);
                for (int e : E->pf_order) {
                    if ((int)cpu_pf_exps.size() >= max_cpu_exps) break;
                    if (D_ro.h_dslot[e] >= 0) continue;
                    const int m = E->pf_cnt[e];
                    if (m <= 0 || m > E->pf_cpu_max_m || m > CPU_PF_MAX_M) continue;
                    if (E->pf_seed_slot[e] >= 0) continue;  // keep warm-seeded experts on GPU path
                    is_cpu_exp[e] = 1;
                    if (rank == 0) {
                        PrefillColdExp pe{};
                        pe.e = e;
                        pe.m = m;
                        const int base = E->pf_base[e];
                        for (int k = 0; k < m; k++) {
                            pe.rows[k] = E->h_rows[base + k];
                            pe.wts[k] = E->h_wts[base + k];
                        }
                        cpu_pf_exps.push_back(pe);
                    }
                }
            }
        }
        const bool ran_cpu_pf = (rank == 0 && !cpu_pf_exps.empty());

        PfMoeJob* const hj = c.h_pf_jobs + (size_t)(l - 1) * (size_t)c.pf_jobs_cap;
        int n_res_jobs = 0, n_jobs = 0;
        std::vector<int> big_exps;
        if (!pf_grouped_only) big_exps.reserve(E->pf_order.size());
        for (int pass = 0; pass < 2; pass++) {
            for (int e : E->pf_order) {
                const bool is_res = (D_ro.h_dslot[e] >= 0);
                if ((pass == 0) != is_res) continue;
                if (!is_res && is_cpu_exp[e]) continue;
                const int m = E->pf_cnt[e];
                if (!pf_grouped_only && m >= pf_gemm_min_m) {
                    big_exps.push_back(e);
                    continue;
                }
                const char* wb = resolve_slab(e);
                const int base = E->pf_base[e];
                for (int off = 0; off < m; off += job_tile_rows) {
                    DCHECK(n_jobs < c.pf_jobs_cap, "moe_prefill: pf_jobs_cap overflow (%d >= %d)", n_jobs, c.pf_jobs_cap);
                    hj[n_jobs++] = PfMoeJob{wb, base + off, std::min(job_tile_rows, m - off)};
                }
            }
            if (pass == 0) n_res_jobs = n_jobs;
        }
        const int n_cold_jobs = n_jobs - n_res_jobs;

        if (n_jobs > 0) {
            const PfMoeJob* d_hj = c.d_h_pf_jobs + (size_t)(l - 1) * (size_t)c.pf_jobs_cap;
            hy4_sm_h2d(d_hj, c.d_pf_jobs, (size_t)n_jobs * sizeof(PfMoeJob), st);
        }
        if (n_res_jobs > 0) {
            SubScoped _t_res(sp_pf, st, &g_sub.pf_pres);
            if (use_pf_i8) {
                k_hy4_pf_gu_i8_tp<<<dim3(e_inter / 64, n_res_jobs), 256, 0, st>>>(
                    c.d_pf_jobs, n_res_jobs, c.rows, c.rwt, e_inter, c.rp.sl_gu_s, xl_q, xl_sc, pf_act_q, pf_act_sc);
                launch_hy4_pf_dn_i8_tp(c.rp.e_ng, n_res_jobs, c.d_pf_jobs, c.rows,
                                       c.rp.sl_dn_q, c.rp.sl_dn_s, pf_act_q, pf_act_sc, aol, st);
            } else {
                k_hy4_pf_gu_q8_tp<<<dim3(e_inter / 8, n_res_jobs), 128, 0, st>>>(
                    c.d_pf_jobs, n_res_jobs, c.rows, c.rwt, e_inter, c.rp.sl_gu_s, xl, pf_act);
                launch_hy4_pf_dn_q8_tp(c.rp.e_ng, n_res_jobs, c.d_pf_jobs, c.rows,
                                       c.rp.sl_dn_q, c.rp.sl_dn_s, pf_act, aol, st);
            }
        }
        if (!E->all_vram && E->pf_use_pfs) {
            SubScoped _t_pw(sp_pf, st, &g_sub.pf_pwait);
            DCK(cudaStreamWaitEvent(st, c.pfs_rdy[buf], 0));
        }
        if (n_cold_jobs > 0) {
            SubScoped _t_cld(sp_pf, st, &g_sub.pf_pcold);
            const PfMoeJob* cold_jobs = c.d_pf_jobs + n_res_jobs;
            if (use_pf_i8) {
                k_hy4_pf_gu_i8_tp<<<dim3(e_inter / 64, n_cold_jobs), 256, 0, st>>>(
                    cold_jobs, n_cold_jobs, c.rows, c.rwt, e_inter, c.rp.sl_gu_s, xl_q, xl_sc, pf_act_q, pf_act_sc);
                launch_hy4_pf_dn_i8_tp(c.rp.e_ng, n_cold_jobs, cold_jobs, c.rows,
                                       c.rp.sl_dn_q, c.rp.sl_dn_s, pf_act_q, pf_act_sc, aol, st);
            } else {
                k_hy4_pf_gu_q8_tp<<<dim3(e_inter / 8, n_cold_jobs), 128, 0, st>>>(
                    cold_jobs, n_cold_jobs, c.rows, c.rwt, e_inter, c.rp.sl_gu_s, xl, pf_act);
                launch_hy4_pf_dn_q8_tp(c.rp.e_ng, n_cold_jobs, cold_jobs, c.rows,
                                       c.rp.sl_dn_q, c.rp.sl_dn_s, pf_act, aol, st);
            }
        }
        if (ran_cpu_pf) {
            DCK(cudaEventSynchronize(c.ev_xl_ready));
            memset(E->h_pf_aol, 0, (size_t)n * ELAT * sizeof(float));
            auto tc0 = clk::now();
            E->cpu_lane.run_prefill_cold(n, cpu_pf_exps.data(), (int)cpu_pf_exps.size(),
                                         E->h_pf_xl, E->cpu_slices[l], E->plan.ngpu, E->h_pf_aol);
            const double cpu_ms = ms_since(tc0);
            auto tg0 = clk::now();
            // Reuse Yq8 in c.phase (dead after Phase A/B MoE kernels on stream `st`; 0 permanent VRAM, OOM-proof)
            DCK(cudaMemcpyAsync(Yq8, E->h_pf_aol, (size_t)n * ELAT * 4, cudaMemcpyHostToDevice, st));
            k_add4<<<cdiv((size_t)n * ELAT / 4, 256), 256, 0, st>>>(
                (float4*)aol, (const float4*)Yq8, (size_t)n * ELAT / 4);
            if (E->pf_adapt) {
                DCK(cudaStreamSynchronize(st));
                const double tail_gpu_ms = ms_since(tg0);
                // Closed-loop balance: if CPU finished well ahead of GPU (tail_gpu_ms > cpu_ms * 0.35), grow pf_cpu_max_m;
                // if GPU was already idle waiting on CPU (tail_gpu_ms < 0.15 * cpu_ms), shrink pf_cpu_max_m.
                if (tail_gpu_ms > cpu_ms * 0.35 && E->pf_cpu_max_m < std::min(16, CPU_PF_MAX_M))
                    E->pf_cpu_max_m++;
                else if (tail_gpu_ms < cpu_ms * 0.10 && E->pf_cpu_max_m > 1)
                    E->pf_cpu_max_m--;
            }
        }

        if (!big_exps.empty()) {
            // pf_act is now dead on stream `st`; reuse c.phase after xl for high-AI gemm_w4 per-expert scratch
            int max_m = 0;
            for (int e : big_exps) max_m = std::max(max_m, E->pf_cnt[e]);
            char* bp = align256((char*)(xl + (size_t)n * ELAT));
            float* b_Yq8 = (float*)bp; bp = align256(bp + (size_t)max_m * ELAT * 4);
            float* b_H   = (float*)bp; bp = align256(bp + (size_t)max_m * 2 * e_inter * 4);
            float* b_hf  = (float*)bp; bp = align256(bp + (size_t)max_m * e_inter * 4);
            bf16*  b_hq  = (bf16*)bp;  bp = align256(bp + (size_t)max_m * e_inter * 2);
            DCHECK(bp <= c.phase + c.phase_bytes, "moe_prefill big_exps phase overflow layer %d max_m %d", l, max_m);

            xq8_run_on_dev(c.dev, [&] {
                for (int e : big_exps) {
                    const int m = E->pf_cnt[e];
                    const int* rws = c.rows + E->pf_base[e];
                    const float* wt = c.rwt + E->pf_base[e];
                    const char* wb = resolve_slab(e);
                    k_gather_bf16<<<cdiv((size_t)m * ELAT / 8, 256), 256, 0, st>>>(xl, ELAT, rws, m, c.xb);
                    xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, false,
                                   c.xb, ELAT, b_H, 2 * e_inter, m, st, true, true);
                    k_glu_rows_tiled<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(b_H, wt, m, b_hf, CLAMP, e_inter);
                    k_to_bf16s<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(b_hf, e_inter, m, e_inter, b_hq, e_inter);
                    xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, true,
                                   b_hq, e_inter, b_Yq8, ELAT, m, st, true, true);
                    k_scatter_add<<<cdiv((size_t)m * ELAT, 256), 256, 0, st>>>(b_Yq8, rws, m, aol, ELAT);
                }
            });
        }

        // Zero-PCIe D2D warm seeding from pfs_ring[buf] into permanent base_dyn slots (all reads of c.dpool done!)
        if (!E->all_vram && pfs_base && E->o.dyn) {
            for (int e : E->pf_order) {
                const int sj = E->pf_seed_slot[e];
                if (sj < 0) continue;
                const int ps = c.pfs_map[buf][e];
                if (ps < 0) continue;
                const int gslot = D_ro.slot_ids[sj];
                const int ve = D_ro.dyn_e[sj];
                DCK(cudaMemcpyAsync(c.dpool + (size_t)gslot * slb, pfs_base + (size_t)ps * slb, slb,
                                    cudaMemcpyDeviceToDevice, st));
                if (ve >= 0) k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, ve, -1);
                k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, e, gslot);
                if (rank == 0) seeded_e.push_back(e);
            }
        }

        if (!E->all_vram && E->pf_use_pfs) {
            DCK(cudaEventRecord(c.pfs_free[buf], st));
            // When SM-based P2P AllReduce is active (zero copy-engine usage), launch next lookahead H2D
            // immediately so it overlaps m_xl_up + AllReduce; when DMA/Host AR is used, defer to after AR!
            if (E->pf_use_lookahead && E->comm.p2p_pf_sm && l + 2 < NL) pfs_copy_layer(E, rank, l + 2);
        }
    } else {
        // Legacy per-expert 3-slot pipelined H2D staging loop (HY4_PREFILL_LEGACY=1 or pfs_cap == 0)
        std::vector<int> cold_list;
        cold_list.reserve(E->pf_order.size());
        for (int e : E->pf_order)
            if (D_ro.h_dslot[e] < 0) cold_list.push_back(e);
        const int nc = (int)cold_list.size();

        auto enqueue_cold = [&](int ci) {
            const int e = cold_list[ci];
            const int cidx = D_ro.h_cold_idx[e];
            const int slot = ci % NST;
            DCK(cudaStreamWaitEvent(c.cp, c.st_free[slot], 0));
            DCK(cudaMemcpyAsync(c.stage[slot], W.h_arena + (size_t)cidx * slb, slb, cudaMemcpyHostToDevice, c.cp));
            DCK(cudaEventRecord(c.st_rdy[slot], c.cp));
        };
        for (int ci = 0; ci < std::min(NST, nc); ci++) enqueue_cold(ci);

        uint8_t* const pbase = E->total_pool_slots > 0 ? c.dpool : nullptr;
        int cold_cursor = 0;
        for (int e : E->pf_order) {
            const int m = E->pf_cnt[e];
            const int* rws = c.rows + E->pf_base[e];
            const float* wt = c.rwt + E->pf_base[e];
            const int res_gslot = D_ro.h_dslot[e];
            int ci = -1;
            const char* wb = nullptr;

            if (res_gslot >= 0) {
                wb = (const char*)(pbase + (size_t)res_gslot * slb);
            } else {
                ci = cold_cursor++;
                const int slot = ci % NST;
                DCK(cudaStreamWaitEvent(st, c.st_rdy[slot], 0));
                wb = (const char*)c.stage[slot];
                const int sj = E->pf_seed_slot[e];
                if (sj >= 0) {
                    const int gslot = D_ro.slot_ids[sj];
                    const int ve = D_ro.dyn_e[sj];
                    DCK(cudaMemcpyAsync(pbase + (size_t)gslot * slb, wb, slb, cudaMemcpyDeviceToDevice, st));
                    if (ve >= 0) k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, ve, -1);
                    k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, e, gslot);
                    if (rank == 0) seeded_e.push_back(e);
                }
            }

            k_gather_bf16<<<cdiv((size_t)m * ELAT / 8, 256), 256, 0, st>>>(xl, ELAT, rws, m, c.xb);
            xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, false, c.xb, ELAT, H, 2 * e_inter, m, st);
            k_glu_rows_tiled<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(H, wt, m, hf, CLAMP, e_inter);
            k_to_bf16s<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(hf, e_inter, m, e_inter, hq, e_inter);
            xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, true, hq, e_inter, Yq8, ELAT, m, st);

            if (ci >= 0) {
                DCK(cudaEventRecord(c.st_free[ci % NST], st));
                if (ci + NST < nc) enqueue_cold(ci + NST);
            }
            k_scatter_add<<<cdiv((size_t)m * ELAT, 256), 256, 0, st>>>(Yq8, rws, m, aol, ELAT);
        }
    }

    // 4. Latent up projection (ELAT -> D) + add to local shared expert partial -> 1 SINGLE AllReduce!
    //    (W.m_cnorm is fused into k_ihc_post_norm_pf in step_layer.cuh!)
    {
        SubScoped _t_up(sp_pf, st, &g_sub.pf_mup);
        float* up = (float*)align256((char*)(aol + (size_t)n * ELAT));
        lin32(c, W.m_xl_up, D, ELAT, aol, ELAT, n, up, D);
        k_add4<<<cdiv((size_t)n * D / 4, 256), 256, 0, st>>>((float4*)c.ao, (const float4*)up, (size_t)n * D / 4);
    }
    {
        SubScoped _t_arm(sp_pf, st, &g_sub.pf_ar_m);
        E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
    }
    if (use_grouped && !E->all_vram && E->pf_use_pfs && E->pf_use_lookahead && !E->comm.p2p_pf_sm && l + 2 < NL) {
        pfs_copy_layer(E, rank, l + 2);
    }

    // 5. Commit host-side seeding state on Rank 0 after all ranks finished reading D_ro
    //    Uses `seeded_e` captured before pfs_copy_layer(l + 2) reuses c.pfs_map[buf].
    E->comm.bar.wait(rank);
    if (rank == 0 && !seeded_e.empty()) {
        DynLayer& D_ = E->dyn[l];
        for (int e : seeded_e) {
            const int sj = E->pf_seed_slot[e];
            const int gslot = D_.slot_ids[sj];
            const int ve = D_.dyn_e[sj];
            if (ve >= 0) D_.h_dslot[ve] = -1;
            D_.h_dslot[e] = gslot;
            D_.dyn_e[sj] = e;
        }
    }
}
