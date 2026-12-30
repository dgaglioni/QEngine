// DSV4 engine: decode entry points and setters. Lines 13730-14084 of src/dsv4/dsv4.cu before the R5 split.
// Holds: forward_rows, hspin, set_* options, decode_i, decode, decode_logits, steering setters, destroy.
// A piece of engine.cu, included there inside namespace dsv4 after drafter_spec.cuh; not a standalone header.
void forward_rows(Engine* E, const int* t, int n, float* out) {
    xcone_flush(E, "rows");   // [dsv4-xcall]
    DCHECK(n >= 1 && n <= MAXR && E->pos + n <= E->o.maxctx, "forward_rows n %d", n);
    kv_reserve(E, E->pos + n);   // [dsv4-rel4-p2]
    E->sv_pass = -1;   // [dsv4-srv-stop]
    ns_tick();   // R20: DSV4_NSYS windows count forward_rows calls too (tfcmp passes at a fixed R)
    NvR nv_rows("rows pass");
    for (int i = 0; i < n; i++) E->toks.push_back(t[i]);
    if (n > 1 || !E->runahead) E->seq++;
    forward(E, E->pos, n);
    std::vector<int> am(n);
    head_rows(E, 0, n, am.data(), nullptr, nullptr);
    Card& c = E->cards.back();
    DCK(cudaMemcpy(out, c.d_logits, (size_t)n * V * 4, cudaMemcpyDeviceToHost));
    E->pos += n;
    E->dyn_clock += n;
    E->pass_clock += 1;
}
static void hspin(Engine* E, const volatile int* f, int v, const char* what) {
    if (*f == v) return;
    auto t0 = clk::now();
    for (unsigned it = 1;; it++) {
        if (*f == v) return;
        _mm_pause();
        if ((it & 8191) == 0) {
            double ms = ms_since(t0);
            if (ms < 1000) continue;
            static thread_local bool said = false;
            if (ms > 5000 && !said) {
                said = true;
                logf_("WARNING still waiting for %s after 5 s (flag %d, want %d, layer %d)\n", what, *f, v, g_wl);
                xlog_dump(E);
            }
            for (int k = 0; k < (int)E->cards.size(); k++) {   // never recorded: success unless that card's context is broken
                if (!E->ev_probe[k]) continue;
                cudaError_t er = cudaEventQuery(E->ev_probe[k]);
                DCHECK(er == cudaSuccess || er == cudaErrorNotReady, "waiting for %s: CUDA error %s (card %d)", what,
                       cudaGetErrorString(er), k);
            }
            DCHECK(ms < 120000, "waiting for %s: no answer for 120 s (flag %d, want %d)", what, *f, v);
        }
    }
}
static void opt_changed(Engine* E);
void set_fuse(Engine* E, int on) { opt_changed(E); E_fuse_off = !on; }
void set_sampling(Engine* E, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    cap_wait(E);
    Card& c = E->cards.back();
    DevGuard dg(c.dev);
    if (!E->samp) {
        E->samp = dmalloc(samp_bytes());
        DCK(cudaHostAlloc((void**)&E->h_emit, 64, cudaHostAllocPortable));
    }
    E->samp_on = temperature > 0.f;
    // the step graph's head is argmax only: off while sampling, back on for greedy (review rel M2: it stayed off for the
    // rest of the process; a held graph is invalidated through G.seq / nfwd by the eager steps in between)
    const bool g = E->graph_cfg && !E->samp_on;
    if (g != E->graph) logf_("sampling: step graph %s\n", g ? "on" : "off");
    E->graph = g;
    samp_set(E->samp, temperature > 0.f ? temperature : 1.f, top_p, top_k, min_p, seed, c.st);
    DCK(cudaStreamSynchronize(c.st));
}
void set_qrb(Engine* E, int on) {   // R15: in-process A/B
    if (E->gm && on) {   // review rel L4: GGUF mode keeps qrb off (the Q8_0 linq path does not take the bf16 qr)
        logf_("set_qrb: qrb stays off in GGUF mode\n");
        return;
    }
    opt_changed(E);
    E_qrb_off = !on;
}
void set_dspark(Engine* E, int n, float tau) {
    if (n >= 0) E->o.dspark_n = n;
    if (tau >= 0) E->o.dspark_tau = tau;
}

static void led_pass(const Engine* E, const std::string& kind, int l, int k, float ms) {   // [r3-ledger]
    led_declare();
    qe_ledger::get().add(kind, LPN[k], E->cards[E->L[l].card].dev, ms);
}

// R18 (review r17 L2): from_spec = called by decode_spec after its own mem_guard / ns_tick (counted once)
static int decode_i(Engine* E, int t, StepTimes* tm, bool from_spec) {
    kv_reserve(E, E->pos + 1);   // [dsv4-rel4-p2]
    DCHECK(E->pos + 1 <= E->o.maxctx, "context %d reached maxctx %d", E->pos + 1, E->o.maxctx);   // review H1
    E->sv_pass = -1;   // [dsv4-srv-stop] a one-row step (graph captures may have set sv ahead)
    DCHECK(t >= 0 && t < V, "token id %d", t);
    if (!from_spec) mem_guard(E, false);
    auto t0 = clk::now();
    double xr_rw0 = 0, xr_ln0 = 0, xr_eg0 = 0, xr_lb0 = 0;
    long xr_nc0 = 0, xr_nh0 = 0, xr_uc0 = 0, xr_ph0 = 0, xr_pt0 = 0;
    XrayLayer xr_l0[NL];
    if (E->xray.on) {
        for (int l = 0; l < NL; l++) {
            const auto& xl = E->xray.layers[l];
            if (E->xray.layer_trace) xr_l0[l] = xl;
            xr_rw0 += xl.route_wait_ms;
            xr_ln0 += xl.lane_ms;
            xr_eg0 += xl.engram_ms;
            xr_lb0 += xl.lane_bytes;
            xr_nc0 += xl.n_cold_jobs;
            xr_nh0 += xl.n_hot_jobs;
            xr_uc0 += xl.n_uniq_cold;
            xr_ph0 += xl.n_pred_hit + xl.n_pred_early_hit;
            xr_pt0 += xl.n_pred_tot + xl.n_pred_early_tot;
        }
    }
    E->tm = tm;
    E->toks.push_back(t);
    if (!from_spec) ns_tick();
    NvR nv_step("decode step");
    if (!E->runahead && !E->graph) E->seq++;   // (run-ahead increments it in forward, the graph path in the capture)
    if (E_dprof && !g_pe[0][0]) {
        for (int l = 0; l < NL; l++) {
            DCK(cudaSetDevice(E->cards[E->L[l].card].dev));
            for (int k = 0; k < NPP; k++) DCK(cudaEventCreate(&g_pe[l][k]));
        }
    }
    int out = -1;
    auto t1 = clk::now();
    if (E->graph) {   // R10: the whole step as one graph (head inside)
        out = decode_graph(E, t);
        t1 = clk::now();
    } else {
    g_pon = E_dprof && (E->seq % 8 == 0);
    forward(E, E->pos, 1);
    t1 = clk::now();
    head_rows(E, 0, 1, &out, nullptr, nullptr);
    }
    if (g_pon) {
        const std::string lk = qe_ledger::on() ? qe_ledger::get().k("plain") : std::string();   // [r3-ledger] one-row step
        for (int l = 0; l < NL; l++) {
            DCK(cudaSetDevice(E->cards[E->L[l].card].dev));
            cudaError_t er = cudaEventSynchronize(g_pe[l][NPP - 1]);
            if (er != cudaSuccess) { logf_("dprof: layer %d sync: %s\n", l, cudaGetErrorString(er)); cudaGetLastError(); continue; }
            for (int k = 1; k < NPP; k++) {
                float ms = 0.f;
                er = cudaEventElapsedTime(&ms, g_pe[l][k - 1], g_pe[l][k]);
                if (er != cudaSuccess) { logf_("dprof: layer %d point %d: %s\n", l, k, cudaGetErrorString(er)); cudaGetLastError(); continue; }
                g_pacc[k] += ms;
                if (!lk.empty()) led_pass(E, lk, l, k, ms);
            }
        }
        DCK(cudaSetDevice(E->cards.back().dev));
        g_psteps++;
        if (!lk.empty()) qe_ledger::get().sampled(lk);
        g_pon = false;
    }
    if (g_fut) fut_commit(E, 1, 1, &t, &out, 0);
    E->pos += 1;
    E->dyn_clock += 1;
    E->pass_clock += 1;
    const double head_ms = ms_since(t1);
    const double step_ms = ms_since(t0);
    if (E->xray.stamp == 4 && E->xray.stamp_step < XrayState::STAMP_MAX_STEPS) E->xray.stamp_step++;
    if (E->xray.on) {
        double xr_rw1 = 0, xr_ln1 = 0, xr_eg1 = 0, xr_lb1 = 0;
        long xr_nc1 = 0, xr_nh1 = 0, xr_uc1 = 0, xr_ph1 = 0, xr_pt1 = 0;
        XrayStepLayerDelta ldelta[NL];
        for (int l = 0; l < NL; l++) {
            const auto& xl = E->xray.layers[l];
            xr_rw1 += xl.route_wait_ms;
            xr_ln1 += xl.lane_ms;
            xr_eg1 += xl.engram_ms;
            xr_lb1 += xl.lane_bytes;
            xr_nc1 += xl.n_cold_jobs;
            xr_nh1 += xl.n_hot_jobs;
            xr_uc1 += xl.n_uniq_cold;
            xr_ph1 += xl.n_pred_hit + xl.n_pred_early_hit;
            xr_pt1 += xl.n_pred_tot + xl.n_pred_early_tot;
            if (E->xray.layer_trace) {
                ldelta[l].l = l;
                ldelta[l].route_ms = xl.route_wait_ms - xr_l0[l].route_wait_ms;
                ldelta[l].lane_ms = xl.lane_ms - xr_l0[l].lane_ms;
                ldelta[l].eg_ms = xl.engram_ms - xr_l0[l].engram_ms;
                ldelta[l].cold = (int)(xl.n_cold_jobs - xr_l0[l].n_cold_jobs);
                ldelta[l].hot = (int)(xl.n_hot_jobs - xr_l0[l].n_hot_jobs);
                ldelta[l].ucold = (int)(xl.n_uniq_cold - xr_l0[l].n_uniq_cold);
                ldelta[l].pf_hit = (int)((xl.n_pred_hit + xl.n_pred_early_hit) - (xr_l0[l].n_pred_hit + xr_l0[l].n_pred_early_hit));
                ldelta[l].pf_tot = (int)((xl.n_pred_tot + xl.n_pred_early_tot) - (xr_l0[l].n_pred_tot + xr_l0[l].n_pred_early_tot));
            }
        }
        const double d_rw = xr_rw1 - xr_rw0, d_ln = xr_ln1 - xr_ln0, d_eg = xr_eg1 - xr_eg0, d_lb = xr_lb1 - xr_lb0;
        const int d_nc = (int)(xr_nc1 - xr_nc0), d_nh = (int)(xr_nh1 - xr_nh0), d_uc = (int)(xr_uc1 - xr_uc0);
        const int d_ph = (int)(xr_ph1 - xr_ph0), d_pt = (int)(xr_pt1 - xr_pt0);
        E->xray.passes++;
        E->xray.tokens++;
        E->xray.total_ms += step_ms;
        auto& bm = E->xray.by_r[1];
        bm.calls++;
        bm.wall_ms += step_ms;
        bm.route_wait_ms += d_rw;
        bm.lane_ms += d_ln;
        bm.head_ms += head_ms;
        bm.engram_ms += d_eg;
        bm.tok_emitted++;
        bm.n_cold += d_nc;
        bm.n_hot += d_nh;
        bm.lane_bytes += d_lb;
        E->xray.log_step_jsonl(E->pos - 1, 1, 0, "plain", step_ms, 0.0, d_rw, d_ln, head_ms, 0.0, d_eg,
                               d_nc, d_nh, d_uc, d_lb, d_ph, d_pt, nullptr, 0,
                               E->xray.layer_trace ? ldelta : nullptr);
    }
    if (tm) {
        tm->head += head_ms;
        tm->total += step_ms;
        tm->rows = 1;
        tm->plain = 1;
    }
    E->tm = nullptr;
    if (E->dump_step >= 0) E->dump_step++;
    return out;
}
int decode(Engine* E, int t, StepTimes* tm) {
    xcone_flush(E, "decode");   // [dsv4-xcall]
    return decode_i(E, t, tm, false);
}

// review r14 M3: one decode() step (graph path by default: capture ahead, boundary / head-window applies, Engram
// staging, mem_guard) and the logits it produced; waits for the next step's capture first (it is waited for at the next
// step's start anyway), then copies on the stream the head ran on
int decode_logits(Engine* E, int t, float* out) {
    xcone_flush(E, "decode");   // [dsv4-xcall]
    const int r = decode(E, t, nullptr);
    cap_wait(E);
    const int NC = (int)E->cards.size(), last = NC - 1;
    if (E->graph && E->hsplit) {   // the graph's head split: each card keeps its logits slice (only the argmax travels)
        for (int k = 0; k < NC; k++) {
            Card& c = E->cards[k];
            DevGuard dg(c.dev);
            const int r0 = E->hr[k], r1 = k == last ? V : E->hr[k + 1];
            DCK(cudaMemcpyAsync(out + r0, c.d_logits + r0, (size_t)(r1 - r0) * 4, cudaMemcpyDeviceToHost, c.est));
            DCK(cudaStreamSynchronize(c.est));   // (stream order: after this card's step graph)
        }
        return r;
    }
    Card& c = E->cards.back();
    DevGuard dg(c.dev);
    cudaStream_t s = E->graph ? c.est : c.st;
    DCK(cudaMemcpyAsync(out, c.d_logits, (size_t)V * 4, cudaMemcpyDeviceToHost, s));
    DCK(cudaStreamSynchronize(s));
    return r;
}
// [shared-srv] a plain step (no drafts) whose logits [V] come back, for a grammar-constrained reply: the token is
// chosen by the caller. The DSpark drafter's window stays current, as after decode_spec's plain steps (R8)
int decode_logits_plain(Engine* E, int t, float* out) {
    xcone_flush(E, "decode");   // [dsv4-xcall]
    kv_reserve(E, E->pos + MAXR);   // [dsv4-rel4-p2]
    if (E->cap_spec) {   // R19: the speculative capture of a draft block: no such step comes
        E->cap_cancel.store(true, std::memory_order_release);
        E->cap_spec = false;
    }
    cap_wait(E);
    const int r = decode_logits(E, t, out);
    if (E->dspark) {
        ds_after_plain(E);
        draft_window(E);
        E->have_draft = false;
    }
    return r;
}
void set_dump_step(Engine* E, int s) { E->dump_step = s; }
// review r10 M3: options baked into a step graph captured ahead: wait for the capture, then invalidate it
static void opt_changed(Engine* E) {
    cap_wait(E);
    E->nfwd++;
}
// [dsv4-steer]
std::string set_steer_vectors(Engine* E, const float* w, int nvec) {
    if (nvec <= 0) return "";
    const size_t bytes = (size_t)nvec * 2 * NL * D * 4;
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        if (cudaMalloc((void**)&c.d_stw, bytes) != cudaSuccess) {
            cudaGetLastError();
            for (auto& k : E->cards)
                if (k.d_stw) { DevGuard dk(k.dev); cudaFree(k.d_stw); k.d_stw = nullptr; }
            return "no VRAM for the steering vectors (" + std::to_string(bytes >> 20) + " MiB per card)";
        }
        DCK(cudaMemcpy(c.d_stw, w, bytes, cudaMemcpyHostToDevice));
    }
    E->st_nvec = nvec;
    return "";
}
void set_steer(Engine* E, int vec, int mode, int lo, int hi, float scale) {
    if (vec < 0 || vec >= E->st_nvec) vec = -1;
    if (vec < 0) { mode = 0; lo = 0; hi = -1; scale = 1.f; }
    if (vec == E->st_vec && mode == E->st_mode && lo == E->st_lo && hi == E->st_hi && memcmp(&scale, &E->st_sc, 4) == 0) return;
    // a step graph captured ahead baked the old selection: cancel it, and invalidate the held ones (nfwd)
    E->cap_cancel.store(true, std::memory_order_release);
    cap_wait(E);
    E->cap_spec = false;
    E->nfwd++;
    E->st_vec = vec;
    E->st_mode = mode;
    E->st_lo = std::max(0, lo);
    E->st_hi = std::min(NL - 1, hi);
    E->st_sc = scale;
}
void set_prefetch(Engine* E, int n) { opt_changed(E); E->o.prefetch = n; }
void set_prefetch_mr(Engine* E, int on) { opt_changed(E); E->o.prefetch_mr = on; }
void set_pf_early(Engine* E, int n) { opt_changed(E); E->o.pf_early = n; }   // R12: in-process A/B (frozen tier)
void set_nv_cap(Engine* E, float cap) { E->o.nv_cap = cap; }
void set_car(Engine* E, float m) { opt_changed(E); E->o.car_margin = m; }
void set_gg_fp32(Engine* E, int v) { opt_changed(E); g_gg_fp32 = v != 0; }   // R21 (captured graphs bake the kernel)
void set_dyn_window(Engine* E, int w) { opt_changed(E); E->o.dyn_window = w; }   // R16 [dsv4-gguf-iq]
void set_drop(Engine* E, float w) { opt_changed(E); E->o.drop_w = w; }
void set_small_prefill(Engine* E, int n) { E->o.small_prefill = n; }
void set_prefill_abort(Engine* E, const int* flag) { E->pf_abort = flag; }
void set_pprof(Engine* E, int lvl) { (void)E; g_pprof = lvl; }   // [dsv4-pf-pprof]
double instr_ms(Engine* E) { (void)E; return g_instr_ms; }   // [dsv4-pf6-net]
void set_f32k(Engine* E, int on) { opt_changed(E); E_f32k_off = !on; }
void set_q1(Engine* E, int on) { opt_changed(E); E_q1_off = !on; }
void set_runahead(Engine* E, int on) { opt_changed(E); E->runahead = on != 0; }

void xray_reset(Engine* E) {
    cap_wait(E);
    E->xray.reset();
    E->lane.reset_prof();
    g_f8_mma_calls.store(0, std::memory_order_relaxed);
    E->egr.row_cache.hits.store(0, std::memory_order_relaxed);
    E->egr.row_cache.misses.store(0, std::memory_order_relaxed);
}
std::string xray_dump(Engine* E) {
    E->xray.f8_mma_calls.store(g_f8_mma_calls.load(std::memory_order_relaxed), std::memory_order_relaxed);
    E->xray.l3_cap_bytes = E->lane.l3_cap_bytes();
    E->xray.pf_cap_hits = E->lane.pf_cap_hits.load(std::memory_order_relaxed);
    E->xray.stolen1 = E->lane.stolen1.load(std::memory_order_relaxed);
    E->xray.stolen3 = E->lane.stolen3.load(std::memory_order_relaxed);
    E->lane.copy_worker_prof(E->xray.n_workers, E->xray.worker_runs,
                             E->xray.worker_gu_ms, E->xray.worker_dn_ms,
                             E->xray.worker_busy_ms, E->xray.worker_wait_ms, XrayState::MAX_W);
    return E->xray.dump_json();
}
void xray_set_trace(Engine* E, const char* path) {
    E->xray.set_trace(path);
}
void xray_set_tier_freeze(Engine* E, int on) {
    cap_wait(E);
    E->xray.tier_freeze = (on != 0);
}
void xray_log_first_token(Engine* E, const char* tag, const char* drafter, int prompt_len,
                          int first_tok, double pf_ms, double draft_ms, int first_k) {
    E->xray.log_first_token_jsonl(tag, drafter, prompt_len, first_tok, pf_ms, draft_ms, first_k);
}
void xray_flush_stamps(Engine* E) {
    for (auto& c : E->cards) { DevGuard dg(c.dev); cudaDeviceSynchronize(); }
    E->xray.flush_stamps();
}
// Isolated forced-R verify pass + 1-token commit (GLM Probe B parity: zero drafter variance for exact OLS fit!)
int verify_fixed_r(Engine* E, int t, int R) {
    xcone_flush(E, "verify_fixed_r");
    R = std::clamp(R, 1, MAXR);
    kv_reserve(E, E->pos + R + 1);
    DCHECK(E->pos + R <= E->o.maxctx, "verify_fixed_r context overflow");
    E->sv_pass = -1;
    const int s = E->pos;
    double xr_rw0 = 0, xr_ln0 = 0, xr_eg0 = 0, xr_lb0 = 0;
    long xr_nc0 = 0, xr_nh0 = 0;
    if (E->xray.on) {
        for (int l = 0; l < NL; l++) {
            xr_rw0 += E->xray.layers[l].route_wait_ms;
            xr_ln0 += E->xray.layers[l].lane_ms;
            xr_eg0 += E->xray.layers[l].engram_ms;
            xr_lb0 += E->xray.layers[l].lane_bytes;
            xr_nc0 += E->xray.layers[l].n_cold_jobs;
            xr_nh0 += E->xray.layers[l].n_hot_jobs;
        }
    }
    auto t0 = clk::now();
    E->toks.push_back(t);
    // Pad R-1 synthetic verify tokens from recent context (distinct token IDs avoid degenerate duplicate routing!)
    for (int j = 1; j < R; j++) {
        int pad_t = (s >= j + 1) ? E->toks[s - j] : ((t + j * 131) % V);
        E->toks.push_back(std::clamp(pad_t, 0, V - 1));
    }
    E->seq++;
    if (E->o.dyn && !E->xray.tier_freeze) {
        E->spec_ids.resize(NL);
        E->spec_defer = true;
    }
    forward(E, s, R);
    E->spec_defer = false;
    auto t1 = clk::now();
    int g[MAXR] = {};
    head_rows(E, 0, R, g, nullptr, nullptr);
    auto t2 = clk::now();
    if (E->o.dyn && !E->xray.tier_freeze) spec_commit(E, 1);
    rollback(E, s + 1);
    E->dyn_clock += 1;
    E->pass_clock += 1;
    E->have_draft = false;
    const double head_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double pass_ms = ms_since(t0);
    if (E->xray.stamp == 4 && E->xray.stamp_step < XrayState::STAMP_MAX_STEPS) E->xray.stamp_step++;
    if (E->xray.on) {
        double xr_rw1 = 0, xr_ln1 = 0, xr_eg1 = 0, xr_lb1 = 0;
        long xr_nc1 = 0, xr_nh1 = 0;
        for (int l = 0; l < NL; l++) {
            xr_rw1 += E->xray.layers[l].route_wait_ms;
            xr_ln1 += E->xray.layers[l].lane_ms;
            xr_eg1 += E->xray.layers[l].engram_ms;
            xr_lb1 += E->xray.layers[l].lane_bytes;
            xr_nc1 += E->xray.layers[l].n_cold_jobs;
            xr_nh1 += E->xray.layers[l].n_hot_jobs;
        }
        const double d_rw = xr_rw1 - xr_rw0, d_ln = xr_ln1 - xr_ln0, d_eg = xr_eg1 - xr_eg0, d_lb = xr_lb1 - xr_lb0;
        const int d_nc = (int)(xr_nc1 - xr_nc0), d_nh = (int)(xr_nh1 - xr_nh0);
        E->xray.passes++;
        E->xray.tokens++;
        E->xray.total_ms += pass_ms;
        auto& bm = E->xray.by_r[R];
        bm.calls++;
        bm.wall_ms += pass_ms;
        bm.route_wait_ms += d_rw;
        bm.lane_ms += d_ln;
        bm.head_ms += head_ms;
        bm.engram_ms += d_eg;
        bm.tok_emitted++;
        bm.n_cold += d_nc;
        bm.n_hot += d_nh;
        bm.lane_bytes += d_lb;
    }
    return g[0];
}
void reload_knobs(Engine* E) {
    E->xray.reload_env();
    const bool new_f8 = !getenv("DSV4_F8_MMA") || atoi(getenv("DSV4_F8_MMA")) != 0;
    if (new_f8 != E_f8_mma) { opt_changed(E); E_f8_mma = new_f8; }
    if (const char* lm = getenv("DSV4_L3_MB"); lm && *lm) {
        const int mb = atoi(lm);
        if (mb == 0) E->lane.set_l3_cap_bytes(0);
        else if (mb > 0) E->lane.set_l3_cap_bytes((size_t)mb * (size_t)(768 * 1024));
        E->xray.l3_cap_bytes = E->lane.l3_cap_bytes();
    } else if (E->xray.l3_mb > 0) {
        E->lane.set_l3_cap_bytes((size_t)std::max(8, E->xray.l3_mb) * (size_t)(768 * 1024));
        E->xray.l3_cap_bytes = E->lane.l3_cap_bytes();
    }
    if (const char* pf = getenv("DSV4_PREFETCH"); pf && *pf) { opt_changed(E); E->o.prefetch = std::clamp(atoi(pf), 0, 12); }
    if (const char* pe = getenv("DSV4_PF_EARLY"); pe && *pe) { opt_changed(E); E->o.pf_early = std::clamp(atoi(pe), 0, 12); }
    if (const char* em = getenv("DSV4_EARLYMR"); em && *em) { opt_changed(E); g_early_mr = (atoi(em) != 0); }
    if (const char* nb = getenv("DSV4_NOBARTOUCH"); nb && *nb) E->lane.set_bar_touch(atoi(nb) == 0);
    else E->lane.set_bar_touch(true);
    if (const char* pp = getenv("DSV4_PPROF"); pp && *pp) g_pprof = atoi(pp);
    g_swapchk = getenv("DSV4_SWAPCHK") && atoi(getenv("DSV4_SWAPCHK")) != 0;
    g_dual_ema = seedtier::env_switch(getenv("DSV4_DUAL_EMA"), true);
    if (E->egr.scale_ram.active) {
        const char* esr = getenv("DSV4_EG_SCALE_RAM");
        E->egr.use_scale_ram = !esr || atoi(esr) != 0;
    }
    if (E->egr.row_cache.slots) {
        const char* cg = getenv("DSV4_EG_CACHE_GIB");
        const bool on = !cg || !*cg || strcmp(cg, "0") != 0;
        E->egr.row_cache.active.store(on, std::memory_order_release);
    }
}

void destroy(Engine* E) {
    cap_wait(E);
    xray_flush_stamps(E);
    if (E->xray.stamp_host) { cudaFreeHost(E->xray.stamp_host); E->xray.stamp_host = nullptr; }
    lk_stop(E);   // [d14-200-i1-link] totals, the pull thread joined
    for (auto& c : E->cards)   // [dsv4-steer] (review L6)
        if (c.d_stw) { DevGuard dg(c.dev); cudaFree(c.d_stw); c.d_stw = nullptr; }
    gm_profile_save(E);   // [dsv4-rel-gguf]
    dacc_score(E);
    rec_dump();
    fut_dump();
    if (E->g_upd + E->g_inst) logf_("step graph: %ld updates, %ld instantiations, %ld captures ahead of a draft, %ld cancelled\n",
                                     E->g_upd, E->g_inst, E->g_ahead, E->g_cancel);
    if (g_swapchk || g_chk_n > 0) logf_("SWAPCHK: %ld checks, %ld mismatches\n", g_chk_n, g_chk_bad);
    if (E->swap) logf_("swap tier: %ld swaps (victims without a host copy), %ld host buffers recycled, %zu free homes\n",
                       E->nswap, E->nrecyc, E->hfree.size());
    if (E->gswap) {
        size_t nh = 0;
        for (auto& [sz, v] : E->ghome) nh += v.size();
        logf_("exclusive swap: %ld swaps, %ld copies recycled into homes, %zu free homes\n", E->ngswap, E->ngrecyc, nh);
    }
    if (g_gbn) logf_("step graph host ms/step: boundary %.3f, launch %.3f, engram staging %.3f, lane loop %.2f, head wait %.3f\n",
                     g_gb[0] / g_gbn, g_gb[1] / g_gbn, g_gb[2] / g_gbn, g_gb[3] / g_gbn, g_gb[4] / g_gbn);
    if (E->enq_th.joinable()) {
        E->enq_quit = true;
        E->enq_go.fetch_add(1);
        E->enq_go.notify_one();
        E->enq_th.join();
    }
    if (g_psteps) {
        double tot = 0;
        for (int k = 1; k < NPP; k++) tot += g_pacc[k];
        logf_("decode GPU profile over %d steps (ms per step, summed over 40 layers; total %.2f):\n", g_psteps, tot / g_psteps);
        for (int k = 1; k < NPP; k++) logf_("  %-28s %6.2f\n", PPN[k], g_pacc[k] / g_psteps);
    }
    for (int r = 1; r <= MAXR; r++) {
        if (!g_pnR[r]) continue;
        double tot = 0;
        for (int k = 1; k < NPP; k++) tot += g_paccR[r][k];
        logf_("verify-pass GPU profile R=%d over %d passes (ms per pass, 40 layers, owner streams; total %.2f):", r, g_pnR[r],
              tot / g_pnR[r]);
        for (int k = 1; k < NPP; k++) logf_(" %s %.2f;", PPN[k], g_paccR[r][k] / g_pnR[r]);
        logf_("\n");
    }
    if (g_dcalls) {
        logf_("drafter profile over %ld calls (window + block, card %d stream, ms per call): GPU %.3f, host enqueue %.3f\n",
              g_dcalls, E->cards.back().dev, g_dwall / g_dcalls, g_denq / g_dcalls);
        for (auto& [k, v] : g_dpacc) logf_("  %-30s %7.3f\n", k.c_str(), v / g_dcalls);
        std::string hk, hv;
        for (size_t k = 0; k + 1 < E->cards.size(); k++) {
            char b[32];
            snprintf(b, sizeof b, "%s%.3f", k ? " / " : "", g_dhacc[k] / g_dcalls);
            hk += (k ? " / " : "") + std::to_string(k);
            hv += b;
        }
        logf_("  head GEMV share card %s (own streams) %s\n", hk.c_str(), hv.c_str());
        if (g_dstages) logf_("  drafter MoE: %.2f distinct experts of %.2f row choices per stage\n", (double)g_ddist / g_dstages,
                             (double)g_dpairs / g_dstages);
    }
    if (E_hprof) {   // R23 [dsv4-r23-hgap]
        hp_read(g_hp[0]);
        hp_read(g_hp[1]);
        for (int kd = 0; kd < 2; kd++)
            for (int r = 1; r <= MAXR; r++)
                if (g_hpn[kd][r]) {
                    logf_("head profile %s R=%d over %ld calls (ms per card, GEMV only):", kd ? "drafter" : "target", r,
                          g_hpn[kd][r]);
                    for (int k = 0; k < (int)E->cards.size(); k++)   // (R23, review r23 L5: the cards there are)
                        logf_(" %s%.3f", k ? "/ " : "", g_hpacc[kd][r][k] / g_hpn[kd][r]);
                    logf_("\n");
                }
    }
    if (g_lk[0]) logf_("prompt lookup: %ld passes, %ld drafts verified, %ld accepted\n", g_lk[0], g_lk[1], g_lk[2]);
    bool st_any = g_st_log;   // review dsv4_defaults L3: no totals line when the seed tier never acted
    for (int i = 0; i < 10 && !st_any; i++) st_any = E->st_tot[i] != 0;
    if (g_seedtier && st_any) {   // [d14-200-seedtier]
        const long* t = E->st_tot;
        logf_("seedtier totals: %ld seeds copied from VRAM staging (owner %ld / helper %ld / prefetch %ld, %.2f GB), %ld "
              "evictions; end plans still wanted %ld (CPU class %ld, not staged %ld, not chosen %ld, evicted again %ld); "
              "host copies queued %ld, issued %.2f GB\n", t[ST_OWN] + t[ST_HELP] + t[ST_PFX], t[ST_OWN], t[ST_HELP], t[ST_PFX],
              E->st_btot[0] / 1e9, t[ST_EVICT], t[ST_LEFT], t[ST_LCPU], t[ST_LNOST], t[ST_LLATE], t[ST_LCHURN], t[ST_HOST],
              E->st_btot[1] / 1e9);
    }
    if (g_conf[0][0] + g_conf[5][0] + g_conf[9][0]) {
        logf_("DSpark confidence calibration (sigmoid bucket: tested, accepted rate):");
        for (int b = 0; b < 10; b++) logf_(" %.1f: %ld %.2f", b / 10.0, g_conf[b][0], g_conf[b][0] ? (double)g_conf[b][1] / g_conf[b][0] : 0.0);
        logf_("\n");
    }
    if (E->xray.on && E->xray.passes > 0) {
        const long long egh = E->xray.eg_cache_hits.load(), egm = E->xray.eg_cache_misses.load();
        logf_("XRAY summary: %ld passes, %ld toks, %.2f tok/s; MXFP4_MMA=%lld, F8_MMA=%lld; Engram cache %.1f%% (%lld/%lld), scale_ram=%lld, nvme=%lld\n",
              E->xray.passes, E->xray.tokens, E->xray.total_ms > 0 ? 1000.0 * E->xray.tokens / E->xray.total_ms : 0.0,
              E->xray.mxfp4_mma_calls.load(), g_f8_mma_calls.load(),
              (egh + egm) > 0 ? 100.0 * egh / (egh + egm) : 0.0, egh, egh + egm,
              E->xray.eg_scale_ram_hits.load(), E->xray.eg_nvme_reads.load());
    }
    log_mem("at exit");
    sp_free(E);   // [d14-200-s1t7-wire] (the lane is idle here)
    E->lane.stop();
    if (E->pfcpu.started()) E->pfcpu.stop();
    if (E->eg_nvme) E->egr.stop();
    for (int k = 0; k < 2; k++)   // review pf17b L1
        if (E->egr.fdm[k] >= 0) { close(E->egr.fdm[k]); E->egr.fdm[k] = -1; }
    if (E_mhist) {
        const char* nm[8] = {"<=8", "9-32", "33-112", "113-256", "257-448", "449-1024", "1025-2048", ">2048"};
        for (int b = 0; b < 8; b++)
            logf_("mhist %s: %lld experts, %lld rows\n", nm[b], g_mh_n[b].load(), g_mh_r[b].load());
        const char* fn[4] = {"IQ2_XXS", "IQ3_XXS", "IQ2_S", "IQ3_S"};
        for (int g = 0; g < 4; g++)
            logf_("mhist 113-448 w1 %s: %lld experts, %lld rows\n", fn[g], g_mh_f[g][0].load(), g_mh_f[g][1].load());
    }
    if (E->dyn_fp4 || E->gm) E->xr.stop();
    if (E->gm) {   // review rel L6: the Engram fds and the drafter mapping (after the readers stopped)
        for (int k = 0; k < 2; k++)
            if (E->gm->eg_fd[k] >= 0) close(E->gm->eg_fd[k]);
        if (E->gm->dsp) munmap((void*)E->gm->dsp, E->gm->dsp_size);
        delete E->gm;
        E->gm = nullptr;
    }
    for (auto& [id, r] : E->kvres) kvh_release(E, r.host);   // [dsv4-rel5-p3]
    kvh_trim(E, 0);
    delete E->gg;   // R16 [dsv4-gguf-iq] (null outside the GGUF mode)
    if (g_fatal_E == E) {
        dsv4_on_fatal = nullptr;
        g_fatal_E = nullptr;
    }
    delete E;
}

