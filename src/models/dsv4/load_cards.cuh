// DSV4 engine: create(), part: per card: streams, cuBLAS, rope tables, caches, workspaces; context reservation. Lines 205-559 of load.cuh before the split.
// A piece of the body of create() in load.cuh, included inside the function in a fixed order; not a standalone
// header: it uses create()'s locals (E, o, st, pk, NC, XB, lb, t0, ldtl, can_peer, p2p_fail, hot_conv, ...).
    // ---- per card: streams, cuBLAS, on-the-fly FP64 RoPE, caches, workspaces, weights
    // [dsv4-rel4-p2] the compressed K/V pool: one sequence's capacity in pages per source + the --kv-pool-mib share
    // (sources 1 : 1 : 1 : 2, in bytes: review rel4 L5), the same on every card (one page map); review rel4 M3: the extra
    // never exceeds the smallest free VRAM over the cards - 8 GiB (the experts need it), with a warning
    {
        size_t xb = (size_t)std::max(0, o.kv_pool_mib) << 20;
        if (xb) {
            size_t mf = SIZE_MAX;
            for (int k = 0; k < NC; k++) {
                size_t fr = 0, to = 0;
                DCK(cudaSetDevice(E->cards[k].dev));
                DCK(cudaMemGetInfo(&fr, &to));
                mf = std::min(mf, fr);
            }
            const size_t lim = mf > (8ull << 30) ? mf - (8ull << 30) : 0;
            if (xb > lim) {
                logf_("WARNING --kv-pool-mib %d: %.1f GB free on the fullest card; the extra K/V pool is %.0f MB per card\n",
                      o.kv_pool_mib, mf / 1e9, lim / 1e6);
                xb = lim;
            }
        }
        const size_t pgb = (size_t)KVPG * (kv_row_b() + ik_row_b());
        auto kv_size = [&] {
            for (int s = 0; s < 4; s++) {
                const int cap_rows = s == 3 ? o.maxctx : o.maxctx / 2 + 1;
                E->kvcap[s] = (cap_rows + KVPG - 1) / KVPG;
                E->kvP[s] = E->kvcap[s] + (int)(xb * (s == 3 ? 2 : 1) / 5 / pgb);
                E->kvown[s].assign(E->kvP[s], 0);
                E->kvB[s] = E->kvM[s] = E->kvP[s];
            }
            E->ropeB = E->ropeM = o.maxctx;
        };
        kv_size();
        // [dsv4-ctx-lazy] a window above the base context: address space for all of it, memory for the base (loan zones
        // live in the split expert pool); DSV4_NOCTXLAZY=1 = static reservation.
        // Per-card local CUDA VMM (c.lz_acc = {c.dev} when !allp) works cleanly on non-P2P (E->hostx) rigs too:
        // decode X1 exchanges via pinned host memory and prefill/archive broadcasts use explicit cudaMemcpyPeerAsync
        // (attention.cuh, kv_seq.cuh, moe_prefill.cuh, tier_plan.cuh), avoiding cudaMemcpyDefault on cross-GPU VMM.
        bool allp = !p2p_fail;
        for (int k = 0; k < NC; k++)
            for (int j = 0; j < NC; j++) allp = allp && (j == k || can_peer(k, j));
        // P0-1.3 Native FP4 VMM lazy context: packed 4-bit KV uses only ~320 MB/card at 262K so static cudaMalloc is
        // virtually free at <=262K; auto-enable FP4 VMM above 262K (e.g. 512K/1M+) or explicitly via DSV4_FP4_VMM=1.
        const bool fp4_vmm_want = (o.maxctx > 262144) || (getenv("DSV4_FP4_VMM") && atoi(getenv("DSV4_FP4_VMM")) != 0);
        const bool lz_fp4_elig = E->ckpt_native && E->dyn_fp4 && (E->xsplit || NC == 1) && fp4_vmm_want;
        E->lz = ((E->gg && E->psplit) || lz_fp4_elig) && o.dyn && o.maxctx > lz_base_ctx() && !getenv("DSV4_NOCTXLAZY") && lzd().ok;
        E->vg_nopeer = (NC >= 2) && !allp;   // no full-mesh P2P: local-only VMM access + cudaMemcpyPeerAsync for cross-card VMM copies (+ vg_zones if !E->lz)
        // [dsv4-rel8-ctxdef] the server's default context (no --max-ctx): 1M default on both P2P and non-P2P rigs via
        // lazy CUDA VMM; if VMM is unavailable (DSV4_NOCTXLAZY=1, non-VMM driver, or unsplit pool), falls back to
        // ctx_static and auto-caps gracefully below if tight VRAM cannot fit static K/V + 8 GiB expert headroom.
        if (o.ctx_static > 0) {
            if (!E->lz && o.maxctx > o.ctx_static) {
                const int m0 = o.maxctx;
                E->o.maxctx = o.ctx_static;
                kv_size();
                logf_("context: %d positions, the default with the static context reservation (%s); the lazy one serves %d "
                      "by default; --max-ctx sets the context\n", o.maxctx,
                      getenv("DSV4_NOCTXLAZY") ? "DSV4_NOCTXLAZY=1"
                                               : !lzd().ok ? "driver CUDA VMM unavailable"
                                                           : "the lazy one needs the GGUF split pool or native FP4 split slots",
                      m0);
            } else {
                logf_("context: %d positions, the default%s; --max-ctx sets the context\n", o.maxctx,
                      E->lz ? (allp ? " with the lazy context reservation (P2P VMM: memory for the base context, the rest lent by the expert pool on demand)"
                                    : " with the lazy context reservation (local per-card VMM / hostx: memory for the base context, the rest lent by the expert pool on demand)")
                            : getenv("DSV4_NOCTXLAZY") ? " with the static context reservation (DSV4_NOCTXLAZY=1)"
                            : !lzd().ok ? " with the static context reservation (driver CUDA VMM unavailable)"
                                        : " with the static context reservation (the lazy one needs the GGUF split pool or native FP4 split slots)");
            }
            // review rel150 M4: the static reservation maps every position at load (cudaMalloc aborts when it does not fit):
            // a server default context halves (not below 32768) until its K/V + rope buffers leave 8 GiB free on the fullest
            // card for the experts, as the --kv-pool-mib extra above; an explicit --max-ctx is not touched
            if (!E->lz) {
                size_t mf = SIZE_MAX;
                for (int k = 0; k < NC; k++) {
                    size_t fr = 0, to = 0;
                    DCK(cudaSetDevice(E->cards[k].dev));
                    DCK(cudaMemGetInfo(&fr, &to));
                    mf = std::min(mf, fr);
                }
                auto need = [&] {
                    size_t b = 0;   // OTF FP64 RoPE uses 0 B VRAM
                    for (int s = 0; s < 4; s++) b += (size_t)E->kvP[s] * pgb;
                    return b;
                };
                const int m0 = o.maxctx;
                while (o.maxctx > 32768 && need() + (8ull << 30) > mf) {
                    E->o.maxctx = std::max(32768, o.maxctx / 2);
                    kv_size();
                }
                if (o.maxctx < m0)
                    logf_("WARNING context: %d positions instead of the default %d: the static context reservation maps every "
                          "position at load and the fullest card has %.1f GB free (8 GB stay for the experts); --max-ctx sets it\n",
                          o.maxctx, m0, mf / 1e9);
            }
        }
        if (!E->lz && !lzd().ok && (E->gg || lz_fp4_elig) && o.maxctx > lz_base_ctx() && !getenv("DSV4_NOCTXLAZY"))
            logf_("context reservation: static for all %d positions (driver CUDA VMM unavailable)\n", o.maxctx);
        if (E->lz) {
            const int bc = lz_base_ctx();
            for (int s = 0; s < 4; s++)
                E->kvB[s] = std::min(E->kvP[s], ((s == 3 ? bc : bc / 2 + 1) + KVPG - 1) / KVPG + (E->kvP[s] - E->kvcap[s]));
            E->ropeB = E->ropeM = o.maxctx;   // OTF FP64 RoPE (0 B VRAM)
            for (int k = 0; k < NC; k++) {   // VMM access: local card always; peers only when full-mesh P2P is active
                Card& c = E->cards[k];
                c.lz_acc.clear();
                for (int j = 0; j < NC; j++) {
                    if (j != k && (!allp || !can_peer(j, k))) continue;
                    if (std::any_of(c.lz_acc.begin(), c.lz_acc.end(), [&](auto& x) { return x.location.id == E->cards[j].dev; }))
                        continue;   // (two ranks on one card: DSV4_TEST_DEVS)
                    CUmemAccessDesc a = {};
                    a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    a.location.id = E->cards[j].dev;
                    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    c.lz_acc.push_back(a);
                }
            }
        }
    }
    for (int k = 0; k < NC; k++) {
        Card& c = E->cards[k];
        DCK(cudaSetDevice(c.dev));
        // Common Pitfall #28: strictly prioritize compute streams (hi) over background DMA/relayout streams (lo)
        // so async admission/seedtip repacks on c.cp/c.cpd never preempt latency-critical decode attention/MoE SMs.
        int prio_lo = 0, prio_hi = 0;
        cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        DCK(cudaStreamCreateWithPriority(&c.st, cudaStreamNonBlocking, prio_hi));
        DCK(cudaStreamCreateWithPriority(&c.cp, cudaStreamNonBlocking, prio_lo));
        DCK(cudaStreamCreateWithPriority(&c.cpd, cudaStreamNonBlocking, prio_lo));
        DCK(cudaStreamCreateWithPriority(&c.st2, cudaStreamNonBlocking, prio_hi));
        c.est = c.st;
        DCK(cudaStreamCreateWithPriority(&c.cst, cudaStreamNonBlocking, prio_hi));
        DCK(cudaStreamCreateWithPriority(&c.cst2, cudaStreamNonBlocking, prio_hi));
        DCK(cudaEventCreateWithFlags(&c.ev_p0, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_p1, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_e0, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_e1, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_s0, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_s1, cudaEventDisableTiming));
        c.d_elg = (float*)dmalloc(NE * PRED_ROWS * 4);   // ([dsv4-dec1-pfmr]: R rows)
        c.d_epid = (int*)dmalloc(64 * 4);
        c.d_epw = (float*)dmalloc(64 * 4);
        DCHECK(cublasCreate(&c.blas) == CUBLAS_STATUS_SUCCESS, "cublas");
        cublasSetStream(c.blas, c.st);
        cublasSetMathMode(c.blas, CUBLAS_DEFAULT_MATH);
        if (getenv("DSV4_BLASWARM") && atoi(getenv("DSV4_BLASWARM")) == 9 && o.chunk > MAXR) {
            // [dsv4-pf3-lazy] debug: the rejected pf2 warm-up ([dsv4-pf2-blaswarm]: here, in temporary buffers), kept to
            // find why it ended in 'illegal instruction' at the first prefill
            const int mx = std::min(o.chunk, 2048);
            bf16 *tx = nullptr, *tw = nullptr;
            float* ty = nullptr;
            if (cudaMalloc(&tx, (size_t)mx * D * 2) == cudaSuccess && cudaMalloc(&tw, (size_t)2 * INTER * D * 2) == cudaSuccess &&
                cudaMalloc(&ty, (size_t)mx * D * 4) == cudaSuccess) {
                for (int m = 129; m <= mx; m = m < 256 ? m + 32 : m * 3 / 2) {
                    gemm_bf16(c.blas, tx, D, tw, D, ty, 2 * INTER, m, 2 * INTER, D);
                    gemm_bf16(c.blas, tx, INTER, tw, INTER, ty, D, m, D, INTER);
                }
                DCK(cudaStreamSynchronize(c.st));
            }
            cudaGetLastError();
            if (tx) cudaFree(tx);
            if (tw) cudaFree(tw);
            if (ty) cudaFree(ty);
        }
        E->rope_cfg = dsv4_build_rope_cfg(o.maxctx, &E->yarn_factor, &E->yarn_mscale);
        DCK(cudaMemcpyToSymbol(c_rope, &E->rope_cfg, sizeof(Dsv4RopeCfg)));
        if (k == 0) {
            if (E->yarn_factor != 16.0 || E->yarn_mscale != 1.0f || o.maxctx > 1048576)
                logf_("RoPE: on-the-fly FP64 + YaRN factor=%.2f (extra=%.2fx over 1M), attn_mscale=%.4f (0 B VRAM; ctx %d)\n",
                      E->yarn_factor, E->yarn_factor / 16.0, E->yarn_mscale, o.maxctx);
            else
                logf_("RoPE: on-the-fly FP64 native YaRN x16 (0 B VRAM; ctx %d)\n", o.maxctx);
        }
        for (int s = 0; s < 4; s++) {
            g_mtag = 2;
            if (E->lz) {   // [dsv4-ctx-lazy]
                lz_buf_init(c, c.lzb[s], (size_t)E->kvP[s] * kv_page_b(), (size_t)E->kvB[s] * kv_page_b());
                lz_buf_init(c, c.lzb[4 + s], (size_t)E->kvP[s] * ik_page_b(), (size_t)E->kvB[s] * ik_page_b());
                c.src[s].pck = c.src[s].ckv = (bf16*)(uintptr_t)c.lzb[s].va;
                c.src[s].pik = c.src[s].ik = (bf16*)(uintptr_t)c.lzb[4 + s].va;
            } else {
            c.src[s].pck = c.src[s].ckv = (bf16*)dmalloc((size_t)E->kvP[s] * kv_page_b());
            c.src[s].pik = c.src[s].ik = (bf16*)dmalloc((size_t)E->kvP[s] * ik_page_b());
            }
            g_mtag = 1;
            c.tail_kv[s] = (float*)dmalloc(HD * 4);
            c.tail_sc[s] = (float*)dmalloc(HD * 4);
            c.snap_kv[s] = (float*)dmalloc(HD * 4);   // [dsv4-srv-pesnap] (4 KB each)
            c.snap_sc[s] = (float*)dmalloc(HD * 4);
            if (o.dspark) {
                c.sv_kv[s] = (float*)dmalloc((size_t)(MAXR + 1) * HD * 4);
                c.sv_sc[s] = (float*)dmalloc((size_t)(MAXR + 1) * HD * 4);
            }
        }
        if (k == 0 && E_kvpk)   // [dsv4-kvpack]
            logf_("compressed K/V rows: packed 4-bit (DSV4_KV_PACKED=1), %zu B per row and index key instead of %d%s\n",
                  kv_row_b() + ik_row_b(), (HD + IDIM) * 2,
                  getenv("DSV4_NOIDXPF") ? "; DSV4_NOIDXPF ignored (its cuBLAS path reads bf16 rows only)" : "");
        if (E->lz) {   // [dsv4-ctx-lazy] what the base mapping holds (2 MB multiples: a little above the base context)
            for (int s = 0; s < 4; s++)
                E->kvB[s] = E->kvM[s] = std::min<int>(E->kvP[s], (int)std::min(c.lzb[s].mapped / kv_page_b(),
                                                                                c.lzb[4 + s].mapped / ik_page_b()));
            E->ropeB = E->ropeM = o.maxctx;
            if (k == 0) {
                size_t lm = 0;
                for (auto& b : c.lzb) lm += b.cap - b.mapped;
                logf_("context reservation: lazy, K/V mapped for %d of %d positions (RoPE OTF FP64); up to %.0f MB per card "
                      "come from the expert pool when a longer context arrives (DSV4_NOCTXLAZY=1: static)\n",
                      2 * (E->kvB[0] - (E->kvP[0] - E->kvcap[0])) * KVPG, o.maxctx, lm / 1e6);
            }
        }
        const size_t C = o.chunk;
        // R9 borrowing: these buffers in MAXR rows now, the chunk-sized ones carved from the tail slots per prefill
        const bool bw = E->borrow || E->gborrow;   // R19: either borrowing
        const size_t CB = bw ? (size_t)MAXR : C;
        const size_t XBR = std::max({CB * 8192, std::min<size_t>(CB, 512) * 32768, (size_t)MAXR * (32768 + D)});
        g_deq_elems = (size_t)4096 * (NC == 2 ? 16384 : 8192);   // [dsv4-pd2] (below)
        if (bw) E->borrow_bytes = borrow_need(C, o.maxctx);
        c.h = (float*)dmalloc(CB * HC * D * 4);
        for (float** p : {&c.pre, &c.apre, &c.apost, &c.fpre, &c.fpost}) *p = (float*)dmalloc(C * HC * 4);
        c.pre_base = c.pre;
        c.fpre_base = c.fpre;
        c.d_sctx = (StepCtx*)dmalloc(sizeof(StepCtx));
        if (k == NC - 1) c.d_dctx = (DraftCtx*)dmalloc(sizeof(DraftCtx));
        if (k == 0) {
            DCK(cudaHostAlloc(&E->h_sctx, 4 * sizeof(StepCtx), cudaHostAllocPortable));
            DCK(cudaHostAlloc(&E->h_dctx, 4 * sizeof(DraftCtx), cudaHostAllocPortable));
        }
        c.acomb = (float*)dmalloc(C * 16 * 4);
        c.fcomb = (float*)dmalloc(C * 16 * 4);
        c.mix = (float*)dmalloc(std::max<size_t>(C * NMIX, 2048) * 4);
        c.ss = (float*)dmalloc(C * 4);
        c.x = (float*)dmalloc(CB * D * 4);
        c.ao = (float*)dmalloc(CB * D * 4);
        c.qr = (float*)dmalloc(CB * QLR * 4);
        c.qrb = (bf16*)dmalloc((size_t)MAXR * QLR * 2);
        c.kvt = (float*)dmalloc((C + 1) * HD * 4 * 2);
        c.xb = (bf16*)dmalloc(XBR * 2);   // review M2: wo_a input; R8: + decode xq1
        c.xb_n = XBR;
        c.sel = (int*)dmalloc(CB * ITOPK * 4);
        c.cand = (int*)dmalloc(CB * (size_t)CAND_K * sizeof(int));
        c.ids = (int*)dmalloc(C * TOPK * 4);
        c.rows = (int*)dmalloc(C * TOPK * 4);
        c.rw = (float*)dmalloc(C * TOPK * 4);
        c.rwt = (float*)dmalloc(C * TOPK * 4);
        c.f32tmp = (float*)dmalloc((size_t)MAXR * 32768 * 4);
        c.xbs = (bf16*)dmalloc((size_t)MAXR * 8192 * 2);   // R18: the shared expert's linq scratch on st2
        c.f32s = (float*)dmalloc((size_t)MAXR * 8192 * 4);
        c.f32tmp2 = (float*)dmalloc((size_t)MAXR * 32768 * 4);
        c.d_pbuf = (float*)dmalloc(((size_t)PRED_ROWS * (D + NE) + 2 * PRED_STRIDE) * 4);
        DCK(cudaEventCreateWithFlags(&c.ev_p2, cudaEventDisableTiming));
        {
            std::vector<float> one(C, 1.f);
            c.ones = (float*)dmalloc(C * 4);
            DCK(cudaMemcpy(c.ones, one.data(), C * 4, cudaMemcpyHostToDevice));
        }
        // [dsv4-pd2] two cards' shares are 32 heads: wq_b + wo_a dequantized together need
        // 37.7 M elements, more than 4096x8192. Only there: the size also sets how many experts of a prompt are
        // summed together, so a larger one changes the text of three and four cards (and takes 64 MB of each)
        c.deq_elems = g_deq_elems;
        if (!bw) {   // prefill only
            c.deq = (bf16*)dmalloc(c.deq_elems * 2);
            c.w13 = (bf16*)dmalloc((size_t)2 * INTER * D * 2);
            c.w2 = (bf16*)dmalloc((size_t)D * INTER * 2);
        }
        for (int i = 0; i < NST; i++) {
            if (!bw) c.stage[i] = (uint8_t*)dmalloc(XB);
            DCK(cudaEventCreateWithFlags(&c.st_ready[i], cudaEventDisableTiming));
            DCK(cudaEventCreateWithFlags(&c.st_free[i], cudaEventDisableTiming));
        }
        DCK(cudaEventCreateWithFlags(&c.ev, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_dyn, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_brw, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_route, cudaEventDisableTiming));
        if (k == 0) DCK(cudaEventCreateWithFlags(&c.ev_emb, cudaEventDisableTiming));
        if (E->has_images()) c.d_img = (uint8_t*)dmalloc((size_t)std::max(o.chunk, MAXR));   // [dsv4-images]
        DCK(cudaEventCreateWithFlags(&c.ev_eg, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_eg1, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_eg_buf[0], cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_eg_buf[1], cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_idx0, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_idx1, cudaEventDisableTiming));
        DCK(cudaEventCreate(&c.tp0));
        DCK(cudaEventCreate(&c.tp1));
        DCK(cudaEventCreate(&c.ev_h2d0));
        DCK(cudaEventCreate(&c.ev_h2d1));
        // (review pf3 L5: pfx_bound mirrors these layouts: change both together)
        // phase region: max of attention (sub 512 queries: q, o 2 x 512 x 32768 x 4, o2 512 x 8192 x 4),
        // indexer (64 x 32 x maxctx x 4 + 64 x maxctx x 4 x 2), MoE (C x (5120 x 2 + 4608 x 4 + 2304 x 4 + 2304 x 2 +
        // 5120 x 4)), engram (1024 x 24 x 256 x 4 + 1024 x 25600 x 4)
        size_t att = (size_t)2 * 512 * 32768 * 4 + (size_t)512 * 8192 * 4;
        size_t idx = idx_ws(o.maxctx);   // [dsv4-rel2-p1b]
        size_t moe = C * ((size_t)D * 2 + 2 * INTER * 4 + INTER * 4 + INTER * 2 + (size_t)D * 4);
        size_t egb = (size_t)1024 * EG_ROWS * EG_HD * 4 + (size_t)1024 * (HC + 1) * D * 4;
        c.phase_bytes = std::max({att + idx, moe, egb, (size_t)C * D * 4 * 2});
        c.phase = (char*)dmalloc(c.phase_bytes);
        c.dws.h = c.h; c.dws.x = c.x; c.dws.ao = c.ao; c.dws.qr = c.qr; c.dws.xb = c.xb; c.dws.xb_n = c.xb_n; c.dws.sel = c.sel; c.dws.cand = c.cand;
        c.dws.deq = c.deq; c.dws.w13 = c.w13; c.dws.w2 = c.w2;
        for (int i = 0; i < NST; i++) c.dws.stage[i] = c.stage[i];
        c.big = !bw;
        {
            size_t rb = (size_t)MAXR * TOPK * 8 + (size_t)MAXR * D * 4;
            c.d_rpack = (char*)dmalloc(rb);
            c.d_cnt = (int*)dmalloc(256);   // 64 ints: [0..3] route/misc + [4..23] k_hc_fused_r6 barriers
            c.d_xqs = (bf16*)dmalloc((size_t)MAXR * D * 2);
            c.d_obf = (bf16*)dmalloc((size_t)MAXR * NH * HD * 2);
            DCK(cudaMemset(c.d_cnt, 0, 256));
            DCK(cudaHostAlloc(&c.h_rpack, rb, cudaHostAllocPortable));
        }
        DCK(cudaHostAlloc(&c.h_x, (size_t)MAXR * D * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&c.h_ids, (size_t)MAXR * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&c.h_w, (size_t)MAXR * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&c.h_y, (size_t)MAXR * D * 4, cudaHostAllocPortable | cudaHostAllocMapped));
        DCK(cudaHostGetDevicePointer((void**)&c.d_hy_map, c.h_y, 0));
        c.d_cpflag = (int*)dmalloc((size_t)NL * 16 * 4);
        DCK(cudaMemset(c.d_cpflag, 0, (size_t)NL * 16 * 4));
        if (E->asplit) {
            g_mtag = 9;
            c.rx1 = xalloc_shared(E, Engine::XB_X1, (size_t)MAXR * X1W * 16);
            c.rx1a = xalloc_shared(E, Engine::XB_X1A, (size_t)MAXR * X1AW * 16);
            c.rx2 = xalloc_shared(E, Engine::XB_X2, (size_t)NC * MAXR * x2w_of(NC) * 16);
            c.rx3 = (uint4*)xalloc(E, (size_t)NC * MAXR * x3w_of(NC) * 16);
            xzero(E, c.rx1, (size_t)MAXR * X1W * 16);
            xzero(E, c.rx1a, (size_t)MAXR * X1AW * 16);
            xzero(E, c.rx2, (size_t)NC * MAXR * x2w_of(NC) * 16);
            xzero(E, c.rx3, (size_t)NC * MAXR * x3w_of(NC) * 16);
            c.d_ysl = (float*)dmalloc((size_t)MAXR * wob_max(NC) * 4);   // [dsv4-nc2] was MAXR * 1728 * 4
            c.rxh = (uint4*)xalloc(E, (size_t)MAXR * 7008 * 16);   // Wave 4C: MAXR rows for multi-R static graph hand-off
            c.rxc = (uint4*)xalloc(E, (size_t)MAXR * ((size_t)(CAND_K + 2) / 3) * 16 + 64);
            c.rxx = (uint4*)xalloc(E, (size_t)((D + 2) / 3) * 16);
            xzero(E, c.rxh, (size_t)MAXR * 7008 * 16);
            xzero(E, c.rxc, (size_t)MAXR * ((size_t)(CAND_K + 2) / 3) * 16 + 64);
            xzero(E, c.rxx, (size_t)((D + 2) / 3) * 16);
            if (E->xsplit || E->psplit) {
                const size_t w4 = (size_t)MAXR * ((D + 2 * TOPK + 2) / 3), w5 = (size_t)NC * MAXR * TOPK;
                c.rx4 = xalloc_shared(E, Engine::XB_X4, w4 * 16);
                c.rx5 = (uint4*)xalloc(E, w5 * YW * 16);
                c.rx5h = (uint4*)xalloc(E, w5 * 16);
                xzero(E, c.rx4, w4 * 16);
                xzero(E, c.rx5, w5 * YW * 16);
                xzero(E, c.rx5h, w5 * 16);
            }
            g_mtag = 1;
            const size_t SN[3] = {(size_t)NH * HD, (size_t)OG * OLR, (size_t)D}, SK[3] = {QLR, OLR * 4, (size_t)OG * OLR};
            for (int i = 0; i < 3; i++) {
                c.stg_w[i] = (uint8_t*)dmalloc(SN[i] * SK[i]);
                // [dsv4-rel-q8]: Q8_0 weights carry an fp16 scale per row and 32 columns
                c.stg_s[i] = (uint8_t*)dmalloc(o.gguf_model.empty() ? (SN[i] / 32) * (SK[i] / 32) : SN[i] * (SK[i] / 32) * 2);
            }
        }
        c.d_gu = (float*)dmalloc((size_t)MAXR * TOPK * 2 * INTER * 4);
        c.d_hh = (float*)dmalloc((size_t)MAXR * TOPK * INTER * 4);
        c.d_yx = (float*)dmalloc((size_t)MAXR * TOPK * D * 4);
        if (E->fp4_mma) {   // Wave 2: lossless MXFP4 MMA scratch (~38 MB/card; separate H2D/D2H buffers = zero c.cp/c.cpd race!)
            c.fp4_tmp_h2d = (uint8_t*)dmalloc(XB);
            c.fp4_tmp_d2h = (uint8_t*)dmalloc(XB);
            c.d_mx_plan = (Mxfp4Plan*)dmalloc(sizeof(Mxfp4Plan));
            c.d_mx_xb = (bf16*)dmalloc((size_t)MAXR * D * 2);
            c.d_mx_hb = (bf16*)dmalloc((size_t)MAXR * TOPK * INTER * 2);
        }
        c.d_shg = (float*)dmalloc((size_t)MAXR * 3 * INTER * 4);
        c.d_shy = (float*)dmalloc((size_t)MAXR * D * 4);
        c.part = (float*)dmalloc((size_t)MAXR * NH * 32 * (HD + 2) * 4);
        if (k == 0) c.d_embrow = (bf16*)dmalloc(C * D * 2);
        c.d_egrows = (uint8_t*)dmalloc((size_t)1024 * EG_ROWS * 264 + 16);   // +16: k_eg_decode reads 1 byte past a row
        c.d_egoff = (int*)dmalloc((size_t)1024 * EG_ROWS * 4);
        c.d_egbits = (uint8_t*)dmalloc((size_t)1024 * EG_ROWS);
        c.d_cb = (float*)dmalloc(5 * 16 * 4);
        DCK(cudaMemcpy(c.d_cb, E->cb, sizeof E->cb, cudaMemcpyHostToDevice));
        if (E->gg) {
            gg_card_init(E, c);   // R16 [dsv4-gguf-iq]
            if (!g_gg_fp32 || g_gq8) {   // R21 [dsv4-r21-dp4a] (review r21 L4: none with the fp32 kernel chosen at start, so the
                // off-switch sizes the pools as before R21; a later "set gg_fp32 0" then stays on fp32: no buffers)
                c.d_q8 = (int8_t*)dmalloc((size_t)MAXR * (D + TOPK * INTER));
                c.d_q8s = (float*)dmalloc((size_t)MAXR * (D + TOPK * INTER) / 32 * 4);
            }
        }
        c.d_tok = (int*)dmalloc(C * 4);
        c.d_nll = (float*)dmalloc(C * 4);
        DCK(cudaFuncSetAttribute(KR_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, AT_SMEM));
        DCK(cudaFuncSetAttribute(KR_attn_s, cudaFuncAttributeMaxDynamicSharedMemorySize, AT_SMEM));   // [dsv4-dec3-atts]
        DCK(cudaFuncSetAttribute(KR_attn_s, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));   // (review atts L1: 2 blocks per SM)
        DCK(cudaFuncSetAttribute(KR_attn_o, cudaFuncAttributeMaxDynamicSharedMemorySize, AT_SMEM));   // [dsv4-dec2-attl] off path
        DCK(cudaFuncSetAttribute(KR_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, TC_SMEM));
        DCK(cudaFuncSetAttribute(KR_attn_tc2, cudaFuncAttributeMaxDynamicSharedMemorySize, TC2_SMEM));   // [dsv4-pf-attn2]
    }
    xgate_init();   // (test hook: two ranks on one card)
    ldtl("cards (streams, cuBLAS, workspaces)");   // R24 [dsv4-r24-load] load timeline
