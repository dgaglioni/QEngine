// DSV4 engine: create(), part: host tiers (Engram tables, pinned host experts), lanes, graphs, the end of the load. Lines 1549-2411 of load.cuh before the split.
// A piece of the body of create() in load.cuh, included inside the function in a fixed order; not a standalone
// header: it uses create()'s locals (E, o, st, pk, NC, XB, lb, t0, ldtl, can_peer, p2p_fail, hot_conv, ...).
    // ---- host tiers: Engram tables first (pageable), then the pinned experts
    {
        auto t1 = clk::now();
        load_hash(E);
        const Json& ej = pk["engram"];
        E->eg_nvme = ej.has("source") && ej["source"].str == "checkpoint";
        std::string eg_weight_path[2];
        size_t etot = 0;
        if (E->eg_nvme && E->gm) {   // [dsv4-rel-q6k]: the GGUF's Q6_K tables (load_gguf_model.h opened them)
            for (int li = 0; li < 2; li++) {
                E->egr.fdw[li] = E->gm->eg_fd[li];
                E->egr.offw[li] = E->gm->eg_off[li];
                E->eg[li].nrows = E->gm->eg_rows[li];
                eg_weight_path[li] = E->gm->eg_path[li];
            }
            E->egr.q6k = E->eg_q6k = true;
            eg_mirror_open(E);
            E->egr.start(eg_threads());
            DCK(cudaHostAlloc(&E->h_egraw, (size_t)o.chunk * 48 * 264, cudaHostAllocPortable));
            if (E->egr.uring) logf_("engram: Q6_K rows read from the GGUF with O_DIRECT (io_uring: %d threads x %d in flight)\n", E->egr.nur, eg_uqd());
            else logf_("engram: Q6_K rows read from the GGUF with O_DIRECT (%d I/O threads)\n", eg_threads());
        } else if (E->eg_nvme) {
            std::string scale_path[2];
            for (int li = 0; li < 2; li++) {
                int l = li == 0 ? 1 : 14;
                for (int k2 = 0; k2 < 2; k2++) {
                    std::string nm = "layers." + std::to_string(l) + ".engram.embed." + (k2 ? "scale" : "weight");
                    size_t off = 0;
                    std::string path = st.file_of(st.get(nm).data, &off);
                    if (k2 == 1) scale_path[li] = path;
                    else eg_weight_path[li] = path;
                    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
                    if (fd < 0) {   // review r7 M6: no O_DIRECT here (tmpfs, FUSE): buffered reads (page cache)
                        logf_("warning: O_DIRECT open %s: %s; buffered Engram reads\n", path.c_str(), strerror(errno));
                        fd = open(path.c_str(), O_RDONLY);
                    }
                    DCHECK(fd >= 0, "open %s: %s (the checkpoint is mapped, so this should not happen)", path.c_str(), strerror(errno));
                    (k2 ? E->egr.fds[li] : E->egr.fdw[li]) = fd;
                    (k2 ? E->egr.offs[li] : E->egr.offw[li]) = off;
                }
                E->eg[li].nrows = (size_t)ej["rows"][li].i();
            }
            // Wave 1: preload native FP8 Engram scales (5.72 GiB) into RAM -> 2x fewer NVMe IOPS, 100% lossless!
            const char* esr = getenv("DSV4_EG_SCALE_RAM");
            const bool want_sram = esr ? (atoi(esr) != 0) : (mem_avail_gib() > 48.0);
            if (want_sram) {
                const auto ts0 = clk::now();
                bool ok0 = E->egr.scale_ram.load(0, scale_path[0], E->egr.offs[0], E->eg[0].nrows);
                bool ok1 = ok0 && E->egr.scale_ram.load(1, scale_path[1], E->egr.offs[1], E->eg[1].nrows);
                if (ok0 && ok1) {
                    E->egr.use_scale_ram = true;
                    const size_t sb = E->egr.scale_ram.bytes[0] + E->egr.scale_ram.bytes[1];
                    etot += sb;
                    logf_("engram: preloaded native FP8 scales in RAM (%.2f GiB in %.1f s -> 2x fewer NVMe IOPS)\n",
                          sb / 1073741824.0, ms_since(ts0) / 1e3);
                } else {
                    E->egr.scale_ram.release();
                    logf_("warning: engram scale RAM preload failed: falling back to NVMe scale reads\n");
                }
            }
            E->egr.start(eg_threads());
            DCK(cudaHostAlloc(&E->h_egraw, (size_t)o.chunk * 48 * 264, cudaHostAllocPortable));
            if (E->egr.uring)   // (review pf10 L6)
                logf_("engram: lossless FP8 rows read from the checkpoint with O_DIRECT (io_uring: %d threads x %d in flight)\n", E->egr.nur, eg_uqd());
            else logf_("engram: lossless FP8 rows read from the checkpoint with O_DIRECT (%d I/O threads)\n", eg_threads());
        }
        for (int li = 0; li < 2 && !E->eg_nvme; li++) {
            EgTable& T = E->eg[li];
            T.bits = (int)ej["bits"].i();
            T.rowbytes = 8 + 32 * T.bits;
            T.nrows = (size_t)ej["rows"][li].i();
            size_t b = T.nrows * T.rowbytes;
            T.base = (uint8_t*)mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            DCHECK(T.base != MAP_FAILED, "engram alloc %zu", b);
            // no MADV_HUGEPAGE: with most of the RAM pinned, THP compaction made this read 6x slower (965 s)
            read_into(o.packed + "/engram_" + std::to_string(li) + ".bin", T.base, b);
            etot += b;
            T.hot_bits = (int)ej["hot_bits"].i();
            if (T.hot_bits) {
                T.hot_rowbytes = 8 + 32 * T.hot_bits;
                std::string ids = rd_file(o.packed + "/engram_hot_" + std::to_string(li) + ".ids");
                T.hot_ids.resize(ids.size() / 8);
                memcpy(T.hot_ids.data(), ids.data(), ids.size());
                size_t hb = T.hot_ids.size() * T.hot_rowbytes;
                T.hot = (uint8_t*)malloc(hb);
                read_into(o.packed + "/engram_hot_" + std::to_string(li) + ".bin", T.hot, hb);
                etot += hb + ids.size();
            }
        }
        logf_("engram tables: %.2f GiB in %.1f s\n", etot / 1073741824.0, ms_since(t1) / 1e3);
        t1 = clk::now();
        size_t tot = 0;
        // RAM plan (review r4 M5): needed = host experts not resident + checkpoint copies (demoted / degraded);
        // optional = the pack copies of resident pool experts. Over the budget: the best-ranked pool residents lose
        // their copy and stay static.
        auto isck = [](const Layer& W, int e) { return !W.ck.empty() && W.ck[e]; };
        // review r16 M1: in an M23 pack the experts the pool will start with (top ranks per layer) get their own host
        // copies, which the RAM plan may leave out up front (the expert then stays static in its slot) and the memory guard
        // can drop later; the other host experts live in per-layer arenas
        const bool m23pool = E->pfmt == XF_M23 && !E->dyn_fp4 && o.dyn;
        if (m23pool)
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                W.inpool.assign(NE, 0);
                W.own.assign(NE, 0);
                std::vector<int> ord;
                for (int e = 0; e < NE; e++)
                    if (W.hfmt[e] >= 0 && W.h_slot[e] < 0 && W.h_dslot[e] < 0) ord.push_back(e);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return W.rank[a] < W.rank[b]; });
                for (size_t i = 0; i < ord.size() && i < W.dpool.size(); i++) W.inpool[ord[i]] = 1;
            }
        auto pooled = [&](const Layer& W, int e) { return (E->dyn_fp4 || m23pool) && !W.inpool.empty() && W.inpool[e]; };
        {
            // review r6 M5: the budget was taken before the Engram tables were read into RAM, and the admission
            // bounce buffers are pinned beside the experts: both come off it here
            const double fixed = (double)etot + (E->dyn_fp4 ? (double)NC * XJ_PER_CARD * XJ_BYTES : 0.0) +   // r7 L11
                                 (E->m23conv ? m23_conv_bytes() : 0.0) +   // review r16 L6
                                 // no P2P: prefill partial-sum host rows of every card (1x chunk with Wave 6b hsum)
                                 (E->hostx ? (double)NC * std::max(o.chunk, MAXR) * D * 4 : 0.0);
            double budget = E->hbudget - fixed;
            double need = 0, opt = 0;
            std::vector<std::pair<int, int>> optl;   // (rank, l * NE + e)
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                for (int e = 0; e < NE; e++) {
                    if (W.h_dslot[e] >= 0) continue;   // R8: cb3 band resident, no host copy needed
                    if (m23pool && pooled(W, e)) {   // review r16 M1
                        opt += expert_bytes((XFmt)W.hfmt[e]);
                        optl.push_back({W.rank[e], l * NE + e});
                        continue;
                    }
                    if (isck(W, e) || (W.hfmt[e] < 0 && W.h_slot[e] < 0)) need += XB;
                    else if (W.hfmt[e] >= 0 && W.h_slot[e] < 0) need += expert_bytes((XFmt)W.hfmt[e]);
                    else if (W.hfmt[e] >= 0 && pooled(W, e)) {
                        opt += expert_bytes((XFmt)W.hfmt[e]);
                        optl.push_back({W.rank[e], l * NE + e});
                    }
                }
            }
            int ndrop = 0;
            E->nocopy.assign((size_t)NL * NE, 0);
            if (E->gm && need + opt > budget) {   // [dsv4-rel-ram]: GGUF: experts without a host copy run from the file
                // first the hottest part of the pool's seed set (top ranks per layer: they start in VRAM and stay
                // there, static), then the rarest by rank; an expert without a copy is read from the GGUF mapping by
                // the lane and re-packed for admissions. [dsv4-rel-rampin] ❌ (DSV4_RAMPIN < 1: only that top fraction
                // of each layer's seeds goes first): at 0.5 the hit came back (0.74 / 0.77 / 0.72) but ~3,600 experts
                // ran from the mapping in 4 KB faults (33-50K major faults per pass, lane 7-13 GB/s: 18 / 19 / 8 tok/s
                // vs 84 / 66 / 43 at 1). Default 1 (every seed pinned) until the cold tail leaves the fault path
                static const double pinf = std::clamp(getenv("DSV4_RAMPIN") ? atof(getenv("DSV4_RAMPIN")) : 1.0, 0.0, 1.0);   // ram3 ❌ at 0.5: default 1 (ram2)
                std::vector<std::tuple<int, int, int>> cand;   // (class 0 pinned seed / 1 other, -rank, l * NE + e)
                for (int l = 0; l < NL; l++) {
                    Layer& W = E->L[l];
                    std::vector<int> ord;
                    for (int e = 0; e < NE; e++)
                        if (W.hfmt[e] >= 0 && W.h_slot[e] < 0 && W.h_dslot[e] < 0) ord.push_back(e);
                    std::sort(ord.begin(), ord.end(), [&](int x, int y) { return W.rank[x] < W.rank[y]; });
                    const size_t npin = (size_t)(pinf * (double)W.dpool.size() + 0.5);
                    for (size_t i = 0; i < ord.size(); i++)
                        cand.push_back({i < npin ? 0 : 1, i < npin ? 0 : -W.rank[ord[i]], l * NE + ord[i]});
                }
                std::sort(cand.begin(), cand.end());
                // review rel2 M1: the exclusive swap's home ring is reserved before the copies are dropped (it was added
                // after, so the plan ended over budget)
                const bool gsw = E->o.swap && E->psplit && o.dyn && getenv("DSV4_GSWAP") && atoi(getenv("DSV4_GSWAP")) != 0;
                const int NH = std::max(8, atoi(getenv("DSV4_GSWAP_HOMES") ? getenv("DSV4_GSWAP_HOMES") : "48"));
                std::map<size_t, int> nsz;
                for (int l = 0; l < NL; l++) nsz[expert_bytes(pool_fmt(E, l))]++;
                if (gsw)
                    for (auto& [sz, nl] : nsz) need += (double)NH * (double)sz;
                double nat = 0;
                int nseed = 0;
                for (auto& t : cand) {
                    if (need + opt <= budget) break;
                    const int le = std::get<2>(t);
                    const double xb = (double)expert_bytes((XFmt)E->L[le / NE].hfmt[le % NE]);
                    E->nocopy[le] = 1;
                    need -= xb;
                    nat += xb;
                    nseed += std::get<0>(t) == 0;
                    ndrop++;
                }
                // [dsv4-rel-xswap]: exclusive swap: the seeds without a copy stay dynamic (an evicted one goes D2H into a
                // free home), so the RAM saved is the resident set's. 🟡 xs1 (122 GiB hog): 79.61 / 67.55 / 42.45 vs ram2
                // 83.69 / 65.92 / 43.28 tok/s: narrative hit 0.45 -> 0.61 but the lane slower per byte (69 vs 93 GB/s:
                // the rare copy-less tail on the fault path, swap D2H); the home ring ran dry (1,846 swaps, 1,750 back).
                // Opt-in DSV4_GSWAP=1 until the cold tail leaves the fault path
                E->gswap = gsw;
                logf_("host RAM: %d experts (%.2f GiB) without a host copy (%d of them start in VRAM%s): the "
                      "others are read from the GGUF files (page cache) when routed to the CPU lane, re-packed for admissions\n",
                      ndrop, nat / 1073741824.0, nseed, E->gswap ? ", dynamic: exclusive swap" : " and stay there");
                if (E->gswap) {   // a ring of free homes per expert size; each swap takes one, each admitted copy gives one
                    double hb = 0;
                    for (auto& [sz, nl] : nsz)
                        for (int i = 0; i < NH; i++) {
                            int npg = 0;
                            uint8_t* b = host_alloc(sz, &npg);
                            if (npg) { host_free(b); break; }
                            E->ghome[sz].push_back(b);
                            hb += (double)sz;
                        }
                    logf_("exclusive swap: %d free homes per expert size (%zu sizes, %.2f GiB)\n", NH, nsz.size(), hb / 1073741824.0);
                }
            }
            // Phase-2 Wave 1: Auto Zero-Swap Full-Copy Mode (multi-rig portable):
            // When ALL resident host copies fit inside budget with >= 24 GiB extra headroom (e.g. 340+ GiB hosts),
            // keep 100% of W.hx[e] intact and disable E->swap: eliminates 100% of D2H PCIe swaps (-50% total PCIe
            // tier traffic), cuts admission latency from 4 passes -> 1 pass, and makes 100% of VRAM slots zero-D2H
            // SeedTier seedable! Smaller-RAM rigs cleanly stay on the swap-home path below.
            const bool zero_swap_want = seedtier::env_switch(getenv("DSV4_ZERO_SWAP"), true);
            const bool all_hx_fit = zero_swap_want && E->ckpt_native && E->swap && !m23pool &&
                                    (need + opt <= budget - 24.0 * 1073741824.0);
            if (all_hx_fit) {
                E->swap = false;
                logf_("zero-swap tier: keeping all resident FP4 host copies in RAM (%.2f + %.2f = %.2f GiB <= %.2f GiB budget; "
                      "0 D2H swaps, 1-pass H2D visibility, 100%% zero-D2H seedable)\n",
                      need / 1073741824.0, opt / 1073741824.0, (need + opt) / 1073741824.0, budget / 1073741824.0);
            }
            // Native FP4 swap tier + Zero-D2H SeedTier (for smaller-RAM rigs where all_hx_fit is false):
            // Keep swap_home_keep (64-256) pinned buffers as free E->hfree homes for decode dyn_apply swaps,
            // PLUS up to 1,600 coldest non-tail resident host copies intact when surplus host RAM > 48 GiB so
            // prefill SeedTier evicts with ZERO concurrent D2H PCIe DMA (prevents AMD EPYC/ESXi full-duplex PCI SERR!).
            const bool trim_swap_homes = E->ckpt_native && E->swap && !m23pool;
            const int swap_home_keep = (budget - need > 48.0 * 1073741824.0) ? 256
                                     : (budget - need > 24.0 * 1073741824.0) ? 128 : 64;
            const double seed_surplus = budget - need - (double)swap_home_keep * (double)XB - 48.0 * 1073741824.0;
            const int seed_hx_keep = (trim_swap_homes && g_seedtier && seed_surplus > 0.0)
                                   ? std::min(1600, std::max(0, (int)(seed_surplus / (double)XB)))
                                   : 0;
            const int total_copy_keep = swap_home_keep + seed_hx_keep;
            if (need + opt > budget || trim_swap_homes) {
                std::sort(optl.begin(), optl.end());
                int nnt = 0;   // review r13 L1: only non-tail, non-lzone copies can become homes
                for (auto& pr : optl) {
                    const int gs = E->L[pr.second / NE].h_slot[pr.second % NE];
                    nnt += (!in_tail(E, gs) && !in_lzone(E, gs));
                }
                // review r20 M1: a static M23 / GGUF pool expert must get a slot outside the borrowable tail (the
                // seeding puts static experts there first): per layer at most as many drops as such slots
                std::vector<int> nsa(NL, 0), ndl(NL, 0);
                if (m23pool)
                    for (int l = 0; l < NL; l++)
                        for (int g : E->L[l].dpool) nsa[l] += !in_gtail(E, g);
                for (auto& pr : optl) {
                    if (!trim_swap_homes && need + opt <= budget) break;
                    Layer& W = E->L[pr.second / NE];
                    int e = pr.second % NE;
                    if (in_tail(E, W.h_slot[e]) || in_lzone(E, W.h_slot[e])) continue;   // review r9 H1 + P0-1.3 lzone keeps host copy
                    if (E->swap && nnt - ndrop <= total_copy_keep) break;   // R13 + Zero-D2H SeedTier: keep homes + coldest copies
                    if (m23pool) {   // review r16 M1: seeded from the checkpoint, static in its slot, no host copy
                        if (ndl[pr.second / NE] >= nsa[pr.second / NE]) continue;   // review r20 M1
                        ndl[pr.second / NE]++;
                        E->nocopy[pr.second] = 1;
                        opt -= expert_bytes((XFmt)W.hfmt[e]);
                        ndrop++;
                        continue;
                    }
                    if (E->swap) {   // R13: stays in the pool without a host copy (the swap tier evicts it via D2H)
                        E->nocopy[pr.second] = 1;
                        opt -= expert_bytes((XFmt)W.hfmt[e]);
                        ndrop++;
                        continue;
                    }
                    for (size_t j = 0; j < W.dyn_e.size(); j++)
                        if (W.dyn_e[j] == e) {   // nothing pending at load time: drop the pool entry
                            W.dpool.erase(W.dpool.begin() + j);
                            W.dyn_e.erase(W.dyn_e.begin() + j);
                            W.pend_e.erase(W.pend_e.begin() + j);
                            W.pend_job.erase(W.pend_job.begin() + j);
                            W.pend_t.erase(W.pend_t.begin() + j);
                            if (!W.pend_m.empty()) { W.pend_m.erase(W.pend_m.begin() + j); W.pend_h.erase(W.pend_h.begin() + j); }
                            DCK(cudaEventDestroy(W.pend_ev[j]));
                            W.pend_ev.erase(W.pend_ev.begin() + j);
                            break;
                        }
                    W.inpool[e] = 0;
                    opt -= expert_bytes((XFmt)W.hfmt[e]);
                    ndrop++;
                }
            }
            logf_("host RAM plan: needed %.2f GiB + pool copies %.2f GiB, budget %.2f GiB (after %.2f GiB Engram + bounce)"
                  " (%d %s)\n", need / 1073741824.0, opt / 1073741824.0, budget / 1073741824.0,
                  fixed / 1073741824.0, ndrop, E->swap ? "resident slots dynamic-no-copy" : "pool slots made static");
            if (need + opt > budget)   // review r6 M6: say how much is missing; the memory guard frees pool copies later
                logf_("warning: host RAM plan is %.2f GiB OVER the budget (pageable fallback; the memory guard drops "
                      "resident pool copies if MemAvailable falls below 8 GiB). Use a smaller pack or free RAM.\n",
                      (need + opt - budget) / 1073741824.0);
            // R13 (OOM incident R13-7: an over-budget DSpark load ran into the kernel OOM killer, which also took the
            // desktop): what is still to be allocated must fit in MemAvailable - DSV4_HOSTGUARD_GIB (default 4) now,
            // else stop the load with the reason instead of allocating pageable memory past it
            double done = 0;   // checkpoint copies already allocated at the slot phase (counted in need)
            for (int l = 0; l < NL; l++)
                for (int e = 0; e < NE; e++)
                    if (isck(E->L[l], e) && E->L[l].hx[e]) done += XB;
            static const double hg = getenv("DSV4_HOSTGUARD_GIB") ? atof(getenv("DSV4_HOSTGUARD_GIB")) : 4.0;
            // DSV4_RAM_RESERVE_GIB: test hook, pretends that much less is available (checks the refusal paths)
            const double rsv = !o.ram_reserve_off && getenv("DSV4_RAM_RESERVE_GIB") ? atof(getenv("DSV4_RAM_RESERVE_GIB")) : 0.0;
            const double G = 1073741824.0, ma = mem_avail_gib();
            // review r13 L2: the up to 32 own swap homes allocated after this check count too
            // R16 [dsv4-gguf-iq] review L4: the GGUF loader's per-thread read buffers (freed after the load) count too
            const double av = ma * G - rsv * G,
                         left = need + opt - done + (E->swap ? 32.0 * XB : 0.0) + (E->gg ? (double)gg_load_scratch(E) : 0.0);
            const bool known = ma >= 0;   // review r13 L3: a reserve above MemAvailable is "negative", not "unknown"
            // an opt-in feature that leaves < 8 GiB free is refused (one line, the load restarts without it), before
            // the bulk of the host experts is allocated
            if (known && o.dspark && left > av - 8.0 * G && o.reload_without_dspark) {
                logf_("DSpark refused: with its drafter the load still needs %.2f GiB of host RAM, MemAvailable is %.2f GiB "
                      "(< 8 GiB would be left): loading again without DSpark\n", left / G, av / G);
                o.reload_without_dspark();
            }
            if (known && left > av - 8.0 * G && left <= av - hg * G)
                logf_("WARNING host RAM: %.2f GiB to load, MemAvailable %.2f GiB: only %.2f GiB will be left (< 8)\n",
                      left / G, av / G, (av - left) / G);
            if (known && left > av - hg * G) {
                fprintf(stderr, "error: host RAM: the load still needs %.2f GiB but MemAvailable is %.2f GiB (guard %.1f GiB)%s. "
                        "Free host RAM or use a smaller pack; stopping before the OOM killer would.\n",
                        left / 1073741824.0, av / 1073741824.0, hg,
                        o.dspark ? " - DSpark's drafter moved experts to host RAM: run without --dspark" : "");
                exit(3);
            }
        }
        // R24 [dsv4-r24-load]: GGUF or native --ckpt host copies: the read of a layer overlaps the next layer's pinning
        const bool ld_async = (E->gg || E->ckpt_native) && !E->m23conv && !(getenv("DSV4_LDSYNC") && atoi(getenv("DSV4_LDSYNC")) != 0);
        std::thread ld_th;
        for (int l = 0; l < NL; l++) {
            Layer& W = E->L[l];
            size_t b = 0;
            // only the experts that are not resident in VRAM (file offsets: all host experts in id order)
            std::vector<std::pair<size_t, size_t>> runs;   // (file offset, bytes) of the needed experts
            size_t foff = 0;
            std::vector<std::pair<int, uint8_t*>> own_todo;   // R16 M23 or native --ckpt: own copies read with the layer
            for (int e = 0; e < NE; e++)
                if (W.hfmt[e] >= 0 && !isck(W, e)) {
                    size_t xb = expert_bytes((XFmt)W.hfmt[e]);
                    if (m23pool && pooled(W, e)) {   // review r16 M1: own allocation, or none (static, seeded from the checkpoint)
                        if (!E->nocopy[(size_t)l * NE + e]) {
                            uint8_t* d1 = host_alloc(xb, &E->n_pageable);
                            if (E->m23conv) own_todo.push_back({e, d1});
                            else read_runs(o.packed + "/experts_l" + std::to_string(l) + ".bin", d1, {{foff, xb}});
                            W.hx[e] = d1;
                            W.own[e] = 1;
                            tot += xb;
                        }
                    } else if (W.h_slot[e] < 0 && W.h_dslot[e] < 0 && !(E->gm && E->nocopy[(size_t)l * NE + e])) {
                        b += xb;
                        runs.push_back({foff, xb});
                    } else if (pooled(W, e) && E->nocopy[(size_t)l * NE + e]) {   // R13: no copy (swap tier)
                        W.hfmt[e] = -1;   // (foff below still advances by this expert's bytes: xb taken above)
                    } else if (pooled(W, e)) {   // resident pool expert: own allocation (the memory guard can drop it)
                        uint8_t* d1 = host_alloc(xb, &E->n_pageable);
                        if (E->ckpt_native) own_todo.push_back({e, d1});
                        else read_runs(o.packed + "/experts_l" + std::to_string(l) + ".bin", d1, {{foff, xb}});
                        W.hx[e] = d1;
                        if (W.own.empty()) W.own.assign(NE, 0);
                        W.own[e] = 1;
                        tot += xb;
                    }
                    foff += xb;
                }
            if (!b) {
                if (E->m23conv && !own_todo.empty()) m23_convert_list(E, l, own_todo);
                else if (E->ckpt_native && !own_todo.empty()) ckpt_read_fp4_experts(E, l, own_todo);
                continue;
            }
            const auto ta0 = clk::now();
            uint8_t* ar = host_alloc(b, &E->n_pageable);
            g_ld_alloc_ms += ms_since(ta0);   // [dsv4-rel-load128]: pinning (cudaHostAlloc) of the layer's arena
            const auto tc0 = clk::now();
            auto ggwant = [](Engine* E2, int l2, int e) {
                const Layer& W2 = E2->L[l2];
                return W2.hfmt[e] >= 0 && !(!W2.ck.empty() && W2.ck[e]) && W2.h_slot[e] < 0 && W2.h_dslot[e] < 0 &&
                       !(E2->gm && E2->nocopy[(size_t)l2 * NE + e]);
            };
            E->host_arenas.push_back(ar);
            size_t off = 0;
            for (int e = 0; e < NE; e++)
                if (W.hfmt[e] >= 0 && !isck(W, e) && W.h_slot[e] < 0 && W.h_dslot[e] < 0 && !(m23pool && pooled(W, e)) &&
                    !(E->gm && E->nocopy[(size_t)l * NE + e])) {
                    W.hx[e] = ar + off;
                    if (E->m23conv || E->ckpt_native) own_todo.push_back({e, ar + off});
                    off += expert_bytes((XFmt)W.hfmt[e]);
                }
            if (E->gg && ld_async) {   // R24 [dsv4-r24-load]: layer l's read runs while layer l + 1's arena is pinned
                if (ld_th.joinable()) ld_th.join();   // (the wait counts as read time below)
                ld_th = std::thread([E, l, ar, ggwant] {
                    const auto tq = clk::now();
                    gg_copy_layer(E, l, ar, ggwant);
                    g_ld_copy_bg_ms += ms_since(tq);
                });
            } else if (E->gg)   // R16 [dsv4-gguf-iq]: from the GGUF (same experts as the read below)
                gg_copy_layer(E, l, ar, ggwant);
            else if (E->ckpt_native && ld_async) {
                if (ld_th.joinable()) ld_th.join();
                ld_th = std::thread([E, l, todo = std::move(own_todo)] {
                    const auto tq = clk::now();
                    ckpt_read_fp4_experts(E, l, todo);
                    g_ld_copy_bg_ms += ms_since(tq);
                });
            } else if (E->ckpt_native)
                ckpt_read_fp4_experts(E, l, own_todo);
            else if (E->m23conv)
                m23_convert_list(E, l, own_todo);
            else
                read_runs(o.packed + "/experts_l" + std::to_string(l) + ".bin", ar, runs);
            g_ld_copy_ms += ms_since(tc0);
            tot += b;
        }
        if (ld_th.joinable()) {   // R24: the last layer's read (the seeding below copies from the host copies)
            const auto tj = clk::now();
            ld_th.join();
            g_ld_copy_ms += ms_since(tj);
        }
        if (E->gg && !E->dyn_fp4 && o.dyn) {   // R16 [dsv4-gguf-iq]: fill the GGUF pool by usage rank (every expert has a host copy)
            int nseed = 0;
            uint8_t* stg = nullptr;   // [dsv4-rel-load128]: pinned staging of the copy-less seeds (freed after seeding)
            // R24 [dsv4-r24-seed2]: two stagings in turn: chunk k is read while chunk k - 1's copies run; a staging is
            // reused only after the events recorded behind its copies (one per card)
            uint8_t* stg2 = nullptr;
            std::vector<cudaEvent_t> sev(2 * E->cards.size(), nullptr);
            bool sev_used[2] = {false, false};
            int sbuf = 0;
            double seed_rd_ms = 0;   // R24: time in the seed reads (the rest: slot copies, waits, tables)
            size_t stgb = 0;
            const long long sb0 = g_ld_bytes.load();   // review rel2 L3: the seeding's reads, logged apart
            const auto tsd = clk::now();
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                if (W.dpool.empty()) continue;
                Card& c = E->cards[W.card];
                std::vector<int> ord;
                for (int e = 0; e < NE; e++)   // [dsv4-rel-ram]: GGUF experts without a copy seed from the file
                    if ((W.hx[e] || (E->gm && W.hfmt[e] >= 0)) && W.h_slot[e] < 0 && W.h_dslot[e] < 0) ord.push_back(e);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return W.rank[a] < W.rank[b]; });
                // review rel L5 (as the M23 seeding, review r19 H1): experts without a host copy (pinned) take slots
                // outside the borrowable tail, the others the tail slots first; no pinned expert: slot order as before
                std::vector<size_t> sa, sb;
                for (size_t q = 0; q < W.dpool.size(); q++) (in_gtail(E, W.dpool[q]) ? sb : sa).push_back(q);
                bool anyst = false;
                for (size_t i = 0; i < ord.size() && i < W.dpool.size(); i++) anyst |= !W.hx[ord[i]];
                size_t ia = 0, ib = 0;
                std::vector<std::pair<int, size_t>> ncs;   // [dsv4-rel-load128]: copy-less seeds (e, dpool index)
                for (size_t i = 0; i < ord.size() && i < W.dpool.size(); i++) {
                    const int e = ord[i];
                    size_t j;
                    if (sb.empty() || !anyst) j = i;
                    else if (!W.hx[e]) j = ia < sa.size() ? sa[ia++] : sb[ib++];
                    else j = ib < sb.size() ? sb[ib++] : sa[ia++];
                    Card& sc = pool_card(E, c, W.dpool[j]);
                    DevGuard dg(sc.dev);
                    if (W.hx[e]) {
                        DCK(cudaMemcpy(pool_slot_ptr(E, c, l, W.dpool[j]), W.hx[e], expert_bytes(pool_fmt(E, l)), cudaMemcpyHostToDevice));
                        gq8_in_sync(E, l, sc, pool_slot_ptr(E, c, l, W.dpool[j]), "W1 seed", W.hx[e]);   // [d14-200-i2a-wire]
                    } else {   // [dsv4-rel-ram]
                        if (W.pin.empty()) W.pin.assign(NE, 0);
                        W.pin[e] = !E->gswap;   // [dsv4-rel-xswap]: with the exclusive swap no seed is static
                        ncs.push_back({e, j});   // re-packed below, all of the layer at once (threads, pread)
                    }
                    W.dyn_e[j] = e;
                    W.h_dslot[e] = W.dpool[j];
                    W.score[e] = 3.f;
                    nseed++;
                }
                if (!ncs.empty()) {   // [dsv4-rel-load128]: ld1 spent ~350 s re-packing these one by one through the
                    // mapping (4 KB faults under the hog): now the layer's copy-less seeds are read with pread by the
                    // loader's threads into one pinned staging (gg_copy_layer, expert id order), then copied to their slots
                    // review rel2 M2: chunks of at most 32 experts (<= ~0.4 GB, inside the plan's margin), pinned when the
                    // host allows it, else pageable (host_alloc never aborts first; the copies are then synchronous)
                    const size_t XB1 = expert_bytes(pool_fmt(E, l));
                    const size_t CH = 32;
                    if (stgb < CH * XB1) {
                        for (int b2 = 0; b2 < 2; b2++)   // (the old stagings' copies must be done before the free)
                            if (sev_used[b2])
                                for (size_t k = 0; k < E->cards.size(); k++) DCK(cudaEventSynchronize(sev[b2 * E->cards.size() + k]));
                        sev_used[0] = sev_used[1] = false;
                        sbuf = 0;   // re-review H1: a new pair starts at staging 0 (stg2 may be null: pageable fallback)
                        if (stg) host_free(stg);
                        if (stg2) host_free(stg2);
                        stgb = CH * XB1;
                        int npg = 0;
                        stg = host_alloc(stgb, &npg);
                        stg2 = npg ? nullptr : host_alloc(stgb, &npg);   // pageable: one staging, synchronous as before
                        if (stg2 && npg) { host_free(stg2); stg2 = nullptr; }
                    }
                    static std::vector<uint8_t> want;
                    for (size_t c0 = 0; c0 < ncs.size(); c0 += CH) {
                        const size_t c1 = std::min(ncs.size(), c0 + CH);
                        want.assign(NE, 0);
                        for (size_t q = c0; q < c1; q++) want[ncs[q].first] = 1;
                        if (stg2) sbuf ^= 1;
                        uint8_t* sbp = sbuf && stg2 ? stg2 : stg;
                        if (sev_used[sbuf])
                            for (size_t k = 0; k < E->cards.size(); k++) DCK(cudaEventSynchronize(sev[sbuf * E->cards.size() + k]));
                        const auto tq0 = clk::now();
                        gg_copy_layer(E, l, sbp, [](Engine*, int, int e) { return want[e] != 0; });
                        seed_rd_ms += ms_since(tq0);
                        std::vector<size_t> off(NE, 0);
                        size_t o2 = 0;
                        for (int e = 0; e < NE; e++)
                            if (want[e]) { off[e] = o2; o2 += XB1; }
                        for (size_t q = c0; q < c1; q++) {
                            const auto [e, j] = ncs[q];
                            Card& sc = pool_card(E, c, W.dpool[j]);
                            DevGuard dg(sc.dev);
                            DCK(cudaMemcpyAsync(pool_slot_ptr(E, c, l, W.dpool[j]), sbp + off[e], XB1, cudaMemcpyHostToDevice, sc.cp));
                            gq8_in(E, l, sc, pool_slot_ptr(E, c, l, W.dpool[j]), sc.cp, "W2 copy-less seed", sbp + off[e]);   // [d14-200-i2a-wire]
                        }
                        if (!stg2)
                            for (auto& k : E->cards) {
                                DevGuard dg(k.dev);
                                DCK(cudaStreamSynchronize(k.cp));   // the staging is reused by the next chunk
                            }
                        else {
                            for (size_t k = 0; k < E->cards.size(); k++) {
                                DevGuard dg(E->cards[k].dev);
                                cudaEvent_t& ev = sev[sbuf * E->cards.size() + k];
                                if (!ev) DCK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                                DCK(cudaEventRecord(ev, E->cards[k].cp));
                            }
                            sev_used[sbuf] = true;
                        }
                    }
                }
                {
                    DevGuard dg(c.dev);
                    DCK(cudaMemcpy(W.d_dslot, W.h_dslot.data(), NE * 4, cudaMemcpyHostToDevice));
                }
                if (E->psplit)
                    for (int k = 0; k < NC; k++) {
                        std::vector<int> t(NE, -1);
                        for (int e = 0; e < NE; e++)
                            if (W.h_dslot[e] >= 0 && gs_card(W.h_dslot[e]) == k) t[e] = pool_lidx(E, l, W.h_dslot[e]);
                        DevGuard dg(E->cards[k].dev);
                        DCK(cudaMemcpy(W.d_dls[k], t.data(), NE * 4, cudaMemcpyHostToDevice));
                    }
            }
            for (auto& k : E->cards) {   // R24: the last chunks' copies before the stagings go
                DevGuard dg(k.dev);
                DCK(cudaStreamSynchronize(k.cp));
            }
            for (size_t i = 0; i < sev.size(); i++)
                if (sev[i]) {
                    DevGuard dg(E->cards[i % E->cards.size()].dev);
                    cudaEventDestroy(sev[i]);
                }
            if (stg) host_free(stg);
            if (stg2) host_free(stg2);
            g_ld_seed_bytes = g_ld_bytes.load() - sb0;
            // re-review L2: one whole-file DONTNEED at the end of the seeding (btrfs compressed extents go through the
            // page cache even with O_DIRECT; also drops the non-expert read-ahead pages as the per-call DONTNEED did)
            for (auto& F : E->gg->m.files()) posix_fadvise(F.fd, 0, 0, POSIX_FADV_DONTNEED);
            if (g_ld_seed_bytes)
                logf_("copy-less seeds re-packed from the GGUF: %.2f GB in %.1f s (reads + re-pack %.1f s)\n", g_ld_seed_bytes / 1e9,
                      ms_since(tsd) / 1e3, seed_rd_ms / 1e3);
            logf_("GGUF pool seeded with %d experts by usage rank%s\n", nseed, E->psplit ? " (split over the cards)" : "");
        }
        if (m23pool) {   // R16: fill the M23 pool with its seed set (top ranks per layer, R16 M1: chosen before the RAM plan)
            const size_t PB = expert_bytes(XF_M23);
            int nseed = 0, nstat = 0, nstat_tail = 0;
            uint8_t* tmp = nullptr;   // an expert without a host copy: converted here, then copied to its slot
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                if (W.dpool.empty()) continue;
                Card& c = E->cards[W.card];
                std::vector<int> ord;
                for (int e = 0; e < NE; e++)
                    if (W.inpool[e]) ord.push_back(e);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return W.rank[a] < W.rank[b]; });
                std::vector<size_t> stat;   // dpool indices of experts without a host copy: static after seeding
                // review r19 H1: a static expert takes a slot outside the borrowable tail (in_gtail), experts with a
                // host copy take the tail slots first; with no borrowing: slot order as before
                std::vector<size_t> sa, sb;   // slots outside / inside the tail
                for (size_t q = 0; q < W.dpool.size(); q++) (in_gtail(E, W.dpool[q]) ? sb : sa).push_back(q);
                size_t ia = 0, ib = 0;
                bool anyst = false;   // (only a layer with static experts changes its slot order)
                for (size_t i = 0; i < ord.size() && i < W.dpool.size(); i++) anyst |= !W.hx[ord[i]];
                for (size_t i = 0; i < ord.size() && i < W.dpool.size(); i++) {
                    const int e = ord[i];
                    const uint8_t* src = W.hx[e];
                    const bool st0 = !src;
                    size_t j;
                    if (sb.empty() || !anyst) j = i;
                    else if (st0) j = ia < sa.size() ? sa[ia++] : sb[ib++];
                    else j = ib < sb.size() ? sb[ib++] : sa[ia++];
                    if (st0 && in_gtail(E, W.dpool[j])) nstat_tail++;
                    if (!src) {
                        if (!tmp) tmp = host_alloc(PB, &E->n_pageable);
                        m23_convert_list(E, l, {{e, tmp}});
                        src = tmp;
                        stat.push_back(j);
                    }
                    Card& sc = pool_card(E, c, W.dpool[j]);
                    DevGuard dg(sc.dev);
                    DCK(cudaMemcpy(pool_slot_ptr(E, c, l, W.dpool[j]), src, PB, cudaMemcpyHostToDevice));
                    W.dyn_e[j] = e;
                    W.h_dslot[e] = W.dpool[j];
                    W.score[e] = 3.f;   // as the FP4 plan's seed (review r4 M3)
                    nseed++;
                }
                std::sort(stat.begin(), stat.end());   // (review r19 H1: slots no longer in seeding order)
                for (size_t k = stat.size(); k-- > 0;) {   // no host copy: the expert keeps its slot for good
                    const size_t q = stat[k];
                    W.dpool.erase(W.dpool.begin() + q);
                    W.dyn_e.erase(W.dyn_e.begin() + q);
                    W.pend_e.erase(W.pend_e.begin() + q);
                    W.pend_job.erase(W.pend_job.begin() + q);
                    W.pend_t.erase(W.pend_t.begin() + q);
                    DCK(cudaEventDestroy(W.pend_ev[q]));
                    W.pend_ev.erase(W.pend_ev.begin() + q);
                    nstat++;
                }
                {
                    DevGuard dg(c.dev);
                    DCK(cudaMemcpy(W.d_dslot, W.h_dslot.data(), NE * 4, cudaMemcpyHostToDevice));
                }
                if (E->psplit)
                    for (int k = 0; k < NC; k++) {   // local tables
                        std::vector<int> t(NE, -1);
                        for (int e = 0; e < NE; e++)
                            if (W.h_dslot[e] >= 0 && gs_card(W.h_dslot[e]) == k) t[e] = pool_lidx(E, l, W.h_dslot[e]);
                        DevGuard dg(E->cards[k].dev);
                        DCK(cudaMemcpy(W.d_dls[k], t.data(), NE * 4, cudaMemcpyHostToDevice));
                    }
            }
            if (tmp) host_free(tmp);
            logf_("M23 pool seeded with %d experts by usage rank%s; %d of them without a host copy (host RAM plan): static\n",
                  nseed, E->psplit ? " (split over the cards)" : "", nstat);
            if (nstat_tail)   // review r19 H1: more static experts than slots outside the borrowable tail in some layer
                logf_("WARNING %d static pool experts in the borrowable tail: long prefills run in rows of %d while they stay\n",
                      nstat_tail, MAXR);
        }
        // must-resident experts that found no VRAM slot: FP4 bytes from the checkpoint into host RAM (degrade)
        int nck = 0;
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++) {
                Layer& W = E->L[l];
                if (W.h_slot[e] >= 0 || W.h_dslot[e] >= 0 || W.hfmt[e] >= 0) continue;
                const size_t XB = expert_bytes(XF_FP4);
                uint8_t* dst = host_alloc(XB, &E->n_pageable);
                std::string px = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".";
                size_t off = 0;
                for (const char* wn : {"w1", "w3", "w2"}) {
                    const TensorInfo& q = st.get(px + wn + ".weight");
                    const TensorInfo& sc = st.get(px + wn + ".scale");
                    memcpy(dst + off, q.data, q.nbytes);
                    memcpy(dst + off + q.nbytes, sc.data, sc.nbytes);
                    off += q.nbytes + sc.nbytes;
                }
                W.hx[e] = dst;
                W.hfmt[e] = XF_FP4;
                tot += XB;
                nck++;
            }
        if (nck) logf_("WARNING: %d must-resident experts run from host RAM (FP4, CPU lane)\n", nck);
        if (E->swap) {   // R13 + Zero-D2H SeedTier: convert hottest swap_home_keep copies to free homes, keep coldest W.hx intact!
            int nh = 0, npool = 0, nkeep_seed = 0;
            std::vector<std::tuple<int, int, int>> cands;   // (rank, l, e)
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                for (size_t j = 0; j < W.dpool.size(); j++) {
                    const int e = W.dyn_e[j];
                    if (e < 0) continue;
                    npool++;
                    if (!W.hx[e] || W.hfmt[e] != XF_FP4 || in_tail(E, W.dpool[j]) || in_lzone(E, W.dpool[j]) || !is_pinned(W.hx[e])) continue;
                    cands.push_back({W.rank[e], l, e});
                }
            }
            std::sort(cands.begin(), cands.end());   // ascending rank: hottest first -> hfree, coldest stay W.hx for 0-D2H SeedTier
            const int home_cap = (E->ckpt_native && g_seedtier) ? 256 : (int)cands.size();
            for (auto& [rk, l, e] : cands) {
                if (nh < home_cap) {
                    Layer& W = E->L[l];
                    E->hfree.push_back({(uint8_t*)W.hx[e], !W.own.empty() && W.own[e]});
                    W.hx[e] = nullptr;
                    W.hfmt[e] = -1;
                    if (!W.own.empty()) W.own[e] = 0;
                    nh++;
                } else {
                    nkeep_seed++;
                }
            }
            // a few homes of their own when none came free (the RAM plan kept no non-tail copy): each swap takes one,
            // each admitted FP4-host expert gives one back, so a small ring keeps the tier moving
            for (int i = nh; i < 32; i++) {
                int npg = 0;
                uint8_t* hb = host_alloc(XB, &npg);
                if (npg) { host_free(hb); break; }
                E->hfree.push_back({hb, true});
                nh++;
            }
            logf_("swap tier: %d pool slots (every slot outside the borrowable tail), %d free host homes (%.2f GiB), %d zero-D2H seedable slots\n",
                  npool, nh, nh * (double)XB / 1073741824.0, nkeep_seed);
        }
        if (E->n_pageable) logf_("WARNING: %d host expert arenas are pageable (pinning failed: low RAM)\n", E->n_pageable);
        logf_("host experts: %.2f GiB in %.1f s\n", tot / 1073741824.0, ms_since(t1) / 1e3);
        if (E->gg)   // [dsv4-rel-load128]
            logf_("host experts load: arena pinning %.1f s, read + re-pack %.1f s wall (%d threads: pread %.1f s, re-pack %.1f s "
                  "summed over threads; %.2f GB read = %.2f GB/s wall)\n", g_ld_alloc_ms / 1e3, g_ld_copy_ms / 1e3,
                  gg_load_threads(), g_ld_read_ns / 1e9, g_ld_pack_ns / 1e9, (g_ld_bytes - g_ld_seed_bytes) / 1e9,
                  g_ld_copy_ms > 0 ? (g_ld_bytes - g_ld_seed_bytes) / 1e6 / g_ld_copy_ms : 0.0);
        if (E->gg && g_ld_copy_bg_ms > 0)   // R24 [dsv4-r24-load]
            logf_("host experts load overlapped: reads %.1f s in the background = %.2f GB/s (wall read waits %.1f s above; the "
                  "GB/s above divides by the waits only)\n", g_ld_copy_bg_ms / 1e3,
                  (g_ld_bytes - g_ld_seed_bytes) / 1e6 / g_ld_copy_bg_ms, g_ld_copy_ms / 1e3);
        // P2-3.2: Opt-in full host-RAM Engram weight preload (--engram-ram 1 / DSV4_ENGRAM_RAM=1) with strict 24 GiB
        // MemAvailable headroom guard (evaluated AFTER host experts so smaller rigs stay on NVMe + EgRowCache with 0 B swap).
        const bool want_egram = (o.engram_ram != 0) || (getenv("DSV4_ENGRAM_RAM") && atoi(getenv("DSV4_ENGRAM_RAM")) != 0);
        if (E->eg_nvme && want_egram && !eg_weight_path[0].empty() && !eg_weight_path[1].empty()) {
            const size_t rb = E->eg_q6k ? 210 : 256;
            const double need_gib = (double)(E->eg[0].nrows + E->eg[1].nrows) * (double)rb / 1073741824.0;
            const double av = mem_avail_gib();
            if (!EgWeightRam::check_headroom(need_gib, av, 24.0)) {
                logf_("engram: --engram-ram 1 refused (needs %.2f GiB + 24.0 GiB headroom, MemAvailable %.2f GiB): "
                      "staying on NVMe + EgScaleRam + EgRowCache (0 B swap)\n", need_gib, av);
            } else {
                const auto tw0 = clk::now();
                bool ok0 = E->egr.weight_ram.load(0, eg_weight_path[0], E->egr.offw[0], E->eg[0].nrows, rb);
                bool ok1 = ok0 && E->egr.weight_ram.load(1, eg_weight_path[1], E->egr.offw[1], E->eg[1].nrows, rb);
                if (ok0 && ok1) {
                    E->egr.use_weight_ram = true;
                    const size_t wb = E->egr.weight_ram.bytes[0] + E->egr.weight_ram.bytes[1];
                    logf_("engram: preloaded full %s weight tables in RAM (%.2f GiB in %.1f s -> 0 NVMe IOPS)\n",
                          E->eg_q6k ? "Q6_K" : "native FP8", wb / 1073741824.0, ms_since(tw0) / 1e3);
                } else {
                    E->egr.weight_ram.release();
                    logf_("warning: engram full RAM weight preload failed: falling back to NVMe + EgRowCache\n");
                }
            }
        }
        // Wave 1: lock-free 2-way hot-row FP8 Engram cache in surplus host RAM (skipped if full weight_ram is active)
        if (E->eg_nvme && !E->eg_q6k && !E->egr.use_weight_ram) {
            const char* cg = getenv("DSV4_EG_CACHE_GIB");
            double want_gib = 0.0;
            const double av = mem_avail_gib();
            if (!cg || !*cg || strcmp(cg, "auto") == 0) {
                want_gib = av > 36.0 ? std::min(34.1, av - 28.0) : 0.0;
            } else {
                want_gib = std::max(0.0, std::min(atof(cg), std::max(0.0, av - 16.0)));
            }
            if (want_gib >= 0.05 && E->egr.row_cache.init(want_gib)) {
                logf_("engram: hot-row FP8 weight cache %.2f GiB (%zu 2-way slots, MemAvailable %.1f GiB)\n",
                      E->egr.row_cache.alloc_bytes / 1073741824.0, E->egr.row_cache.nslots, av);
            } else {
                logf_("engram: hot-row FP8 weight cache off (MemAvailable %.1f GiB)\n", av);
            }
        }
        DCK(cudaHostAlloc(&E->h_egrows, (size_t)2 * 1024 * EG_ROWS * 264, cudaHostAllocPortable));   // Wave 3.3: double-buffered prefill staging (+6.5 MB)
        DCK(cudaHostAlloc(&E->h_egdz, (size_t)2 * MAXR * 24 * 264, cudaHostAllocPortable | cudaHostAllocMapped));
        DCK(cudaHostAlloc(&E->h_egoff, (size_t)1024 * EG_ROWS * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_egbits, (size_t)1024 * EG_ROWS, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rows, (size_t)o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rwt, (size_t)o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rw, (size_t)o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_pids, (size_t)o.chunk * TOPK * 4, cudaHostAllocPortable));
    }
    {
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++)
                DCHECK(E->L[l].h_slot[e] >= 0 || E->L[l].h_dslot[e] >= 0 || E->L[l].hx[e] || E->gm, "layer %d expert %d has neither a slot nor a host copy",
                       l, e);
        if (!o.placement_out.empty()) {
            FILE* f = fopen(o.placement_out.c_str(), "w");
            fprintf(f, "{\"split\": [");   // the first layer of every card but the first
            for (int k = 1; k < NC; k++) fprintf(f, "%s%d", k > 1 ? ", " : "", E->cards[k].l0);
            fprintf(f, "], \"resident\": [");
            for (int l = 0; l < NL; l++) {
                fprintf(f, "%s[", l ? ", " : "");
                bool first = true;
                for (int e = 0; e < NE; e++)
                    if (E->L[l].h_slot[e] >= 0) {
                        fprintf(f, "%s%d", first ? "" : ", ", e);
                        first = false;
                    }
                fprintf(f, "]");
            }
            fprintf(f, "], \"card\": [");   // R11: card of each resident expert (same order)
            for (int l = 0; l < NL; l++) {
                fprintf(f, "%s[", l ? ", " : "");
                bool first = true;
                for (int e = 0; e < NE; e++)
                    if (E->L[l].h_slot[e] >= 0) {
                        fprintf(f, "%s%d", first ? "" : ", ", gs_card(E->L[l].h_slot[e]));
                        first = false;
                    }
                fprintf(f, "]");
            }
            fprintf(f, "]}\n");
            fclose(f);
        }
    }
    {   // run-ahead decode buffers
        size_t rb = (size_t)MAXR * TOPK * 8 + (size_t)MAXR * D * 4;
        void* p = nullptr;
        DCK(cudaHostAlloc(&p, NL * 64, cudaHostAllocPortable | cudaHostAllocMapped));
        E->rflag = (volatile int*)p;
        DCK(cudaHostGetDevicePointer((void**)&E->d_rflag, p, 0));
        DCK(cudaHostAlloc(&p, NL * 64, cudaHostAllocPortable | cudaHostAllocMapped));
        E->yflag = (volatile int*)p;
        DCK(cudaHostGetDevicePointer((void**)&E->d_yflag, p, 0));
        for (int l = 0; l < NL; l++) {
            E->rflag[l * 16] = -1;
            E->yflag[l * 16] = -1;
            DCK(cudaHostAlloc((void**)&E->h_rp[l], rb, cudaHostAllocPortable | cudaHostAllocMapped));   // R10: written by the GPU
            DCK(cudaHostGetDevicePointer((void**)&E->d_rp[l], E->h_rp[l], 0));
            DCK(cudaHostAlloc((void**)&E->hy[l], (size_t)MAXR * D * 4, cudaHostAllocPortable | cudaHostAllocMapped));
            DCK(cudaHostGetDevicePointer((void**)&E->d_hy[l], E->hy[l], 0));
        }
        DCK(cudaHostAlloc(&p, NL * 64, cudaHostAllocPortable | cudaHostAllocMapped));
        E->pflag = (volatile int*)p;
        DCK(cudaHostGetDevicePointer((void**)&E->d_pflag, p, 0));
        DCK(cudaHostAlloc(&p, NL * PRED_STRIDE * 4, cudaHostAllocPortable | cudaHostAllocMapped));
        E->hpred = (volatile int*)p;
        if (g_rec) {
            DCK(cudaHostAlloc((void**)&g_rec_x, (size_t)REC_T * NL * 2 * D * 2, cudaHostAllocPortable | cudaHostAllocMapped));
            DCK(cudaHostGetDevicePointer((void**)&g_rec_dx, g_rec_x, 0));
            g_rec_rows.assign((size_t)REC_T * NL, RecRow{});
            logf_("predictor records on (%s_<k>.bin, %.2f GiB pinned)\n", g_rec, (double)REC_T * NL * 2 * D * 2 / 1073741824.0);
        }
        DCK(cudaHostGetDevicePointer((void**)&E->d_hpred, p, 0));
        for (int l = 0; l < NL; l++) E->pflag[l * 16] = -1;
        DCK(cudaHostAlloc(&p, NL * 64, cudaHostAllocPortable | cudaHostAllocMapped));
        E->pflag2 = (volatile int*)p;
        DCK(cudaHostGetDevicePointer((void**)&E->d_pflag2, p, 0));
        for (int l = 0; l < NL; l++) E->pflag2[l * 16] = -1;
        DCK(cudaHostAlloc(&p, NL * PRED_STRIDE * 4, cudaHostAllocPortable | cudaHostAllocMapped));
        E->hpred2 = (volatile int*)p;
        DCK(cudaHostGetDevicePointer((void**)&E->d_hpred2, p, 0));
        E->prev_ids.assign(NL * TOPK, -1);
        const bool explicit_nt = o.cpu_threads_set || (getenv("DSV4_CPU_THREADS") && atoi(getenv("DSV4_CPU_THREADS")) > 0);
        E->cpu_map = build_cpu_core_map(o.cpu_threads, 1);
        if (active_wisdom().active && !getenv("DSV4_CPU_SPIN_US")) {
            E->cpu_map.default_spin_us = E->cpu_map.tp_lane_shared ? 0 : active_wisdom().p.cpu_spin_us;
        }
        if (E->hw_profile.valid && E->hw_profile.cpu.dram_peak_gbs > 5.0) {
            E->dram_bw_gb_s = E->hw_profile.cpu.dram_peak_gbs;
            logf_("CPU DRAM BW (from L1 Hardware Profile): peak %.1f GB/s @ %dt (lane %zu threads)\n",
                  E->dram_bw_gb_s, E->hw_profile.cpu.dram_optimal_threads, E->cpu_map.lane_cpus.size());
        } else if (!(getenv("DSV4_NO_DRAM_SWEEP") && atoi(getenv("DSV4_NO_DRAM_SWEEP")) != 0)) {
            int best_nt = (int)E->cpu_map.lane_cpus.size();
            std::string sweep_rep;
            E->dram_bw_gb_s = probe_dram_bw_sweep(E->cpu_map, &best_nt, &sweep_rep);
            if (!explicit_nt && best_nt > 0 && best_nt < (int)E->cpu_map.lane_cpus.size()) {
                trim_lane_cpus(E->cpu_map, best_nt);
            }
            logf_("CPU DRAM BW sweep: %s%s\n", sweep_rep.c_str(),
                  explicit_nt ? " (kept explicit thread count)" : "");
        }
        E->o.cpu_threads = (int)E->cpu_map.lane_cpus.size();
        if (E->eg_nvme) E->egr.pin_os(E->cpu_map.os_cpus);
        E->runahead = false;   // run-ahead decode comes with the enqueue thread (alone ~1 % slower than the synchronous path, R3-3)
        E->enq_thread = getenv("DSV4_NOENQT") == nullptr;   // R9 default (R9-5); DSV4_NOENQT=1: one host thread
        if (E->enq_thread) {
            E->runahead = true;
            E->enq_th = std::thread([E] {
                if (!E->cpu_map.enq_cpus.empty()) {
                    const int ecpu = E->cpu_map.enq_cpus[0];
                    cpu_set_t cs;
                    CPU_ZERO(&cs);
                    CPU_SET(ecpu, &cs);
                    if (pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) != 0)
                        logf_("warning: enqueue thread pinning to CPU %d failed (runs unpinned)\n", ecpu);
                } else {
                    logf_("warning: no dedicated CPU for enqueue thread: it runs unpinned\n");
                }
                int seen = 0;
                const int enq_spin_ov = getenv("DSV4_ENQ_SPIN_US") ? atoi(getenv("DSV4_ENQ_SPIN_US")) : 0;
                const int enq_spin_us = (!E->cpu_map.enq_cpus.empty() && E->cpu_map.default_spin_us > 0) ? std::max(0, enq_spin_ov) : 0;
                while (true) {
                    if (enq_spin_us > 0 && E->enq_go.load(std::memory_order_acquire) == seen) {
                        const auto ts = clk::now();
                        while (E->enq_go.load(std::memory_order_acquire) == seen) {
#if defined(__x86_64__) || defined(_M_X64)
                            __builtin_ia32_pause();
#elif defined(__aarch64__)
                            asm volatile("yield" ::: "memory");
#endif
                            if (std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - ts).count() >= enq_spin_us)
                                break;
                        }
                    }
                    if (E->enq_go.load(std::memory_order_acquire) == seen)
                        E->enq_go.wait(seen, std::memory_order_acquire);
                    seen = E->enq_go.load(std::memory_order_acquire);
                    if (E->enq_quit) return;
                    const auto tq = clk::now();
                    E->enq_job();
                    E->enq_ms = ms_since(tq);   // R20: enqueue time of the job (read after enq_done)
                    E->enq_done.store(1, std::memory_order_release);
                }
            });
        }
        E->ra_multi = getenv("DSV4_NORAM") == nullptr;
        // R10 whole-step decode graph: needs the enqueue thread (capture one step ahead), NVMe Engram rows, no DSpark
        // review r10 H2: the graph's hand-off and head are LL12 words, allocated only with the attention split
        // R17: DSV4_DSGRAPH=1: DSpark keeps the graph for its one-row steps (verify passes stay eager); opt-in: R17-3
        // measured the mix slower (verify passes' lane +12-30 %, unexplained)
        // [dsv4-pd2] two cards: the graph's one-peer head split needs the step_graph NC >= 2 fix; without it the
        // graph would combine a peer word no peer writes (ll_wait never returns)
        E->mrgraph_cfg = getenv("DSV4_NOGRAPH") == nullptr && !E_mrgraph_off && E->enq_thread && E->eg_nvme &&
                         o.dump.empty() && E->asplit && E->cards.size() >= (E_pd2 ? 2 : 3);
        E->graph = !E->mrgraph_cfg && getenv("DSV4_NOGRAPH") == nullptr && E->enq_thread && E->eg_nvme &&
                   (!E->dspark || getenv("DSV4_DSGRAPH") != nullptr) && o.dump.empty() &&
                   E->asplit && E->cards.size() >= (E_pd2 ? 2 : 3);
        if (E->mrgraph_cfg)
            logf_("Wave 4C: static parameterized multi-R per-card CUDA graphs enabled (R=1..%d, DSpark + sampling; DSV4_MRGRAPH=0 off)\n", MAXR);
        else if (getenv("DSV4_NOGRAPH") == nullptr && !E->graph)
            logf_("step graph off (needs the enqueue thread, NVMe Engram rows, the attention split over the cards)\n");
        if (E->graph) logf_("decode step as one CUDA graph over the cards (captured one step ahead)\n");
        E->graph_cfg = E->graph;
        DCK(cudaHostAlloc((void**)&E->h_tok, 64, cudaHostAllocPortable));
        void* pe = nullptr;
        DCK(cudaHostAlloc(&pe, 2 * 64, cudaHostAllocPortable | cudaHostAllocMapped));
        E->egflag = (volatile int*)pe;
        DCK(cudaHostGetDevicePointer((void**)&E->d_egflag, pe, 0));
        E->egflag[0] = -1;
        E->egflag[16] = -1;
    }
    if (E->dyn_fp4) {
        E->xr.th.emplace_back([E] { E->xr.worker(); });
        E->xr.th.emplace_back([E] { E->xr.worker(); });
    }
    if (E->gm) {   // [dsv4-rel-ram]: admissions of experts without a host copy: re-packed from the GGUF by 4 readers
        for (auto& c : E->cards)
            if (!c.xj) {
                c.xj = new XJob[XJ_PER_CARD];
                for (int j = 0; j < XJ_PER_CARD; j++) DCK(cudaHostAlloc((void**)&c.xj[j].buf, XJ_BYTES, cudaHostAllocPortable));
            }
        for (int i = 0; i < 4; i++) E->xr.th.emplace_back([E] { E->xr.worker(); });
    }
    if (E->gg && !E_fx_off) {   // [dsv4-pf2-fx]: the fused kernels loaded now, not inside the first prefill
        // review pf11 L7: a card that refuses one (opt-in shared memory) turns that path off instead of failing the load
        bool fx_ok_all = true, fxm_ok_all = true;
        for (auto& c : E->cards) {
            DevGuard dg(c.dev);
            fx_ok_all = fx_ok_all && fx_warm();
            fxm_ok_all = fxm_ok_all && fxm_warm();
        }
        if (!fx_ok_all) {
            E_fx_off = true;
            logf_("WARNING: fused IQ expert kernels (k_fx) not usable on this device: prefill experts take dequant + cuBLAS\n");
        } else if (!fxm_ok_all) {
            g_fxm_off = true;
            E_fx_max = std::min(E_fx_max, 128);
            logf_("WARNING: tiled fused IQ expert kernel (k_fxm) not usable on this device: k_fx up to 128 rows, cuBLAS above\n");
        }
        if (!E_fx_off && fxl_min() < E_fx_max)
            logf_("prefill fused experts: k_fx up to %d rows, k_fxm %d .. %d rows\n", fxl_min(), fxl_min() + 1, E_fx_max);
        else if (!E_fx_off) logf_("prefill fused experts: k_fx up to %d rows (k_fxm off)\n", E_fx_max);
    }
    // Portable CPU topology-aware lane start (dedicated workers, never pins caller/Python thread, scalar fallback if non-AVX2!)
    const char* l3_src = "probed";
    int l3_mb = 0;
    if (!getenv("DSV4_L3_MB") && E->hw_profile.valid && E->hw_profile.cpu.l3_effective_mib > 0) {
        l3_mb = E->hw_profile.cpu.l3_effective_mib;
        l3_src = E->hw_profile.loaded_from_cache ? "L1-cached" : "L1-probed";
    } else {
        l3_mb = detect_l3_mb(E->cpu_map, &l3_src);
    }
    E->lane.start_mapped(E->cpu_map, l3_mb);
    if (!getenv("DSV4_L3_MB") && active_wisdom().active && active_wisdom().p.l3_cap_mb > 0) {
        E->lane.set_l3_cap_bytes((size_t)active_wisdom().p.l3_cap_mb << 20);
    }
    if (!getenv("DSV4_NOBARTOUCH") && active_wisdom().active) {
        E->lane.set_bar_touch(active_wisdom().p.bar_touch);
    }
    E->xray.l3_mb = l3_mb;
    E->xray.l3_src = l3_src;
    E->xray.l3_cap_bytes = E->lane.l3_cap_bytes();
    xray_init_gpu(E);
    logf_("CPU lane: %d dedicated workers (P=%d E=%d sockets=%d L3dom=%d%s L3=%dMB[%s] pfcap=%zuMB ccx=%d os=%zu enq=%zu spin=%dus), %s kernels%s\n",
          E->lane.threads(), E->cpu_map.n_pcores, E->cpu_map.n_ecores, E->cpu_map.n_sockets,
          E->cpu_map.n_l3_domains, E->cpu_map.flattened_l3 ? "(flat-VM)" : "", l3_mb, l3_src,
          E->lane.l3_cap_bytes() >> 20,
          E->cpu_map.ccx_width, E->cpu_map.os_cpus.size(), E->cpu_map.enq_cpus.size(),
          E->cpu_map.default_spin_us, cpu_isa_name(E->lane.isa()),
          getenv("DSV4_CPU_ISA") ? " (DSV4_CPU_ISA)" : "");
    // [dsv4-pf2-cpu]: prefill CPU workers on lane CPUs (idle during prefill, futex-parked between runs)
    if (pfcpu_on(E) && o.pdist && E->asplit && E->cards.size() >= (E_pd2 ? 2 : 3) && o.chunk > MAXR) {
        std::vector<int> cpus = E->cpu_map.lane_cpus;
        const int pf_cmax = std::max(1, cpu_pf_max_rows(E));
        if (cudaHostAlloc((void**)&E->h_cxq, (size_t)o.chunk * D * 2, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**)&E->h_cy, (size_t)NE * pf_cmax * D * 4, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
            E->pfcpu.start(cpus);
            logf_("prefill CPU experts: <= %d rows on %d CPU threads (%.0f GB/s modelled)\n", pf_cmax, (int)cpus.size(), cpu_pf_bw(E));
        } else {
            cudaGetLastError();
            if (E->h_cxq) { cudaFreeHost(E->h_cxq); E->h_cxq = nullptr; }
            logf_("WARNING: prefill CPU experts off (no pinned buffers)\n");
        }
    }
    // Wave 6c (non-P2P hostx): pre-allocate pinned xq broadcast buffer + 1x-chunk per-card hrows at startup
    // (avoids 1.8s lazy cudaHostAlloc stall on first prefill & eliminates blocking non-P2P D2D driver serialization!)
    if (E->hostx && o.pdist && E->asplit && o.chunk > MAXR) {
        if (!E->h_cxq && cudaHostAlloc((void**)&E->h_cxq, (size_t)o.chunk * D * 2, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            E->h_cxq = nullptr;
        }
        const size_t hc = (size_t)std::max(o.chunk, MAXR);
        int npre = 0;
        for (int k = 0; k < NC; k++) {
            Card& r = E->cards[k];
            if (!r.hrows && !r.hrows_off) {
                if (cudaHostAlloc((void**)&r.hrows, hc * D * 4, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
                    npre++;
                } else {
                    cudaGetLastError();
                    r.hrows = nullptr;
                    r.hrows_off = true;
                }
            }
        }
        if (npre) logf_("non-P2P hostx prefill staging pre-allocated: %d cards x %.2f GiB hrows + pinned FP8 xq broadcast\n",
                        npre, (double)(hc * D * 4) / (1024.0 * 1024.0 * 1024.0));
    }
    E->lane.set_codebooks(E->cb[0], E->cb[1]);
    E->jobs.reserve(MAXR * TOPK);
    lk_init(E);         // [d14-200-i1-link] ring slots stolen before the snapshot (a tier reset leaves them alone)
    sp_setup(E);   // [d14-200-s1t7-wire]
    tier_snapshot(E);   // [dsv4-rel-tierreset]
    tail_readahead(E);  // [dsv4-rel-load128]
    // [dsv4-pf10-embra] the Q8_0 embedding's rows are read on use from the file mapping: a prompt's first touch of its
    // tokens' rows faulted them from the disk on the prefill's critical path (cold page cache: 2.5K embed 171 vs 26 ms
    // warm, 10K 363 ms). Kernel readahead of the whole table (703 MB), asynchronous (no wait, no copy, page cache only:
    // same bytes, outputs unchanged). Review pf17b M1: issued here, after every whole-file POSIX_FADV_DONTNEED of the
    // load (GGUF seeding, copy-less seeds), which dropped it when issued at the head step. DSV4_NOEMBRA=1 off
    // gate rerun: one MADV_WILLNEED over the table read only ~4 MB (mincore 0.6 % at the first prefill): the kernel caps
    // a WILLNEED readahead at max(ra_pages, io_pages) per call, so the table is advised in 128 KB steps (each submits
    // its reads and returns; ~5,500 calls)
    if (!env_on("DSV4_NOEMBRA")) {
        const uintptr_t pg = 4096;
        if (E->embed_q) {
            const uintptr_t a0 = (uintptr_t)E->embed_q & ~(pg - 1), a1 = (uintptr_t)E->embed_q + (size_t)V * (D / 32) * 34;
            for (uintptr_t a = a0; a < a1; a += 128 << 10) madvise((void*)a, std::min<uintptr_t>(128 << 10, a1 - a), MADV_WILLNEED);
        } else if (E->embed) {
            // Wave 4O: Keep native BF16 embed.weight (1.32 GB) hot in page cache too so emb_row never page-faults on decode!
            const uintptr_t a0 = (uintptr_t)E->embed & ~(pg - 1), a1 = (uintptr_t)E->embed + (size_t)V * D * 2;
            for (uintptr_t a = a0; a < a1; a += 128 << 10) madvise((void*)a, std::min<uintptr_t>(128 << 10, a1 - a), MADV_WILLNEED);
        }
    }
    if (getenv("DSV4_EGMIRROR") && *getenv("DSV4_EGMIRROR") && !g_egm_seen)   // review pf17b L5
        logf_("warning: DSV4_EGMIRROR ignored: no GGUF Engram tables read from the disk in this configuration\n");
    if (E->ctx_cap > 0 && E->ctx_cap < E->o.maxctx) {   // [dsv4-rel8-ctxcap] (lz_cap_ctx)
        logf_("WARNING: max context %d -> %d positions: the context buffers could not be mapped in full (see above)\n",
              E->o.maxctx, E->ctx_cap);
        E->o.maxctx = E->ctx_cap;
    }
    {   // [dsv4-lazyload] the sampler is a library of its own (sample.cu): its kernels load now too, by one draw and one verify pass over zeros
        Card& c = E->cards.back();
        DevGuard dg(c.dev);
        char* d = (char*)dmalloc(samp_bytes() + 64);
        float* lg = (float*)dmalloc((size_t)2 * V * 4);
        int *h = nullptr, in[2] = {0, 0};
        DCK(cudaHostAlloc((void**)&h, 64, cudaHostAllocPortable));
        DCK(cudaMemsetAsync(lg, 0, (size_t)2 * V * 4, c.st));
        samp_set(d, 1.f, 1.f, 0, 0.f, 1, c.st);
        samp_rows(d, lg, V, 1, (int*)(d + samp_bytes()), c.st);
        samp_accept(d, lg, V, in, 1, 0, EOS, EOS, h, c.st);
        DCK(cudaStreamSynchronize(c.st));
        cudaFreeHost(h);
        dfree(lg, (size_t)2 * V * 4), dfree(d, samp_bytes() + 64);
    }
    logf_("engine ready in %.1f s\n", ms_since(t0) / 1e3);
    log_mem("at ready");
    mem_guard(E, true);
    // Opt-in live startup CPU-vs-GPU MXFP4 numerical parity verifier (DSV4_CPU_VERIFY=1|2; 0 cost when off)
    if (const char* cv_env = getenv("DSV4_CPU_VERIFY"); cv_env && atoi(cv_env) > 0) {
        const int cv_lvl = atoi(cv_env);
        if (E->ckpt_native && E->fp4_mma) {
            const std::vector<int> vlayers = (cv_lvl >= 2) ? std::vector<int>{0, 13, 26, 39} : std::vector<int>{0};
            const std::vector<int> vrs = (cv_lvl >= 2) ? std::vector<int>{1, 2, 4, 6} : std::vector<int>{1, 4};
            const size_t xbytes = expert_bytes(XF_FP4);
            std::vector<uint8_t> h_exp(xbytes);
            std::vector<float> h_x((size_t)MAXR * D), h_y_cpu((size_t)MAXR * D), h_y_gpu((size_t)MAXR * TOPK * D);
            int n_pass = 0, n_fail = 0;
            for (int l : vlayers) {
                if (l < 0 || l >= NL) continue;
                Layer& W = E->L[l];
                // Pick one real resident expert on ANY card (xsplit places hottest experts on non-owner cards first!)
                // and one non-resident expert for inactive slots.
                int e_res = -1, e_cold = -1;
                for (int e = 0; e < NE; e++) {
                    if (e_res < 0 && W.h_slot[e] >= 0 && W.d_ls[gs_card(W.h_slot[e])] != nullptr) e_res = e;
                    if (e_cold < 0 && W.h_slot[e] < 0 && W.h_dslot[e] < 0) e_cold = e;
                }
                if (e_res < 0 || e_cold < 0) continue;
                const int k_res = gs_card(W.h_slot[e_res]);
                const int local_slot = gs_idx(W.h_slot[e_res]);
                Card& sc = E->cards[k_res];
                DevGuard dg(sc.dev);
                // Reconstruct canonical bytes directly from GPU resident FB=544 B slot -> verifies BOTH VRAM layout AND CPU vs GPU math!
                mxfp4_from_frag_launch(sc.slots + (size_t)local_slot * xbytes, sc.fp4_tmp_h2d, sc.st);
                DCK(cudaMemcpyAsync(h_exp.data(), sc.fp4_tmp_h2d, xbytes, cudaMemcpyDeviceToHost, sc.st));
                DCK(cudaStreamSynchronize(sc.st));
                for (int R : vrs) {
                    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)l << 32) ^ ((uint64_t)e_res << 16) ^ (uint64_t)R;
                    auto nextf = [&] {
                        seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27;
                        uint32_t u = (uint32_t)((seed * 0x2545F4914F6CDD1DULL) >> 40);
                        float v = ((float)u / (float)(1u << 24)) * 2.0f - 1.0f;
                        // Round to BF16 grid so input quantization matches GPU k_mxfp4_f2b exactly
                        uint32_t bits; memcpy(&bits, &v, 4); bits &= 0xFFFF0000u; memcpy(&v, &bits, 4);
                        return v * 0.5f;
                    };
                    for (int i = 0; i < R * D; i++) h_x[i] = nextf();
                    std::vector<int> h_ids((size_t)R * TOPK, e_cold);
                    std::vector<float> h_w((size_t)R * TOPK, 0.f);
                    std::vector<CpuJob> jobs(R);
                    for (int r = 0; r < R; r++) {
                        h_ids[r * TOPK] = e_res;
                        h_w[r * TOPK] = 0.75f;
                        jobs[r] = CpuJob{h_exp.data(), (uint8_t)XF_FP4, r, 0.75f};
                    }
                    // CPU lane evaluation (exact current ISA: AVX2 / AVX-512 / scalar)
                    memset(h_y_cpu.data(), 0, (size_t)R * D * 4);
                    E->lane.set_x16(false);
                    E->lane.run(R, h_x.data(), R, jobs.data(), h_y_cpu.data());
                    // GPU MXFP4 MMA evaluation on real loaded resident slot (exact production fused SwiGLU+FP8+W2 kernel)
                    int* d_ids = (int*)sc.d_rpack;
                    float* d_w = (float*)(d_ids + MAXR * TOPK);
                    float* d_xq = d_w + MAXR * TOPK;
                    DCK(cudaMemcpyAsync(d_ids, h_ids.data(), (size_t)R * TOPK * 4, cudaMemcpyHostToDevice, sc.st));
                    DCK(cudaMemcpyAsync(d_w, h_w.data(), (size_t)R * TOPK * 4, cudaMemcpyHostToDevice, sc.st));
                    DCK(cudaMemcpyAsync(d_xq, h_x.data(), (size_t)R * D * 4, cudaMemcpyHostToDevice, sc.st));
                    mxfp4_decode_w13(sc.d_mx_plan, d_ids, W.d_ls[k_res], d_xq, R, sc.slots, xbytes, sc.d_mx_xb, sc.d_gu, sc.st);
                    mxfp4_decode_glu_w2(sc.d_mx_plan, sc.d_gu, d_w, d_ids, W.d_ls[k_res], R, sc.slots, xbytes, sc.d_mx_hb, sc.d_yx, sc.st);
                    DCK(cudaMemcpyAsync(h_y_gpu.data(), sc.d_yx, (size_t)R * TOPK * D * 4, cudaMemcpyDeviceToHost, sc.st));
                    DCK(cudaStreamSynchronize(sc.st));
                    double num = 0.0, den = 0.0, max_abs = 0.0;
                    for (int r = 0; r < R; r++) {
                        const float* yg = &h_y_gpu[(size_t)(r * TOPK) * D];
                        const float* yc = &h_y_cpu[(size_t)r * D];
                        for (int k = 0; k < D; k++) {
                            double df = (double)yc[k] - (double)yg[k];
                            num += df * df;
                            den += (double)yg[k] * (double)yg[k];
                            max_abs = std::max(max_abs, std::abs(df));
                        }
                    }
                    const double l2_rel = den > 1e-18 ? std::sqrt(num / den) : std::sqrt(num);
                    const bool ok = std::isfinite(l2_rel) && l2_rel < 5e-3;
                    if (ok) n_pass++; else n_fail++;
                    logf_("[verify] layer=L%02d e=%3d card=%d R=%d isa=%s max_abs=%.3e l2_rel=%.3e %s\n",
                          l, e_res, k_res, R, E->lane.is_scalar() ? "scalar" : cpu_isa_name(E->lane.isa()),
                          max_abs, l2_rel, ok ? "PASS" : "FAIL");
                }
            }
            logf_("[verify] summary: %d/%d PASS (%d FAIL)\n", n_pass, n_pass + n_fail, n_fail);
        } else {
            logf_("[verify] skipped (requires native --ckpt + DSV4_FP4_MMA=1)\n");
        }
    }
    {   // [dsv4-vram-headroom] test hook DSV4_TEST_VRAM_LEAVE_MB=MB@card: after the load another "process" (this one)
        // takes that card's VRAM down to MB free, as a desktop that grows after the load (the VRAM guard's regression test)
        const char* tv = getenv("DSV4_TEST_VRAM_LEAVE_MB");   // test: after the load, leave only MB free on @card
        const char* at = tv ? strchr(tv, '@') : nullptr;
        const int tk = at ? atoi(at + 1) : -1;
        if (tv && tk >= 0 && tk < NC) {
            DevGuard dg(E->cards[tk].dev);
            const size_t keep = (size_t)(atof(tv) * 1048576.0);
            size_t took = 0, fr = 0, to = 0;
            for (size_t ch = (size_t)256 << 20; ch >= ((size_t)1 << 20);) {
                DCK(cudaMemGetInfo(&fr, &to));
                void* p = nullptr;
                if (fr > keep + ch && cudaMalloc(&p, ch) == cudaSuccess) took += ch;
                else { cudaGetLastError(); ch /= 2; }
            }
            DCK(cudaMemGetInfo(&fr, &to));
            logf_("test hook: %.0f MB taken on card %d after the load, %.0f MB free\n", took / 1048576.0, tk, fr / 1048576.0);
        }
    }
    return E;
