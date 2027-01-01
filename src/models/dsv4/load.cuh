// DSV4 engine: create(). Lines 3283-5740 of src/dsv4/dsv4.cu before the R5 split.
// Holds: create() head (options, pack meta, peer setup); its body continues in load_cards.cuh, load_layers.cuh, load_slots.cuh, load_host.cuh.
// A piece of engine.cu, included there inside namespace dsv4 after load_util.cuh; not a standalone header.
// DSV4_NC (engine_plan.h card_count): the CUDA device of every rank, checked before anything is loaded; unset/auto
// selects clamp(visible, 1, MAXCARDS) automatically across dsv4_run, libqdsv4, and server. Throws with reason on failure.
static std::vector<int> pick_cards(const Options& o) {
    const char* v = getenv("DSV4_NC");   // cards: auto (1..MAXCARDS visible), or explicit 1..12
    int nvis = 0;
    if (cudaGetDeviceCount(&nvis) != cudaSuccess) nvis = 0;
    cudaGetLastError();
    // test hook DSV4_TEST_DEVS=0,0,1,2: rank k on device DEVS[k], a device may repeat (4 ranks on 3 cards: correctness
    // only, never speed); it needs fixed pools (DSV4_TEST_POOL_SLOTS): ranks of one card cannot share its free VRAM
    std::vector<int> dev;
    const char* td = getenv("DSV4_TEST_DEVS");   // test: the device of each rank, repeats allowed
    if (td && *td && !getenv("DSV4_TEST_POOL_SLOTS")) throw CardsRefused("DSV4_TEST_DEVS needs DSV4_TEST_POOL_SLOTS");
    if (td && *td)
        for (const char* p = td; *p;) {
            char* e = nullptr;
            const long d = strtol(p, &e, 10);
            if (e == p || d < 0 || d >= nvis) throw CardsRefused(std::string("DSV4_TEST_DEVS=") + td + ": not a list of visible devices");
            dev.push_back((int)d);
            p = *e == ',' ? e + 1 : e;
            if (*e && *e != ',') throw CardsRefused(std::string("DSV4_TEST_DEVS=") + td + ": not a list of visible devices");
        }
    std::string err;
    const int nc = card_count(v, dev.empty() ? nvis : (int)dev.size(), err);
    if (!nc) throw CardsRefused(err);
    if (dev.empty())
        for (int k = 0; k < nc; k++) dev.push_back(k);
    if ((int)dev.size() != nc) throw CardsRefused(std::string("DSV4_TEST_DEVS=") + td + ": DSV4_NC entries needed");
    if (td && *td) {
        std::fill(g_xg_ranks, g_xg_ranks + MAXCARDS, 0);
        if (getenv("DSV4_NOASTAGE")) throw CardsRefused("DSV4_TEST_DEVS does not work with DSV4_NOASTAGE");
        for (int d : dev) {
            if (d >= MAXCARDS) throw CardsRefused("DSV4_TEST_DEVS: device numbers below " + std::to_string(MAXCARDS) + " only");
            g_xgate |= ++g_xg_ranks[d] > 1;
        }
    }
    if (nc == 1 || nc == 3) return dev;
    const std::string w = "DSV4_NC=" + std::to_string(nc);
    if (!o.asplit) throw CardsRefused(w + " needs the attention split (no --asplit 0)");
    return dev;
}
// More than 3 cards: the exchange between every ordered pair proven before the model loads, so a board that corrupts or
// drops traffic (IOMMU, ACS, a bad riser) is refused instead of answering wrongly. Three rounds, all cards at once in each
// step: every card copies 4 MB to each other one (staged by the driver without peer access). With `peer` it also stores its
// pattern into all others (k_xpush_n, decode's 16-byte stores) and reads the others' memory with a kernel (as the prefill
// sums do). With `host` the same stores go to pinned host memory, from where every other card pulls them (k_xpull_n). Then
// every card copies from each other one. The bytes are compared on the host. "" = fine, else the reason. A step that does not finish within 20 s is a reason too.
static std::string xcheck_cards(const std::vector<int>& dev, bool peer, bool host) {
    const int nc = (int)dev.size();
    if (nc <= 1) return "";
    constexpr int W = 1 << 14, WT = 3 * W;          // words per pair, payload u32
    const size_t wb = (size_t)W * 16, cb = (size_t)4 << 20;
    const std::string hint = peer ? ". Peer access between the cards does not work reliably on this machine (check IOMMU / ACS and the "
                                    "driver); DSV4_NOP2P=1 exchanges through host memory instead"
                                  : ". The exchange between the cards through host memory does not work reliably on this machine";
    const std::string hhint = peer ? ". The exchange through pinned host memory does not work reliably on this machine; unset DSV4_XRING" : hint;
    std::string cur = hint;   // the advice for the step that runs
    uint4* hb = nullptr;   // [sender][W], pinned
    std::vector<uint32_t*> src(nc, nullptr);
    std::vector<uint8_t*> rx(nc, nullptr);            // [sender][wb + cb]
    std::vector<cudaEvent_t> ev(nc, nullptr);
    std::string bad;
    auto nm = [&](int k) { return "card " + std::to_string(dev[k]); };
    auto pat = [](int round, int k, size_t i) { return (uint32_t)((i + 1) * 2654435761u) ^ (uint32_t)(k * 0x11111111u + round * 0x01010101u); };
    auto ok = [&](cudaError_t e, const std::string& what) {
        if (e != cudaSuccess && bad.empty()) bad = what + ": " + cudaGetErrorString(e) + cur;
        return bad.empty();
    };
    auto finish = [&](const char* what) {   // every card idle, or the reason
        for (int k = 0; k < nc && bad.empty(); k++) ok(cudaSetDevice(dev[k]), nm(k)) && ok(cudaEventRecord(ev[k]), nm(k));
        const auto t0 = clk::now();
        for (int k = 0; k < nc && bad.empty(); k++)
            for (cudaError_t e; (e = cudaEventQuery(ev[k])) != cudaSuccess;) {
                if (e != cudaErrorNotReady) { ok(e, std::string("exchange test (") + what + ") on " + nm(k)); break; }
                if (ms_since(t0) > 20000) {
                    bad = std::string("exchange test (") + what + ") on " + nm(k) + " did not finish within 20 s" + cur;
                    break;
                }
                usleep(100);
            }
        return bad.empty();
    };
    std::vector<uint32_t> h(cb / 4), g(std::max(wb, cb) / 4);
    // n u32 at p (card j) against want(i); stored words get a few tries, 5 ms apart: a posted store may
    // land a little after its card is idle, and decode waits for its tag. A copy gets one: the engine trusts its event
    auto same = [&](int j, const void* p, size_t n, auto want, const std::string& what, int tries = 1) {
        size_t wrong = 0;
        if (!bad.empty() || !ok(cudaSetDevice(dev[j]), nm(j))) return false;
        for (int t = 0; t < tries; t++) {
            if (!ok(cudaMemcpy(g.data(), p, n * 4, cudaMemcpyDeviceToHost), what)) return false;
            wrong = 0;
            for (size_t i = 0; i < n; i++) wrong += g[i] != want(i);
            if (!wrong) return true;
            if (t + 1 < tries) usleep(5000);
        }
        bad = what + ": " + std::to_string(wrong) + " of " + std::to_string(n) + " values of the exchange test are wrong" + cur;
        return false;
    };
    auto pairs = [&](auto fn) {
        for (int j = 0; j < nc; j++)
            for (int k = 0; k < nc && bad.empty(); k++)
                if (j != k) fn(j, k, rx[j] + (size_t)k * (wb + cb), nm(k) + " -> " + nm(j));
    };
    for (int k = 0; k < nc && bad.empty(); k++) {
        ok(cudaSetDevice(dev[k]), nm(k));
        ok(cudaMalloc(&src[k], std::max<size_t>((size_t)WT * 4, cb)), nm(k) + " test buffer");
        ok(cudaMalloc(&rx[k], (wb + cb) * nc), nm(k) + " test buffer");
        ok(cudaEventCreateWithFlags(&ev[k], cudaEventDisableTiming), nm(k) + " test event");
    }
    if (host && bad.empty()) ok(cudaHostAlloc((void**)&hb, wb * nc, cudaHostAllocPortable | cudaHostAllocMapped), "pinned test buffer");
    auto seg = [&](void* p) {   // one row of WT u32 at p
        XSeg s{};
        s.p[0] = (uint32_t*)p;
        s.ld[0] = s.w[0] = WT;
        s.rmask[0] = -1;
        s.nr[0] = 1;
        s.nseg = 1;
        s.wpr = W;
        s.tot = WT;
        return s;
    };
    for (int round = 0; round < 3 && bad.empty(); round++) {
        const unsigned tag = 0x5a000001u + round;
        for (int k = 0; k < nc && bad.empty(); k++) {
            for (size_t i = 0; i < h.size(); i++) h[i] = pat(round, k, i);
            ok(cudaSetDevice(dev[k]), nm(k)) && ok(cudaMemcpy(src[k], h.data(), cb, cudaMemcpyHostToDevice), nm(k) + " test pattern");
        }
        for (int k = 0; k < nc && bad.empty(); k++) {   // the senders write
            if (!ok(cudaSetDevice(dev[k]), nm(k))) break;
            XDst d{}, dh{};
            for (int j = 0; j < nc; j++)
                if (j != k) d.p[d.n++] = (uint4*)(rx[j] + (size_t)k * (wb + cb));
            if (peer) k_xpush_n<<<W / 128, 128>>>(seg(src[k]), 1, d, tag);
            if (host) {
                dh.p[dh.n++] = hb + (size_t)k * W;
                k_xpush_n<<<W / 128, 128>>>(seg(src[k]), 1, dh, tag);
            }
            ok(cudaGetLastError(), "exchange test on " + nm(k));
            for (int j = 0; j < nc && bad.empty(); j++)
                if (j != k) ok(cudaMemcpyAsync(rx[j] + (size_t)k * (wb + cb) + wb, src[k], cb, cudaMemcpyDefault, 0), nm(k) + " -> " + nm(j));
        }
        if (!finish("writes")) break;
        pairs([&](int j, int k, uint8_t* p, const std::string& pr) {
            if (peer) same(j, p, (size_t)W * 4, [&](size_t i) { return i % 4 == 3 ? tag : pat(round, k, i / 4 * 3 + i % 4); }, pr + ", stored words", 20);
            same(j, p + wb, cb / 4, [&](size_t i) { return pat(round, k, i); }, pr + ", copied by the sender");
        });
        cur = hhint;
        for (int k = 0; k < nc && host && bad.empty(); k++) {   // the words in host memory: seen by the CPU first (a card polling
            size_t wrong = 0;                                    // for a word that never came would trap after 20 s) ..
            for (int t = 0; t < 20; t++) {
                const volatile uint32_t* q = (const volatile uint32_t*)(hb + (size_t)k * W);
                wrong = 0;
                for (size_t i = 0; i < (size_t)W * 4; i++) wrong += q[i] != (i % 4 == 3 ? tag : pat(round, k, i / 4 * 3 + i % 4));
                if (!wrong) break;
                usleep(5000);
            }
            if (wrong) bad = nm(k) + " -> host memory: " + std::to_string(wrong) + " values of the exchange test are wrong" + hhint;
        }
        for (int j = 0; j < nc && host && bad.empty(); j++) {   // .. then pulled by every other card
            if (!ok(cudaSetDevice(dev[j]), nm(j))) break;
            XSrcs x{};
            for (int k = 0; k < nc; k++)
                if (k != j) {
                    x.m[x.n].g = seg(rx[j] + (size_t)k * (wb + cb));
                    x.m[x.n].src = hb + (size_t)k * W;
                    x.m[x.n].b0 = x.n * (W / 128);
                    x.n++;
                }
            k_xpull_n<<<x.n * (W / 128), 128>>>(x, 1, tag);
            ok(cudaGetLastError(), "exchange test on " + nm(j));
        }
        if (!finish("host memory")) break;
        if (host)
            pairs([&](int j, int k, uint8_t* p, const std::string& pr) {
                same(j, p, WT, [&](size_t i) { return pat(round, k, i); }, pr + ", through host memory");
            });
        cur = hint;
        pairs([&](int j, int k, uint8_t* p, const std::string& pr) {   // the receivers read: a kernel (inverted: other bytes
            if (!ok(cudaSetDevice(dev[j]), nm(j))) return;              // than the copy before and after it)
            // (without peer access: this card's own copy, only to change the bytes for the next step)
            k_xread_inv<<<cdiv(cb / 4, 256), 256>>>((uint32_t*)(p + wb), peer ? src[k] : (uint32_t*)(p + wb), cb / 4);
            ok(cudaGetLastError(), pr + ", read by a kernel");
        });
        if (!finish("kernel reads")) break;
        pairs([&](int j, int k, uint8_t* p, const std::string& pr) {
            same(j, p + wb, cb / 4, [&](size_t i) { return ~pat(round, k, i); }, pr + ", read by a kernel");
        });
        pairs([&](int j, int k, uint8_t* p, const std::string& pr) {
            if (ok(cudaSetDevice(dev[j]), nm(j))) ok(cudaMemcpyAsync(p + wb, src[k], cb, cudaMemcpyDefault, 0), pr + ", copied by the receiver");
        });
        if (!finish("copies by the receiver")) break;
        pairs([&](int j, int k, uint8_t* p, const std::string& pr) {
            same(j, p + wb, cb / 4, [&](size_t i) { return pat(round, k, i); }, pr + ", copied by the receiver");
        });
    }
    // last, the reader first, as in decode: one card polls, then the others store. (A 16-byte store that reached a reader in two
    // parts would show here; the rounds above have proven that the words arrive, so the poller does not wait for ever. One
    // card at a time: no card polls on one stream while it owes words on another, which decode never does either.)
    for (int j = 0; j < nc && host && bad.empty() && !g_xgate; j++) {   // (not with two ranks on one card, DSV4_TEST_DEVS)
        cur = hhint;
        const unsigned tag = 0x5a000010u + j;
        for (int k = 0; k < nc && bad.empty(); k++) {
            for (size_t i = 0; i < h.size(); i++) h[i] = pat(9 + j, k, i);
            ok(cudaSetDevice(dev[k]), nm(k)) && ok(cudaMemcpy(src[k], h.data(), cb, cudaMemcpyHostToDevice), nm(k) + " test pattern");
        }
        if (!bad.empty() || !ok(cudaSetDevice(dev[j]), nm(j))) break;
        XSrcs x{};
        for (int k = 0; k < nc; k++)
            if (k != j) {
                x.m[x.n].g = seg(rx[j] + (size_t)k * (wb + cb));
                x.m[x.n].src = hb + (size_t)k * W;
                x.m[x.n].b0 = x.n * (W / 128);
                x.n++;
            }
        k_xpull_n<<<x.n * (W / 128), 128>>>(x, 1, tag);
        ok(cudaGetLastError(), "exchange test on " + nm(j));
        usleep(1000);   // (the reader polls before the first word is stored)
        for (int k = 0; k < nc && bad.empty(); k++) {
            if (k == j || !ok(cudaSetDevice(dev[k]), nm(k))) continue;
            XDst dh{};
            dh.p[dh.n++] = hb + (size_t)k * W;
            k_xpush_n<<<W / 128, 128>>>(seg(src[k]), 1, dh, tag);
            ok(cudaGetLastError(), "exchange test on " + nm(k));
        }
        if (!finish("polling host memory")) break;
        for (int k = 0; k < nc && bad.empty(); k++)
            if (k != j) same(j, rx[j] + (size_t)k * (wb + cb), WT, [&](size_t i) { return pat(9 + j, k, i); }, nm(k) + " -> " + nm(j) + ", polled in host memory");
    }
    if (!bad.empty()) return bad;   // nothing is freed: a card may still be busy and a free would wait for it; the callers exit
    for (int k = 0; k < nc; k++) {
        if (cudaSetDevice(dev[k]) != cudaSuccess) continue;
        if (ev[k]) cudaEventDestroy(ev[k]);
        if (src[k]) cudaFree(src[k]);
        if (rx[k]) cudaFree(rx[k]);
    }
    if (hb) cudaFreeHost(hb);
    cudaGetLastError();
    return bad;
}
// P1-2.3 Loaded Startup Probes under DramLoadGuard (0-AVX DDR4 contention):
//   1. Simultaneous multi-GPU pinned H2D PCIe BW per card -> E->pcie_h2d_gbs[k] (feeds moe_prefill & DSV4_PCIE_BAL)
//   2. Loaded P2P-vs-Host decode LL12 ring benchmark (when NC >= 4 && peer && DSV4_XRING=auto|unset)
static void probe_pcie_and_xring(Engine* E, const std::vector<int>& dev, bool peer, bool auto_xring) {
    const int nc = (int)dev.size();
    if (nc <= 0) return;
    const bool use_load = !(getenv("DSV4_NOLOADPROBE") && atoi(getenv("DSV4_NOLOADPROBE")) != 0);
    CpuCoreMap pmap = build_cpu_core_map(E->o.cpu_threads, 1);
    DramLoadGuard dload(pmap.lane_cpus, use_load);

    // 1. Simultaneous multi-GPU pinned H2D PCIe bandwidth probe (32 MiB x 4 rounds; H2D-only -> zero full-duplex PCI SERR risk)
    constexpr size_t H2D_B = 32ULL << 20;
    constexpr int H2D_R = 4;
    std::vector<uint8_t*> hbuf(nc, nullptr), dbuf(nc, nullptr);
    std::vector<cudaStream_t> st(nc, nullptr);
    std::vector<cudaEvent_t> e0(nc, nullptr), e1(nc, nullptr);
    bool h2d_ok = true;
    for (int k = 0; k < nc && h2d_ok; k++) {
        if (cudaSetDevice(dev[k]) != cudaSuccess ||
            cudaHostAlloc((void**)&hbuf[k], H2D_B, cudaHostAllocPortable) != cudaSuccess ||
            cudaMalloc(&dbuf[k], H2D_B) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st[k], cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreate(&e0[k]) != cudaSuccess || cudaEventCreate(&e1[k]) != cudaSuccess) {
            h2d_ok = false;
            cudaGetLastError();
        } else {
            memset(hbuf[k], 0x3c + k, H2D_B);
        }
    }
    if (h2d_ok) {
        std::vector<std::vector<float>> ms_all(nc);
        for (int r = -1; r < H2D_R; r++) {
            for (int k = 0; k < nc; k++) {
                cudaSetDevice(dev[k]);
                if (r >= 0) cudaEventRecord(e0[k], st[k]);
                cudaMemcpyAsync(dbuf[k], hbuf[k], H2D_B, cudaMemcpyHostToDevice, st[k]);
                if (r >= 0) cudaEventRecord(e1[k], st[k]);
            }
            for (int k = 0; k < nc; k++) {
                cudaSetDevice(dev[k]);
                cudaStreamSynchronize(st[k]);
                if (r >= 0) {
                    float ms = 0.f;
                    cudaEventElapsedTime(&ms, e0[k], e1[k]);
                    if (ms > 0.01f) ms_all[k].push_back(ms);
                }
            }
        }
        for (int k = 0; k < nc; k++) {
            if (!ms_all[k].empty()) {
                std::sort(ms_all[k].begin(), ms_all[k].end());
                const float med = ms_all[k][ms_all[k].size() / 2];
                E->pcie_h2d_gbs[k] = std::clamp(((double)H2D_B / 1e9) / ((double)med / 1e3), 2.0, 128.0);
            }
        }
    }
    for (int k = 0; k < nc; k++) {
        cudaSetDevice(dev[k]);
        if (e0[k]) cudaEventDestroy(e0[k]);
        if (e1[k]) cudaEventDestroy(e1[k]);
        if (st[k]) cudaStreamDestroy(st[k]);
        if (dbuf[k]) cudaFree(dbuf[k]);
        if (hbuf[k]) cudaFreeHost(hbuf[k]);
    }
    cudaGetLastError();

    // 2. Loaded P2P-vs-Host decode ring benchmark (4+ cards with peer mesh, not two-ranks-on-one-card)
    double p2p_us = -1.0, host_us = -1.0;
    if (auto_xring && nc >= 4 && peer && !g_xgate) {
        constexpr int W = 512, WT = 3 * W, NW = 4, NR = 24, NS = NW + NR;   // 8 KB/pair LL12 payload, dedicated slot/round (0 race!)
        const size_t wb = (size_t)W * 16;
        uint4* hb = nullptr;
        std::vector<uint32_t*> src(nc, nullptr), dst(nc, nullptr);
        std::vector<uint8_t*> rx(nc, nullptr);
        std::vector<cudaStream_t> xs(nc, nullptr);
        bool xok = (cudaHostAlloc((void**)&hb, wb * nc * NS, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess);
        if (xok) memset(hb, 0, wb * nc * NS);
        for (int k = 0; k < nc && xok; k++) {
            if (cudaSetDevice(dev[k]) != cudaSuccess ||
                cudaMalloc(&src[k], (size_t)WT * 4) != cudaSuccess ||
                cudaMalloc(&dst[k], (size_t)WT * 4 * nc) != cudaSuccess ||
                cudaMalloc(&rx[k], wb * nc * NS) != cudaSuccess ||
                cudaStreamCreateWithFlags(&xs[k], cudaStreamNonBlocking) != cudaSuccess) {
                xok = false;
                cudaGetLastError();
            } else {
                cudaMemsetAsync(src[k], 1, (size_t)WT * 4, xs[k]);
                cudaMemsetAsync(rx[k], 0, wb * nc * NS, xs[k]);
            }
        }
        auto seg = [&](void* p) {
            XSeg s{};
            s.p[0] = (uint32_t*)p;
            s.ld[0] = s.w[0] = WT;
            s.rmask[0] = -1;
            s.nr[0] = 1;
            s.nseg = 1;
            s.wpr = W;
            s.tot = WT;
            return s;
        };
        auto bench_ring = [&](bool use_host, unsigned tag0) -> double {
            auto run_rounds = [&](int r0, int r1) {
                for (int r = r0; r < r1; r++) {
                    const unsigned tag = tag0 + (unsigned)r;
                    const size_t hslot = (size_t)r * (size_t)nc * (size_t)W;
                    const size_t rslot = (size_t)r * (size_t)nc * wb;
                    for (int k = 0; k < nc; k++) {
                        cudaSetDevice(dev[k]);
                        XDst d{};
                        if (use_host) {
                            d.p[d.n++] = hb + hslot + (size_t)k * W;
                        } else {
                            for (int j = 0; j < nc; j++)
                                if (j != k) d.p[d.n++] = (uint4*)(rx[j] + rslot + (size_t)k * wb);
                        }
                        k_xpush_n<<<W / 128, 128, 0, xs[k]>>>(seg(src[k]), 1, d, tag);
                    }
                    for (int j = 0; j < nc; j++) {
                        cudaSetDevice(dev[j]);
                        XSrcs x{};
                        for (int k = 0; k < nc; k++)
                            if (k != j) {
                                x.m[x.n].g = seg(dst[j] + (size_t)k * WT);
                                x.m[x.n].src = use_host ? (hb + hslot + (size_t)k * W) : (uint4*)(rx[j] + rslot + (size_t)k * wb);
                                x.m[x.n].b0 = x.n * (W / 128);
                                x.n++;
                            }
                        k_xpull_n<<<x.n * (W / 128), 128, 0, xs[j]>>>(x, 1, tag);
                    }
                }
            };
            run_rounds(0, NW);
            for (int k = 0; k < nc; k++) { cudaSetDevice(dev[k]); cudaStreamSynchronize(xs[k]); }
            const auto t0 = clk::now();
            run_rounds(NW, NS);
            for (int k = 0; k < nc; k++) { cudaSetDevice(dev[k]); cudaStreamSynchronize(xs[k]); }
            return ms_since(t0) * 1000.0 / (double)NR;
        };
        if (xok) {
            p2p_us = bench_ring(false, 0x6b000001u);
            host_us = bench_ring(true, 0x6c000001u);
            // Only auto-switch to pinned-host decode rings when P2P is genuinely pathological (>2x slower even under loaded DDR4);
            // on healthy PCIe Gen4 P2P, VRAM rings keep all 80 inter-GPU barriers off DDR4 so the CPU lane owns 100% of host RAM BW!
            if (host_us > 1.0 && p2p_us > 1.0 && host_us < p2p_us * 0.50) {
                E->xring_host = true;
            }
        }
        for (int k = 0; k < nc; k++) {
            cudaSetDevice(dev[k]);
            if (xs[k]) cudaStreamDestroy(xs[k]);
            if (src[k]) cudaFree(src[k]);
            if (dst[k]) cudaFree(dst[k]);
            if (rx[k]) cudaFree(rx[k]);
        }
        if (hb) cudaFreeHost(hb);
        cudaGetLastError();
    }
    dload.stop();

    std::string h2d_s;
    for (int k = 0; k < nc; k++) {
        char b[32];
        snprintf(b, sizeof b, "%s%.1f", k ? "/" : "", E->pcie_h2d_gbs[k]);
        h2d_s += b;
    }
    if (p2p_us > 0.0 && host_us > 0.0) {
        logf_("loaded probes (%s): concurrent H2D [%s] GB/s; decode ring p2p=%.1f us vs host=%.1f us -> %s\n",
              use_load ? "DramLoadGuard" : "idle", h2d_s.c_str(), p2p_us, host_us,
              E->xring_host ? "host (DSV4_XRING=auto)" : "vram P2P (DSV4_XRING=auto)");
    } else if (h2d_ok) {
        logf_("loaded probes (%s): concurrent H2D [%s] GB/s\n", use_load ? "DramLoadGuard" : "idle", h2d_s.c_str());
    }
}
Engine* create(const Options& opt) {
    auto t0 = clk::now();
    const std::vector<int> devs = pick_cards(opt);
    std::string ldtl_s;   // R24 [dsv4-r24-load]: elapsed seconds at the load steps (one log line)
    auto ldtl = [&](const char* what) {
        char b[96];
        snprintf(b, sizeof b, "%s%s %.1f", ldtl_s.empty() ? "" : ", ", what, ms_since(t0) / 1e3);
        ldtl_s += b;
    };
    Engine* E = new Engine();
    E->o = opt;
    E->ds_plain = true;   // R19: the first sequence starts with plain measuring steps too (reset() sets it for the next ones)
    const Options& o = E->o;
    // checkpoint, or (release prep [dsv4-rel-gguf]) the GGUF model: its tensors under the checkpoint's names, the
    // derived data in the cache dir (o.packed points there)
    if (!o.gguf_model.empty()) {
        gm_prepare(E);
        // [dsv4-rel-q8]: qr travels as fp32 (bf16 qr is exact only for FP8-rounded values, which Q8_0 weights do not see)
        E_qrb_off = true;
    } else {
        if (E->o.ckpt.empty() && getenv("DSV4_CKPT")) E->o.ckpt = getenv("DSV4_CKPT");   // (no private default path)
        DCHECK(!o.ckpt.empty(), "no model: --gguf <Maya-S dir> or --ckpt <DeepSeek-V4.1 dir> (or DSV4_CKPT)");
        ckpt_prepare(E);
    }
    SafeTensors& st = E->stf;
    ldtl("gguf/ckpt open");   // R24 [dsv4-r24-load] load timeline
    // pack meta
    Json pk = Json::parse(rd_file(o.packed + "/pack.json"));
    const int hot_conv = (int)pk["hot"].i();
    Json cbj = Json::parse(rd_file(o.packed + "/codebooks.json"));
    const char* cbn[5] = {"cb3g128", "cb2g128", "eg2", "eg3", "eg4"};
    const int cbk[5] = {8, 4, 4, 8, 16};
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < cbk[i]; j++) E->cb[i][j] = (float)cbj[cbn[i]][j].f();
    // usage ranks (pack.json carries the converter's ranking: rank[l][e])
    for (int l = 0; l < NL; l++) {
        E->L[l].rank.resize(NE);
        E->L[l].hfmt.resize(NE);
        for (int e = 0; e < NE; e++) {
            E->L[l].rank[e] = (int)pk["rank"][l][e].i();
            E->L[l].hfmt[e] = (int8_t)pk["fmt"][l][e].i();
        }
        E->L[l].ratio = ratio_of(l);
        E->L[l].lid = l;
    }
    {   // packs with FP4 host copies (B / C): the dynamic tier reassigns FP4 slots (no cb3 pool)
        bool fp4h = false;
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++) fp4h |= E->L[l].hfmt[e] == XF_FP4;
        if (fp4h && E->o.dyn) {
            E->dyn_fp4 = true;
            logf_("pack has FP4 host experts: dynamic tier over the FP4 slots\n");
        }
        // R16: a Maya-budget pack (every host expert M23): the pool holds M23 copies; no other codebook format beside it
        int nm23 = 0, ncb = 0;
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++) {
                nm23 += E->L[l].hfmt[e] == XF_M23;
                ncb += E->L[l].hfmt[e] == XF_CB3 || E->L[l].hfmt[e] == XF_CB2;
            }
        if (nm23) {
            DCHECK(!ncb && !fp4h, "an M23 pack takes no cb3 / cb2 / FP4 host experts beside it (%d / %d)", ncb, (int)fp4h);
            E->pfmt = XF_M23;
            E->m23conv = pk.has("convert") && pk["convert"].str == "m23";
            for (int i = 0; i + 1 < 8; i++) DCHECK(E->cb[0][i] < E->cb[0][i + 1], "cb3 codebook not ascending");   // review r16 L7
            for (int i = 0; i + 1 < 4; i++) DCHECK(E->cb[1][i] < E->cb[1][i + 1], "cb2 codebook not ascending");
            logf_("pack: %d experts in M23 (Maya byte budget: w1 / w3 cb2g128 + w2 cb3g128, %.3f MB each)%s\n", nm23,
                  expert_bytes(XF_M23) / 1e6, E->m23conv ? ", converted from the checkpoint at load" : "");
            if (E->o.band_cb3) { logf_("warning: --band-cb3 with an M23 pack: band off\n"); E->o.band_cb3 = 0; }
            if (E->o.dspark) logf_("warning: DSpark with an M23 pack is not measured (drafter stays FP4 / cb3)\n");
        }
        if (!E->o.gguf_dir.empty()) {   // R16 [dsv4-gguf-iq]: M23 pack metadata, expert bytes from the GGUF
            DCHECK(nm23 && E->o.dyn, "--gguf-experts needs an M23 pack (every expert a host format) and the dynamic tier");
            gg_setup(E, E->o.gguf_dir);
        }
        // Wave 2: lossless Ampere Tensor-Core MXFP4 MoE (FB=544 B fragment layout, default ON for native FP4; DSV4_FP4_MMA=0 off)
        E->fp4_mma = (!E->gg && E->pfmt != XF_M23) && (!getenv("DSV4_FP4_MMA") || atoi(getenv("DSV4_FP4_MMA")) != 0);
        if (E->fp4_mma) logf_("MXFP4 VRAM experts: lossless Ampere Tensor-Core MMA (FB=544 B fragment layout, DSV4_FP4_MMA=1)\n");
        else if (!E->gg && E->pfmt != XF_M23) logf_("MXFP4 VRAM experts: legacy scalar GEMV (DSV4_FP4_MMA=0)\n");
        E->xray.reload_env();
        E->egr.xray = &E->xray;
    }
    ldtl("pack meta");   // R24 [dsv4-r24-load] load timeline
    // ---- layer split by memory (estimate): per-layer non-expert bytes + hot experts of the converter's set
    int ndev = 0;
    DCK(cudaGetDeviceCount(&ndev));
    DCHECK(ndev >= 3 || !devs.empty(), "need 3 GPUs, have %d", ndev);
    const int NC = devs.empty() ? 3 : (int)devs.size();
    E->cards.resize(NC);
    const size_t XB = expert_bytes(XF_FP4);
    std::vector<double> lb(NL), lb0(NL);   // lb0: non-expert part only
    for (int l = 0; l < NL; l++) {
        double b = 175e6 + kv_bytes(o, true) + (is_kv_src(l) ? 22e6 : 0) + (is_idx_src(l) ? 6e6 : 0);
        if (is_engram(l)) b += 157e6 + 4 * D * 4;
        lb0[l] = b;
        int nh = 0;
        for (int e = 0; e < NE; e++) nh += E->L[l].rank[e] < hot_conv;
        b += (double)nh * XB;
        lb[l] = b;
    }
    for (int k = 0; k < NC; k++) {
        const int dev = devs.empty() ? k : devs[k];
        DCK(cudaSetDevice(dev));
        DCK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));   // lowest latency for the per-layer routing wait
        DCK(cudaFree(0));
        E->cards[k].dev = dev;
    }
    {   // [dsv4-vram-headroom] a card where another process already holds VRAM (a desktop: compositor, browser, ...)
        // sees that use grow after the load, and the step path still allocates lazily there (cuBLAS workspace, kernel
        // modules on first use): with only the reserve left, a desktop's growth made the first long prefill abort in
        // cuBLAS. Such a card may keep DSV4_DISPLAY_RESERVE_GB more (opt-in, default 0). Foreign use = the card's used bytes minus
        // the smallest used bytes over the cards (each holds just our new context here); >= 256 MB counts
        const char* dr = getenv("DSV4_DISPLAY_RESERVE_GB");   // extra GB left free on a card other processes use (0 = off)
        const double xg = dr && *dr ? std::max(0.0, atof(dr)) : 0.0;   // opt-in: the VRAM guard handles a shortage (measured: 0.5 GB costs card 1 40 slots, code -7.6 %)
        size_t used[MAXCARDS] = {}, umin = SIZE_MAX;
        for (int k = 0; k < NC; k++) {
            size_t fr = 0, to = 0;
            DCK(cudaSetDevice(E->cards[k].dev));
            DCK(cudaMemGetInfo(&fr, &to));
            used[k] = to - fr;
            umin = std::min(umin, used[k]);
        }
        for (int k = 0; k < NC; k++) {
            const size_t fo = used[k] - umin;
            E->cards[k].keep_extra = fo >= ((size_t)256 << 20) ? (size_t)(xg * 1e9) : 0;
            if (E->cards[k].keep_extra)
                logf_("card %d: %.2f GB held by other processes (a desktop?): %.2f GB more VRAM left free for their growth "
                      "(DSV4_DISPLAY_RESERVE_GB)\n", E->cards[k].dev, fo / 1e9, E->cards[k].keep_extra / 1e9);
        }
    }
    bool p2p_fail = false;
    // release prep: DSV4_NOP2P=1 = a stock driver (no peer access enabled at all; the driver stages cross-card copies)
    const bool nop2p = getenv("DSV4_NOP2P") && atoi(getenv("DSV4_NOP2P")) != 0;
    if (nop2p) logf_("DSV4_NOP2P=1: peer access disabled (host-memory collectives)\n");
    auto can_peer = [&](int k, int j) {
        int ok = 0;
        const int dk = E->cards[k].dev, dj = E->cards[j].dev;
        return !nop2p && (dk == dj || (cudaDeviceCanAccessPeer(&ok, dk, dj) == cudaSuccess && ok));
    };
    bool peer_en[MAXCARDS][MAXCARDS] = {};
    auto rollback_peer = [&]() {
        for (int k = 0; k < NC; k++) {
            bool any = false;
            for (int j = 0; j < NC; j++) any = any || peer_en[k][j];
            if (!any) continue;
            cudaSetDevice(E->cards[k].dev);
            for (int j = 0; j < NC; j++) {
                if (peer_en[k][j]) {
                    cudaDeviceDisablePeerAccess(E->cards[j].dev);
                    cudaGetLastError();
                    peer_en[k][j] = false;
                }
            }
        }
        p2p_fail = true;
    };
    bool all_can_peer = !nop2p && NC >= 2;
    for (int k = 0; k < NC; k++)
        for (int j = 0; j < NC; j++)
            if (E->cards[j].dev != E->cards[k].dev && !can_peer(k, j)) all_can_peer = false;
    if (all_can_peer) {
        for (int k = 0; k < NC && !p2p_fail; k++) {   // review L15: direct peer copies (hand-offs, compressed-row broadcasts)
            DCK(cudaSetDevice(E->cards[k].dev));
            for (int j = 0; j < NC && !p2p_fail; j++) {
                if (E->cards[j].dev != E->cards[k].dev) {
                    cudaError_t e = cudaDeviceEnablePeerAccess(E->cards[j].dev, 0);
                    if (e == cudaSuccess) {
                        peer_en[k][j] = true;
                    } else if (e != cudaErrorPeerAccessAlreadyEnabled) {
                        logf_("peer %d -> %d failed (%s): rolling back partial P2P mappings to host-memory mode\n",
                              k, j, cudaGetErrorString(e));
                        cudaGetLastError();
                        rollback_peer();
                    }
                    cudaGetLastError();
                }
            }
        }
    } else if (!nop2p && NC >= 2) {
        logf_("auto P2P probe: partial or unavailable peer mesh across %d cards -> using host-memory collectives\n", NC);
    }
    const char* xr = getenv("DSV4_XRING");   // 4+ cards with peer access: the decode rings in card (vram, default) or host memory
    if (xr && *xr && NC <= 3) logf_("warning: DSV4_XRING ignored (it acts with DSV4_NC >= 4)\n");
    if (NC == 3 && (getenv("DSV4_TEST_XCHECK") || (all_can_peer && !p2p_fail))) {   // Wave 6b: verify 3-card P2P integrity + auto-rollback to hostx on corruption
        bool peer = all_can_peer && !p2p_fail;
        const bool test_host = getenv("DSV4_TEST_XCHECK") != nullptr || !peer;
        const auto tx = clk::now();
        std::string why = xcheck_cards(devs, peer, test_host);
        if (!why.empty() && peer && !getenv("DSV4_TEST_XCHECK")) {
            logf_("warning: 3-card P2P integrity check failed (%s) -> rolling back P2P to host-memory collectives\n", why.c_str());
            rollback_peer();
            peer = false;
            why = xcheck_cards(devs, false, true);
        }
        if (getenv("DSV4_TEST_XCHECK"))
            logf_("DSV4_TEST_XCHECK: 3 cards (%s): %s\n", peer ? "peer access and host memory" : "host memory", why.empty() ? "exchange test passed" : why.c_str());
        else if (why.empty())
            logf_("3 cards: exchange test passed between all 3 pairs (%s, %.0f ms)\n", peer ? "peer access" : "host memory", ms_since(tx));
        if (!why.empty()) throw CardsRefused(why);
    }
    if (NC > 3) {
        g_fatal_E = E;
        dsv4_on_fatal = cards_fatal;
        const auto tx = clk::now();
        logf_("%d cards (DSV4_NC): testing the exchange between all pairs\n", NC);
        bool peer = all_can_peer && !p2p_fail;
        bool auto_xring = (!xr || !*xr || !strcmp(xr, "auto"));
        if (xr && *xr && peer && strcmp(xr, "auto")) {
            if (strcmp(xr, "host") && strcmp(xr, "vram")) logf_("warning: DSV4_XRING=%s ignored (auto, host or vram)\n", xr);
            else E->xring_host = !strcmp(xr, "host");
        } else if (xr && *xr && !peer && strcmp(xr, "auto"))
            logf_("warning: DSV4_XRING ignored: without peer access the decode rings are in host memory\n");
        bool host = !peer || E->xring_host || auto_xring;
        std::string why = xcheck_cards(devs, peer, host);
        if (!why.empty() && peer && !getenv("DSV4_NOHOSTX")) {
            logf_("warning: %d-card P2P integrity check failed (%s) -> rolling back P2P to host-memory collectives\n", NC, why.c_str());
            rollback_peer();
            peer = false;
            E->xring_host = false;
            auto_xring = false;
            host = true;
            why = xcheck_cards(devs, false, true);
        }
        if (!why.empty()) throw CardsRefused("DSV4_NC=" + std::to_string(NC) + " refused: " + why);
        logf_("%d cards (DSV4_NC): exchange test passed between all %d pairs (%s, %.0f ms)\n", NC, NC * (NC - 1) / 2,
              peer ? (host ? "peer access and host memory" : "peer access") : "host memory", ms_since(tx));
        // Performance Tuner (Level 1 Hardware Profile + Level 2 Model Wisdom MW_DSV4.1_1214)
        const bool pt_off = o.perf_tuner_off || (getenv("QE_PERF_TUNER") && atoi(getenv("QE_PERF_TUNER")) == 0);
        const bool pt_recal_hw = o.recalibrate_hw || (getenv("QE_RECALIBRATE") && atoi(getenv("QE_RECALIBRATE")) != 0) ||
                                 (getenv("QE_RECALIBRATE_HW") && atoi(getenv("QE_RECALIBRATE_HW")) != 0);
        const bool pt_recal_mw = o.recalibrate_model || pt_recal_hw ||
                                 (getenv("QE_RECALIBRATE_MODEL") && atoi(getenv("QE_RECALIBRATE_MODEL")) != 0);
        if (!pt_off) {
            qe_pt::HwProfileOptions hopt;
            hopt.cache_dir = o.perf_cache_dir.empty() ? qe_pt::default_perf_cache_dir(o.cache_dir) : o.perf_cache_dir;
            hopt.storage_probe_dir = o.cache_dir.empty() ? hopt.cache_dir : o.cache_dir;
            hopt.gpu_ids = devs;
            hopt.force_recalibrate = pt_recal_hw;
            hopt.disable_p2p = !peer;
            E->hw_profile = qe_pt::load_or_probe_hw_profile_cuda(hopt);
            E->wisdom = load_or_tune_dsv4_wisdom(E, E->hw_profile, devs, peer, hopt.cache_dir, pt_recal_mw, false);
            apply_dsv4_wisdom(E, E->hw_profile, E->wisdom);
            if (auto_xring && peer && E->wisdom.valid) E->xring_host = E->wisdom.plan.xring_host;
        } else {
            probe_pcie_and_xring(E, devs, peer, auto_xring);
        }
        if (E->xring_host && !getenv("DSV4_NOLLGATE")) {
            const int one = 1;   // one poller per block on host words, as without P2P
            for (auto& c : E->cards) {
                DevGuard dg(c.dev);
                DCK(cudaMemcpyToSymbol(c_llgate, &one, sizeof one));
            }
        }
        if (E->xring_host) logf_("decode exchange rings in pinned host memory (DSV4_XRING=%s)\n", auto_xring ? "auto" : "host");
    } else if (NC >= 1) {
        const bool peer2 = (NC >= 2) && all_can_peer && !p2p_fail;
        const bool pt_off = o.perf_tuner_off || (getenv("QE_PERF_TUNER") && atoi(getenv("QE_PERF_TUNER")) == 0);
        const bool pt_recal_hw = o.recalibrate_hw || (getenv("QE_RECALIBRATE") && atoi(getenv("QE_RECALIBRATE")) != 0) ||
                                 (getenv("QE_RECALIBRATE_HW") && atoi(getenv("QE_RECALIBRATE_HW")) != 0);
        const bool pt_recal_mw = o.recalibrate_model || pt_recal_hw ||
                                 (getenv("QE_RECALIBRATE_MODEL") && atoi(getenv("QE_RECALIBRATE_MODEL")) != 0);
        if (!pt_off) {
            qe_pt::HwProfileOptions hopt;
            hopt.cache_dir = o.perf_cache_dir.empty() ? qe_pt::default_perf_cache_dir(o.cache_dir) : o.perf_cache_dir;
            hopt.storage_probe_dir = o.cache_dir.empty() ? hopt.cache_dir : o.cache_dir;
            hopt.gpu_ids = devs;
            hopt.force_recalibrate = pt_recal_hw;
            hopt.disable_p2p = !peer2;
            E->hw_profile = qe_pt::load_or_probe_hw_profile_cuda(hopt);
            E->wisdom = load_or_tune_dsv4_wisdom(E, E->hw_profile, devs, peer2, hopt.cache_dir, pt_recal_mw, false);
            apply_dsv4_wisdom(E, E->hw_profile, E->wisdom);
        } else {
            probe_pcie_and_xring(E, devs, peer2, false);
        }
    }
    if (NC == 1) {
        E->asplit = false;
        E->hostx = false;
        logf_("single GPU (DSV4_NC=1): attention, MoE, and output head run locally (zero cross-GPU collectives)\n");
    } else if (o.asplit) {   // R8: the attention split needs direct stores between every pair of cards (or hostx)
        E->asplit = all_can_peer && !p2p_fail;
        // (GGUF pool or native lossless --ckpt mode: splits exchange through LL12 receive words and staged copies)
        E->hostx = !E->asplit && NC >= 2 && (!o.gguf_dir.empty() || E->ckpt_native) && !getenv("DSV4_NOHOSTX");
        if (E->hostx) E->asplit = true;
        if (E->hostx && !getenv("DSV4_NOLLGATE")) {   // [dsv4-rel-pollbo]: one poller per block on host words
            const int one = 1;
            for (int k = 0; k < NC; k++) {
                DevGuard dg(E->cards[k].dev);
                DCK(cudaMemcpyToSymbol(c_llgate, &one, sizeof one));
            }
        }
        if (NC > 3) {
            if (!E->asplit) throw CardsRefused("DSV4_NC=" + std::to_string(NC) + " without peer access needs the exchange through host memory (DSV4_NOHOSTX turns it off)");
            logf_(E->hostx ? "%d cards (DSV4_NC), no P2P between every pair of cards: attention split over the cards through host memory\n"
                           : "%d cards (DSV4_NC): attention split over the cards (P2P)\n", NC);
            if (!E->hostx) logf_("%d cards: %d-helper prefill partial sums use parallel disjoint hsred combine\n", NC, NC - 1);
        } else
        logf_(all_can_peer && !p2p_fail ? "attention split over the %d cards (P2P)\n"
              : E->hostx ? "no P2P between every pair of cards: attention split over the %d cards through host memory\n"
                         : "warning: no P2P between every pair of cards: attention split off\n", NC);
    }
    E->xring_shared = NC > 3 && x_in_host(E);
    // R9 expert split: needs the P2P/hostx stores of the attention split; the cb3 tiers (dynamic cb3 pool, static band) stay
    // on the owner card, so it is off with them
    E->xsplit = (NC >= 2) && o.xsplit && E->asplit && !o.band_cb3 && (E->dyn_fp4 || !o.dyn);
    if (NC >= 2 && o.xsplit && !E->xsplit) logf_("expert split off (needs P2P/hostx, FP4 dynamic tier or --dyn 0, no --band-cb3)\n");
    if (E->xsplit) logf_("hot experts of every layer split over the %d cards%s\n", NC, E->hostx ? " (host memory)" : " (P2P)");
    // R16: the non-FP4 pool (M23 / GGUF packs: every expert has a host copy) spread over the cards, each card running its
    // own pool experts of every layer on a copy of x / ids / w (the R9 X4 / X5 exchanges); results added in routing order
    E->psplit = (NC >= 2) && !E->xsplit && E->asplit && o.dyn && !E->dyn_fp4 && E->pfmt != XF_CB3 && !o.band_cb3 && !getenv("DSV4_NOPSPLIT");
    if (E->psplit) logf_("pool experts of every layer split over the %d cards%s\n", NC, E->hostx ? " (host memory)" : " (P2P)");
    E->borrow = o.borrow && E->xsplit && E->dyn_fp4;
    // R19 [dsv4-r19-pool]: the split M23 / GGUF pool lends its tail to long prefills (every expert has a host copy)
    E->gborrow = o.borrow && !E->borrow && E->psplit && !getenv("DSV4_NOGBORROW");
    if (E->gborrow) logf_("workspace borrowing from the split pool's tail (prefill only)\n");
    g_pfxa_bytes = 0;
    // review pf12 M1: only where the prefetch can run (pfx_on's static conditions); Wave 6b: also enabled on non-P2P (E->hostx) since pfx is 100% Host->Device DMA!
    const bool pfx_can = !getenv("DSV4_NOPFX") && !(getenv("DSV4_PFX_MAX") && atoi(getenv("DSV4_PFX_MAX")) <= 0) &&
                         o.pdist && E->asplit && E->cards.size() >= (E_pd2 ? 2 : 3) && !getenv("DSV4_NOLB") &&
                         !getenv("DSV4_PDCHK");
    if (E->gborrow && E->gg && E_pfxb_n > 0 && pfx_can) {   // [dsv4-pf12-pfxb]
        size_t mx = 0;
        for (int l = 0; l < NL; l++) mx = std::max(mx, expert_bytes(E->gg->fmt[l]));
        g_pfxa_bytes = (size_t)E_pfxb_n * mx;
        logf_("prefill prefetch arena planned: %d slots (%.2f GB per card) in the borrowed tail for chunks of >= %d rows\n",
              E_pfxb_n, g_pfxa_bytes / 1e9, E_pfxb_min);
    } else if (E->borrow && E->ckpt_native && E_pfxb_n > 0 && pfx_can) {
        // Wave 5: unlock [dsv4-pf12-pfxb] host-expert prefetch arena for native FP4 long prefills (n >= 6145)!
        // 24 FP4 slots/card (451 MB) x NC cards cold experts overlapped over PCIe during attention.
        const int nslots = std::min(E_pfxb_n, 24);
        g_pfxa_bytes = (size_t)nslots * expert_bytes(XF_FP4);
        logf_("prefill prefetch arena planned (native FP4): %d slots (%.2f GB per card) in the borrowed tail for chunks of >= %d rows\n",
              nslots, g_pfxa_bytes / 1e9, E_pfxb_min);
    }
    // Head split works both with P2P and through host memory (Q8_0 or BF16 staged copies)
    E->hsplit = (NC >= 2) && o.hsplit && E->asplit;
    if (NC >= 2 && o.borrow && !E->borrow && !E->gborrow) logf_("workspace borrowing off (needs the expert split and the FP4 dynamic tier)\n");   // r9 L5
    if (NC >= 2 && o.hsplit && !E->hsplit) logf_("output head split off (needs P2P or hostx between every pair)\n");
    ldtl("peer setup");   // R24 [dsv4-r24-load] load timeline
    g_mtag = 1;
    if (const char* f = getenv("DSV4_IMAGES"); f && *f) {   // [dsv4-images] step_vision.cuh
        const std::string fs(f);
        struct stat st_im{};
        const bool is_dir = (stat(f, &st_im) == 0 && S_ISDIR(st_im.st_mode));
        const bool is_json = fs.size() > 5 && fs.substr(fs.size() - 5) == ".json";
        if (fs == "1" || fs == "ckpt" || is_dir || is_json) {
            if (E->stf.has("layers.0.ffn.gate.bias_vl")) {
                E->img_from_ckpt = true;
                logf_("images: on (bias_vl from native checkpoint)\n");
            } else {
                logf_("warning: DSV4_IMAGES=%s set, but layers.0.ffn.gate.bias_vl not found in checkpoint\n", f);
            }
        } else {
            E->img_st = std::make_unique<SafeTensors>();
            E->img_st->open(f);
            logf_("images: on (%s)\n", f);
        }
    } else if (E->ckpt_native && E->stf.has("layers.0.ffn.gate.bias_vl") &&
               (!getenv("DSV4_NOIMAGES") || atoi(getenv("DSV4_NOIMAGES")) == 0)) {
        E->img_from_ckpt = true;
        logf_("images: on (native checkpoint bias_vl detected)\n");
    }
#include "load_cards.cuh"   // per card: streams, cuBLAS, rope tables, caches, workspaces; context reservation
    preload_kernels(E);   // [dsv4-lazyload] (capi.cpp); in front of the plan of the expert pool, which sees the memory they take
#include "load_layers.cuh"   // layer split over the cards, layer weights
#include "load_slots.cuh"   // expert slots and pools on each card, hot set, dynamic tier
#include "load_host.cuh"   // host tiers (Engram tables, pinned host experts), lanes, graphs, the end of the load
}

