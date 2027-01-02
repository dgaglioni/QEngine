#pragma once
// QEngine Performance Tuner — Level 1 + Level 2 Live CUDA/CPU Calibrator for Qwen3.8-Flash-Next W8A16
// Included inside engine.cu (compiled by nvcc once in qfn_w8_obj, already inside namespace flash).
//
// Guarantees:
//   - Consumes shared Level 1 Hardware_Profiler (src/common/perf_tuner/hw_probe_cuda.cuh, included by engine.cu).
//   - NEVER modifies GPU power limits or clock caps.
//   - Checks cudaGetLastError() after every micro-benchmark launch.
//   - Frees 100% of temporary calibration allocations before returning (0 B permanent VRAM/host tax).
//   - Skips overwriting persistent cache if another GPU compute process is active.
//   - Measures decode AllReduce BOTH idle AND under live multi-thread >= 2x L3 DDR4 contention (eliminates idle Host-AR trap).

static std::string qfn_w8_model_fingerprint(const std::string& model_dir, WeightFormat fmt) {
    uint64_t nfiles = 0, tot_bytes = 0, mtime_xor = 0;
    if (DIR* d = opendir(model_dir.c_str())) {
        while (dirent* de = readdir(d)) {
            const std::string nm = de->d_name;
            if (nm.size() > 12 && nm.compare(nm.size() - 12, 12, ".safetensors") == 0) {
                struct stat st{};
                if (stat((model_dir + "/" + nm).c_str(), &st) == 0) {
                    nfiles++;
                    tot_bytes += (uint64_t)st.st_size;
                    mtime_xor ^= (uint64_t)st.st_mtime + 0x9e3779b97f4a7c15ULL * nfiles;
                }
            }
        }
        closedir(d);
    }
    char buf[160];
    snprintf(buf, sizeof buf, "qfn_%s_H%d_L%d_E%d_G%d_f%llu_b%llu_m%08llx",
             fmt == WeightFormat::Int8 ? "w8a16" : "w4a16", H, LAYERS, NE, NGRP,
             (unsigned long long)nfiles, (unsigned long long)tot_bytes,
             (unsigned long long)(mtime_xor & 0xffffffffULL));
    return std::string(buf);
}

// Micro-benchmark 1: Pinned cold-DDR (> 2x L3, THP mmap) AVX2/scalar W8A16 expert group sweep (M=1,2,4,8) + L3 warm speedup
static void bench_qfn_w8_cpu_lane(QfnWisdomBench& b, int ngpu, double l3_mib) {
    const QfnCpuTopology topo = qfn_cpu_discover_topology(ngpu, 0, -1);
    const int max_thr = (topo.sockets >= 2) ? 48 : 32;
    const int nthr = std::max(1, std::min(max_thr, (int)topo.lane_cores.size()));
    const size_t gbytes = GRP_BYTES8;  // ~998 KB per W8A16 expert group
    // Ensure buffer strictly exceeds 2x effective L3 (e.g. >= 480 MB on 224 MiB flat-VM EPYC)
    const size_t target_mb = std::max<size_t>(128, (size_t)std::ceil(std::max(32.0, l3_mib) * 2.2));
    const int kColdGroups = std::clamp((int)((target_mb * 1048576ULL + gbytes - 1) / gbytes), 128, 640);
    const size_t tot_bytes = (size_t)kColdGroups * gbytes;

    uint8_t* cold_buf = (uint8_t*)mmap(nullptr, tot_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (cold_buf == MAP_FAILED) return;
    (void)madvise(cold_buf, tot_bytes, MADV_HUGEPAGE);
    // Parallel first-touch across lane cores so pages + THP TLBs are hot and NUMA-distributed
    {
        std::vector<std::thread> init_ths;
        for (int t = 1; t < nthr; t++) {
            init_ths.emplace_back([&, t]() {
                if (t < (int)topo.lane_cores.size()) qfn_cpu_pin_current_to(topo.lane_cores[t]);
                const size_t g0 = (size_t)t * kColdGroups / nthr;
                const size_t g1 = (size_t)(t + 1) * kColdGroups / nthr;
                if (g1 > g0) std::memset(cold_buf + g0 * gbytes, 0x11, (g1 - g0) * gbytes);
            });
        }
        const size_t g1 = (size_t)kColdGroups / nthr;
        if (g1 > 0) std::memset(cold_buf, 0x11, g1 * gbytes);
        for (auto& th : init_ths) th.join();
    }

    std::vector<uint16_t> x_bf16((size_t)8 * H, 0x3b80u);  // benign small BF16
    std::vector<float> y_out((size_t)nthr * 8 * H, 0.0f);
    const uint8_t rows_seq[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const float wts_seq[8] = {0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f};
    const int mode = qfn_cpu_has_avx2() ? 0 : 2;

    auto run_parallel = [&](int m, int ngrp, int reps) -> double {
        double best_gbs = 0.0;
        for (int rep = 0; rep < reps; rep++) {
            std::atomic<int> ready{0}, go{0};
            std::atomic<int> next_g{0};
            std::vector<std::thread> ths;
            ths.reserve(nthr > 1 ? nthr - 1 : 0);
            for (int t = 1; t < nthr; t++) {
                ths.emplace_back([&, t]() {
                    if (t < (int)topo.lane_cores.size()) qfn_cpu_pin_current_to(topo.lane_cores[t]);
                    float* yo = y_out.data() + (size_t)t * 8 * H;
                    ready.fetch_add(1, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {}
                    for (;;) {
                        const int g = next_g.fetch_add(1, std::memory_order_relaxed);
                        if (g >= ngrp) break;
                        qfn_cpu_eval_group_test(cold_buf + (size_t)(g % kColdGroups) * gbytes,
                                                x_bf16.data(), m, rows_seq, wts_seq, m, yo, mode);
                    }
                });
            }
            while (ready.load(std::memory_order_acquire) < nthr - 1) {}
            const auto t0 = std::chrono::steady_clock::now();
            go.store(1, std::memory_order_release);
            for (;;) {
                const int g = next_g.fetch_add(1, std::memory_order_relaxed);
                if (g >= ngrp) break;
                qfn_cpu_eval_group_test(cold_buf + (size_t)(g % kColdGroups) * gbytes,
                                        x_bf16.data(), m, rows_seq, wts_seq, m, y_out.data(), mode);
            }
            for (auto& th : ths) th.join();
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (sec > 1e-6) best_gbs = std::max(best_gbs, ((double)ngrp * (double)gbytes) / (sec * 1e9));
        }
        return best_gbs;
    };

    // Warmup pass so CPU boost clocks and caches are steady
    (void)run_parallel(1, std::min(kColdGroups, 64), 1);

    const int ms[4] = {1, 2, 4, 8};
    for (int mi = 0; mi < 4; mi++) {
        const int m = ms[mi];
        const int ngrp = (m <= 2) ? kColdGroups : std::min(kColdGroups, 256);
        b.cpu_w8_m_gbs[mi] = run_parallel(m, ngrp, 3);
    }

    // L3 warm speedup: 8 repeated groups (~8 MB < L3) vs cold M=1 across all lane threads
    if (b.cpu_w8_m_gbs[0] > 1.0) {
        constexpr int kWarmGrp = 8;
        constexpr int kWarmTotal = 256;
        double best_warm = 0.0;
        for (int rep = 0; rep < 3; rep++) {
            std::atomic<int> ready{0}, go{0}, next_g{0};
            std::vector<std::thread> ths;
            for (int t = 1; t < nthr; t++) {
                ths.emplace_back([&, t]() {
                    if (t < (int)topo.lane_cores.size()) qfn_cpu_pin_current_to(topo.lane_cores[t]);
                    float* yo = y_out.data() + (size_t)t * 8 * H;
                    ready.fetch_add(1, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {}
                    for (;;) {
                        const int g = next_g.fetch_add(1, std::memory_order_relaxed);
                        if (g >= kWarmTotal) break;
                        qfn_cpu_eval_group_test(cold_buf + (size_t)(g % kWarmGrp) * gbytes,
                                                x_bf16.data(), 1, rows_seq, wts_seq, 1, yo, mode);
                    }
                });
            }
            while (ready.load(std::memory_order_acquire) < nthr - 1) {}
            const auto t0 = std::chrono::steady_clock::now();
            go.store(1, std::memory_order_release);
            for (;;) {
                const int g = next_g.fetch_add(1, std::memory_order_relaxed);
                if (g >= kWarmTotal) break;
                qfn_cpu_eval_group_test(cold_buf + (size_t)(g % kWarmGrp) * gbytes,
                                        x_bf16.data(), 1, rows_seq, wts_seq, 1, y_out.data(), mode);
            }
            for (auto& th : ths) th.join();
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (sec > 1e-6) best_warm = std::max(best_warm, ((double)kWarmTotal * (double)gbytes) / (sec * 1e9));
        }
        if (best_warm > 1.0) b.cpu_l3_warm_speedup = std::clamp(best_warm / b.cpu_w8_m_gbs[0], 0.5, 6.0);
    }

    munmap(cold_buf, tot_bytes);
}

// Micro-benchmark 2: GPU Indexer (64K blocks), W8A16 decode GEMV & lm_head, Idle + DDR4-contended Decode AR, Prefill CE vs Host
static void bench_qfn_w8_gpu_kernels(QfnWisdomBench& b, const std::vector<int>& devs, bool p2p_active,
                                     int cpu_physical, double l3_mib) {
    if (devs.empty()) return;
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    const int d0 = devs[0];
    const int ng = (int)devs.size();
    if (cudaSetDevice(d0) != cudaSuccess) { (void)cudaGetLastError(); return; }

    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
        (void)cudaGetLastError();
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        if (st) cudaStreamDestroy(st);
        (void)cudaSetDevice(prev_dev);
        return;
    }

    auto time_us_st = [&](const char* tag, auto fn, int warmup, int reps) -> double {
        for (int i = 0; i < warmup; i++) fn();
        cudaStreamSynchronize(st);
        if (cudaGetLastError() != cudaSuccess) { (void)tag; return 0.0; }
        cudaEventRecord(e0, st);
        for (int i = 0; i < reps; i++) fn();
        cudaEventRecord(e1, st);
        cudaStreamSynchronize(st);
        if (cudaGetLastError() != cudaSuccess) return 0.0;
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess || ms <= 0.f) return 0.0;
        return (double)ms * 1000.0 / (double)reps;
    };

    // (a) Indexer scoring: BF16 k_idx_score_tcb<1> vs INT8 k_idx_score_i8_tcb<1> on 65,536 blocks (262K ctx equivalent, m=4)
    {
        constexpr int kBlks = 65536;
        constexpr int kM = 4;
        bf16* d_ikb_bf = nullptr;
        IkbInt8* d_ikb_i8 = nullptr;
        float* d_iq = nullptr;
        float* d_sc = nullptr;
        int* d_pos = nullptr;
        bool ok = cudaMalloc(&d_ikb_bf, (size_t)kBlks * IDX_HD * sizeof(bf16)) == cudaSuccess &&
                  cudaMalloc(&d_ikb_i8, (size_t)kBlks * sizeof(IkbInt8)) == cudaSuccess &&
                  cudaMalloc(&d_iq, (size_t)kM * IDX_NH * IDX_HD * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_sc, (size_t)kM * kBlks * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_pos, sizeof(int)) == cudaSuccess;
        if (ok) {
            cudaMemsetAsync(d_ikb_bf, 0, (size_t)kBlks * IDX_HD * sizeof(bf16), st);
            cudaMemsetAsync(d_ikb_i8, 0, (size_t)kBlks * sizeof(IkbInt8), st);
            cudaMemsetAsync(d_iq, 0, (size_t)kM * IDX_NH * IDX_HD * sizeof(float), st);
            int hpos = kBlks * IDX_R - 1;
            cudaMemcpyAsync(d_pos, &hpos, sizeof(int), cudaMemcpyHostToDevice, st);
            Plan p{};
            p.rank = 0; p.ngpu = 1; p.period = 512; p.own0 = 0; p.own = 512;
            cudaDeviceProp prop{};
            cudaGetDeviceProperties(&prop, d0);
            int sm_cnt = std::max(1, prop.multiProcessorCount);
            const int smem_bf = (int)k_idx_tcb_smem(1);
            const int smem_i8 = (int)k_idx_i8_tcb_smem(1);
            (void)cudaFuncSetAttribute(k_idx_score_tcb<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bf);
            (void)cudaFuncSetAttribute(k_idx_score_i8_tcb<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_i8);
            (void)cudaGetLastError();

            b.gpu_idx_bf16_us = time_us_st("idx_bf16_64k", [&]() {
                k_idx_score_tcb<1><<<sm_cnt, IT_DNW * 32, smem_bf, st>>>(d_ikb_bf, d_iq, d_pos, p, kBlks, kM, d_sc);
            }, 2, 16);
            b.gpu_idx_i8_us = time_us_st("idx_i8_64k", [&]() {
                k_idx_score_i8_tcb<1><<<sm_cnt, IT_DNW * 32, smem_i8, st>>>(d_ikb_i8, d_iq, d_pos, p, kBlks, kM, d_sc);
            }, 2, 16);
        }
        if (d_ikb_bf) cudaFree(d_ikb_bf);
        if (d_ikb_i8) cudaFree(d_ikb_i8);
        if (d_iq) cudaFree(d_iq);
        if (d_sc) cudaFree(d_sc);
        if (d_pos) cudaFree(d_pos);
        (void)cudaGetLastError();
    }

    // (b) GPU W8A16 Decode GEMV (dense H x H @ M=1,2,4,8) & Vocab-Parallel lm_head (VOCAB/ng x H @ R=1,4,6)
    {
        const int v_slice = ((VOCAB / std::max(1, ng)) + 31) / 32 * 32;
        const int max_n = std::max(H, v_slice);
        uint4* dq = nullptr;
        bf16* ds = nullptr;
        bf16* d_x = nullptr;
        float* d_y = nullptr;
        bool ok = cudaMalloc(&dq, (size_t)max_n * (H / 16) * sizeof(uint4)) == cudaSuccess &&
                  cudaMalloc(&ds, (size_t)max_n * (H / 128) * sizeof(bf16)) == cudaSuccess &&
                  cudaMalloc(&d_x, (size_t)8 * H * sizeof(bf16)) == cudaSuccess &&
                  cudaMalloc(&d_y, (size_t)8 * max_n * sizeof(float)) == cudaSuccess;
        if (ok) {
            cudaMemsetAsync(dq, 0x11, (size_t)max_n * (H / 16) * sizeof(uint4), st);
            cudaMemsetAsync(ds, 0x3b, (size_t)max_n * (H / 128) * sizeof(bf16), st);
            cudaMemsetAsync(d_x, 0x3c, (size_t)8 * H * sizeof(bf16), st);
            W8 w{};
            w.q = dq; w.s = ds; w.n = H; w.k = H;
            const int ms[4] = {1, 2, 4, 8};
            for (int mi = 0; mi < 4; mi++) {
                const int m = ms[mi];
                b.gpu_moe_w8_dec_us[mi] = time_us_st("gemv_w8_dec", [&]() {
                    gemv_w8(w, d_x, H, d_y, H, m, st);
                }, 3, 16);
            }
            w.n = v_slice;
            const int rs[3] = {1, 4, 6};
            for (int ri = 0; ri < 3; ri++) {
                const int r = rs[ri];
                b.gpu_head_us[ri] = time_us_st("lm_head_w8", [&]() {
                    gemv_w8(w, d_x, H, d_y, v_slice, r, st);
                }, 2, 12);
            }
            if (b.gpu_head_us[1] > 1.0) {
                b.est_draft_plus_head_ms = std::clamp((b.gpu_head_us[1] / 1000.0) + 1.4, 0.8, 12.0);
            }
        }
        if (dq) cudaFree(dq);
        if (ds) cudaFree(ds);
        if (d_x) cudaFree(d_x);
        if (d_y) cudaFree(d_y);
        (void)cudaGetLastError();
    }

    // (c) 1-block BF16x8 Host vs P2P decode AllReduce (ngpu in [2, 4], m=4, H=2560): BOTH Idle AND Live DDR4-Contended!
    if (ng >= 2 && ng <= kFastArMaxRanks) {
        constexpr int kM = 4;
        constexpr int kReps = 32;
        std::vector<cudaStream_t> sts(ng, nullptr);
        std::vector<cudaEvent_t> ev0(ng, nullptr), ev1(ng, nullptr);
        std::vector<float*> dy(ng, nullptr), dp(ng, nullptr);
        std::vector<uint32_t*> dseq(ng, nullptr);
        HostFastAr* har = nullptr;
        std::vector<HostFastAr*> har_d(ng, nullptr);
        bool ok = (cudaHostAlloc((void**)&har, sizeof(HostFastAr), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        if (ok) std::memset(har, 0, sizeof(HostFastAr));
        for (int r = 0; r < ng && ok; r++) {
            cudaSetDevice(devs[r]);
            void* hp = nullptr;
            ok = cudaStreamCreateWithFlags(&sts[r], cudaStreamNonBlocking) == cudaSuccess &&
                 cudaEventCreate(&ev0[r]) == cudaSuccess && cudaEventCreate(&ev1[r]) == cudaSuccess &&
                 cudaMalloc(&dy[r], (size_t)kM * H * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&dp[r], (size_t)kM * H * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&dseq[r], sizeof(uint32_t)) == cudaSuccess &&
                 cudaHostGetDevicePointer(&hp, har, 0) == cudaSuccess;
            if (ok) {
                har_d[r] = static_cast<HostFastAr*>(hp);
                cudaMemsetAsync(dy[r], 0, (size_t)kM * H * sizeof(float), sts[r]);
                cudaMemsetAsync(dp[r], 0, (size_t)kM * H * sizeof(float), sts[r]);
                cudaMemsetAsync(dseq[r], 0, sizeof(uint32_t), sts[r]);
            }
        }
        P2pFastArPeers peers{};
        bool pok = false;
        if (ok && p2p_active) {
            pok = true;
            for (int r = 0; r < ng && pok; r++) {
                cudaSetDevice(devs[r]);
                pok = cudaMalloc(&peers.peer[r], sizeof(P2pFastAr)) == cudaSuccess;
                if (pok) cudaMemsetAsync(peers.peer[r], 0, sizeof(P2pFastAr), sts[r]);
            }
        }

        auto time_ar_pair = [&](double& out_host_us, double& out_p2p_us) {
            if (!ok) return;
            for (int r = 0; r < ng; r++) {
                cudaSetDevice(devs[r]);
                cudaMemsetAsync(dseq[r], 0, sizeof(uint32_t), sts[r]);
                cudaStreamSynchronize(sts[r]);
            }
            std::memset(har->flags, 0, sizeof(har->flags));
            auto run_host_once = [&]() {
                for (int r = 0; r < ng; r++) {
                    cudaSetDevice(devs[r]);
                    if (ng == 4) k_ar_host_fast<4><<<1, 512, 0, sts[r]>>>(dy[r], dp[r], har_d[r], dseq[r], kM, r);
                    else if (ng == 2) k_ar_host_fast<2><<<1, 512, 0, sts[r]>>>(dy[r], dp[r], har_d[r], dseq[r], kM, r);
                    else k_ar_host_fast<3><<<1, 512, 0, sts[r]>>>(dy[r], dp[r], har_d[r], dseq[r], kM, r);
                }
            };
            run_host_once();
            for (int r = 0; r < ng; r++) { cudaSetDevice(devs[r]); cudaStreamSynchronize(sts[r]); }
            if (cudaGetLastError() == cudaSuccess) {
                for (int r = 0; r < ng; r++) { cudaSetDevice(devs[r]); cudaEventRecord(ev0[r], sts[r]); }
                for (int it = 0; it < kReps; it++) run_host_once();
                float max_ms = 0.f;
                for (int r = 0; r < ng; r++) {
                    cudaSetDevice(devs[r]);
                    cudaEventRecord(ev1[r], sts[r]);
                    cudaStreamSynchronize(sts[r]);
                    float ms = 0.f;
                    if (cudaEventElapsedTime(&ms, ev0[r], ev1[r]) == cudaSuccess) max_ms = std::max(max_ms, ms);
                }
                if (cudaGetLastError() == cudaSuccess && max_ms > 0.f)
                    out_host_us = (double)max_ms * 1000.0 / (double)kReps;
            }
            (void)cudaGetLastError();

            if (pok) {
                for (int r = 0; r < ng; r++) {
                    cudaSetDevice(devs[r]);
                    cudaMemsetAsync(peers.peer[r], 0, sizeof(P2pFastAr), sts[r]);
                    cudaMemsetAsync(dseq[r], 0, sizeof(uint32_t), sts[r]);
                    cudaStreamSynchronize(sts[r]);
                }
                auto run_p2p_once = [&]() {
                    for (int r = 0; r < ng; r++) {
                        cudaSetDevice(devs[r]);
                        if (ng == 4) k_ar_p2p_fast<4><<<1, 512, 0, sts[r]>>>(dy[r], dp[r], peers, dseq[r], kM, r);
                        else if (ng == 2) k_ar_p2p_fast<2><<<1, 512, 0, sts[r]>>>(dy[r], dp[r], peers, dseq[r], kM, r);
                        else k_ar_p2p_fast<3><<<1, 512, 0, sts[r]>>>(dy[r], dp[r], peers, dseq[r], kM, r);
                    }
                };
                run_p2p_once();
                for (int r = 0; r < ng; r++) { cudaSetDevice(devs[r]); cudaStreamSynchronize(sts[r]); }
                if (cudaGetLastError() == cudaSuccess) {
                    for (int r = 0; r < ng; r++) { cudaSetDevice(devs[r]); cudaEventRecord(ev0[r], sts[r]); }
                    for (int it = 0; it < kReps; it++) run_p2p_once();
                    float max_ms = 0.f;
                    for (int r = 0; r < ng; r++) {
                        cudaSetDevice(devs[r]);
                        cudaEventRecord(ev1[r], sts[r]);
                        cudaStreamSynchronize(sts[r]);
                        float ms = 0.f;
                        if (cudaEventElapsedTime(&ms, ev0[r], ev1[r]) == cudaSuccess) max_ms = std::max(max_ms, ms);
                    }
                    if (cudaGetLastError() == cudaSuccess && max_ms > 0.f)
                        out_p2p_us = (double)max_ms * 1000.0 / (double)kReps;
                }
                (void)cudaGetLastError();
            }
        };

        // 1. Measure idle AR pair
        time_ar_pair(b.gpu_ar_host_idle_us, b.gpu_ar_p2p_idle_us);

        // 2. Measure DDR4-contended AR pair under live multi-thread >= 2x L3 DDR streaming load!
        {
            const int n_load = std::clamp(cpu_physical / 2, 4, 16);
            const size_t load_mb = std::max<size_t>(128, (size_t)std::ceil(std::max(32.0, l3_mib) * 2.2));
            const size_t load_bytes = load_mb * 1048576ULL;
            uint8_t* lbuf = (uint8_t*)mmap(nullptr, load_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (lbuf != MAP_FAILED) {
                (void)madvise(lbuf, load_bytes, MADV_HUGEPAGE);
                std::atomic<bool> stop_load{false};
                std::atomic<int> started{0};
                std::atomic<uint64_t> sink{0};
                std::vector<std::thread> lths;
                lths.reserve(n_load);
                for (int t = 0; t < n_load; t++) {
                    lths.emplace_back([&, t]() {
                        const size_t off0 = (size_t)t * load_bytes / n_load;
                        const size_t off1 = (size_t)(t + 1) * load_bytes / n_load;
                        if (off1 > off0) std::memset(lbuf + off0, (int)(t + 1), off1 - off0);
                        started.fetch_add(1, std::memory_order_release);
                        uint64_t acc = 0;
                        while (!stop_load.load(std::memory_order_relaxed)) {
                            for (size_t p = off0; p + 64 <= off1 && !stop_load.load(std::memory_order_relaxed); p += 64) {
                                acc += *(const volatile uint64_t*)(lbuf + p);
                            }
                        }
                        sink.fetch_add(acc, std::memory_order_relaxed);
                    });
                }
                while (started.load(std::memory_order_acquire) < n_load) {}
                time_ar_pair(b.gpu_ar_host_fast_us, b.gpu_ar_p2p_fast_us);
                stop_load.store(true, std::memory_order_release);
                for (auto& th : lths) th.join();
                munmap(lbuf, load_bytes);
            } else {
                b.gpu_ar_host_fast_us = b.gpu_ar_host_idle_us;
                b.gpu_ar_p2p_fast_us = b.gpu_ar_p2p_idle_us;
            }
        }

        // (d) Prefill Peer-Copy-Engine (CE) vs Host-Staged 16 MB bandwidth (1024-row ARU equivalent)
        {
            constexpr size_t kPfBytes = 16ULL * 1048576ULL;
            void *d_src = nullptr, *d_dst = nullptr, *h_stg = nullptr;
            cudaSetDevice(devs[0]);
            bool ok0 = cudaMalloc(&d_src, kPfBytes) == cudaSuccess &&
                       cudaHostAlloc(&h_stg, kPfBytes, cudaHostAllocDefault) == cudaSuccess;
            cudaSetDevice(devs[1]);
            bool ok1 = cudaMalloc(&d_dst, kPfBytes) == cudaSuccess;
            if (ok0 && ok1) {
                cudaSetDevice(devs[0]);
                // Host-staged D2H + H2D
                cudaMemcpyAsync(h_stg, d_src, kPfBytes, cudaMemcpyDeviceToHost, sts[0]);
                cudaMemcpyAsync(d_dst, h_stg, kPfBytes, cudaMemcpyHostToDevice, sts[0]);
                cudaStreamSynchronize(sts[0]);
                if (cudaGetLastError() == cudaSuccess) {
                    cudaEventRecord(ev0[0], sts[0]);
                    for (int it = 0; it < 4; it++) {
                        cudaMemcpyAsync(h_stg, d_src, kPfBytes, cudaMemcpyDeviceToHost, sts[0]);
                        cudaMemcpyAsync(d_dst, h_stg, kPfBytes, cudaMemcpyHostToDevice, sts[0]);
                    }
                    cudaEventRecord(ev1[0], sts[0]);
                    cudaStreamSynchronize(sts[0]);
                    float ms = 0.f;
                    if (cudaEventElapsedTime(&ms, ev0[0], ev1[0]) == cudaSuccess && ms > 0.f)
                        b.gpu_pf_host_gbs = (4.0 * (double)kPfBytes / 1e9) / ((double)ms / 1000.0);
                }
                if (p2p_active) {
                    cudaMemcpyPeerAsync(d_dst, devs[1], d_src, devs[0], kPfBytes, sts[0]);
                    cudaStreamSynchronize(sts[0]);
                    if (cudaGetLastError() == cudaSuccess) {
                        cudaEventRecord(ev0[0], sts[0]);
                        for (int it = 0; it < 4; it++)
                            cudaMemcpyPeerAsync(d_dst, devs[1], d_src, devs[0], kPfBytes, sts[0]);
                        cudaEventRecord(ev1[0], sts[0]);
                        cudaStreamSynchronize(sts[0]);
                        float ms = 0.f;
                        if (cudaEventElapsedTime(&ms, ev0[0], ev1[0]) == cudaSuccess && ms > 0.f)
                            b.gpu_pf_ce_gbs = (4.0 * (double)kPfBytes / 1e9) / ((double)ms / 1000.0);
                    }
                }
            }
            if (d_src) { cudaSetDevice(devs[0]); cudaFree(d_src); }
            if (d_dst) { cudaSetDevice(devs[1]); cudaFree(d_dst); }
            if (h_stg) cudaFreeHost(h_stg);
            (void)cudaGetLastError();
        }

        for (int r = 0; r < ng; r++) {
            cudaSetDevice(devs[r]);
            if (peers.peer[r]) cudaFree(peers.peer[r]);
            if (ev0[r]) cudaEventDestroy(ev0[r]);
            if (ev1[r]) cudaEventDestroy(ev1[r]);
            if (sts[r]) cudaStreamDestroy(sts[r]);
            if (dy[r]) cudaFree(dy[r]);
            if (dp[r]) cudaFree(dp[r]);
            if (dseq[r]) cudaFree(dseq[r]);
        }
        if (har) cudaFreeHost(har);
        (void)cudaGetLastError();
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(st);
    (void)cudaSetDevice(prev_dev);
}

// Unified L1 + L2 startup entry point (callable from both capi_load.inc and main.cpp)
void run_perf_tuner_init(const std::vector<int>& devs, const std::string& model_dir,
                         WeightFormat fmt, int max_ctx, bool p2p_active, bool kv_ram,
                         bool ngram_pin, bool ik_int8,
                         std::vector<double>* out_pcie_bw_conc,
                         const QfnPerfTunerCli* cli,
                         std::function<void()> before_cold_bench) {
    const bool pt_enabled = (cli && cli->perf_tuner >= 0) ? (cli->perf_tuner != 0) : (env_int("QE_PERF_TUNER", 1) != 0);
    if (!pt_enabled) {
        fprintf(stderr, "[perf-tuner] Disabled (--no-perf-tuner / QE_PERF_TUNER=0); using static defaults + CLI/env.\n");
        active_qfn_wisdom().active = false;
        return;
    }
    const bool recal_all = (cli && cli->recalibrate) || env_int("QE_RECALIBRATE", 0) != 0;
    const bool recal_hw  = recal_all || (cli && cli->recalibrate_hw) || env_int("QE_RECALIBRATE_HW", 0) != 0;
    const bool recal_mod = recal_all || (cli && cli->recalibrate_model) || env_int("QE_RECALIBRATE_MODEL", 0) != 0;
    const std::string cdir = (cli && !cli->cache_dir.empty()) ? cli->cache_dir : qe_pt::default_perf_cache_dir();

    bool quiesced = false;
    auto quiesce_once = [&]() {
        if (!quiesced && before_cold_bench) {
            fprintf(stderr, "[perf-tuner] Waiting for background startup I/O to finish before cold calibration...\n");
            before_cold_bench();
            quiesced = true;
        }
    };
    {
        std::string tmp_hw;
        if (recal_hw || !qe_pt::read_file_str(cdir + "/hw_profile_latest.json", tmp_hw)) quiesce_once();
    }

    // 1. Level 1: Shared Hardware Profiler (uses writable fallback if model_dir is mounted read-only; respects QE_P2P=0!)
    qe_pt::HwProfileOptions hopt;
    hopt.cache_dir = cdir;
    hopt.storage_probe_dir = (!model_dir.empty() && access(model_dir.c_str(), W_OK) == 0) ? model_dir : cdir;
    hopt.gpu_ids = devs;
    hopt.disable_p2p = !p2p_active;
    hopt.force_recalibrate = recal_hw;
    const qe_pt::HwProfile hw = qe_pt::load_or_probe_hw_profile_cuda(hopt);

    if (out_pcie_bw_conc) {
        if (hw.interconnect.pcie_h2d_simul_loaded_gbs.size() == devs.size()) {
            *out_pcie_bw_conc = hw.interconnect.pcie_h2d_simul_loaded_gbs;
        } else if (hw.interconnect.pcie_h2d_simul_idle_gbs.size() == devs.size()) {
            *out_pcie_bw_conc = hw.interconnect.pcie_h2d_simul_idle_gbs;
        }
    }

    // 2. Level 2: Per-Model Wisdom (qfn_w8)
    QfnWisdomKey key;
    key.hw_fp_sha256 = hw.fp_sha256;
    key.model_fp = qfn_w8_model_fingerprint(model_dir, fmt);
    key.engine_build_id = qe_internal_build_id();
    key.ngpu = (int)devs.size();
    key.p2p_active = p2p_active;
    key.max_ctx = max_ctx;
    key.kv_ram = kv_ram;
    key.kv_fmt = kv4_mode() ? "kv4" : (kv_int8_for(fmt) ? "int8" : "fp8");
    key.ngram_pin = ngram_pin;
    key.ik_int8 = ik_int8;
    const std::string ksha = key.sha256();
    const std::string exact = cdir + "/qfn_w8_wisdom_" + ksha.substr(0, 16) + ".json";
    const std::string latest = cdir + "/qfn_w8_wisdom_latest.json";

    if (!recal_mod) {
        std::string raw;
        QfnModelWisdom cached;
        if (qe_pt::read_file_str(exact, raw) && parse_qfn_w8_wisdom(raw, cached) && cached.key_sha256 == ksha) {
            cached.loaded_from_cache = true;
            cached.source_path = exact;
            active_qfn_wisdom().active = true;
            active_qfn_wisdom().p = cached.plan;
            active_qfn_wisdom().full = cached;
            print_qfn_w8_wisdom_summary(cached);
            return;
        }
        if (qe_pt::read_file_str(latest, raw) && parse_qfn_w8_wisdom(raw, cached)) {
            const auto diffs = diff_qfn_wisdom_keys(cached.key, key);
            fprintf(stderr, "[perf-tuner] L2 Model Wisdom (qfn_w8) invalidated — detected changes:\n");
            if (diffs.empty())
                fprintf(stderr, "  * key hash mismatch (%s -> %s)\n", cached.key_sha256.substr(0, 12).c_str(), ksha.substr(0, 12).c_str());
            for (const auto& d : diffs) fprintf(stderr, "  * %s\n", d.c_str());
            fprintf(stderr, "[perf-tuner] Re-running Level 2 qfn_w8 Model Wisdom calibration...\n");
        } else {
            fprintf(stderr, "[perf-tuner] No cached L2 qfn_w8 Model Wisdom — running first-time calibration...\n");
        }
    } else {
        fprintf(stderr, "[perf-tuner] Re-running Level 2 qfn_w8 Model Wisdom (requested via --recalibrate / --recalibrate-model)...\n");
    }

    bool busy_other = false;
    const auto& nvml = qe_pt::PtNvml::get();
    for (const auto& g : hw.fp.gpus) {
        if (nvml.other_compute_proc_running(g.pci_bus_id.c_str())) busy_other = true;
    }
    if (busy_other) {
        fprintf(stderr, "[perf-tuner] WARNING: another GPU compute process is active; L2 qfn_w8 Wisdom will NOT overwrite persistent cache.\n");
    }

    quiesce_once();
    const auto t0 = std::chrono::steady_clock::now();
    QfnModelWisdom w;
    w.created_utc = qe_pt::utc_now_iso8601();
    w.key = key;
    w.key_sha256 = ksha;
    w.bench.pcie_h2d_conc_gbs = hw.interconnect.pcie_h2d_simul_loaded_gbs;
    bench_qfn_w8_cpu_lane(w.bench, (int)devs.size(), hw.cpu.l3_effective_mib);
    bench_qfn_w8_gpu_kernels(w.bench, devs, p2p_active,
                             hw.fp.cpu_physical > 0 ? hw.fp.cpu_physical : 16,
                             hw.cpu.l3_effective_mib);

    const QfnCpuTopology topo = qfn_cpu_discover_topology((int)devs.size(), 0, -1);
    const bool tp_shared = topo.tp_lane_shared;
    w.plan = derive_qfn_w8_wisdom_plan(hw, key, w.bench, tp_shared);
    w.tune_duration_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    w.loaded_from_cache = false;
    w.valid = true;
    w.source_path = exact;

    if (!busy_other) {
        const std::string js = serialize_qfn_w8_wisdom(w);
        (void)qe_pt::atomic_write_file(exact, js);
        (void)qe_pt::atomic_write_file(latest, js);
    }
    active_qfn_wisdom().active = true;
    active_qfn_wisdom().p = w.plan;
    active_qfn_wisdom().full = w;
    print_qfn_w8_wisdom_summary(w);
}
