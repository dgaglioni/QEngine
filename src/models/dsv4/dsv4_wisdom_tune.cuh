#pragma once
// QEngine Performance Tuner — Level 2 Live CUDA + CPU Micro-Benchmark Tuner for DeepSeek-V4.1-Flash-1214
// Included inside engine.cu (already inside namespace dsv4) right before load.cuh.
//
// Runs on first boot (or when L1 Hardware Profile / model / build / NC / P2P / max_ctx changes, or on
// --recalibrate / --recalibrate-model). Every scratch buffer is freed before load_cards() -> 0 B permanent VRAM tax!
// Respects active GPU power limits and clock caps; refuses to save cache if another GPU compute process is active.

// Helper: OLS linear fit y = a + b*x over paired samples
static void fit_linear_ab(const std::vector<double>& xs, const std::vector<double>& ys, double& a, double& b) {
    const size_t n = std::min(xs.size(), ys.size());
    if (n < 2) { a = 0.0; b = 0.0; return; }
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (size_t i = 0; i < n; i++) {
        sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i];
    }
    const double det = (double)n * sxx - sx * sx;
    if (std::fabs(det) < 1e-12) { a = sy / (double)n; b = 0.0; return; }
    b = ((double)n * sxy - sx * sy) / det;
    a = (sy - b * sx) / (double)n;
}

// Measure CPU MXFP4 multi-row kernel throughput (M = 1, 2, 4, 6) + L3-warm vs cold-DDR ratio using real CpuLane!
static void l2_bench_cpu_mxfp4(const qe_pt::HwProfile& hw, const CpuCoreMap& cmap, WisdomBench& b) {
    if (cmap.lane_cpus.size() < 2) return;
    // CpuLane has fixed internal limits: R <= MAXR (6) and nj <= MAXR * TOPK (36).
    // Sweep 3 sequential batches of 6 distinct experts (18 * 18.80 MB = 338.4 MB >> L3) so every batch has nj <= 36!
    constexpr int NBATCH = 3;
    constexpr int E_PER_B = 6;
    constexpr int NEXP = NBATCH * E_PER_B; // 18 experts = 338.4 MB
    const size_t xb = expert_bytes(XF_FP4);
    const size_t tot_b = (size_t)NEXP * xb;
    void* raw = mmap(nullptr, tot_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return;
    (void)madvise(raw, tot_b, MADV_HUGEPAGE);
    memset(raw, 0x77, tot_b); // benign MXFP4 nibbles + exponent=119

    CpuLane lane;
    lane.start_mapped(cmap, hw.cpu.l3_effective_mib);
    std::vector<float> xq((size_t)MAXR * D, 0.05f);
    std::vector<float> y((size_t)MAXR * D, 0.0f);

    // Warm up all pinned CpuLane workers so first timed M=1 rep has zero thread-wakeup / cold-page stall
    {
        std::vector<CpuJob> warm_j;
        warm_j.reserve(E_PER_B);
        for (int e = 0; e < E_PER_B; e++) {
            CpuJob j{}; j.base = (const uint8_t*)raw + (size_t)e * xb; j.fmt = XF_FP4; j.row = 0; j.w = 0.25f;
            warm_j.push_back(j);
        }
        for (int w = 0; w < 4; w++) lane.run(1, xq.data(), (int)warm_j.size(), warm_j.data(), y.data());
    }

    const int ms[4] = {1, 2, 4, MAXR}; // {1, 2, 4, 6}
    for (int mi = 0; mi < 4; mi++) {
        const int M = ms[mi];
        std::vector<CpuJob> batches[NBATCH];
        for (int bi = 0; bi < NBATCH; bi++) {
            batches[bi].reserve((size_t)E_PER_B * M);
            for (int e = 0; e < E_PER_B; e++) {
                const uint8_t* base = (const uint8_t*)raw + (size_t)(bi * E_PER_B + e) * xb;
                for (int r = 0; r < M; r++) {
                    CpuJob j{};
                    j.base = base;
                    j.fmt = XF_FP4;
                    j.row = r;
                    j.w = 0.25f;
                    batches[bi].push_back(j);
                }
            }
        }
        // Warmup pass
        for (int bi = 0; bi < NBATCH; bi++)
            lane.run(M, xq.data(), (int)batches[bi].size(), batches[bi].data(), y.data());
        // Best of 4 reps (2 full cold sweeps = 677 MB/rep) -> immune to single VM vCPU preemption spikes!
        double best_gbs = 0.0;
        const int npass = (M == 1) ? 2 : 1;
        for (int rep = 0; rep < 4; rep++) {
            auto t0 = clk::now();
            for (int ps = 0; ps < npass; ps++) {
                for (int bi = 0; bi < NBATCH; bi++)
                    lane.run(M, xq.data(), (int)batches[bi].size(), batches[bi].data(), y.data());
            }
            double sec = ms_since(t0) / 1e3;
            if (sec > 1e-6) best_gbs = std::max(best_gbs, ((double)tot_b * (double)npass / 1e9) / sec);
        }
        b.cpu_mxfp4_m_gbs[mi] = best_gbs;
    }

    if (b.cpu_mxfp4_m_gbs[0] > 1.0) {
        CpuJob j1{};
        j1.base = (const uint8_t*)raw;
        j1.fmt = XF_FP4; j1.row = 0; j1.w = 1.0f;
        for (int i = 0; i < 6; i++) lane.run(1, xq.data(), 1, &j1, y.data());
        double best_warm = 0.0;
        constexpr int NWARM = 12;
        for (int rep = 0; rep < 3; rep++) {
            auto t0 = clk::now();
            for (int i = 0; i < NWARM; i++) lane.run(1, xq.data(), 1, &j1, y.data());
            double sec = ms_since(t0) / 1e3;
            if (sec > 1e-6) best_warm = std::max(best_warm, (((double)xb * NWARM) / 1e9) / sec);
        }
        if (best_warm > 1.0) b.cpu_l3_warm_speedup = std::clamp(best_warm / b.cpu_mxfp4_m_gbs[0], 0.5, 4.0);
    }

    lane.stop();
    munmap(raw, tot_b);
}

// Run all GPU Level 2 micro-benchmarks on card 0 (plus card 0 <-> card 1 for hsred on P2P rigs)
static void l2_bench_gpu_kernels(const qe_pt::HwProfile& hw, const std::vector<int>& devs, bool p2p_active, WisdomBench& b) {
    if (devs.empty()) return;
    const int dev0 = devs[0];
    const int NC = (int)devs.size();
    DevGuard dg(dev0);

    int sms = 82;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev0);

    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cublasHandle_t blas = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess ||
        cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
        if (blas) cublasDestroy(blas);
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        if (st) cudaStreamDestroy(st);
        cudaGetLastError();
        return;
    }
    cublasSetStream(blas, st);

    auto time_us = [&](const char* tag, auto fn, int warmup, int reps) -> double {
        for (int i = 0; i < warmup; i++) fn();
        cudaStreamSynchronize(st);
        cudaError_t we = cudaGetLastError();
        if (we != cudaSuccess) {
            fprintf(stderr, "[perf-tuner] L2 micro-bench '%s' CUDA error: %s\n", tag, cudaGetErrorString(we));
            return 0.0;
        }
        std::vector<double> us;
        for (int i = 0; i < reps; i++) {
            cudaEventRecord(e0, st);
            fn();
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            cudaError_t er = cudaGetLastError();
            if (er != cudaSuccess) {
                fprintf(stderr, "[perf-tuner] L2 micro-bench '%s' CUDA error: %s\n", tag, cudaGetErrorString(er));
                return 0.0;
            }
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms > 0.0001f) us.push_back((double)ms * 1000.0);
        }
        return qe_pt::median_val(us);
    };

    const size_t XB = expert_bytes(XF_FP4); // 18.80 MB
    const int V_sl = std::max(8192, std::min((((V + NC - 1) / NC + 31) / 32) * 32, 65536));

    uint8_t* d_exp = nullptr;      // 2 experts
    bf16* d_deq = nullptr;         // INTER * D bf16
    bf16* d_xbf = nullptr;         // 256 * D bf16
    float* d_xf = nullptr;         // 256 * D fp32
    float* d_y = nullptr;          // 256 * max(D, 2*INTER) fp32
    bf16* d_headW = nullptr;       // V_sl * D bf16
    float* d_logits = nullptr;     // MAXR * V_sl fp32
    int* d_rows = nullptr;         // 256 ints
    float* d_rwt = nullptr;        // 256 floats

    const size_t Y_COLS = (size_t)std::max(D, 2 * INTER);
    bool ok = (cudaMalloc(&d_exp, XB * 2) == cudaSuccess &&
               cudaMalloc(&d_deq, (size_t)INTER * D * 2) == cudaSuccess &&
               cudaMalloc(&d_xbf, (size_t)256 * D * 2) == cudaSuccess &&
               cudaMalloc(&d_xf, (size_t)256 * D * 4) == cudaSuccess &&
               cudaMalloc(&d_y, (size_t)256 * Y_COLS * 4) == cudaSuccess &&
               cudaMalloc(&d_headW, (size_t)V_sl * D * 2) == cudaSuccess &&
               cudaMalloc(&d_logits, (size_t)MAXR * V_sl * 4) == cudaSuccess &&
               cudaMalloc(&d_rows, 256 * sizeof(int)) == cudaSuccess &&
               cudaMalloc(&d_rwt, 256 * sizeof(float)) == cudaSuccess);
    if (!ok) {
        cudaGetLastError();
    } else {
        cudaMemsetAsync(d_exp, 0x77, XB * 2, st);
        cudaMemsetAsync(d_xbf, 0x3c, (size_t)256 * D * 2, st);
        cudaMemsetAsync(d_xf, 0, (size_t)256 * D * 4, st);
        cudaMemsetAsync(d_headW, 0x3c, (size_t)V_sl * D * 2, st);
        int hrows[256]; float hrwt[256];
        for (int i = 0; i < 256; i++) { hrows[i] = i; hrwt[i] = 0.5f; }
        cudaMemcpyAsync(d_rows, hrows, sizeof hrows, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_rwt, hrwt, sizeof hrwt, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);

        // ---- 1. k_deq_fp4_frag + cuBLAS BF16 Expert Cost Fit ----
        b.gpu_deq_fp4_us = time_us("deq_fp4", [&]() {
            k_deq_fp4_frag<<<(INTER / 16) * (D / 64), 256, 0, st>>>(d_exp, INTER, D, d_deq);
        }, 3, 10);

        const int cb_ms[] = {32, 64, 128, 256};
        std::vector<double> cb_x, cb_y;
        const float alpha = 1.f, beta = 0.f;
        for (int m : cb_ms) {
            double us = time_us("cublas_exp", [&]() {
                k_deq_fp4_frag<<<(INTER / 16) * (D / 64), 256, 0, st>>>(d_exp, INTER, D, d_deq);
                cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, INTER, m, D, &alpha, d_deq, CUDA_R_16BF, D,
                             d_xbf, CUDA_R_16BF, D, &beta, d_y, CUDA_R_32F, INTER, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                k_deq_fp4_frag<<<(INTER / 16) * (D / 64), 256, 0, st>>>(d_exp, INTER, D, d_deq);
                cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, INTER, m, D, &alpha, d_deq, CUDA_R_16BF, D,
                             d_xbf, CUDA_R_16BF, D, &beta, d_y, CUDA_R_32F, INTER, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                k_deq_fp4_frag<<<(D / 16) * (INTER / 64), 256, 0, st>>>(d_exp, D, INTER, d_deq);
                cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, m, INTER, &alpha, d_deq, CUDA_R_16BF, INTER,
                             d_xbf, CUDA_R_16BF, INTER, &beta, d_y, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }, 2, 7);
            cb_x.push_back((double)m);
            cb_y.push_back(us / 1000.0);
        }
        fit_linear_ab(cb_x, cb_y, b.gpu_cublas_a_ms, b.gpu_cublas_b_ms);

        // ---- 2. Fused k_fx_fp4 (FRAG & CANON) Cost Fit + Empirical Crossovers ----
        const int fx_ms[] = {8, 24, 48, 64, 80, 96, 112};
        std::vector<double> fx_x, fx_y;
        int xover_frag = 80, xover_canon = 48;
        bool found_frag = false, found_canon = false;
        constexpr size_t MX_MB = (size_t)INTER * (D / 2 + D / 32);
        const size_t nbytes_w1 = (size_t)INTER * (D / 2);
        const size_t sbytes_w1 = (size_t)INTER * (D / 32);
        const uint8_t* w1_q = d_exp;
        const uint8_t* w1_s = d_exp + nbytes_w1;
        const uint8_t* w3_q = d_exp + nbytes_w1 + sbytes_w1;
        const uint8_t* w3_s = w3_q + nbytes_w1;
        const uint8_t* w2_q = d_exp;
        const uint8_t* w2_s = d_exp + (size_t)D * (INTER / 2);
        for (int m : fx_ms) {
            const dim3 g13(INTER / 16, cdiv(m, 8));
            const dim3 g2(D / 16, cdiv(m, 8));
            double us_frag = time_us("fx_fp4_frag", [&]() {
                k_fx_fp4_w13<true><<<g13, 128, 0, st>>>(d_exp, nullptr, d_exp + MX_MB, nullptr, d_xbf, d_rows, d_rwt, m, d_y);
                k_fx_fp4_w2<true><<<g2, 128, 0, st>>>(d_exp + 2 * MX_MB, nullptr, d_xbf, m, d_y);
            }, 2, 7);
            double us_canon = time_us("fx_fp4_canon", [&]() {
                k_fx_fp4_w13<false><<<g13, 128, 0, st>>>(w1_q, w1_s, w3_q, w3_s, d_xbf, d_rows, d_rwt, m, d_y);
                k_fx_fp4_w2<false><<<g2, 128, 0, st>>>(w2_q, w2_s, d_xbf, m, d_y);
            }, 2, 7);
            double cb_est_us = (b.gpu_cublas_a_ms + b.gpu_cublas_b_ms * (double)m) * 1000.0;
            if (!found_frag && us_frag > cb_est_us) { xover_frag = std::max(16, m - 16); found_frag = true; }
            if (!found_canon && us_canon > cb_est_us) { xover_canon = std::max(16, m - 16); found_canon = true; }
            if (m <= 96) { fx_x.push_back((double)m); fx_y.push_back(us_frag / 1000.0); }
        }
        if (!found_frag) xover_frag = 112;
        if (!found_canon) xover_canon = 96;
        fit_linear_ab(fx_x, fx_y, b.gpu_fx_a_ms, b.gpu_fx_b_ms);
        b.gpu_fx_fp4_crossover_frag = xover_frag;
        b.gpu_fx_fp4_crossover_canon = std::min(xover_canon, xover_frag);

        // ---- 3. LM Head k_gemv_bf16s vs k_head_mma across R = 1..6 + Sharded Top-K ----
        auto bench_head_r = [&](int r) {
            double u_bf = 0.0, u_mm = 0.0;
            switch (r) {
                case 1:
                    u_bf = time_us("head_bf16_r1", [&]() { k_gemv_bf16s<1, 2><<<cdiv(V_sl, 16), 256, 0, st>>>(d_headW, V_sl, D, d_xf, D, d_logits, V_sl); }, 2, 8);
                    u_mm = time_us("head_mma_r1", [&]() { head_mma_launch<1>(d_headW, V_sl, d_xf, d_logits, V_sl, st); }, 2, 8);
                    break;
                case 2:
                    u_bf = time_us("head_bf16_r2", [&]() { k_gemv_bf16s<2, 4><<<cdiv(V_sl, 32), 256, 0, st>>>(d_headW, V_sl, D, d_xf, D, d_logits, V_sl); }, 2, 8);
                    u_mm = time_us("head_mma_r2", [&]() { head_mma_launch<2>(d_headW, V_sl, d_xf, d_logits, V_sl, st); }, 2, 8);
                    break;
                case 3:
                    u_bf = time_us("head_bf16_r3", [&]() { k_gemv_bf16s<3, 4><<<cdiv(V_sl, 32), 256, 0, st>>>(d_headW, V_sl, D, d_xf, D, d_logits, V_sl); }, 2, 8);
                    u_mm = time_us("head_mma_r3", [&]() { head_mma_launch<3>(d_headW, V_sl, d_xf, d_logits, V_sl, st); }, 2, 8);
                    break;
                case 4:
                    u_bf = time_us("head_bf16_r4", [&]() { k_gemv_bf16s<4, 4><<<cdiv(V_sl, 32), 256, 0, st>>>(d_headW, V_sl, D, d_xf, D, d_logits, V_sl); }, 2, 8);
                    u_mm = time_us("head_mma_r4", [&]() { head_mma_launch<4>(d_headW, V_sl, d_xf, d_logits, V_sl, st); }, 2, 8);
                    break;
                case 5:
                    u_bf = time_us("head_bf16_r5", [&]() { k_gemv_bf16s<5, 4><<<cdiv(V_sl, 32), 256, 0, st>>>(d_headW, V_sl, D, d_xf, D, d_logits, V_sl); }, 2, 8);
                    u_mm = time_us("head_mma_r5", [&]() { head_mma_launch<5>(d_headW, V_sl, d_xf, d_logits, V_sl, st); }, 2, 8);
                    break;
                case 6:
                    u_bf = time_us("head_bf16_r6", [&]() { k_gemv_bf16s<6, 2><<<cdiv(V_sl, 16), 256, 0, st>>>(d_headW, V_sl, D, d_xf, D, d_logits, V_sl); }, 2, 8);
                    u_mm = time_us("head_mma_r6", [&]() { head_mma_launch<6>(d_headW, V_sl, d_xf, d_logits, V_sl, st); }, 2, 8);
                    break;
            }
            b.gpu_head_bf16s_us[r - 1] = u_bf;
            b.gpu_head_mma_us[r - 1] = u_mm;
        };
        for (int r = 1; r <= 6; r++) bench_head_r(r);

        b.gpu_topk_fast_us = time_us("topk_shard", [&]() {
            samp_topk_shard(d_logits, V_sl, 4, 0, d_y, st);
        }, 2, 10);

        // ---- 4. FP8 Dense k_f8_mma2 vs k_gemv_f8t across key DSV4 shapes (R=4) ----
        {
            const int shapes[][2] = {{1792, 5120}, {6144 / NC, 1280}, {2048, 4096}, {5120 / NC, 2048}, {4608, 5120}, {5120, 2304}};
            double log_sum = 0.0;
            int cnt = 0;
            for (const auto& sh : shapes) {
                int N_s = sh[0], K_s = sh[1];
                if (N_s < 64 || (N_s & 31) || (K_s & 31)) continue;
                const uint8_t* W8 = (const uint8_t*)d_headW;
                const uint8_t* S8 = d_exp;
                double u_mma = time_us("f8_mma2", [&]() { f8_mma2_launch(4, W8, S8, N_s, K_s, d_xbf, K_s, d_y, N_s, 0, true, st); }, 2, 7);
                constexpr size_t F8T_SMEM = (size_t)4 * (64 * 32) * sizeof(bf16); // [R=4][TW=64*LPR=2048] bf16
                double u_f8t = time_us("gemv_f8t", [&]() { k_gemv_f8t<4><<<cdiv(N_s, 8), 256, F8T_SMEM, st>>>(W8, S8, N_s, K_s, d_xf, K_s, d_y, N_s, 0, 0); }, 2, 7);
                if (u_mma > 0.1 && u_f8t > 0.1) { log_sum += std::log(u_f8t / u_mma); cnt++; }
            }
            if (cnt > 0) b.gpu_f8_mma_speedup = std::exp(log_sum / (double)cnt);
        }

        // ---- 5. mHC Boundary k_hc_fused_r6 (SP=4 vs SP=2) vs k_hc_fused_r4 at R=6 ----
        {
            float* dh = d_xf;
            float* dout = d_y;
            float* dmix = d_logits;
            float* dssq = d_logits + 4096;
            float* dpre = d_logits + 8192;
            float* dpost = d_logits + 12288;
            float* dcomb = d_logits + 16384;
            unsigned* dbar = (unsigned*)(d_logits + 24576);
            int b4 = 0, b2 = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b4, k_hc_fused_r6<true, 4>, 256, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, k_hc_fused_r6<true, 2>, 256, 0);
            const int g4 = (NMIX + 1) * 4 + 4 * 6;
            const int g2 = (NMIX + 1) * 2 + 4 * 6;
            if (g4 <= sms * b4) {
                cudaMemsetAsync(dbar, 0, 256, st);
                b.gpu_hc_r6_sp4_us = time_us("hc_r6_sp4", [&]() {
                    k_hc_fused_r6<true, 4><<<g4, 256, 0, st>>>(dh, dout, dpost, dcomb, d_xf, d_xf, d_xf, dmix, dssq,
                                                                dpre, dpost, dcomb, d_xf, d_xf, d_y, dbar, 6, d_xbf);
                }, 2, 10);
            }
            if (g2 <= sms * b2) {
                cudaMemsetAsync(dbar, 0, 256, st);
                b.gpu_hc_r6_sp2_us = time_us("hc_r6_sp2", [&]() {
                    k_hc_fused_r6<true, 2><<<g2, 256, 0, st>>>(dh, dout, dpost, dcomb, d_xf, d_xf, d_xf, dmix, dssq,
                                                                dpre, dpost, dcomb, d_xf, d_xf, d_y, dbar, 6, d_xbf);
                }, 2, 10);
            }
            cudaMemsetAsync(dbar, 0, 256, st);
            b.gpu_hc_r4_us = time_us("hc_r4", [&]() {
                k_hc_fused_r4<true><<<hcfr4_grid(6), 256, 0, st>>>(dh, dout, dpost, dcomb, d_xf, d_xf, d_xf, dmix, dssq,
                                                                    dpre, dpost, dcomb, d_xf, d_xf, d_y, dbar, 6, d_xbf);
            }, 2, 10);
        }

        // ---- 6. Persistent MXFP4 MMA Multiplier & Shared-vs-Routed GPU Time Ratio ----
        {
            Mxfp4Plan* dplan = nullptr;
            int* dids = nullptr;
            int* dls = nullptr;
            if (cudaMalloc(&dplan, sizeof(Mxfp4Plan)) == cudaSuccess &&
                cudaMalloc(&dids, 64 * 4) == cudaSuccess && cudaMalloc(&dls, 384 * 4) == cudaSuccess) {
                // Use 6 distinct logical experts mapped across the 2 allocated physical slots (nu=6 -> 112.8 MB work!)
                // CRITICAL: k_mxfp4_plan MUST run before each launch to reset work-stealing counters P->ctr13 & P->ctr2!
                constexpr int NU_BENCH = 6;
                int hids[24]; int hls[384];
                for (int i = 0; i < 384; i++) hls[i] = -1;
                for (int e = 0; e < NU_BENCH; e++) hls[e] = (e & 1);
                for (int r = 0; r < 4; r++)
                    for (int k = 0; k < 6; k++) hids[r * 6 + k] = k;
                cudaMemcpyAsync(dids, hids, sizeof hids, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(dls, hls, sizeof hls, cudaMemcpyHostToDevice, st);
                const int mults[] = {4, 2, 3, 6}; // test baseline 4x first; switch only if another beats it by >3%
                double best_u = 1e18;
                int best_m = 4;
                for (int mm : mults) {
                    double u = time_us("mxfp4_persist", [&]() {
                        k_mxfp4_plan<<<1, 256, 0, st>>>(dids, dls, nullptr, 4, dplan, nullptr);
                        k_mxfp4_w13_mma<<<sms * mm, 128, 0, st>>>(dplan, d_xbf, d_exp, XB, 4, d_y);
                        k_mxfp4_w2_mma<<<sms * mm, 128, 0, st>>>(dplan, d_xbf, d_exp, XB, 4, d_y);
                    }, 2, 8);
                    if (u > 0.1 && (mm == 4 || u < best_u * 0.97)) { best_u = u; best_m = mm; }
                }
                b.gpu_mxfp4_persist_best_mult = best_m;
                double routed_u = best_u / (double)NU_BENCH;
                const uint8_t* W8 = (const uint8_t*)d_headW;
                const uint8_t* S8 = d_exp;
                double sh_u = time_us("shared_f8", [&]() {
                    f8_mma2_launch(4, W8, S8, 2 * INTER, D, d_xbf, D, d_y, 2 * INTER, 0, true, st);
                    f8_mma2_launch(4, W8, S8, D, INTER, d_xbf, INTER, d_y, D, 0, true, st);
                }, 2, 8);
                if (routed_u > 1.0 && sh_u > 1.0)
                    b.gpu_shared_vs_routed_ratio = std::clamp(sh_u / routed_u, 0.8, 3.5);
            }
            if (dplan) cudaFree(dplan);
            if (dids) cudaFree(dids);
            if (dls) cudaFree(dls);
        }

        // ---- 7. k_markov8 Grid Multiplier Sweep (6x baseline, switch to 4x/8x only if >3% faster) ----
        {
            int* dtok = nullptr;
            unsigned long long* dkey = nullptr;
            if (cudaMalloc(&dtok, 32) == cudaSuccess && cudaMalloc(&dkey, 64) == cudaSuccess) {
                cudaMemsetAsync(dtok, 0, 32, st);
                cudaMemsetAsync(dkey, 0, 64, st);
                const int mults[] = {6, 4, 8};
                double best_u = 1e18;
                int best_m = 6;
                for (int mm : mults) {
                    double u = time_us("markov8", [&]() {
                        k_markov8<<<sms * mm, 256, 0, st>>>((const int8_t*)d_headW, d_xf, d_xbf, 0, dtok, dkey, d_logits, d_y, V_sl);
                    }, 2, 8);
                    if (u > 0.1 && (mm == 6 || u < best_u * 0.97)) { best_u = u; best_m = mm; }
                }
                b.gpu_markov8_best_mult = best_m;
            }
            if (dtok) cudaFree(dtok);
            if (dkey) cudaFree(dkey);
        }

        // ---- 8. Estimate Draft + Head gap for CPU spin_us sizing ----
        double head6_ms = std::min(b.gpu_head_bf16s_us[5], b.gpu_head_mma_us[5]) / 1000.0;
        if (head6_ms <= 0.05) head6_ms = 0.7;
        double mean_hbm = (!hw.gpus.empty() && hw.gpus[0].hbm_copy_gbs > 10.0) ? hw.gpus[0].hbm_copy_gbs : 800.0;
        b.est_draft_plus_head_ms = 2.9 * (800.0 / std::max(150.0, mean_hbm)) + head6_ms + 0.7;
    }

    // ---- 9. P2P Prefill hsred SM-Posted Push vs Peer-Read k_add4 Sweep ----
    // CRITICAL: neither k_add4 nor k_push_fp32 has a grid-stride loop; launch exact cdiv(cnt, 256) blocks!
    if (p2p_active && NC >= 2 && ok) {
        const int dev1 = devs[1];
        constexpr size_t HS_B = (size_t)2048 * D * 4; // 41.9 MB representative prefill partial-sum slice
        void* d_peer = nullptr;
        {
            DevGuard dg1(dev1);
            if (cudaMalloc(&d_peer, HS_B) != cudaSuccess) { d_peer = nullptr; cudaGetLastError(); }
        }
        if (d_peer) {
            const size_t n4 = HS_B / 16;
            b.gpu_hsred_pull_us = time_us("hsred_pull", [&]() {
                k_add4<<<(unsigned)cdiv(n4, (size_t)256), 256, 0, st>>>((float4*)d_headW, (const float4*)d_peer, n4);
            }, 2, 6);
            const int nchs[] = {6, 4, 8, 12}; // baseline 6 chunks (optimal multi-card pipelining); switch only if >3% faster
            double best_u = 1e18;
            int best_nch = 6;
            for (int nch : nchs) {
                const size_t ch4 = (n4 + nch - 1) / nch;
                double u = time_us("hsred_push", [&]() {
                    for (int c = 0; c < nch; c++) {
                        size_t off = (size_t)c * ch4;
                        size_t cnt = std::min(ch4, n4 - off);
                        k_push_fp32<<<(unsigned)cdiv(cnt, (size_t)256), 256, 0, st>>>((uint4*)d_peer + off, (const uint4*)d_headW + off, cnt);
                    }
                }, 2, 6);
                if (u > 0.1 && (nch == 6 || u < best_u * 0.97)) { best_u = u; best_nch = nch; }
            }
            b.gpu_hsred_push_us = best_u;
            b.gpu_hsred_best_nch = best_nch;
            DevGuard dg1(dev1);
            cudaFree(d_peer);
        }
    }

    if (d_exp) cudaFree(d_exp);
    if (d_deq) cudaFree(d_deq);
    if (d_xbf) cudaFree(d_xbf);
    if (d_xf) cudaFree(d_xf);
    if (d_y) cudaFree(d_y);
    if (d_headW) cudaFree(d_headW);
    if (d_logits) cudaFree(d_logits);
    if (d_rows) cudaFree(d_rows);
    if (d_rwt) cudaFree(d_rwt);
    if (blas) cublasDestroy(blas);
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (st) cudaStreamDestroy(st);
    cudaGetLastError();
}

// ---- Unified Level 2 Entry Point ----
static ModelWisdom load_or_tune_dsv4_wisdom(Engine* E, const qe_pt::HwProfile& hw, const std::vector<int>& devs,
                                            bool p2p_active, const std::string& cache_dir,
                                            bool force_recalibrate, bool disable_cache) {
    const std::string cdir = cache_dir.empty() ? qe_pt::default_perf_cache_dir(E->o.cache_dir) : cache_dir;
    const std::string latest = cdir + "/dsv4_wisdom_latest.json";

    WisdomKey key;
    key.hw_fp_sha256 = hw.fp_sha256;
    key.model_fp = qe_pt::sha256_hex((E->o.ckpt.empty() ? E->o.gguf_model : E->o.ckpt) +
                                     "|native=" + std::to_string(E->ckpt_native ? 1 : 0) +
                                     "|NL=" + std::to_string(NL) + "|NE=" + std::to_string(NE)).substr(0, 16);
    key.engine_build_id = "dsv4-pt1-" + std::string(__DATE__);
    key.nc = (int)devs.size();
    key.p2p_active = p2p_active;
    key.max_ctx = E->o.maxctx;
    key.kv_packed = E_kvpk;
    key.engram_ram = (E->o.engram_ram != 0);
    key.ckpt_native = E->ckpt_native;
    key.zero_swap_possible = (hw.fp.ram_total_mib >= 295000);

    const std::string key_sha = key.sha256();
    const std::string exact = cdir + "/dsv4_wisdom_" + key_sha.substr(0, 16) + ".json";

    if (!disable_cache && !force_recalibrate) {
        std::string raw;
        ModelWisdom cached;
        if (qe_pt::read_file_str(exact, raw) && parse_dsv4_wisdom(raw, cached) && cached.key_sha256 == key_sha) {
            cached.loaded_from_cache = true;
            cached.source_path = exact;
            print_dsv4_wisdom_summary(cached);
            return cached;
        }
        if (qe_pt::read_file_str(latest, raw) && parse_dsv4_wisdom(raw, cached)) {
            auto diffs = diff_wisdom_keys(cached.key, key);
            fprintf(stderr, "[perf-tuner] L2 Model Wisdom (MW_DSV4.1_1214) invalidated — detected changes:\n");
            if (diffs.empty()) fprintf(stderr, "  * key hash mismatch (%s -> %s)\n",
                                       cached.key_sha256.substr(0, 12).c_str(), key_sha.substr(0, 12).c_str());
            for (const auto& d : diffs) fprintf(stderr, "  * %s\n", d.c_str());
            fprintf(stderr, "[perf-tuner] Re-running Level 2 Model Wisdom tuner (respecting active GPU caps; ~20-60 s)...\n");
        } else {
            fprintf(stderr, "[perf-tuner] No cached L2 Model Wisdom found — running first-time MW_DSV4.1_1214 calibration (~20-60 s)...\n");
        }
    } else if (force_recalibrate) {
        fprintf(stderr, "[perf-tuner] Re-running Level 2 Model Wisdom MW_DSV4.1_1214 (requested via --recalibrate / --recalibrate-model)...\n");
    }

    bool busy_other = false;
    const auto& nvml = qe_pt::PtNvml::get();
    for (const auto& g : hw.fp.gpus) {
        if (nvml.other_compute_proc_running(g.pci_bus_id.c_str())) busy_other = true;
    }

    auto t0 = clk::now();
    ModelWisdom w;
    w.key = key;
    w.key_sha256 = key_sha;
    w.created_utc = qe_pt::utc_now_iso8601();

    CpuCoreMap cmap = build_cpu_core_map(E->o.cpu_threads, 1);
    l2_bench_cpu_mxfp4(hw, cmap, w.bench);
    l2_bench_gpu_kernels(hw, devs, p2p_active, w.bench);

    w.plan = derive_dsv4_wisdom_plan(hw, key, w.bench, cmap.tp_lane_shared);
    w.tune_duration_s = ms_since(t0) / 1e3;
    w.loaded_from_cache = false;
    w.valid = true;
    w.source_path = exact;

    if (!disable_cache && !busy_other) {
        const std::string js = serialize_dsv4_wisdom(w);
        (void)qe_pt::atomic_write_file(exact, js);
        (void)qe_pt::atomic_write_file(latest, js);
    }
    print_dsv4_wisdom_summary(w);
    return w;
}

// Apply Model Wisdom to Engine options & active_wisdom() with STRICT precedence:
//   CLI flag / DSV4_* / QE_* env var  >  Model Wisdom (L2)  >  L1-derived  >  static default.
static void apply_dsv4_wisdom(Engine* E, const qe_pt::HwProfile& hw, const ModelWisdom& w) {
    if (!w.valid) return;
    active_wisdom().active = true;
    active_wisdom().p = w.plan;
    const WisdomPlan& p = w.plan;

    // 1. Copy L1 hardware physics directly into Engine state (cached boots skip redundant startup probes!)
    if (hw.cpu.dram_peak_gbs > 5.0) E->dram_bw_gb_s = hw.cpu.dram_peak_gbs;
    for (int k = 0; k < (int)hw.interconnect.pcie_h2d_simul_loaded_gbs.size() && k < MAXCARDS; k++) {
        if (hw.interconnect.pcie_h2d_simul_loaded_gbs[k] > 0.5)
            E->pcie_h2d_gbs[k] = hw.interconnect.pcie_h2d_simul_loaded_gbs[k];
    }

    // 2. Apply Options unless explicitly overridden by CLI or env var!
    if (!E->o.chunk_set && !getenv("DSV4_CHUNK"))             E->o.chunk = p.chunk;
    if (!E->o.small_prefill_set && !getenv("DSV4_SMALL_PF"))  E->o.small_prefill = p.small_prefill;
    if (!E->o.prefetch_set && !getenv("DSV4_PREFETCH"))       E->o.prefetch = p.prefetch;
    if (!E->o.pf_early_set && !getenv("DSV4_PF_EARLY"))       E->o.pf_early = p.pf_early;
    if (!E->o.cpu_threads_set && !getenv("DSV4_CPU_THREADS")) E->o.cpu_threads = p.cpu_threads;
    if (!E->o.dyn_margin_set && !getenv("DSV4_DYN_MARGIN"))   E->o.dyn_margin = p.dyn_margin;
    if (!getenv("DSV4_F8_MMA"))                               E_f8_mma = p.use_f8_mma;
    if (!getenv("DSV4_DUAL_EMA"))                             g_dual_ema = p.dual_ema;
    if (!getenv("DSV4_NOHCFR6"))                              hc_r6_sp_cap_ref() = p.hc_r6_sp;
    mxfp4_persist_mult_ref() = p.mxfp4_persist_mult;
    markov8_grid_mult_ref()  = p.markov8_grid_mult;
}
