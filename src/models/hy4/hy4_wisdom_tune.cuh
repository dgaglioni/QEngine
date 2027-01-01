#pragma once
// QEngine Performance Tuner — Level 2 Live CUDA + CPU Micro-Benchmark Tuner for Tencent Hy4 / Hy4.1-Flash W8A16
// Included inside engine.cu (already inside namespace hy4) right before load.cuh.
//
// Runs on first boot (or when L1 Hardware Profile / checkpoint / build / ngpu / P2P / max_ctx / KV / Engram changes,
// or on --recalibrate / --recalibrate-model). Every scratch buffer is freed before weight loading -> 0 B permanent
// VRAM tax! Strictly respects active GPU power limits and clock caps; refuses to overwrite cache if busy.

static void hy4_fit_linear_ab(const std::vector<double>& xs, const std::vector<double>& ys, double& a, double& b) {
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

// Measure real Hy4CpuLane INT16 vpmaddwd throughput across R = 1, 2, 4, 8 over > L3 synthetic Q8 slabs + L3 speedup.
static void l2_bench_cpu_q8(const qe_pt::HwProfile& hw, const CpuCoreMap& cmap, int ngpu, Hy4WisdomBench& b) {
    if (cmap.lane_cpus.size() < 2 || ngpu < 1 || ngpu > HY4_MAX_GPUS) return;
    const int e_ng = std::max(1, NGRP / ngpu);
    const int inter_r = e_ng * GRP;
    const size_t gu_s_off = (size_t)2 * inter_r * ELAT;
    const size_t dn_q_off = gu_s_off + (size_t)2 * inter_r * (ELAT / GRP) * 2;
    const size_t dn_s_off = dn_q_off + (size_t)ELAT * inter_r;
    const size_t sl_bytes = dn_s_off + (size_t)ELAT * (inter_r / GRP) * 2;

    // Allocate 72 experts * ngpu slices (~518 MB > 2x 224 MiB L3) via anonymous mmap + THP (freed cleanly via munmap).
    constexpr int NEXP = 72;
    const size_t rank_bytes = (size_t)NEXP * sl_bytes;
    const size_t tot_bytes = rank_bytes * (size_t)ngpu;
    char* raw = (char*)mmap(nullptr, tot_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return;
    (void)madvise(raw, tot_bytes, MADV_HUGEPAGE);
    // Initialize benign Q8 codes + BF16 0x3b80 (~0.0039) scales so INT16 accumulation stays finite
    memset(raw, 0x11, tot_bytes);
    for (int g = 0; g < ngpu; g++) {
        for (int e = 0; e < NEXP; e++) {
            char* sl = raw + (size_t)g * rank_bytes + (size_t)e * sl_bytes;
            uint16_t* gs = (uint16_t*)(sl + gu_s_off);
            const size_t ngs = (dn_q_off - gu_s_off) / 2;
            for (size_t i = 0; i < ngs; i++) gs[i] = 0x3b80u;
            uint16_t* ds = (uint16_t*)(sl + dn_s_off);
            const size_t nds = (sl_bytes - dn_s_off) / 2;
            for (size_t i = 0; i < nds; i++) ds[i] = 0x3b80u;
        }
    }

    CpuSliceView slices[HY4_MAX_GPUS];
    for (int g = 0; g < ngpu; g++) {
        slices[g] = CpuSliceView{raw + (size_t)g * rank_bytes, nullptr, e_ng, inter_r, sl_bytes, gu_s_off, dn_q_off, dn_s_off};
    }

    Hy4CpuLane lane;
    lane.init(cmap.lane_cpus, ngpu, inter_r, cmap.tp_lane_shared ? 0 : 4000);
    if (!lane.active()) {
        munmap(raw, tot_bytes);
        return;
    }

    std::vector<uint16_t> xl((size_t)MAXR * ELAT, 0x3c00u); // BF16 ~0.0078
    std::vector<float> out_aol((size_t)MAXR * ELAT, 0.0f);
    std::vector<int> h_dslot(NE, -1);

    // Full-buffer warmup across ALL 72 experts so worker threads, CPU boost clocks & THP TLBs are hot before R=1!
    constexpr int NBATCH = 4; // 4 * 16 = 64 unique experts = ~460 MB cold sweep (> 2x L3)
    {
        int rids[TOPK]; float rw[TOPK];
        for (int pass = 0; pass < 2; pass++) {
            for (int bi = 0; bi < NBATCH; bi++) {
                for (int k = 0; k < TOPK; k++) { rids[k] = bi * TOPK + k; rw[k] = 0.0625f; }
                lane.run_layer(1, rids, rw, h_dslot.data(), 1, 100, xl.data(), slices, ngpu, out_aol.data());
            }
        }
    }

    const int rs[4] = {1, 2, 4, MAXR};
    for (int ri = 0; ri < 4; ri++) {
        const int R = rs[ri];
        int rids[NBATCH][MAXR * TOPK];
        float rw[NBATCH][MAXR * TOPK];
        for (int bi = 0; bi < NBATCH; bi++) {
            for (int r = 0; r < R; r++) {
                for (int k = 0; k < TOPK; k++) {
                    rids[bi][r * TOPK + k] = bi * TOPK + k;
                    rw[bi][r * TOPK + k] = 0.0625f;
                }
            }
        }
        for (int bi = 0; bi < NBATCH; bi++)
            lane.run_layer(R, rids[bi], rw[bi], h_dslot.data(), R, 100, xl.data(), slices, ngpu, out_aol.data());

        double best_gbs = 0.0;
        for (int rep = 0; rep < 3; rep++) {
            uint64_t bytes = 0;
            auto t0 = clk::now();
            for (int bi = 0; bi < NBATCH; bi++) {
                uint64_t lb = 0;
                lane.run_layer(R, rids[bi], rw[bi], h_dslot.data(), R, 100, xl.data(), slices, ngpu, out_aol.data(), &lb);
                bytes += lb;
            }
            const double sec = ms_since(t0) / 1e3;
            if (sec > 1e-6 && bytes > 0) best_gbs = std::max(best_gbs, ((double)bytes / 1e9) / sec);
        }
        b.cpu_q8_m_gbs[ri] = best_gbs;
    }

    // Measure L3-warm vs cold-DDR speedup on 2 repeated experts (~14.4 MB < L3)
    if (b.cpu_q8_m_gbs[0] > 1.0) {
        int rids[TOPK]; float rw[TOPK];
        for (int k = 0; k < TOPK; k++) { rids[k] = (k < 2) ? k : 0; rw[k] = (k < 2) ? 0.5f : 0.0f; }
        for (int w = 0; w < 6; w++)
            lane.run_layer(1, rids, rw, h_dslot.data(), 1, 100, xl.data(), slices, ngpu, out_aol.data());
        double best_warm = 0.0;
        for (int rep = 0; rep < 3; rep++) {
            uint64_t bytes = 0;
            auto t0 = clk::now();
            for (int it = 0; it < 16; it++) {
                uint64_t lb = 0;
                lane.run_layer(1, rids, rw, h_dslot.data(), 1, 100, xl.data(), slices, ngpu, out_aol.data(), &lb);
                bytes += lb;
            }
            const double sec = ms_since(t0) / 1e3;
            if (sec > 1e-6 && bytes > 0) best_warm = std::max(best_warm, ((double)bytes / 1e9) / sec);
        }
        if (best_warm > 1.0) b.cpu_l3_warm_speedup = std::clamp(best_warm / b.cpu_q8_m_gbs[0], 0.5, 4.0);
    }

    lane.destroy();
    munmap(raw, tot_bytes);
}

// Measure Hy4's actual GPU decode & prefill kernels on dev0 (temporary scratch freed before weight load -> 0 B VRAM tax).
static void l2_bench_gpu_kernels(const qe_pt::HwProfile& hw, const std::vector<int>& devs, Hy4WisdomBench& b) {
    (void)hw;
    if (devs.empty()) return;
    const int dev0 = devs[0];
    const int ngpu = (int)devs.size();
    DCK(cudaSetDevice(dev0));
    xq8_init_device();

    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        if (st) cudaStreamDestroy(st);
        cudaGetLastError();
        return;
    }

    // Strict Pitfall #43 guardrail: check cudaGetLastError() after every warmup and timed rep!
    auto time_us = [&](const char* tag, auto fn, int warmup, int reps) -> double {
        for (int i = 0; i < warmup; i++) fn();
        cudaStreamSynchronize(st);
        cudaError_t we = cudaGetLastError();
        if (we != cudaSuccess) {
            fprintf(stderr, "[perf-tuner] L2 Hy4 micro-bench '%s' CUDA error: %s\n", tag, cudaGetErrorString(we));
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
                fprintf(stderr, "[perf-tuner] L2 Hy4 micro-bench '%s' CUDA error: %s\n", tag, cudaGetErrorString(er));
                return 0.0;
            }
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms > 0.0001f) us.push_back((double)ms * 1000.0);
        }
        return qe_pt::median_val(us);
    };

    const int e_ng = std::max(1, NGRP / ngpu);
    const int inter_r = e_ng * GRP;
    const int vr = std::min((V / 8 / ngpu) * 8, 65536);
    const size_t sl_gu_s = (size_t)2 * inter_r * ELAT;
    const size_t sl_dn_q = sl_gu_s + (size_t)2 * inter_r * (ELAT / GRP) * 2;
    const size_t sl_dn_s = sl_dn_q + (size_t)ELAT * inter_r;
    const size_t sl_bytes = sl_dn_s + (size_t)ELAT * (inter_r / GRP) * 2;

    uint4* d_w8_q = nullptr;
    bf16* d_w8_s = nullptr;
    bf16* d_xbf = nullptr;
    __half* d_xh = nullptr;
    float* d_y = nullptr;
    bf16* d_headW = nullptr;
    float* d_logits = nullptr;
    float* d_spairs = nullptr;
    char* d_slab = nullptr;
    PfMoeJob* d_jobs = nullptr;
    int* d_rows = nullptr;
    float* d_wts = nullptr;
    int8_t* d_xl_q = nullptr;
    float* d_xl_sc = nullptr;
    int8_t* d_act_q = nullptr;
    float* d_act_sc = nullptr;
    bf16* d_act_bf = nullptr;
    float* d_aol = nullptr;

    constexpr int PFM = 64;
    constexpr int PF_NJOBS = 16;
    bool ok = (cudaMalloc(&d_w8_q, (size_t)D * ELAT) == cudaSuccess &&
               cudaMalloc(&d_w8_s, (size_t)D * (ELAT / GRP) * 2) == cudaSuccess &&
               cudaMalloc(&d_xbf, (size_t)PFM * D * 2) == cudaSuccess &&
               cudaMalloc(&d_xh, (size_t)MAXR * D * 2) == cudaSuccess &&
               cudaMalloc(&d_y, (size_t)MAXR * D * 4) == cudaSuccess &&
               cudaMalloc(&d_headW, (size_t)vr * D * 2) == cudaSuccess &&
               cudaMalloc(&d_logits, (size_t)MAXR * vr * 4) == cudaSuccess &&
               cudaMalloc(&d_spairs, (size_t)MAXR * SAMP_TOPK * 2 * 4) == cudaSuccess &&
               cudaMalloc(&d_slab, sl_bytes) == cudaSuccess &&
               cudaMalloc(&d_jobs, PF_NJOBS * sizeof(PfMoeJob)) == cudaSuccess &&
               cudaMalloc(&d_rows, PF_NJOBS * PFM * sizeof(int)) == cudaSuccess &&
               cudaMalloc(&d_wts, PF_NJOBS * PFM * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_xl_q, (size_t)PFM * ELAT) == cudaSuccess &&
               cudaMalloc(&d_xl_sc, (size_t)PFM * (ELAT / GRP) * 4 * 4) == cudaSuccess &&
               cudaMalloc(&d_act_q, (size_t)PF_NJOBS * PFM * inter_r) == cudaSuccess &&
               cudaMalloc(&d_act_sc, (size_t)PF_NJOBS * PFM * (inter_r / GRP) * 4 * 4) == cudaSuccess &&
               cudaMalloc(&d_act_bf, (size_t)PF_NJOBS * PFM * inter_r * 2) == cudaSuccess &&
               cudaMalloc(&d_aol, (size_t)PFM * ELAT * 4) == cudaSuccess);
    if (!ok) {
        cudaGetLastError();
    } else {
        cudaMemsetAsync(d_w8_q, 0x11, (size_t)D * ELAT, st);
        cudaMemsetAsync(d_w8_s, 0x3b, (size_t)D * (ELAT / GRP) * 2, st);
        cudaMemsetAsync(d_xbf, 0x3c, (size_t)PFM * D * 2, st);
        cudaMemsetAsync(d_xh, 0x3c, (size_t)MAXR * D * 2, st);
        cudaMemsetAsync(d_headW, 0x3c, (size_t)vr * D * 2, st);
        cudaMemsetAsync(d_slab, 0x11, sl_bytes, st);
        cudaMemsetAsync(d_xl_q, 0x05, (size_t)PFM * ELAT, st);
        cudaMemsetAsync(d_xl_sc, 0, (size_t)PFM * (ELAT / GRP) * 4 * 4, st);
        cudaMemsetAsync(d_aol, 0, (size_t)PFM * ELAT * 4, st);

        std::vector<PfMoeJob> hjobs(PF_NJOBS);
        std::vector<int> hrows(PF_NJOBS * PFM);
        std::vector<float> hwts(PF_NJOBS * PFM, 0.0625f);
        for (int j = 0; j < PF_NJOBS; j++) {
            hjobs[j] = PfMoeJob{d_slab, j * PFM, PFM};
            for (int r = 0; r < PFM; r++) hrows[j * PFM + r] = r;
        }
        cudaMemcpyAsync(d_jobs, hjobs.data(), hjobs.size() * sizeof(PfMoeJob), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_rows, hrows.data(), hrows.size() * sizeof(int), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_wts, hwts.data(), hwts.size() * sizeof(float), cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);

        // 1. W8A16 Decode Trunk GEMV: H16 (gemv_q8h) vs BF16 (gemv_q8) at BOTH R=1 AND R=6 (DFly2.1 verify batch!)
        b.gpu_q8_h16_us = time_us("q8_h16_r1", [&]() {
            xq8_linear_gemv_h16(d_w8_q, d_w8_s, D, ELAT, d_xh, ELAT, d_y, D, 1, st);
        }, 4, 15);
        b.gpu_q8_bf16_us = time_us("q8_bf16_r1", [&]() {
            xq8_linear_gemv(d_w8_q, d_w8_s, D, ELAT, d_xbf, ELAT, d_y, D, 1, st);
        }, 4, 15);
        if (b.gpu_q8_h16_us > 0.1 && b.gpu_q8_bf16_us > 0.1)
            b.gpu_q8_h16_speedup = b.gpu_q8_bf16_us / b.gpu_q8_h16_us;

        b.gpu_q8_h16_r6_us = time_us("q8_h16_r6", [&]() {
            xq8_linear_gemv_h16(d_w8_q, d_w8_s, D, ELAT, d_xh, ELAT, d_y, D, 6, st);
        }, 4, 15);
        b.gpu_q8_bf16_r6_us = time_us("q8_bf16_r6", [&]() {
            xq8_linear_gemv(d_w8_q, d_w8_s, D, ELAT, d_xbf, ELAT, d_y, D, 6, st);
        }, 4, 15);
        if (b.gpu_q8_h16_r6_us > 0.1 && b.gpu_q8_bf16_r6_us > 0.1)
            b.gpu_q8_h16_r6_speedup = b.gpu_q8_bf16_r6_us / b.gpu_q8_h16_r6_us;

        // 1b. Resident Q8 MoE expert slice decode cost at R=1 & R=6 (feeds DFly2.1 base/row timing)
        hjobs[0].cnt = 1;
        cudaMemcpyAsync(d_jobs, hjobs.data(), sizeof(PfMoeJob), cudaMemcpyHostToDevice, st);
        b.gpu_moe_res_us = time_us("moe_res_r1", [&]() {
            k_hy4_pf_gu_q8_tp<<<dim3(inter_r / 8, 1), 128, 0, st>>>(
                d_jobs, 1, d_rows, d_wts, inter_r, sl_gu_s, d_xbf, d_act_bf);
        }, 3, 11);
        hjobs[0].cnt = 6;
        cudaMemcpyAsync(d_jobs, hjobs.data(), sizeof(PfMoeJob), cudaMemcpyHostToDevice, st);
        b.gpu_moe_res_r6_us = time_us("moe_res_r6", [&]() {
            k_hy4_pf_gu_q8_tp<<<dim3(inter_r / 8, 1), 128, 0, st>>>(
                d_jobs, 1, d_rows, d_wts, inter_r, sl_gu_s, d_xbf, d_act_bf);
        }, 3, 11);
        hjobs[0].cnt = PFM;
        cudaMemcpyAsync(d_jobs, hjobs.data(), sizeof(PfMoeJob), cudaMemcpyHostToDevice, st);

        // 2. Grouped Prefill MoE: W8A8 IMMA vs W8A16 FP16 (and linear cost fit vs m)
        if ((inter_r & 63) == 0) {
            b.gpu_pf_i8_us = time_us("pf_moe_i8", [&]() {
                k_hy4_pf_gu_i8_tp<<<dim3(inter_r / 64, PF_NJOBS), 256, 0, st>>>(
                    d_jobs, PF_NJOBS, d_rows, d_wts, inter_r, sl_gu_s, d_xl_q, d_xl_sc, d_act_q, d_act_sc);
                launch_hy4_pf_dn_i8_tp(e_ng, PF_NJOBS, d_jobs, d_rows, sl_dn_q, sl_dn_s, d_act_q, d_act_sc, d_aol, st);
            }, 3, 9);
            b.gpu_pf_q8_us = time_us("pf_moe_q8", [&]() {
                k_hy4_pf_gu_q8_tp<<<dim3(inter_r / 8, PF_NJOBS), 128, 0, st>>>(
                    d_jobs, PF_NJOBS, d_rows, d_wts, inter_r, sl_gu_s, d_xbf, d_act_bf);
                launch_hy4_pf_dn_q8_tp(e_ng, PF_NJOBS, d_jobs, d_rows, sl_dn_q, sl_dn_s, d_act_bf, d_aol, st);
            }, 3, 9);
            if (b.gpu_pf_i8_us > 0.1 && b.gpu_pf_q8_us > 0.1)
                b.gpu_pf_i8_speedup = b.gpu_pf_q8_us / b.gpu_pf_i8_us;

            // Linear fit of GPU per-expert prefill IMMA time at m = 8, 32, 64
            std::vector<double> fx, fy;
            for (int m : {8, 32, 64}) {
                for (int j = 0; j < PF_NJOBS; j++) hjobs[j].cnt = m;
                cudaMemcpyAsync(d_jobs, hjobs.data(), hjobs.size() * sizeof(PfMoeJob), cudaMemcpyHostToDevice, st);
                double u = time_us("pf_fit", [&]() {
                    k_hy4_pf_gu_i8_tp<<<dim3(inter_r / 64, PF_NJOBS), 256, 0, st>>>(
                        d_jobs, PF_NJOBS, d_rows, d_wts, inter_r, sl_gu_s, d_xl_q, d_xl_sc, d_act_q, d_act_sc);
                    launch_hy4_pf_dn_i8_tp(e_ng, PF_NJOBS, d_jobs, d_rows, sl_dn_q, sl_dn_s, d_act_q, d_act_sc, d_aol, st);
                }, 2, 7);
                if (u > 0.1) { fx.push_back((double)m); fy.push_back((u / (double)PF_NJOBS) / 1000.0); }
            }
            hy4_fit_linear_ab(fx, fy, b.gpu_pf_exp_a_ms, b.gpu_pf_exp_b_ms);
        }

        // 3. LM Head across R = 1..8 + shared warp-bitonic topk_local (QE_FAST_TOPK=1)
        for (int r = 1; r <= MAXR; r++) {
            b.gpu_head_us[r - 1] = time_us("lm_head", [&]() {
                if (r == 1) k_gemv_bf16<1><<<cdiv(vr, 8), 256, 0, st>>>(d_headW, vr, D, d_y, D, d_logits, vr);
                else if (r == 2) k_gemv_bf16s<2, 1><<<cdiv(vr, 8), 256, 0, st>>>(d_headW, vr, D, d_y, D, d_logits, vr);
                else if (r == 3) k_gemv_bf16s<3, 4><<<cdiv(vr, 32), 256, 0, st>>>(d_headW, vr, D, d_y, D, d_logits, vr);
                else if (r == 4) k_gemv_bf16s<4, 4><<<cdiv(vr, 32), 256, 0, st>>>(d_headW, vr, D, d_y, D, d_logits, vr);
                else if (r == 5) k_gemv_bf16s<5, 4><<<cdiv(vr, 32), 256, 0, st>>>(d_headW, vr, D, d_y, D, d_logits, vr);
                else if (r == 6) k_gemv_bf16s<6, 2><<<cdiv(vr, 16), 256, 0, st>>>(d_headW, vr, D, d_y, D, d_logits, vr);
                else if (r == 7) k_gemv_bf16s<7, 4><<<cdiv(vr, 32), 256, 0, st>>>(d_headW, vr, D, d_y, D, d_logits, vr);
                else k_gemv_bf16s<8, 4><<<cdiv(vr, 32), 256, 0, st>>>(d_headW, vr, D, d_y, D, d_logits, vr);
            }, 3, 9);
        }
        b.gpu_topk_fast_us = time_us("topk_local", [&]() {
            samp_topk_local(d_logits, vr, 4, 0, d_spairs, st);
        }, 3, 11);
        b.est_draft_plus_head_ms = std::clamp((b.gpu_head_us[7] / 1000.0) + 2.5, 1.5, 10.0);
    }

    if (d_w8_q) cudaFree(d_w8_q);
    if (d_w8_s) cudaFree(d_w8_s);
    if (d_xbf) cudaFree(d_xbf);
    if (d_xh) cudaFree(d_xh);
    if (d_y) cudaFree(d_y);
    if (d_headW) cudaFree(d_headW);
    if (d_logits) cudaFree(d_logits);
    if (d_spairs) cudaFree(d_spairs);
    if (d_slab) cudaFree(d_slab);
    if (d_jobs) cudaFree(d_jobs);
    if (d_rows) cudaFree(d_rows);
    if (d_wts) cudaFree(d_wts);
    if (d_xl_q) cudaFree(d_xl_q);
    if (d_xl_sc) cudaFree(d_xl_sc);
    if (d_act_q) cudaFree(d_act_q);
    if (d_act_sc) cudaFree(d_act_sc);
    if (d_act_bf) cudaFree(d_act_bf);
    if (d_aol) cudaFree(d_aol);
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (st) cudaStreamDestroy(st);
    cudaGetLastError();
}

// ---- Unified Level 2 Entry Point ----
static Hy4ModelWisdom load_or_tune_hy4_wisdom(Engine* E, const qe_pt::HwProfile& hw, const std::vector<int>& devs,
                                              bool p2p_active, const std::string& cache_dir,
                                              bool force_recalibrate, bool disable_cache,
                                              const std::vector<long long>& free_vram_mib) {
    const std::string cdir = cache_dir.empty() ? qe_pt::default_perf_cache_dir(E->o.cache_dir) : cache_dir;
    const std::string latest = cdir + "/hy4_wisdom_latest.json";

    Hy4WisdomKey key;
    key.hw_fp_sha256 = hw.fp_sha256;
    const bool has_df21 = E->stf.has("model.dfly_layers.logit_correction.out_proj.weight");
    const bool is_full_w8 = E->stf.has("model.layers.0.self_attn.q_a_proj.weight_packed");
    const std::string eg0_key = "model.layers." + std::to_string(EG_LAYERS[0]) +
                                ".engram_layer.multi_head_embedding.embedding.weight";
    const bool eg_i8 = E->stf.has(eg0_key) && E->stf.get(eg0_key).dtype == "I8";
    key.model_fp = qe_pt::sha256_hex(E->o.ckpt + "|fw8=" + std::to_string(is_full_w8 ? 1 : 0) +
                                     "|df21=" + std::to_string(has_df21 ? 1 : 0) +
                                     "|egi8=" + std::to_string(eg_i8 ? 1 : 0) +
                                     "|NL=" + std::to_string(NL) + "|NE=" + std::to_string(NE)).substr(0, 16);
    key.engine_build_id = "hy4-pt5-" + std::string(__DATE__);
    key.ngpu = (int)devs.size();
    key.p2p_active = p2p_active;
    key.max_ctx = E->o.maxctx;
    key.kv_in_ram = E->kv_in_ram;
    key.kv_q8 = E->kv_q8;
    key.xik_i8 = E->xik_i8;
    key.engram_ram = (E->o.engram_ram != 0);
    key.all_vram = E->all_vram;
    if (const char* tpg = getenv("HY4_TP_GROUPS"); tpg && *tpg) key.tp_groups = tpg;
    else key.tp_groups = "auto";

    const std::string key_sha = key.sha256();
    const std::string exact = cdir + "/hy4_wisdom_" + key_sha.substr(0, 16) + ".json";

    if (!disable_cache && !force_recalibrate) {
        std::string raw;
        Hy4ModelWisdom cached;
        if (qe_pt::read_file_str(exact, raw) && parse_hy4_wisdom(raw, cached) && cached.key_sha256 == key_sha) {
            cached.loaded_from_cache = true;
            cached.source_path = exact;
            print_hy4_wisdom_summary(cached);
            return cached;
        }
        if (qe_pt::read_file_str(latest, raw) && parse_hy4_wisdom(raw, cached)) {
            auto diffs = diff_hy4_wisdom_keys(cached.key, key);
            fprintf(stderr, "[perf-tuner] L2 Model Wisdom (MW_Hy4.1_W8A16) invalidated — detected changes:\n");
            if (diffs.empty())
                fprintf(stderr, "  * key hash mismatch (%s -> %s)\n",
                        cached.key_sha256.substr(0, 12).c_str(), key_sha.substr(0, 12).c_str());
            for (const auto& d : diffs) fprintf(stderr, "  * %s\n", d.c_str());
            fprintf(stderr, "[perf-tuner] Re-running Level 2 Model Wisdom tuner (respecting active GPU caps)...\n");
        } else {
            fprintf(stderr, "[perf-tuner] No cached L2 Model Wisdom found — running first-time MW_Hy4.1_W8A16 calibration...\n");
        }
    } else if (force_recalibrate) {
        fprintf(stderr, "[perf-tuner] Re-running Level 2 Model Wisdom MW_Hy4.1_W8A16 (requested via --recalibrate / --recalibrate-model)...\n");
    }

    bool busy_other = false;
    const auto& nvml = qe_pt::PtNvml::get();
    for (const auto& g : hw.fp.gpus) {
        if (nvml.other_compute_proc_running(g.pci_bus_id.c_str())) busy_other = true;
    }

    auto t0 = clk::now();
    Hy4ModelWisdom w;
    w.key = key;
    w.key_sha256 = key_sha;
    w.created_utc = qe_pt::utc_now_iso8601();

    CpuCoreMap cmap = build_cpu_core_map((int)devs.size(), E->o.cpu_threads, -1);
    l2_bench_cpu_q8(hw, cmap, (int)devs.size(), w.bench);
    l2_bench_gpu_kernels(hw, devs, w.bench);
    if ((int)devs.size() >= 2) {
        Hy4CommL2Bench cb;
        hy4_bench_collectives_l2(devs, p2p_active, hw.fp.cpu_physical,
                                 (int)std::lround(hw.cpu.l3_effective_mib), cb);
        w.bench.gpu_dec_ar_host_us = cb.dec_ar_host_us;
        w.bench.gpu_dec_ar_p2p_push_us = cb.dec_ar_p2p_push_us;
        w.bench.gpu_dec_ar_p2p_rsag_us = cb.dec_ar_p2p_rsag_us;
        w.bench.gpu_pf_ar_sm_us = cb.pf_ar_sm_us;
        w.bench.gpu_pf_ar_dma_us = cb.pf_ar_dma_us;
        w.bench.gpu_pf_ar_host_us = cb.pf_ar_host_us;
        w.bench.gpu_pf_ring_order = cb.best_ring_order;
    }

    long long min_vram_mib = 0;
    for (long long v : free_vram_mib)
        if (v > 0) min_vram_mib = (min_vram_mib == 0) ? v : std::min(min_vram_mib, v);
    w.plan = derive_hy4_wisdom_plan(hw, key, w.bench, cmap.tp_lane_shared, min_vram_mib, free_vram_mib);
    w.tune_duration_s = ms_since(t0) / 1e3;
    w.loaded_from_cache = false;
    w.valid = true;
    w.source_path = exact;

    if (!disable_cache && !busy_other) {
        const std::string js = serialize_hy4_wisdom(w);
        (void)qe_pt::atomic_write_file(exact, js);
        (void)qe_pt::atomic_write_file(latest, js);
    }
    print_hy4_wisdom_summary(w);
    return w;
}

// Apply Model Wisdom with STRICT precedence: CLI flag / HY4_* / QE_* env > Model Wisdom (L2) > L1 > static default.
static void apply_hy4_wisdom(Engine* E, const qe_pt::HwProfile& hw, const Hy4ModelWisdom& w) {
    if (!w.valid) return;
    active_hy4_wisdom().active = true;
    active_hy4_wisdom().p = w.plan;
    const Hy4WisdomPlan& p = w.plan;

    if (hw.cpu.dram_peak_gbs > 5.0) E->dram_bw_gb_s = hw.cpu.dram_peak_gbs;
    if (hw.cpu.l3_effective_mib > 4.0) E->l3_effective_mb = (int)std::lround(hw.cpu.l3_effective_mib);

    if (!E->o.chunk_set && !getenv("HY4_CHUNK"))               E->o.chunk = p.chunk;
    if (!E->o.cpu_threads_set && !getenv("HY4_CPU_THREADS") && p.cpu_threads > 0) E->o.cpu_threads = p.cpu_threads;
    if (!getenv("HY4_Q8_H16"))                                 E->q8_h16 = p.q8_h16;
    if (!getenv("HY4_AR_EARLY"))                               E->ar_early = p.ar_early;
    if (!getenv("HY4_BG_BOUND"))                               E->bg_bound = p.bg_bound;
    if (!getenv("HY4_ADMIT_STEP_CAP"))                         E->admit_step_cap = p.admit_step_cap;
    if (!getenv("HY4_PFS_BORROW_MIN_N"))                       E->pfs_borrow_min_n = p.pfs_borrow_min_n;
    if (!getenv("HY4_PFS_MIN_N"))                              E->pfs_min_n = p.pfs_min_n;
    if (!getenv("HY4_PF_HYBRID"))                              E->pf_hybrid = p.pf_hybrid;
    if (!getenv("HY4_PF_CPU_MAX_M") && p.pf_cpu_max_m > 0)     E->pf_cpu_max_m = p.pf_cpu_max_m;
    if (!getenv("HY4_WARMUP_GRAPHS"))                          E->warmup_graphs = p.warmup_graphs;
    E->pf_cpu_bw_gbs = p.pf_cpu_bw_gbs;
    E->df_t_base_ms = (float)p.df_t_base_ms;
    E->df_t_row_ms = (float)p.df_t_row_ms;
    E->df_t_5l_ms = (float)p.df_t_5l_ms;
    E->dfopt.a0 = E->dfopt.a = p.df_t_base_ms;
    E->dfopt.b0 = E->dfopt.b = p.df_t_row_ms;
    if (!getenv("HY4_DF_OPT") && p.df_opt_mode > 0) {
        E->df_opt = true;
        E->dfopt.mode = p.df_opt_mode;
        E->dfopt.enabled = true;
    }
}
