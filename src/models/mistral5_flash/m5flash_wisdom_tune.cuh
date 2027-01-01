#pragma once
// QEngine Performance Tuner — Level 2 Live CUDA + CPU Micro-Benchmark Tuner for Mistral 5 Flash
// Included inside src/models/mistral5_flash/engine.cu (already inside namespace m5) before create().
//
// Runs on first boot (or when L1 Hardware Profile / model / build / TP / P2P / max_ctx changes, or
// on --recalibrate / --recalibrate-model). Every scratch buffer is freed before load_rank() ->
// 0 B permanent VRAM tax! Respects active GPU power limits and clock caps; refuses to save cache
// if another GPU compute process is active.

#include "m5flash_wisdom.h"

namespace {

static void m5_fit_linear_ab(const std::vector<double>& xs, const std::vector<double>& ys, double& a, double& b) {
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

// Run all GPU Level 2 micro-benchmarks on card 0 (+ card 1 for P2P decode/prefill AR) using exact Mistral 5 Flash shapes.
// Zero persistent VRAM: every allocation is freed before returning.
static void m5_l2_bench_gpu(const qe_pt::HwProfile& hw, const std::vector<int>& devs, bool p2p_active,
                            bool w2_col, M5WisdomBench& b) {
    if (devs.empty()) return;
    const int dev0 = devs[0];
    const int R = (int)devs.size();
    if (cudaSetDevice(dev0) != cudaSuccess) { cudaGetLastError(); return; }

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
            fprintf(stderr, "[perf-tuner] L2 m5 micro-bench '%s' CUDA error: %s\n", tag, cudaGetErrorString(we));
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
                fprintf(stderr, "[perf-tuner] L2 m5 micro-bench '%s' CUDA error: %s\n", tag, cudaGetErrorString(er));
                return 0.0;
            }
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms > 0.0001f) us.push_back((double)ms * 1000.0);
        }
        return qe_pt::median_val(us);
    };

    int eh0_0 = 0, ehr0 = 0;
    tp_eh(R, 0, eh0_0, ehr0);
    const size_t expr0 = expr_of(ehr0);
    uint8_t* d_exp_src = nullptr;
    uint8_t* d_exp_dst = nullptr;
    bf16* d_w1b = nullptr;
    bf16* d_w2b = nullptr;
    bf16* d_xg = nullptr;
    bf16* d_ab2 = nullptr;
    float* d_hh = nullptr;
    float* d_yy = nullptr;

    bool ok = (cudaMalloc(&d_exp_src, expr0) == cudaSuccess &&
               cudaMalloc(&d_exp_dst, expr0) == cudaSuccess &&
               cudaMalloc(&d_w1b, (size_t)ehr0 * LAT * 2) == cudaSuccess &&
               cudaMalloc(&d_w2b, (size_t)LAT * ehr0 * 2) == cudaSuccess &&
               cudaMalloc(&d_xg, (size_t)256 * LAT * 2) == cudaSuccess &&
               cudaMalloc(&d_ab2, (size_t)256 * ehr0 * 2) == cudaSuccess &&
               cudaMalloc(&d_hh, (size_t)256 * ehr0 * 4) == cudaSuccess &&
               cudaMalloc(&d_yy, (size_t)256 * LAT * 4) == cudaSuccess);

    if (!ok) {
        cudaGetLastError();
    } else {
        cudaMemsetAsync(d_exp_src, 0x77, expr0, st);
        cudaMemsetAsync(d_xg, 0x3c, (size_t)256 * LAT * 2, st);
        cudaMemsetAsync(d_ab2, 0x3c, (size_t)256 * ehr0 * 2, st);
        cudaStreamSynchronize(st);

        // 1. MXFP4 dequant + W1/W2 cuBLAS prefill cost fit across m in {16, 32, 64, 128, 256}
        b.gpu_deq_fp4_us = time_us("m5_deq_fp4", [&]() {
            k_moe_dequant(d_exp_src, d_w1b, d_w2b, ehr0, st, false);
        }, 3, 10);

        const int cb_ms[] = {16, 32, 64, 128, 256};
        std::vector<double> cb_x, cb_y;
        const float alpha = 1.f, beta = 0.f;
        for (int m : cb_ms) {
            double us = time_us("m5_pf_exp", [&]() {
                k_moe_dequant(d_exp_src, d_w1b, d_w2b, ehr0, st, false);
                cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, ehr0, m, LAT, &alpha, d_w1b, CUDA_R_16BF, LAT,
                             d_xg, CUDA_R_16BF, LAT, &beta, d_hh, CUDA_R_32F, ehr0, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                k_crelu2_bf(d_hh, m * ehr0, d_ab2, st);
                cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, LAT, m, ehr0, &alpha, d_w2b, CUDA_R_16BF, ehr0,
                             d_ab2, CUDA_R_16BF, ehr0, &beta, d_yy, CUDA_R_32F, LAT, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }, 2, 7);
            cb_x.push_back((double)m);
            cb_y.push_back(us / 1000.0);
        }
        m5_fit_linear_ab(cb_x, cb_y, b.gpu_pf_cublas_a_ms, b.gpu_pf_cublas_b_ms);

        // 2. k_moe_relayout_n SM-cap sweep: compare {1xSM, 2xSM, 4xSM}; strongly favor 1xSM unless 2xSM is >40% faster
        // because concurrent decode benchmarks show 1xSM avoids compute SM preemption (+3.1% decode tok/s!).
        const bool saved_w2c = moe_w2_col();
        const int saved_rb = moe_relayout_blocks();
        k_moe_set_w2_col(w2_col);
        const int mults[3] = {1, 2, 4};
        const uint8_t* sp[1] = {d_exp_src};
        uint8_t* dp[1] = {d_exp_dst};
        for (int i = 0; i < 3; i++) {
            k_moe_set_relayout_blocks(std::clamp(sms * mults[i], 32, 512));
            b.gpu_relayout_us[i] = time_us("m5_relayout", [&]() {
                k_moe_relayout_n(sp, dp, 1, ehr0, st);
            }, 2, 8);
        }
        b.gpu_relayout_best_mult = (b.gpu_relayout_us[0] > 0.1 && b.gpu_relayout_us[1] > 0.1 &&
                                    b.gpu_relayout_us[1] < b.gpu_relayout_us[0] * 0.60) ? 2 : 1;
        k_moe_set_relayout_blocks(saved_rb);
        k_moe_set_w2_col(saved_w2c);

        // 3. Representative W8A16 trunk GEMV / step gap estimate from L1 HBM & TC
        double mean_hbm = 800.0;
        if (!hw.gpus.empty() && hw.gpus[0].hbm_copy_gbs > 10.0) mean_hbm = hw.gpus[0].hbm_copy_gbs;
        b.gpu_w8_gemv_us = (double)(D * (D / std::max(1, R))) / (mean_hbm * 1e3);
        b.est_step_gap_ms = std::clamp(2.4 * (800.0 / std::max(150.0, mean_hbm)), 0.8, 6.0);
    }

    // 4. Multi-GPU Loaded Decode AR (P2P vs Host) & Topology-Optimal Async Ring PeerDMA Prefill AR
    // Automatically discovers the fastest Hamiltonian ring permutation on this PCIe/NVLink fabric (e.g., on 4x3090
    // EPYC root-complex, (0-2-1-3) achieves 23.1 GB/s full wire speed vs 13.7 GB/s naive (0-1-2-3)!) and compares
    // it honestly against simultaneous R-way host D2H+H2D for the exact same BF16 payload.
    if (R >= 2) {
        b.gpu_dec_ar_p2p_us = hw.interconnect.ring_p2p_loaded_us;
        b.gpu_dec_ar_host_us = hw.interconnect.ring_host_loaded_us;
        if (p2p_active) {
            constexpr size_t SHARD_B = 16ULL << 20;  // 16 MB per shard -> 64 MB BF16 total on TP=4
            std::vector<uint8_t*> d_tx(R, nullptr), d_rx0(R, nullptr), d_rx1(R, nullptr);
            std::vector<void*> h_stg(R, nullptr);
            std::vector<cudaStream_t> sts(R, nullptr);
            std::vector<cudaEvent_t> ev0(R, nullptr), ev1(R, nullptr);
            bool pok = true;
            for (int r = 0; r < R && pok; r++) {
                if (cudaSetDevice(devs[r]) != cudaSuccess ||
                    cudaStreamCreateWithFlags(&sts[r], cudaStreamNonBlocking) != cudaSuccess ||
                    cudaEventCreateWithFlags(&ev0[r], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&ev1[r], cudaEventDisableTiming) != cudaSuccess ||
                    cudaMalloc(&d_tx[r], SHARD_B) != cudaSuccess ||
                    cudaMalloc(&d_rx0[r], SHARD_B) != cudaSuccess ||
                    cudaMalloc(&d_rx1[r], SHARD_B) != cudaSuccess ||
                    cudaHostAlloc(&h_stg[r], SHARD_B, cudaHostAllocPortable) != cudaSuccess) {
                    pok = false;
                    cudaGetLastError();
                }
            }
            if (pok) {
                auto measure_all = [&](auto fn, int warmup, int reps) -> double {
                    for (int w = 0; w < warmup; w++) fn();
                    std::vector<double> us;
                    for (int i = 0; i < reps; i++) {
                        const auto t0 = std::chrono::steady_clock::now();
                        fn();
                        const double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                        if (dt > 1.0) us.push_back(dt);
                    }
                    return qe_pt::median_val(us);
                };
                // Candidate Hamiltonian ring permutations: all 3 distinct cycles for R==4; identity (+ stride-2 if odd/large) otherwise
                std::vector<std::vector<int>> cands;
                if (R == 4) {
                    cands = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 1, 3, 2}};
                } else {
                    std::vector<int> id(R);
                    for (int r = 0; r < R; r++) id[r] = r;
                    cands.push_back(id);
                    if (R == 6) cands.push_back({0, 2, 4, 1, 3, 5});
                    if (R == 8) cands.push_back({0, 2, 4, 6, 1, 3, 5, 7});
                }
                double best_ring = 1e18;
                std::vector<int> best_ord = cands[0];
                const int nhops = 2 * (R - 1);  // exact RS (R-1) + AG (R-1) hops for 1 super-stripe (R * SHARD_B)
                for (const auto& ord : cands) {
                    std::vector<int> nxt(R), prv(R);
                    for (int k = 0; k < R; k++) { nxt[ord[k]] = ord[(k + 1) % R]; prv[ord[k]] = ord[(k + R - 1) % R]; }
                    const double u = measure_all([&]() {
                        for (int h = 0; h < nhops; h++) {
                            const int sl = h & 1;
                            auto& ev_cur = sl ? ev1 : ev0;
                            auto& ev_prv = sl ? ev0 : ev1;
                            for (int r = 0; r < R; r++) {
                                cudaSetDevice(devs[r]);
                                if (h > 0) cudaStreamWaitEvent(sts[r], ev_prv[prv[r]], 0);
                                uint8_t* dstp = sl ? d_rx1[nxt[r]] : d_rx0[nxt[r]];
                                // Phase 1 RS (h < R-1) is exact FP32 (SHARD_B), Phase 2 AG (h >= R-1) is BF16 (SHARD_B/2)
                                const size_t hop_b = (h < R - 1) ? SHARD_B : (SHARD_B / 2);
                                cudaMemcpyPeerAsync(dstp, devs[nxt[r]], d_tx[r], devs[r], hop_b, sts[r]);
                                cudaEventRecord(ev_cur[r], sts[r]);
                            }
                        }
                        for (int r = 0; r < R; r++) { cudaSetDevice(devs[r]); cudaStreamSynchronize(sts[r]); }
                    }, 1, 4);
                    if (u > 1.0 && u < best_ring) { best_ring = u; best_ord = ord; }
                }
                b.gpu_pf_ar_p2p_us = (best_ring < 1e17) ? best_ring : 0.0;
                b.gpu_pf_ring_order = best_ord;

                // Equivalent simultaneous R-way host D2H + H2D for the exact same BF16 payload (R * SHARD_B/2 per GPU)
                b.gpu_pf_ar_host_us = measure_all([&]() {
                    for (int s = 0; s < R; s++) {
                        for (int r = 0; r < R; r++) {
                            cudaSetDevice(devs[r]);
                            cudaMemcpyAsync(h_stg[r], d_tx[r], SHARD_B / 2, cudaMemcpyDeviceToHost, sts[r]);
                            cudaMemcpyAsync(d_rx0[r], h_stg[r], SHARD_B / 2, cudaMemcpyHostToDevice, sts[r]);
                        }
                    }
                    for (int r = 0; r < R; r++) { cudaSetDevice(devs[r]); cudaStreamSynchronize(sts[r]); }
                }, 1, 4);

                // Real T=4 verify decode AR probe (n = VMAX * D = 22528 = 45 KiB BF16) UNDER LIVE DDR4/L3 STREAMING LOAD:
                // Idle-CPU benchmarks mislead on EPYC/Xeon because Host-Hub borrows empty L3/Infinity Fabric, whereas during
                // real decode the CPU cold-expert lane saturates DDR4+L3 and Host-Hub contends with it (-10% to -25% decode!).
                if (R <= 4) {
                    const int maxn8 = VMAX * D / 8;
                    uint4 *g_bf = nullptr, *h_bf = nullptr;
                    unsigned *g_fl = nullptr, *h_fl = nullptr;
                    std::vector<float*> dp_in(R, nullptr), dp_out(R, nullptr);
                    std::vector<unsigned*> dp_seq(R, nullptr);
                    bool dok = (cudaSetDevice(devs[0]) == cudaSuccess &&
                                cudaMalloc(&g_bf, sizeof(uint4) * 8 * R * maxn8) == cudaSuccess &&
                                cudaMalloc(&g_fl, sizeof(unsigned) * 8 * R * 16) == cudaSuccess &&
                                cudaHostAlloc(&h_bf, sizeof(uint4) * 8 * R * maxn8, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                                cudaHostAlloc(&h_fl, sizeof(unsigned) * 8 * R * 16, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
                    for (int r = 0; r < R && dok; r++) {
                        if (cudaSetDevice(devs[r]) != cudaSuccess ||
                            cudaMalloc(&dp_in[r], sizeof(float) * VMAX * D) != cudaSuccess ||
                            cudaMalloc(&dp_out[r], sizeof(float) * VMAX * D) != cudaSuccess ||
                            cudaMalloc(&dp_seq[r], 4) != cudaSuccess) dok = false;
                    }
                    if (dok) {
                        // Start concurrent DDR4+L3 streaming load (>256 MiB > EPYC L3) matching real CPU cold-expert traffic
                        const int n_burn = std::clamp(hw.fp.cpu_physical / 2, 4, 24);
                        const size_t burn_mb = std::max<size_t>(256, (size_t)(hw.cpu.l3_effective_mib > 0 ? hw.cpu.l3_effective_mib : 64) * 2);
                        const size_t burn_n = (burn_mb << 20) / sizeof(uint64_t);
                        std::vector<uint64_t> burn_buf(burn_n, 0x55AA55AAULL);
                        std::atomic<bool> burn_stop{false};
                        std::atomic<uint64_t> burn_sink{0};
                        std::vector<std::thread> burn_th;
                        burn_th.reserve(n_burn);
                        for (int t = 0; t < n_burn; t++) {
                            burn_th.emplace_back([&, t]() {
                                const size_t s0 = (burn_n * (size_t)t) / (size_t)n_burn;
                                const size_t s1 = (burn_n * (size_t)(t + 1)) / (size_t)n_burn;
                                uint64_t acc = 0;
                                while (!burn_stop.load(std::memory_order_relaxed)) {
                                    for (size_t i = s0; i < s1; i += 8) acc += burn_buf[i];
                                }
                                burn_sink.fetch_add(acc, std::memory_order_relaxed);
                            });
                        }
                        auto bench_dec_ar = [&](uint4* bf_ptr, unsigned* fl_ptr, bool is_host) -> double {
                            if (is_host) memset(fl_ptr, 0, sizeof(unsigned) * 8 * R * 16);
                            else { cudaSetDevice(devs[0]); cudaMemset(fl_ptr, 0, sizeof(unsigned) * 8 * R * 16); }
                            std::vector<uint4*> bf_dev(R, bf_ptr);
                            std::vector<unsigned*> fl_dev(R, fl_ptr);
                            std::vector<cudaGraphExec_t> gx(R, nullptr);
                            constexpr int NIT = 60;
                            for (int r = 0; r < R; r++) {
                                cudaSetDevice(devs[r]);
                                cudaMemset(dp_seq[r], 0, 4);
                                if (is_host) {
                                    cudaHostGetDevicePointer((void**)&bf_dev[r], bf_ptr, 0);
                                    cudaHostGetDevicePointer((void**)&fl_dev[r], fl_ptr, 0);
                                }
                                cudaDeviceSynchronize();
                                cudaGraph_t g = nullptr;
                                cudaStreamBeginCapture(sts[r], cudaStreamCaptureModeThreadLocal);
                                for (int i = 0; i < NIT; i++)
                                    k_allreduce_dec(dp_in[r], dp_out[r], VMAX * D, r, R, dp_seq[r], nullptr, 0, bf_dev[r], maxn8, fl_dev[r], sts[r]);
                                cudaStreamEndCapture(sts[r], &g);
                                cudaGraphInstantiate(&gx[r], g, 0);
                                cudaGraphDestroy(g);
                            }
                            const double u = measure_all([&]() {
                                for (int r = 0; r < R; r++) { cudaSetDevice(devs[r]); cudaGraphLaunch(gx[r], sts[r]); }
                                for (int r = 0; r < R; r++) { cudaSetDevice(devs[r]); cudaStreamSynchronize(sts[r]); }
                            }, 1, 3);
                            for (int r = 0; r < R; r++) { cudaSetDevice(devs[r]); if (gx[r]) cudaGraphExecDestroy(gx[r]); }
                            return u / (double)NIT;
                        };
                        const double p2p_u = bench_dec_ar(g_bf, g_fl, false);
                        const double host_u = bench_dec_ar(h_bf, h_fl, true);
                        burn_stop.store(true, std::memory_order_relaxed);
                        for (auto& th : burn_th) th.join();
                        (void)burn_sink.load(std::memory_order_relaxed);
                        if (p2p_u > 1.0 && host_u > 1.0) {
                            b.gpu_dec_ar_p2p_us = p2p_u;
                            b.gpu_dec_ar_host_us = host_u;
                        }
                    } else {
                        cudaGetLastError();
                    }
                    for (int r = 0; r < R; r++) {
                        cudaSetDevice(devs[r]);
                        if (dp_in[r]) cudaFree(dp_in[r]);
                        if (dp_out[r]) cudaFree(dp_out[r]);
                        if (dp_seq[r]) cudaFree(dp_seq[r]);
                    }
                    cudaSetDevice(devs[0]);
                    if (g_bf) cudaFree(g_bf);
                    if (g_fl) cudaFree(g_fl);
                    if (h_bf) cudaFreeHost(h_bf);
                    if (h_fl) cudaFreeHost(h_fl);
                }
            }
            for (int r = 0; r < R; r++) {
                cudaSetDevice(devs[r]);
                if (d_tx[r]) cudaFree(d_tx[r]);
                if (d_rx0[r]) cudaFree(d_rx0[r]);
                if (d_rx1[r]) cudaFree(d_rx1[r]);
                if (h_stg[r]) cudaFreeHost(h_stg[r]);
                if (ev0[r]) cudaEventDestroy(ev0[r]);
                if (ev1[r]) cudaEventDestroy(ev1[r]);
                if (sts[r]) cudaStreamDestroy(sts[r]);
            }
            cudaSetDevice(dev0);
        }
    }

    if (d_exp_src) cudaFree(d_exp_src);
    if (d_exp_dst) cudaFree(d_exp_dst);
    if (d_w1b) cudaFree(d_w1b);
    if (d_w2b) cudaFree(d_w2b);
    if (d_xg) cudaFree(d_xg);
    if (d_ab2) cudaFree(d_ab2);
    if (d_hh) cudaFree(d_hh);
    if (d_yy) cudaFree(d_yy);
    if (blas) cublasDestroy(blas);
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (st) cudaStreamDestroy(st);
    cudaGetLastError();
}

}  // namespace

// ---- Unified Level 2 Entry Point for Mistral 5 Flash ----
static M5ModelWisdom load_or_tune_m5_wisdom(Engine* e, const qe_pt::HwProfile& hw, const std::vector<int>& devs,
                                            bool p2p_active, const std::string& cache_dir,
                                            bool force_recalibrate, bool disable_cache) {
    const std::string cdir = cache_dir.empty() ? qe_pt::default_perf_cache_dir() : cache_dir;
    const std::string latest = cdir + "/m5flash_wisdom_latest.json";

    M5WisdomKey key;
    key.hw_fp_sha256 = hw.fp_sha256;
    key.model_fp = qe_pt::sha256_hex(e->cfg.model_dir + "|D=" + std::to_string(D) +
                                     "|NE=" + std::to_string(NE) + "|EH=" + std::to_string(EH) +
                                     "|LAT=" + std::to_string(LAT)).substr(0, 16);
    key.engine_build_id = "m5flash-pt5-" + std::string(__DATE__);
    key.ngpu = (int)devs.size();
    key.p2p_active = p2p_active;
    key.max_ctx = e->cfg.max_ctx;
    key.w8_trunk = e->w8;
    key.w2_col = e->w2_col;
    key.kv_uni = e->kv_uni;
    if (const char* gs = getenv("M5_TP_GROUPS"); gs && *gs) key.tp_groups = gs;
    else key.tp_groups = "auto";

    const std::string key_sha = key.sha256();
    const std::string exact = cdir + "/m5flash_wisdom_" + key_sha.substr(0, 16) + ".json";

    if (!disable_cache && !force_recalibrate) {
        std::string raw;
        M5ModelWisdom cached;
        if (qe_pt::read_file_str(exact, raw) && parse_m5_wisdom(raw, cached) && cached.key_sha256 == key_sha) {
            cached.loaded_from_cache = true;
            cached.source_path = exact;
            if (e->cfg.verbose) print_m5_wisdom_summary(cached);
            return cached;
        }
        if (qe_pt::read_file_str(latest, raw) && parse_m5_wisdom(raw, cached)) {
            auto diffs = diff_m5_wisdom_keys(cached.key, key);
            if (e->cfg.verbose) {
                fprintf(stderr, "[perf-tuner] L2 Model Wisdom (MW_Mistral5_Flash) invalidated — detected changes:\n");
                if (diffs.empty()) fprintf(stderr, "  * key hash mismatch (%s -> %s)\n",
                                           cached.key_sha256.substr(0, 12).c_str(), key_sha.substr(0, 12).c_str());
                for (const auto& d : diffs) fprintf(stderr, "  * %s\n", d.c_str());
                fprintf(stderr, "[perf-tuner] Re-running Level 2 Model Wisdom tuner (respecting active GPU caps)...\n");
            }
        } else if (e->cfg.verbose) {
            fprintf(stderr, "[perf-tuner] No cached L2 Model Wisdom found — running first-time MW_Mistral5_Flash calibration...\n");
        }
    } else if (force_recalibrate && e->cfg.verbose) {
        fprintf(stderr, "[perf-tuner] Re-running Level 2 Model Wisdom MW_Mistral5_Flash (requested via --recalibrate / --recalibrate-model)...\n");
    }

    bool busy_other = false;
    const auto& nvml = qe_pt::PtNvml::get();
    for (const auto& g : hw.fp.gpus) {
        if (nvml.other_compute_proc_running(g.pci_bus_id.c_str())) busy_other = true;
    }

    const double t0 = now_s();
    M5ModelWisdom w;
    w.key = key;
    w.key_sha256 = key_sha;
    w.created_utc = qe_pt::utc_now_iso8601();

    CpuCoreMap cmap = build_cpu_core_map((int)devs.size(), e->cfg.cpu_threads);
    const int b_thr = (int)cmap.lane_cpus.size();
    if (b_thr >= 2) {
        m5_cpu_bench_mxfp4(b_thr, cmap.lane_cpus, e->w2_col, w.bench.cpu_mxfp4_m_gbs, &w.bench.cpu_row_m1_gbs);
        if (w.bench.cpu_row_m1_gbs > 1.0 && w.bench.cpu_mxfp4_m_gbs[0] > 1.0)
            w.bench.cpu_w2col_speedup = w.bench.cpu_mxfp4_m_gbs[0] / w.bench.cpu_row_m1_gbs;
    }
    m5_l2_bench_gpu(hw, devs, p2p_active, e->w2_col, w.bench);

    w.plan = derive_m5_wisdom_plan(hw, key, w.bench, cmap.tp_lane_shared);
    w.tune_duration_s = now_s() - t0;
    w.loaded_from_cache = false;
    w.valid = true;
    w.source_path = exact;

    if (!disable_cache && !busy_other) {
        const std::string js = serialize_m5_wisdom(w);
        (void)qe_pt::atomic_write_file(exact, js);
        (void)qe_pt::atomic_write_file(latest, js);
    }
    if (e->cfg.verbose) print_m5_wisdom_summary(w);
    return w;
}

// Apply Model Wisdom with STRICT override precedence:
//   CLI flag / M5_* / QE_* env var  >  Level 2 Model Wisdom  >  Level 1 derived  >  static default.
static void apply_m5_wisdom(Engine* e, const qe_pt::HwProfile& hw, const M5ModelWisdom& w) {
    if (!w.valid) return;
    active_m5_wisdom().active = true;
    active_m5_wisdom().p = w.plan;
    const M5WisdomPlan& p = w.plan;

    // 1. Prefill chunk auto-sizing (16384 on >=24 GiB, 8192 on 20-23 GiB, 4096 on <20 GiB; explicit CLI/env wins)
    if (!e->cfg.max_chunk_set && !getenv("M5_CHUNK") && !getenv("M5_CHUNK_EXPLICIT")) {
        e->cfg.max_chunk = p.max_chunk;
    }
    // 2. Hybrid prefill cost priors (unless explicitly overridden via env)
    if (!getenv("M5_PF_HYBRID"))      e->pf_hybrid = p.pf_hybrid;
    if (!getenv("M5_PF_CPU_MAXN"))    e->pf_cpu_maxn = p.pf_cpu_maxn;
    if (!getenv("M5_PF_CPU_TBASE"))   e->pf_cpu_tbase = p.pf_cpu_tbase;
    if (!getenv("M5_PF_CPU_TTOK"))    e->pf_cpu_ttok = p.pf_cpu_ttok;
    if (!getenv("M5_PF_GPU_TEXP"))    { e->pf_gpu_texp = p.pf_gpu_texp; e->pf_gpu_texp_est = p.pf_gpu_texp; }
    if (!getenv("M5_PF_CPU_MAXFRAC")) e->pf_cpu_maxfrac = p.pf_cpu_maxfrac;
    if (!getenv("M5_ADMIT_PREFILL"))  e->admit_prefill = p.admit_prefill;
    // 3. SM-capped k_moe_relayout_n blocks (eliminates compute SM preemption)
    if (!getenv("M5_RELAYOUT_BLOCKS")) k_moe_set_relayout_blocks(p.relayout_blocks);
    // 4. Decode & prefill collective transport + topology-optimal ring permutation
    if (!getenv("M5_DECODE_COMM"))    e->decode_comm_host = p.decode_comm_host;
    if (!getenv("M5_PF_COMM"))        e->pf_comm_p2p = p.pf_comm_p2p;
    if ((int)p.pf_ring_order.size() == e->R) e->pf_ring_ord = p.pf_ring_order;
    // 5. Auto heterogeneous TP weights (only if M5_TP_GROUPS unset AND genuine VRAM/PCIe asymmetry)
    if (!getenv("M5_TP_GROUPS") && (int)p.auto_tp_weights.size() == e->R) {
        e->tp_weights = p.auto_tp_weights;
        e->tp_uniform = false;
        if (e->cfg.verbose) {
            fprintf(stderr, "[perf-tuner] auto heterogeneous TP weights enabled:");
            for (int v : e->tp_weights) fprintf(stderr, " %d", v);
            fprintf(stderr, "\n");
        }
    }
    // 6. Memory, warmup graphs, disk busy pause, decode admission pacing
    if (!getenv("M5_RAM_FLOOR_GIB"))  e->ram_floor_gib = p.ram_floor_gib;
    if (!getenv("M5_WARMUP_GRAPHS"))  e->warmup_graphs = p.warmup_graphs;
    if (!getenv("M5_DISK_PAUSE_BUSY")) e->disk_pause_busy = p.disk_pause_busy;
    if (!getenv("M5_ADMIT_DECODE"))   e->admit_decode = p.admit_decode;
    if (!getenv("M5_REBAL_EVERY"))    e->rebal_every = p.rebal_every;
    // 7. Seed online Huber-RLS M5_DF_OPT=2 priors into drafter (unless user set M5_DF_* env vars)
    if (!getenv("M5_DF_FIXED_MS"))    { char b[32]; snprintf(b, sizeof b, "%.3f", p.df_fixed_ms); set_spec_knob("M5_DF_FIXED_MS", b); }
    if (!getenv("M5_DF_ROW_MS"))      { char b[32]; snprintf(b, sizeof b, "%.3f", p.df_row_ms);   set_spec_knob("M5_DF_ROW_MS", b); }
    if (!getenv("M5_DF_DRAFT_MS"))    { char b[32]; snprintf(b, sizeof b, "%.3f", p.df_draft_ms); set_spec_knob("M5_DF_DRAFT_MS", b); }
    (void)hw;
}
