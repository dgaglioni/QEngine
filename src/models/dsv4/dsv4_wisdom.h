#pragma once
// QEngine Performance Tuner — Level 2: Model Wisdom for DeepSeek-V4.1-Flash-1214 (MW_DSV4.1_1214)
// Schema: "qe-wisdom-dsv4-1" (QEngine Performance Tuner Level 2 Model Wisdom)
//
// Pure C++17 (zero CUDA runtime dependency in this header — compiles with both g++ and nvcc so zero-GPU
// multi-rig unit tests can validate every derivation formula across 9+ rig archetypes).

#include "../../common/perf_tuner/hw_profile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace dsv4 {

static constexpr const char* DSV4_WISDOM_SCHEMA = "qe-wisdom-dsv4-1";
static constexpr double DSV4_EXPERT_MB_FP4 = 18.800640; // 3 * 5120 * 2304 * 17 / 32 bytes

struct WisdomKey {
    std::string hw_fp_sha256;
    std::string model_fp;        // checkpoint format + dimensions + shard hash
    std::string engine_build_id; // build_id or binary schema tag
    int nc = 4;
    bool p2p_active = true;
    int max_ctx = 1048576;
    bool kv_packed = true;
    bool engram_ram = false;
    bool ckpt_native = true;
    bool zero_swap_possible = true;

    std::string canonical_string() const {
        std::ostringstream ss;
        ss << "hw=" << hw_fp_sha256 << "|model=" << model_fp << "|build=" << engine_build_id
           << "|nc=" << nc << "|p2p=" << (p2p_active ? 1 : 0) << "|ctx=" << max_ctx
           << "|kvp=" << (kv_packed ? 1 : 0) << "|egram=" << (engram_ram ? 1 : 0)
           << "|native=" << (ckpt_native ? 1 : 0) << "|zswap=" << (zero_swap_possible ? 1 : 0);
        return ss.str();
    }
    std::string sha256() const { return qe_pt::sha256_hex(canonical_string()); }
};

inline std::vector<std::string> diff_wisdom_keys(const WisdomKey& a, const WisdomKey& b) {
    std::vector<std::string> d;
    if (a.hw_fp_sha256 != b.hw_fp_sha256)
        d.push_back("L1 Hardware Profile changed (" + a.hw_fp_sha256.substr(0, 12) + " -> " + b.hw_fp_sha256.substr(0, 12) + ")");
    if (a.model_fp != b.model_fp)
        d.push_back("Model checkpoint changed (" + a.model_fp + " -> " + b.model_fp + ")");
    if (a.engine_build_id != b.engine_build_id)
        d.push_back("Engine binary/build changed (" + a.engine_build_id + " -> " + b.engine_build_id + ")");
    if (a.nc != b.nc)
        d.push_back("GPU count NC changed (" + std::to_string(a.nc) + " -> " + std::to_string(b.nc) + ")");
    if (a.p2p_active != b.p2p_active)
        d.push_back(std::string("P2P mode changed (") + (a.p2p_active ? "P2P ON" : "P2P OFF/hostx") + " -> " + (b.p2p_active ? "P2P ON" : "P2P OFF/hostx") + ")");
    if (a.max_ctx != b.max_ctx)
        d.push_back("Context limit max_ctx changed (" + std::to_string(a.max_ctx) + " -> " + std::to_string(b.max_ctx) + ")");
    if (a.kv_packed != b.kv_packed)
        d.push_back(std::string("KV format changed (") + (a.kv_packed ? "packed4" : "bf16") + " -> " + (b.kv_packed ? "packed4" : "bf16") + ")");
    if (a.engram_ram != b.engram_ram)
        d.push_back(std::string("Engram placement changed (") + (a.engram_ram ? "RAM" : "NVMe") + " -> " + (b.engram_ram ? "RAM" : "NVMe") + ")");
    if (a.zero_swap_possible != b.zero_swap_possible)
        d.push_back(std::string("Host RAM zero-swap eligibility changed (") + (a.zero_swap_possible ? "yes" : "no") + " -> " + (b.zero_swap_possible ? "yes" : "no") + ")");
    return d;
}

// Level 2 empirical micro-benchmark measurements (all in exact us/ms/GB/s; 0 = not measured -> use L1 derivation)
struct WisdomBench {
    double cpu_mxfp4_m_gbs[4] = {0, 0, 0, 0};   // M = 1, 2, 4, 8 real CPU MXFP4 kernel throughput (GB/s)
    double cpu_l3_warm_speedup = 0.0;            // L3-resident vs cold-DDR MXFP4 speedup ratio
    double gpu_deq_fp4_us = 0.0;                 // 1x k_deq_fp4_frag latency (us)
    double gpu_cublas_a_ms = 0.0;                // linear fit: deq+cuBLAS expert time = a + b*m (ms)
    double gpu_cublas_b_ms = 0.0;
    double gpu_fx_a_ms = 0.0;                    // linear fit: fused k_fx_fp4 expert time = a + b*m (ms)
    double gpu_fx_b_ms = 0.0;
    int gpu_fx_fp4_crossover_frag = 0;           // empirical m where fused FRAG beats deq+cuBLAS
    int gpu_fx_fp4_crossover_canon = 0;          // empirical m where fused CANON beats deq+cuBLAS
    double gpu_head_bf16s_us[6] = {};            // k_gemv_bf16s on V/NC for R = 1..6 (us)
    double gpu_head_mma_us[6] = {};              // k_head_mma on V/NC for R = 1..6 (us)
    double gpu_topk_fast_us = 0.0;               // warp-bitonic topk_fast_kernel on V/NC (us)
    double gpu_topk_legacy_us = 0.0;             // legacy shared-mem bitonic topk on V/NC (us)
    double gpu_head_sharded_us = 0.0;            // 4-GPU sharded top-k + tiny gather (us)
    double gpu_head_gather_us = 0.0;             // full-vocab logit gather + single-card top-k (us)
    double gpu_f8_mma_speedup = 0.0;             // geometric mean speedup of k_f8_mma2 vs k_gemv_f8t across 7 dense shapes
    double gpu_hc_r6_sp4_us = 0.0;               // k_hc_fused_r6<true, 4> at R=6 (us)
    double gpu_hc_r6_sp2_us = 0.0;               // k_hc_fused_r6<true, 2> at R=6 (us)
    double gpu_hc_r4_us = 0.0;                   // k_hc_fused_r4 at R=6 (us)
    int gpu_mxfp4_persist_best_mult = 0;         // winning multiplier * sm_count (2, 3, 4, or 6)
    int gpu_markov8_best_mult = 0;               // winning multiplier * sm_count (4, 6, or 8)
    double gpu_hsred_push_us = 0.0;              // SM-posted k_push_fp32 hsred (us)
    double gpu_hsred_pull_us = 0.0;              // peer-read k_add4 hsred (us)
    int gpu_hsred_best_nch = 0;                  // winning chunk count for hsred (4, 6, 8, 12)
    double gpu_shared_vs_routed_ratio = 0.0;     // 1x FP8 shared expert GPU time / 1x MXFP4 routed expert GPU time
    double est_draft_plus_head_ms = 0.0;         // measured/modeled DSpark draft + LM-head window (ms)
};

// Complete Level 2 Derived Engine Plan (covers ALL 28+ hardware-dependent DSV4.1 parameters!)
struct WisdomPlan {
    // 1. Prefill Cost Model (IlvModel)
    double ilv_lbw_bpms = 25.0e6;
    double ilv_dq_ms = 0.115;
    double ilv_comp_a_ms = 0.22;
    double ilv_comp_b_ms = 0.00065;
    double ilv_fx_a_ms = 0.04;
    double ilv_fx_b_ms = 0.0024;
    int fx_fp4_max_frag = 80;
    int fx_fp4_max_canon = 48;

    // 2. Interactive & Long Prefill Scheduling
    int small_prefill = 96;
    int chunk = 16384;
    int cpu_minn = 128;
    int cpu_pf_max_rows = 8;
    double cpu_pf_bw_gbs = 95.0;
    double m_eff[4] = {1.0, 0.88, 0.66, 0.36};   // row buckets: <=2, <=4, <=8, >8
    int pfx_min = 32;
    int pfx_nmax = 6144;
    int pfx_max = 64;
    int pfas_min = 512;
    int pfwob_min = 2048;
    int xqh_push_min = 4096;
    int idxsr_mint = 3072;
    int idx_ksplit_target_ctas = 384;

    // 3. Multi-GPU Collectives & Link Balance
    bool xring_host = false;
    bool hsred_push = true;
    int hsred_nch = 6;
    double hsum_tail = 0.12;
    int hsum_tmaxn = 4096;
    float owner_sh_load = 1.88f / 14.0f;
    double pcie_bal_thresh = 1.80;
    double link_asym_min = 1.15;

    // 4. Decode Kernels, Head & Sampling
    int head_mma_min_r = 5;
    bool head_mma_draft = true;
    bool use_fast_topk = true;
    bool use_sharded_head = true;
    bool use_f8_mma = true;
    int hc_r6_sp = 4;                            // 4 = SP=4, 2 = SP=2, 0 = fallback r4
    int mxfp4_persist_mult = 4;                  // * sm_count
    int markov8_grid_mult = 6;                   // * sm_count

    // 5. CUDA Graph Cache Working Set (replaces hardcoded MAX_MRG=32)
    int max_mrg = 32;

    // 6. Dynamic Tier & Churn Control
    float dyn_margin = 1.5f;
    bool dual_ema = false;
    int st_min = 2;
    int st_max = 12;

    // 7. CPU Lane & L3 Prefetch
    int cpu_threads = 0;                         // 0 = topology auto
    int cpu_spin_us = 8000;                      // 0 when tp_lane_shared!
    int enq_spin_us = 0;
    int l3_cap_mb = 120;
    int prefetch = 6;
    int pf_early = 4;
    bool early_mr = true;
    bool bar_touch = true;

    // 8. Engram I/O & Async Server
    int eg_uring_threads = 8;
    int eg_uring_qd = 128;
    int eg_uring_cap = 16;
    bool async_feed = true;
};

struct ModelWisdom {
    std::string schema = DSV4_WISDOM_SCHEMA;
    std::string created_utc;
    double tune_duration_s = 0.0;
    std::string key_sha256;
    WisdomKey key;
    WisdomBench bench;
    WisdomPlan plan;
    bool loaded_from_cache = false;
    bool valid = false;
    std::string source_path;
};

// Shared runtime handle to active Model Wisdom (read by kernel/scheduler headers when env vars are unset)
struct ActiveWisdomKnobs {
    bool active = false;
    WisdomPlan p;
};
inline ActiveWisdomKnobs& active_wisdom() {
    static ActiveWisdomKnobs w;
    return w;
}

// ---- Physics-Grounded L1 + L2 -> WisdomPlan Derivation Engine ----
// Works cleanly on ANY rig (3090, 4090, 5090, 6000 Pro, mixed VRAM/PCIe, P2P & non-P2P, Ryzen, Intel P+E, 1P/2P EPYC/Xeon).
inline WisdomPlan derive_dsv4_wisdom_plan(const qe_pt::HwProfile& hw, const WisdomKey& key, const WisdomBench& b,
                                          bool tp_lane_shared = false, long long min_card_vram_mib = 0,
                                          long long free_vram_after_pool_mib = 1024) {
    WisdomPlan p;

    // Extract aggregate L1 hardware quantities safely
    int min_sm = 82;
    int sm_major = 8, sm_minor = 6;
    long long vram_min_mib = min_card_vram_mib;
    double mean_hbm_gbs = 800.0;
    double mean_bf16_tflops = 120.0;
    if (!hw.fp.gpus.empty()) {
        min_sm = 100000;
        if (vram_min_mib <= 0) vram_min_mib = 1LL << 60;
        for (const auto& g : hw.fp.gpus) {
            if (g.sm_count > 0) min_sm = std::min(min_sm, g.sm_count);
            if (min_card_vram_mib <= 0 && g.vram_total_mib > 0) vram_min_mib = std::min(vram_min_mib, g.vram_total_mib);
        }
        if (min_sm == 100000) min_sm = 82;
        if (vram_min_mib == (1LL << 60)) vram_min_mib = 24576;
        sm_major = hw.fp.gpus[0].sm_major;
        sm_minor = hw.fp.gpus[0].sm_minor;
    } else if (vram_min_mib <= 0) {
        vram_min_mib = 24576;
    }
    if (!hw.gpus.empty()) {
        double sh = 0.0, st = 0.0;
        int nh = 0, nt = 0;
        for (const auto& gm : hw.gpus) {
            if (gm.hbm_copy_gbs > 10.0) { sh += gm.hbm_copy_gbs; nh++; }
            if (gm.tc_bf16_tflops > 1.0) { st += gm.tc_bf16_tflops; nt++; }
        }
        if (nh > 0) mean_hbm_gbs = sh / (double)nh;
        if (nt > 0) mean_bf16_tflops = st / (double)nt;
    }
    // Contended H2D PCIe bandwidth (mean across cards)
    double mean_h2d_loaded = 14.0;
    double mean_h2d_idle = 20.0;
    if (!hw.interconnect.pcie_h2d_simul_loaded_gbs.empty()) {
        double s = 0.0; int cnt = 0;
        for (double v : hw.interconnect.pcie_h2d_simul_loaded_gbs) if (v > 0.5) { s += v; cnt++; }
        if (cnt > 0) mean_h2d_loaded = s / (double)cnt;
    }
    if (!hw.interconnect.pcie_h2d_simul_idle_gbs.empty()) {
        double s = 0.0; int cnt = 0;
        for (double v : hw.interconnect.pcie_h2d_simul_idle_gbs) if (v > 0.5) { s += v; cnt++; }
        if (cnt > 0) mean_h2d_idle = s / (double)cnt;
    }
    const double dram_peak = hw.cpu.dram_peak_gbs > 5.0 ? hw.cpu.dram_peak_gbs : 90.0;
    const double dram_full = hw.cpu.dram_full_lane_gbs > 5.0 ? hw.cpu.dram_full_lane_gbs : dram_peak;
    const double hbm_scale = std::clamp(800.0 / std::max(150.0, mean_hbm_gbs), 0.25, 4.0);
    const double tc_scale  = std::clamp(120.0 / std::max(20.0, mean_bf16_tflops), 0.15, 5.0);

    // ---- 1. Prefill Cost Model (IlvModel) ----
    // Use real L1 idle/loaded PCIe H2D link speed (busy prefill sits ~1.25x loaded or ~0.95x simul_idle)
    const double est_link_gbs = std::clamp(std::max(mean_h2d_idle * 0.95, mean_h2d_loaded * 1.25), 4.0, 64.0);
    p.ilv_lbw_bpms = est_link_gbs * 1.0e6;
    p.ilv_dq_ms = (b.gpu_deq_fp4_us > 1.0) ? (3.0 * b.gpu_deq_fp4_us / 1000.0) : (0.115 * hbm_scale);
    p.ilv_comp_a_ms = (b.gpu_cublas_a_ms > 0.005) ? b.gpu_cublas_a_ms : (0.22 * hbm_scale);
    p.ilv_comp_b_ms = (b.gpu_cublas_b_ms > 1e-6)  ? b.gpu_cublas_b_ms : (0.00065 * tc_scale);
    p.ilv_fx_a_ms   = (b.gpu_fx_a_ms > 0.002)     ? b.gpu_fx_a_ms     : (0.04 * hbm_scale);
    p.ilv_fx_b_ms   = (b.gpu_fx_b_ms > 1e-6)      ? b.gpu_fx_b_ms     : (0.0024 * tc_scale);

    if (b.gpu_fx_fp4_crossover_frag >= 8) {
        p.fx_fp4_max_frag = std::clamp(b.gpu_fx_fp4_crossover_frag, 16, 256);
    } else if (p.ilv_fx_b_ms > p.ilv_comp_b_ms + 1e-6 && p.ilv_comp_a_ms > p.ilv_fx_a_ms) {
        // Solve a_fx + b_fx*m = a_cb + b_cb*m
        int xover = (int)std::llround((p.ilv_comp_a_ms - p.ilv_fx_a_ms) / (p.ilv_fx_b_ms - p.ilv_comp_b_ms));
        p.fx_fp4_max_frag = std::clamp(xover, 24, 192);
    } else {
        p.fx_fp4_max_frag = 80;
    }
    p.fx_fp4_max_canon = (b.gpu_fx_fp4_crossover_canon >= 8)
                             ? std::clamp(b.gpu_fx_fp4_crossover_canon, 16, p.fx_fp4_max_frag)
                             : std::clamp((p.fx_fp4_max_frag * 6) / 10, 16, p.fx_fp4_max_frag);

    // ---- 2. Interactive & Long Prefill Scheduling ----
    // VRAM-aware chunk sizing: <18 GiB -> 4096, <20 GiB -> 8192, >=20 GiB -> 16384, >=48 GiB -> 16384 (keeps latency crisp)
    if (vram_min_mib < 18000) p.chunk = 4096;
    else if (vram_min_mib < 20000) p.chunk = 8192;
    else p.chunk = 16384;

    // CPU MXFP4 multi-row efficiency curve from L2 sweep (falls back to AVX2/AVX-512 physics)
    const bool has_avx512 = (hw.fp.isa_flags.find("avx512") != std::string::npos);
    const bool has_avx2   = (hw.fp.isa_flags.find("avx2") != std::string::npos);
    if (b.cpu_mxfp4_m_gbs[0] > 5.0 && b.cpu_mxfp4_m_gbs[1] > 5.0 &&
        b.cpu_mxfp4_m_gbs[2] > 5.0 && b.cpu_mxfp4_m_gbs[3] > 5.0) {
        const double g1 = b.cpu_mxfp4_m_gbs[0];
        p.m_eff[0] = 1.0;
        p.m_eff[1] = std::clamp(b.cpu_mxfp4_m_gbs[1] / g1, 0.50, 1.05);
        p.m_eff[2] = std::clamp(b.cpu_mxfp4_m_gbs[2] / g1, 0.35, 0.98);
        p.m_eff[3] = std::clamp(b.cpu_mxfp4_m_gbs[3] / g1, 0.20, 0.85);
        // Overlapped CPU prefill BW under concurrent GPU H2D DMA is ~85-95% of unloaded single-row kernel BW
        p.cpu_pf_bw_gbs = std::clamp(g1 * 0.92, 20.0, 350.0);
    } else {
        if (has_avx512) {
            p.m_eff[0] = 1.0; p.m_eff[1] = 0.92; p.m_eff[2] = 0.74; p.m_eff[3] = 0.44;
        } else if (has_avx2) {
            p.m_eff[0] = 1.0; p.m_eff[1] = 0.88; p.m_eff[2] = 0.66; p.m_eff[3] = 0.36;
        } else {
            p.m_eff[0] = 1.0; p.m_eff[1] = 0.65; p.m_eff[2] = 0.40; p.m_eff[3] = 0.22;
        }
        const double scale = key.ckpt_native ? (has_avx512 ? 0.98 : has_avx2 ? 0.95 : 0.35) : 0.65;
        p.cpu_pf_bw_gbs = std::clamp(dram_peak * scale, 20.0, 350.0);
    }
    // Disable CPU prefill assist on pre-AVX2 scalar or tiny-CPU rigs; scale max rows with CPU/PCIe ratio
    const bool multi_nop2p = (key.nc >= 2 && !key.p2p_active);
    if (!has_avx2 || hw.fp.cpu_physical < 6) {
        p.cpu_pf_max_rows = 0;
        p.cpu_minn = 1 << 20;
    } else {
        const double cpu_vs_gpu_io = p.cpu_pf_bw_gbs / std::max(8.0, est_link_gbs * (double)std::max(1, key.nc));
        p.cpu_pf_max_rows = (cpu_vs_gpu_io >= 1.8) ? 10 : (cpu_vs_gpu_io >= 0.7 ? 8 : 4);
        p.cpu_minn = key.ckpt_native ? (multi_nop2p ? 96 : 128) : 512;
    }
    // Small interactive prefill cutoff: larger when PCIe is slow (bigger borrow+PCIe cliff) or multi-GPU non-P2P, smaller when huge VRAM/fast PCIe
    if (vram_min_mib >= 48000 && est_link_gbs >= 24.0) p.small_prefill = 64;
    else if (multi_nop2p || est_link_gbs < 14.0)        p.small_prefill = 128;
    else                                                p.small_prefill = 96;

    p.pfx_min = (est_link_gbs >= 28.0) ? 24 : 32;
    p.pfx_nmax = (vram_min_mib < 20000) ? 4096 : 6144;
    p.pfx_max = (vram_min_mib >= 40000) ? 96 : 64;
    p.pfas_min = multi_nop2p ? 1024 : 512;
    p.pfwob_min = multi_nop2p ? 4096 : 2048;
    p.xqh_push_min = multi_nop2p ? 2048 : 4096;
    p.idxsr_mint = (min_sm >= 120) ? 4096 : 3072;
    // Scale 2D prefill indexer key-split target CTAs directly with SM count (4.5x sm_count -> ~384 on 82-SM 3090, ~768 on 170-SM 5090)
    p.idx_ksplit_target_ctas = std::clamp((int)std::llround((double)min_sm * 4.68), 192, 1024);

    // ---- 3. Multi-GPU Collectives & Link Balance (Dramatically P2P-Aware; zero-overhead local no-ops on NC == 1!) ----
    if (key.nc <= 1) {
        p.xring_host = false;
        p.hsred_push = false;
        p.hsred_nch = 6;
        p.hsum_tail = 0.0;
        p.hsum_tmaxn = 2048;
    } else if (!key.p2p_active) {
        p.xring_host = true;
        p.hsred_push = false;
        p.hsred_nch = 8;
        p.hsum_tail = 0.0; // host-staged non-P2P prefers clean dense sums
        p.hsum_tmaxn = 2048;
    } else {
        // Keep VRAM P2P decode ring unless pinned host ring is >2x faster under LIVE DDR load (preserves DDR BW for CPU lane!)
        if (hw.interconnect.ring_p2p_loaded_us > 1.0 && hw.interconnect.ring_host_loaded_us > 1.0 &&
            hw.interconnect.ring_host_loaded_us < hw.interconnect.ring_p2p_loaded_us * 0.50) {
            p.xring_host = true;
        } else {
            p.xring_host = false;
        }
        // SM-posted hsred push vs peer-read pull
        if (b.gpu_hsred_push_us > 1.0 && b.gpu_hsred_pull_us > 1.0) {
            p.hsred_push = (b.gpu_hsred_push_us <= b.gpu_hsred_pull_us * 0.98);
        } else if (hw.interconnect.p2p_sm_push_mean_gbs > 1.0 && hw.interconnect.p2p_sm_pull_mean_gbs > 1.0) {
            p.hsred_push = (hw.interconnect.p2p_sm_push_mean_gbs >= hw.interconnect.p2p_sm_pull_mean_gbs * 1.05);
        } else {
            p.hsred_push = true;
        }
        p.hsred_nch = (b.gpu_hsred_best_nch >= 2) ? std::clamp(b.gpu_hsred_best_nch, 2, 32) : (p.hsred_push ? 6 : 8);
        p.hsum_tail = 0.12;
        p.hsum_tmaxn = 4096;
    }
    // Owner shared-expert placement load: real shared/routed ratio divided by ~14 active routed experts/pass (R=2..6)
    const double sh_ratio = (b.gpu_shared_vs_routed_ratio > 0.5 && b.gpu_shared_vs_routed_ratio < 5.0)
                                ? b.gpu_shared_vs_routed_ratio : 1.88;
    p.owner_sh_load = (float)std::clamp(sh_ratio / 14.0, 0.05, 0.35);
    // Genuine hardware link asymmetry threshold (guards against Pitfall #3 on shared-NBIO Gen4 x16 while catching x16+x4/Gen3)
    p.pcie_bal_thresh = 1.80;
    p.link_asym_min = 1.15;

    // ---- 4. Decode Kernels, Head & Sampling ----
    // Empirical head MMA crossover (R = 1..6)
    int best_min_r = 5;
    bool have_head_bench = (b.gpu_head_bf16s_us[0] > 1.0 && b.gpu_head_mma_us[1] > 1.0);
    if (have_head_bench) {
        best_min_r = 7; // default off unless MMA wins at some R in 2..6
        for (int r = 2; r <= 6; r++) {
            if (b.gpu_head_mma_us[r - 1] > 0.5 && b.gpu_head_bf16s_us[r - 1] > 0.5 &&
                b.gpu_head_mma_us[r - 1] < b.gpu_head_bf16s_us[r - 1] * 0.98) {
                best_min_r = r;
                break;
            }
        }
        p.head_mma_draft = (b.gpu_head_mma_us[4] <= b.gpu_head_bf16s_us[4] * 1.02);
    } else {
        // Newer Ada/Hopper/Blackwell GPUs with higher BF16 TC/HBM ratio hit MMA crossover earlier
        best_min_r = (sm_major >= 9 || (sm_major == 8 && sm_minor >= 9)) ? 4 : 5;
        p.head_mma_draft = true;
    }
    p.head_mma_min_r = std::clamp(best_min_r, 2, 7);
    p.use_fast_topk = (b.gpu_topk_fast_us > 0.1 && b.gpu_topk_legacy_us > 0.1)
                          ? (b.gpu_topk_fast_us <= b.gpu_topk_legacy_us * 1.02) : true;
    p.use_sharded_head = (key.nc >= 2) &&
                         ((b.gpu_head_sharded_us > 0.1 && b.gpu_head_gather_us > 0.1)
                              ? (b.gpu_head_sharded_us <= b.gpu_head_gather_us * 1.02) : true);
    p.use_f8_mma = (b.gpu_f8_mma_speedup > 0.1) ? (b.gpu_f8_mma_speedup >= 1.00) : true;

    if (b.gpu_hc_r6_sp4_us > 0.1 && b.gpu_hc_r6_sp2_us > 0.1 && b.gpu_hc_r4_us > 0.1) {
        if (b.gpu_hc_r6_sp4_us <= b.gpu_hc_r6_sp2_us && b.gpu_hc_r6_sp4_us <= b.gpu_hc_r4_us) p.hc_r6_sp = 4;
        else if (b.gpu_hc_r6_sp2_us <= b.gpu_hc_r4_us) p.hc_r6_sp = 2;
        else p.hc_r6_sp = 0;
    } else {
        p.hc_r6_sp = (min_sm >= 48) ? 4 : (min_sm >= 24 ? 2 : 0);
    }
    p.mxfp4_persist_mult = (b.gpu_mxfp4_persist_best_mult >= 2) ? std::clamp(b.gpu_mxfp4_persist_best_mult, 2, 8) : 4;
    p.markov8_grid_mult  = (b.gpu_markov8_best_mult >= 2)       ? std::clamp(b.gpu_markov8_best_mult, 2, 10) : 6;

    // ---- 5. Dynamic CUDA Graph Cache Working Set (`max_mrg`) ----
    // 6 verify lengths (R=1..6) x 2 parities (odd={0,1}) = 12 graphs per tcap1 bucket.
    // Short + medium (<=511, <=3071) = 24 active entries -> minimum 32 to avoid LRU thrashing!
    // Long contexts (>=1M) add 1-2 extra tcap buckets; scale up to 48-64 when VRAM headroom permits, clamp down on tight cards.
    const int buckets = (key.max_ctx >= 1048576) ? 3 : 2;
    const int desired_mrg = std::max(32, buckets * 12 + 8); // 32 or 44
    // Each graph exec across 40 layers takes ~6-10 MB/card; never consume >30% of free VRAM headroom!
    const int vram_cap_mrg = (free_vram_after_pool_mib > 256)
                                 ? (int)((free_vram_after_pool_mib * 30 / 100) / 8)
                                 : (vram_min_mib >= 20000 ? 32 : 24);
    if (vram_min_mib < 18000) p.max_mrg = std::clamp(vram_cap_mrg, 16, 28);
    else if (vram_min_mib >= 40000) p.max_mrg = std::clamp(std::max(desired_mrg, 48), 32, 64);
    else p.max_mrg = std::clamp(std::min(desired_mrg, std::max(32, vram_cap_mrg)), 24, 48);

    // ---- 6. Dynamic Tier & Churn Control ----
    // When PCIe H2D is a larger fraction of host DRAM BW, H2D churn steals more DDR4 BW from CPU lane -> raise dyn_margin!
    const double h2d_dram_ratio = (mean_h2d_loaded * (double)std::max(1, key.nc)) / std::max(20.0, dram_full);
    if (key.zero_swap_possible) {
        p.dual_ema = false;
        p.dyn_margin = (h2d_dram_ratio >= 0.35) ? 1.5f : (h2d_dram_ratio >= 0.20 ? 1.25f : 1.0f);
    } else {
        p.dual_ema = false;
        p.dyn_margin = 1.0f;
    }
    p.st_min = 2;
    p.st_max = (est_link_gbs >= 24.0) ? 16 : 12;

    // ---- 7. CPU Lane & L3 Prefetch ----
    // Optimal lane thread count: respect server cap (32 on 1P, 48 on 2P+) and L1 DRAM saturation
    const int os_res = (hw.fp.cpu_ecores >= 2) ? 0 : (hw.fp.cpu_physical >= 28 ? 4 : hw.fp.cpu_physical >= 12 ? 2 : 1);
    const int avail_p = std::max(1, hw.fp.cpu_pcores - os_res - 1); // reserve 1 enq core when abundant
    const int srv_cap = (hw.fp.numa_nodes >= 2) ? 48 : 32;
    p.cpu_threads = std::min(avail_p, srv_cap);
    // Spin window: strictly 0 on shared TP+lane cores; otherwise ~1.6x (draft + head) gap so Layer 0 wakes with 0 futex stall!
    if (tp_lane_shared || hw.fp.cpu_physical <= 8) {
        p.cpu_spin_us = 0;
    } else {
        const double gap_ms = (b.est_draft_plus_head_ms > 0.5) ? b.est_draft_plus_head_ms : (4.8 * hbm_scale);
        p.cpu_spin_us = std::clamp((int)std::llround(gap_ms * 1650.0), 3000, 15000);
    }
    p.enq_spin_us = 0; // Common Pitfall #38: never spin enqueue thread on os_cpus

    // L3 prefetch budget (~75% of effective physical L3, clamped to sane bounds; 18.80 MB per MXFP4 expert)
    const int l3_mb = std::max(16, hw.cpu.l3_effective_mib > 0 ? hw.cpu.l3_effective_mib : 64);
    p.l3_cap_mb = std::clamp((l3_mb * 75) / 100, 16, 512);
    const int exp_in_l3 = std::max(1, p.l3_cap_mb / (int)std::ceil(DSV4_EXPERT_MB_FP4));
    if (b.cpu_l3_warm_speedup > 0.1 && b.cpu_l3_warm_speedup < 1.10) {
        // L3 barely helps on this CPU -> minimize prefetch traffic
        p.prefetch = 2; p.pf_early = 1; p.early_mr = false;
    } else {
        p.prefetch = std::clamp(exp_in_l3, 2, 8);
        p.pf_early = std::clamp((exp_in_l3 * 2) / 3, 1, 6);
        p.early_mr = (l3_mb >= 64);
    }
    p.bar_touch = true;

    // ---- 8. Engram Storage & Async Server ----
    p.eg_uring_threads = std::clamp(hw.storage.optimal_uring_threads > 0 ? hw.storage.optimal_uring_threads : 8, 2, 12);
    p.eg_uring_qd      = std::clamp(hw.storage.optimal_uring_qd > 0 ? hw.storage.optimal_uring_qd : 128, 16, 256);
    p.eg_uring_cap     = (hw.storage.rand4k_qd1_lat_us > 150.0) ? 8 : 16; // tighter batch cap on slow SSDs
    p.async_feed       = (hw.fp.cpu_logical >= 4);

    return p;
}

// ---- JSON Serialization & Deserialization (qe-wisdom-dsv4-1) ----
inline std::string serialize_dsv4_wisdom(const ModelWisdom& w) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(4);
    ss << "{\n";
    ss << "  \"schema\": \"" << qe_pt::json_esc(w.schema) << "\",\n";
    ss << "  \"created_utc\": \"" << qe_pt::json_esc(w.created_utc) << "\",\n";
    ss << "  \"tune_duration_s\": " << w.tune_duration_s << ",\n";
    ss << "  \"key_sha256\": \"" << qe_pt::json_esc(w.key_sha256) << "\",\n";
    ss << "  \"key\": {\n";
    ss << "    \"hw_fp_sha256\": \"" << qe_pt::json_esc(w.key.hw_fp_sha256) << "\",\n";
    ss << "    \"model_fp\": \"" << qe_pt::json_esc(w.key.model_fp) << "\",\n";
    ss << "    \"engine_build_id\": \"" << qe_pt::json_esc(w.key.engine_build_id) << "\",\n";
    ss << "    \"nc\": " << w.key.nc << ",\n";
    ss << "    \"p2p_active\": " << (w.key.p2p_active ? "true" : "false") << ",\n";
    ss << "    \"max_ctx\": " << w.key.max_ctx << ",\n";
    ss << "    \"kv_packed\": " << (w.key.kv_packed ? "true" : "false") << ",\n";
    ss << "    \"engram_ram\": " << (w.key.engram_ram ? "true" : "false") << ",\n";
    ss << "    \"ckpt_native\": " << (w.key.ckpt_native ? "true" : "false") << ",\n";
    ss << "    \"zero_swap_possible\": " << (w.key.zero_swap_possible ? "true" : "false") << "\n";
    ss << "  },\n";
    const auto& b = w.bench;
    ss << "  \"bench\": {\n";
    ss << "    \"cpu_mxfp4_m_gbs\": [" << b.cpu_mxfp4_m_gbs[0] << ", " << b.cpu_mxfp4_m_gbs[1] << ", " << b.cpu_mxfp4_m_gbs[2] << ", " << b.cpu_mxfp4_m_gbs[3] << "],\n";
    ss << "    \"cpu_l3_warm_speedup\": " << b.cpu_l3_warm_speedup << ",\n";
    ss << "    \"gpu_deq_fp4_us\": " << b.gpu_deq_fp4_us << ",\n";
    ss << "    \"gpu_cublas_a_ms\": " << b.gpu_cublas_a_ms << ", \"gpu_cublas_b_ms\": " << b.gpu_cublas_b_ms << ",\n";
    ss << "    \"gpu_fx_a_ms\": " << b.gpu_fx_a_ms << ", \"gpu_fx_b_ms\": " << b.gpu_fx_b_ms << ",\n";
    ss << "    \"gpu_fx_fp4_crossover_frag\": " << b.gpu_fx_fp4_crossover_frag << ", \"gpu_fx_fp4_crossover_canon\": " << b.gpu_fx_fp4_crossover_canon << ",\n";
    ss << "    \"gpu_head_bf16s_us\": [" << b.gpu_head_bf16s_us[0] << ", " << b.gpu_head_bf16s_us[1] << ", " << b.gpu_head_bf16s_us[2] << ", " << b.gpu_head_bf16s_us[3] << ", " << b.gpu_head_bf16s_us[4] << ", " << b.gpu_head_bf16s_us[5] << "],\n";
    ss << "    \"gpu_head_mma_us\": [" << b.gpu_head_mma_us[0] << ", " << b.gpu_head_mma_us[1] << ", " << b.gpu_head_mma_us[2] << ", " << b.gpu_head_mma_us[3] << ", " << b.gpu_head_mma_us[4] << ", " << b.gpu_head_mma_us[5] << "],\n";
    ss << "    \"gpu_topk_fast_us\": " << b.gpu_topk_fast_us << ", \"gpu_topk_legacy_us\": " << b.gpu_topk_legacy_us << ",\n";
    ss << "    \"gpu_head_sharded_us\": " << b.gpu_head_sharded_us << ", \"gpu_head_gather_us\": " << b.gpu_head_gather_us << ",\n";
    ss << "    \"gpu_f8_mma_speedup\": " << b.gpu_f8_mma_speedup << ",\n";
    ss << "    \"gpu_hc_r6_sp4_us\": " << b.gpu_hc_r6_sp4_us << ", \"gpu_hc_r6_sp2_us\": " << b.gpu_hc_r6_sp2_us << ", \"gpu_hc_r4_us\": " << b.gpu_hc_r4_us << ",\n";
    ss << "    \"gpu_mxfp4_persist_best_mult\": " << b.gpu_mxfp4_persist_best_mult << ", \"gpu_markov8_best_mult\": " << b.gpu_markov8_best_mult << ",\n";
    ss << "    \"gpu_hsred_push_us\": " << b.gpu_hsred_push_us << ", \"gpu_hsred_pull_us\": " << b.gpu_hsred_pull_us << ", \"gpu_hsred_best_nch\": " << b.gpu_hsred_best_nch << ",\n";
    ss << "    \"gpu_shared_vs_routed_ratio\": " << b.gpu_shared_vs_routed_ratio << ", \"est_draft_plus_head_ms\": " << b.est_draft_plus_head_ms << "\n";
    ss << "  },\n";
    const auto& p = w.plan;
    ss << "  \"plan\": {\n";
    ss << "    \"ilv_lbw_bpms\": " << p.ilv_lbw_bpms << ", \"ilv_dq_ms\": " << p.ilv_dq_ms << ",\n";
    ss << "    \"ilv_comp_a_ms\": " << p.ilv_comp_a_ms << ", \"ilv_comp_b_ms\": " << p.ilv_comp_b_ms << ",\n";
    ss << "    \"ilv_fx_a_ms\": " << p.ilv_fx_a_ms << ", \"ilv_fx_b_ms\": " << p.ilv_fx_b_ms << ",\n";
    ss << "    \"fx_fp4_max_frag\": " << p.fx_fp4_max_frag << ", \"fx_fp4_max_canon\": " << p.fx_fp4_max_canon << ",\n";
    ss << "    \"small_prefill\": " << p.small_prefill << ", \"chunk\": " << p.chunk << ", \"cpu_minn\": " << p.cpu_minn << ",\n";
    ss << "    \"cpu_pf_max_rows\": " << p.cpu_pf_max_rows << ", \"cpu_pf_bw_gbs\": " << p.cpu_pf_bw_gbs << ",\n";
    ss << "    \"m_eff\": [" << p.m_eff[0] << ", " << p.m_eff[1] << ", " << p.m_eff[2] << ", " << p.m_eff[3] << "],\n";
    ss << "    \"pfx_min\": " << p.pfx_min << ", \"pfx_nmax\": " << p.pfx_nmax << ", \"pfx_max\": " << p.pfx_max << ",\n";
    ss << "    \"pfas_min\": " << p.pfas_min << ", \"pfwob_min\": " << p.pfwob_min << ", \"xqh_push_min\": " << p.xqh_push_min << ",\n";
    ss << "    \"idxsr_mint\": " << p.idxsr_mint << ", \"idx_ksplit_target_ctas\": " << p.idx_ksplit_target_ctas << ",\n";
    ss << "    \"xring_host\": " << (p.xring_host ? "true" : "false") << ", \"hsred_push\": " << (p.hsred_push ? "true" : "false") << ", \"hsred_nch\": " << p.hsred_nch << ",\n";
    ss << "    \"hsum_tail\": " << p.hsum_tail << ", \"hsum_tmaxn\": " << p.hsum_tmaxn << ", \"owner_sh_load\": " << p.owner_sh_load << ",\n";
    ss << "    \"pcie_bal_thresh\": " << p.pcie_bal_thresh << ", \"link_asym_min\": " << p.link_asym_min << ",\n";
    ss << "    \"head_mma_min_r\": " << p.head_mma_min_r << ", \"head_mma_draft\": " << (p.head_mma_draft ? "true" : "false") << ",\n";
    ss << "    \"use_fast_topk\": " << (p.use_fast_topk ? "true" : "false") << ", \"use_sharded_head\": " << (p.use_sharded_head ? "true" : "false") << ",\n";
    ss << "    \"use_f8_mma\": " << (p.use_f8_mma ? "true" : "false") << ", \"hc_r6_sp\": " << p.hc_r6_sp << ",\n";
    ss << "    \"mxfp4_persist_mult\": " << p.mxfp4_persist_mult << ", \"markov8_grid_mult\": " << p.markov8_grid_mult << ",\n";
    ss << "    \"max_mrg\": " << p.max_mrg << ", \"dyn_margin\": " << p.dyn_margin << ", \"dual_ema\": " << (p.dual_ema ? "true" : "false") << ",\n";
    ss << "    \"st_min\": " << p.st_min << ", \"st_max\": " << p.st_max << ",\n";
    ss << "    \"cpu_threads\": " << p.cpu_threads << ", \"cpu_spin_us\": " << p.cpu_spin_us << ", \"enq_spin_us\": " << p.enq_spin_us << ",\n";
    ss << "    \"l3_cap_mb\": " << p.l3_cap_mb << ", \"prefetch\": " << p.prefetch << ", \"pf_early\": " << p.pf_early << ",\n";
    ss << "    \"early_mr\": " << (p.early_mr ? "true" : "false") << ", \"bar_touch\": " << (p.bar_touch ? "true" : "false") << ",\n";
    ss << "    \"eg_uring_threads\": " << p.eg_uring_threads << ", \"eg_uring_qd\": " << p.eg_uring_qd << ", \"eg_uring_cap\": " << p.eg_uring_cap << ",\n";
    ss << "    \"async_feed\": " << (p.async_feed ? "true" : "false") << "\n";
    ss << "  }\n}\n";
    return ss.str();
}

inline bool parse_dsv4_wisdom(const std::string& raw, ModelWisdom& w) {
    try {
        Json j = Json::parse(raw);
        if (!j.has("schema") || j["schema"].str != DSV4_WISDOM_SCHEMA) return false;
        auto sget = [](const Json& o, const char* k, const std::string& def = "") { return o.has(k) ? o[k].str : def; };
        auto iget = [](const Json& o, const char* k, long long def = 0) { return o.has(k) ? o[k].i() : def; };
        auto dget = [](const Json& o, const char* k, double def = 0.0) { return o.has(k) ? o[k].f() : def; };
        auto bget = [](const Json& o, const char* k, bool def = false) { return o.has(k) ? o[k].b : def; };
        w = ModelWisdom{};
        w.schema = sget(j, "schema", DSV4_WISDOM_SCHEMA);
        w.created_utc = sget(j, "created_utc");
        w.tune_duration_s = dget(j, "tune_duration_s");
        w.key_sha256 = sget(j, "key_sha256");

        const Json& jk = j["key"];
        w.key.hw_fp_sha256 = sget(jk, "hw_fp_sha256");
        w.key.model_fp = sget(jk, "model_fp");
        w.key.engine_build_id = sget(jk, "engine_build_id");
        w.key.nc = (int)iget(jk, "nc", 4);
        w.key.p2p_active = bget(jk, "p2p_active", true);
        w.key.max_ctx = (int)iget(jk, "max_ctx", 1048576);
        w.key.kv_packed = bget(jk, "kv_packed", true);
        w.key.engram_ram = bget(jk, "engram_ram", false);
        w.key.ckpt_native = bget(jk, "ckpt_native", true);
        w.key.zero_swap_possible = bget(jk, "zero_swap_possible", true);

        const Json& jb = j["bench"];
        if (jb.has("cpu_mxfp4_m_gbs") && jb["cpu_mxfp4_m_gbs"].arr.size() >= 4)
            for (int i = 0; i < 4; i++) w.bench.cpu_mxfp4_m_gbs[i] = jb["cpu_mxfp4_m_gbs"][i].f();
        w.bench.cpu_l3_warm_speedup = dget(jb, "cpu_l3_warm_speedup");
        w.bench.gpu_deq_fp4_us = dget(jb, "gpu_deq_fp4_us");
        w.bench.gpu_cublas_a_ms = dget(jb, "gpu_cublas_a_ms");
        w.bench.gpu_cublas_b_ms = dget(jb, "gpu_cublas_b_ms");
        w.bench.gpu_fx_a_ms = dget(jb, "gpu_fx_a_ms");
        w.bench.gpu_fx_b_ms = dget(jb, "gpu_fx_b_ms");
        w.bench.gpu_fx_fp4_crossover_frag = (int)iget(jb, "gpu_fx_fp4_crossover_frag");
        w.bench.gpu_fx_fp4_crossover_canon = (int)iget(jb, "gpu_fx_fp4_crossover_canon");
        if (jb.has("gpu_head_bf16s_us") && jb["gpu_head_bf16s_us"].arr.size() >= 6)
            for (int i = 0; i < 6; i++) w.bench.gpu_head_bf16s_us[i] = jb["gpu_head_bf16s_us"][i].f();
        if (jb.has("gpu_head_mma_us") && jb["gpu_head_mma_us"].arr.size() >= 6)
            for (int i = 0; i < 6; i++) w.bench.gpu_head_mma_us[i] = jb["gpu_head_mma_us"][i].f();
        w.bench.gpu_topk_fast_us = dget(jb, "gpu_topk_fast_us");
        w.bench.gpu_topk_legacy_us = dget(jb, "gpu_topk_legacy_us");
        w.bench.gpu_head_sharded_us = dget(jb, "gpu_head_sharded_us");
        w.bench.gpu_head_gather_us = dget(jb, "gpu_head_gather_us");
        w.bench.gpu_f8_mma_speedup = dget(jb, "gpu_f8_mma_speedup");
        w.bench.gpu_hc_r6_sp4_us = dget(jb, "gpu_hc_r6_sp4_us");
        w.bench.gpu_hc_r6_sp2_us = dget(jb, "gpu_hc_r6_sp2_us");
        w.bench.gpu_hc_r4_us = dget(jb, "gpu_hc_r4_us");
        w.bench.gpu_mxfp4_persist_best_mult = (int)iget(jb, "gpu_mxfp4_persist_best_mult");
        w.bench.gpu_markov8_best_mult = (int)iget(jb, "gpu_markov8_best_mult");
        w.bench.gpu_hsred_push_us = dget(jb, "gpu_hsred_push_us");
        w.bench.gpu_hsred_pull_us = dget(jb, "gpu_hsred_pull_us");
        w.bench.gpu_hsred_best_nch = (int)iget(jb, "gpu_hsred_best_nch");
        w.bench.gpu_shared_vs_routed_ratio = dget(jb, "gpu_shared_vs_routed_ratio");
        w.bench.est_draft_plus_head_ms = dget(jb, "est_draft_plus_head_ms");

        const Json& jp = j["plan"];
        w.plan.ilv_lbw_bpms = dget(jp, "ilv_lbw_bpms", 25.0e6);
        w.plan.ilv_dq_ms = dget(jp, "ilv_dq_ms", 0.115);
        w.plan.ilv_comp_a_ms = dget(jp, "ilv_comp_a_ms", 0.22);
        w.plan.ilv_comp_b_ms = dget(jp, "ilv_comp_b_ms", 0.00065);
        w.plan.ilv_fx_a_ms = dget(jp, "ilv_fx_a_ms", 0.04);
        w.plan.ilv_fx_b_ms = dget(jp, "ilv_fx_b_ms", 0.0024);
        w.plan.fx_fp4_max_frag = (int)iget(jp, "fx_fp4_max_frag", 80);
        w.plan.fx_fp4_max_canon = (int)iget(jp, "fx_fp4_max_canon", 48);
        w.plan.small_prefill = (int)iget(jp, "small_prefill", 96);
        w.plan.chunk = (int)iget(jp, "chunk", 16384);
        w.plan.cpu_minn = (int)iget(jp, "cpu_minn", 128);
        w.plan.cpu_pf_max_rows = (int)iget(jp, "cpu_pf_max_rows", 8);
        w.plan.cpu_pf_bw_gbs = dget(jp, "cpu_pf_bw_gbs", 95.0);
        if (jp.has("m_eff") && jp["m_eff"].arr.size() >= 4)
            for (int i = 0; i < 4; i++) w.plan.m_eff[i] = jp["m_eff"][i].f();
        w.plan.pfx_min = (int)iget(jp, "pfx_min", 32);
        w.plan.pfx_nmax = (int)iget(jp, "pfx_nmax", 6144);
        w.plan.pfx_max = (int)iget(jp, "pfx_max", 64);
        w.plan.pfas_min = (int)iget(jp, "pfas_min", 512);
        w.plan.pfwob_min = (int)iget(jp, "pfwob_min", 2048);
        w.plan.xqh_push_min = (int)iget(jp, "xqh_push_min", 4096);
        w.plan.idxsr_mint = (int)iget(jp, "idxsr_mint", 3072);
        w.plan.idx_ksplit_target_ctas = (int)iget(jp, "idx_ksplit_target_ctas", 384);
        w.plan.xring_host = bget(jp, "xring_host", false);
        w.plan.hsred_push = bget(jp, "hsred_push", true);
        w.plan.hsred_nch = (int)iget(jp, "hsred_nch", 6);
        w.plan.hsum_tail = dget(jp, "hsum_tail", 0.12);
        w.plan.hsum_tmaxn = (int)iget(jp, "hsum_tmaxn", 4096);
        w.plan.owner_sh_load = (float)dget(jp, "owner_sh_load", 1.88 / 14.0);
        w.plan.pcie_bal_thresh = dget(jp, "pcie_bal_thresh", 1.80);
        w.plan.link_asym_min = dget(jp, "link_asym_min", 1.15);
        w.plan.head_mma_min_r = (int)iget(jp, "head_mma_min_r", 5);
        w.plan.head_mma_draft = bget(jp, "head_mma_draft", true);
        w.plan.use_fast_topk = bget(jp, "use_fast_topk", true);
        w.plan.use_sharded_head = bget(jp, "use_sharded_head", true);
        w.plan.use_f8_mma = bget(jp, "use_f8_mma", true);
        w.plan.hc_r6_sp = (int)iget(jp, "hc_r6_sp", 4);
        w.plan.mxfp4_persist_mult = (int)iget(jp, "mxfp4_persist_mult", 4);
        w.plan.markov8_grid_mult = (int)iget(jp, "markov8_grid_mult", 6);
        w.plan.max_mrg = (int)iget(jp, "max_mrg", 32);
        w.plan.dyn_margin = (float)dget(jp, "dyn_margin", 1.5);
        w.plan.dual_ema = bget(jp, "dual_ema", false);
        w.plan.st_min = (int)iget(jp, "st_min", 2);
        w.plan.st_max = (int)iget(jp, "st_max", 12);
        w.plan.cpu_threads = (int)iget(jp, "cpu_threads", 0);
        w.plan.cpu_spin_us = (int)iget(jp, "cpu_spin_us", 8000);
        w.plan.enq_spin_us = (int)iget(jp, "enq_spin_us", 0);
        w.plan.l3_cap_mb = (int)iget(jp, "l3_cap_mb", 120);
        w.plan.prefetch = (int)iget(jp, "prefetch", 6);
        w.plan.pf_early = (int)iget(jp, "pf_early", 4);
        w.plan.early_mr = bget(jp, "early_mr", true);
        w.plan.bar_touch = bget(jp, "bar_touch", true);
        w.plan.eg_uring_threads = (int)iget(jp, "eg_uring_threads", 8);
        w.plan.eg_uring_qd = (int)iget(jp, "eg_uring_qd", 128);
        w.plan.eg_uring_cap = (int)iget(jp, "eg_uring_cap", 16);
        w.plan.async_feed = bget(jp, "async_feed", true);
        w.valid = true;
        return true;
    } catch (...) {
        return false;
    }
}

inline void print_dsv4_wisdom_summary(const ModelWisdom& w, FILE* out = stderr) {
    const auto& p = w.plan;
    fprintf(out,
            "[perf-tuner] L2 Model Wisdom MW_DSV4.1_1214 (%s, key=%s, %.1fs):\n"
            "  decode:  head_mma>=%d sharded=%d fast_topk=%d f8_mma=%d hc_r6_sp=%d persist=%dx markov8=%dx max_mrg=%d xring=%s\n"
            "  prefill: chunk=%d small_pf=%d fx_fp4<=%d/%d lbw=%.1fGB/s dq=%.3fms hsred=%s(nch=%d) idx_ctas=%d cpu_pf<=%d(minn=%d,%.1fGB/s)\n"
            "  host/io: dyn_margin=%.2f owner_sh=%.3f l3_cap=%dMB pf=%d/%d spin=%dus uring=%dtxQD%d(cap=%d)\n",
            w.loaded_from_cache ? "cached <1ms" : "freshly tuned",
            w.key_sha256.substr(0, 12).c_str(), w.tune_duration_s,
            p.head_mma_min_r, p.use_sharded_head ? 1 : 0, p.use_fast_topk ? 1 : 0,
            p.use_f8_mma ? 1 : 0, p.hc_r6_sp, p.mxfp4_persist_mult, p.markov8_grid_mult,
            p.max_mrg, p.xring_host ? "host" : "vram",
            p.chunk, p.small_prefill, p.fx_fp4_max_frag, p.fx_fp4_max_canon,
            p.ilv_lbw_bpms / 1e6, p.ilv_dq_ms, p.hsred_push ? "sm-push" : "pull", p.hsred_nch,
            p.idx_ksplit_target_ctas, p.cpu_pf_max_rows, p.cpu_minn, p.cpu_pf_bw_gbs,
            p.dyn_margin, p.owner_sh_load, p.l3_cap_mb, p.prefetch, p.pf_early,
            p.cpu_spin_us, p.eg_uring_threads, p.eg_uring_qd, p.eg_uring_cap);
}

} // namespace dsv4
