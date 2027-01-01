#pragma once
// QEngine Performance Tuner — Level 2: Model Wisdom for Tencent Hy4 / Hy4.1-Flash W8A16 (MW_Hy4.1_W8A16)
// Schema: "qe-wisdom-hy4-1" (QEngine Performance Tuner Level 2 Model Wisdom)
//
// Pure C++17 (zero CUDA runtime dependency in this header — compiles with both g++ and nvcc so zero-GPU
// multi-rig unit tests can validate every derivation formula across 9+ simulated rig archetypes).

#include "../../common/perf_tuner/hw_profile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace hy4 {

static constexpr const char* HY4_WISDOM_SCHEMA = "qe-wisdom-hy4-1";
static constexpr int HY4_WISDOM_NGRP = 12;
static constexpr int HY4_WISDOM_MAX_GPUS = 16;
// 1 full W8A16 routed expert (gate+up+down: 3 * 1536 * 1536 codes + g128 BF16 scales) = 7,188,480 B = 7.18848 MB
static constexpr double HY4_EXPERT_MB_Q8 = 7.188480;

struct Hy4WisdomKey {
    std::string hw_fp_sha256;
    std::string model_fp;        // checkpoint layout + full_w8 + dfly_v21 + engram_i8 + dims
    std::string engine_build_id; // build tag
    int ngpu = 4;
    bool p2p_active = true;
    int max_ctx = 1048576;
    bool kv_in_ram = true;
    bool kv_q8 = false;
    bool xik_i8 = true;
    bool engram_ram = false;
    bool all_vram = false;
    std::string tp_groups;       // explicit HY4_TP_GROUPS or "auto"

    std::string canonical_string() const {
        std::ostringstream ss;
        ss << "hw=" << hw_fp_sha256 << "|model=" << model_fp << "|build=" << engine_build_id
           << "|ngpu=" << ngpu << "|p2p=" << (p2p_active ? 1 : 0) << "|ctx=" << max_ctx
           << "|kvram=" << (kv_in_ram ? 1 : 0) << "|kvq8=" << (kv_q8 ? 1 : 0)
           << "|xiki8=" << (xik_i8 ? 1 : 0) << "|egram=" << (engram_ram ? 1 : 0)
           << "|allv=" << (all_vram ? 1 : 0) << "|tpg=" << (tp_groups.empty() ? "auto" : tp_groups);
        return ss.str();
    }
    std::string sha256() const { return qe_pt::sha256_hex(canonical_string()); }
};

inline std::vector<std::string> diff_hy4_wisdom_keys(const Hy4WisdomKey& a, const Hy4WisdomKey& b) {
    std::vector<std::string> d;
    if (a.hw_fp_sha256 != b.hw_fp_sha256)
        d.push_back("L1 Hardware Profile changed (" + a.hw_fp_sha256.substr(0, 12) + " -> " + b.hw_fp_sha256.substr(0, 12) + ")");
    if (a.model_fp != b.model_fp)
        d.push_back("Model checkpoint changed (" + a.model_fp + " -> " + b.model_fp + ")");
    if (a.engine_build_id != b.engine_build_id)
        d.push_back("Engine binary/build changed (" + a.engine_build_id + " -> " + b.engine_build_id + ")");
    if (a.ngpu != b.ngpu)
        d.push_back("GPU count ngpu changed (" + std::to_string(a.ngpu) + " -> " + std::to_string(b.ngpu) + ")");
    if (a.p2p_active != b.p2p_active)
        d.push_back(std::string("P2P mode changed (") + (a.p2p_active ? "P2P ON" : "P2P OFF/host") + " -> " + (b.p2p_active ? "P2P ON" : "P2P OFF/host") + ")");
    if (a.max_ctx != b.max_ctx)
        d.push_back("Context limit max_ctx changed (" + std::to_string(a.max_ctx) + " -> " + std::to_string(b.max_ctx) + ")");
    if (a.kv_in_ram != b.kv_in_ram || a.kv_q8 != b.kv_q8)
        d.push_back(std::string("DSA KV mode changed (") + (a.kv_in_ram ? (a.kv_q8 ? "RAM-Q8" : "RAM-BF16") : "VRAM") +
                    " -> " + (b.kv_in_ram ? (b.kv_q8 ? "RAM-Q8" : "RAM-BF16") : "VRAM") + ")");
    if (a.xik_i8 != b.xik_i8)
        d.push_back(std::string("Indexer format changed (") + (a.xik_i8 ? "INT8-IMMA" : "BF16") + " -> " + (b.xik_i8 ? "INT8-IMMA" : "BF16") + ")");
    if (a.engram_ram != b.engram_ram)
        d.push_back(std::string("Engram placement changed (") + (a.engram_ram ? "RAM" : "NVMe") + " -> " + (b.engram_ram ? "RAM" : "NVMe") + ")");
    if (a.all_vram != b.all_vram)
        d.push_back(std::string("VRAM residency mode changed (") + (a.all_vram ? "all_vram" : "hybrid") + " -> " + (b.all_vram ? "all_vram" : "hybrid") + ")");
    if (a.tp_groups != b.tp_groups)
        d.push_back("TP groups changed (" + (a.tp_groups.empty() ? "auto" : a.tp_groups) + " -> " + (b.tp_groups.empty() ? "auto" : b.tp_groups) + ")");
    return d;
}

// Compute automatic proportional HY4_TP_GROUPS across NGRP=12 groups ONLY when cards have genuinely
// asymmetric free VRAM (max/min >= 1.15 and delta >= 1.5 GiB) OR genuinely asymmetric simultaneous PCIe H2D
// bandwidth (max/min >= 1.80, e.g., mixed x16 + x4 risers). Strict no-op (returns empty) on symmetric rigs
// (including EPYC dual-NBIO ~1.5-1.7x asymmetry so equal-VRAM cards never lose slots).
inline std::vector<int> compute_auto_tp_groups(const std::vector<long long>& free_vram_mib,
                                               double vram_ratio_thresh = 1.15,
                                               long long min_delta_mib = 1536,
                                               const std::vector<double>& pcie_h2d_gbs = {},
                                               double pcie_ratio_thresh = 1.80) {
    const int n = (int)free_vram_mib.size();
    if (n < 2 || n > HY4_WISDOM_NGRP) return {};
    long long vmin = free_vram_mib[0], vmax = free_vram_mib[0];
    for (int i = 0; i < n; i++) {
        if (free_vram_mib[i] <= 0) return {};
        vmin = std::min(vmin, free_vram_mib[i]);
        vmax = std::max(vmax, free_vram_mib[i]);
    }
    const bool mixed_vram = (vmin > 0 && (double)vmax / (double)vmin >= vram_ratio_thresh && (vmax - vmin) >= min_delta_mib);

    bool mixed_pcie = false;
    double pmin = 1e18, pmax = 0.0;
    if ((int)pcie_h2d_gbs.size() == n) {
        for (double v : pcie_h2d_gbs) {
            if (v > 0.5) { pmin = std::min(pmin, v); pmax = std::max(pmax, v); }
        }
        if (pmin < 1e17 && pmax > 0.5 && (pmax / pmin) >= pcie_ratio_thresh) mixed_pcie = true;
    }
    if (!mixed_vram && !mixed_pcie) return {};

    std::vector<double> score(n, 1.0);
    double ssum = 0.0;
    for (int i = 0; i < n; i++) {
        score[i] = mixed_vram ? (double)free_vram_mib[i]
                              : std::sqrt(std::max(1.0, pcie_h2d_gbs[i] / std::max(0.5, pmin)));
        ssum += score[i];
    }
    std::vector<int> g(n, 1);
    int rem = HY4_WISDOM_NGRP - n;
    std::vector<double> frac(n, 0.0);
    for (int i = 0; i < n; i++) {
        double want = std::max(1.0, (double)HY4_WISDOM_NGRP * (score[i] / ssum));
        int extra = std::min(rem, (int)std::floor(want - 1.0));
        g[i] += extra;
        rem -= extra;
        frac[i] = want - (double)g[i];
    }
    while (rem > 0) {
        int best = 0;
        for (int i = 1; i < n; i++) {
            if (frac[i] > frac[best] || (frac[i] == frac[best] && score[i] > score[best])) best = i;
        }
        g[best]++;
        frac[best] = -1e9;
        rem--;
    }
    bool differs = false;
    for (int i = 0; i < n; i++) {
        const int uni = HY4_WISDOM_NGRP / n + (i < (HY4_WISDOM_NGRP % n) ? 1 : 0);
        if (g[i] != uni) { differs = true; break; }
    }
    return differs ? g : std::vector<int>{};
}

// Level 2 empirical micro-benchmark measurements on Hy4 shapes (0 = not measured -> L1 physics fallback)
struct Hy4WisdomBench {
    double cpu_q8_m_gbs[4] = {0, 0, 0, 0};  // R = 1, 2, 4, 8 real Hy4CpuLane INT16 vpmaddwd throughput (GB/s)
    double cpu_l3_warm_speedup = 0.0;        // L3-warm vs cold-DDR speedup ratio
    double gpu_q8_h16_us = 0.0;              // xq8_linear_gemv_h16 on [3072 x 1536] R=1 (us)
    double gpu_q8_bf16_us = 0.0;             // xq8_linear_gemv (BF16 path) on [3072 x 1536] R=1 (us)
    double gpu_q8_h16_speedup = 0.0;         // gpu_q8_bf16_us / gpu_q8_h16_us (R=1)
    double gpu_q8_h16_r6_us = 0.0;           // xq8_linear_gemv_h16 on [3072 x 1536] R=6 (us)
    double gpu_q8_bf16_r6_us = 0.0;          // xq8_linear_gemv on [3072 x 1536] R=6 (us)
    double gpu_q8_h16_r6_speedup = 0.0;      // gpu_q8_bf16_r6_us / gpu_q8_h16_r6_us (R=6)
    double gpu_moe_res_us = 0.0;             // 1x resident Q8 expert TP slice decode R=1 (us)
    double gpu_moe_res_r6_us = 0.0;          // 1x resident Q8 expert TP slice decode R=6 (us)
    double gpu_pf_i8_us = 0.0;               // grouped W8A8 IMMA prefill MoE (m=64, 16 experts, us)
    double gpu_pf_q8_us = 0.0;               // grouped W8A16 FP16 prefill MoE (m=64, 16 experts, us)
    double gpu_pf_i8_speedup = 0.0;          // gpu_pf_q8_us / gpu_pf_i8_us
    double gpu_pf_exp_a_ms = 0.0;            // linear fit GPU cold expert prefill time = a + b*m (ms)
    double gpu_pf_exp_b_ms = 0.0;
    double gpu_head_us[8] = {};              // head_rows_gemv_local on V/ngpu for R=1..8 (us)
    double gpu_topk_fast_us = 0.0;           // warp-bitonic topk_local on V/ngpu (us)
    double gpu_dec_ar_host_us = 0.0;         // R=6 (36 KiB BF16) Host-RAM decode AR under live DDR4 load (us)
    double gpu_dec_ar_p2p_push_us = 0.0;     // R=6 (36 KiB BF16) P2P BF16x8 PUSH under live DDR4 load (us)
    double gpu_dec_ar_p2p_rsag_us = 0.0;     // R=6 (36 KiB BF16) P2P BF16x8 RSAG under live DDR4 load (us)
    double gpu_pf_ar_sm_us = 0.0;            // Fastest Hamiltonian Ring SM-posted BF16 prefill AR (us)
    double gpu_pf_ar_dma_us = 0.0;           // Fastest Hamiltonian Ring PeerDMA prefill AR (us)
    double gpu_pf_ar_host_us = 0.0;          // Equivalent simultaneous Host D2H+H2D prefill AR (us)
    std::vector<int> gpu_pf_ring_order;      // Winning Hamiltonian cycle permutation discovered on this fabric
    double est_draft_plus_head_ms = 0.0;     // estimated DFly2.1 draft + LM head host gap (ms)
};

// Complete Level 2 Derived Engine Plan for Tencent Hy4 / Hy4.1-Flash W8A16
struct Hy4WisdomPlan {
    // 1. CPU Lane, Topology & L3 Prefetch
    int cpu_threads = 0;                     // 0 = topology auto; else dedicated physical P-cores (capped 32/48)
    int cpu_spin_us = 5000;                  // 0 when tp_lane_shared; else 1.65x draft+head window [3000..8000]
    int l3_cap_mb = 24;                      // 0.75 * l3_effective_mib [12..192] (replaces static 24 MB!)
    bool bar_touch = true;                   // Phase-1 barrier-wait down_proj pre-touch
    int cpu_pct_r1 = 70;                     // cold expert % on CPU at R=1
    int cpu_pct_batch = 65;                  // cold expert % on CPU at R>1
    int cpu_max_cnt_r1 = 1;
    int cpu_max_cnt_batch = 8;
    bool cpu_lane_auto_off = false;          // true on all_vram, pre-AVX2, <2 cores, or TP>=8 & >=75% VRAM

    // 2. Multi-GPU Collectives, Topology-Optimal Ring & Heterogeneous Split
    bool use_p2p_dec = true;                 // loaded-DDR4 P2P vs Host decode AllReduce
    bool use_p2p_dec_rsag = true;            // P2P BF16x8 RSAG vs PUSH for n > 2*D on ngpu >= 3
    bool use_p2p_pf = true;                  // P2P Ring vs Host SumPool prefill AllReduce
    bool use_p2p_pf_sm = true;               // zero-copy-engine SM-posted P2P prefill Ring vs PeerDMA
    std::vector<int> pf_ring_order;          // winning Hamiltonian ring permutation (empty = identity 0..ngpu-1)
    std::vector<int> auto_tp_groups;         // non-empty only on genuinely asymmetric VRAM or >=1.8x PCIe rigs

    // 3. Prefill & Closed-Loop Adaptive Hybrid CPU+GPU Tail Offload
    int chunk = 8192;                        // 8192 on >=20 GiB cards (beats 16384 across 1K-90K via lower borrow_ws), 4096 on <20 GiB
    bool pf_moe_i8 = true;                   // grouped W8A8 IMMA MoE prefill
    bool pf_hybrid = false;                  // opt-in closed-loop hybrid CPU+GPU tail prefill
    int pf_cpu_max_m = 12;                   // initial max token rows per cold expert offloaded to CPU
    double pf_cpu_bw_gbs = 90.0;             // seeded CPU prefill bandwidth estimate
    int pfs_borrow_min_n = 512;
    int pfs_min_n = 512;

    // 4. Decode Kernels, Dynamic Tier & Speculative DFly2.1
    bool q8_h16 = true;                      // FP16-MMA gemv_q8h on W8 trunk (gated by R=1 & R=6 crossover!)
    bool ar_early = true;                    // overlap GPU MoE m_xl_up + AllReduce with CPU lane
    bool bg_bound = true;                    // defer admissions after DFly2 + NBIO-2 stagger
    int admit_step_cap = 84;                 // max admissions/step (42 only on slow PCIe/DDR rigs)
    int pf_warm_cap = 64;                    // post-prefill warm cache cap
    double df_t_base_ms = 17.2;              // seeded DFly2/DFly2.1 verify base ms (R=1)
    double df_t_row_ms = 2.4;                // seeded DFly2/DFly2.1 marginal verify ms/row
    double df_t_5l_ms = 2.6;                 // seeded 5-layer DFly2/DFly2.1 trunk ms
    int df_opt_mode = 0;                     // 0=tau+adapt; 1=binned WLS; 2=Huber RLS + online cal_eff
    bool warmup_graphs = false;              // opt-in startup graph pre-capture

    // 5. Memory, KV Placement, Disk Cache & Engram I/O
    std::string kv_ram_mode = "ram";         // "vram" if total VRAM >= 320 GiB & max_ctx <= 256K, else "ram"
    double ram_floor_gib = 8.0;              // 4.0 on <260 GiB RAM rigs, else 8.0
    bool disk_pause_busy = true;             // 250 ms busy-debounce for multi-GB 3M-4M NVMe persistence
    int engram_threads = 8;                  // parallel pread() preload threads
};

struct Hy4ModelWisdom {
    std::string schema = HY4_WISDOM_SCHEMA;
    std::string created_utc;
    double tune_duration_s = 0.0;
    std::string key_sha256;
    Hy4WisdomKey key;
    Hy4WisdomBench bench;
    Hy4WisdomPlan plan;
    bool loaded_from_cache = false;
    bool valid = false;
    std::string source_path;
};

struct ActiveHy4WisdomKnobs {
    bool active = false;
    Hy4WisdomPlan p;
};
inline ActiveHy4WisdomKnobs& active_hy4_wisdom() {
    static ActiveHy4WisdomKnobs w;
    return w;
}

// ---- Physics-Grounded L1 + L2 -> Hy4WisdomPlan Derivation Engine ----
inline Hy4WisdomPlan derive_hy4_wisdom_plan(const qe_pt::HwProfile& hw, const Hy4WisdomKey& key,
                                            const Hy4WisdomBench& b, bool tp_lane_shared = false,
                                            long long min_card_vram_mib = 0,
                                            const std::vector<long long>& free_vram_mib = {},
                                            double avg_vram_frac = 0.55) {
    Hy4WisdomPlan p;

    int min_sm = 82;
    int sm_major = 8;
    long long vram_min_mib = min_card_vram_mib;
    double mean_hbm_gbs = 800.0;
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
    } else if (vram_min_mib <= 0) {
        vram_min_mib = 24576;
    }
    if (!hw.gpus.empty()) {
        double sh = 0.0;
        int nh = 0;
        for (const auto& gm : hw.gpus) {
            if (gm.hbm_copy_gbs > 10.0) { sh += gm.hbm_copy_gbs; nh++; }
        }
        if (nh > 0) mean_hbm_gbs = sh / (double)nh;
    }

    double mean_h2d_loaded = 14.0;
    if (!hw.interconnect.pcie_h2d_simul_loaded_gbs.empty()) {
        double s = 0.0; int cnt = 0;
        for (double v : hw.interconnect.pcie_h2d_simul_loaded_gbs) if (v > 0.5) { s += v; cnt++; }
        if (cnt > 0) mean_h2d_loaded = s / (double)cnt;
    } else if (!hw.interconnect.pcie_h2d_simul_idle_gbs.empty()) {
        double s = 0.0; int cnt = 0;
        for (double v : hw.interconnect.pcie_h2d_simul_idle_gbs) if (v > 0.5) { s += v; cnt++; }
        if (cnt > 0) mean_h2d_loaded = 0.80 * (s / (double)cnt);
    }

    const double dram_peak = hw.cpu.dram_peak_gbs > 5.0 ? hw.cpu.dram_peak_gbs : 80.0;
    // Guard against both transient host CPU contention (<35% L1 DRAM) and single-expert L3 hits (>115% L1 DRAM)
    const double cpu_bw_r1 = (b.cpu_q8_m_gbs[0] >= std::max(15.0, dram_peak * 0.35))
                                 ? std::min(b.cpu_q8_m_gbs[0], dram_peak * 1.15)
                                 : (dram_peak * 0.78);
    const double cpu_bw_b  = (b.cpu_q8_m_gbs[2] >= std::max(15.0, dram_peak * 0.35))
                                 ? std::min(b.cpu_q8_m_gbs[2], dram_peak * 1.15)
                                 : (cpu_bw_r1 * 0.90);
    const bool has_avx2 = (hw.fp.isa_flags.find("avx2") != std::string::npos &&
                           hw.fp.isa_flags.find("fma") != std::string::npos &&
                           hw.fp.isa_flags.find("f16c") != std::string::npos);
    const int pcores = hw.fp.cpu_pcores > 0 ? hw.fp.cpu_pcores : std::max(1, hw.fp.cpu_physical);
    const int os_res = (pcores >= 28) ? 4 : (pcores >= 12 ? 2 : 1);
    const int lane_avail = std::max(0, pcores - os_res - (tp_lane_shared ? 0 : key.ngpu));

    // ---- 1. CPU Lane, Topology & Dynamic L3 Prefetch ----
    p.cpu_lane_auto_off = key.all_vram || !has_avx2 || (lane_avail < 2) ||
                          (key.ngpu >= 8 && avg_vram_frac >= 0.75);
    const int max_cap = (hw.fp.numa_nodes >= 2) ? 48 : 32;
    if (hw.cpu.dram_optimal_threads >= 2) {
        p.cpu_threads = std::clamp(hw.cpu.dram_optimal_threads, 2, std::min(max_cap, std::max(2, lane_avail)));
    } else {
        p.cpu_threads = 0; // let topology mapper decide
    }
    const double l3_mib = hw.cpu.l3_effective_mib > 4.0
                              ? hw.cpu.l3_effective_mib
                              : (hw.cpu.l3_sysfs_mib > 4.0 ? hw.cpu.l3_sysfs_mib : 32.0);
    // Size background L3 prefetch cap to ~75% of real aggregate physical L3 (Pitfall #2 & #5 guardrail).
    p.l3_cap_mb = std::clamp((int)std::lround(l3_mib * 0.75), 12, 192);
    p.bar_touch = true;

    const double est_gap_ms = b.est_draft_plus_head_ms > 0.2 ? b.est_draft_plus_head_ms : 3.2;
    if (tp_lane_shared) {
        p.cpu_spin_us = 0; // Common Pitfall #16: never busy-spin on cores shared with GPU TP drivers!
    } else {
        p.cpu_spin_us = std::clamp((int)std::lround(est_gap_ms * 1650.0), 3000, 8000);
    }

    // Continuous physics-based CPU/GPU cold-expert offload split:
    // Use true memory-BW capacity (cpu_bw_r1) rather than FLOP-diluted R=4 GB/s. At R=1 GPU zero-copy PCIe
    // reads 1 row/expert (~0.70x agg PCIe effective); at R>1 batch verify, uncached multi-row PCIe fetches
    // stall GPU hot-expert MMA while CPU amortizes weights in L1/L2/L3 across R rows (~0.30x agg PCIe effective).
    const double agg_pcie_gbs = std::max(4.0, (double)key.ngpu * mean_h2d_loaded);
    const double cpu_bw_eff = std::max(cpu_bw_r1, cpu_bw_b);
    const double r1_share = cpu_bw_eff / (cpu_bw_eff + agg_pcie_gbs * 0.70);
    const double b_share  = cpu_bw_eff / (cpu_bw_eff + agg_pcie_gbs * 0.30);
    if (p.cpu_lane_auto_off) {
        p.cpu_pct_r1 = 0;
        p.cpu_pct_batch = 0;
    } else {
        p.cpu_pct_r1 = std::clamp((int)std::lround(r1_share * 100.0 / 5.0) * 5, 45, 90);
        p.cpu_pct_batch = std::clamp((int)std::lround(b_share * 100.0 / 5.0) * 5, 55, 90);
    }
    p.cpu_max_cnt_r1 = 1;
    p.cpu_max_cnt_batch = 8;

    // ---- 2. Multi-GPU Collectives, Topology-Optimal Ring & Heterogeneous Split ----
    if (key.ngpu <= 1 || !key.p2p_active || !hw.interconnect.p2p_ok_all) {
        p.use_p2p_dec = false;
        p.use_p2p_dec_rsag = false;
        p.use_p2p_pf = false;
        p.use_p2p_pf_sm = false;
    } else {
        // Real DDR4-contended R=6 verify decode AR decision:
        // The 36-144 KiB decode AR buffer lives in CPU L3 via SDCI/DDIO. Since hy4_bench_collectives_l2
        // measures BOTH Host-BF16 and P2P-BF16 under live >=2x L3 DDR4 streaming load, pick whichever
        // transport is genuinely faster under load (P2P wins by 3-6x on NVLink; Host-L3 wins on dual-NBIO PHB!).
        if (b.gpu_dec_ar_host_us > 1.0 && (b.gpu_dec_ar_p2p_push_us > 1.0 || b.gpu_dec_ar_p2p_rsag_us > 1.0)) {
            const bool have_rsag = (key.ngpu >= 3 && b.gpu_dec_ar_p2p_rsag_us > 1.0);
            const bool have_push = (b.gpu_dec_ar_p2p_push_us > 1.0);
            p.use_p2p_dec_rsag = have_rsag && (!have_push || b.gpu_dec_ar_p2p_rsag_us <= b.gpu_dec_ar_p2p_push_us * 1.05);
            const double best_p2p = p.use_p2p_dec_rsag ? b.gpu_dec_ar_p2p_rsag_us : b.gpu_dec_ar_p2p_push_us;
            p.use_p2p_dec = !(b.gpu_dec_ar_host_us < best_p2p * 0.98);
            if (!p.use_p2p_dec) p.use_p2p_dec_rsag = false;
        } else if (hw.interconnect.ring_p2p_loaded_us > 0.05 && hw.interconnect.ring_host_loaded_us > 0.05) {
            p.use_p2p_dec = !(hw.interconnect.ring_host_loaded_us < hw.interconnect.ring_p2p_loaded_us * 0.98);
            p.use_p2p_dec_rsag = p.use_p2p_dec && (key.ngpu >= 3);
        } else {
            p.use_p2p_dec = true;
            p.use_p2p_dec_rsag = (key.ngpu >= 3);
        }

        // Prefill AllReduce: topology-optimal Hamiltonian Ring (SM-posted vs PeerDMA vs Host SumPool).
        // Prefer SM-posted ring whenever <= 1.25x PeerDMA (zero copy-engine contention with pfs_ring H2D!).
        if (b.gpu_pf_ar_sm_us > 1.0 || b.gpu_pf_ar_dma_us > 1.0) {
            const bool pick_sm = (b.gpu_pf_ar_sm_us > 1.0) &&
                                 (b.gpu_pf_ar_dma_us <= 1.0 || b.gpu_pf_ar_sm_us <= b.gpu_pf_ar_dma_us * 1.25);
            const double best_pf = pick_sm ? b.gpu_pf_ar_sm_us : b.gpu_pf_ar_dma_us;
            p.use_p2p_pf = (b.gpu_pf_ar_host_us <= 1.0 || best_pf <= b.gpu_pf_ar_host_us * 1.15);
            p.use_p2p_pf_sm = p.use_p2p_pf && pick_sm;
        } else {
            p.use_p2p_pf = true;
            p.use_p2p_pf_sm = (hw.interconnect.p2p_sm_push_mean_gbs <= 1.0 || hw.interconnect.p2p_dma_mean_gbs <= 1.0)
                                  ? true
                                  : (hw.interconnect.p2p_sm_push_mean_gbs >= hw.interconnect.p2p_dma_mean_gbs * 0.70);
        }
        if (p.use_p2p_pf && (int)b.gpu_pf_ring_order.size() == key.ngpu) {
            p.pf_ring_order = b.gpu_pf_ring_order;
        }
    }
    const auto& pcie_vec = !hw.interconnect.pcie_h2d_simul_loaded_gbs.empty()
                               ? hw.interconnect.pcie_h2d_simul_loaded_gbs
                               : hw.interconnect.pcie_h2d_simul_idle_gbs;
    if (!free_vram_mib.empty()) {
        p.auto_tp_groups = compute_auto_tp_groups(free_vram_mib, 1.15, 1536, pcie_vec, 1.80);
    } else if ((int)hw.fp.gpus.size() == key.ngpu && key.ngpu >= 2) {
        std::vector<long long> tot;
        tot.reserve(key.ngpu);
        for (const auto& g : hw.fp.gpus) tot.push_back(g.vram_total_mib);
        p.auto_tp_groups = compute_auto_tp_groups(tot, 1.15, 1536, pcie_vec, 1.80);
    }

    // ---- 3. Prefill & Adaptive Hybrid CPU+GPU Tail Offload ----
    // Empirical X-Ray A/B confirmed chunk=8192 beats 16384 at every depth (1K..90K, 3597 tok/s @ 90K) by
    // keeping borrow_ws at 975 MiB (preserving 57.8% static prior hit% during prefill); cap to 4096 on <20 GiB.
    p.chunk = (vram_min_mib >= 20000) ? 8192 : 4096;
    p.pf_moe_i8 = (b.gpu_pf_i8_speedup > 0.1) ? (b.gpu_pf_i8_speedup >= 1.02) : (sm_major >= 8);
    p.pf_cpu_bw_gbs = std::clamp(cpu_bw_b, 20.0, 250.0);
    // Derive crossover row count where CPU INT16 beats GPU H2D + IMMA for small-m tail cold experts.
    // Note: MB / (GB/s) = ms directly (1e6 B / 1e9 B/s = 1e-3 s = 1 ms).
    const double cpu_exp_ms_m1 = HY4_EXPERT_MB_Q8 / std::max(10.0, p.pf_cpu_bw_gbs);
    const double gpu_h2d_exp_ms = HY4_EXPERT_MB_Q8 / std::max(4.0, agg_pcie_gbs);
    p.pf_cpu_max_m = (!p.cpu_lane_auto_off && cpu_exp_ms_m1 < gpu_h2d_exp_ms * 1.35)
                         ? std::clamp((int)std::lround(12.0 * (gpu_h2d_exp_ms / std::max(0.01, cpu_exp_ms_m1))), 4, 24)
                         : 0;
    p.pf_hybrid = false; // stays opt-in (HY4_PF_HYBRID=1); Wave 1 A/B confirmed GPU IMMA + pfs_ring beats hybrid on 4x 3090
    p.pfs_borrow_min_n = 512;
    p.pfs_min_n = 512;

    // ---- 4. Decode Kernels, Tier & Speculative DFly2.1 ----
    // Gate q8_h16 on BOTH R=1 AND R=6 batch-verify crossover (DFly2.1 spends most steps in batch verify R=3..8).
    if (b.gpu_q8_h16_r6_speedup > 0.1 && b.gpu_q8_h16_speedup > 0.1) {
        p.q8_h16 = (b.gpu_q8_h16_r6_speedup >= 0.99) && (std::sqrt(b.gpu_q8_h16_speedup * b.gpu_q8_h16_r6_speedup) >= 1.00);
    } else if (b.gpu_q8_h16_speedup > 0.1) {
        p.q8_h16 = (b.gpu_q8_h16_speedup >= 0.98);
    } else {
        p.q8_h16 = (sm_major >= 8);
    }
    p.ar_early = true;
    p.bg_bound = true;
    // Scale admit_step_cap conservatively only on genuinely bandwidth-starved PCIe/DDR rigs (Common Pitfall #9).
    p.admit_step_cap = (mean_h2d_loaded < 8.0 || dram_peak < 70.0) ? 42 : 84;
    p.pf_warm_cap = (vram_min_mib >= 20000) ? 64 : 32;
    const double hbm_scale = std::clamp(800.0 / std::max(150.0, mean_hbm_gbs), 0.25, 4.0);
    p.df_t_base_ms = std::clamp(17.2 * hbm_scale, 4.0, 60.0);
    // Marginal verify row cost: ~41 MoE layers * ~2.5 cold experts/row * 7.19 MB / (CPU + GPU effective BW), in ms!
    const double eff_cold_bw = std::max(15.0, cpu_bw_b + agg_pcie_gbs * 0.5);
    p.df_t_row_ms  = std::clamp((HY4_EXPERT_MB_Q8 * 41.0 * 0.65 / eff_cold_bw) + 0.9 * hbm_scale, 0.8, 15.0);
    p.df_t_5l_ms   = std::clamp(2.6 * hbm_scale, 0.6, 15.0);
    p.df_opt_mode = 0;       // conservative tau+adapt default; override via HY4_DF_OPT=1|2
    p.warmup_graphs = false; // opt-in HY4_WARMUP_GRAPHS=1

    // ---- 5. Memory, KV Placement, Disk Cache & Engram Loader ----
    const long long total_vram_mib = vram_min_mib * (long long)std::max(1, key.ngpu);
    p.kv_ram_mode = (total_vram_mib >= 320000 && key.max_ctx <= 262144) ? "vram" : "ram";
    p.ram_floor_gib = (hw.fp.ram_total_mib > 0 && hw.fp.ram_total_mib < 260000) ? 4.0 : 8.0;
    p.disk_pause_busy = true;
    const int seq_th = (hw.storage.seq_read_mbs > 1200.0) ? 16 : (hw.storage.seq_read_mbs > 500.0 ? 8 : 4);
    p.engram_threads = std::clamp(seq_th, 2, std::max(2, std::min(16, pcores)));

    return p;
}

// ---- JSON Serialization & Parsing (qe-wisdom-hy4-1) ----
inline std::string serialize_hy4_wisdom(const Hy4ModelWisdom& w) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(4);
    s << "{\n";
    s << "  \"schema\": \"" << qe_pt::json_esc(w.schema) << "\",\n";
    s << "  \"created_utc\": \"" << qe_pt::json_esc(w.created_utc) << "\",\n";
    s << "  \"tune_duration_s\": " << w.tune_duration_s << ",\n";
    s << "  \"key_sha256\": \"" << qe_pt::json_esc(w.key_sha256) << "\",\n";
    s << "  \"key\": {\n";
    s << "    \"hw_fp_sha256\": \"" << qe_pt::json_esc(w.key.hw_fp_sha256) << "\",\n";
    s << "    \"model_fp\": \"" << qe_pt::json_esc(w.key.model_fp) << "\",\n";
    s << "    \"engine_build_id\": \"" << qe_pt::json_esc(w.key.engine_build_id) << "\",\n";
    s << "    \"ngpu\": " << w.key.ngpu << ",\n";
    s << "    \"p2p_active\": " << (w.key.p2p_active ? "true" : "false") << ",\n";
    s << "    \"max_ctx\": " << w.key.max_ctx << ",\n";
    s << "    \"kv_in_ram\": " << (w.key.kv_in_ram ? "true" : "false") << ",\n";
    s << "    \"kv_q8\": " << (w.key.kv_q8 ? "true" : "false") << ",\n";
    s << "    \"xik_i8\": " << (w.key.xik_i8 ? "true" : "false") << ",\n";
    s << "    \"engram_ram\": " << (w.key.engram_ram ? "true" : "false") << ",\n";
    s << "    \"all_vram\": " << (w.key.all_vram ? "true" : "false") << ",\n";
    s << "    \"tp_groups\": \"" << qe_pt::json_esc(w.key.tp_groups.empty() ? "auto" : w.key.tp_groups) << "\"\n";
    s << "  },\n";
    s << "  \"bench\": {\n";
    s << "    \"cpu_q8_m_gbs\": [" << w.bench.cpu_q8_m_gbs[0] << ", " << w.bench.cpu_q8_m_gbs[1] << ", "
      << w.bench.cpu_q8_m_gbs[2] << ", " << w.bench.cpu_q8_m_gbs[3] << "],\n";
    s << "    \"cpu_l3_warm_speedup\": " << w.bench.cpu_l3_warm_speedup << ",\n";
    s << "    \"gpu_q8_h16_us\": " << w.bench.gpu_q8_h16_us << ",\n";
    s << "    \"gpu_q8_bf16_us\": " << w.bench.gpu_q8_bf16_us << ",\n";
    s << "    \"gpu_q8_h16_speedup\": " << w.bench.gpu_q8_h16_speedup << ",\n";
    s << "    \"gpu_q8_h16_r6_us\": " << w.bench.gpu_q8_h16_r6_us << ",\n";
    s << "    \"gpu_q8_bf16_r6_us\": " << w.bench.gpu_q8_bf16_r6_us << ",\n";
    s << "    \"gpu_q8_h16_r6_speedup\": " << w.bench.gpu_q8_h16_r6_speedup << ",\n";
    s << "    \"gpu_moe_res_us\": " << w.bench.gpu_moe_res_us << ",\n";
    s << "    \"gpu_moe_res_r6_us\": " << w.bench.gpu_moe_res_r6_us << ",\n";
    s << "    \"gpu_pf_i8_us\": " << w.bench.gpu_pf_i8_us << ",\n";
    s << "    \"gpu_pf_q8_us\": " << w.bench.gpu_pf_q8_us << ",\n";
    s << "    \"gpu_pf_i8_speedup\": " << w.bench.gpu_pf_i8_speedup << ",\n";
    s << "    \"gpu_pf_exp_a_ms\": " << w.bench.gpu_pf_exp_a_ms << ",\n";
    s << "    \"gpu_pf_exp_b_ms\": " << w.bench.gpu_pf_exp_b_ms << ",\n";
    s << "    \"gpu_head_us\": [";
    for (int i = 0; i < 8; i++) s << (i ? ", " : "") << w.bench.gpu_head_us[i];
    s << "],\n";
    s << "    \"gpu_topk_fast_us\": " << w.bench.gpu_topk_fast_us << ",\n";
    s << "    \"gpu_dec_ar_host_us\": " << w.bench.gpu_dec_ar_host_us << ",\n";
    s << "    \"gpu_dec_ar_p2p_push_us\": " << w.bench.gpu_dec_ar_p2p_push_us << ",\n";
    s << "    \"gpu_dec_ar_p2p_rsag_us\": " << w.bench.gpu_dec_ar_p2p_rsag_us << ",\n";
    s << "    \"gpu_pf_ar_sm_us\": " << w.bench.gpu_pf_ar_sm_us << ",\n";
    s << "    \"gpu_pf_ar_dma_us\": " << w.bench.gpu_pf_ar_dma_us << ",\n";
    s << "    \"gpu_pf_ar_host_us\": " << w.bench.gpu_pf_ar_host_us << ",\n";
    s << "    \"gpu_pf_ring_order\": [";
    for (size_t i = 0; i < w.bench.gpu_pf_ring_order.size(); i++) s << (i ? ", " : "") << w.bench.gpu_pf_ring_order[i];
    s << "],\n";
    s << "    \"est_draft_plus_head_ms\": " << w.bench.est_draft_plus_head_ms << "\n";
    s << "  },\n";
    s << "  \"plan\": {\n";
    s << "    \"cpu_threads\": " << w.plan.cpu_threads << ",\n";
    s << "    \"cpu_spin_us\": " << w.plan.cpu_spin_us << ",\n";
    s << "    \"l3_cap_mb\": " << w.plan.l3_cap_mb << ",\n";
    s << "    \"bar_touch\": " << (w.plan.bar_touch ? "true" : "false") << ",\n";
    s << "    \"cpu_pct_r1\": " << w.plan.cpu_pct_r1 << ",\n";
    s << "    \"cpu_pct_batch\": " << w.plan.cpu_pct_batch << ",\n";
    s << "    \"cpu_max_cnt_r1\": " << w.plan.cpu_max_cnt_r1 << ",\n";
    s << "    \"cpu_max_cnt_batch\": " << w.plan.cpu_max_cnt_batch << ",\n";
    s << "    \"cpu_lane_auto_off\": " << (w.plan.cpu_lane_auto_off ? "true" : "false") << ",\n";
    s << "    \"use_p2p_dec\": " << (w.plan.use_p2p_dec ? "true" : "false") << ",\n";
    s << "    \"use_p2p_dec_rsag\": " << (w.plan.use_p2p_dec_rsag ? "true" : "false") << ",\n";
    s << "    \"use_p2p_pf\": " << (w.plan.use_p2p_pf ? "true" : "false") << ",\n";
    s << "    \"use_p2p_pf_sm\": " << (w.plan.use_p2p_pf_sm ? "true" : "false") << ",\n";
    s << "    \"pf_ring_order\": [";
    for (size_t i = 0; i < w.plan.pf_ring_order.size(); i++) s << (i ? ", " : "") << w.plan.pf_ring_order[i];
    s << "],\n";
    s << "    \"auto_tp_groups\": [";
    for (size_t i = 0; i < w.plan.auto_tp_groups.size(); i++) s << (i ? ", " : "") << w.plan.auto_tp_groups[i];
    s << "],\n";
    s << "    \"chunk\": " << w.plan.chunk << ",\n";
    s << "    \"pf_moe_i8\": " << (w.plan.pf_moe_i8 ? "true" : "false") << ",\n";
    s << "    \"pf_hybrid\": " << (w.plan.pf_hybrid ? "true" : "false") << ",\n";
    s << "    \"pf_cpu_max_m\": " << w.plan.pf_cpu_max_m << ",\n";
    s << "    \"pf_cpu_bw_gbs\": " << w.plan.pf_cpu_bw_gbs << ",\n";
    s << "    \"pfs_borrow_min_n\": " << w.plan.pfs_borrow_min_n << ",\n";
    s << "    \"pfs_min_n\": " << w.plan.pfs_min_n << ",\n";
    s << "    \"q8_h16\": " << (w.plan.q8_h16 ? "true" : "false") << ",\n";
    s << "    \"ar_early\": " << (w.plan.ar_early ? "true" : "false") << ",\n";
    s << "    \"bg_bound\": " << (w.plan.bg_bound ? "true" : "false") << ",\n";
    s << "    \"admit_step_cap\": " << w.plan.admit_step_cap << ",\n";
    s << "    \"pf_warm_cap\": " << w.plan.pf_warm_cap << ",\n";
    s << "    \"df_t_base_ms\": " << w.plan.df_t_base_ms << ",\n";
    s << "    \"df_t_row_ms\": " << w.plan.df_t_row_ms << ",\n";
    s << "    \"df_t_5l_ms\": " << w.plan.df_t_5l_ms << ",\n";
    s << "    \"df_opt_mode\": " << w.plan.df_opt_mode << ",\n";
    s << "    \"warmup_graphs\": " << (w.plan.warmup_graphs ? "true" : "false") << ",\n";
    s << "    \"kv_ram_mode\": \"" << qe_pt::json_esc(w.plan.kv_ram_mode) << "\",\n";
    s << "    \"ram_floor_gib\": " << w.plan.ram_floor_gib << ",\n";
    s << "    \"disk_pause_busy\": " << (w.plan.disk_pause_busy ? "true" : "false") << ",\n";
    s << "    \"engram_threads\": " << w.plan.engram_threads << "\n";
    s << "  }\n";
    s << "}\n";
    return s.str();
}

inline bool parse_hy4_wisdom(const std::string& raw, Hy4ModelWisdom& out) {
    try {
        Json j = Json::parse(raw);
        if (j.type != Json::Obj) return false;
        auto get_s = [](const Json& o, const char* k, const std::string& def = "") -> std::string {
            auto it = o.obj.find(k); return (it != o.obj.end() && it->second.type == Json::Str) ? it->second.str : def;
        };
        auto get_d = [](const Json& o, const char* k, double def = 0.0) -> double {
            auto it = o.obj.find(k); return (it != o.obj.end() && it->second.type == Json::Num) ? it->second.num : def;
        };
        auto get_i = [](const Json& o, const char* k, int def = 0) -> int {
            auto it = o.obj.find(k); return (it != o.obj.end() && it->second.type == Json::Num) ? (int)std::llround(it->second.num) : def;
        };
        auto get_b = [](const Json& o, const char* k, bool def = false) -> bool {
            auto it = o.obj.find(k); return (it != o.obj.end() && it->second.type == Json::Bool) ? it->second.b : def;
        };

        if (get_s(j, "schema") != HY4_WISDOM_SCHEMA) return false;
        out = Hy4ModelWisdom{};
        out.schema = HY4_WISDOM_SCHEMA;
        out.created_utc = get_s(j, "created_utc");
        out.tune_duration_s = get_d(j, "tune_duration_s");
        out.key_sha256 = get_s(j, "key_sha256");

        auto ik = j.obj.find("key");
        if (ik == j.obj.end() || ik->second.type != Json::Obj) return false;
        const Json& kj = ik->second;
        out.key.hw_fp_sha256 = get_s(kj, "hw_fp_sha256");
        out.key.model_fp = get_s(kj, "model_fp");
        out.key.engine_build_id = get_s(kj, "engine_build_id");
        out.key.ngpu = get_i(kj, "ngpu", 4);
        out.key.p2p_active = get_b(kj, "p2p_active", true);
        out.key.max_ctx = get_i(kj, "max_ctx", 1048576);
        out.key.kv_in_ram = get_b(kj, "kv_in_ram", true);
        out.key.kv_q8 = get_b(kj, "kv_q8", false);
        out.key.xik_i8 = get_b(kj, "xik_i8", true);
        out.key.engram_ram = get_b(kj, "engram_ram", false);
        out.key.all_vram = get_b(kj, "all_vram", false);
        out.key.tp_groups = get_s(kj, "tp_groups", "auto");

        auto ib = j.obj.find("bench");
        if (ib != j.obj.end() && ib->second.type == Json::Obj) {
            const Json& bj = ib->second;
            auto it4 = bj.obj.find("cpu_q8_m_gbs");
            if (it4 != bj.obj.end() && it4->second.type == Json::Arr) {
                for (size_t i = 0; i < 4 && i < it4->second.arr.size(); i++) out.bench.cpu_q8_m_gbs[i] = it4->second.arr[i].num;
            }
            out.bench.cpu_l3_warm_speedup = get_d(bj, "cpu_l3_warm_speedup");
            out.bench.gpu_q8_h16_us = get_d(bj, "gpu_q8_h16_us");
            out.bench.gpu_q8_bf16_us = get_d(bj, "gpu_q8_bf16_us");
            out.bench.gpu_q8_h16_speedup = get_d(bj, "gpu_q8_h16_speedup");
            out.bench.gpu_q8_h16_r6_us = get_d(bj, "gpu_q8_h16_r6_us");
            out.bench.gpu_q8_bf16_r6_us = get_d(bj, "gpu_q8_bf16_r6_us");
            out.bench.gpu_q8_h16_r6_speedup = get_d(bj, "gpu_q8_h16_r6_speedup");
            out.bench.gpu_moe_res_us = get_d(bj, "gpu_moe_res_us");
            out.bench.gpu_moe_res_r6_us = get_d(bj, "gpu_moe_res_r6_us");
            out.bench.gpu_pf_i8_us = get_d(bj, "gpu_pf_i8_us");
            out.bench.gpu_pf_q8_us = get_d(bj, "gpu_pf_q8_us");
            out.bench.gpu_pf_i8_speedup = get_d(bj, "gpu_pf_i8_speedup");
            out.bench.gpu_pf_exp_a_ms = get_d(bj, "gpu_pf_exp_a_ms");
            out.bench.gpu_pf_exp_b_ms = get_d(bj, "gpu_pf_exp_b_ms");
            auto ih = bj.obj.find("gpu_head_us");
            if (ih != bj.obj.end() && ih->second.type == Json::Arr) {
                for (size_t i = 0; i < 8 && i < ih->second.arr.size(); i++) out.bench.gpu_head_us[i] = ih->second.arr[i].num;
            }
            out.bench.gpu_topk_fast_us = get_d(bj, "gpu_topk_fast_us");
            out.bench.gpu_dec_ar_host_us = get_d(bj, "gpu_dec_ar_host_us");
            out.bench.gpu_dec_ar_p2p_push_us = get_d(bj, "gpu_dec_ar_p2p_push_us");
            out.bench.gpu_dec_ar_p2p_rsag_us = get_d(bj, "gpu_dec_ar_p2p_rsag_us");
            out.bench.gpu_pf_ar_sm_us = get_d(bj, "gpu_pf_ar_sm_us");
            out.bench.gpu_pf_ar_dma_us = get_d(bj, "gpu_pf_ar_dma_us");
            out.bench.gpu_pf_ar_host_us = get_d(bj, "gpu_pf_ar_host_us");
            auto iro = bj.obj.find("gpu_pf_ring_order");
            if (iro != bj.obj.end() && iro->second.type == Json::Arr) {
                for (const auto& el : iro->second.arr) out.bench.gpu_pf_ring_order.push_back((int)std::llround(el.num));
            }
            out.bench.est_draft_plus_head_ms = get_d(bj, "est_draft_plus_head_ms");
        }

        auto ip = j.obj.find("plan");
        if (ip == j.obj.end() || ip->second.type != Json::Obj) return false;
        const Json& pj = ip->second;
        out.plan.cpu_threads = get_i(pj, "cpu_threads", 0);
        out.plan.cpu_spin_us = get_i(pj, "cpu_spin_us", 5000);
        out.plan.l3_cap_mb = get_i(pj, "l3_cap_mb", 24);
        out.plan.bar_touch = get_b(pj, "bar_touch", true);
        out.plan.cpu_pct_r1 = get_i(pj, "cpu_pct_r1", 70);
        out.plan.cpu_pct_batch = get_i(pj, "cpu_pct_batch", 65);
        out.plan.cpu_max_cnt_r1 = get_i(pj, "cpu_max_cnt_r1", 1);
        out.plan.cpu_max_cnt_batch = get_i(pj, "cpu_max_cnt_batch", 8);
        out.plan.cpu_lane_auto_off = get_b(pj, "cpu_lane_auto_off", false);
        out.plan.use_p2p_dec = get_b(pj, "use_p2p_dec", true);
        out.plan.use_p2p_dec_rsag = get_b(pj, "use_p2p_dec_rsag", true);
        out.plan.use_p2p_pf = get_b(pj, "use_p2p_pf", true);
        out.plan.use_p2p_pf_sm = get_b(pj, "use_p2p_pf_sm", true);
        auto ipr = pj.obj.find("pf_ring_order");
        if (ipr != pj.obj.end() && ipr->second.type == Json::Arr) {
            for (const auto& el : ipr->second.arr) out.plan.pf_ring_order.push_back((int)std::llround(el.num));
        }
        auto ig = pj.obj.find("auto_tp_groups");
        if (ig != pj.obj.end() && ig->second.type == Json::Arr) {
            for (const auto& el : ig->second.arr) out.plan.auto_tp_groups.push_back((int)std::llround(el.num));
        }
        out.plan.chunk = get_i(pj, "chunk", 8192);
        out.plan.pf_moe_i8 = get_b(pj, "pf_moe_i8", true);
        out.plan.pf_hybrid = get_b(pj, "pf_hybrid", false);
        out.plan.pf_cpu_max_m = get_i(pj, "pf_cpu_max_m", 12);
        out.plan.pf_cpu_bw_gbs = get_d(pj, "pf_cpu_bw_gbs", 90.0);
        out.plan.pfs_borrow_min_n = get_i(pj, "pfs_borrow_min_n", 512);
        out.plan.pfs_min_n = get_i(pj, "pfs_min_n", 512);
        out.plan.q8_h16 = get_b(pj, "q8_h16", true);
        out.plan.ar_early = get_b(pj, "ar_early", true);
        out.plan.bg_bound = get_b(pj, "bg_bound", true);
        out.plan.admit_step_cap = get_i(pj, "admit_step_cap", 84);
        out.plan.pf_warm_cap = get_i(pj, "pf_warm_cap", 64);
        out.plan.df_t_base_ms = get_d(pj, "df_t_base_ms", 17.2);
        out.plan.df_t_row_ms = get_d(pj, "df_t_row_ms", 2.4);
        out.plan.df_t_5l_ms = get_d(pj, "df_t_5l_ms", 2.6);
        out.plan.df_opt_mode = get_i(pj, "df_opt_mode", 0);
        out.plan.warmup_graphs = get_b(pj, "warmup_graphs", false);
        out.plan.kv_ram_mode = get_s(pj, "kv_ram_mode", "ram");
        out.plan.ram_floor_gib = get_d(pj, "ram_floor_gib", 8.0);
        out.plan.disk_pause_busy = get_b(pj, "disk_pause_busy", true);
        out.plan.engram_threads = get_i(pj, "engram_threads", 8);
        out.valid = true;
        return true;
    } catch (...) {
        return false;
    }
}

inline void print_hy4_wisdom_summary(const Hy4ModelWisdom& w) {
    const auto& p = w.plan;
    std::string rstr = "identity";
    if (!p.pf_ring_order.empty()) {
        rstr.clear();
        for (size_t i = 0; i < p.pf_ring_order.size(); i++) {
            if (i) rstr += "-";
            rstr += std::to_string(p.pf_ring_order[i]);
        }
    }
    fprintf(stderr,
            "[perf-tuner] L2 Model Wisdom MW_Hy4.1_W8A16 (%s, key=%s, %.2f s):\n"
            "  CPU lane : th=%d spin=%dus l3_cap=%dMB bar_touch=%d pct=%d/%d%% auto_off=%d | Q8_R1/2/4/8=%.1f/%.1f/%.1f/%.1f GB/s (L3 %.2fx)\n"
            "  GPU/Comm : dec_p2p=%d(rsag=%d, ar p2p=%.1f/rsag=%.1f/host=%.1f us) pf_p2p=%d(sm=%d ring=%s, sm=%.0f/dma=%.0f/host=%.0f us)\n"
            "  Kernels  : q8_h16=%d (R1=%.2fx R6=%.2fx) pf_i8=%d (%.2fx) | chunk=%d pf_hyb=%d(m<=%d) admit=%d df=%.1f/%.2fms eg_th=%d floor=%.0fGiB\n",
            w.loaded_from_cache ? "CACHED <1 ms" : "CALIBRATED",
            w.key_sha256.substr(0, 12).c_str(), w.tune_duration_s,
            p.cpu_threads, p.cpu_spin_us, p.l3_cap_mb, (int)p.bar_touch, p.cpu_pct_r1, p.cpu_pct_batch,
            (int)p.cpu_lane_auto_off,
            w.bench.cpu_q8_m_gbs[0], w.bench.cpu_q8_m_gbs[1], w.bench.cpu_q8_m_gbs[2], w.bench.cpu_q8_m_gbs[3],
            w.bench.cpu_l3_warm_speedup,
            (int)p.use_p2p_dec, (int)p.use_p2p_dec_rsag,
            w.bench.gpu_dec_ar_p2p_push_us, w.bench.gpu_dec_ar_p2p_rsag_us, w.bench.gpu_dec_ar_host_us,
            (int)p.use_p2p_pf, (int)p.use_p2p_pf_sm, rstr.c_str(),
            w.bench.gpu_pf_ar_sm_us, w.bench.gpu_pf_ar_dma_us, w.bench.gpu_pf_ar_host_us,
            (int)p.q8_h16, w.bench.gpu_q8_h16_speedup, w.bench.gpu_q8_h16_r6_speedup,
            (int)p.pf_moe_i8, w.bench.gpu_pf_i8_speedup,
            p.chunk, (int)p.pf_hybrid, p.pf_cpu_max_m, p.admit_step_cap,
            p.df_t_base_ms, p.df_t_row_ms, p.engram_threads, p.ram_floor_gib);
}

}  // namespace hy4
