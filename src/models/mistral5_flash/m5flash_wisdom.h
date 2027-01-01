#pragma once
// QEngine Performance Tuner — Level 2: Model Wisdom for Mistral 5 Flash (MW_Mistral5_Flash)
// Schema: "qe-wisdom-m5flash-1"
//
// Pure C++17 (zero CUDA runtime dependency in this header — compiles with both g++ and nvcc so
// zero-GPU multi-rig unit tests can validate every derivation formula across 9+ rig archetypes).
// Replaces hardcoded single-rig assumptions across prefill, decode collectives, CPU lane, MTP
// Huber-RLS drafting, CUDA graph warming, and heterogeneous VRAM/PCIe balancing.

#include "../../common/perf_tuner/hw_profile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace m5 {

static constexpr const char* M5_WISDOM_SCHEMA = "qe-wisdom-m5flash-1";
// Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) expert footprint:
// 2 * EH(7168) * LAT(1536) * 17 / 32 = 11,698,176 B = 11.698176 MB (11.156 MiB)
static constexpr double M5_EXPERT_MB_FP4 = 11.698176;

struct M5WisdomKey {
    std::string hw_fp_sha256;
    std::string model_fp;        // checkpoint params.json + shard layout hash
    std::string engine_build_id; // build_id or schema tag
    int ngpu = 4;
    bool p2p_active = false;
    int max_ctx = 1048576;
    bool w8_trunk = true;
    bool w2_col = true;
    bool kv_uni = true;
    std::string tp_groups;       // explicit M5_TP_GROUPS or "auto"

    std::string canonical_string() const {
        std::ostringstream ss;
        ss << "hw=" << hw_fp_sha256 << "|model=" << model_fp << "|build=" << engine_build_id
           << "|ng=" << ngpu << "|p2p=" << (p2p_active ? 1 : 0) << "|ctx=" << max_ctx
           << "|w8=" << (w8_trunk ? 1 : 0) << "|w2c=" << (w2_col ? 1 : 0)
           << "|kvu=" << (kv_uni ? 1 : 0) << "|tpg=" << (tp_groups.empty() ? "auto" : tp_groups);
        return ss.str();
    }
    std::string sha256() const { return qe_pt::sha256_hex(canonical_string()); }
};

inline std::vector<std::string> diff_m5_wisdom_keys(const M5WisdomKey& a, const M5WisdomKey& b) {
    std::vector<std::string> d;
    if (a.hw_fp_sha256 != b.hw_fp_sha256)
        d.push_back("L1 Hardware Profile changed (" + a.hw_fp_sha256.substr(0, 12) + " -> " + b.hw_fp_sha256.substr(0, 12) + ")");
    if (a.model_fp != b.model_fp)
        d.push_back("Model checkpoint changed (" + a.model_fp + " -> " + b.model_fp + ")");
    if (a.engine_build_id != b.engine_build_id)
        d.push_back("Engine build changed (" + a.engine_build_id + " -> " + b.engine_build_id + ")");
    if (a.ngpu != b.ngpu)
        d.push_back("GPU count TP changed (" + std::to_string(a.ngpu) + " -> " + std::to_string(b.ngpu) + ")");
    if (a.p2p_active != b.p2p_active)
        d.push_back(std::string("P2P mode changed (") + (a.p2p_active ? "P2P ON" : "P2P OFF") + " -> " + (b.p2p_active ? "P2P ON" : "P2P OFF") + ")");
    if (a.max_ctx != b.max_ctx)
        d.push_back("Context limit max_ctx changed (" + std::to_string(a.max_ctx) + " -> " + std::to_string(b.max_ctx) + ")");
    if (a.w8_trunk != b.w8_trunk)
        d.push_back(std::string("Trunk precision changed (") + (a.w8_trunk ? "W8A16" : "BF16") + " -> " + (b.w8_trunk ? "W8A16" : "BF16") + ")");
    if (a.w2_col != b.w2_col)
        d.push_back(std::string("W2 layout changed (") + (a.w2_col ? "W2_COL" : "row-major") + " -> " + (b.w2_col ? "W2_COL" : "row-major") + ")");
    if (a.kv_uni != b.kv_uni)
        d.push_back(std::string("KV mode changed (") + (a.kv_uni ? "unified" : "split") + " -> " + (b.kv_uni ? "unified" : "split") + ")");
    if (a.tp_groups != b.tp_groups)
        d.push_back("TP groups changed (" + (a.tp_groups.empty() ? "auto" : a.tp_groups) + " -> " + (b.tp_groups.empty() ? "auto" : b.tp_groups) + ")");
    return d;
}

// Level 2 empirical micro-benchmark measurements (0 = not measured -> physics-grounded L1 derivation)
struct M5WisdomBench {
    double cpu_mxfp4_m_gbs[4] = {0, 0, 0, 0};   // M = 1, 2, 4, 8 real W2_COL MXFP4 CPU throughput (GB/s)
    double cpu_row_m1_gbs = 0.0;                 // M = 1 row-major MXFP4 CPU throughput (GB/s)
    double cpu_w2col_speedup = 0.0;              // W2_COL (80% CReLU^2 sparse) vs row-major speedup
    double gpu_deq_fp4_us = 0.0;                 // 1x k_moe_dequant latency (us)
    double gpu_pf_cublas_a_ms = 0.0;             // prefill 1x expert deq + W1/W2 cuBLAS = a + b*m (ms)
    double gpu_pf_cublas_b_ms = 0.0;
    double gpu_relayout_us[3] = {0, 0, 0};       // k_moe_relayout_n at {1xSM, 2xSM, 4xSM} blocks (us)
    int gpu_relayout_best_mult = 0;              // winning SM multiplier (1, 2, or 4)
    double gpu_dec_ar_p2p_us = 0.0;              // D=5632 BF16 decode AR on P2P under live DDR load (us)
    double gpu_dec_ar_host_us = 0.0;             // D=5632 BF16 decode AR on Host under live DDR load (us)
    double gpu_pf_ar_p2p_us = 0.0;               // topology-optimal Ring PeerDMA prefill AR (us)
    double gpu_pf_ar_host_us = 0.0;              // simultaneous R-way host DMA prefill AR (us)
    std::vector<int> gpu_pf_ring_order;          // fastest ring permutation discovered on this PCIe/NVLink fabric
    double gpu_w8_gemv_us = 0.0;                 // representative W8A16 trunk GEMV latency (us)
    double est_step_gap_ms = 0.0;                // estimated inter-step head+MTP gap (ms)
};

// Complete Level 2 Derived Engine Plan for Mistral 5 Flash
struct M5WisdomPlan {
    // 1. Prefill & Hybrid CPU+GPU Scheduler
    int max_chunk = 16384;
    bool pf_hybrid = true;
    int pf_cpu_maxn = 48;
    float pf_cpu_tbase = 110.f;
    float pf_cpu_ttok = 14.0f;
    float pf_gpu_texp = 115.f;
    float pf_cpu_maxfrac = 0.35f;
    bool pf_comm_p2p = false;       // topology-optimal Ring PeerDMA prefill AR (BF16 + FP32)
    std::vector<int> pf_ring_order; // winning ring permutation (empty = identity 0..R-1)
    int admit_prefill = 384;

    // 2. Decode Collectives, Stream Priority & Heterogeneous GPU Balancing
    bool decode_comm_host = true;   // true = pinned mapped host AR; false = GPU0 P2P AR
    int relayout_blocks = 164;      // SM-capped k_moe_relayout_n blocks (never preempt compute SMs)
    std::vector<int> auto_tp_weights; // empty = uniform; non-empty only for true mixed-VRAM or >=1.8x PCIe asym
    double pcie_bal_thresh = 1.80;
    double vram_bal_thresh = 1.15;

    // 3. CPU Lane, Topology & ISA
    int cpu_threads = 0;            // 0 = topology auto; otherwise L1 dram_optimal_threads clamped
    int cpu_spin_us = 3000;         // strictly 0 when tp_lane_shared!
    bool w2_col = true;
    int l3_effective_mib = 128;

    // 4. Online Huber-RLS MTP Speculative Pruning (M5_DF_OPT=2)
    int df_opt_mode = 2;            // 2 = Huber-clamped online RLS + [1.0, 1.8] cal_eff
    double df_fixed_ms = 7.0;
    double df_row_ms = 5.2;
    double df_draft_ms = 1.0;

    // 5. Memory, VMM, CUDA Graphs & Background I/O
    std::string kv_ram_mode = "auto";
    double ram_floor_gib = 8.0;
    bool warmup_graphs = true;
    bool disk_pause_busy = true;
    int admit_decode = 16;
    int rebal_every = 4;
};

struct M5ModelWisdom {
    std::string schema = M5_WISDOM_SCHEMA;
    std::string created_utc;
    double tune_duration_s = 0.0;
    std::string key_sha256;
    M5WisdomKey key;
    M5WisdomBench bench;
    M5WisdomPlan plan;
    bool loaded_from_cache = false;
    bool valid = false;
    std::string source_path;
};

struct ActiveM5Wisdom {
    bool active = false;
    M5WisdomPlan p;
};
inline ActiveM5Wisdom& active_m5_wisdom() {
    static ActiveM5Wisdom w;
    return w;
}

// Compute balanced integer TP weights for genuinely heterogeneous VRAM / PCIe rigs.
// Returns empty vector (= uniform) for symmetric rigs so symmetric cards never lose slots.
inline std::vector<int> derive_auto_tp_weights(const qe_pt::HwProfile& hw, double vram_thresh = 1.15, double pcie_thresh = 1.80) {
    const int R = (int)hw.fp.gpus.size();
    if (R <= 1) return {};
    long long vmin = hw.fp.gpus[0].vram_total_mib, vmax = vmin;
    for (int i = 1; i < R; i++) {
        vmin = std::min(vmin, hw.fp.gpus[i].vram_total_mib);
        vmax = std::max(vmax, hw.fp.gpus[i].vram_total_mib);
    }
    const bool mixed_vram = (vmin > 0 && vmax >= vmin + 1536 && ((double)vmax / (double)vmin) >= vram_thresh);

    bool mixed_pcie = false;
    const auto& h2d = !hw.interconnect.pcie_h2d_simul_loaded_gbs.empty()
                          ? hw.interconnect.pcie_h2d_simul_loaded_gbs
                          : hw.interconnect.pcie_h2d_simul_idle_gbs;
    double bmin = 1e18, bmax = 0.0;
    if ((int)h2d.size() == R) {
        for (double v : h2d) {
            if (v > 0.5) { bmin = std::min(bmin, v); bmax = std::max(bmax, v); }
        }
        if (bmin < 1e17 && bmax > 0.5 && (bmax / bmin) >= pcie_thresh) mixed_pcie = true;
    }
    if (!mixed_vram && !mixed_pcie) return {};

    // Normalize weights to small positive integers in [1..8] so split_weighted() stays aligned on 128-col chunks.
    std::vector<double> raw(R, 1.0);
    for (int i = 0; i < R; i++) {
        double v_w = (mixed_vram && vmin > 0) ? ((double)hw.fp.gpus[i].vram_total_mib / (double)vmin) : 1.0;
        double p_w = (mixed_pcie && i < (int)h2d.size() && bmin > 0.5) ? std::sqrt(std::max(1.0, h2d[i] / bmin)) : 1.0;
        raw[i] = mixed_vram ? v_w : p_w;
    }
    double rmin = *std::min_element(raw.begin(), raw.end());
    std::vector<int> w(R, 2);
    bool any_diff = false;
    for (int i = 0; i < R; i++) {
        w[i] = std::clamp((int)std::llround((raw[i] / std::max(0.1, rmin)) * 2.0), 1, 8);
        if (i > 0 && w[i] != w[0]) any_diff = true;
    }
    return any_diff ? w : std::vector<int>{};
}

// ---- Physics-Grounded L1 + L2 -> M5WisdomPlan Derivation Engine ----
inline M5WisdomPlan derive_m5_wisdom_plan(const qe_pt::HwProfile& hw, const M5WisdomKey& key, const M5WisdomBench& b,
                                          bool tp_lane_shared = false, long long min_card_vram_mib = 0) {
    M5WisdomPlan p;

    int min_sm = 82;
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
    double mean_h2d_loaded = 13.0;
    double mean_h2d_idle = 16.0;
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
    const bool has_avx2 = hw.fp.isa_flags.find("avx2") != std::string::npos;
    const bool has_avx512 = hw.fp.isa_flags.find("avx512bw") != std::string::npos ||
                            hw.fp.isa_flags.find("avx512f") != std::string::npos;
    const double hbm_scale = std::clamp(800.0 / std::max(150.0, mean_hbm_gbs), 0.25, 4.0);
    const double tc_scale  = std::clamp(120.0 / std::max(20.0, mean_bf16_tflops), 0.20, 4.0);
    const int R = std::max(1, key.ngpu);

    // ---- 1. Prefill Chunk Cap & Hybrid CPU+GPU Scheduler ----
    // 16384 on >= 24 GiB cards amortizes Mistral 5's 206 GiB cold-expert PCIe stream across 2x tokens (0 decode VRAM cost
    // via lend/unlend, with automatic step-down at extreme context); 8192 on 20-23 GiB; 4096 on < 20 GiB.
    p.max_chunk = (vram_min_mib < 20480) ? 4096 : (vram_min_mib < 24000 ? 8192 : 16384);
    p.w2_col = key.w2_col;
    p.l3_effective_mib = hw.cpu.l3_effective_mib > 0 ? hw.cpu.l3_effective_mib : 64;

    const int eff_pcores = hw.fp.cpu_pcores > 0 ? hw.fp.cpu_pcores : std::max(1, hw.fp.cpu_physical);
    p.pf_hybrid = has_avx2 && (eff_pcores >= 4);
    // Guard against both transient host CPU contention (<35% L1 DRAM) and single-expert L3 cache hits (>115% L1 DRAM)
    const double cpu_bw_fallback = dram_peak * (has_avx512 ? 1.05 : 0.92);
    const double cpu_bw = (b.cpu_mxfp4_m_gbs[0] >= std::max(15.0, dram_peak * 0.35))
                        ? std::min(b.cpu_mxfp4_m_gbs[0], dram_peak * 1.15)
                        : cpu_bw_fallback;
    // Time for CPU to stream 1 cold expert (11.70 MB, W2_COL skips ~75% of W2 -> ~7.3 MB effective read)
    const double eff_exp_mb = p.w2_col ? (M5_EXPERT_MB_FP4 * 0.65) : M5_EXPERT_MB_FP4;
    p.pf_cpu_tbase = (float)std::clamp((eff_exp_mb / std::max(15.0, cpu_bw)) * 1000.0, 30.0, 450.0);
    p.pf_cpu_ttok  = (float)std::clamp((has_avx512 ? 9.5 : 14.0) * (100.0 / std::max(25.0, cpu_bw)), 4.0, 45.0);
    // GPU per-cold-expert time = max(PCIe H2D transfer of EXPB/R, deq + cuBLAS floor)
    const double slice_mb = M5_EXPERT_MB_FP4 / (double)R;
    const double h2d_us = (slice_mb / std::max(3.0, std::max(mean_h2d_loaded, mean_h2d_idle * 0.85))) * 1000.0;
    const double gpu_comp_us = (b.gpu_pf_cublas_a_ms > 0.01) ? (b.gpu_pf_cublas_a_ms * 1000.0) : (60.0 * hbm_scale);
    p.pf_gpu_texp = (float)std::clamp(std::max(h2d_us, gpu_comp_us), 35.0, 600.0);
    p.pf_cpu_maxn = p.pf_hybrid ? (has_avx512 ? 64 : (dram_peak >= 140.0 ? 56 : 48)) : 0;
    p.pf_cpu_maxfrac = p.pf_hybrid ? 0.35f : 0.0f;

    // Prefill AllReduce transport: topology-optimal Ring PeerDMA (async cudaEvent, 0 host syncs, 0 DDR4 traffic!)
    // Enabled whenever P2P is active AND the winning ring permutation beats simultaneous host D2H+H2D by >=10%.
    if (key.p2p_active && R >= 2) {
        if (b.gpu_pf_ar_p2p_us > 1.0 && b.gpu_pf_ar_host_us > 1.0) {
            p.pf_comm_p2p = (b.gpu_pf_ar_p2p_us < b.gpu_pf_ar_host_us * 0.90);
        } else {
            p.pf_comm_p2p = (hw.interconnect.p2p_sm_push_mean_gbs > std::max(18.0, mean_h2d_idle * 1.05));
        }
        if ((int)b.gpu_pf_ring_order.size() == R) p.pf_ring_order = b.gpu_pf_ring_order;
    } else {
        p.pf_comm_p2p = false;
    }
    p.admit_prefill = (vram_min_mib < 20480) ? 256 : 384;

    // ---- 2. Decode Collectives, SM-Capped Relayout & Heterogeneous GPU Balancing ----
    // Decide GPU0-Hub P2P vs pinned Host-RAM decode AR at real T=4 verify payload (45 KiB) UNDER live DDR4/L3 load!
    // P2P keeps 92 decode AllReduces off the host Infinity Fabric / L3 so 24 CPU cores sustain ~138-148 GB/s cold-expert
    // streaming (idle-CPU probes mislead by ~10-25% because Host-Hub contends with the CPU lane!). Only choose Host-RAM
    // on a P2P-capable rig if Host beats P2P by >=30% even under full host DDR4 streaming contention.
    if (!key.p2p_active || R <= 1) {
        p.decode_comm_host = true;
    } else if (b.gpu_dec_ar_p2p_us > 1.0 && b.gpu_dec_ar_host_us > 1.0) {
        p.decode_comm_host = (b.gpu_dec_ar_host_us < b.gpu_dec_ar_p2p_us * 0.70);
    } else if (hw.interconnect.ring_p2p_loaded_us > 0.1 && hw.interconnect.ring_host_loaded_us > 0.1) {
        p.decode_comm_host = (hw.interconnect.ring_host_loaded_us < hw.interconnect.ring_p2p_loaded_us * 0.70);
    } else {
        p.decode_comm_host = false;
    }

    // SM-capped background k_moe_relayout_n blocks (default 1x SM so background admission never preempts decode SMs)
    const int rel_mult = (b.gpu_relayout_best_mult == 2) ? 2 : 1;
    p.relayout_blocks = std::clamp(min_sm * rel_mult, 32, 192);

    p.auto_tp_weights = derive_auto_tp_weights(hw, p.vram_bal_thresh, p.pcie_bal_thresh);

    // ---- 3. CPU Lane Threading & Spin Window ----
    // MXFP4 W2_COL is compute + 12-tile load-balanced (NOT pure STREAM copy): use all dedicated physical P-cores
    // up to the socket barrier cap (32 on 1P / 48 on 2P+) rather than clamping down to L1's pure-STREAM thread count.
    const int auto_cap = (hw.fp.numa_nodes > 1) ? 48 : 32;
    const int auto_os = (hw.fp.cpu_physical >= 28) ? 4 : ((hw.fp.cpu_physical >= 12) ? 2 : 1);
    const int avail_p = std::max(0, eff_pcores - (hw.fp.cpu_ecores >= auto_os ? 0 : auto_os) - (eff_pcores >= R + 12 ? R : 0));
    if (avail_p >= 4) {
        p.cpu_threads = std::min(avail_p, auto_cap);
    } else {
        p.cpu_threads = 0; // let build_cpu_core_map() decide exact core set
    }
    if (tp_lane_shared) {
        p.cpu_spin_us = 0;
    } else {
        const double gap_ms = (b.est_step_gap_ms > 0.5) ? b.est_step_gap_ms : (2.2 * hbm_scale);
        p.cpu_spin_us = std::clamp((int)std::llround(gap_ms * 1400.0), 2000, 8000);
    }

    // ---- 4. Online Huber-RLS MTP Speculative Pruning (M5_DF_OPT=2) Priors ----
    // Seeded from forced-R OLS scaling (t(R) ~ 8.5 + 3.2*R ms @ 4x3090, MTP pass ~ 1.8 ms).
    p.df_opt_mode = 2;
    const double tp_scale = std::clamp(4.0 / (double)R, 0.45, 2.8);
    const double dram_scale = std::clamp(100.0 / std::max(25.0, cpu_bw), 0.35, 3.0);
    p.df_fixed_ms = std::clamp(8.5 * hbm_scale * std::sqrt(tp_scale), 2.5, 40.0);
    p.df_row_ms   = std::clamp(3.2 * dram_scale, 1.0, 30.0);
    p.df_draft_ms = std::clamp(1.8 * hbm_scale * std::sqrt(tp_scale), 0.4, 8.0);
    (void)tc_scale;

    // ---- 5. Memory, VMM, Graphs & Disk ----
    const long long total_vram_mib = vram_min_mib * (long long)R;
    // If all 206 GiB experts + trunk + 1M KV fit in VRAM (e.g. 4x96GB / 8x48GB / 8x80GB), prefer VRAM KV for short ctx
    p.kv_ram_mode = (total_vram_mib >= 320000 && key.max_ctx <= 262144) ? "vram" : "auto";
    p.ram_floor_gib = (hw.fp.ram_total_mib > 0 && hw.fp.ram_total_mib < 260000) ? 4.0 : 8.0;
    p.warmup_graphs = (vram_min_mib >= 16384);
    p.disk_pause_busy = true;
    // Scale decode admission budget to PCIe H2D link speed (32 on Gen4/5 closes domain-switch Belady gap; 12 on slow risers)
    p.admit_decode = (mean_h2d_loaded < 8.0) ? 12 : 32;
    p.rebal_every = (mean_h2d_loaded < 8.0) ? 6 : 4;
    return p;
}

// ---- JSON Serialization & Parsing (qe-wisdom-m5flash-1) ----
inline std::string serialize_m5_wisdom(const M5ModelWisdom& w) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\n"
      << "  \"schema\": \"" << M5_WISDOM_SCHEMA << "\",\n"
      << "  \"created_utc\": \"" << qe_pt::json_esc(w.created_utc) << "\",\n"
      << "  \"tune_duration_s\": " << w.tune_duration_s << ",\n"
      << "  \"key_sha256\": \"" << w.key_sha256 << "\",\n"
      << "  \"key\": {\n"
      << "    \"hw_fp_sha256\": \"" << w.key.hw_fp_sha256 << "\",\n"
      << "    \"model_fp\": \"" << qe_pt::json_esc(w.key.model_fp) << "\",\n"
      << "    \"engine_build_id\": \"" << qe_pt::json_esc(w.key.engine_build_id) << "\",\n"
      << "    \"ngpu\": " << w.key.ngpu << ",\n"
      << "    \"p2p_active\": " << (w.key.p2p_active ? "true" : "false") << ",\n"
      << "    \"max_ctx\": " << w.key.max_ctx << ",\n"
      << "    \"w8_trunk\": " << (w.key.w8_trunk ? "true" : "false") << ",\n"
      << "    \"w2_col\": " << (w.key.w2_col ? "true" : "false") << ",\n"
      << "    \"kv_uni\": " << (w.key.kv_uni ? "true" : "false") << ",\n"
      << "    \"tp_groups\": \"" << qe_pt::json_esc(w.key.tp_groups) << "\"\n"
      << "  },\n"
      << "  \"bench\": {\n"
      << "    \"cpu_mxfp4_m_gbs\": [" << w.bench.cpu_mxfp4_m_gbs[0] << ", " << w.bench.cpu_mxfp4_m_gbs[1]
      << ", " << w.bench.cpu_mxfp4_m_gbs[2] << ", " << w.bench.cpu_mxfp4_m_gbs[3] << "],\n"
      << "    \"cpu_row_m1_gbs\": " << w.bench.cpu_row_m1_gbs << ",\n"
      << "    \"cpu_w2col_speedup\": " << w.bench.cpu_w2col_speedup << ",\n"
      << "    \"gpu_deq_fp4_us\": " << w.bench.gpu_deq_fp4_us << ",\n"
      << "    \"gpu_pf_cublas_a_ms\": " << w.bench.gpu_pf_cublas_a_ms << ",\n"
      << "    \"gpu_pf_cublas_b_ms\": " << std::setprecision(6) << w.bench.gpu_pf_cublas_b_ms << std::setprecision(4) << ",\n"
      << "    \"gpu_relayout_us\": [" << w.bench.gpu_relayout_us[0] << ", " << w.bench.gpu_relayout_us[1]
      << ", " << w.bench.gpu_relayout_us[2] << "],\n"
      << "    \"gpu_relayout_best_mult\": " << w.bench.gpu_relayout_best_mult << ",\n"
      << "    \"gpu_dec_ar_p2p_us\": " << w.bench.gpu_dec_ar_p2p_us << ",\n"
      << "    \"gpu_dec_ar_host_us\": " << w.bench.gpu_dec_ar_host_us << ",\n"
      << "    \"gpu_pf_ar_p2p_us\": " << w.bench.gpu_pf_ar_p2p_us << ",\n"
      << "    \"gpu_pf_ar_host_us\": " << w.bench.gpu_pf_ar_host_us << ",\n"
      << "    \"gpu_pf_ring_order\": [";
    for (size_t i = 0; i < w.bench.gpu_pf_ring_order.size(); i++)
        o << (i ? ", " : "") << w.bench.gpu_pf_ring_order[i];
    o << "],\n"
      << "    \"gpu_w8_gemv_us\": " << w.bench.gpu_w8_gemv_us << ",\n"
      << "    \"est_step_gap_ms\": " << w.bench.est_step_gap_ms << "\n"
      << "  },\n"
      << "  \"plan\": {\n"
      << "    \"max_chunk\": " << w.plan.max_chunk << ",\n"
      << "    \"pf_hybrid\": " << (w.plan.pf_hybrid ? "true" : "false") << ",\n"
      << "    \"pf_cpu_maxn\": " << w.plan.pf_cpu_maxn << ",\n"
      << "    \"pf_cpu_tbase\": " << w.plan.pf_cpu_tbase << ",\n"
      << "    \"pf_cpu_ttok\": " << w.plan.pf_cpu_ttok << ",\n"
      << "    \"pf_gpu_texp\": " << w.plan.pf_gpu_texp << ",\n"
      << "    \"pf_cpu_maxfrac\": " << w.plan.pf_cpu_maxfrac << ",\n"
      << "    \"pf_comm_p2p\": " << (w.plan.pf_comm_p2p ? "true" : "false") << ",\n"
      << "    \"pf_ring_order\": [";
    for (size_t i = 0; i < w.plan.pf_ring_order.size(); i++)
        o << (i ? ", " : "") << w.plan.pf_ring_order[i];
    o << "],\n"
      << "    \"admit_prefill\": " << w.plan.admit_prefill << ",\n"
      << "    \"decode_comm_host\": " << (w.plan.decode_comm_host ? "true" : "false") << ",\n"
      << "    \"relayout_blocks\": " << w.plan.relayout_blocks << ",\n"
      << "    \"auto_tp_weights\": [";
    for (size_t i = 0; i < w.plan.auto_tp_weights.size(); i++)
        o << (i ? ", " : "") << w.plan.auto_tp_weights[i];
    o << "],\n"
      << "    \"pcie_bal_thresh\": " << w.plan.pcie_bal_thresh << ",\n"
      << "    \"vram_bal_thresh\": " << w.plan.vram_bal_thresh << ",\n"
      << "    \"cpu_threads\": " << w.plan.cpu_threads << ",\n"
      << "    \"cpu_spin_us\": " << w.plan.cpu_spin_us << ",\n"
      << "    \"w2_col\": " << (w.plan.w2_col ? "true" : "false") << ",\n"
      << "    \"l3_effective_mib\": " << w.plan.l3_effective_mib << ",\n"
      << "    \"df_opt_mode\": " << w.plan.df_opt_mode << ",\n"
      << "    \"df_fixed_ms\": " << w.plan.df_fixed_ms << ",\n"
      << "    \"df_row_ms\": " << w.plan.df_row_ms << ",\n"
      << "    \"df_draft_ms\": " << w.plan.df_draft_ms << ",\n"
      << "    \"kv_ram_mode\": \"" << qe_pt::json_esc(w.plan.kv_ram_mode) << "\",\n"
      << "    \"ram_floor_gib\": " << w.plan.ram_floor_gib << ",\n"
      << "    \"warmup_graphs\": " << (w.plan.warmup_graphs ? "true" : "false") << ",\n"
      << "    \"disk_pause_busy\": " << (w.plan.disk_pause_busy ? "true" : "false") << ",\n"
      << "    \"admit_decode\": " << w.plan.admit_decode << ",\n"
      << "    \"rebal_every\": " << w.plan.rebal_every << "\n"
      << "  }\n"
      << "}\n";
    return o.str();
}

inline bool parse_m5_wisdom(const std::string& raw, M5ModelWisdom& w) {
    try {
        Json j = Json::parse(raw);
        if (!j.has("schema") || j["schema"].str != M5_WISDOM_SCHEMA) return false;
        auto sget = [](const Json& o, const char* k, const std::string& def = "") { return o.has(k) ? o[k].str : def; };
        auto iget = [](const Json& o, const char* k, long long def = 0) { return o.has(k) ? (long long)o[k].i() : def; };
        auto dget = [](const Json& o, const char* k, double def = 0.0) { return o.has(k) ? o[k].num : def; };
        auto bget = [](const Json& o, const char* k, bool def = false) { return o.has(k) ? o[k].b : def; };

        w = M5ModelWisdom{};
        w.created_utc = sget(j, "created_utc");
        w.tune_duration_s = dget(j, "tune_duration_s");
        w.key_sha256 = sget(j, "key_sha256");

        const Json& jk = j["key"];
        w.key.hw_fp_sha256 = sget(jk, "hw_fp_sha256");
        w.key.model_fp = sget(jk, "model_fp");
        w.key.engine_build_id = sget(jk, "engine_build_id");
        w.key.ngpu = (int)iget(jk, "ngpu", 4);
        w.key.p2p_active = bget(jk, "p2p_active");
        w.key.max_ctx = (int)iget(jk, "max_ctx", 1048576);
        w.key.w8_trunk = bget(jk, "w8_trunk", true);
        w.key.w2_col = bget(jk, "w2_col", true);
        w.key.kv_uni = bget(jk, "kv_uni", true);
        w.key.tp_groups = sget(jk, "tp_groups");

        if (j.has("bench")) {
            const Json& jb = j["bench"];
            if (jb.has("cpu_mxfp4_m_gbs"))
                for (size_t i = 0; i < 4 && i < jb["cpu_mxfp4_m_gbs"].arr.size(); i++)
                    w.bench.cpu_mxfp4_m_gbs[i] = jb["cpu_mxfp4_m_gbs"].arr[i].num;
            w.bench.cpu_row_m1_gbs = dget(jb, "cpu_row_m1_gbs");
            w.bench.cpu_w2col_speedup = dget(jb, "cpu_w2col_speedup");
            w.bench.gpu_deq_fp4_us = dget(jb, "gpu_deq_fp4_us");
            w.bench.gpu_pf_cublas_a_ms = dget(jb, "gpu_pf_cublas_a_ms");
            w.bench.gpu_pf_cublas_b_ms = dget(jb, "gpu_pf_cublas_b_ms");
            if (jb.has("gpu_relayout_us"))
                for (size_t i = 0; i < 3 && i < jb["gpu_relayout_us"].arr.size(); i++)
                    w.bench.gpu_relayout_us[i] = jb["gpu_relayout_us"].arr[i].num;
            w.bench.gpu_relayout_best_mult = (int)iget(jb, "gpu_relayout_best_mult");
            w.bench.gpu_dec_ar_p2p_us = dget(jb, "gpu_dec_ar_p2p_us");
            w.bench.gpu_dec_ar_host_us = dget(jb, "gpu_dec_ar_host_us");
            w.bench.gpu_pf_ar_p2p_us = dget(jb, "gpu_pf_ar_p2p_us");
            w.bench.gpu_pf_ar_host_us = dget(jb, "gpu_pf_ar_host_us");
            w.bench.gpu_pf_ring_order.clear();
            if (jb.has("gpu_pf_ring_order"))
                for (const auto& x : jb["gpu_pf_ring_order"].arr) w.bench.gpu_pf_ring_order.push_back((int)x.i());
            w.bench.gpu_w8_gemv_us = dget(jb, "gpu_w8_gemv_us");
            w.bench.est_step_gap_ms = dget(jb, "est_step_gap_ms");
        }

        const Json& jp = j["plan"];
        w.plan.max_chunk = (int)iget(jp, "max_chunk", 16384);
        w.plan.pf_hybrid = bget(jp, "pf_hybrid", true);
        w.plan.pf_cpu_maxn = (int)iget(jp, "pf_cpu_maxn", 48);
        w.plan.pf_cpu_tbase = (float)dget(jp, "pf_cpu_tbase", 110.0);
        w.plan.pf_cpu_ttok = (float)dget(jp, "pf_cpu_ttok", 14.0);
        w.plan.pf_gpu_texp = (float)dget(jp, "pf_gpu_texp", 115.0);
        w.plan.pf_cpu_maxfrac = (float)dget(jp, "pf_cpu_maxfrac", 0.35);
        w.plan.pf_comm_p2p = bget(jp, "pf_comm_p2p", false);
        w.plan.pf_ring_order.clear();
        if (jp.has("pf_ring_order"))
            for (const auto& x : jp["pf_ring_order"].arr) w.plan.pf_ring_order.push_back((int)x.i());
        w.plan.admit_prefill = (int)iget(jp, "admit_prefill", 384);
        w.plan.decode_comm_host = bget(jp, "decode_comm_host", true);
        w.plan.relayout_blocks = (int)iget(jp, "relayout_blocks", 164);
        w.plan.auto_tp_weights.clear();
        if (jp.has("auto_tp_weights"))
            for (const auto& x : jp["auto_tp_weights"].arr) w.plan.auto_tp_weights.push_back((int)x.i());
        w.plan.pcie_bal_thresh = dget(jp, "pcie_bal_thresh", 1.80);
        w.plan.vram_bal_thresh = dget(jp, "vram_bal_thresh", 1.15);
        w.plan.cpu_threads = (int)iget(jp, "cpu_threads", 0);
        w.plan.cpu_spin_us = (int)iget(jp, "cpu_spin_us", 3000);
        w.plan.w2_col = bget(jp, "w2_col", true);
        w.plan.l3_effective_mib = (int)iget(jp, "l3_effective_mib", 128);
        w.plan.df_opt_mode = (int)iget(jp, "df_opt_mode", 2);
        w.plan.df_fixed_ms = dget(jp, "df_fixed_ms", 7.0);
        w.plan.df_row_ms = dget(jp, "df_row_ms", 5.2);
        w.plan.df_draft_ms = dget(jp, "df_draft_ms", 1.0);
        w.plan.kv_ram_mode = sget(jp, "kv_ram_mode", "auto");
        w.plan.ram_floor_gib = dget(jp, "ram_floor_gib", 8.0);
        w.plan.warmup_graphs = bget(jp, "warmup_graphs", true);
        w.plan.disk_pause_busy = bget(jp, "disk_pause_busy", true);
        w.plan.admit_decode = (int)iget(jp, "admit_decode", 16);
        w.plan.rebal_every = (int)iget(jp, "rebal_every", 4);
        w.valid = true;
        return true;
    } catch (...) {
        return false;
    }
}

inline void print_m5_wisdom_summary(const M5ModelWisdom& w, FILE* out = stderr) {
    const auto& p = w.plan;
    std::string tpw = "uniform";
    if (!p.auto_tp_weights.empty()) {
        tpw.clear();
        for (size_t i = 0; i < p.auto_tp_weights.size(); i++)
            tpw += (i ? "," : "") + std::to_string(p.auto_tp_weights[i]);
    }
    std::string pfar = p.pf_comm_p2p ? "p2p-ring" : "host-avx2";
    if (p.pf_comm_p2p && !p.pf_ring_order.empty()) {
        pfar += "(";
        for (size_t i = 0; i < p.pf_ring_order.size(); i++)
            pfar += (i ? "-" : "") + std::to_string(p.pf_ring_order[i]);
        pfar += ")";
    }
    fprintf(out,
            "[perf-tuner] L2 Model Wisdom MW_Mistral5_Flash (%s, key=%s, %.2fs): "
            "chunk=%d dec_ar=%s pf_ar=%s relayout=%d blk tp=%s\n",
            w.loaded_from_cache ? "cached <1ms" : "freshly calibrated",
            w.key_sha256.substr(0, 12).c_str(), w.tune_duration_s,
            p.max_chunk, p.decode_comm_host ? "host" : "p2p",
            pfar.c_str(), p.relayout_blocks, tpw.c_str());
    fprintf(out,
            "[perf-tuner] L2 Plan: cpu_thr=%d spin=%dus pf_hybrid=%d(maxn=%d,tbase=%.0f,ttok=%.1f,gpu=%.0f) "
            "df_opt=%d(%.1f/%.1f/%.1f ms) warmup_graphs=%d disk_pause=%d\n",
            p.cpu_threads, p.cpu_spin_us, p.pf_hybrid ? 1 : 0, p.pf_cpu_maxn,
            p.pf_cpu_tbase, p.pf_cpu_ttok, p.pf_gpu_texp,
            p.df_opt_mode, p.df_fixed_ms, p.df_row_ms, p.df_draft_ms,
            p.warmup_graphs ? 1 : 0, p.disk_pause_busy ? 1 : 0);
}

}  // namespace m5
