#pragma once
// QEngine Performance Tuner — Level 2: Model Wisdom for Qwen3.8-Flash-Next W8A16 (MW_QFN3.8_W8A16)
// Schema: "qe-wisdom-qfn-w8-1"
//
// Pure C++17 (zero CUDA runtime dependency — compiles with both g++ and nvcc so zero-GPU
// multi-rig unit tests can validate every derivation rule across 10+ simulated rig archetypes).
//
// Precedence contract (strict):
//   Explicit CLI flag / env var  >  L2 Model Wisdom  >  L1 Hardware Profile  >  Static default

#include "../../common/perf_tuner/hw_profile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace flash {

static constexpr const char* QFN_W8_WISDOM_SCHEMA = "qe-wisdom-qfn-w8-1";
// Qwen3.8-Flash-Next W8A16 expert group size: 2*128*2560 + scales + 2560*128 + scales = 998,400 bytes (~0.952 MiB)
static constexpr double QFN_W8_GROUP_MB = 998400.0 / 1048576.0;
// Total routed expert groups across 48 trunk layers (512 routed * 5 groups/expert * 48 layers = 122,880 groups = ~114.2 GiB)
static constexpr double QFN_W8_TOTAL_ROUTED_GB = (48.0 * 512.0 * 5.0 * 998400.0) / 1e9;
// Dense weights + MTP + KV/scratch fixed baseline per card (GB, rough estimator for residency class)
static constexpr double QFN_W8_FIXED_PER_CARD_GB = 7.5;

struct QfnWisdomKey {
    std::string hw_fp_sha256;
    std::string model_fp;        // format + dims + safetensors shard fingerprint
    std::string engine_build_id; // qe_internal_build_id()
    int ngpu = 4;
    bool p2p_active = false;
    int max_ctx = 1048576;
    bool kv_ram = true;
    std::string kv_fmt = "int8"; // "int8" | "fp8" | "kv4"
    bool ngram_pin = true;
    bool ik_int8 = false;

    std::string canonical_string() const {
        std::ostringstream ss;
        ss << "hw=" << hw_fp_sha256 << "|model=" << model_fp << "|build=" << engine_build_id
           << "|ng=" << ngpu << "|p2p=" << (p2p_active ? 1 : 0) << "|ctx=" << max_ctx
           << "|kvr=" << (kv_ram ? 1 : 0) << "|kvf=" << kv_fmt
           << "|ngp=" << (ngram_pin ? 1 : 0) << "|ik8=" << (ik_int8 ? 1 : 0);
        return ss.str();
    }
    std::string sha256() const { return qe_pt::sha256_hex(canonical_string()); }
};

inline std::vector<std::string> diff_qfn_wisdom_keys(const QfnWisdomKey& a, const QfnWisdomKey& b) {
    std::vector<std::string> d;
    if (a.hw_fp_sha256 != b.hw_fp_sha256)
        d.push_back("L1 Hardware Profile changed (" + a.hw_fp_sha256.substr(0, 12) + " -> " + b.hw_fp_sha256.substr(0, 12) + ")");
    if (a.model_fp != b.model_fp)
        d.push_back("Model checkpoint changed (" + a.model_fp + " -> " + b.model_fp + ")");
    if (a.engine_build_id != b.engine_build_id)
        d.push_back("Engine binary/build changed (" + a.engine_build_id + " -> " + b.engine_build_id + ")");
    if (a.ngpu != b.ngpu)
        d.push_back("GPU count changed (" + std::to_string(a.ngpu) + " -> " + std::to_string(b.ngpu) + ")");
    if (a.p2p_active != b.p2p_active)
        d.push_back(std::string("P2P mode changed (") + (a.p2p_active ? "P2P ON" : "P2P OFF") + " -> " +
                    (b.p2p_active ? "P2P ON" : "P2P OFF") + ")");
    if (a.max_ctx != b.max_ctx)
        d.push_back("Context limit max_ctx changed (" + std::to_string(a.max_ctx) + " -> " + std::to_string(b.max_ctx) + ")");
    if (a.kv_ram != b.kv_ram)
        d.push_back(std::string("KV placement changed (") + (a.kv_ram ? "ram" : "vram") + " -> " + (b.kv_ram ? "ram" : "vram") + ")");
    if (a.kv_fmt != b.kv_fmt)
        d.push_back("KV format changed (" + a.kv_fmt + " -> " + b.kv_fmt + ")");
    if (a.ngram_pin != b.ngram_pin)
        d.push_back(std::string("N-gram placement changed (") + (a.ngram_pin ? "RAM pinned" : "NVMe/page-cache") + " -> " +
                    (b.ngram_pin ? "RAM pinned" : "NVMe/page-cache") + ")");
    if (a.ik_int8 != b.ik_int8)
        d.push_back(std::string("Indexer key format changed (") + (a.ik_int8 ? "int8-144B" : "bf16-256B") + " -> " +
                    (b.ik_int8 ? "int8-144B" : "bf16-256B") + ")");
    return d;
}

// Level 2 empirical micro-benchmark measurements on real QFN3.8 W8A16 shapes (0 = not measured -> L1 analytical fallback)
struct QfnWisdomBench {
    double cpu_w8_m_gbs[4] = {0, 0, 0, 0};     // M = 1, 2, 4, 8 real pinned cold-DDR AVX2/scalar INT8 group throughput (GB/s)
    double cpu_l3_warm_speedup = 0.0;          // L3-warm vs cold-DDR group evaluation speedup ratio
    double cpu_btouch_speedup = 0.0;           // Phase-1 barrier pre-touch speedup ratio (1.0 = neutral)
    double gpu_moe_w8_dec_us[4] = {0, 0, 0, 0};// GPU W8A16 decode GEMV latency (us) at M = 1, 2, 4, 8
    double gpu_head_us[3] = {0, 0, 0};         // GPU vocab-parallel lm_head W8A16 latency (us) at R = 1, 4, 6
    double est_draft_plus_head_ms = 0.0;       // Estimated MTP draft chain + target lm_head time (ms)
    double gpu_ar_host_idle_us = 0.0;          // Idle 1-block BF16x8 k_ar_host_fast latency at m=4, H=2560 (us)
    double gpu_ar_p2p_idle_us = 0.0;           // Idle 1-block BF16x8 k_ar_p2p_fast latency at m=4, H=2560 (us)
    double gpu_ar_host_fast_us = 0.0;          // DDR4-contended 1-block BF16x8 k_ar_host_fast latency at m=4 (us)
    double gpu_ar_p2p_fast_us = 0.0;           // DDR4-contended 1-block BF16x8 k_ar_p2p_fast latency at m=4 (us)
    double gpu_pf_ce_gbs = 0.0;                // Multi-GPU prefill copy-engine peer transfer bandwidth (GB/s)
    double gpu_pf_host_gbs = 0.0;              // Multi-GPU prefill host-staged transfer bandwidth (GB/s)
    double gpu_idx_bf16_us = 0.0;              // BF16 k_idx_score_tcb<1> at 64K blocks (262K ctx), m=4 (us)
    double gpu_idx_i8_us = 0.0;                // INT8 k_idx_score_i8_tcb<1> at 64K blocks (262K ctx), m=4 (us)
    std::vector<double> pcie_h2d_conc_gbs;     // Contended per-GPU H2D bandwidth propagated from L1
};

// Complete Level 2 Derived Engine Plan for Qwen3.8-Flash-Next W8A16
struct QfnWisdomPlan {
    // 1. Collectives & PCIe Link Balance
    bool ar_p2p_fast = false;
    bool ar_host_fast = true;
    bool decode_comm_host = true;
    bool pcie_bal = false;
    double pcie_bal_thresh = 1.20;
    bool cpu_pcie_aware = false;               // STRICT ANTI-DOUBLE-STACK: false whenever pcie_bal == true!

    // 2. Hybrid CPU Cold-Expert Lane
    int cpu_lane_mode = -1;                    // -1 = auto, 0 = off, 1 = on
    int cpu_threads = 0;                       // 0 = topology auto
    int cpu_pct_single = 50;
    int cpu_pct_batch = 50;
    int cpu_min_cold = 2;
    int cpu_max_single = 2;
    int cpu_spin_us = 3000;                    // STRICT 0 when tp_lane_shared == true (shared_core_spin_zero)!
    bool cpu_btouch = true;                    // Phase-1 barrier pre-touch of Phase-2 down_proj tiles
    bool cpu_m1_first = true;                  // Offload M=1 cold experts to CPU first

    // 3. Dynamic Expert Cache & Streaming KV
    bool ec_pf = false;                        // Next-layer lookahead prefetch (OFF on W8A16 unless Gen5 >= 40 GB/s)
    bool ec_mult = true;                       // Multiplicity-weighted EC scoring
    int ec_copies = 24;                        // Single-seq EC admission cap (scaled for 998 KB/group)
    int ec_copies_b = 128;                     // Batched EC admission cap
    bool ec_adapt = true;                      // Adaptive EC admission policy
    bool dual_ema = false;                     // Opt-in DualEMA (default false until live A/B verified)
    bool defer_ver = false;                    // Opt-in deferred accepted-only verify EC counting
    int kv_cache_dec_blocks = 2048;            // Decode streaming-KV block-cache cap
    int kv_pf_mid_blocks = 4096;               // Mid-turn streaming-KV prefill block cap
    int kv_pf_expand_toks = 8192;              // Threshold to expand streaming-KV cache to full P
    bool kv_ec_restore = true;                 // Immediately restore streaming-KV EC slots on decode
    bool pf_warm = true;                       // Prefill-driven expert cache warmup
    int pf_warm_cap = 512;
    bool pf_warm_sync = false;                 // Async overlap on ec_cs_ (1.7 ms host cost vs 32 ms sync)
    double pf_warm_vic_max = 16.0;             // Max decayed score of resident victim eligible for pf_warm

    // 4. Indexer, Speculative Decoding & Prefill
    bool idx_tc_dec = true;                    // Tensor-core decode indexer (sm >= 80)
    bool ik_int8 = false;                      // Opt-in INT8 144 B/block indexer (default false; lossless BF16 default)
    int df_opt_mode = 0;                       // Opt-in Huber RLS speculative pruning (0=off, 1=WLS, 2=RLS)
    double df_fixed_ms = 5.7;                  // Physics prior for T(R)=a+b*R intercept a (ms)
    double df_row_ms = 1.75;                   // Physics prior for T(R)=a+b*R slope b (ms/row)
    double df_draft_ms = 1.6;                  // Physics prior for MTP draft + head latency (ms)
    double cpu_auto_vram_pct = 75.0;           // Auto-CPU-lane VRAM residency cutoff (%)
    bool mtp_conf = true;                      // On-GPU confidence-adaptive MTP chain
    int mtp_kmin = 3;
    int mtp_kmax = 5;
    float mtp_tau = 0.60f;
    int lk_lmax = 5;                           // Prompt-lookup max drafts (5 -> R=6 on offloaded W8A16; 16 on 100%-VRAM)
    int pfb_big = 15872;                       // Big prefill batch rows (up to 32-chunk 16384 hardware cap)
    int ckpt_every = 31744;                    // Periodic checkpoint stride = 2*pfb_big (0 runt 512-tok batches!)
    bool ngram_pin = true;                     // Pin 48 GB INT8 n-gram table in RAM (false on low-RAM hosts)
    bool async_feed = true;                    // Server async feed pipeline
};

struct QfnModelWisdom {
    std::string schema = QFN_W8_WISDOM_SCHEMA;
    std::string created_utc;
    double tune_duration_s = 0.0;
    std::string key_sha256;
    QfnWisdomKey key;
    QfnWisdomBench bench;
    QfnWisdomPlan plan;
    bool loaded_from_cache = false;
    bool valid = false;
    std::string source_path;
};

struct ActiveQfnWisdom {
    bool active = false;
    QfnWisdomPlan p;
    QfnModelWisdom full;
};

inline ActiveQfnWisdom& active_qfn_wisdom() {
    static ActiveQfnWisdom w;
    return w;
}

// ---- Physics-Grounded L1 + L2 -> QfnWisdomPlan Derivation Engine ----
// Portable across 2/3/4 GPUs, 24/32/48/80/96 GB cards, P2P ON/OFF, NVLink, PCIe Gen3/4/5 symmetric or asymmetric,
// bare-metal or VM (flat L3), low-RAM or high-RAM hosts, and low-core or many-core CPUs.
inline QfnWisdomPlan derive_qfn_w8_wisdom_plan(const qe_pt::HwProfile& hw, const QfnWisdomKey& key,
                                               const QfnWisdomBench& b,
                                               bool tp_lane_shared = false,
                                               long long min_card_vram_mib = 0,
                                               double est_vram_residency_pct = -1.0) {
    QfnWisdomPlan p;

    // 1. Extract aggregate GPU/CPU/Interconnect quantities safely from L1
    int sm_major = 8;
    long long vram_min_mib = min_card_vram_mib;
    long long vram_total_mib = 0;
    int nvlink_min = 99;
    if (!hw.fp.gpus.empty()) {
        if (vram_min_mib <= 0) vram_min_mib = 1LL << 60;
        for (const auto& g : hw.fp.gpus) {
            if (min_card_vram_mib <= 0 && g.vram_total_mib > 0) vram_min_mib = std::min(vram_min_mib, g.vram_total_mib);
            vram_total_mib += std::max(0LL, g.vram_total_mib);
            nvlink_min = std::min(nvlink_min, g.nvlink_active_count);
        }
        if (vram_min_mib == (1LL << 60)) vram_min_mib = 24576;
        sm_major = hw.fp.gpus[0].sm_major;
    } else {
        if (vram_min_mib <= 0) vram_min_mib = 24576;
        vram_total_mib = vram_min_mib * std::max(1, key.ngpu);
        nvlink_min = 0;
    }
    if (nvlink_min == 99) nvlink_min = 0;

    // Estimate expert VRAM residency if caller didn't supply exact figure
    double vram_res_pct = est_vram_residency_pct;
    if (vram_res_pct < 0.0) {
        const double total_vram_gb = (double)vram_total_mib / 1024.0;
        const double fixed_gb = QFN_W8_FIXED_PER_CARD_GB * (double)std::max(1, key.ngpu);
        const double avail_for_experts_gb = std::max(0.0, total_vram_gb - fixed_gb);
        vram_res_pct = std::clamp(100.0 * avail_for_experts_gb / QFN_W8_TOTAL_ROUTED_GB, 0.0, 100.0);
    }

    // Per-GPU simultaneous contended H2D PCIe bandwidth
    const std::vector<double>& h2d_vec = !b.pcie_h2d_conc_gbs.empty() ? b.pcie_h2d_conc_gbs
                                       : !hw.interconnect.pcie_h2d_simul_loaded_gbs.empty() ? hw.interconnect.pcie_h2d_simul_loaded_gbs
                                       : !hw.interconnect.pcie_h2d_simul_idle_gbs.empty() ? hw.interconnect.pcie_h2d_simul_idle_gbs
                                       : hw.interconnect.pcie_h2d_solo_gbs;
    double min_h2d_gbs = 12.0, max_h2d_gbs = 12.0, sum_h2d_gbs = 12.0 * std::max(1, key.ngpu);
    double pcie_asym = hw.interconnect.pcie_h2d_asym_ratio;
    if (!h2d_vec.empty()) {
        min_h2d_gbs = 1e9;
        max_h2d_gbs = 0.0;
        sum_h2d_gbs = 0.0;
        for (double v : h2d_vec) {
            if (v > 0.1) {
                min_h2d_gbs = std::min(min_h2d_gbs, v);
                max_h2d_gbs = std::max(max_h2d_gbs, v);
                sum_h2d_gbs += v;
            }
        }
        if (min_h2d_gbs > 1e8) min_h2d_gbs = 12.0;
        if (max_h2d_gbs <= 0.0) max_h2d_gbs = min_h2d_gbs;
        if (sum_h2d_gbs <= 0.0) sum_h2d_gbs = min_h2d_gbs * std::max(1, key.ngpu);
        if (pcie_asym <= 1.0 && min_h2d_gbs > 0.1) pcie_asym = max_h2d_gbs / min_h2d_gbs;
    }

    // 2. Collectives & PCIe Balance (uses DDR4-contended decode AR when measured -> immune to idle Host-AR trap!)
    p.ar_host_fast = true;
    p.ar_p2p_fast = key.p2p_active && key.ngpu >= 2 && key.ngpu <= 4;
    if (!key.p2p_active) {
        p.decode_comm_host = true;
    } else if (b.gpu_ar_p2p_fast_us > 0.0 && b.gpu_ar_host_fast_us > 0.0) {
        // Prefer pinned host-L3 fast AR when DDR4-loaded host AR directly beats P2P (< 0.98x), OR on dual-NBIO
        // PCIe rigs where idle host AR is decisively faster (< 0.70x P2P) and loaded host AR stays competitive (<= 1.05x).
        p.decode_comm_host = (b.gpu_ar_host_fast_us < b.gpu_ar_p2p_fast_us * 0.98) ||
                             (b.gpu_ar_host_idle_us > 0.0 && b.gpu_ar_p2p_idle_us > 0.0 &&
                              b.gpu_ar_host_idle_us < b.gpu_ar_p2p_idle_us * 0.70 &&
                              b.gpu_ar_host_fast_us <= b.gpu_ar_p2p_fast_us * 1.05);
    } else if (hw.interconnect.ring_p2p_loaded_us > 0.0 && hw.interconnect.ring_host_loaded_us > 0.0) {
        p.decode_comm_host = (hw.interconnect.ring_host_loaded_us < hw.interconnect.ring_p2p_loaded_us * 0.98);
    } else {
        p.decode_comm_host = false;
    }
    if (p.decode_comm_host) p.ar_p2p_fast = false;

    p.pcie_bal_thresh = 1.20;
    p.pcie_bal = (key.ngpu >= 2 && pcie_asym >= p.pcie_bal_thresh && vram_res_pct < 98.0);
    // Strict Pitfall anti-double-stack invariant: never skew BOTH GPU expert split AND per-rank CPU offload simultaneously!
    p.cpu_pcie_aware = (!p.pcie_bal && key.ngpu >= 2 && pcie_asym >= p.pcie_bal_thresh && vram_res_pct < 98.0);

    // 3. Hybrid CPU Cold-Expert Lane
    const int phys_cores = hw.fp.cpu_physical > 0 ? hw.fp.cpu_physical : std::max(1, hw.fp.cpu_logical / 2);
    const bool has_avx2 = hw.fp.isa_flags.find("avx2") != std::string::npos || hw.fp.isa_flags.empty();
    const double l1_dram_est = (hw.cpu.dram_full_lane_gbs > 0.5) ? hw.cpu.dram_full_lane_gbs
                             : (hw.cpu.dram_peak_gbs > 0.5) ? hw.cpu.dram_peak_gbs * 0.85 : 60.0;
    double cpu_bw_m1 = (b.cpu_w8_m_gbs[0] > 0.5) ? b.cpu_w8_m_gbs[0] : l1_dram_est;
    // Sanity floor: guard against transient host I/O noise severely depressing the quick CPU micro-bench
    if (l1_dram_est >= 40.0 && cpu_bw_m1 < l1_dram_est * 0.40) cpu_bw_m1 = l1_dram_est * 0.65;
    const double cpu_bw_m4 = (b.cpu_w8_m_gbs[2] > 0.5) ? b.cpu_w8_m_gbs[2] : cpu_bw_m1 * 0.85;

    // Auto-disable CPU lane if 100% VRAM resident (>= 95% residency) or CPU lacks AVX2 / lane cores
    const int avail_lane_cores = std::max(0, phys_cores - std::max(1, key.ngpu) - 2);
    if (vram_res_pct >= 95.0) {
        p.cpu_lane_mode = 0;  // 100% (or near-100%) VRAM resident (e.g. 4x96 GB / 8x80 GB): zero cold experts!
    } else if (!has_avx2 || (avail_lane_cores < 2 && !tp_lane_shared)) {
        p.cpu_lane_mode = 0;
    } else {
        p.cpu_lane_mode = -1;  // auto (engine activates whenever actual cold_grp > 0 & residency < threshold)
    }

    // Optimal CPU lane thread count: W8A16 AVX2 vpmaddwd is both compute- and DRAM-bound, so on <= 32 dedicated
    // physical lane cores use full topology auto (0 = all dedicated free physical cores; e.g. 24 on 32C EPYC ->
    // +28% CPU GB/s vs 19t). Only apply L1 DRAM knee cap on giant > 48-core systems to avoid NUMA/channel thrash.
    if (avail_lane_cores > 48 && hw.cpu.dram_optimal_threads >= 16) {
        p.cpu_threads = std::min(avail_lane_cores, std::max(hw.cpu.dram_optimal_threads, 32));
    } else {
        p.cpu_threads = 0;  // topology auto (all dedicated free physical cores)
    }

    // CPU offload percentage: balance CPU effective W8A16 BW vs aggregate PCIe H2D zero-copy BW.
    // On high-core-count CPUs (>= 16 free lane cores & >= 60 GB/s W8A16 BW) against Gen4/Gen3 PCIe,
    // boost single-seq offload (+15 pp) and uncap cpu_max_single (0) so R=4..6 verify steps avoid PCIe stalls.
    const double bw_ratio_s = cpu_bw_m1 / std::max(8.0, cpu_bw_m1 + sum_h2d_gbs);
    const double bw_ratio_b = cpu_bw_m4 / std::max(8.0, cpu_bw_m4 + sum_h2d_gbs);
    const bool strong_cpu_vs_pcie = (avail_lane_cores >= 16 && cpu_bw_m1 >= 60.0 && min_h2d_gbs < 24.0);
    const int pct_boost = strong_cpu_vs_pcie ? 15 : 0;
    p.cpu_pct_single = std::clamp((int)std::llround(bw_ratio_s * 100.0 / 5.0) * 5 + pct_boost, 25, 75);
    p.cpu_pct_batch  = std::clamp((int)std::llround(bw_ratio_b * 100.0 / 5.0) * 5, 20, 70);
    p.cpu_min_cold = (p.cpu_pct_single >= 60) ? 1 : 2;
    p.cpu_max_single = strong_cpu_vs_pcie ? 0
                     : (avail_lane_cores >= 12 && cpu_bw_m1 >= 55.0) ? 3
                     : (avail_lane_cores >= 6) ? 2 : 1;

    // Shared-core spin guardrail (Common Pitfall #11: shared_core_spin_zero!)
    if (tp_lane_shared || avail_lane_cores < 4) {
        p.cpu_spin_us = 0;
    } else {
        p.cpu_spin_us = (avail_lane_cores >= 8) ? 3000 : 1000;
    }

    // Barrier pre-touch of Phase-2 down_proj tiles: enabled whenever real L3 >= 16 MiB exists (including flat-VM L3!)
    // and cores are not oversubscribed, gated by empirical btouch speedup when measured.
    const bool has_real_l3 = (hw.cpu.l3_effective_mib >= 16.0 || hw.cpu.l3_sysfs_mib >= 16 ||
                              (hw.cpu.l3_effective_mib == 0.0 && hw.cpu.l3_sysfs_mib == 0 && !hw.cpu.l3_flat_vm));
    p.cpu_btouch = has_real_l3 && !tp_lane_shared && (avail_lane_cores >= 4) &&
                   (b.cpu_btouch_speedup <= 0.0 || b.cpu_btouch_speedup >= 0.98);
    p.cpu_m1_first = true;
    p.cpu_auto_vram_pct = (cpu_bw_m1 >= 65.0 && min_h2d_gbs < 18.0) ? 75.0 : 60.0;

    // 4. Dynamic Expert Cache & Streaming KV
    // Pitfall #2: W8A16 expert groups are ~1 MB (2x W4A16). Next-layer lookahead prefetch saturates PCIe Gen3/Gen4
    // links with >95% late copies (-15..21% regression). Only enable automatically on PCIe Gen5 x16+ (>= 40 GB/s/card)
    // or NVLink-class links.
    p.ec_pf = (min_h2d_gbs >= 40.0 || nvlink_min >= 2);
    p.ec_mult = true;
    p.ec_adapt = true;
    if (min_h2d_gbs >= 35.0) {
        p.ec_copies = 48;
        p.ec_copies_b = 160;
    } else if (min_h2d_gbs >= 10.0) {
        // Gen4 x16 (10-26 GB/s loaded): 48 admissions/step cuts domain-switch Belady gap without PCIe RX thrash
        p.ec_copies = 48;
        p.ec_copies_b = 128;
    } else {
        p.ec_copies = 24;
        p.ec_copies_b = 96;
    }
    p.dual_ema = false;   // Opt-in via FLASH_DUAL_EMA=1
    p.defer_ver = false;  // Opt-in via FLASH_DEFER_VER=1

    // Streaming-KV decode block cache scales with minimum card VRAM (preserves EC slots on 24 GB cards!)
    if (vram_min_mib >= 76000) {
        p.kv_cache_dec_blocks = 8192;
        p.kv_pf_mid_blocks = 8192;
    } else if (vram_min_mib >= 30000) {
        p.kv_cache_dec_blocks = 4096;
        p.kv_pf_mid_blocks = 8192;
    } else {
        p.kv_cache_dec_blocks = 2048;
        p.kv_pf_mid_blocks = 4096;
    }
    p.kv_pf_expand_toks = 8192;
    p.kv_ec_restore = true;
    p.pf_warm = (vram_res_pct < 98.0);
    p.pf_warm_cap = (vram_res_pct < 90.0 && min_h2d_gbs >= 10.0) ? 512 : 256;
    p.pf_warm_sync = false;   // Async DMA overlap on ec_cs_ (~1.7 ms vs ~32 ms blocking TTFT)
    p.pf_warm_vic_max = 16.0; // Allows warming prompt-hot experts even after long sessions

    // 5. Indexer, Speculative Decoding & Prefill
    p.idx_tc_dec = (sm_major >= 8);
    p.ik_int8 = false;      // Lossless BF16 indexer default (opt-in INT8 via FLASH_IK_INT8=1)
    p.df_opt_mode = 0;      // FLASH_MTP_CONF (3..5) outperforms Huber pruning on high-acceptance code/math/json
    {
        double mean_hbm = 800.0;
        if (!hw.gpus.empty()) {
            double sh = 0.0;
            for (const auto& g : hw.gpus) sh += std::max(100.0, g.hbm_read_gbs);
            mean_hbm = sh / (double)hw.gpus.size();
        }
        const double ar_us = p.decode_comm_host
                           ? (b.gpu_ar_host_idle_us > 0.1 ? b.gpu_ar_host_idle_us : 20.0)
                           : (b.gpu_ar_p2p_fast_us > 0.1 ? b.gpu_ar_p2p_fast_us : 25.0);
        const double trunk_base = (b.gpu_moe_w8_dec_us[0] > 1.0)
                                ? (48.0 * (b.gpu_moe_w8_dec_us[0] * 3.0 + 2.0 * ar_us) / 1000.0 + 1.8)
                                : (5.8 * (800.0 / std::max(150.0, mean_hbm)));
        p.df_fixed_ms = std::clamp(trunk_base, 3.0, 45.0);
        const double eff_cold_bw = std::max(12.0, sum_h2d_gbs + (p.cpu_lane_mode != 0 ? cpu_bw_m1 : 0.0));
        const double cold_frac = std::clamp((100.0 - vram_res_pct) / 100.0, 0.05, 0.90);
        // Empirically calibrated slope prior (T(R) = a + b*R; ~1.7 ms/row on 4x3090 + 24t EPYC)
        p.df_row_ms = std::clamp((48.0 * 14.0 * 0.001 * cold_frac / eff_cold_bw) * 1000.0 + 0.9, 0.8, 25.0);
        p.df_draft_ms = (b.est_draft_plus_head_ms > 0.2) ? b.est_draft_plus_head_ms : 1.6;
    }
    p.mtp_conf = true;
    p.mtp_kmin = 3;
    p.mtp_kmax = 5;
    p.mtp_tau = 0.60f;
    // Prompt-lookup max draft width (FLASH_LK_LMAX):
    // On host-offloaded W8A16 rigs (<98% VRAM residency), long lookup bursts (R=9/15/17) trigger
    // 4-7x cold expert misses/step and +50 ms on-the-fly CUDA graph captures; capping lk_lmax to
    // mtp_kmax (5 -> R=6) reuses the already-captured R=6 MTP graph (-66 MB/card graph VRAM) and
    // keeps SM utilization at 99.9%. On 100%-VRAM rigs (0 cold misses), allow up to 16 drafts.
    p.lk_lmax = (vram_res_pct >= 98.0) ? 16 : p.mtp_kmax;
    // Host-backed W8A16 prefill amortizes ~66 GB of cold expert PCIe streaming across the batch; align ckpt_every
    // so periodic checkpoints never chop 10K/16K batches in half (Wave 2B/2C: PP90K 3,504 -> 6,000 tok/s, +71%).
    // bt_regs_ is lent back 100% to the expert cache between big prefills (zero decode residency penalty).
    if (vram_res_pct >= 90.0) {
        p.pfb_big = 4096;
        p.ckpt_every = 8192;
    } else if (key.ngpu == 2) {
        p.pfb_big = (min_h2d_gbs < 8.0) ? 15872 : 10240;
        p.ckpt_every = p.pfb_big * 2;
    } else if (vram_min_mib >= 23000) {
        if (key.max_ctx <= 2097152) {
            p.pfb_big = 15872;    // exact 32-chunk (16384-row) hardware ceiling
            p.ckpt_every = 31744; // 2 * nb (15872): zero runt 512-tok batches at 16K/32K/65K/90K!
        } else {
            // At 4M ctx BF16 indexer keys use ~872 MB/card; step down to 10K batch to preserve extra VRAM margin
            p.pfb_big = 10240;
            p.ckpt_every = 20480; // 2 * nb (10240)
        }
    } else if (vram_min_mib >= 15000) {
        p.pfb_big = 8192;
        p.ckpt_every = 16384;
    } else {
        p.pfb_big = 4096;
        p.ckpt_every = 8192;
    }

    // N-gram RAM pinning: INT8 n-gram table is ~48 GB + cold experts (~60-114 GB) + KV RAM.
    // On hosts with < 120 GiB RAM, default ngram_pin = false (NVMe / page-cache staged) so zero-swap stays safe!
    if (hw.fp.ram_total_mib > 0 && hw.fp.ram_total_mib < 120000) {
        p.ngram_pin = false;
    } else {
        p.ngram_pin = key.ngram_pin;
    }
    p.async_feed = true;
    return p;
}

// ---- JSON Serialization & Deserialization ----
inline std::string serialize_qfn_w8_wisdom(const QfnModelWisdom& w) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\n";
    o << "  \"schema\": \"" << qe_pt::json_esc(w.schema) << "\",\n";
    o << "  \"created_utc\": \"" << qe_pt::json_esc(w.created_utc) << "\",\n";
    o << "  \"tune_duration_s\": " << w.tune_duration_s << ",\n";
    o << "  \"key_sha256\": \"" << qe_pt::json_esc(w.key_sha256) << "\",\n";
    o << "  \"key\": {\n";
    o << "    \"hw_fp_sha256\": \"" << qe_pt::json_esc(w.key.hw_fp_sha256) << "\",\n";
    o << "    \"model_fp\": \"" << qe_pt::json_esc(w.key.model_fp) << "\",\n";
    o << "    \"engine_build_id\": \"" << qe_pt::json_esc(w.key.engine_build_id) << "\",\n";
    o << "    \"ngpu\": " << w.key.ngpu << ",\n";
    o << "    \"p2p_active\": " << (w.key.p2p_active ? "true" : "false") << ",\n";
    o << "    \"max_ctx\": " << w.key.max_ctx << ",\n";
    o << "    \"kv_ram\": " << (w.key.kv_ram ? "true" : "false") << ",\n";
    o << "    \"kv_fmt\": \"" << qe_pt::json_esc(w.key.kv_fmt) << "\",\n";
    o << "    \"ngram_pin\": " << (w.key.ngram_pin ? "true" : "false") << ",\n";
    o << "    \"ik_int8\": " << (w.key.ik_int8 ? "true" : "false") << "\n";
    o << "  },\n";
    o << "  \"bench\": {\n";
    o << "    \"cpu_w8_m_gbs\": [" << w.bench.cpu_w8_m_gbs[0] << ", " << w.bench.cpu_w8_m_gbs[1]
      << ", " << w.bench.cpu_w8_m_gbs[2] << ", " << w.bench.cpu_w8_m_gbs[3] << "],\n";
    o << "    \"cpu_l3_warm_speedup\": " << w.bench.cpu_l3_warm_speedup << ",\n";
    o << "    \"cpu_btouch_speedup\": " << w.bench.cpu_btouch_speedup << ",\n";
    o << "    \"gpu_moe_w8_dec_us\": [" << w.bench.gpu_moe_w8_dec_us[0] << ", " << w.bench.gpu_moe_w8_dec_us[1]
      << ", " << w.bench.gpu_moe_w8_dec_us[2] << ", " << w.bench.gpu_moe_w8_dec_us[3] << "],\n";
    o << "    \"gpu_head_us\": [" << w.bench.gpu_head_us[0] << ", " << w.bench.gpu_head_us[1]
      << ", " << w.bench.gpu_head_us[2] << "],\n";
    o << "    \"est_draft_plus_head_ms\": " << w.bench.est_draft_plus_head_ms << ",\n";
    o << "    \"gpu_ar_host_idle_us\": " << w.bench.gpu_ar_host_idle_us << ",\n";
    o << "    \"gpu_ar_p2p_idle_us\": " << w.bench.gpu_ar_p2p_idle_us << ",\n";
    o << "    \"gpu_ar_host_fast_us\": " << w.bench.gpu_ar_host_fast_us << ",\n";
    o << "    \"gpu_ar_p2p_fast_us\": " << w.bench.gpu_ar_p2p_fast_us << ",\n";
    o << "    \"gpu_pf_ce_gbs\": " << w.bench.gpu_pf_ce_gbs << ",\n";
    o << "    \"gpu_pf_host_gbs\": " << w.bench.gpu_pf_host_gbs << ",\n";
    o << "    \"gpu_idx_bf16_us\": " << w.bench.gpu_idx_bf16_us << ",\n";
    o << "    \"gpu_idx_i8_us\": " << w.bench.gpu_idx_i8_us << ",\n";
    o << "    \"pcie_h2d_conc_gbs\": [";
    for (size_t i = 0; i < w.bench.pcie_h2d_conc_gbs.size(); i++) {
        if (i) o << ", ";
        o << w.bench.pcie_h2d_conc_gbs[i];
    }
    o << "]\n";
    o << "  },\n";
    const auto& p = w.plan;
    o << "  \"plan\": {\n";
    o << "    \"ar_p2p_fast\": " << (p.ar_p2p_fast ? "true" : "false") << ",\n";
    o << "    \"ar_host_fast\": " << (p.ar_host_fast ? "true" : "false") << ",\n";
    o << "    \"decode_comm_host\": " << (p.decode_comm_host ? "true" : "false") << ",\n";
    o << "    \"pcie_bal\": " << (p.pcie_bal ? "true" : "false") << ",\n";
    o << "    \"pcie_bal_thresh\": " << p.pcie_bal_thresh << ",\n";
    o << "    \"cpu_pcie_aware\": " << (p.cpu_pcie_aware ? "true" : "false") << ",\n";
    o << "    \"cpu_lane_mode\": " << p.cpu_lane_mode << ",\n";
    o << "    \"cpu_threads\": " << p.cpu_threads << ",\n";
    o << "    \"cpu_pct_single\": " << p.cpu_pct_single << ",\n";
    o << "    \"cpu_pct_batch\": " << p.cpu_pct_batch << ",\n";
    o << "    \"cpu_min_cold\": " << p.cpu_min_cold << ",\n";
    o << "    \"cpu_max_single\": " << p.cpu_max_single << ",\n";
    o << "    \"cpu_spin_us\": " << p.cpu_spin_us << ",\n";
    o << "    \"cpu_btouch\": " << (p.cpu_btouch ? "true" : "false") << ",\n";
    o << "    \"cpu_m1_first\": " << (p.cpu_m1_first ? "true" : "false") << ",\n";
    o << "    \"ec_pf\": " << (p.ec_pf ? "true" : "false") << ",\n";
    o << "    \"ec_mult\": " << (p.ec_mult ? "true" : "false") << ",\n";
    o << "    \"ec_copies\": " << p.ec_copies << ",\n";
    o << "    \"ec_copies_b\": " << p.ec_copies_b << ",\n";
    o << "    \"ec_adapt\": " << (p.ec_adapt ? "true" : "false") << ",\n";
    o << "    \"dual_ema\": " << (p.dual_ema ? "true" : "false") << ",\n";
    o << "    \"defer_ver\": " << (p.defer_ver ? "true" : "false") << ",\n";
    o << "    \"kv_cache_dec_blocks\": " << p.kv_cache_dec_blocks << ",\n";
    o << "    \"kv_pf_mid_blocks\": " << p.kv_pf_mid_blocks << ",\n";
    o << "    \"kv_pf_expand_toks\": " << p.kv_pf_expand_toks << ",\n";
    o << "    \"kv_ec_restore\": " << (p.kv_ec_restore ? "true" : "false") << ",\n";
    o << "    \"pf_warm\": " << (p.pf_warm ? "true" : "false") << ",\n";
    o << "    \"pf_warm_cap\": " << p.pf_warm_cap << ",\n";
    o << "    \"pf_warm_sync\": " << (p.pf_warm_sync ? "true" : "false") << ",\n";
    o << "    \"pf_warm_vic_max\": " << p.pf_warm_vic_max << ",\n";
    o << "    \"idx_tc_dec\": " << (p.idx_tc_dec ? "true" : "false") << ",\n";
    o << "    \"ik_int8\": " << (p.ik_int8 ? "true" : "false") << ",\n";
    o << "    \"df_opt_mode\": " << p.df_opt_mode << ",\n";
    o << "    \"df_fixed_ms\": " << p.df_fixed_ms << ",\n";
    o << "    \"df_row_ms\": " << p.df_row_ms << ",\n";
    o << "    \"df_draft_ms\": " << p.df_draft_ms << ",\n";
    o << "    \"cpu_auto_vram_pct\": " << p.cpu_auto_vram_pct << ",\n";
    o << "    \"mtp_conf\": " << (p.mtp_conf ? "true" : "false") << ",\n";
    o << "    \"mtp_kmin\": " << p.mtp_kmin << ",\n";
    o << "    \"mtp_kmax\": " << p.mtp_kmax << ",\n";
    o << "    \"mtp_tau\": " << p.mtp_tau << ",\n";
    o << "    \"lk_lmax\": " << p.lk_lmax << ",\n";
    o << "    \"pfb_big\": " << p.pfb_big << ",\n";
    o << "    \"ckpt_every\": " << p.ckpt_every << ",\n";
    o << "    \"ngram_pin\": " << (p.ngram_pin ? "true" : "false") << ",\n";
    o << "    \"async_feed\": " << (p.async_feed ? "true" : "false") << "\n";
    o << "  }\n";
    o << "}\n";
    return o.str();
}

inline bool parse_qfn_w8_wisdom(const std::string& raw, QfnModelWisdom& out) {
    try {
        Json j = Json::parse(raw);
        if (j.type != Json::Obj) return false;
        auto get_s = [](const Json& o, const char* k, const std::string& def = "") -> std::string {
            return (o.has(k) && o[k].type == Json::Str) ? o[k].str : def;
        };
        auto get_d = [](const Json& o, const char* k, double def = 0.0) -> double {
            return (o.has(k) && o[k].type == Json::Num) ? o[k].num : def;
        };
        auto get_i = [](const Json& o, const char* k, int def = 0) -> int {
            return (o.has(k) && o[k].type == Json::Num) ? (int)o[k].i() : def;
        };
        auto get_b = [](const Json& o, const char* k, bool def = false) -> bool {
            return (o.has(k) && o[k].type == Json::Bool) ? o[k].b : def;
        };

        out = QfnModelWisdom{};
        out.schema = get_s(j, "schema");
        if (out.schema != QFN_W8_WISDOM_SCHEMA) return false;
        out.created_utc = get_s(j, "created_utc");
        out.tune_duration_s = get_d(j, "tune_duration_s");
        out.key_sha256 = get_s(j, "key_sha256");

        if (!j.has("key") || j["key"].type != Json::Obj) return false;
        const Json& jk = j["key"];
        out.key.hw_fp_sha256 = get_s(jk, "hw_fp_sha256");
        out.key.model_fp = get_s(jk, "model_fp");
        out.key.engine_build_id = get_s(jk, "engine_build_id");
        out.key.ngpu = get_i(jk, "ngpu", 4);
        out.key.p2p_active = get_b(jk, "p2p_active", false);
        out.key.max_ctx = get_i(jk, "max_ctx", 1048576);
        out.key.kv_ram = get_b(jk, "kv_ram", true);
        out.key.kv_fmt = get_s(jk, "kv_fmt", "int8");
        out.key.ngram_pin = get_b(jk, "ngram_pin", true);
        out.key.ik_int8 = get_b(jk, "ik_int8", false);

        if (j.has("bench") && j["bench"].type == Json::Obj) {
            const Json& jb = j["bench"];
            if (jb.has("cpu_w8_m_gbs") && jb["cpu_w8_m_gbs"].type == Json::Arr) {
                for (size_t i = 0; i < 4 && i < jb["cpu_w8_m_gbs"].arr.size(); i++)
                    out.bench.cpu_w8_m_gbs[i] = jb["cpu_w8_m_gbs"].arr[i].num;
            }
            out.bench.cpu_l3_warm_speedup = get_d(jb, "cpu_l3_warm_speedup");
            out.bench.cpu_btouch_speedup = get_d(jb, "cpu_btouch_speedup");
            if (jb.has("gpu_moe_w8_dec_us") && jb["gpu_moe_w8_dec_us"].type == Json::Arr) {
                for (size_t i = 0; i < 4 && i < jb["gpu_moe_w8_dec_us"].arr.size(); i++)
                    out.bench.gpu_moe_w8_dec_us[i] = jb["gpu_moe_w8_dec_us"].arr[i].num;
            }
            if (jb.has("gpu_head_us") && jb["gpu_head_us"].type == Json::Arr) {
                for (size_t i = 0; i < 3 && i < jb["gpu_head_us"].arr.size(); i++)
                    out.bench.gpu_head_us[i] = jb["gpu_head_us"].arr[i].num;
            }
            out.bench.est_draft_plus_head_ms = get_d(jb, "est_draft_plus_head_ms");
            out.bench.gpu_ar_host_idle_us = get_d(jb, "gpu_ar_host_idle_us");
            out.bench.gpu_ar_p2p_idle_us = get_d(jb, "gpu_ar_p2p_idle_us");
            out.bench.gpu_ar_host_fast_us = get_d(jb, "gpu_ar_host_fast_us");
            out.bench.gpu_ar_p2p_fast_us = get_d(jb, "gpu_ar_p2p_fast_us");
            out.bench.gpu_pf_ce_gbs = get_d(jb, "gpu_pf_ce_gbs");
            out.bench.gpu_pf_host_gbs = get_d(jb, "gpu_pf_host_gbs");
            out.bench.gpu_idx_bf16_us = get_d(jb, "gpu_idx_bf16_us");
            out.bench.gpu_idx_i8_us = get_d(jb, "gpu_idx_i8_us");
            if (jb.has("pcie_h2d_conc_gbs") && jb["pcie_h2d_conc_gbs"].type == Json::Arr) {
                for (const auto& x : jb["pcie_h2d_conc_gbs"].arr) out.bench.pcie_h2d_conc_gbs.push_back(x.num);
            }
        }

        if (!j.has("plan") || j["plan"].type != Json::Obj) return false;
        const Json& jp = j["plan"];
        auto& p = out.plan;
        p.ar_p2p_fast = get_b(jp, "ar_p2p_fast", p.ar_p2p_fast);
        p.ar_host_fast = get_b(jp, "ar_host_fast", p.ar_host_fast);
        p.decode_comm_host = get_b(jp, "decode_comm_host", p.decode_comm_host);
        p.pcie_bal = get_b(jp, "pcie_bal", p.pcie_bal);
        p.pcie_bal_thresh = get_d(jp, "pcie_bal_thresh", p.pcie_bal_thresh);
        p.cpu_pcie_aware = get_b(jp, "cpu_pcie_aware", p.cpu_pcie_aware);
        p.cpu_lane_mode = get_i(jp, "cpu_lane_mode", p.cpu_lane_mode);
        p.cpu_threads = get_i(jp, "cpu_threads", p.cpu_threads);
        p.cpu_pct_single = get_i(jp, "cpu_pct_single", p.cpu_pct_single);
        p.cpu_pct_batch = get_i(jp, "cpu_pct_batch", p.cpu_pct_batch);
        p.cpu_min_cold = get_i(jp, "cpu_min_cold", p.cpu_min_cold);
        p.cpu_max_single = get_i(jp, "cpu_max_single", p.cpu_max_single);
        p.cpu_spin_us = get_i(jp, "cpu_spin_us", p.cpu_spin_us);
        p.cpu_btouch = get_b(jp, "cpu_btouch", p.cpu_btouch);
        p.cpu_m1_first = get_b(jp, "cpu_m1_first", p.cpu_m1_first);
        p.ec_pf = get_b(jp, "ec_pf", p.ec_pf);
        p.ec_mult = get_b(jp, "ec_mult", p.ec_mult);
        p.ec_copies = get_i(jp, "ec_copies", p.ec_copies);
        p.ec_copies_b = get_i(jp, "ec_copies_b", p.ec_copies_b);
        p.ec_adapt = get_b(jp, "ec_adapt", p.ec_adapt);
        p.dual_ema = get_b(jp, "dual_ema", p.dual_ema);
        p.defer_ver = get_b(jp, "defer_ver", p.defer_ver);
        p.kv_cache_dec_blocks = get_i(jp, "kv_cache_dec_blocks", p.kv_cache_dec_blocks);
        p.kv_pf_mid_blocks = get_i(jp, "kv_pf_mid_blocks", p.kv_pf_mid_blocks);
        p.kv_pf_expand_toks = get_i(jp, "kv_pf_expand_toks", p.kv_pf_expand_toks);
        p.kv_ec_restore = get_b(jp, "kv_ec_restore", p.kv_ec_restore);
        p.pf_warm = get_b(jp, "pf_warm", p.pf_warm);
        p.pf_warm_cap = get_i(jp, "pf_warm_cap", p.pf_warm_cap);
        p.pf_warm_sync = get_b(jp, "pf_warm_sync", p.pf_warm_sync);
        p.pf_warm_vic_max = get_d(jp, "pf_warm_vic_max", p.pf_warm_vic_max);
        p.idx_tc_dec = get_b(jp, "idx_tc_dec", p.idx_tc_dec);
        p.ik_int8 = get_b(jp, "ik_int8", p.ik_int8);
        p.df_opt_mode = get_i(jp, "df_opt_mode", p.df_opt_mode);
        p.df_fixed_ms = get_d(jp, "df_fixed_ms", p.df_fixed_ms);
        p.df_row_ms = get_d(jp, "df_row_ms", p.df_row_ms);
        p.df_draft_ms = get_d(jp, "df_draft_ms", p.df_draft_ms);
        p.cpu_auto_vram_pct = get_d(jp, "cpu_auto_vram_pct", p.cpu_auto_vram_pct);
        p.mtp_conf = get_b(jp, "mtp_conf", p.mtp_conf);
        p.mtp_kmin = get_i(jp, "mtp_kmin", p.mtp_kmin);
        p.mtp_kmax = get_i(jp, "mtp_kmax", p.mtp_kmax);
        p.mtp_tau = (float)get_d(jp, "mtp_tau", p.mtp_tau);
        p.lk_lmax = get_i(jp, "lk_lmax", p.lk_lmax);
        p.pfb_big = get_i(jp, "pfb_big", p.pfb_big);
        p.ckpt_every = get_i(jp, "ckpt_every", p.ckpt_every);
        p.ngram_pin = get_b(jp, "ngram_pin", p.ngram_pin);
        p.async_feed = get_b(jp, "async_feed", p.async_feed);

        out.valid = !out.key_sha256.empty();
        return out.valid;
    } catch (...) {
        return false;
    }
}

inline void print_qfn_w8_wisdom_summary(const QfnModelWisdom& w) {
    const auto& p = w.plan;
    fprintf(stderr,
            "[perf-tuner] L2 Model Wisdom (qfn_w8) %s: %s (key=%s, %.2f s)\n"
            "  * Collectives : decode_comm=%s ar_p2p_fast=%d ar_host_fast=%d (DDR4-loaded host=%.1fus p2p=%.1fus; idle %.1f/%.1fus; PF ce=%.1f/host=%.1f GB/s) pcie_bal=%d cpu_pcie_aware=%d\n"
            "  * CPU lane    : mode=%d thr=%d pct=%d/%d min_cold=%d max_s=%d spin=%dus btouch=%d m1_first=%d auto_vram=%.0f%%"
            " (W8 M1=%.1f M4=%.1f GB/s, L3=%.2fx)\n"
            "  * EC / KV     : ec_pf=%d ec_mult=%d copies=%d/%d dec_blk=%d mid_blk=%d pf_warm=%d(%d,%s,vic=%.0f) pfb_big=%d ckpt=%d\n"
            "  * Idx / Spec  : idx_tc_dec=%d ik_int8=%d (64K bf16=%.1fus i8=%.1fus) head1/4=%.0f/%.0fus df_opt=%d(%.1f+%.1fR) mtp_conf=%d(%d..%d) lk_lmax=%d ngram_pin=%d\n",
            w.loaded_from_cache ? "CACHE HIT" : "CALIBRATED",
            w.source_path.c_str(), w.key_sha256.substr(0, 12).c_str(), w.tune_duration_s,
            p.decode_comm_host ? "host" : "p2p", (int)p.ar_p2p_fast, (int)p.ar_host_fast,
            w.bench.gpu_ar_host_fast_us, w.bench.gpu_ar_p2p_fast_us,
            w.bench.gpu_ar_host_idle_us, w.bench.gpu_ar_p2p_idle_us,
            w.bench.gpu_pf_ce_gbs, w.bench.gpu_pf_host_gbs,
            (int)p.pcie_bal, (int)p.cpu_pcie_aware,
            p.cpu_lane_mode, p.cpu_threads, p.cpu_pct_single, p.cpu_pct_batch, p.cpu_min_cold, p.cpu_max_single,
            p.cpu_spin_us, (int)p.cpu_btouch, (int)p.cpu_m1_first, p.cpu_auto_vram_pct,
            w.bench.cpu_w8_m_gbs[0], w.bench.cpu_w8_m_gbs[2], w.bench.cpu_l3_warm_speedup,
            (int)p.ec_pf, (int)p.ec_mult, p.ec_copies, p.ec_copies_b, p.kv_cache_dec_blocks, p.kv_pf_mid_blocks,
            (int)p.pf_warm, p.pf_warm_cap, p.pf_warm_sync ? "sync" : "async", p.pf_warm_vic_max, p.pfb_big, p.ckpt_every,
            (int)p.idx_tc_dec, (int)p.ik_int8, w.bench.gpu_idx_bf16_us, w.bench.gpu_idx_i8_us,
            w.bench.gpu_head_us[0], w.bench.gpu_head_us[1],
            p.df_opt_mode, p.df_fixed_ms, p.df_row_ms,
            (int)p.mtp_conf, p.mtp_kmin, p.mtp_kmax, p.lk_lmax, (int)p.ngram_pin);
}

}  // namespace flash
