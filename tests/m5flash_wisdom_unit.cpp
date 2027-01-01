// Zero-GPU Multi-Rig Unit Test for Perf-Tuner Level 2: Model Wisdom MW_Mistral5_Flash (qe-wisdom-m5flash-1)
// Validates JSON round-trip, M5WisdomKey cascade diffs, and complete parameter derivation across 9 diverse rig archetypes!
#include "../src/models/mistral5_flash/m5flash_wisdom.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>

static qe_pt::HwProfile make_rig(int ngpu, const std::string& gname, int sm_maj, int sm_min, int sms,
                                 long long vram_mib, double hbm_gbs, double tflops, bool p2p,
                                 std::vector<double> h2d_loaded, int pcores, int ecores, int numa,
                                 int l3_mib, double dram_gbs, const std::string& isa,
                                 long long ram_mib, int opt_dram_threads = 0) {
    qe_pt::HwProfile hw;
    hw.valid = true;
    hw.fp.cpu_model = "SimCPU";
    hw.fp.cpu_physical = pcores + ecores;
    hw.fp.cpu_logical = hw.fp.cpu_physical * 2;
    hw.fp.cpu_pcores = pcores;
    hw.fp.cpu_ecores = ecores;
    hw.fp.numa_nodes = numa;
    hw.fp.isa_flags = isa;
    hw.fp.ram_total_mib = ram_mib;
    hw.fp.io_uring_ok = true;
    hw.fp.gpu_count = ngpu;
    hw.fp.p2p_matrix.assign((size_t)ngpu * ngpu, p2p ? '1' : '0');
    for (int i = 0; i < ngpu; i++) hw.fp.p2p_matrix[(size_t)i * ngpu + i] = 'X';
    for (int k = 0; k < ngpu; k++) {
        qe_pt::GpuFpInfo g;
        g.index = k; g.name = gname; g.uuid = "UUID-" + std::to_string(k);
        g.sm_major = sm_maj; g.sm_minor = sm_min; g.sm_count = sms; g.vram_total_mib = vram_mib;
        g.power_limit_w = 290.0; g.clock_gr_lock_max_mhz = 1600;
        hw.fp.gpus.push_back(g);
        qe_pt::GpuMetrics gm;
        gm.index = k; gm.hbm_copy_gbs = hbm_gbs; gm.hbm_read_gbs = hbm_gbs * 1.03; gm.tc_bf16_tflops = tflops;
        hw.gpus.push_back(gm);
    }
    hw.cpu.l3_effective_mib = l3_mib;
    hw.cpu.dram_peak_gbs = dram_gbs;
    hw.cpu.dram_full_lane_gbs = dram_gbs * 0.92;
    hw.cpu.dram_optimal_threads = opt_dram_threads;
    hw.interconnect.p2p_ok_all = p2p;
    hw.interconnect.p2p_pair_count = p2p ? (ngpu * (ngpu - 1) / 2) : 0;
    hw.interconnect.pcie_h2d_simul_loaded_gbs = h2d_loaded;
    hw.interconnect.pcie_h2d_simul_idle_gbs = h2d_loaded;
    for (auto& v : hw.interconnect.pcie_h2d_simul_idle_gbs) v *= 1.25;
    hw.interconnect.p2p_sm_push_mean_gbs = p2p ? 26.0 : 0.0;
    hw.interconnect.ring_p2p_loaded_us = p2p ? 1.5 : 0.0;
    hw.interconnect.ring_host_loaded_us = 4.6;
    hw.fp_sha256 = hw.fp.sha256();
    return hw;
}

int main() {
    printf("=== m5flash_wisdom_unit (0%% GPU, 9 simulated rig archetypes) ===\n");

    // Archetype 1: 4x RTX 3090 24GB P2P (PCIe root-complex Ring PeerDMA) + 32C EPYC ESXi VM
    {
        auto hw = make_rig(4, "RTX 3090", 8, 6, 82, 24576, 800.0, 115.0, true,
                           {12.6, 9.8, 14.0, 9.4}, 32, 0, 1, 192, 127.6, "avx2,fma,f16c", 348449, 20);
        m5::M5WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = true; k.max_ctx = 1048576;
        m5::M5WisdomBench b;
        b.cpu_mxfp4_m_gbs[0] = 115.0; b.cpu_mxfp4_m_gbs[1] = 105.0; b.cpu_mxfp4_m_gbs[2] = 88.0; b.cpu_mxfp4_m_gbs[3] = 55.0;
        b.gpu_dec_ar_p2p_us = 1.3; b.gpu_dec_ar_host_us = 4.4;
        b.gpu_pf_ar_p2p_us = 4100.0; b.gpu_pf_ar_host_us = 13200.0; // topology-optimal ring (0-2-1-3) beats host 3.2x!
        b.gpu_pf_ring_order = {0, 2, 1, 3};
        b.gpu_relayout_best_mult = 1;
        b.est_step_gap_ms = 2.5;
        auto p = m5::derive_m5_wisdom_plan(hw, k, b, false);
        assert(p.max_chunk == 16384);             // >= 24 GiB card -> 16384 chunk amortizes 206 GiB cold-expert PCIe stream
        assert(!p.decode_comm_host);              // P2P won loaded decode AR benchmark
        assert(p.pf_comm_p2p);                    // topology-optimal Ring PeerDMA won!
        assert(p.pf_ring_order == (std::vector<int>{0, 2, 1, 3}));
        assert(p.relayout_blocks == 82);          // 1 * 82 SMs (zero compute SM preemption!)
        assert(p.auto_tp_weights.empty());        // symmetric VRAM & <1.80x PCIe -> strictly uniform!
        assert(p.cpu_threads == 24);              // full 24 dedicated lane P-cores (2x12 W2_COL tiles, NOT clamped to 20!)
        assert(p.admit_decode == 32);
        assert(p.cpu_spin_us >= 2000 && p.cpu_spin_us <= 8000);
        assert(p.df_opt_mode == 2);
        assert(p.warmup_graphs && p.disk_pause_busy);

        // JSON round-trip & cascade invalidation diff check
        m5::M5ModelWisdom w; w.key = k; w.key_sha256 = k.sha256(); w.bench = b; w.plan = p; w.valid = true;
        std::string js = m5::serialize_m5_wisdom(w);
        m5::M5ModelWisdom w2;
        assert(m5::parse_m5_wisdom(js, w2));
        assert(w2.key_sha256 == w.key_sha256);
        assert(w2.plan.relayout_blocks == 82 && !w2.plan.decode_comm_host && w2.plan.pf_comm_p2p);
        assert(w2.plan.pf_ring_order == (std::vector<int>{0, 2, 1, 3}));
        auto k2 = k; k2.p2p_active = false; k2.max_ctx = 4194304; k2.w2_col = false;
        auto diffs = m5::diff_m5_wisdom_keys(k, k2);
        assert(diffs.size() == 3);
        printf("[PASS 1] 4x RTX 3090 P2P Ring(0-2-1-3) + 32C EPYC + JSON round-trip + 3-field key diff verified!\n");
    }

    // Archetype 2: 4x RTX 3090 Non-P2P (host collectives + host-AVX2 prefill AR)
    {
        auto hw = make_rig(4, "RTX 3090", 8, 6, 82, 24576, 800.0, 115.0, false,
                           {12.0, 12.0, 12.0, 12.0}, 32, 0, 1, 192, 120.0, "avx2,fma,f16c", 348449, 24);
        m5::M5WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = false;
        m5::M5WisdomBench b;
        auto p = m5::derive_m5_wisdom_plan(hw, k, b, false);
        assert(p.decode_comm_host == true);
        assert(p.pf_comm_p2p == false);
        assert(p.auto_tp_weights.empty());
        printf("[PASS 2] 4x RTX 3090 Non-P2P verified (dec_ar=host, pf_ar=host-avx2)!\n");
    }

    // Archetype 3: 4x RTX 4090 24GB P2P + 64C EPYC Zen 4 (AVX-512)
    {
        auto hw = make_rig(4, "RTX 4090", 8, 9, 128, 24576, 940.0, 300.0, true,
                           {22.0, 22.0, 22.0, 22.0}, 64, 0, 1, 256, 220.0, "avx2,fma,f16c,avx512f,avx512bw", 524288, 36);
        m5::M5WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = true;
        m5::M5WisdomBench b;
        auto p = m5::derive_m5_wisdom_plan(hw, k, b, false);
        assert(p.cpu_threads == 32);              // 1P server cap = 32
        assert(p.pf_cpu_maxn == 64);              // AVX-512 unlocked wider tail offload
        assert(p.relayout_blocks == 128);         // 1x SM (128)
        printf("[PASS 3] 4x RTX 4090 + 64C Zen 4 AVX-512 verified (threads=32, pf_maxn=64, relayout=128)!\n");
    }

    // Archetype 4: 2x RTX 5090 32GB Blackwell (sm_120) + Ryzen 9950X3D (128 MiB L3)
    {
        auto hw = make_rig(2, "RTX 5090", 12, 0, 170, 32768, 1650.0, 420.0, true,
                           {44.0, 44.0}, 16, 0, 1, 128, 85.0, "avx2,fma,f16c,avx512f,avx512bw", 196608, 12);
        m5::M5WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 2; k.p2p_active = true;
        m5::M5WisdomBench b;
        auto p = m5::derive_m5_wisdom_plan(hw, k, b, false);
        assert(p.max_chunk == 16384);
        assert(p.l3_effective_mib == 128);
        assert(p.cpu_threads == 12);
        assert(p.ram_floor_gib == 4.0);           // < 260 GB host RAM -> tight floor
        printf("[PASS 4] 2x RTX 5090 sm_120 + Ryzen 9950X3D verified (threads=12, l3=128MB)!\n");
    }

    // Archetype 5: 4x RTX PRO 6000 Blackwell 96GB + 2P 192C Xeon (all_vram candidate!)
    {
        auto hw = make_rig(4, "RTX PRO 6000", 12, 0, 188, 98304, 1750.0, 480.0, true,
                           {48.0, 48.0, 48.0, 48.0}, 192, 0, 2, 512, 480.0, "avx2,fma,f16c,avx512f,avx512bw", 1048576, 64);
        m5::M5WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = true; k.max_ctx = 131072;
        m5::M5WisdomBench b;
        b.gpu_pf_ar_p2p_us = 220.0; b.gpu_pf_ar_host_us = 950.0; // NVLink simultaneous 4-way beats host by >4x
        auto p = m5::derive_m5_wisdom_plan(hw, k, b, false);
        assert(p.cpu_threads == 48);              // 2P server cap = 48
        assert(p.kv_ram_mode == "vram");          // 384 GB total VRAM + <=256K ctx -> pure VRAM KV!
        assert(p.pf_comm_p2p == true);            // NVLink unlocks SM-posted P2P prefill AR!
        printf("[PASS 5] 4x RTX PRO 6000 96GB + 2P 192C Xeon verified (threads=48, kv=vram, pf_ar=p2p-sm)!\n");
    }

    // Archetype 6: 4x Mixed VRAM/PCIe (2x 24GB x16 + 2x 16GB x4)
    {
        auto hw = make_rig(4, "RTX 3090/4060Ti Mix", 8, 6, 76, 16384, 700.0, 110.0, false,
                           {20.0, 20.0, 6.4, 6.4}, 24, 0, 1, 96, 80.0, "avx2,fma,f16c", 262144, 16);
        hw.fp.gpus[0].vram_total_mib = 24576; hw.fp.gpus[1].vram_total_mib = 24576;
        m5::M5WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = false;
        m5::M5WisdomBench b;
        auto p = m5::derive_m5_wisdom_plan(hw, k, b, false);
        assert(p.max_chunk == 4096);              // < 20 GiB card -> auto-cap chunk to 4096!
        assert(p.auto_tp_weights.size() == 4);    // auto heterogeneous weights generated!
        assert(p.auto_tp_weights[0] > p.auto_tp_weights[2]);
        printf("[PASS 6] 4x Mixed 24GB+16GB PCIe x16+x4 verified (chunk=4096, weights=%d,%d,%d,%d)!\n",
               p.auto_tp_weights[0], p.auto_tp_weights[1], p.auto_tp_weights[2], p.auto_tp_weights[3]);
    }

    // Archetype 7: Intel Core Ultra 8P+16E Hybrid (tp_lane_shared=true -> MUST force cpu_spin_us=0!)
    {
        auto hw = make_rig(2, "RTX 4090", 8, 9, 128, 24576, 940.0, 300.0, false,
                           {24.0, 24.0}, 8, 16, 1, 36, 75.0, "avx2,fma,f16c", 131072, 8);
        m5::M5WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 2; k.p2p_active = false;
        m5::M5WisdomBench b;
        auto p = m5::derive_m5_wisdom_plan(hw, k, b, true /*tp_lane_shared*/);
        assert(p.cpu_spin_us == 0);
        printf("[PASS 7] Intel 8P+16E Hybrid (tp_lane_shared=true) verified (cpu_spin_us=0)!\n");
    }

    // Archetype 8: 3x RTX 3090 (odd TP=3, e.g. 3-card workstation) + slow PCIe Gen3 x4 risers
    {
        auto hw = make_rig(3, "RTX 3090", 8, 6, 82, 24576, 800.0, 115.0, false,
                           {5.5, 5.4, 5.6}, 16, 0, 1, 64, 55.0, "avx2,fma,f16c", 262144, 10);
        m5::M5WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 3; k.p2p_active = false;
        m5::M5WisdomBench b;
        auto p = m5::derive_m5_wisdom_plan(hw, k, b, false);
        assert(p.auto_tp_weights.empty());        // symmetric slow risers -> uniform weights
        assert(p.admit_decode == 12 && p.rebal_every == 6); // conservative decode DMA pacing on slow PCIe!
        printf("[PASS 8] 3x RTX 3090 TP=3 slow PCIe risers verified (admit_dec=12, rebal=6)!\n");
    }

    // Archetype 9: Pre-AVX2 Scalar Fallback CPU + 12GB GPU
    {
        auto hw = make_rig(2, "RTX 3060 12GB", 8, 6, 28, 12288, 360.0, 45.0, false,
                           {10.0, 10.0}, 8, 0, 1, 16, 30.0, "scalar", 131072, 6);
        m5::M5WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 2; k.p2p_active = false;
        m5::M5WisdomBench b;
        auto p = m5::derive_m5_wisdom_plan(hw, k, b, false);
        assert(!p.pf_hybrid && p.pf_cpu_maxn == 0);
        assert(p.max_chunk == 4096);
        assert(!p.warmup_graphs);                 // < 16 GiB VRAM -> skip upfront graph reserve
        printf("[PASS 9] Pre-AVX2 Scalar CPU + 12GB GPU fallback verified (pf_hybrid=0, chunk=4096, warmup=0)!\n");
    }

    printf("ALL 9/9 MISTRAL 5 FLASH MODEL WISDOM MULTI-RIG ARCHETYPE TESTS PASSED\n");
    return 0;
}
