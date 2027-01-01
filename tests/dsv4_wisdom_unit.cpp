// Zero-GPU Multi-Rig Unit Test for Perf-Tuner Level 2: Model Wisdom MW_DSV4.1_1214 (qe-wisdom-dsv4-1)
// Validates JSON round-trip, WisdomKey cascade diffs, and complete parameter derivation across 9 diverse rig archetypes!
#include "../src/models/dsv4/dsv4_wisdom.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>

static qe_pt::HwProfile make_rig(int ngpu, const std::string& gname, int sm_maj, int sm_min, int sms,
                                 long long vram_mib, double hbm_gbs, double tflops, bool p2p,
                                 std::vector<double> h2d_loaded, int pcores, int ecores, int numa,
                                 int l3_mib, double dram_gbs, const std::string& isa,
                                 long long ram_mib, bool uring, double lat4k_us, int opt_ut, int opt_qd) {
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
    hw.fp.io_uring_ok = uring;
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
    hw.interconnect.p2p_ok_all = p2p;
    hw.interconnect.p2p_pair_count = p2p ? (ngpu * (ngpu - 1) / 2) : 0;
    hw.interconnect.pcie_h2d_simul_loaded_gbs = h2d_loaded;
    hw.interconnect.pcie_h2d_simul_idle_gbs = h2d_loaded;
    for (auto& v : hw.interconnect.pcie_h2d_simul_idle_gbs) v *= 1.35;
    hw.interconnect.ring_p2p_loaded_us = p2p ? 36.5 : 0.0;
    hw.interconnect.ring_host_loaded_us = 36.0;
    hw.storage.io_uring_ok = uring;
    hw.storage.rand4k_qd1_lat_us = lat4k_us;
    hw.storage.optimal_uring_threads = opt_ut;
    hw.storage.optimal_uring_qd = opt_qd;
    hw.fp_sha256 = hw.fp.sha256();
    return hw;
}

int main() {
    printf("=== dsv4_wisdom_unit (0%% GPU, 13 simulated rig archetypes across NC=1..12) ===\n");

    // Archetype 1: 4x RTX 3090 24GB P2P + 32C EPYC ESXi VM (our reference rig!)
    {
        auto hw = make_rig(4, "RTX 3090", 8, 6, 82, 24576, 800.0, 120.0, true,
                           {14.0, 10.2, 14.8, 10.3}, 32, 0, 1, 160, 91.0, "avx2,fma,f16c", 348449, true, 45.0, 8, 128);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 4; k.p2p_active = true; k.max_ctx = 1048576; k.zero_swap_possible = true;
        dsv4::WisdomBench b;
        b.cpu_mxfp4_m_gbs[0] = 102.0; b.cpu_mxfp4_m_gbs[1] = 90.0; b.cpu_mxfp4_m_gbs[2] = 68.0; b.cpu_mxfp4_m_gbs[3] = 37.0;
        b.gpu_deq_fp4_us = 38.5; b.gpu_fx_fp4_crossover_frag = 80; b.gpu_fx_fp4_crossover_canon = 48;
        b.gpu_head_bf16s_us[0]=410; b.gpu_head_bf16s_us[1]=430; b.gpu_head_bf16s_us[2]=445; b.gpu_head_bf16s_us[3]=460; b.gpu_head_bf16s_us[4]=473; b.gpu_head_bf16s_us[5]=501;
        b.gpu_head_mma_us[0]=700; b.gpu_head_mma_us[1]=580; b.gpu_head_mma_us[2]=510; b.gpu_head_mma_us[3]=470; b.gpu_head_mma_us[4]=454; b.gpu_head_mma_us[5]=461;
        b.gpu_hsred_push_us = 2100.0; b.gpu_hsred_pull_us = 2800.0; b.gpu_hsred_best_nch = 6;
        b.gpu_shared_vs_routed_ratio = 1.88; b.est_draft_plus_head_ms = 4.6;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false);
        assert(!p.xring_host);
        assert(p.hsred_push && p.hsred_nch == 6);
        assert(p.head_mma_min_r == 5 && p.head_mma_draft);
        assert(p.fx_fp4_max_frag == 80 && p.fx_fp4_max_canon == 48);
        assert(p.max_mrg >= 32);
        assert(p.dyn_margin == 1.5f && !p.dual_ema);
        assert(p.cpu_spin_us >= 6000 && p.cpu_spin_us <= 10000);
        assert(std::fabs(p.owner_sh_load - 1.88f / 14.0f) < 0.005f);
        assert(p.chunk == 16384 && p.small_prefill == 96);
        assert(p.l3_cap_mb == 120 && p.prefetch == 6 && p.pf_early == 4);
        assert(p.eg_uring_threads == 8 && p.eg_uring_qd == 128);

        // Verify JSON round-trip & WisdomKey cascade diff!
        dsv4::ModelWisdom w; w.key = k; w.key_sha256 = k.sha256(); w.bench = b; w.plan = p; w.valid = true;
        std::string js = dsv4::serialize_dsv4_wisdom(w);
        dsv4::ModelWisdom w2;
        assert(dsv4::parse_dsv4_wisdom(js, w2));
        assert(w2.key_sha256 == w.key_sha256);
        assert(w2.plan.head_mma_min_r == 5 && w2.plan.max_mrg == p.max_mrg && w2.plan.hsred_nch == 6);
        auto k_nop2p = k; k_nop2p.p2p_active = false; k_nop2p.max_ctx = 4194304;
        auto diffs = dsv4::diff_wisdom_keys(k, k_nop2p);
        assert(diffs.size() == 2);
        printf("[PASS 1] 4x RTX 3090 P2P + 32C EPYC + JSON round-trip + key diff verified!\n");
    }

    // Archetype 2: 4x RTX 3090 Non-P2P (dramatic P2P OFF adaptation!)
    {
        auto hw = make_rig(4, "RTX 3090", 8, 6, 82, 24576, 800.0, 120.0, false,
                           {12.0, 12.0, 12.0, 12.0}, 32, 0, 1, 160, 91.0, "avx2,fma,f16c", 348449, true, 45.0, 8, 128);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 4; k.p2p_active = false;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false);
        assert(p.xring_host == true);
        assert(p.hsred_push == false);
        assert(p.small_prefill == 128 && p.pfas_min == 1024 && p.pfwob_min == 4096);
        printf("[PASS 2] 4x RTX 3090 Non-P2P verified (xring_host=1, hsred_push=0, small_pf=128)!\n");
    }

    // Archetype 3: 4x RTX 4090 24GB P2P + 64C EPYC Zen 4 (AVX-512)
    {
        auto hw = make_rig(4, "RTX 4090", 8, 9, 128, 24576, 940.0, 300.0, true,
                           {22.0, 22.0, 22.0, 22.0}, 64, 0, 1, 256, 220.0, "avx2,fma,f16c,avx512f,avx512bw,avx512bf16", 524288, true, 30.0, 8, 128);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 4; k.p2p_active = true;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false);
        assert(p.head_mma_min_r == 4);
        assert(p.cpu_threads == 32); // 1P server cap
        assert(p.idx_ksplit_target_ctas >= 550);
        assert(p.m_eff[1] >= 0.90);
        printf("[PASS 3] 4x RTX 4090 + 64C Zen 4 AVX-512 verified (head_mma>=4, idx_ctas=%d, threads=32)!\n", p.idx_ksplit_target_ctas);
    }

    // Archetype 4: 2x RTX 5090 32GB Blackwell (sm_120, 170 SMs) + Ryzen 9950X3D (128 MiB L3)
    {
        auto hw = make_rig(2, "RTX 5090", 12, 0, 170, 32768, 1650.0, 420.0, true,
                           {44.0, 44.0}, 16, 0, 1, 128, 85.0, "avx2,fma,f16c,avx512f", 196608, true, 25.0, 8, 128);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 2; k.p2p_active = true; k.zero_swap_possible = false;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false);
        assert(p.idx_ksplit_target_ctas >= 768);
        assert(p.head_mma_min_r == 4);
        assert(p.l3_cap_mb == 96);
        printf("[PASS 4] 2x RTX 5090 sm_120 + Ryzen 9950X3D verified (idx_ctas=%d, l3_cap=%dMB)!\n", p.idx_ksplit_target_ctas, p.l3_cap_mb);
    }

    // Archetype 5: 2x RTX PRO 6000 Blackwell 96GB + 2P 192C Xeon
    {
        auto hw = make_rig(2, "RTX PRO 6000", 12, 0, 188, 98304, 1750.0, 480.0, true,
                           {48.0, 48.0}, 192, 0, 2, 512, 480.0, "avx2,fma,f16c,avx512f,avx512bw", 1048576, true, 20.0, 8, 128);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 2; k.p2p_active = true; k.max_ctx = 4194304;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false, 98304, 16384);
        assert(p.max_mrg >= 48);
        assert(p.small_prefill == 64 && p.pfx_max == 96);
        assert(p.cpu_threads == 48); // 2P server cap
        printf("[PASS 5] 2x RTX PRO 6000 96GB + 2P 192C Xeon verified (max_mrg=%d, threads=%d)!\n", p.max_mrg, p.cpu_threads);
    }

    // Archetype 6: 4x Mixed VRAM/PCIe (2x 24GB x16 + 2x 16GB x4)
    {
        auto hw = make_rig(4, "RTX 4080/3090 Mix", 8, 6, 76, 16384, 700.0, 110.0, false,
                           {20.0, 20.0, 6.4, 6.4}, 24, 0, 1, 96, 80.0, "avx2,fma,f16c", 262144, true, 50.0, 6, 64);
        hw.fp.gpus[0].vram_total_mib = 24576; hw.fp.gpus[1].vram_total_mib = 24576;
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 4; k.p2p_active = false; k.zero_swap_possible = false;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false, 16384, 512);
        assert(p.chunk == 4096);
        assert(p.max_mrg <= 28);
        assert(p.pfx_nmax == 4096);
        printf("[PASS 6] 4x Mixed 24GB+16GB PCIe x16+x4 verified (chunk=%d, max_mrg=%d)!\n", p.chunk, p.max_mrg);
    }

    // Archetype 7: Intel Core Ultra 8P+16E Hybrid (HT off -> tp_lane_shared=true -> MUST force spin_us=0!)
    {
        auto hw = make_rig(2, "RTX 4090", 8, 9, 128, 24576, 940.0, 300.0, false,
                           {24.0, 24.0}, 8, 16, 1, 36, 75.0, "avx2,fma,f16c", 131072, true, 35.0, 4, 128);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 2; k.p2p_active = false; k.zero_swap_possible = false;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, true /*tp_lane_shared*/);
        assert(p.cpu_spin_us == 0);
        printf("[PASS 7] Intel 8P+16E Hybrid (tp_lane_shared=true) verified (cpu_spin_us=0)!\n");
    }

    // Archetype 8: Constrained 128GB RAM + Slow SATA SSD (no io_uring, 250 us 4K latency)
    {
        auto hw = make_rig(4, "RTX 3090", 8, 6, 82, 24576, 800.0, 120.0, true,
                           {12.0, 12.0, 12.0, 12.0}, 16, 0, 1, 64, 55.0, "avx2,fma,f16c", 131072, false, 250.0, 4, 32);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 4; k.p2p_active = true; k.zero_swap_possible = false;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false);
        assert(p.dyn_margin == 1.0f);
        assert(p.eg_uring_cap == 8 && p.eg_uring_qd == 32 && p.eg_uring_threads == 4);
        printf("[PASS 8] Constrained 128GB RAM + Slow SATA SSD verified (dyn_margin=1.0, uring=4txQD32, cap=8)!\n");
    }

    // Archetype 9: Pre-AVX2 Scalar Fallback CPU
    {
        auto hw = make_rig(2, "RTX 3090", 8, 6, 82, 24576, 800.0, 120.0, true,
                           {14.0, 14.0}, 8, 0, 1, 32, 30.0, "scalar", 131072, true, 60.0, 4, 64);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 2; k.p2p_active = true; k.zero_swap_possible = false;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false);
        assert(p.cpu_pf_max_rows == 0);
        assert(p.m_eff[2] <= 0.45);
        printf("[PASS 9] Pre-AVX2 Scalar CPU fallback verified (cpu_pf_max_rows=0)!\n");
    }

    // Archetype 10: Single-GPU NC=1 96 GB VRAM (RTX PRO 6000 / H100 / B200 / Colab)
    {
        auto hw = make_rig(1, "RTX PRO 6000", 12, 0, 188, 98304, 1750.0, 480.0, false,
                           {48.0}, 32, 0, 1, 128, 180.0, "avx2,fma,f16c,avx512f", 262144, true, 30.0, 8, 128);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 1; k.p2p_active = false; k.max_ctx = 1048576; k.zero_swap_possible = false;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false, 98304, 16384);
        assert(!p.xring_host);
        assert(!p.hsred_push);
        assert(!p.use_sharded_head);
        assert(p.small_prefill == 64);
        assert(p.cpu_minn == 128);
        assert(p.max_mrg >= 48);
        assert(p.chunk == 16384);
        dsv4::ModelWisdom w; w.key = k; w.key_sha256 = k.sha256(); w.bench = b; w.plan = p; w.valid = true;
        dsv4::ModelWisdom w2;
        assert(dsv4::parse_dsv4_wisdom(dsv4::serialize_dsv4_wisdom(w), w2));
        assert(w2.key.nc == 1 && !w2.plan.use_sharded_head && !w2.plan.xring_host);
        printf("[PASS 10] Single-GPU NC=1 96GB (RTX PRO 6000 / Colab) verified (xring_host=0, sharded_head=0, small_pf=64, max_mrg=%d)!\n", p.max_mrg);
    }

    // Archetype 11: Single-GPU NC=1 24 GB VRAM (1x RTX 3090 + CPU offload)
    {
        auto hw = make_rig(1, "RTX 3090", 8, 6, 82, 24576, 800.0, 120.0, false,
                           {16.0}, 32, 0, 1, 160, 91.0, "avx2,fma,f16c", 348449, true, 45.0, 8, 128);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 1; k.p2p_active = false; k.max_ctx = 1048576; k.zero_swap_possible = true;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false);
        assert(!p.xring_host && !p.hsred_push && !p.use_sharded_head);
        assert(p.small_prefill == 96 && p.cpu_minn == 128);
        printf("[PASS 11] Single-GPU NC=1 24GB (1x RTX 3090 + CPU offload) verified (small_pf=96, cpu_minn=128)!\n");
    }

    // Archetype 12: 12-GPU Server (NC=12) with Linux 8-peer-per-GPU P2P rollback (p2p_active=false -> hostx)
    {
        std::vector<double> h2d12(12, 14.0);
        auto hw = make_rig(12, "RTX 3090", 8, 6, 82, 24576, 800.0, 120.0, false,
                           h2d12, 64, 0, 2, 256, 260.0, "avx2,fma,f16c", 524288, true, 35.0, 8, 128);
        dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = 12; k.p2p_active = false; k.max_ctx = 1048576; k.zero_swap_possible = true;
        dsv4::WisdomBench b;
        auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false);
        assert(p.xring_host == true);
        assert(p.hsred_push == false);
        assert(p.use_sharded_head == true);
        assert(p.small_prefill == 128 && p.pfas_min == 1024 && p.pfwob_min == 4096);
        assert(p.cpu_threads == 48);
        dsv4::ModelWisdom w; w.key = k; w.key_sha256 = k.sha256(); w.bench = b; w.plan = p; w.valid = true;
        dsv4::ModelWisdom w2;
        assert(dsv4::parse_dsv4_wisdom(dsv4::serialize_dsv4_wisdom(w), w2));
        assert(w2.key.nc == 12 && w2.plan.xring_host && !w2.plan.hsred_push);
        auto k8 = k; k8.nc = 8; k8.p2p_active = true;
        assert(dsv4::diff_wisdom_keys(k, k8).size() == 2);
        printf("[PASS 12] 12-GPU Server (NC=12, 8-peer P2P rollback -> hostx) verified (xring_host=1, hsred_push=0, threads=48)!\n");
    }

    // Archetype 13: Odd-count 5-GPU and 7-GPU P2P Servers (NC=5, NC=7)
    {
        for (int nc : {5, 7}) {
            std::vector<double> h2d(nc, 18.0);
            auto hw = make_rig(nc, "RTX 4090", 8, 9, 128, 24576, 940.0, 300.0, true,
                               h2d, 48, 0, 1, 192, 180.0, "avx2,fma,f16c,avx512f", 524288, true, 30.0, 8, 128);
            dsv4::WisdomKey k; k.hw_fp_sha256 = hw.fp_sha256; k.nc = nc; k.p2p_active = true;
            dsv4::WisdomBench b;
            auto p = dsv4::derive_dsv4_wisdom_plan(hw, k, b, false);
            assert(!p.xring_host && p.hsred_push && p.use_sharded_head && p.head_mma_min_r == 4);
        }
        printf("[PASS 13] Odd-count 5-GPU & 7-GPU P2P Servers verified!\n");
    }

    printf("ALL 13/13 RIG ARCHETYPES IN dsv4_wisdom_unit PASSED!\n");
    return 0;
}
