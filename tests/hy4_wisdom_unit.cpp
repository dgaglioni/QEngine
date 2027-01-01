// Zero-GPU Unit Test for Tencent Hy4 / Hy4.1-Flash Level 2 Model Wisdom (MW_Hy4.1_W8A16)
// Validates:
//   1. JSON round-trip serialization & parsing (schema qe-wisdom-hy4-1)
//   2. Itemized key invalidation diffs (L1 hw_fp, checkpoint, build, ngpu, P2P, max_ctx, KV fmt, Engram, all_vram)
//   3. Automatic mixed-VRAM proportional HY4_TP_GROUPS (strict no-op on equal-VRAM cards)
//   4. Physics-grounded derivation across 9 simulated multi-rig hardware archetypes
//   5. Hy4DfOpt 2-param Huber-clamped RLS + [1.0, 1.8] online cal_eff anti-death-spiral

#include "models/hy4/hy4_wisdom.h"
#include "models/hy4/xray_hy4.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace hy4;
using namespace qe_pt;

static HwProfile make_hw(const std::string& cpu_model, int pcores, int ecores, int numa, double l3_eff,
                         double dram_peak, int dram_opt_th, bool avx2, int ngpu, int sm_maj, int sm_cnt,
                         long long vram_mib, double hbm_gbs, bool p2p, double h2d_loaded,
                         double ring_p2p_us, double ring_host_us, double sm_push_gbs, double dma_gbs,
                         double seq_mbs) {
    HwProfile hw;
    hw.valid = true;
    hw.fp.cpu_model = cpu_model;
    hw.fp.cpu_physical = pcores + ecores;
    hw.fp.cpu_pcores = pcores;
    hw.fp.cpu_ecores = ecores;
    hw.fp.numa_nodes = numa;
    hw.fp.isa_flags = avx2 ? "avx2,fma,f16c" : "scalar";
    hw.cpu.l3_effective_mib = l3_eff;
    hw.cpu.l3_sysfs_mib = l3_eff;
    hw.cpu.dram_peak_gbs = dram_peak;
    hw.cpu.dram_optimal_threads = dram_opt_th;
    hw.storage.seq_read_mbs = seq_mbs;
    hw.interconnect.p2p_ok_all = p2p;
    hw.interconnect.ring_p2p_loaded_us = ring_p2p_us;
    hw.interconnect.ring_host_loaded_us = ring_host_us;
    hw.interconnect.p2p_sm_push_mean_gbs = sm_push_gbs;
    hw.interconnect.p2p_dma_mean_gbs = dma_gbs;
    for (int i = 0; i < ngpu; i++) {
        GpuFpInfo g;
        g.index = i;
        g.sm_major = sm_maj;
        g.sm_count = sm_cnt;
        g.vram_total_mib = vram_mib;
        hw.fp.gpus.push_back(g);
        GpuMetrics gm;
        gm.hbm_copy_gbs = hbm_gbs;
        hw.gpus.push_back(gm);
        hw.interconnect.pcie_h2d_simul_loaded_gbs.push_back(h2d_loaded);
    }
    hw.fp_sha256 = sha256_hex(cpu_model + std::to_string(ngpu) + std::to_string(p2p));
    return hw;
}

int main() {
    // ---- Test 1: compute_auto_tp_groups (equal VRAM = strict no-op, mixed VRAM = proportional) ----
    {
        auto eq = compute_auto_tp_groups({24576, 24576, 24576, 24576});
        assert(eq.empty()); // equal VRAM -> no-op (never strand slots for NBIO PCIe skew!)
        auto slight = compute_auto_tp_groups({24576, 24576, 23800, 24576});
        assert(slight.empty()); // < 1.15 ratio / < 1.5 GiB delta -> no-op
        auto mixed4 = compute_auto_tp_groups({24576, 24576, 16384, 16384});
        assert(mixed4.size() == 4);
        assert(mixed4[0] + mixed4[1] + mixed4[2] + mixed4[3] == 12);
        assert(mixed4[0] > mixed4[2] && mixed4[1] > mixed4[3]); // 4,4,2,2
        auto mixed2 = compute_auto_tp_groups({49152, 24576});
        assert(mixed2.size() == 2 && mixed2[0] == 8 && mixed2[1] == 4);
        auto mixed3 = compute_auto_tp_groups({49152, 24576, 24576});
        assert(mixed3.size() == 3 && mixed3[0] == 6 && mixed3[1] == 3 && mixed3[2] == 3);
        // Equal VRAM + EPYC NBIO 1.69x PCIe skew (< 1.80x) -> strict no-op!
        auto nbio = compute_auto_tp_groups({24576, 24576, 24576, 24576}, 1.15, 1536, {19.5, 11.5, 19.2, 11.5}, 1.80);
        assert(nbio.empty());
        // Equal VRAM + genuine x16/x4 riser 3.3x PCIe skew (>= 1.80x) -> weighted!
        auto riser = compute_auto_tp_groups({24576, 24576, 24576, 24576}, 1.15, 1536, {20.0, 20.0, 6.0, 6.0}, 1.80);
        assert(riser.size() == 4 && riser[0] > riser[2] && riser[0] + riser[1] + riser[2] + riser[3] == 12);
        printf("[PASS] Test 1: compute_auto_tp_groups (equal/NBIO no-op + mixed VRAM & mixed PCIe x16/x4)\n");
    }

    // ---- Test 2: JSON round-trip & itemized key diffs ----
    {
        Hy4ModelWisdom w;
        w.created_utc = "2026-12-31T15:00:00Z";
        w.tune_duration_s = 1.25;
        w.key.hw_fp_sha256 = sha256_hex("hw_a");
        w.key.model_fp = "hy41_fw8_df21";
        w.key.engine_build_id = "hy4-pt1-test";
        w.key.ngpu = 4;
        w.key.p2p_active = true;
        w.key.max_ctx = 1048576;
        w.key.kv_in_ram = true;
        w.key.kv_q8 = false;
        w.key.xik_i8 = true;
        w.key.engram_ram = false;
        w.key.all_vram = false;
        w.key_sha256 = w.key.sha256();
        w.bench.cpu_q8_m_gbs[0] = 98.4;
        w.bench.cpu_l3_warm_speedup = 1.38;
        w.bench.gpu_q8_h16_speedup = 1.09;
        w.bench.gpu_q8_h16_r6_speedup = 1.04;
        w.bench.gpu_pf_i8_speedup = 1.65;
        w.bench.gpu_dec_ar_host_us = 32.0;
        w.bench.gpu_dec_ar_p2p_push_us = 28.0;
        w.bench.gpu_dec_ar_p2p_rsag_us = 22.0;
        w.bench.gpu_pf_ar_sm_us = 1850.0;
        w.bench.gpu_pf_ar_dma_us = 2400.0;
        w.bench.gpu_pf_ar_host_us = 3600.0;
        w.bench.gpu_pf_ring_order = {0, 1, 3, 2};
        w.plan.l3_cap_mb = 144;
        w.plan.cpu_spin_us = 5280;
        w.plan.pf_ring_order = {0, 1, 3, 2};
        w.plan.auto_tp_groups = {4, 4, 2, 2};
        w.plan.ram_floor_gib = 8.0;
        w.valid = true;

        const std::string js = serialize_hy4_wisdom(w);
        Hy4ModelWisdom parsed;
        assert(parse_hy4_wisdom(js, parsed));
        assert(parsed.valid);
        assert(parsed.key_sha256 == w.key_sha256);
        assert(parsed.plan.l3_cap_mb == 144);
        assert(parsed.plan.cpu_spin_us == 5280);
        assert(parsed.plan.pf_ring_order == w.plan.pf_ring_order);
        assert(parsed.plan.auto_tp_groups == w.plan.auto_tp_groups);
        assert(std::fabs(parsed.bench.gpu_dec_ar_p2p_rsag_us - 22.0) < 0.01);
        assert(std::fabs(parsed.bench.cpu_q8_m_gbs[0] - 98.4) < 0.01);

        Hy4WisdomKey k2 = w.key;
        k2.hw_fp_sha256 = sha256_hex("hw_b");
        k2.p2p_active = false;
        k2.max_ctx = 4194304;
        k2.kv_q8 = true;
        k2.engram_ram = true;
        auto diffs = diff_hy4_wisdom_keys(w.key, k2);
        assert(diffs.size() == 5);
        printf("[PASS] Test 2: JSON round-trip & 5-field key invalidation diff\n");
    }

    // ---- Test 3: 9 Simulated Multi-Rig Archetypes ----
    Hy4WisdomBench b_fast;
    b_fast.cpu_q8_m_gbs[0] = 98.0; b_fast.cpu_q8_m_gbs[1] = 94.0;
    b_fast.cpu_q8_m_gbs[2] = 88.0; b_fast.cpu_q8_m_gbs[3] = 72.0;
    b_fast.cpu_l3_warm_speedup = 1.40;
    b_fast.gpu_q8_h16_speedup = 1.09;
    b_fast.gpu_q8_h16_r6_speedup = 1.03;
    b_fast.gpu_pf_i8_speedup = 1.80;
    b_fast.gpu_dec_ar_host_us = 34.0;
    b_fast.gpu_dec_ar_p2p_push_us = 28.0;
    b_fast.gpu_dec_ar_p2p_rsag_us = 21.0;
    b_fast.gpu_pf_ar_sm_us = 1800.0;
    b_fast.gpu_pf_ar_dma_us = 2400.0;
    b_fast.gpu_pf_ar_host_us = 3500.0;
    b_fast.gpu_pf_ring_order = {0, 1, 3, 2};
    b_fast.est_draft_plus_head_ms = 3.6;

    // Archetype 1: 4x RTX 3090 24 GB P2P + 32C EPYC 7R13 ESXi VM (192 MiB L3)
    {
        auto hw = make_hw("EPYC 7R13", 32, 0, 1, 192.0, 128.0, 24, true, 4, 8, 82, 24576, 800.0,
                          true, 11.5, 1.4, 4.6, 26.0, 26.2, 3200.0);
        hw.fp.ram_total_mib = 348000;
        Hy4WisdomKey k; k.ngpu = 4; k.p2p_active = true;
        auto p = derive_hy4_wisdom_plan(hw, k, b_fast, false, 24576);
        assert(!p.cpu_lane_auto_off);
        assert(p.l3_cap_mb == 144);          // 0.75 * 192 MiB (fixes static 24 MB cap!)
        assert(p.cpu_spin_us >= 5000 && p.cpu_spin_us <= 8000);
        assert(p.use_p2p_dec && p.use_p2p_dec_rsag && p.use_p2p_pf && p.use_p2p_pf_sm);
        assert(p.pf_ring_order == std::vector<int>({0, 1, 3, 2}));
        assert(p.chunk == 8192);
        assert(p.admit_step_cap == 84);
        assert(p.df_t_row_ms >= 1.5 && p.df_t_row_ms <= 6.0); // verify ms unit (never 30.0 clamp!)
        assert(p.ram_floor_gib == 8.0);
        assert(p.auto_tp_groups.empty());
        assert(p.cpu_pct_r1 >= 60 && p.cpu_pct_r1 <= 85);
        assert(p.cpu_pct_batch >= 75 && p.cpu_pct_batch <= 90);
        // Verify R=6 q8_h16 regression gate cleanly disables q8_h16 if R=6 slows down
        auto b_reg = b_fast;
        b_reg.gpu_q8_h16_r6_speedup = 0.94;
        auto p_reg = derive_hy4_wisdom_plan(hw, k, b_reg, false, 24576);
        assert(!p_reg.q8_h16);
        // Verify DDR4-loaded Host-L3 beats dual-NBIO PHB P2P when faster under load (while keeping P2P SM prefill)
        auto b_phb = b_fast;
        b_phb.gpu_dec_ar_host_us = 21.5;
        b_phb.gpu_dec_ar_p2p_rsag_us = 24.3;
        auto p_phb = derive_hy4_wisdom_plan(hw, k, b_phb, false, 24576);
        assert(!p_phb.use_p2p_dec && !p_phb.use_p2p_dec_rsag && p_phb.use_p2p_pf && p_phb.use_p2p_pf_sm);
        printf("[PASS] Archetype 1: 4x RTX 3090 P2P + 32C EPYC (l3_cap=%dMB, spin=%dus, pct=%d/%d, df_row=%.2fms, ring=0-1-3-2)\n",
               p.l3_cap_mb, p.cpu_spin_us, p.cpu_pct_r1, p.cpu_pct_batch, p.df_t_row_ms);
    }

    // Archetype 2: 4x RTX 3090 Non-P2P + 32C EPYC
    {
        auto hw = make_hw("EPYC 7R13", 32, 0, 1, 192.0, 128.0, 24, true, 4, 8, 82, 24576, 800.0,
                          false, 11.5, 0.0, 4.8, 0.0, 0.0, 3000.0);
        Hy4WisdomKey k; k.ngpu = 4; k.p2p_active = false;
        auto p = derive_hy4_wisdom_plan(hw, k, b_fast, false, 24576);
        assert(!p.use_p2p_dec && !p.use_p2p_dec_rsag && !p.use_p2p_pf_sm);
        printf("[PASS] Archetype 2: 4x RTX 3090 Non-P2P (host collectives enforced)\n");
    }

    // Archetype 3: 4x RTX 4090 P2P + 64C EPYC Zen4
    {
        auto hw = make_hw("EPYC 9554", 64, 0, 1, 256.0, 320.0, 32, true, 4, 8, 128, 24576, 950.0,
                          true, 22.0, 1.2, 4.2, 25.0, 25.5, 6500.0);
        Hy4WisdomKey k; k.ngpu = 4; k.p2p_active = true;
        auto p = derive_hy4_wisdom_plan(hw, k, b_fast, false, 24576);
        assert(p.cpu_threads == 32);         // capped at 32 on 1P
        assert(p.l3_cap_mb == 192);          // capped at 192 MB max
        assert(p.engram_threads >= 12);
        printf("[PASS] Archetype 3: 4x RTX 4090 + 64C EPYC Zen4 (th=%d, l3=%dMB)\n", p.cpu_threads, p.l3_cap_mb);
    }

    // Archetype 4: 2x RTX 5090 32 GB Blackwell + Ryzen 9950X3D (2-CCD 128 MiB L3)
    {
        auto hw = make_hw("Ryzen 9 9950X3D", 16, 0, 1, 128.0, 90.0, 12, true, 2, 12, 170, 32768, 1600.0,
                          true, 45.0, 1.0, 3.8, 48.0, 50.0, 7000.0);
        Hy4WisdomKey k; k.ngpu = 2; k.p2p_active = true;
        auto p = derive_hy4_wisdom_plan(hw, k, b_fast, false, 32768);
        assert(p.l3_cap_mb == 96);           // 0.75 * 128 MiB
        assert(!p.use_p2p_dec_rsag);         // ngpu == 2 -> PUSH not RSAG
        assert(p.chunk == 8192);
        printf("[PASS] Archetype 4: 2x RTX 5090 + Ryzen 9950X3D (l3=%dMB, rsag=%d)\n", p.l3_cap_mb, (int)p.use_p2p_dec_rsag);
    }

    // Archetype 5: 2x RTX PRO 6000 96 GB (all_vram!) + 2P 192C Xeon
    {
        auto hw = make_hw("Xeon 8592+", 128, 0, 2, 320.0, 450.0, 48, true, 2, 12, 188, 98304, 1700.0,
                          true, 50.0, 0.9, 3.5, 52.0, 54.0, 7000.0);
        Hy4WisdomKey k; k.ngpu = 2; k.p2p_active = true; k.all_vram = true;
        auto p = derive_hy4_wisdom_plan(hw, k, b_fast, false, 98304);
        assert(p.cpu_lane_auto_off);
        assert(p.cpu_pct_r1 == 0 && p.cpu_pct_batch == 0);
        printf("[PASS] Archetype 5: 2x 96GB all_vram + 2P Xeon (cpu_lane auto_off=1)\n");
    }

    // Archetype 6: 4x Mixed VRAM (2x 24 GB + 2x 16 GB)
    {
        auto hw = make_hw("EPYC 7543", 32, 0, 1, 256.0, 140.0, 24, true, 4, 8, 82, 24576, 750.0,
                          true, 10.0, 1.5, 4.5, 22.0, 23.0, 3000.0);
        hw.fp.gpus[2].vram_total_mib = 16384;
        hw.fp.gpus[3].vram_total_mib = 16384;
        Hy4WisdomKey k; k.ngpu = 4; k.p2p_active = true;
        auto p = derive_hy4_wisdom_plan(hw, k, b_fast, false, 16384, {23000, 23000, 15000, 15000});
        assert(p.chunk == 4096);             // auto-capped on <20 GiB card
        assert(p.auto_tp_groups.size() == 4 && p.auto_tp_groups[0] > p.auto_tp_groups[2]);
        printf("[PASS] Archetype 6: 4x Mixed VRAM 24+16 GB (chunk=%d, groups=%d,%d,%d,%d)\n",
               p.chunk, p.auto_tp_groups[0], p.auto_tp_groups[1], p.auto_tp_groups[2], p.auto_tp_groups[3]);
    }

    // Archetype 7: Intel Core Ultra 8P+16E Hybrid (HT off -> tp_lane_shared = true -> spin_us MUST be 0!)
    {
        auto hw = make_hw("Core Ultra 7 270K", 8, 16, 1, 30.0, 82.0, 8, true, 4, 12, 84, 16384, 960.0,
                          false, 18.0, 0.0, 4.0, 0.0, 0.0, 4500.0);
        Hy4WisdomKey k; k.ngpu = 4; k.p2p_active = false;
        auto p = derive_hy4_wisdom_plan(hw, k, b_fast, /*tp_lane_shared=*/true, 16384);
        assert(p.cpu_spin_us == 0);          // Common Pitfall #16 protection!
        assert(p.chunk == 4096);
        assert(p.l3_cap_mb == 23 || p.l3_cap_mb == 22);
        printf("[PASS] Archetype 7: Intel Hybrid 8P+16E shared-core (spin=%dus, l3=%dMB)\n", p.cpu_spin_us, p.l3_cap_mb);
    }

    // Archetype 8: 8x RTX 3090 (>=75% VRAM resident -> CPU lane auto-off)
    {
        auto hw = make_hw("2P Xeon 8380", 80, 0, 2, 120.0, 260.0, 48, true, 8, 8, 82, 24576, 800.0,
                          true, 14.0, 2.0, 6.0, 24.0, 25.0, 3500.0);
        Hy4WisdomKey k; k.ngpu = 8; k.p2p_active = true;
        auto p = derive_hy4_wisdom_plan(hw, k, b_fast, false, 24576, {}, /*avg_vram_frac=*/0.82);
        assert(p.cpu_lane_auto_off);
        printf("[PASS] Archetype 8: 8x RTX 3090 @ 82%% VRAM (cpu_lane auto_off=1)\n");
    }

    // Archetype 9: Pre-AVX2 scalar CPU + slow SATA SSD
    {
        auto hw = make_hw("Xeon E5-2680 v1", 16, 0, 2, 40.0, 50.0, 12, false, 4, 8, 82, 24576, 800.0,
                          false, 10.0, 0.0, 6.0, 0.0, 0.0, 500.0);
        Hy4WisdomKey k; k.ngpu = 4; k.p2p_active = false;
        auto p = derive_hy4_wisdom_plan(hw, k, Hy4WisdomBench{}, false, 24576);
        assert(p.cpu_lane_auto_off);
        assert(p.engram_threads == 4);
        printf("[PASS] Archetype 9: Pre-AVX2 CPU + SATA SSD (cpu_lane auto_off=1, eg_th=%d)\n", p.engram_threads);
    }

    // ---- Test 4: Hy4DfOpt Huber-clamped RLS + [1.0, 1.8] cal_eff anti-death-spiral ----
    {
        Hy4DfOpt opt;
        opt.enabled = true;
        opt.mode = 2;
        opt.a0 = opt.a = 18.0;
        opt.b0 = opt.b = 4.0;
        // Feed 40 observations matching true curve T(R) = 20 + 5*(R-1) + one 350ms outlier (Huber-clamped!)
        float conf_hi[7] = {2.5f, 2.2f, 2.0f, 1.8f, 1.5f, 1.2f, 0.8f};
        float conf_lo[7] = {-1.0f, -1.5f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f};
        for (int i = 0; i < 40; i++) {
            const int R = (i % 2 == 0) ? 1 : 6;
            const double true_ms = 20.0 + 5.0 * (R - 1);
            opt.observe(R, (i == 10) ? 350.0 : true_ms, R - 1, std::min(R - 1, 3), conf_hi);
        }
        assert(opt.a > 16.0 && opt.a < 26.0);
        assert(opt.b > 3.5 && opt.b < 7.0);
        assert(opt.cal_eff >= 1.0 && opt.cal_eff <= 1.8);
        const int k_hi = opt.pick_k(conf_hi, 7, 2.5);
        const int k_lo = opt.pick_k(conf_lo, 7, 2.5);
        assert(k_hi > k_lo);
        // Hammer 80 zero-accept rounds -> verify cal_eff stays clamped <= 1.8 (no m=1 death spiral!)
        for (int i = 0; i < 80; i++) opt.observe(4, 35.0, 3, 0, conf_hi);
        assert(opt.cal_eff <= 1.8001 && opt.cal_eff >= 1.0);
        printf("[PASS] Test 4: Hy4DfOpt Huber RLS (a=%.2f, b=%.2f, k_hi=%d, k_lo=%d, cal_eff=%.2f)\n",
               opt.a, opt.b, k_hi, k_lo, opt.cal_eff);
    }

    printf("ALL hy4_wisdom_unit TESTS PASSED!\n");
    return 0;
}
