// Zero-GPU Multi-Rig Synthetic Unit Test for Qwen3.8-Flash-Next W8A16 L2 Model Wisdom
// Validates derive_qfn_w8_wisdom_plan() across 10 diverse hardware archetypes, JSON round-trip,
// and itemized QfnWisdomKey invalidation diffs.
#include "models/qfn_w8/qfn_w8_wisdom.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace flash;

static qe_pt::HwProfile make_hw(int ng, int sm_maj, int sm_min, int sms, long long vram_mib,
                                int phys_cores, long long ram_mib, const std::string& isa,
                                bool p2p_ok, const std::vector<double>& h2d_gbs,
                                double dram_gbs, int l3_mib, bool l3_flat_vm = false,
                                int nvlink = 0, double ring_p2p_us = 18.0, double ring_host_us = 26.0) {
    qe_pt::HwProfile hw;
    hw.valid = true;
    hw.fp.cpu_model = "Synthetic-CPU";
    hw.fp.cpu_physical = phys_cores;
    hw.fp.cpu_logical = phys_cores * 2;
    hw.fp.ram_total_mib = ram_mib;
    hw.fp.isa_flags = isa;
    hw.fp.gpu_count = ng;
    for (int i = 0; i < ng; i++) {
        qe_pt::GpuFpInfo g;
        g.index = i;
        g.uuid = "GPU-SYN-" + std::to_string(i);
        g.name = "Synthetic-GPU";
        g.sm_major = sm_maj;
        g.sm_minor = sm_min;
        g.sm_count = sms;
        g.vram_total_mib = vram_mib;
        g.nvlink_active_count = nvlink;
        g.power_limit_w = 290.0;
        g.power_default_w = 350.0;
        g.power_cap_active = true;
        g.clock_gr_lock_min_mhz = 210;
        g.clock_gr_lock_max_mhz = 1600;
        g.persistence_mode = true;
        hw.fp.gpus.push_back(g);
    }
    hw.fp_sha256 = hw.fp.sha256();
    hw.cpu.dram_peak_gbs = dram_gbs;
    hw.cpu.dram_full_lane_gbs = dram_gbs * 0.90;
    hw.cpu.l3_sysfs_mib = l3_mib;
    hw.cpu.l3_effective_mib = l3_flat_vm ? 0 : l3_mib;
    hw.cpu.l3_flat_vm = l3_flat_vm;
    hw.interconnect.p2p_ok_all = p2p_ok;
    hw.interconnect.pcie_h2d_simul_loaded_gbs = h2d_gbs;
    double mn = 1e9, mx = 0.0;
    for (double v : h2d_gbs) { mn = std::min(mn, v); mx = std::max(mx, v); }
    hw.interconnect.pcie_h2d_asym_ratio = (mn > 0.0) ? (mx / mn) : 1.0;
    hw.interconnect.ring_p2p_loaded_us = ring_p2p_us;
    hw.interconnect.ring_host_loaded_us = ring_host_us;
    return hw;
}

int main() {
    int passed = 0;

    // 1. 4x RTX 3090 P2P OFF + Xeon 28C DDR4 (host-RAM W8A16 rig)
    {
        auto hw = make_hw(4, 8, 6, 82, 24576, 28, 384000, "avx2 fma f16c",
                          false, {12.5, 12.2, 12.0, 11.8}, 85.0, 38);
        QfnWisdomKey k;
        k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = false; k.max_ctx = 1048576; k.kv_ram = true;
        QfnWisdomBench b;
        b.cpu_w8_m_gbs[0] = 62.0; b.cpu_w8_m_gbs[2] = 52.0; b.gpu_ar_host_fast_us = 21.0;
        auto p = derive_qfn_w8_wisdom_plan(hw, k, b, false);
        assert(p.decode_comm_host == true);
        assert(p.ar_p2p_fast == false);
        assert(p.ar_host_fast == true);
        assert(p.pcie_bal == false);
        assert(p.cpu_pcie_aware == false);
        assert(p.cpu_lane_mode == -1);
        assert(p.cpu_spin_us == 3000);
        assert(p.cpu_btouch == true);
        assert(p.ec_pf == false);       // Pitfall #2: W8A16 EC_PF OFF on Gen4!
        assert(p.ec_copies == 48);
        assert(p.kv_cache_dec_blocks == 2048);
        assert(p.pfb_big == 15872);
        assert(p.ckpt_every == 31744);
        assert(p.pf_warm_sync == false);
        assert(p.ngram_pin == true);
        passed++;
    }

    // 2. 4x RTX 3090 P2P ON + EPYC 64C DDR5
    {
        auto hw = make_hw(4, 8, 6, 82, 24576, 64, 512000, "avx2 fma f16c avx512f",
                          true, {18.0, 17.8, 17.9, 18.1}, 240.0, 256);
        QfnWisdomKey k;
        k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = true;
        QfnWisdomBench b;
        b.cpu_w8_m_gbs[0] = 185.0; b.cpu_w8_m_gbs[2] = 160.0;
        b.gpu_ar_p2p_fast_us = 11.5; b.gpu_ar_host_fast_us = 22.0;
        auto p = derive_qfn_w8_wisdom_plan(hw, k, b, false);
        assert(p.decode_comm_host == false);
        assert(p.ar_p2p_fast == true);
        assert(p.ec_copies == 48);
        assert(p.cpu_pct_single >= 65);
        assert(p.cpu_max_single == 0);  // uncapped on strong 64C CPU vs Gen4 PCIe
        passed++;
    }

    // 3. 4x RTX 3090 Asymmetric PCIe (2x Gen4 x16 + 2x Gen3 x8) — anti-double-stack invariant!
    {
        auto hw = make_hw(4, 8, 6, 82, 24576, 28, 384000, "avx2 fma f16c",
                          false, {16.0, 15.8, 6.2, 6.1}, 80.0, 38);
        QfnWisdomKey k;
        k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = false;
        QfnWisdomBench b;
        auto p = derive_qfn_w8_wisdom_plan(hw, k, b, false);
        assert(p.pcie_bal == true);
        assert(p.cpu_pcie_aware == false);  // STRICT: never double-stack!
        passed++;
    }

    // 4. 4x RTX 6000 Pro 96GB NVLink + EPYC (100% VRAM residency!)
    {
        auto hw = make_hw(4, 12, 0, 188, 98304, 64, 512000, "avx2 fma f16c",
                          true, {48.0, 48.0, 48.0, 48.0}, 300.0, 256, false, 4, 7.0, 24.0);
        QfnWisdomKey k;
        k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = true;
        QfnWisdomBench b;
        auto p = derive_qfn_w8_wisdom_plan(hw, k, b, false);
        assert(p.cpu_lane_mode == 0);          // 100% VRAM resident -> CPU lane auto-OFF!
        assert(p.kv_cache_dec_blocks == 8192);
        assert(p.ec_pf == true);               // Gen5 + NVLink >= 40 GB/s!
        assert(p.ar_p2p_fast == true);
        assert(p.pf_warm == false);
        passed++;
    }

    // 5. 2x RTX 5090 32GB PCIe Gen5 x16 P2P ON
    {
        auto hw = make_hw(2, 12, 0, 170, 32768, 24, 256000, "avx2 fma f16c",
                          true, {46.0, 45.0}, 120.0, 96, false, 0, 9.0, 22.0);
        QfnWisdomKey k;
        k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 2; k.p2p_active = true;
        QfnWisdomBench b;
        auto p = derive_qfn_w8_wisdom_plan(hw, k, b, false);
        assert(p.ar_p2p_fast == true);
        assert(p.ec_pf == true);
        assert(p.kv_cache_dec_blocks == 4096);
        assert(p.pfb_big == 10240);
        passed++;
    }

    // 6. 2x RTX 4090 24GB + Ryzen 8C (tp_lane_shared=true -> shared_core_spin_zero!)
    {
        auto hw = make_hw(2, 8, 9, 128, 24576, 8, 192000, "avx2 fma f16c",
                          true, {18.0, 18.0}, 70.0, 64);
        QfnWisdomKey k;
        k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 2; k.p2p_active = true;
        QfnWisdomBench b;
        auto p = derive_qfn_w8_wisdom_plan(hw, k, b, true /*tp_lane_shared*/);
        assert(p.cpu_spin_us == 0);   // Pitfall #11: shared_core_spin_zero!
        assert(p.cpu_btouch == false);
        passed++;
    }

    // 7. Cloud VM with flat L3 (l3_flat_vm=true, no probed L3 -> btouch=false; probed 224 MiB real L3 -> btouch=true)
    {
        auto hw = make_hw(4, 8, 6, 82, 24576, 32, 256000, "avx2 fma f16c",
                          false, {12.0, 12.0, 12.0, 12.0}, 90.0, 0, true /*l3_flat_vm*/);
        QfnWisdomKey k;
        k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = false;
        QfnWisdomBench b;
        auto p = derive_qfn_w8_wisdom_plan(hw, k, b, false);
        assert(p.cpu_btouch == false);

        // Flat-VM with real probed 224 MiB EPYC L3 (e.g. ESXi VM): btouch=true!
        hw.cpu.l3_effective_mib = 224.0;
        b.cpu_w8_m_gbs[0] = 115.0;
        auto p_vm = derive_qfn_w8_wisdom_plan(hw, k, b, false);
        assert(p_vm.cpu_btouch == true);
        assert(p_vm.cpu_auto_vram_pct >= 74.0);
        passed++;
    }

    // 8. Low-RAM Host (64 GiB RAM -> ngram_pin automatically OFF for zero-swap safety!)
    {
        auto hw = make_hw(3, 8, 6, 82, 24576, 16, 65536, "avx2 fma f16c",
                          true, {14.0, 14.0, 14.0}, 65.0, 32);
        QfnWisdomKey k;
        k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 3; k.p2p_active = true; k.ngram_pin = true;
        QfnWisdomBench b;
        auto p = derive_qfn_w8_wisdom_plan(hw, k, b, false);
        assert(p.ngram_pin == false);
        passed++;
    }

    // 9. Slow CPU DDR4 + Fast PCIe -> CPU pct scales down cleanly
    {
        auto hw = make_hw(4, 8, 6, 82, 24576, 16, 256000, "avx2 fma f16c",
                          false, {24.0, 24.0, 24.0, 24.0}, 30.0, 32);
        QfnWisdomKey k;
        k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 4; k.p2p_active = false;
        QfnWisdomBench b;
        b.cpu_w8_m_gbs[0] = 24.0; b.cpu_w8_m_gbs[2] = 20.0;
        auto p = derive_qfn_w8_wisdom_plan(hw, k, b, false);
        assert(p.cpu_pct_single <= 30);
        assert(p.cpu_pct_batch <= 25);
        passed++;
    }

    // 10. 2x RTX 3090 Slow PCIe Link (< 8 GB/s -> big 16384-row prefill batches)
    {
        auto hw = make_hw(2, 8, 6, 82, 24576, 16, 256000, "avx2 fma f16c",
                          false, {4.2, 4.1}, 65.0, 32);
        QfnWisdomKey k;
        k.hw_fp_sha256 = hw.fp_sha256; k.ngpu = 2; k.p2p_active = false;
        QfnWisdomBench b;
        auto p = derive_qfn_w8_wisdom_plan(hw, k, b, false);
        assert(p.pfb_big == 15872);
        assert(p.ckpt_every == 31744);
        assert(p.ec_copies == 24);
        passed++;
    }

    // 10b. 4x RTX 3090 Dual-NBIO P2P ON (idle host << P2P, loaded tied) at 1M vs 4M context!
    {
        auto hw = make_hw(4, 8, 6, 82, 24176, 32, 348000, "avx2 fma f16c",
                          true, {17.5, 10.9, 18.4, 10.9}, 122.5, 32, true /*flat-VM*/);
        hw.cpu.l3_effective_mib = 192.0;
        QfnWisdomKey k1;
        k1.hw_fp_sha256 = hw.fp_sha256; k1.ngpu = 4; k1.p2p_active = true; k1.max_ctx = 1048576; k1.kv_ram = true;
        QfnWisdomBench b;
        b.cpu_w8_m_gbs[0] = 76.1; b.cpu_w8_m_gbs[2] = 46.4;
        b.gpu_ar_host_idle_us = 14.8; b.gpu_ar_p2p_idle_us = 33.0;
        b.gpu_ar_host_fast_us = 35.8; b.gpu_ar_p2p_fast_us = 36.4;
        auto p1 = derive_qfn_w8_wisdom_plan(hw, k1, b, false);
        assert(p1.decode_comm_host == true);
        assert(p1.cpu_threads == 0);
        assert(p1.cpu_pct_single == 75);
        assert(p1.cpu_max_single == 0);
        assert(p1.cpu_min_cold == 1);
        assert(p1.cpu_btouch == true);
        assert(p1.pfb_big == 15872);
        assert(p1.ckpt_every == 31744);
        assert(p1.pf_warm_cap == 512 && p1.pf_warm_sync == false);
        assert(p1.ec_copies == 48);
        assert(p1.df_row_ms < 2.5);
        assert(p1.lk_lmax == 5); // offloaded W8A16: reuse R=6 MTP graph, avoid R=9/15/17 miss bursts & graph stalls

        QfnWisdomKey k4 = k1;
        k4.max_ctx = 4194304;
        auto p4 = derive_qfn_w8_wisdom_plan(hw, k4, b, false);
        assert(p4.pfb_big == 10240);
        assert(p4.ckpt_every == 20480);
        assert(p4.lk_lmax == 5);
        passed++;
    }

    // 10c. 4x H100 80GB (100% VRAM residency -> lk_lmax=16 enabled with 0 cold misses)
    {
        auto hw = make_hw(4, 9, 0, 132, 81920, 64, 512000, "avx2 fma f16c",
                          true, {48.0, 48.0, 48.0, 48.0}, 280.0, 64);
        QfnWisdomKey kh;
        kh.hw_fp_sha256 = hw.fp_sha256; kh.ngpu = 4; kh.p2p_active = true; kh.max_ctx = 1048576; kh.kv_ram = true;
        QfnWisdomBench bh;
        auto ph = derive_qfn_w8_wisdom_plan(hw, kh, bh, false);
        assert(ph.lk_lmax == 16);
        passed++;
    }

    // 11. JSON round-trip + itemized QfnWisdomKey diff check
    {
        QfnModelWisdom w;
        w.created_utc = "2026-12-31T12:00:00Z";
        w.tune_duration_s = 1.75;
        w.key.hw_fp_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        w.key.model_fp = "qfn_w8a16_H2560_L48_E512_G5";
        w.key.engine_build_id = "test-build-1";
        w.key.ngpu = 4;
        w.key.p2p_active = true;
        w.key.max_ctx = 1048576;
        w.key.kv_ram = true;
        w.key.kv_fmt = "int8";
        w.key.ngram_pin = true;
        w.key.ik_int8 = false;
        w.key_sha256 = w.key.sha256();
        w.bench.cpu_w8_m_gbs[0] = 61.5;
        w.bench.cpu_l3_warm_speedup = 1.42;
        w.bench.gpu_ar_host_fast_us = 20.4;
        w.bench.gpu_ar_p2p_fast_us = 11.2;
        w.bench.gpu_idx_bf16_us = 98.5;
        w.bench.gpu_idx_i8_us = 54.1;
        w.bench.pcie_h2d_conc_gbs = {12.4, 12.1, 11.9, 12.0};
        w.plan.ar_p2p_fast = true;
        w.plan.decode_comm_host = false;
        w.plan.kv_cache_dec_blocks = 2048;
        w.plan.cpu_btouch = true;
        w.plan.lk_lmax = 5;
        w.valid = true;

        const std::string js = serialize_qfn_w8_wisdom(w);
        QfnModelWisdom r;
        assert(parse_qfn_w8_wisdom(js, r));
        assert(r.valid);
        assert(r.key_sha256 == w.key_sha256);
        assert(r.key.p2p_active == true);
        assert(r.plan.ar_p2p_fast == true);
        assert(r.plan.kv_cache_dec_blocks == 2048);
        assert(r.plan.lk_lmax == 5);
        assert(std::fabs(r.bench.gpu_idx_i8_us - 54.1) < 1e-3);
        assert(r.bench.pcie_h2d_conc_gbs.size() == 4);

        QfnWisdomKey k2 = w.key;
        k2.p2p_active = false;
        k2.max_ctx = 4194304;
        k2.ik_int8 = true;
        const auto diffs = diff_qfn_wisdom_keys(w.key, k2);
        assert(diffs.size() == 3);
        assert(w.key.sha256() != k2.sha256());
        passed++;
    }

    printf("qfn_w8_wisdom_unit: ALL %d CHECKS PASSED\n", passed);
    return 0;
}
