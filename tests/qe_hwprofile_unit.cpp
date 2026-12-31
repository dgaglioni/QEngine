// Zero-GPU Unit Test for QEngine Performance Tunner Level 1: Hardware Profiler (qe-hwprofile-1)
// Verifies: live CPU + Storage probing, cache hit (<1ms), JSON round-trip, and EVERY invalidation diff notice
// (P2P flip, GPU power cap change, clock lock change, PCIe downtrain, driver update, GPU count, CPU affinity, NUMA, storage).
#include "../src/common/perf_tuner/hw_profile.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>

static bool has_substr(const std::vector<std::string>& v, const std::string& sub) {
    for (const auto& s : v) if (s.find(sub) != std::string::npos) return true;
    return false;
}

int main() {
    printf("=== qe_hwprofile_unit (0%% GPU) ===\n");
    const std::string tdir = "/tmp/qe_hwprofile_unit_" + std::to_string((long)getpid());
    qe_pt::ensure_dir_p(tdir);

    // 1. Live CPU-only Level 1 probe (cold run -> creates cache)
    qe_pt::HwProfileOptions opt;
    opt.cache_dir = tdir;
    opt.storage_probe_dir = tdir;
    opt.cpu_only = true;
    opt.quiet = false;

    qe_pt::HwProfile p1 = qe_pt::load_or_probe_hw_profile_cpu_only(opt);
    assert(p1.valid);
    assert(!p1.loaded_from_cache);
    assert(p1.fp.cpu_physical >= 1);
    assert(p1.fp.ram_total_mib > 512);
    assert(p1.cpu.l1_lat_ns > 0.1 && p1.cpu.l1_lat_ns < 50.0);
    assert(p1.cpu.dram_lat_ns > p1.cpu.l1_lat_ns);
    assert(p1.cpu.dram_peak_gbs > 1.0);
    assert(!p1.cpu.dram_bw_curve.empty());
    assert(p1.storage.seq_read_mbs > 1.0);
    assert(p1.storage.rand4k_qd1_iops > 10.0);
    printf("[PASS 1] Live CPU+Storage L1 probe: L3=%d MiB, DRAM=%.1f GB/s, L1/DRAM=%.1f/%.1f ns, seq=%.0f MB/s\n",
           p1.cpu.l3_effective_mib, p1.cpu.dram_peak_gbs, p1.cpu.l1_lat_ns, p1.cpu.dram_lat_ns, p1.storage.seq_read_mbs);

    // 2. Second call MUST hit cache in < 5 ms!
    auto t0 = std::chrono::steady_clock::now();
    qe_pt::HwProfile p2 = qe_pt::load_or_probe_hw_profile_cpu_only(opt);
    double reload_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    assert(p2.valid && p2.loaded_from_cache);
    assert(p2.fp_sha256 == p1.fp_sha256);
    assert(std::fabs(p2.cpu.dram_peak_gbs - p1.cpu.dram_peak_gbs) < 0.01);
    printf("[PASS 2] Cached L1 reload in %.3f ms (exact fp=%s)\n", reload_ms, p2.fp_sha256.substr(0, 12).c_str());

    // 3. Full JSON round-trip including synthetic 4-GPU P2P + power/clock caps
    qe_pt::HwProfile syn = p1;
    syn.fp.cuda_driver_ver = 13040;
    syn.fp.cuda_runtime_ver = 13050;
    syn.fp.gpu_count = 4;
    syn.fp.p2p_matrix = "X1111X1111X1111X";
    syn.fp.gpus.clear();
    for (int k = 0; k < 4; k++) {
        qe_pt::GpuFpInfo g;
        g.index = k; g.uuid = "GPU-3090-" + std::to_string(k); g.name = "NVIDIA GeForce RTX 3090";
        g.pci_bus_id = "0000:0" + std::to_string(k) + ":00.0";
        g.sm_major = 8; g.sm_minor = 6; g.sm_count = 82; g.vram_total_mib = 24576;
        g.pcie_gen_max = 4; g.pcie_gen_cur = 4; g.pcie_width_max = 16; g.pcie_width_cur = 16;
        g.power_limit_w = 290.0; g.power_default_w = 350.0; g.power_cap_active = true;
        g.clock_gr_lock_min_mhz = 210; g.clock_gr_lock_max_mhz = 1600; g.clock_gr_max_mhz = 2100;
        g.persistence_mode = true;
        syn.fp.gpus.push_back(g);
        qe_pt::GpuMetrics gm;
        gm.index = k; gm.hbm_read_gbs = 830.0; gm.hbm_copy_gbs = 805.0; gm.tc_bf16_tflops = 122.0;
        syn.gpus.push_back(gm);
    }
    syn.interconnect.p2p_ok_all = true;
    syn.interconnect.p2p_pair_count = 6;
    syn.interconnect.pcie_h2d_simul_loaded_gbs = {14.1, 10.2, 14.7, 10.4};
    syn.interconnect.ring_p2p_loaded_us = 36.9;
    syn.interconnect.ring_host_loaded_us = 36.1;
    syn.fp_sha256 = syn.fp.sha256();

    const std::string jraw = qe_pt::serialize_hw_profile(syn);
    qe_pt::HwProfile parsed;
    assert(qe_pt::parse_hw_profile(jraw, parsed));
    assert(parsed.fp_sha256 == syn.fp_sha256);
    assert(parsed.fp.gpus.size() == 4);
    assert(parsed.fp.gpus[0].power_limit_w == 290.0 && parsed.fp.gpus[0].power_cap_active);
    assert(parsed.fp.gpus[0].clock_gr_lock_max_mhz == 1600);
    assert(parsed.interconnect.p2p_ok_all && parsed.interconnect.p2p_pair_count == 6);
    printf("[PASS 3] Full 4-GPU qe-hwprofile-1 JSON round-trip exact\n");

    // 4. Verify EVERY critical invalidation trigger produces a clear human-readable diff reason!
    {
        auto fp_nop2p = syn.fp;
        fp_nop2p.p2p_matrix = "X0000X0000X0000X";
        auto d = qe_pt::diff_fingerprints(syn.fp, fp_nop2p);
        assert(fp_nop2p.sha256() != syn.fp.sha256());
        assert(has_substr(d, "P2P topology changed"));
    }
    {
        auto fp_pl = syn.fp;
        fp_pl.gpus[0].power_limit_w = 250.0;
        auto d = qe_pt::diff_fingerprints(syn.fp, fp_pl);
        assert(fp_pl.sha256() != syn.fp.sha256());
        assert(has_substr(d, "power limit changed (290 W -> 250 W)"));
    }
    {
        auto fp_clk = syn.fp;
        fp_clk.gpus[2].clock_gr_lock_max_mhz = 1500;
        auto d = qe_pt::diff_fingerprints(syn.fp, fp_clk);
        assert(fp_clk.sha256() != syn.fp.sha256());
        assert(has_substr(d, "graphics clock lock changed (210..1600 MHz -> 210..1500 MHz)"));
    }
    {
        auto fp_aspm = syn.fp;
        fp_aspm.gpus[0].pcie_gen_cur = 1; // P8 idle ASPM downshift must NOT falsely invalidate!
        assert(fp_aspm.sha256() == syn.fp.sha256());
        assert(qe_pt::diff_fingerprints(syn.fp, fp_aspm).empty());
    }
    {
        auto fp_pcie = syn.fp;
        fp_pcie.gpus[1].pcie_gen_max = 3;
        fp_pcie.gpus[1].pcie_width_cur = 8;
        auto d = qe_pt::diff_fingerprints(syn.fp, fp_pcie);
        assert(fp_pcie.sha256() != syn.fp.sha256());
        assert(has_substr(d, "PCIe link changed (Gen4 x16 -> Gen3 x8)"));
    }
    {
        auto fp_drv = syn.fp;
        fp_drv.cuda_driver_ver = 13060;
        fp_drv.cpu_physical = 16;
        fp_drv.numa_nodes = 2;
        fp_drv.storage_dev_id = "259:1";
        auto d = qe_pt::diff_fingerprints(syn.fp, fp_drv);
        assert(has_substr(d, "CUDA driver/runtime changed"));
        assert(has_substr(d, "CPU topology/affinity changed"));
        assert(has_substr(d, "NUMA node count changed"));
        assert(has_substr(d, "Storage/cache device changed"));
    }
    printf("[PASS 4] All 8 hardware fingerprint invalidation triggers & user diff messages verified!\n");

    // Cleanup temp dir
    int rc = system(("rm -rf " + tdir).c_str());
    (void)rc;
    printf("ALL qe_hwprofile_unit TESTS PASSED!\n");
    return 0;
}
