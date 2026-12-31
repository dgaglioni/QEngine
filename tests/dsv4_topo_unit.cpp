// Synthetic Multi-Rig CPU Topology Unit Test for DSV4 (QEngine Generalization Standard §2)
// Simulates:
//   1. 32C AMD EPYC 7R13 VM (flattened 1-domain L3 -> stride-8 striping)
//   2. 64C bare-metal EPYC (8 CCDs x 8C, SMT on -> 1 thread/physical core, CCD striping, 32-thread 1P cap)
//   3. 192C 2P EPYC server (2 sockets -> 48-thread 2P cap)
//   4. 8C/16T Ryzen 9800X3D (compact_tp -> enq on SMT sibling, tp_lane_shared -> default_spin_us=0)
//   5. 16C/32T Ryzen 9950X3D (2 CCDs -> CCD striping + compact_tp)
//   6. Intel Core Ultra 285K (8P + 16E, HT off -> OS on E-cores, lane on P-cores, tp_lane_shared -> spin=0)
//   7. Intel Core i9-14900K (8P/16T + 16E -> OS on E-cores, enq on P-SMT, lane on 8P)
//   8. Live host topology + probe_l3_mb() sanity check

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <set>
#include <vector>

#include "../src/models/dsv4/cpu_topo.h"

using namespace dsv4;

static void check_no_dup(const std::vector<int>& v, const char* name) {
    std::set<int> s(v.begin(), v.end());
    if (s.size() != v.size()) {
        fprintf(stderr, "FAIL: duplicate CPU in %s\n", name);
        exit(1);
    }
}

int main() {
    // 1. 32C EPYC 7R13 VM (flattened L3 = 0 for all 32 cores, no SMT)
    {
        std::vector<CpuInfo> t;
        for (int c = 0; c < 32; c++) t.push_back({c, 0, c, 0, 0, false, false});
        auto M = build_cpu_core_map_from_topo(t, 0, 1);
        assert(M.n_phys == 32 && M.flattened_l3 && M.ccx_width == 8);
        assert(M.os_cpus.size() == 4 && M.enq_cpus.size() == 1 && M.lane_cpus.size() == 27);
        assert(!M.tp_lane_shared && M.default_spin_us == 8000);
        // Stride-8 striping: first 4 lane CPUs should span buckets 0, 8, 16, 24!
        assert(M.lane_cpus[0] == 0 && M.lane_cpus[1] == 8 && M.lane_cpus[2] == 16 && M.lane_cpus[3] == 24);
        // Same-L3 peer mask: worker 0 (cpu 0) must share bucket with worker 4 (cpu 1), NOT worker 1 (cpu 8)!
        assert((M.l3_peer_mask[0] & (1ULL << 4)) != 0 && (M.l3_peer_mask[0] & (1ULL << 1)) == 0);
        check_no_dup(M.lane_cpus, "epyc32_vm");
        printf("PASS 1: 32C EPYC VM (flattened L3 -> stride-8, os=4 enq=1 lane=27 spin=%d, peer_mask ok)\n", M.default_spin_us);
    }

    // 2. 64C/128T Bare-Metal EPYC (8 CCDs x 8C, SMT on -> 32-thread 1P cap, no SMT siblings in lane)
    {
        std::vector<CpuInfo> t;
        for (int c = 0; c < 64; c++) t.push_back({c, 0, c, (c / 8) * 8, 0, false, false});
        for (int c = 0; c < 64; c++) t.push_back({64 + c, 0, c, (c / 8) * 8, 0, false, true});
        auto M = build_cpu_core_map_from_topo(t, 0, 1);
        assert(M.n_phys == 64 && !M.flattened_l3 && M.n_l3_domains == 8 && M.ccx_width == 8);
        assert(M.lane_cpus.size() == 32 && !M.tp_lane_shared && M.default_spin_us == 8000);
        for (int c : M.lane_cpus) assert(c < 64);  // strictly physical cores
        assert(M.lane_cpus[0] == 0 && M.lane_cpus[1] == 8 && M.lane_cpus[7] == 56);
        // Worker 0 (CCD0) peers with workers 8, 16, 24 (exact 3 same-CCD peers in 32t striped across 8 CCDs)
        assert(__builtin_popcountll(M.l3_peer_mask[0]) == 3 && (M.l3_peer_mask[0] & (1ULL << 8)) != 0 && (M.l3_peer_mask[0] & (1ULL << 1)) == 0);
        trim_lane_cpus(M, 24);
        assert(M.lane_cpus.size() == 24 && __builtin_popcountll(M.l3_peer_mask[0]) == 2);
        printf("PASS 2: 64C/128T 1P EPYC (8 CCDs striped, SMT deduped, 1P cap=32, trim_lane_cpus ok)\n");
    }

    // 3. 192C 2P EPYC Server (2 sockets -> 48-thread 2P cap)
    {
        std::vector<CpuInfo> t;
        for (int s = 0; s < 2; s++)
            for (int c = 0; c < 96; c++)
                t.push_back({s * 96 + c, s, c, s * 96 + (c / 8) * 8, s, false, false});
        auto M = build_cpu_core_map_from_topo(t, 0, 1);
        assert(M.n_sockets == 2 && M.lane_cpus.size() == 48 && !M.tp_lane_shared);
        printf("PASS 3: 192C 2P EPYC (2P cap=48, sockets=%d)\n", M.n_sockets);
    }

    // 4. 8C/16T Ryzen 9800X3D (compact_tp -> enq on SMT sibling, tp_lane_shared -> spin=0!)
    {
        std::vector<CpuInfo> t;
        for (int c = 0; c < 8; c++) t.push_back({c, 0, c, 0, 0, false, false});
        for (int c = 0; c < 8; c++) t.push_back({8 + c, 0, c, 0, 0, false, true});
        auto M = build_cpu_core_map_from_topo(t, 0, 1);
        assert(M.compact_tp && M.os_cpus.size() == 1 && M.enq_cpus.size() == 1 && M.enq_cpus[0] >= 8);
        assert(M.lane_cpus.size() == 7 && M.tp_lane_shared && M.default_spin_us == 0);
        printf("PASS 4: 8C/16T Ryzen 9800X3D (compact_tp, enq=SMT:%d, lane=7, shared->spin=0)\n", M.enq_cpus[0]);
    }

    // 5. Intel Core Ultra 285K (8P + 16E, HT off -> OS on E-cores, 0 P-cores lost, shared->spin=0)
    {
        std::vector<CpuInfo> t;
        for (int c = 0; c < 8; c++) t.push_back({c, 0, c, 0, 0, false, false});
        for (int c = 8; c < 24; c++) t.push_back({c, 0, c, 0, 0, true, false});
        auto M = build_cpu_core_map_from_topo(t, 0, 1);
        assert(M.n_pcores == 8 && M.n_ecores == 16 && M.compact_tp);
        for (int c : M.os_cpus) assert(c >= 8);    // OS strictly on E-cores
        for (int c : M.lane_cpus) assert(c < 8);   // lane strictly on P-cores
        assert(M.lane_cpus.size() == 8 && M.tp_lane_shared && M.default_spin_us == 0);
        printf("PASS 5: Intel 8P+16E HT-off (OS on E-cores, all 8 P-cores in lane, shared->spin=0)\n");
    }

    // 6. Intel i9-14900K (8P/16T + 16E -> OS on E-cores, enq on P-SMT, lane on all 8 P-cores)
    {
        std::vector<CpuInfo> t;
        for (int c = 0; c < 8; c++) {
            t.push_back({2 * c, 0, c, 0, 0, false, false});
            t.push_back({2 * c + 1, 0, c, 0, 0, false, true});
        }
        for (int c = 16; c < 32; c++) t.push_back({c, 0, c, 0, 0, true, false});
        auto M = build_cpu_core_map_from_topo(t, 0, 1);
        assert(M.n_pcores == 8 && M.n_ecores == 16 && M.lane_cpus.size() == 8);
        for (int c : M.os_cpus) assert(c >= 16);
        assert(M.enq_cpus[0] % 2 == 1 && M.enq_cpus[0] < 16);  // P-core SMT sibling
        assert(M.tp_lane_shared && M.default_spin_us == 0);
        printf("PASS 6: Intel 8P/16T+16E (OS on E-cores, enq=P-SMT:%d, lane=8P, shared->spin=0)\n", M.enq_cpus[0]);
    }

    // 7. Live host topology + detect_l3_mb() (sysfs domain sum on bare metal, persistent-barrier probe on KVM/ESXi)
    auto live = build_cpu_core_map();
    const char* l3_src = nullptr;
    int l3_mb = detect_l3_mb(live, &l3_src);
    assert(l3_mb >= 16 && l3_src != nullptr);
    // On >= 24 physical cores (e.g., 32C EPYC 7R13), aggregate physical L3 across CCDs must be >= 64 MiB (not broken 32 MiB!).
    if (live.n_phys >= 24 && !getenv("DSV4_L3_MB")) {
        if (l3_mb < 64) {
            fprintf(stderr, "FAIL: detect_l3_mb=%d MiB [%s] unexpectedly small for %d physical cores\n",
                    l3_mb, l3_src, live.n_phys);
            return 1;
        }
    }
    printf("PASS 7: LIVE HOST n_phys=%d pcores=%d sockets=%d l3_dom=%d flat=%d ccx=%d os=%zu enq=%zu lane=%zu spin=%d detect_l3=%d MiB [%s] (pfcap=%d MiB)\n",
           live.n_phys, live.n_pcores, live.n_sockets, live.n_l3_domains, (int)live.flattened_l3,
           live.ccx_width, live.os_cpus.size(), live.enq_cpus.size(), live.lane_cpus.size(),
           live.default_spin_us, l3_mb, l3_src, (l3_mb * 3) / 4);

    // 8. Live 0-AVX persistent-barrier DRAM BW thread-count sweep
    int best_nt = 0;
    std::string sweep_rep;
    double bw = probe_dram_bw_sweep(live, &best_nt, &sweep_rep);
    assert(bw > 5.0 && best_nt >= 1 && best_nt <= (int)live.lane_cpus.size());
    printf("PASS 8: LIVE DRAM BW SWEEP: %s (bw=%.1f GB/s best_nt=%d)\n", sweep_rep.c_str(), bw, best_nt);

    // 9. P1-2.3 0-AVX RAII DramLoadGuard contention generator
    {
        uint64_t bytes = 0;
        {
            DramLoadGuard dg(live.lane_cpus, true);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            bytes = dg.bytes_read.load(std::memory_order_relaxed);
        }
        assert(bytes >= (64ULL << 20));
        printf("PASS 9: DramLoadGuard streamed %.2f GB in 30 ms and stopped cleanly\n", (double)bytes / 1e9);
    }
    return 0;
}
