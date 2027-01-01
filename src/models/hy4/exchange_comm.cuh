#pragma once
// N-GPU Tensor Parallel collectives and persistent worker pool for Hy4-flash.
// Supports 1..HY4_MAX_GPUS GPUs, both P2P (direct GPU peer writes) and No-P2P (pinned mapped host RAM).
// All AllReduces sum in deterministic rank order (0 .. ngpu-1) for bit-identical outputs across every card.
#include "engine_plan.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace hy4 {

constexpr int AR_SLOTS = 8;        // ring slots for GPU-side decode collectives (power of 2)
constexpr int AR_HBLK  = 8;        // max blocks for host-RAM bcast / legacy FP32 decode collective
constexpr int AR_HFL_STRIDE = 16;  // 16 uint32 = 64 B cache-line stride per rank per slot (zero false sharing)
constexpr int AR_PBLK  = 16;       // blocks for P2P bulk prefill collective
constexpr int AR_BULK_ROWS = 512;  // P2P prefill collective slice height (keeps P2P VRAM staging small)

// Reusable sense-reversing spin barrier across `n` threads (ranks 0..n-1).
struct TpBarrier {
    int n = 1;
    std::atomic<int> arrived{0};
    std::atomic<uint64_t> gen{0};
    uint64_t sense[HY4_MAX_GPUS] = {};

    void init(int ngpu);
    void wait(int rank);
};

// Sleeping CV barrier across `n` threads for slow phases (e.g. startup disk load -> 0% wasted CPU spin).
struct SleepBarrier {
    int n = 1;
    int arrived = 0;
    uint64_t gen = 0;
    std::mutex mu;
    std::condition_variable cv;

    void init(int ngpu) { n = ngpu; arrived = 0; gen = 0; }
    void wait() {
        if (n <= 1) return;
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t my_gen = gen;
        if (++arrived == n) {
            arrived = 0;
            gen++;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != my_gen; });
        }
    }
};

// Persistent (ngpu - 1) worker thread pool: rank 0 executes on the caller thread, ranks 1..ngpu-1
// run on pinned per-device worker threads with adaptive spin-then-sleep (0% idle CPU).
struct TpPool {
    int ngpu = 1;
    int devs[HY4_MAX_GPUS] = {};
    int spin_us = 5000;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> done_cnt{0};
    std::atomic<int> sleeping_cnt{0};
    std::atomic<bool> quit{false};
    const std::function<void(int)>* cur_fn = nullptr;

    void init(const Hy4Plan& plan);
    void pin_workers(const std::vector<int>& tp_cpus);
    void run(const std::function<void(int)>& fn);
    void destroy();
    ~TpPool() { destroy(); }
};

// Multi-GPU collective communication state for Hy4 TP.
struct Hy4Comm {
    int ngpu = 1;
    bool p2p = false;
    bool p2p_dec = false;     // P2P decode collectives (BF16x8 PUSH/RSAG or LL12 + P2P bcast; HY4_DECODE_COMM=auto|p2p|host)
    bool p2p_dec_rsag = true; // P2P BF16x8 RSAG for n > 2*D on ngpu >= 3 (auto-calibrated or HY4_AR_RSAG=0|1)
    bool ar_fp32 = false;     // HY4_AR_FP32=1: legacy exact-FP32 decode AR instead of 1-block BF16x8
    bool p2p_pf = false;      // P2P prefill collectives (SM or DMA Ring RS+AG + peer allgather/bcast; HY4_COMM=auto|p2p|host)
    bool p2p_pf_sm = false;   // Zero-copy-engine SM-posted-write P2P prefill collectives (overlaps 100% with c.cp H2D!)
    int devs[HY4_MAX_GPUS] = {};
    // Topology-optimal Hamiltonian ring permutation for P2P prefill AllReduce (discovered by L2 Model Wisdom)
    int ring_ord[HY4_MAX_GPUS] = {};
    int ring_pos[HY4_MAX_GPUS] = {};
    int ring_src[HY4_MAX_GPUS] = {};
    int ring_dst[HY4_MAX_GPUS] = {};
    int sum_threads = 1;      // CPU threads used for No-P2P bulk prefill rank-order FP32 sum
    int dec_max_n4 = 0;       // max float4/int4 count for GPU-side decode collectives
    int dec_max_n8 = 0;       // max uint4 (bf16x8) count for 1-block BF16x8 decode collectives
    int ring_shard_n4 = 0;    // max float4 count per shard for P2P DMA Ring RS+AG

    // Decode-size host-RAM collective buffers (also used for No-P2P bcast_i32)
    float4* h_dec_buf = nullptr;                // pinned mapped [AR_SLOTS][ngpu][dec_max_n4]
    float4* d_dec_buf[HY4_MAX_GPUS] = {};       // per-device mapped pointers
    uint32_t* h_dec_flag = nullptr;             // pinned mapped [AR_SLOTS][ngpu][AR_HFL_STRIDE]
    uint32_t* d_dec_flag[HY4_MAX_GPUS] = {};    // per-device mapped pointers

    // P2P-only GPU receive buffers (decode BF16x8 / LL12, decode bcast, prefill DMA Ring RS+AG)
    int p2p_ll_words = 0;
    uint4* d_ll_rbuf[HY4_MAX_GPUS] = {};        // per-GPU [AR_SLOTS][ngpu][p2p_ll_words] (HY4_AR_FP32=1 only)
    uint4* d_p2p_ar_buf[HY4_MAX_GPUS] = {};     // per-GPU [AR_SLOTS][ngpu][dec_max_n8] (1-block BF16x8 PUSH/RSAG)
    uint32_t* d_p2p_ar_flag[HY4_MAX_GPUS] = {}; // per-GPU [AR_SLOTS][2 * ngpu][AR_HFL_STRIDE]
    int4* d_pbcast_rbuf[HY4_MAX_GPUS] = {};     // per-GPU [AR_SLOTS][dec_max_n4]
    uint32_t* d_pbcast_flag[HY4_MAX_GPUS] = {}; // per-GPU [AR_SLOTS][AR_HBLK]
    uint32_t* d_pbcast_done[HY4_MAX_GPUS] = {}; // per-GPU [AR_SLOTS][ngpu][AR_HBLK]
    float4* d_ring_tmp[HY4_MAX_GPUS] = {};      // per-GPU [ring_shard_n4] (1 shard = 12 MB on 4 GPUs @ 4K chunk)
    float4* peer_ring_sum[HY4_MAX_GPUS] = {};   // per-call device pointer exchange for P2P DMA Ring RS+AG
    cudaEvent_t ev_ring_in[HY4_MAX_GPUS] = {};
    cudaEvent_t ev_ring_step[HY4_MAX_GPUS][HY4_MAX_GPUS * 4] = {};
    int* peer_ag_buf[HY4_MAX_GPUS] = {};        // per-call device pointer exchange for P2P allgather/bcast
    cudaEvent_t ev_ag_rdy[HY4_MAX_GPUS] = {};
    cudaEvent_t ev_ag_done[HY4_MAX_GPUS] = {};

    // Prefill bulk No-P2P pinned host buffers: [ngpu][chunk * D] inputs + [chunk * D] output (zero trailing sync)
    size_t bulk_slice_floats = 0;
    float* h_bulk[HY4_MAX_GPUS] = {};
    float* h_bulk_out = nullptr;
    TpBarrier bar;
    SleepBarrier load_bar;
    // Dedicated small CPU thread pool for No-P2P bulk FP32 reduction (avoids spawning threads per layer)
    struct SumPool;
    SumPool* sump = nullptr;

    // Monotonic per-rank collective tags (always equal across ranks since collectives run in lockstep)
    uint32_t tag_seq[HY4_MAX_GPUS] = {};
    uint32_t pbcast_seq[HY4_MAX_GPUS] = {};

    // CUDA Graph-safe collective tag passing (per-rank device tag base + 256-slot pinned host ring)
    static constexpr int GTAG_RING = 256;
    uint32_t* h_gtag[HY4_MAX_GPUS] = {};
    uint32_t* d_gtag[HY4_MAX_GPUS] = {};
    uint32_t gtag_idx[HY4_MAX_GPUS] = {};
    bool gcap[HY4_MAX_GPUS] = {};
    uint32_t gcap_off[HY4_MAX_GPUS] = {};

    void graph_capture_begin(int rank);
    int graph_capture_end(int rank);
    void graph_replay_prepare(int rank, int n_ar, cudaStream_t st);

    // comm_hints (optional, from Perf-Tuner L2): {use_p2p_dec, use_p2p_dec_rsag, use_p2p_pf_sm, use_p2p_pf}
    // ring_order (optional, length ngpu): topology-optimal Hamiltonian cycle permutation for P2P prefill Ring AR.
    void set_ring_order(const std::vector<int>& ord);
    void init(const Hy4Plan& plan, int max_chunk_rows, int cpu_threads,
              const int* comm_hints = nullptr, const std::vector<int>* ring_order = nullptr);
    void destroy();

    // FP32 AllReduce: sum[0..n_elems-1] = sum_{g=0}^{ngpu-1} part_g[0..n_elems-1].
    // Supports part == sum (in-place). n_elems must be a multiple of 4.
    // Must be called concurrently by all ranks 0..ngpu-1 (from inside TpPool::run).
    void allreduce_f32(int rank, const float* part, float* sum, int n_elems, cudaStream_t st);

    // Int32 Broadcast from `root` to all ranks: dst[0..n_elems-1] = src_root[0..n_elems-1].
    // n_elems must be a multiple of 4. Called concurrently by all ranks 0..ngpu-1.
    void bcast_i32(int rank, int root, const int* src, int* dst, int n_elems, cudaStream_t st);

    // Int32 AllGather of disjoint per-rank slices in-place in `buf`:
    // rank r owns buf[off_elems[r] .. off_elems[r] + cnt_elems[r]) and receives all other ranks' slices.
    // Reuses h_bulk[rank] pinned staging (0 extra RAM/VRAM). Called concurrently by all ranks 0..ngpu-1.
    void allgather_i32_slices(int rank, int* buf, const int* off_elems, const int* cnt_elems, cudaStream_t st);
};

// Level 2 Model Wisdom collective micro-benchmark result (0 B persistent VRAM; freed before return)
struct Hy4CommL2Bench {
    double dec_ar_host_us = 0.0;      // R=6 (36 KiB BF16) Host-RAM AR under live >=2x L3 DDR4 streaming load
    double dec_ar_p2p_push_us = 0.0;  // R=6 (36 KiB BF16) P2P BF16x8 PUSH under live DDR4 load
    double dec_ar_p2p_rsag_us = 0.0;  // R=6 (36 KiB BF16) P2P BF16x8 RSAG under live DDR4 load
    double pf_ar_sm_us = 0.0;         // Fastest Hamiltonian Ring SM-posted BF16 prefill AR (4096*D)
    double pf_ar_dma_us = 0.0;        // Fastest Hamiltonian Ring PeerDMA prefill AR (4096*D)
    double pf_ar_host_us = 0.0;       // Equivalent simultaneous R-way Host D2H+H2D prefill AR (4096*D)
    std::vector<int> best_ring_order; // Winning Hamiltonian cycle permutation across devs
};

// Live Level 2 collective benchmark (DDR4-contended decode AR + Hamiltonian Ring prefill AR).
void hy4_bench_collectives_l2(const std::vector<int>& devs, bool p2p_active, int cpu_physical,
                              int l3_effective_mib, Hy4CommL2Bench& out);

}  // namespace hy4
