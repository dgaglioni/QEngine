#include "exchange_comm.cuh"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace hy4 {

// ---------------------------------------------------------------- TpBarrier

void TpBarrier::init(int ngpu) {
    n = ngpu;
    arrived.store(0, std::memory_order_relaxed);
    gen.store(0, std::memory_order_relaxed);
    for (int i = 0; i < HY4_MAX_GPUS; i++) sense[i] = 0;
}

void TpBarrier::wait(int rank) {
    if (n <= 1) return;
    const uint64_t next = ++sense[rank];
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
        arrived.store(0, std::memory_order_relaxed);
        gen.store(next, std::memory_order_release);
    } else {
        int sp = 0;
        while (gen.load(std::memory_order_acquire) < next) {
            if (sp < 4096) {
                _mm_pause();
                sp++;
            } else {
                std::this_thread::yield();
            }
        }
    }
}

// ---------------------------------------------------------------- TpPool

void TpPool::init(const Hy4Plan& plan) {
    destroy();
    ngpu = plan.ngpu;
    for (int i = 0; i < ngpu; i++) devs[i] = plan.r[i].dev;
    if (const char* s = getenv("HY4_TP_SPIN_US"); s && *s) spin_us = std::max(0, atoi(s));
    quit.store(false, std::memory_order_relaxed);
    job_gen.store(0, std::memory_order_relaxed);
    done_cnt.store(0, std::memory_order_relaxed);
    sleeping_cnt.store(0, std::memory_order_relaxed);

    workers.reserve(std::max(0, ngpu - 1));
    for (int r = 1; r < ngpu; r++) {
        workers.emplace_back([this, r] {
            DCK(cudaSetDevice(devs[r]));
            uint64_t seen = 0;
            using clk = std::chrono::steady_clock;
            for (;;) {
                uint64_t g = job_gen.load(std::memory_order_acquire);
                if (g == seen) {
                    const auto t0 = clk::now();
                    while ((g = job_gen.load(std::memory_order_acquire)) == seen &&
                           !quit.load(std::memory_order_acquire)) {
                        for (int k = 0; k < 64; k++) _mm_pause();
                        if (spin_us == 0 ||
                            std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t0).count() >= spin_us) {
                            std::unique_lock<std::mutex> lk(mu);
                            sleeping_cnt.fetch_add(1, std::memory_order_seq_cst);
                            cv_go.wait(lk, [&] {
                                g = job_gen.load(std::memory_order_acquire);
                                return quit.load(std::memory_order_acquire) || g != seen;
                            });
                            sleeping_cnt.fetch_sub(1, std::memory_order_seq_cst);
                            break;
                        }
                    }
                }
                if (quit.load(std::memory_order_acquire)) return;
                seen = g;
                (*cur_fn)(r);
                if (done_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == ngpu - 1) {
                    // Wake caller if it fell back to waiting (rare during hot spin)
                    std::lock_guard<std::mutex> lk(mu);
                    cv_done.notify_one();
                }
            }
        });
    }
}

void TpPool::pin_workers(const std::vector<int>& tp_cpus) {
    if (ngpu <= 1 || tp_cpus.empty()) return;
    if (const char* s = getenv("HY4_CPU_PIN"); s && atoi(s) == 0) return;
    run([&](int r) {
        if (r > 0 && r < (int)tp_cpus.size() && tp_cpus[r] >= 0 && tp_cpus[r] < CPU_SETSIZE) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(tp_cpus[r], &cs);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }
    });
}

void TpPool::run(const std::function<void(int)>& fn) {
    if (ngpu <= 1) {
        DCK(cudaSetDevice(devs[0]));
        fn(0);
        return;
    }
    cur_fn = &fn;
    done_cnt.store(0, std::memory_order_relaxed);
    job_gen.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_cnt.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu);
        cv_go.notify_all();
    }
    DCK(cudaSetDevice(devs[0]));
    fn(0);
    int sp = 0;
    while (done_cnt.load(std::memory_order_acquire) < ngpu - 1) {
        if (sp < 4096) {
            _mm_pause();
            sp++;
        } else {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait_for(lk, std::chrono::microseconds(200),
                             [&] { return done_cnt.load(std::memory_order_acquire) >= ngpu - 1; });
        }
    }
}

void TpPool::destroy() {
    if (workers.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mu);
        quit.store(true, std::memory_order_release);
    }
    cv_go.notify_all();
    for (auto& t : workers)
        if (t.joinable()) t.join();
    workers.clear();
}

// ---------------------------------------------------------------- CPU SumPool (No-P2P bulk prefill)

struct Hy4Comm::SumPool {
    int nthreads = 1;
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::atomic<int> sleeping_cnt{0};
    std::atomic<bool> quit{false};
    float* const* bufs = nullptr;
    float* out = nullptr;
    int ngpu = 1;
    size_t total = 0;

    void init(int nt) {
        nthreads = std::max(1, nt);
        if (nthreads <= 1) return;
        th.reserve(nthreads - 1);
        for (int w = 1; w < nthreads; w++) {
            th.emplace_back([this, w] {
                uint64_t seen = 0;
                using clk = std::chrono::steady_clock;
                for (;;) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == seen) {
                        const auto t0 = clk::now();
                        while ((g = gen.load(std::memory_order_acquire)) == seen &&
                               !quit.load(std::memory_order_acquire)) {
                            for (int k = 0; k < 64; k++) _mm_pause();
                            if (std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t0).count() >= 2000) {
                                std::unique_lock<std::mutex> lk(mu);
                                sleeping_cnt.fetch_add(1, std::memory_order_seq_cst);
                                cv_go.wait(lk, [&] {
                                    g = gen.load(std::memory_order_acquire);
                                    return quit.load(std::memory_order_acquire) || g != seen;
                                });
                                sleeping_cnt.fetch_sub(1, std::memory_order_seq_cst);
                                break;
                            }
                        }
                    }
                    if (quit.load(std::memory_order_acquire)) return;
                    seen = g;
                    run_slice(w);
                    if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == nthreads - 1) {
                        std::lock_guard<std::mutex> dlk(mu);
                        cv_done.notify_one();
                    }
                }
            });
        }
    }

    void run_slice(int w) const {
        const size_t i0 = total * (size_t)w / (size_t)nthreads;
        const size_t i1 = total * (size_t)(w + 1) / (size_t)nthreads;
        float* __restrict__ dst = out;
        const float* __restrict__ s0 = bufs[0];
        if (ngpu == 2) {
            const float* __restrict__ s1 = bufs[1];
            for (size_t i = i0; i < i1; i++) dst[i] = s0[i] + s1[i];
        } else if (ngpu == 3) {
            const float* __restrict__ s1 = bufs[1];
            const float* __restrict__ s2 = bufs[2];
            for (size_t i = i0; i < i1; i++) dst[i] = (s0[i] + s1[i]) + s2[i];
        } else if (ngpu == 4) {
            const float* __restrict__ s1 = bufs[1];
            const float* __restrict__ s2 = bufs[2];
            const float* __restrict__ s3 = bufs[3];
            for (size_t i = i0; i < i1; i++) dst[i] = ((s0[i] + s1[i]) + s2[i]) + s3[i];
        } else {
            for (size_t i = i0; i < i1; i++) {
                float acc = s0[i];
                for (int g = 1; g < ngpu; g++) acc += bufs[g][i];
                dst[i] = acc;
            }
        }
    }

    void sum(float* const* b, float* dst, int ng, size_t n) {
        bufs = b;
        out = dst;
        ngpu = ng;
        total = n;
        if (nthreads <= 1 || n < 65536) {
            const int saved = nthreads;
            nthreads = 1;
            run_slice(0);
            nthreads = saved;
            return;
        }
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_cnt.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv_go.notify_all();
        }
        run_slice(0);
        int sp = 0;
        while (done.load(std::memory_order_acquire) < nthreads - 1) {
            if (sp < 4096) { _mm_pause(); sp++; }
            else {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait_for(lk, std::chrono::microseconds(100),
                                 [&] { return done.load(std::memory_order_acquire) >= nthreads - 1; });
            }
        }
    }

    ~SumPool() {
        if (th.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            quit.store(true, std::memory_order_release);
        }
        cv_go.notify_all();
        for (auto& t : th)
            if (t.joinable()) t.join();
    }
};

// ---------------------------------------------------------------- CUDA Collective Kernels

namespace {

struct P2pLlPtrs {
    uint4* rb[HY4_MAX_GPUS];
};

struct P2pArPtrs {
    uint4* rb[HY4_MAX_GPUS];
    uint32_t* fl[HY4_MAX_GPUS];
};

struct P2pBcastPtrs {
    int4* rb[HY4_MAX_GPUS];
    uint32_t* fl[HY4_MAX_GPUS];
    uint32_t* done[HY4_MAX_GPUS];
};

__device__ __forceinline__ void hy4_st_wt_u4(uint4* p, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};" ::
                 "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void hy4_st_cs_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::
                 "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 hy4_pack_bf16x8(float4 a, float4 b) {
    bf162 x0 = __floats2bfloat162_rn(a.x, a.y), x1 = __floats2bfloat162_rn(a.z, a.w);
    bf162 y0 = __floats2bfloat162_rn(b.x, b.y), y1 = __floats2bfloat162_rn(b.z, b.w);
    return make_uint4(*reinterpret_cast<uint32_t*>(&x0), *reinterpret_cast<uint32_t*>(&x1),
                      *reinterpret_cast<uint32_t*>(&y0), *reinterpret_cast<uint32_t*>(&y1));
}

__device__ __forceinline__ void hy4_add_bf16x8(uint4 w, float4& a, float4& b) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<bf162*>(&w.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<bf162*>(&w.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<bf162*>(&w.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<bf162*>(&w.w));
    a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
    b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
}

__device__ __forceinline__ void hy4_unpack_bf16x8(uint4 w, float4& a, float4& b) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<bf162*>(&w.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<bf162*>(&w.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<bf162*>(&w.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<bf162*>(&w.w));
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

// [hy4-opt] Zero-copy-engine SM-posted-write P2P bulk prefill collective kernels.
// Uses coalesced 16B streaming stores (st.global.cs.v4.u32) to peer BAR memory so c.cp H2D (pfs_copy_layer)
// never head-of-line blocks on GeForce's single DMA copy engine!
__global__ void __launch_bounds__(256) k_hy4_copy_f4(
    float4* __restrict__ dst, const float4* __restrict__ src, int n4) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) dst[i] = src[i];
}

__global__ void __launch_bounds__(256) k_hy4_p2p_push_bf16(
    const float4* __restrict__ src, uint4* __restrict__ peer_dst, int n8) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += stride) {
        const float4 a = src[2 * i];
        const float4 b = src[2 * i + 1];
        hy4_st_cs_u4(peer_dst + i, hy4_pack_bf16x8(a, b));
    }
    __threadfence_system();
}

__global__ void __launch_bounds__(256) k_hy4_add_bf16_to_f4(
    float4* __restrict__ dst, const uint4* __restrict__ src_bf16, int n8) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += stride) {
        float4 d0 = dst[2 * i];
        float4 d1 = dst[2 * i + 1];
        hy4_add_bf16x8(src_bf16[i], d0, d1);
        dst[2 * i] = d0;
        dst[2 * i + 1] = d1;
    }
}

__global__ void __launch_bounds__(256) k_hy4_unpack_bf16_to_f4(
    float4* __restrict__ dst, const uint4* __restrict__ src_bf16, int n8) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += stride) {
        float4 a, b;
        hy4_unpack_bf16x8(src_bf16[i], a, b);
        dst[2 * i] = a;
        dst[2 * i + 1] = b;
    }
}

__global__ void __launch_bounds__(256) k_hy4_p2p_push_f4(
    const float4* __restrict__ src, float4* __restrict__ peer_dst, int n4) {
    const int stride = gridDim.x * blockDim.x;
    const uint4* ps = reinterpret_cast<const uint4*>(src);
    uint4* pd = reinterpret_cast<uint4*>(peer_dst);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) hy4_st_cs_u4(pd + i, ps[i]);
    __threadfence_system();
}

__global__ void __launch_bounds__(256) k_hy4_p2p_push_i4(
    const int4* __restrict__ src, int4* __restrict__ peer_dst, int n4) {
    const int stride = gridDim.x * blockDim.x;
    const uint4* ps = reinterpret_cast<const uint4*>(src);
    uint4* pd = reinterpret_cast<uint4*>(peer_dst);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) hy4_st_cs_u4(pd + i, ps[i]);
    __threadfence_system();
}

// Fast 1-block coalesced BF16x8 P2P decode AllReduce (PUSH: 1 RTT, outer-peer contiguous BAR1 write bursts,
// register-cached own payload for zero re-read and in-place safety, strict 0..ngpu-1 rank summation).
template <int NTH, bool ROUND_SUM>
__global__ void __launch_bounds__(NTH) k_hy4_ar_p2p_bf16_push(
    const float4* __restrict__ part, float4* __restrict__ sum, int n8,
    const __grid_constant__ P2pArPtrs p, int rank, int ngpu, int max_n8, int slot, uint32_t tag,
    const uint32_t* __restrict__ d_tag_base = nullptr, uint32_t tag_off = 0) {
    if (d_tag_base) {
        tag = *d_tag_base + tag_off;
        slot = (int)((tag - 1u) & (AR_SLOTS - 1));
    }
    uint4 my_cache[4];
    int k = 0;
    for (int i = threadIdx.x; i < n8; i += NTH) {
        const uint4 pk = hy4_pack_bf16x8(part[2 * i], part[2 * i + 1]);
        if (k < 4) my_cache[k] = pk;
        k++;
    }
    for (int s = 1; s < ngpu; s++) {
        const int g = (rank + s) % ngpu;
        uint4* const dst = p.rb[g] + ((size_t)slot * ngpu + rank) * max_n8;
        k = 0;
        for (int i = threadIdx.x; i < n8; i += NTH) {
            const uint4 pk = (k < 4) ? my_cache[k] : hy4_pack_bf16x8(part[2 * i], part[2 * i + 1]);
            k++;
            hy4_st_cs_u4(dst + i, pk);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
    __syncthreads();
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        uint32_t* peer_fl = p.fl[threadIdx.x] + ((size_t)slot * 2 * ngpu + rank) * AR_HFL_STRIDE;
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(peer_fl), "r"(tag) : "memory");
    }
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        const uint32_t* my_fl = p.fl[rank] + ((size_t)slot * 2 * ngpu + threadIdx.x) * AR_HFL_STRIDE;
        uint32_t got = 0;
        const unsigned long long t0 = clock64();
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(my_fl) : "memory");
            if (got == tag) break;
            __nanosleep(20);
            if (clock64() - t0 > 30000000000ULL) {
                printf("hy4-ar p2p-bf16-push timeout: rank %d peer %d slot %d tag %u got %u\n",
                       rank, (int)threadIdx.x, slot, tag, got);
                __trap();
            }
        }
    }
    __syncthreads();

    const uint4* base = p.rb[rank] + (size_t)slot * ngpu * max_n8;
    k = 0;
    for (int i = threadIdx.x; i < n8; i += NTH) {
        const uint4 own = (k < 4) ? my_cache[k] : hy4_pack_bf16x8(part[2 * i], part[2 * i + 1]);
        k++;
        float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f), acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int g = 0; g < ngpu; g++) {
            const uint4 u = (g == rank) ? own : base[(size_t)g * max_n8 + i];
            hy4_add_bf16x8(u, acc0, acc1);
        }
        if constexpr (ROUND_SUM) {
            const uint4 red = hy4_pack_bf16x8(acc0, acc1);
            float4 o0 = make_float4(0.f, 0.f, 0.f, 0.f), o1 = make_float4(0.f, 0.f, 0.f, 0.f);
            hy4_add_bf16x8(red, o0, o1);
            sum[2 * i] = o0;
            sum[2 * i + 1] = o1;
        } else {
            sum[2 * i] = acc0;
            sum[2 * i + 1] = acc1;
        }
    }
}

// Fast 1-block coalesced BF16x8 P2P decode AllReduce (RSAG: Reduce-Scatter + All-Gather, cuts peer BAR1 bytes 2x).
// Bit-identical to k_hy4_ar_p2p_bf16_push<NTH, true> so R=1..2 (PUSH) and R=3..8 (RSAG) match bit-for-bit.
template <int NTH>
__global__ void __launch_bounds__(NTH) k_hy4_ar_p2p_bf16_rsag(
    const float4* __restrict__ part, float4* __restrict__ sum, int n8,
    const __grid_constant__ P2pArPtrs p, int rank, int ngpu, int max_n8, int slot, uint32_t tag,
    const uint32_t* __restrict__ d_tag_base = nullptr, uint32_t tag_off = 0) {
    if (d_tag_base) {
        tag = *d_tag_base + tag_off;
        slot = (int)((tag - 1u) & (AR_SLOTS - 1));
    }
    const int chunk = (n8 + ngpu - 1) / ngpu;
    // Phase 1 (Reduce-Scatter): push each peer's owned slice
    for (int s = 1; s < ngpu; s++) {
        const int g = (rank + s) % ngpu;
        const int c0 = g * chunk, c1 = min(c0 + chunk, n8);
        uint4* const dst = p.rb[g] + ((size_t)slot * ngpu + rank) * max_n8;
        for (int i = c0 + threadIdx.x; i < c1; i += NTH) {
            hy4_st_cs_u4(dst + i, hy4_pack_bf16x8(part[2 * i], part[2 * i + 1]));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
    __syncthreads();
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        uint32_t* peer_fl = p.fl[threadIdx.x] + ((size_t)slot * 2 * ngpu + rank) * AR_HFL_STRIDE;
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(peer_fl), "r"(tag) : "memory");
    }
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        const uint32_t* my_fl = p.fl[rank] + ((size_t)slot * 2 * ngpu + threadIdx.x) * AR_HFL_STRIDE;
        uint32_t got = 0;
        const unsigned long long t0 = clock64();
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(my_fl) : "memory");
            if (got == tag) break;
            __nanosleep(20);
            if (clock64() - t0 > 30000000000ULL) {
                printf("hy4-ar p2p-bf16-rsag rs timeout: rank %d peer %d slot %d tag %u got %u\n",
                       rank, (int)threadIdx.x, slot, tag, got);
                __trap();
            }
        }
    }
    __syncthreads();

    // Phase 2: reduce owned slice in strict 0..ngpu-1 order, store BF16-rounded sum locally & push to peers
    const int my0 = rank * chunk, my1 = min(my0 + chunk, n8);
    const uint4* base = p.rb[rank] + (size_t)slot * ngpu * max_n8;
    for (int i = my0 + threadIdx.x; i < my1; i += NTH) {
        const uint4 own = hy4_pack_bf16x8(part[2 * i], part[2 * i + 1]);
        float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f), acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int g = 0; g < ngpu; g++) {
            const uint4 u = (g == rank) ? own : base[(size_t)g * max_n8 + i];
            hy4_add_bf16x8(u, acc0, acc1);
        }
        const uint4 red = hy4_pack_bf16x8(acc0, acc1);
        float4 o0 = make_float4(0.f, 0.f, 0.f, 0.f), o1 = make_float4(0.f, 0.f, 0.f, 0.f);
        hy4_add_bf16x8(red, o0, o1);
        sum[2 * i] = o0;
        sum[2 * i + 1] = o1;
        for (int s = 1; s < ngpu; s++) {
            const int g = (rank + s) % ngpu;
            hy4_st_cs_u4(p.rb[g] + ((size_t)slot * ngpu + rank) * max_n8 + i, red);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
    __syncthreads();
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        uint32_t* peer_fl = p.fl[threadIdx.x] + ((size_t)slot * 2 * ngpu + ngpu + rank) * AR_HFL_STRIDE;
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(peer_fl), "r"(tag) : "memory");
    }
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        const uint32_t* my_fl = p.fl[rank] + ((size_t)slot * 2 * ngpu + ngpu + threadIdx.x) * AR_HFL_STRIDE;
        uint32_t got = 0;
        const unsigned long long t0 = clock64();
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(my_fl) : "memory");
            if (got == tag) break;
            __nanosleep(20);
            if (clock64() - t0 > 30000000000ULL) {
                printf("hy4-ar p2p-bf16-rsag ag timeout: rank %d peer %d slot %d tag %u got %u\n",
                       rank, (int)threadIdx.x, slot, tag, got);
                __trap();
            }
        }
    }
    __syncthreads();

    // Phase 3 (All-Gather): unpack peers' reduced slices from local HBM into sum
    for (int g = 0; g < ngpu; g++) {
        if (g == rank) continue;
        const int c0 = g * chunk, c1 = min(c0 + chunk, n8);
        const uint4* src = base + (size_t)g * max_n8;
        for (int i = c0 + threadIdx.x; i < c1; i += NTH) {
            float4 o0 = make_float4(0.f, 0.f, 0.f, 0.f), o1 = make_float4(0.f, 0.f, 0.f, 0.f);
            hy4_add_bf16x8(src[i], o0, o1);
            sum[2 * i] = o0;
            sum[2 * i + 1] = o1;
        }
    }
}

// Fast 1-block write-through BF16x8 host-RAM decode AllReduce (0 L2 pollution, 4-word reg cache covers full MAXR*D,
// cache-line-padded flags, 20 ns nanosleep poll, concurrent __ldcv peer reads, deterministic 0..ngpu-1 sum).
template <int NTH>
__global__ void __launch_bounds__(NTH) k_hy4_ar_host_bf16x8_1b(
    const float4* __restrict__ part, float4* __restrict__ sum, int n8,
    uint4* __restrict__ hbuf, uint32_t* __restrict__ hflag,
    int rank, int ngpu, int max_n8, int slot, uint32_t tag,
    const uint32_t* __restrict__ d_tag_base = nullptr, uint32_t tag_off = 0) {
    if (d_tag_base) {
        tag = *d_tag_base + tag_off;
        slot = (int)((tag - 1u) & (AR_SLOTS - 1));
    }
    uint4* const my_dst = hbuf + ((size_t)slot * ngpu + rank) * max_n8;
    uint4 my_cache[4];
    int k = 0;
    for (int i = threadIdx.x; i < n8; i += NTH) {
        const uint4 pk = hy4_pack_bf16x8(part[2 * i], part[2 * i + 1]);
        if (k < 4) my_cache[k] = pk;
        k++;
        hy4_st_wt_u4(my_dst + i, pk);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t* my_fl = hflag + ((size_t)slot * ngpu + rank) * AR_HFL_STRIDE;
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(my_fl), "r"(tag) : "memory");
    }
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        const uint32_t* peer_fl = hflag + ((size_t)slot * ngpu + threadIdx.x) * AR_HFL_STRIDE;
        uint32_t got = 0;
        const unsigned long long t0 = clock64();
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(peer_fl) : "memory");
            if (got == tag) break;
            __nanosleep(20);
            if (clock64() - t0 > 30000000000ULL) {
                printf("hy4-ar host-bf16x8 timeout: rank %d peer %d slot %d tag %u got %u\n",
                       rank, (int)threadIdx.x, slot, tag, got);
                __trap();
            }
        }
    }
    __syncthreads();

    const uint4* base = hbuf + (size_t)slot * ngpu * max_n8;
    k = 0;
    for (int i = threadIdx.x; i < n8; i += NTH) {
        const uint4 own = (k < 4) ? my_cache[k] : hy4_pack_bf16x8(part[2 * i], part[2 * i + 1]);
        k++;
        float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f), acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (ngpu == 4) {
            uint4 pv[4];
#pragma unroll
            for (int g = 0; g < 4; g++)
                if (g != rank) pv[g] = __ldcv(base + (size_t)g * max_n8 + i);
#pragma unroll
            for (int g = 0; g < 4; g++) hy4_add_bf16x8((g == rank) ? own : pv[g], acc0, acc1);
        } else if (ngpu == 3) {
            const int p0 = (rank == 0) ? 1 : 0;
            const int p1 = (rank == 2) ? 1 : 2;
            const uint4 u0 = __ldcv(base + (size_t)p0 * max_n8 + i);
            const uint4 u1 = __ldcv(base + (size_t)p1 * max_n8 + i);
            hy4_add_bf16x8(rank == 0 ? own : u0, acc0, acc1);
            hy4_add_bf16x8(rank == 1 ? own : (rank == 0 ? u0 : u1), acc0, acc1);
            hy4_add_bf16x8(rank == 2 ? own : u1, acc0, acc1);
        } else {
            for (int g0 = 0; g0 < ngpu; g0 += 4) {
                uint4 pv[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int g = g0 + j;
                    if (g < ngpu && g != rank) pv[j] = __ldcv(base + (size_t)g * max_n8 + i);
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int g = g0 + j;
                    if (g >= ngpu) break;
                    hy4_add_bf16x8((g == rank) ? own : pv[j], acc0, acc1);
                }
            }
        }
        sum[2 * i] = acc0;
        sum[2 * i + 1] = acc1;
    }
}

// Vectorized FP32 accumulate for P2P DMA Ring Reduce-Scatter (dst[i] += src[i]).
__global__ void __launch_bounds__(256) k_hy4_add_f4(float4* __restrict__ dst, const float4* __restrict__ src, int n4) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const float4 a = dst[i];
        const float4 b = src[i];
        dst[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

// Startup P2P SM-store integrity check kernel: writes deterministic uint4 pattern into peer VRAM.
__global__ void __launch_bounds__(256) k_hy4_p2p_check_store(uint4* dst, uint32_t seed, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t x = seed ^ ((uint32_t)i * 2654435761u);
    const uint4 v = make_uint4(x, x ^ 0xA5A55A5Au, x + 0x12345678u, ~x);
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::
                 "l"(dst + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// P2P decode AllReduce (LL12): 16-byte uint4 stores carry 3 fp32 values + 32-bit tag.
// Skips self-write/self-poll (keeps own partial in registers), deterministic 0..ngpu-1 summation; supports part == sum.
__global__ void __launch_bounds__(256) k_hy4_ar_ll12_p2p(
    const float* __restrict__ part, float* __restrict__ sum, int n,
    const __grid_constant__ P2pLlPtrs p, int rank, int ngpu, int ws, int slot, uint32_t tag,
    const uint32_t* __restrict__ d_tag_base = nullptr, uint32_t tag_off = 0) {
    if (d_tag_base) {
        tag = *d_tag_base + tag_off;
        slot = (int)((tag - 1u) & (AR_SLOTS - 1));
    }
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    const int i0 = w * 3;
    if (i0 >= n) return;
    float v0 = part[i0];
    float v1 = (i0 + 1 < n) ? part[i0 + 1] : 0.f;
    float v2 = (i0 + 2 < n) ? part[i0 + 2] : 0.f;
    for (int g = 0; g < ngpu; g++) {
        if (g == rank) continue;
        uint4* dst = p.rb[g] + ((size_t)slot * ngpu + rank) * ws + w;
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::
                     "l"(dst), "r"(__float_as_uint(v0)), "r"(__float_as_uint(v1)),
                     "r"(__float_as_uint(v2)), "r"(tag) : "memory");
    }
    const uint4* rb = p.rb[rank] + (size_t)slot * ngpu * ws + w;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    for (int g = 0; g < ngpu; g++) {
        if (g == rank) {
            s0 += v0;
            s1 += v1;
            s2 += v2;
            continue;
        }
        uint4 x;
        const unsigned long long t0 = clock64();
        do {
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                         : "l"(rb + (size_t)g * ws) : "memory");
            if (x.w == tag) break;
            __nanosleep(32);
            if (clock64() - t0 > 30000000000ULL) {
                printf("hy4-ar ll12 timeout: rank %d peer %d slot %d w %d tag %u got %u\n",
                       rank, g, slot, w, tag, x.w);
                __trap();
            }
        } while (true);
        s0 += __uint_as_float(x.x);
        s1 += __uint_as_float(x.y);
        s2 += __uint_as_float(x.z);
    }
    sum[i0] = s0;
    if (i0 + 1 < n) sum[i0 + 1] = s1;
    if (i0 + 2 < n) sum[i0 + 2] = s2;
}

// Direct GPU-to-GPU small int32 broadcast (<= MAXR * ITOPK) for DSA indexer on P2P rigs (0 host RAM, 0 CPU sync).
// Supports rotating `root` across layers via all-rank slot-done ack before reusing `slot` after AR_SLOTS calls.
__global__ void __launch_bounds__(256) k_hy4_bcast_i32_p2p(
    const int4* __restrict__ src, int4* __restrict__ dst, int n4,
    const __grid_constant__ P2pBcastPtrs p, int rank, int root, int ngpu, int max_n4, int slot,
    uint32_t tag, uint32_t prev_tag) {
    const int b = blockIdx.x, nblk = gridDim.x;
    const int per = (n4 + nblk - 1) / nblk;
    const int i0 = b * per;
    const int i1 = min(n4, i0 + per);
    if (rank == root) {
        if (prev_tag != 0u) {
            if (threadIdx.x < ngpu && threadIdx.x != rank) {
                const uint32_t* dn = p.done[rank] + ((size_t)slot * ngpu + threadIdx.x) * AR_HBLK + b;
                uint32_t got = 0;
                const unsigned long long t0 = clock64();
                for (;;) {
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(dn) : "memory");
                    if (got == prev_tag) break;
                    __nanosleep(32);
                    if (clock64() - t0 > 30000000000ULL) {
                        printf("hy4-bcast p2p ack timeout: root %d peer %d slot %d blk %d want %u got %u\n",
                               rank, threadIdx.x, slot, b, prev_tag, got);
                        __trap();
                    }
                }
            }
            __syncthreads();
        }
        for (int g = 0; g < ngpu; g++) {
            if (g == rank) continue;
            int4* peer_dst = p.rb[g] + (size_t)slot * max_n4;
            for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) peer_dst[i] = src[i];
        }
        if (dst != src) {
            for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) dst[i] = src[i];
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x < ngpu && threadIdx.x != rank) {
            uint32_t* fl = p.fl[threadIdx.x] + (size_t)slot * AR_HBLK + b;
            asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(fl), "r"(tag) : "memory");
        }
    } else {
        if (threadIdx.x == 0) {
            const uint32_t* fl = p.fl[rank] + (size_t)slot * AR_HBLK + b;
            uint32_t got = 0;
            const unsigned long long t0 = clock64();
            for (;;) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(fl) : "memory");
                if (got == tag) break;
                __nanosleep(32);
                if (clock64() - t0 > 30000000000ULL) {
                    printf("hy4-bcast p2p timeout: rank %d root %d slot %d blk %d tag %u got %u\n",
                           rank, root, slot, b, tag, got);
                    __trap();
                }
            }
        }
        __syncthreads();
        const int4* my_rb = p.rb[rank] + (size_t)slot * max_n4;
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const uint4* p4 = reinterpret_cast<const uint4*>(my_rb + i);
            uint4 u;
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p4) : "memory");
            dst[i] = make_int4((int)u.x, (int)u.y, (int)u.z, (int)u.w);
        }
    }
    __syncthreads();
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        uint32_t* dn = p.done[threadIdx.x] + ((size_t)slot * ngpu + rank) * AR_HBLK + b;
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(dn), "r"(tag) : "memory");
    }
}

// No-P2P GPU-side decode AllReduce over pinned mapped host RAM (ZERO host sync).
// Coalesced float4 writes + per-block release/acquire flags + __nanosleep(64) backoff
// avoids PCIe spin storms on virtualized / non-P2P root complexes. Supports part == sum.
__global__ void __launch_bounds__(256) k_hy4_ar_host_dec(
    const float4* __restrict__ part, float4* __restrict__ sum, int n4,
    float4* __restrict__ hbuf, uint32_t* __restrict__ hflag,
    int rank, int ngpu, int max_n4, int slot, uint32_t tag,
    const uint32_t* __restrict__ d_tag_base = nullptr, uint32_t tag_off = 0) {
    if (d_tag_base) {
        tag = *d_tag_base + tag_off;
        slot = (int)((tag - 1u) & (AR_SLOTS - 1));
    }
    const int b = blockIdx.x, nblk = gridDim.x;
    const int per = (n4 + nblk - 1) / nblk;
    const int i0 = b * per;
    const int i1 = min(n4, i0 + per);
    // Phase 1: write own slice coalesced directly to pinned mapped host RAM via volatile PCIe stores
    uint4* my_dst = reinterpret_cast<uint4*>(hbuf + ((size_t)slot * ngpu + rank) * max_n4);
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float4 v = part[i];
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::
                     "l"(my_dst + i), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)),
                     "r"(__float_as_uint(v.z)), "r"(__float_as_uint(v.w)) : "memory");
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* my_fl = hflag + ((size_t)slot * ngpu + rank) * AR_HFL_STRIDE + b;
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(my_fl), "r"(tag) : "memory");
    }
    // Phase 2: only ngpu-1 threads poll peer flags with 64ns backoff
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        const uint32_t* peer_fl = hflag + ((size_t)slot * ngpu + threadIdx.x) * AR_HFL_STRIDE + b;
        uint32_t got = 0;
        const unsigned long long t0 = clock64();
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(peer_fl) : "memory");
            if (got == tag) break;
            __nanosleep(64);
            if (clock64() - t0 > 30000000000ULL) {
                printf("hy4-ar host dec timeout: rank %d peer %d slot %d blk %d tag %u got %u\n",
                       rank, threadIdx.x, slot, b, tag, got);
                __trap();
            }
        }
    }
    __syncthreads();
    // Phase 3: issue all peer volatile PCIe reads concurrently before summing in exact 0..ngpu-1 rank order
    const uint4* base = reinterpret_cast<const uint4*>(hbuf + (size_t)slot * ngpu * max_n4);
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float4 own = part[i];
        if (ngpu == 3) {
            const int p0 = (rank == 0) ? 1 : 0;
            const int p1 = (rank == 2) ? 1 : 2;
            uint4 u0, u1;
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(u0.x), "=r"(u0.y), "=r"(u0.z), "=r"(u0.w)
                         : "l"(base + (size_t)p0 * max_n4 + i) : "memory");
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(u1.x), "=r"(u1.y), "=r"(u1.z), "=r"(u1.w)
                         : "l"(base + (size_t)p1 * max_n4 + i) : "memory");
            const float4 f0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y),
                                          __uint_as_float(u0.z), __uint_as_float(u0.w));
            const float4 f1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y),
                                          __uint_as_float(u1.z), __uint_as_float(u1.w));
            const float4 r0 = (rank == 0) ? own : f0;
            const float4 r1 = (rank == 1) ? own : ((rank == 0) ? f0 : f1);
            const float4 r2 = (rank == 2) ? own : f1;
            sum[i] = make_float4((r0.x + r1.x) + r2.x, (r0.y + r1.y) + r2.y,
                                 (r0.z + r1.z) + r2.z, (r0.w + r1.w) + r2.w);
        } else if (ngpu == 4) {
            uint4 pv[4];
            for (int g = 0; g < 4; g++) {
                if (g != rank) {
                    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(pv[g].x), "=r"(pv[g].y), "=r"(pv[g].z), "=r"(pv[g].w)
                                 : "l"(base + (size_t)g * max_n4 + i) : "memory");
                }
            }
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int g = 0; g < 4; g++) {
                const float4 v = (g == rank) ? own
                                             : make_float4(__uint_as_float(pv[g].x), __uint_as_float(pv[g].y),
                                                           __uint_as_float(pv[g].z), __uint_as_float(pv[g].w));
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            sum[i] = acc;
        } else {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int g = 0; g < ngpu; g++) {
                float4 v;
                if (g == rank) {
                    v = own;
                } else {
                    uint4 u;
                    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
                                 : "l"(base + (size_t)g * max_n4 + i) : "memory");
                    v = make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                                    __uint_as_float(u.z), __uint_as_float(u.w));
                }
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            sum[i] = acc;
        }
    }
}

// GPU-side small int32 broadcast (<= MAXR * ITOPK) via pinned mapped host RAM (ZERO host sync).
// Root writes coalesced int4 payload -> fence -> flag; peers acquire flag -> volatile read -> dst.
// Also includes a light exit barrier via own flag so root never wraps AR_SLOTS ahead of slow peers.
__global__ void __launch_bounds__(256) k_hy4_bcast_i32_host(
    const int4* __restrict__ src, int4* __restrict__ dst, int n4,
    int4* __restrict__ hbuf, uint32_t* __restrict__ hflag,
    int rank, int root, int ngpu, int max_n4, int slot, uint32_t tag) {
    const int b = blockIdx.x, nblk = gridDim.x;
    const int per = (n4 + nblk - 1) / nblk;
    const int i0 = b * per;
    const int i1 = min(n4, i0 + per);
    int4* root_buf = hbuf + ((size_t)slot * ngpu + root) * max_n4;
    if (rank == root) {
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const int4 v = src[i];
            root_buf[i] = v;
            if (dst != src) dst[i] = v;
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t* fl = hflag + ((size_t)slot * ngpu + root) * AR_HFL_STRIDE + b;
            asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(fl), "r"(tag) : "memory");
        }
        // Wait for peers to finish reading? No need: the very next AllReduce (attention o_proj)
        // synchronizes all ranks before AR_SLOTS (8) collectives can wrap around!
    } else {
        if (threadIdx.x == 0) {
            const uint32_t* fl = hflag + ((size_t)slot * ngpu + root) * AR_HFL_STRIDE + b;
            uint32_t got = 0;
            const unsigned long long t0 = clock64();
            for (;;) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(fl) : "memory");
                if (got == tag) break;
                __nanosleep(64);
                if (clock64() - t0 > 30000000000ULL) {
                    printf("hy4-bcast timeout: rank %d root %d slot %d blk %d tag %u got %u\n",
                           rank, root, slot, b, tag, got);
                    __trap();
                }
            }
        }
        __syncthreads();
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const uint4* p4 = reinterpret_cast<const uint4*>(root_buf + i);
            uint4 u;
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p4) : "memory");
            dst[i] = make_int4((int)u.x, (int)u.y, (int)u.z, (int)u.w);
        }
    }
}

}  // namespace

// ---------------------------------------------------------------- Hy4Comm

void Hy4Comm::set_ring_order(const std::vector<int>& ord) {
    bool valid = ((int)ord.size() == ngpu && ngpu >= 1 && ngpu <= HY4_MAX_GPUS);
    if (valid) {
        bool seen[HY4_MAX_GPUS] = {};
        for (int i = 0; i < ngpu; i++) {
            if (ord[i] < 0 || ord[i] >= ngpu || seen[ord[i]]) { valid = false; break; }
            seen[ord[i]] = true;
        }
    }
    for (int i = 0; i < ngpu; i++) ring_ord[i] = valid ? ord[i] : i;
    for (int i = 0; i < ngpu; i++) {
        const int r = ring_ord[i];
        ring_pos[r] = i;
        ring_src[r] = ring_ord[(i + ngpu - 1) % ngpu];
        ring_dst[r] = ring_ord[(i + 1) % ngpu];
    }
}

void Hy4Comm::init(const Hy4Plan& plan, int max_chunk_rows, int cpu_threads,
                   const int* comm_hints, const std::vector<int>* ring_order) {
    destroy();
    ngpu = plan.ngpu;
    p2p = plan.p2p;
    for (int i = 0; i < ngpu; i++) {
        devs[i] = plan.r[i].dev;
        tag_seq[i] = 0;
        pbcast_seq[i] = 0;
        gtag_idx[i] = 0;
        gcap[i] = false;
        gcap_off[i] = 0;
    }
    set_ring_order(ring_order ? *ring_order : std::vector<int>{});
    bar.init(ngpu);
    load_bar.init(ngpu);
    if (ngpu <= 1) return;

    auto parse_comm_mode = [](const char* env_name, bool p2p_avail, bool& is_auto) -> bool {
        const char* s = getenv(env_name);
        if (!s || !*s || strcmp(s, "auto") == 0) { is_auto = true; return p2p_avail; }
        is_auto = false;
        if (strcmp(s, "host") == 0 || strcmp(s, "0") == 0) return false;
        if (strcmp(s, "p2p") == 0 || strcmp(s, "1") == 0) return p2p_avail;
        is_auto = true;
        return p2p_avail;
    };
    bool dec_auto = false, pf_auto = false;
    p2p_dec = parse_comm_mode("HY4_DECODE_COMM", p2p, dec_auto);
    p2p_pf = parse_comm_mode("HY4_COMM", p2p, pf_auto);
    ar_fp32 = getenv("HY4_AR_FP32") && atoi(getenv("HY4_AR_FP32")) != 0;
    bool pf_sm_auto = true;
    p2p_pf_sm = p2p_pf;
    if (const char* s = getenv("HY4_PF_AR_SM"); s && *s && strcmp(s, "auto") != 0) {
        pf_sm_auto = false;
        p2p_pf_sm = p2p_pf && (atoi(s) != 0);
    }
    bool rsag_forced = false;
    if (const char* s = getenv("HY4_AR_RSAG"); s && *s) {
        p2p_dec_rsag = atoi(s) != 0;
        rsag_forced = true;
    } else {
        p2p_dec_rsag = (ngpu >= 3);
    }
    // Apply Perf-Tuner L1+L2 loaded-DDR4 collective hints when explicit env overrides are absent.
    const bool use_pt_hints = (comm_hints != nullptr) && !(getenv("HY4_COMM_AUTOTUNE") && atoi(getenv("HY4_COMM_AUTOTUNE")) != 0);
    if (use_pt_hints && p2p) {
        if (dec_auto) {
            p2p_dec = (comm_hints[0] != 0);
            dec_auto = false;
        }
        if (!rsag_forced) {
            p2p_dec_rsag = (ngpu >= 3) && (comm_hints[1] != 0);
            rsag_forced = true;
        }
        if (pf_auto && pf_sm_auto) {
            p2p_pf = (comm_hints[3] != 0);
            p2p_pf_sm = p2p_pf && (comm_hints[2] != 0);
            pf_auto = false;
            pf_sm_auto = false;
        }
    }

    // Decode-size collective capacity: covers MAXR * D floats (24,576) and MAXR * ITOPK int32s (16,384)
    const int max_dec_elems = std::max(MAXR * D, MAXR * ITOPK);
    dec_max_n4 = (max_dec_elems + 3) / 4;
    dec_max_n8 = (MAXR * D + 7) / 8;
    p2p_ll_words = (MAXR * D + 2) / 3;
    // P2P DMA Ring RS+AG shard capacity: 1 shard of up to 4096 rows (12 MB/GPU for TP=4 vs 48 MB for old SM-bulk)
    const int ring_rows = std::min(4096, std::max(AR_BULK_ROWS, max_chunk_rows));
    ring_shard_n4 = (((ring_rows * D) >> 2) + ngpu - 1) / ngpu;

    // Pinned mapped host RAM for No-P2P decode AllReduce + small int32 broadcasts (tiny: ~2-3 MB)
    const size_t hbuf_bytes = (size_t)AR_SLOTS * ngpu * dec_max_n4 * sizeof(float4);
    const size_t hflg_bytes = (size_t)AR_SLOTS * ngpu * AR_HFL_STRIDE * sizeof(uint32_t);
    DCK(cudaHostAlloc((void**)&h_dec_buf, hbuf_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    DCK(cudaHostAlloc((void**)&h_dec_flag, hflg_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    memset(h_dec_buf, 0, hbuf_bytes);
    memset(h_dec_flag, 0, hflg_bytes);
    for (int r = 0; r < ngpu; r++) {
        DCK(cudaSetDevice(devs[r]));
        DCK(cudaHostGetDevicePointer((void**)&d_dec_buf[r], h_dec_buf, 0));
        DCK(cudaHostGetDevicePointer((void**)&d_dec_flag[r], h_dec_flag, 0));
        DCK(cudaHostAlloc((void**)&h_gtag[r], (size_t)GTAG_RING * sizeof(uint32_t), cudaHostAllocPortable));
        memset(h_gtag[r], 0, (size_t)GTAG_RING * sizeof(uint32_t));
        DCK(cudaMalloc((void**)&d_gtag[r], sizeof(uint32_t)));
        DCK(cudaMemset(d_gtag[r], 0, sizeof(uint32_t)));
    }

    auto free_p2p_dec = [&]() {
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(devs[r]));
            if (d_ll_rbuf[r]) { cudaFree(d_ll_rbuf[r]); d_ll_rbuf[r] = nullptr; }
            if (d_p2p_ar_buf[r]) { cudaFree(d_p2p_ar_buf[r]); d_p2p_ar_buf[r] = nullptr; }
            if (d_p2p_ar_flag[r]) { cudaFree(d_p2p_ar_flag[r]); d_p2p_ar_flag[r] = nullptr; }
            if (d_pbcast_rbuf[r]) { cudaFree(d_pbcast_rbuf[r]); d_pbcast_rbuf[r] = nullptr; }
            if (d_pbcast_flag[r]) { cudaFree(d_pbcast_flag[r]); d_pbcast_flag[r] = nullptr; }
            if (d_pbcast_done[r]) { cudaFree(d_pbcast_done[r]); d_pbcast_done[r] = nullptr; }
        }
        DCK(cudaSetDevice(devs[0]));
    };
    auto free_p2p_pf = [&]() {
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(devs[r]));
            if (d_ring_tmp[r]) { cudaFree(d_ring_tmp[r]); d_ring_tmp[r] = nullptr; }
            if (ev_ring_in[r]) { cudaEventDestroy(ev_ring_in[r]); ev_ring_in[r] = nullptr; }
            for (int k = 0; k < HY4_MAX_GPUS * 4; k++) {
                if (ev_ring_step[r][k]) { cudaEventDestroy(ev_ring_step[r][k]); ev_ring_step[r][k] = nullptr; }
            }
            if (ev_ag_rdy[r]) { cudaEventDestroy(ev_ag_rdy[r]); ev_ag_rdy[r] = nullptr; }
            if (ev_ag_done[r]) { cudaEventDestroy(ev_ag_done[r]); ev_ag_done[r] = nullptr; }
        }
        DCK(cudaSetDevice(devs[0]));
    };

    const int hw = std::max(1, plan.hw_threads);
    sum_threads = std::clamp(cpu_threads > 0 ? std::min(cpu_threads, hw) : hw, 1, 16);
    // Cap no-P2P host bulk slice at 8192 rows (~480 MB for 4 GPUs) even when chunk=16384 (bulk ops slice cleanly)
    bulk_slice_floats = (size_t)std::min(8192, std::max(AR_BULK_ROWS, max_chunk_rows)) * D;

    std::string dec_note, pf_note;
    if (p2p && (p2p_dec || p2p_pf)) {
        const size_t ll_bytes = (size_t)AR_SLOTS * ngpu * p2p_ll_words * sizeof(uint4);
        const size_t par_bytes = (size_t)AR_SLOTS * ngpu * dec_max_n8 * sizeof(uint4);
        const size_t paf_bytes = (size_t)AR_SLOTS * 2 * ngpu * AR_HFL_STRIDE * sizeof(uint32_t);
        const size_t bc_bytes = (size_t)AR_SLOTS * dec_max_n4 * sizeof(int4);
        const size_t bf_bytes = (size_t)AR_SLOTS * AR_HBLK * sizeof(uint32_t);
        const size_t bd_bytes = (size_t)AR_SLOTS * ngpu * AR_HBLK * sizeof(uint32_t);
        const size_t ring_bytes = (size_t)ring_shard_n4 * sizeof(float4);
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(devs[r]));
            if (p2p_dec) {
                if (ar_fp32) {
                    DCK(cudaMalloc(&d_ll_rbuf[r], ll_bytes));
                    DCK(cudaMemset(d_ll_rbuf[r], 0, ll_bytes));
                } else {
                    DCK(cudaMalloc(&d_p2p_ar_buf[r], par_bytes));
                    DCK(cudaMemset(d_p2p_ar_buf[r], 0, par_bytes));
                    DCK(cudaMalloc(&d_p2p_ar_flag[r], paf_bytes));
                    DCK(cudaMemset(d_p2p_ar_flag[r], 0, paf_bytes));
                }
                DCK(cudaMalloc(&d_pbcast_rbuf[r], bc_bytes));
                DCK(cudaMemset(d_pbcast_rbuf[r], 0, bc_bytes));
                DCK(cudaMalloc(&d_pbcast_flag[r], bf_bytes));
                DCK(cudaMemset(d_pbcast_flag[r], 0, bf_bytes));
                DCK(cudaMalloc(&d_pbcast_done[r], bd_bytes));
                DCK(cudaMemset(d_pbcast_done[r], 0, bd_bytes));
            }
            if (p2p_pf) {
                DCK(cudaMalloc(&d_ring_tmp[r], ring_bytes));
                DCK(cudaEventCreateWithFlags(&ev_ring_in[r], cudaEventDisableTiming));
                for (int k = 0; k < ngpu * 4; k++)
                    DCK(cudaEventCreateWithFlags(&ev_ring_step[r][k], cudaEventDisableTiming));
                DCK(cudaEventCreateWithFlags(&ev_ag_rdy[r], cudaEventDisableTiming));
                DCK(cudaEventCreateWithFlags(&ev_ag_done[r], cudaEventDisableTiming));
            }
        }

        // ~1 ms startup P2P data-integrity check (SM volatile stores + cudaMemcpyPeer across every directed pair).
        // Protects against patched-driver / IOMMU silent P2P corruption by rolling back cleanly to host collectives.
        const bool do_chk = !(getenv("HY4_P2P_CHECK") && atoi(getenv("HY4_P2P_CHECK")) == 0);
        bool chk_ok = true;
        int bad_src = -1, bad_dst = -1;
        const char* bad_kind = "";
        if (do_chk) {
            constexpr int NCHK = 256;
            uint4* chk_buf[HY4_MAX_GPUS] = {};
            for (int r = 0; r < ngpu; r++) {
                chk_buf[r] = d_p2p_ar_buf[r] ? d_p2p_ar_buf[r]
                                             : (d_ll_rbuf[r] ? d_ll_rbuf[r] : reinterpret_cast<uint4*>(d_ring_tmp[r]));
            }
            std::vector<uint4> host_v(NCHK);
            for (int s = 0; s < ngpu && chk_ok; s++) {
                for (int d = 0; d < ngpu && chk_ok; d++) {
                    if (s == d) continue;
                    const uint32_t seed = 0x5A170001u ^ ((uint32_t)s << 16) ^ ((uint32_t)d << 8);
                    DCK(cudaSetDevice(devs[s]));
                    k_hy4_p2p_check_store<<<1, NCHK>>>(chk_buf[d], seed, NCHK);
                    if (cudaDeviceSynchronize() != cudaSuccess) {
                        (void)cudaGetLastError();
                        chk_ok = false; bad_src = s; bad_dst = d; bad_kind = "SM-store sync";
                        break;
                    }
                    DCK(cudaSetDevice(devs[d]));
                    DCK(cudaMemcpy(host_v.data(), chk_buf[d], (size_t)NCHK * sizeof(uint4), cudaMemcpyDeviceToHost));
                    for (int i = 0; i < NCHK; i++) {
                        const uint32_t x = seed ^ ((uint32_t)i * 2654435761u);
                        if (host_v[i].x != x || host_v[i].y != (x ^ 0xA5A55A5Au) ||
                            host_v[i].z != (x + 0x12345678u) || host_v[i].w != ~x) {
                            chk_ok = false; bad_src = s; bad_dst = d; bad_kind = "SM-store verify";
                            break;
                        }
                    }
                    if (!chk_ok) break;
                    const uint32_t seed2 = seed ^ 0xC3C33C3Cu;
                    DCK(cudaSetDevice(devs[s]));
                    k_hy4_p2p_check_store<<<1, NCHK>>>(chk_buf[s], seed2, NCHK);
                    DCK(cudaDeviceSynchronize());
                    if (cudaMemcpyPeer(chk_buf[d], devs[d], chk_buf[s], devs[s], (size_t)NCHK * sizeof(uint4)) != cudaSuccess) {
                        (void)cudaGetLastError();
                        chk_ok = false; bad_src = s; bad_dst = d; bad_kind = "MemcpyPeer";
                        break;
                    }
                    DCK(cudaSetDevice(devs[d]));
                    DCK(cudaMemcpy(host_v.data(), chk_buf[d], (size_t)NCHK * sizeof(uint4), cudaMemcpyDeviceToHost));
                    for (int i = 0; i < NCHK; i++) {
                        const uint32_t x = seed2 ^ ((uint32_t)i * 2654435761u);
                        if (host_v[i].x != x || host_v[i].y != (x ^ 0xA5A55A5Au) ||
                            host_v[i].z != (x + 0x12345678u) || host_v[i].w != ~x) {
                            chk_ok = false; bad_src = s; bad_dst = d; bad_kind = "MemcpyPeer verify";
                            break;
                        }
                    }
                }
            }
            for (int r = 0; r < ngpu; r++) {
                DCK(cudaSetDevice(devs[r]));
                DCK(cudaMemset(chk_buf[r], 0, (size_t)NCHK * sizeof(uint4)));
            }
            DCK(cudaSetDevice(devs[0]));
        }

        if (!chk_ok) {
            fprintf(stderr,
                    "hy4-comm: WARNING P2P data check failed (%s dev %d -> dev %d); "
                    "disabling P2P collectives and falling back to host-RAM path\n",
                    bad_kind, devs[bad_src], devs[bad_dst]);
            p2p = false;
            p2p_dec = false;
            p2p_pf = false;
            p2p_pf_sm = false;
            free_p2p_dec();
            free_p2p_pf();
        } else if ((dec_auto && p2p_dec) || (pf_auto && p2p_pf)) {
            // ~15 ms startup auto-calibration: benchmarks P2P vs Host on actual rig topology.
            // On NVLink / PCIe switches (PIX), P2P wins both decode and prefill; on PCIe-PHB / ESXi root complexes,
            // host-mapped decode beats LL12 P2P by up to 3x while P2P DMA Ring RS+AG beats host SumPool by ~1.8x.
            const bool do_tune = !(getenv("HY4_COMM_AUTOTUNE") && atoi(getenv("HY4_COMM_AUTOTUNE")) == 0);
            if (do_tune) {
                const int probe_pf_n = std::min((int)bulk_slice_floats, 1024 * D);
                const size_t probe_bytes = (size_t)std::max(MAXR * D, probe_pf_n) * sizeof(float);
                float* d_pr[HY4_MAX_GPUS] = {};
                cudaStream_t pst[HY4_MAX_GPUS] = {};
                for (int r = 0; r < ngpu; r++) {
                    DCK(cudaSetDevice(devs[r]));
                    DCK(cudaMalloc(&d_pr[r], probe_bytes));
                    DCK(cudaMemset(d_pr[r], 0, probe_bytes));
                    DCK(cudaStreamCreate(&pst[r]));
                }
                if (dec_auto && p2p_dec) {
                    constexpr int DEC_N = 4 * D;  // 48 KB FP32 / 24 KB BF16: representative speculative-verify size
                    auto sync_all = [&]() {
                        for (int r = 0; r < ngpu; r++) { DCK(cudaSetDevice(devs[r])); DCK(cudaStreamSynchronize(pst[r])); }
                    };
                    if (ar_fp32) {
                        const int nw = (DEC_N + 2) / 3, n4 = DEC_N >> 2;
                        const int nblk = std::min(AR_HBLK, std::max(1, (n4 + 255) / 256));
                        P2pLlPtrs ptrs{};
                        for (int g = 0; g < ngpu; g++) ptrs.rb[g] = d_ll_rbuf[g];
                        auto run_ll = [&](uint32_t t) {
                            const int sl = (int)((t - 1u) & (AR_SLOTS - 1));
                            for (int r = 0; r < ngpu; r++) {
                                DCK(cudaSetDevice(devs[r]));
                                k_hy4_ar_ll12_p2p<<<(nw + 255) / 256, 256, 0, pst[r]>>>(
                                    d_pr[r], d_pr[r], DEC_N, ptrs, r, ngpu, p2p_ll_words, sl, t, nullptr, 0);
                            }
                        };
                        auto run_hd = [&](uint32_t t) {
                            const int sl = (int)((t - 1u) & (AR_SLOTS - 1));
                            for (int r = 0; r < ngpu; r++) {
                                DCK(cudaSetDevice(devs[r]));
                                k_hy4_ar_host_dec<<<nblk, 256, 0, pst[r]>>>(
                                    reinterpret_cast<const float4*>(d_pr[r]), reinterpret_cast<float4*>(d_pr[r]), n4,
                                    d_dec_buf[r], d_dec_flag[r], r, ngpu, dec_max_n4, sl, t, nullptr, 0);
                            }
                        };
                        uint32_t pt = 0;
                        for (int k = 0; k < 4; k++) run_ll(++pt);
                        sync_all();
                        auto t0 = std::chrono::steady_clock::now();
                        for (int k = 0; k < 16; k++) run_ll(++pt);
                        sync_all();
                        const double ll_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 16.0;

                        uint32_t ht = 0;
                        for (int k = 0; k < 4; k++) run_hd(++ht);
                        sync_all();
                        t0 = std::chrono::steady_clock::now();
                        for (int k = 0; k < 16; k++) run_hd(++ht);
                        sync_all();
                        const double hd_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 16.0;

                        memset(h_dec_flag, 0, hflg_bytes);
                        for (int r = 0; r < ngpu; r++) {
                            DCK(cudaSetDevice(devs[r]));
                            DCK(cudaMemset(d_ll_rbuf[r], 0, ll_bytes));
                        }
                        char buf[96];
                        if (hd_us < ll_us * 0.95) {
                            p2p_dec = false;
                            free_p2p_dec();
                            snprintf(buf, sizeof(buf), " (auto: host-fp32 %.1fus < p2p-ll12 %.1fus)", hd_us, ll_us);
                        } else {
                            snprintf(buf, sizeof(buf), " (auto: p2p-ll12 %.1fus <= host-fp32 %.1fus)", ll_us, hd_us);
                        }
                        dec_note = buf;
                    } else {
                        // Graph-captured 32-iter micro-probe comparing Host BF16x8 vs P2P BF16x8 PUSH vs RSAG
                        constexpr int kIters = 32;
                        const int n8 = DEC_N >> 3;
                        P2pArPtrs ptrs{};
                        for (int g = 0; g < ngpu; g++) {
                            ptrs.rb[g] = d_p2p_ar_buf[g];
                            ptrs.fl[g] = d_p2p_ar_flag[g];
                        }
                        auto bench_graph = [&](int mode) -> double {
                            std::vector<cudaGraph_t> gr(ngpu);
                            std::vector<cudaGraphExec_t> ge(ngpu);
                            for (int r = 0; r < ngpu; r++) {
                                DCK(cudaSetDevice(devs[r]));
                                DCK(cudaStreamBeginCapture(pst[r], cudaStreamCaptureModeThreadLocal));
                                for (int it = 0; it < kIters; it++) {
                                    if (mode == 0) {
                                        k_hy4_ar_host_bf16x8_1b<512><<<1, 512, 0, pst[r]>>>(
                                            reinterpret_cast<const float4*>(d_pr[r]), reinterpret_cast<float4*>(d_pr[r]),
                                            n8, reinterpret_cast<uint4*>(d_dec_buf[r]), d_dec_flag[r],
                                            r, ngpu, dec_max_n4, 0, 1u, d_gtag[r], (uint32_t)it);
                                    } else if (mode == 1) {
                                        k_hy4_ar_p2p_bf16_push<512, false><<<1, 512, 0, pst[r]>>>(
                                            reinterpret_cast<const float4*>(d_pr[r]), reinterpret_cast<float4*>(d_pr[r]),
                                            n8, ptrs, r, ngpu, dec_max_n8, 0, 1u, d_gtag[r], (uint32_t)it);
                                    } else {
                                        k_hy4_ar_p2p_bf16_rsag<512><<<1, 512, 0, pst[r]>>>(
                                            reinterpret_cast<const float4*>(d_pr[r]), reinterpret_cast<float4*>(d_pr[r]),
                                            n8, ptrs, r, ngpu, dec_max_n8, 0, 1u, d_gtag[r], (uint32_t)it);
                                    }
                                }
                                DCK(cudaStreamEndCapture(pst[r], &gr[r]));
                                DCK(cudaGraphInstantiate(&ge[r], gr[r], 0));
                            }
                            auto run_once = [&](uint32_t base_tag) {
                                for (int r = 0; r < ngpu; r++) {
                                    DCK(cudaSetDevice(devs[r]));
                                    h_gtag[r][0] = base_tag;
                                    DCK(cudaMemcpyAsync(d_gtag[r], &h_gtag[r][0], sizeof(uint32_t), cudaMemcpyHostToDevice, pst[r]));
                                }
                                sync_all();
                                const auto t0 = std::chrono::steady_clock::now();
                                for (int r = 0; r < ngpu; r++) {
                                    DCK(cudaSetDevice(devs[r]));
                                    DCK(cudaGraphLaunch(ge[r], pst[r]));
                                }
                                sync_all();
                                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                            };
                            uint32_t bt = 0x700001u + (uint32_t)mode * 1024u;
                            run_once(bt);
                            double best = 1e18;
                            for (int rep = 0; rep < 3; rep++) best = std::min(best, run_once(bt + (uint32_t)(rep + 1) * 64u));
                            for (int r = 0; r < ngpu; r++) {
                                DCK(cudaSetDevice(devs[r]));
                                cudaGraphExecDestroy(ge[r]);
                                cudaGraphDestroy(gr[r]);
                            }
                            return best / (double)kIters;
                        };
                        const double host_us = bench_graph(0);
                        const double push_us = bench_graph(1);
                        const double rsag_us = (ngpu >= 3) ? bench_graph(2) : 1e18;
                        if (!rsag_forced) p2p_dec_rsag = (ngpu >= 3 && rsag_us < push_us);
                        const double best_p2p_us = p2p_dec_rsag ? rsag_us : push_us;

                        memset(h_dec_flag, 0, hflg_bytes);
                        for (int r = 0; r < ngpu; r++) {
                            DCK(cudaSetDevice(devs[r]));
                            DCK(cudaMemset(d_p2p_ar_flag[r], 0, paf_bytes));
                            DCK(cudaMemset(d_gtag[r], 0, sizeof(uint32_t)));
                            h_gtag[r][0] = 0;
                        }
                        char buf[160];
                        if (host_us < best_p2p_us) {
                            p2p_dec = false;
                            free_p2p_dec();
                            if (ngpu >= 3)
                                snprintf(buf, sizeof(buf), " (auto: host-bf16 %.1fus < p2p-push %.1fus / p2p-rsag %.1fus)",
                                         host_us, push_us, rsag_us);
                            else
                                snprintf(buf, sizeof(buf), " (auto: host-bf16 %.1fus < p2p-push %.1fus)", host_us, push_us);
                        } else {
                            if (ngpu >= 3)
                                snprintf(buf, sizeof(buf), " (auto: p2p-%s %.1fus <= host-bf16 %.1fus, other-p2p %.1fus)",
                                         p2p_dec_rsag ? "rsag" : "push", best_p2p_us, host_us,
                                         p2p_dec_rsag ? push_us : rsag_us);
                            else
                                snprintf(buf, sizeof(buf), " (auto: p2p-push %.1fus <= host-bf16 %.1fus)", push_us, host_us);
                        }
                        dec_note = buf;
                    }
                }
                if ((pf_auto || pf_sm_auto) && p2p_pf) {
                    // Benchmark P2P SM-Ring (zero copy-engine, BF16/FP32) vs P2P DMA-Ring vs Host SumPool
                    if (pf_auto) {
                        for (int r = 0; r < ngpu; r++)
                            DCK(cudaHostAlloc((void**)&h_bulk[r], (size_t)probe_pf_n * sizeof(float), cudaHostAllocPortable));
                        DCK(cudaHostAlloc((void**)&h_bulk_out, (size_t)probe_pf_n * sizeof(float), cudaHostAllocPortable));
                        sump = new SumPool();
                        sump->init(sum_threads);
                    }
                    auto run_parallel = [&](bool use_p2p, bool use_sm, int iters) -> double {
                        p2p_pf = use_p2p;
                        p2p_pf_sm = use_p2p && use_sm;
                        std::vector<std::thread> th;
                        auto exec_once = [&]() {
                            th.clear();
                            for (int r = 1; r < ngpu; r++) {
                                th.emplace_back([&, r]() {
                                    DCK(cudaSetDevice(devs[r]));
                                    allreduce_f32(r, d_pr[r], d_pr[r], probe_pf_n, pst[r]);
                                });
                            }
                            DCK(cudaSetDevice(devs[0]));
                            allreduce_f32(0, d_pr[0], d_pr[0], probe_pf_n, pst[0]);
                            for (auto& t : th) t.join();
                        };
                        for (int k = 0; k < 2; k++) exec_once();
                        for (int r = 0; r < ngpu; r++) { DCK(cudaSetDevice(devs[r])); DCK(cudaStreamSynchronize(pst[r])); }
                        auto t0 = std::chrono::steady_clock::now();
                        for (int k = 0; k < iters; k++) exec_once();
                        for (int r = 0; r < ngpu; r++) { DCK(cudaSetDevice(devs[r])); DCK(cudaStreamSynchronize(pst[r])); }
                        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
                    };
                    const size_t saved_slice = bulk_slice_floats;
                    bulk_slice_floats = (size_t)probe_pf_n;
                    const double sm_ms = (pf_sm_auto || p2p_pf_sm) ? run_parallel(true, true, 4) : 1e18;
                    const double dma_ms = (pf_sm_auto || !p2p_pf_sm) ? run_parallel(true, false, 4) : 1e18;
                    const double host_ms = pf_auto ? run_parallel(false, false, 4) : 1e18;
                    bulk_slice_floats = saved_slice;
                    if (pf_auto) {
                        delete sump; sump = nullptr;
                        for (int r = 0; r < ngpu; r++) { cudaFreeHost(h_bulk[r]); h_bulk[r] = nullptr; }
                        cudaFreeHost(h_bulk_out); h_bulk_out = nullptr;
                    }

                    // Prefer SM-posted-write ring whenever competitive with DMA ring (<= 1.25x idle) because
                    // SM ring uses ZERO DMA copy engine and never stalls behind pfs_copy_layer H2D!
                    const bool pick_sm = pf_sm_auto ? (sm_ms <= dma_ms * 1.25) : p2p_pf_sm;
                    const double best_p2p_ms = pick_sm ? sm_ms : dma_ms;
                    char buf[160];
                    if (!pf_auto || best_p2p_ms <= host_ms * 1.15) {
                        p2p_pf = true;
                        p2p_pf_sm = pick_sm;
                        if (pf_auto)
                            snprintf(buf, sizeof(buf), " (auto: %s %.2fms | dma %.2fms | host %.2fms)",
                                     pick_sm ? (ar_fp32 ? "p2p-sm-fp32" : "p2p-sm-bf16") : "p2p-dma",
                                     best_p2p_ms, dma_ms, host_ms);
                        else
                            snprintf(buf, sizeof(buf), " (auto: %s %.2fms vs dma %.2fms)",
                                     pick_sm ? (ar_fp32 ? "p2p-sm-fp32" : "p2p-sm-bf16") : "p2p-dma",
                                     sm_ms, dma_ms);
                    } else {
                        p2p_pf = false;
                        p2p_pf_sm = false;
                        free_p2p_pf();
                        snprintf(buf, sizeof(buf), " (auto: host %.2fms < p2p-sm %.2fms / dma %.2fms)",
                                 host_ms, sm_ms, dma_ms);
                    }
                    pf_note = buf;
                }
                for (int r = 0; r < ngpu; r++) {
                    DCK(cudaSetDevice(devs[r]));
                    cudaStreamDestroy(pst[r]);
                    cudaFree(d_pr[r]);
                }
                DCK(cudaSetDevice(devs[0]));
            }
        }
        if (chk_ok) {
            const char* dec_str = p2p_dec ? (ar_fp32 ? "p2p-ll12" : (p2p_dec_rsag ? "p2p-bf16-rsag" : "p2p-bf16-push"))
                                          : (ar_fp32 ? "host-fp32" : "host-bf16");
            const char* pf_str = !p2p_pf ? "host"
                                         : (p2p_pf_sm ? (ar_fp32 ? "p2p-sm-fp32" : "p2p-sm-bf16") : "p2p-dma");
            std::string ring_str;
            if (p2p_pf && ngpu >= 3) {
                ring_str = " [ring ";
                for (int i = 0; i < ngpu; i++) {
                    if (i) ring_str += "-";
                    ring_str += std::to_string(ring_ord[i]);
                }
                ring_str += "]";
            }
            fprintf(stderr, "hy4-comm: P2P data check %s (%dx%d pairs) | decode=%s%s, prefill=%s%s%s\n",
                    do_chk ? "OK" : "skipped", ngpu, ngpu - 1,
                    dec_str, dec_note.c_str(), pf_str, ring_str.c_str(), pf_note.c_str());
        }
    } else if (p2p) {
        const char* dec_str = p2p_dec ? (ar_fp32 ? "p2p-ll12" : "p2p-bf16") : (ar_fp32 ? "host-fp32" : "host-bf16");
        fprintf(stderr, "hy4-comm: P2P available but overridden to host (decode=%s, prefill=%s)\n",
                dec_str, p2p_pf ? "p2p-ring" : "host");
    }

    // Pinned host staging + CPU SumPool only when host prefill collectives are active (saves ~240 MB RAM on P2P!)
    if (!p2p_pf) {
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaHostAlloc((void**)&h_bulk[r], bulk_slice_floats * sizeof(float), cudaHostAllocPortable));
        }
        DCK(cudaHostAlloc((void**)&h_bulk_out, bulk_slice_floats * sizeof(float), cudaHostAllocPortable));
        sump = new SumPool();
        sump->init(sum_threads);
    }
}

void Hy4Comm::destroy() {
    if (sump) {
        delete sump;
        sump = nullptr;
    }
    for (int r = 0; r < ngpu; r++) {
        if (d_ll_rbuf[r] || d_p2p_ar_buf[r] || d_p2p_ar_flag[r] || d_pbcast_rbuf[r] || d_ring_tmp[r] || d_gtag[r] ||
            ev_ring_in[r] || ev_ag_rdy[r] || ev_ag_done[r]) {
            cudaSetDevice(devs[r]);
            if (d_ll_rbuf[r]) { cudaFree(d_ll_rbuf[r]); d_ll_rbuf[r] = nullptr; }
            if (d_p2p_ar_buf[r]) { cudaFree(d_p2p_ar_buf[r]); d_p2p_ar_buf[r] = nullptr; }
            if (d_p2p_ar_flag[r]) { cudaFree(d_p2p_ar_flag[r]); d_p2p_ar_flag[r] = nullptr; }
            if (d_pbcast_rbuf[r]) { cudaFree(d_pbcast_rbuf[r]); d_pbcast_rbuf[r] = nullptr; }
            if (d_pbcast_flag[r]) { cudaFree(d_pbcast_flag[r]); d_pbcast_flag[r] = nullptr; }
            if (d_pbcast_done[r]) { cudaFree(d_pbcast_done[r]); d_pbcast_done[r] = nullptr; }
            if (d_ring_tmp[r]) { cudaFree(d_ring_tmp[r]); d_ring_tmp[r] = nullptr; }
            if (d_gtag[r]) { cudaFree(d_gtag[r]); d_gtag[r] = nullptr; }
            if (ev_ring_in[r]) { cudaEventDestroy(ev_ring_in[r]); ev_ring_in[r] = nullptr; }
            for (int k = 0; k < HY4_MAX_GPUS * 4; k++) {
                if (ev_ring_step[r][k]) { cudaEventDestroy(ev_ring_step[r][k]); ev_ring_step[r][k] = nullptr; }
            }
            if (ev_ag_rdy[r]) { cudaEventDestroy(ev_ag_rdy[r]); ev_ag_rdy[r] = nullptr; }
            if (ev_ag_done[r]) { cudaEventDestroy(ev_ag_done[r]); ev_ag_done[r] = nullptr; }
        }
        if (h_gtag[r]) { cudaFreeHost(h_gtag[r]); h_gtag[r] = nullptr; }
        if (h_bulk[r]) { cudaFreeHost(h_bulk[r]); h_bulk[r] = nullptr; }
        d_dec_buf[r] = nullptr;
        d_dec_flag[r] = nullptr;
        peer_ring_sum[r] = nullptr;
        peer_ag_buf[r] = nullptr;
        gcap[r] = false;
        gcap_off[r] = 0;
    }
    if (h_bulk_out) { cudaFreeHost(h_bulk_out); h_bulk_out = nullptr; }
    if (h_dec_buf) { cudaFreeHost(h_dec_buf); h_dec_buf = nullptr; }
    if (h_dec_flag) { cudaFreeHost(h_dec_flag); h_dec_flag = nullptr; }
    p2p = p2p_dec = p2p_pf = p2p_pf_sm = false;
    ngpu = 1;
}

void Hy4Comm::graph_capture_begin(int rank) {
    gcap[rank] = true;
    gcap_off[rank] = 0;
}

int Hy4Comm::graph_capture_end(int rank) {
    gcap[rank] = false;
    return (int)gcap_off[rank];
}

void Hy4Comm::graph_replay_prepare(int rank, int n_ar, cudaStream_t st) {
    if (ngpu <= 1 || n_ar <= 0) return;
    uint32_t base = tag_seq[rank] + 1u;
    if (base == 0u || base + (uint32_t)n_ar < base) base = 1u;
    tag_seq[rank] = base + (uint32_t)n_ar - 1u;
    const uint32_t idx = (gtag_idx[rank]++) & (uint32_t)(GTAG_RING - 1);
    h_gtag[rank][idx] = base;
    DCK(cudaMemcpyAsync(d_gtag[rank], &h_gtag[rank][idx], sizeof(uint32_t), cudaMemcpyHostToDevice, st));
}

void Hy4Comm::allreduce_f32(int rank, const float* part, float* sum, int n_elems, cudaStream_t st) {
    if (ngpu <= 1) {
        if (sum != part)
            DCK(cudaMemcpyAsync(sum, part, (size_t)n_elems * sizeof(float), cudaMemcpyDeviceToDevice, st));
        return;
    }
    DCHECK(n_elems > 0 && (n_elems & 3) == 0, "hy4_ar: n_elems=%d must be positive multiple of 4", n_elems);

    // Fast GPU-side path for decode / verify passes (n <= MAXR rows -> <= 24,576 floats)
    if (n_elems <= MAXR * D) {
        const uint32_t* d_tb = nullptr;
        uint32_t toff = 0;
        uint32_t tag = 1;
        int slot = 0;
        if (gcap[rank]) {
            d_tb = d_gtag[rank];
            toff = gcap_off[rank]++;
        } else {
            tag = ++tag_seq[rank];
            if (tag == 0) tag = ++tag_seq[rank];
            slot = (int)((tag - 1u) & (AR_SLOTS - 1));
        }
        if (!ar_fp32 && (n_elems & 7) == 0) {
            const int n8 = n_elems >> 3;
            if (p2p_dec) {
                P2pArPtrs ptrs{};
                for (int g = 0; g < ngpu; g++) {
                    ptrs.rb[g] = d_p2p_ar_buf[g];
                    ptrs.fl[g] = d_p2p_ar_flag[g];
                }
                const bool use_rsag = p2p_dec_rsag && ngpu >= 3 && n_elems > 2 * D;
                if (use_rsag) {
                    k_hy4_ar_p2p_bf16_rsag<512><<<1, 512, 0, st>>>(
                        reinterpret_cast<const float4*>(part), reinterpret_cast<float4*>(sum),
                        n8, ptrs, rank, ngpu, dec_max_n8, slot, tag, d_tb, toff);
                } else if (p2p_dec_rsag && ngpu >= 3) {
                    if (n_elems <= 4 * D)
                        k_hy4_ar_p2p_bf16_push<512, true><<<1, 512, 0, st>>>(
                            reinterpret_cast<const float4*>(part), reinterpret_cast<float4*>(sum),
                            n8, ptrs, rank, ngpu, dec_max_n8, slot, tag, d_tb, toff);
                    else
                        k_hy4_ar_p2p_bf16_push<1024, true><<<1, 1024, 0, st>>>(
                            reinterpret_cast<const float4*>(part), reinterpret_cast<float4*>(sum),
                            n8, ptrs, rank, ngpu, dec_max_n8, slot, tag, d_tb, toff);
                } else {
                    if (n_elems <= 4 * D)
                        k_hy4_ar_p2p_bf16_push<512, false><<<1, 512, 0, st>>>(
                            reinterpret_cast<const float4*>(part), reinterpret_cast<float4*>(sum),
                            n8, ptrs, rank, ngpu, dec_max_n8, slot, tag, d_tb, toff);
                    else
                        k_hy4_ar_p2p_bf16_push<1024, false><<<1, 1024, 0, st>>>(
                            reinterpret_cast<const float4*>(part), reinterpret_cast<float4*>(sum),
                            n8, ptrs, rank, ngpu, dec_max_n8, slot, tag, d_tb, toff);
                }
            } else {
                if (n_elems <= 4 * D)
                    k_hy4_ar_host_bf16x8_1b<512><<<1, 512, 0, st>>>(
                        reinterpret_cast<const float4*>(part), reinterpret_cast<float4*>(sum), n8,
                        reinterpret_cast<uint4*>(d_dec_buf[rank]), d_dec_flag[rank],
                        rank, ngpu, dec_max_n4, slot, tag, d_tb, toff);
                else
                    k_hy4_ar_host_bf16x8_1b<1024><<<1, 1024, 0, st>>>(
                        reinterpret_cast<const float4*>(part), reinterpret_cast<float4*>(sum), n8,
                        reinterpret_cast<uint4*>(d_dec_buf[rank]), d_dec_flag[rank],
                        rank, ngpu, dec_max_n4, slot, tag, d_tb, toff);
            }
            return;
        }
        if (p2p_dec) {
            P2pLlPtrs ptrs{};
            for (int g = 0; g < ngpu; g++) ptrs.rb[g] = d_ll_rbuf[g];
            const int nw = (n_elems + 2) / 3;
            k_hy4_ar_ll12_p2p<<<(nw + 255) / 256, 256, 0, st>>>(
                part, sum, n_elems, ptrs, rank, ngpu, p2p_ll_words, slot, tag, d_tb, toff);
        } else {
            const int n4 = n_elems >> 2;
            const int nblk = std::min(AR_HBLK, std::max(1, (n4 + 255) / 256));
            k_hy4_ar_host_dec<<<nblk, 256, 0, st>>>(
                reinterpret_cast<const float4*>(part), reinterpret_cast<float4*>(sum), n4,
                d_dec_buf[rank], d_dec_flag[rank], rank, ngpu, dec_max_n4, slot, tag, d_tb, toff);
        }
        return;
    }

    // Bulk prefill AllReduce via P2P Ring Reduce-Scatter + All-Gather:
    //   - p2p_pf_sm (default when P2P active): SM posted-write BF16/FP32 Ring (0 copy-engine contention with c.cp!)
    //   - !p2p_pf_sm: cudaMemcpyPeerAsync DMA Ring fallback
    if (p2p_pf) {
        const int total4 = n_elems >> 2;
        const int max_slice4 = (ring_shard_n4 & ~1) * ngpu;  // even float4 count so BF16x8 shards stay 8-float aligned
        const int rpos = ring_pos[rank];
        const int src_r = ring_src[rank];
        const int dst_r = ring_dst[rank];
        const bool sm_bf16 = p2p_pf_sm && !ar_fp32 && ((n_elems & 7) == 0);
        for (int off4 = 0; off4 < total4; off4 += max_slice4) {
            const int slice4 = std::min(max_slice4, total4 - off4);
            float4* sum4 = reinterpret_cast<float4*>(sum) + off4;
            if (sum != part) {
                if (p2p_pf_sm) {
                    const int nb = std::min(128, std::max(1, (slice4 + 255) / 256));
                    k_hy4_copy_f4<<<nb, 256, 0, st>>>(sum4, reinterpret_cast<const float4*>(part) + off4, slice4);
                } else {
                    DCK(cudaMemcpyAsync(sum4, reinterpret_cast<const float4*>(part) + off4,
                                        (size_t)slice4 * sizeof(float4), cudaMemcpyDeviceToDevice, st));
                }
            }
            peer_ring_sum[rank] = sum4;
            DCK(cudaEventRecord(ev_ring_in[rank], st));
            bar.wait(rank);

            int s0[HY4_MAX_GPUS], scnt[HY4_MAX_GPUS];
            if (sm_bf16) {
                const int slice8 = slice4 >> 1;
                for (int g = 0; g < ngpu; g++) {
                    const int a8 = (int)(((int64_t)slice8 * g) / ngpu);
                    const int b8 = (int)(((int64_t)slice8 * (g + 1)) / ngpu);
                    s0[g] = a8 * 2;
                    scnt[g] = (b8 - a8) * 2;
                }
            } else {
                for (int g = 0; g < ngpu; g++) {
                    s0[g] = (int)(((int64_t)slice4 * g) / ngpu);
                    scnt[g] = (int)(((int64_t)slice4 * (g + 1)) / ngpu) - s0[g];
                }
            }

            if (p2p_pf_sm) {
                // Zero-copy-engine SM posted-write Ring along topology-optimal ring_ord:
                // rank pushes to d_ring_tmp[dst_r], adds/unpacks locally!
                // Phase 1: Reduce-Scatter (ngpu - 1 steps)
                for (int s = 0; s < ngpu - 1; s++) {
                    const int c_send = (rpos - s + ngpu) % ngpu;
                    const int c_recv = (rpos - s - 1 + ngpu) % ngpu;
                    DCK(cudaStreamWaitEvent(st, (s == 0) ? ev_ring_in[dst_r] : ev_ring_step[dst_r][2 * (s - 1) + 1], 0));
                    if (scnt[c_send] > 0) {
                        if (sm_bf16) {
                            const int n8 = scnt[c_send] >> 1;
                            const int nb = std::min(64, std::max(1, (n8 + 255) / 256));
                            k_hy4_p2p_push_bf16<<<nb, 256, 0, st>>>(
                                sum4 + s0[c_send], reinterpret_cast<uint4*>(d_ring_tmp[dst_r]), n8);
                        } else {
                            const int nb = std::min(64, std::max(1, (scnt[c_send] + 255) / 256));
                            k_hy4_p2p_push_f4<<<nb, 256, 0, st>>>(sum4 + s0[c_send], d_ring_tmp[dst_r], scnt[c_send]);
                        }
                    }
                    DCK(cudaEventRecord(ev_ring_step[rank][2 * s], st));
                    bar.wait(rank);

                    DCK(cudaStreamWaitEvent(st, ev_ring_step[src_r][2 * s], 0));
                    if (scnt[c_recv] > 0) {
                        if (sm_bf16) {
                            const int n8 = scnt[c_recv] >> 1;
                            const int nb = std::min(128, std::max(1, (n8 + 255) / 256));
                            k_hy4_add_bf16_to_f4<<<nb, 256, 0, st>>>(
                                sum4 + s0[c_recv], reinterpret_cast<const uint4*>(d_ring_tmp[rank]), n8);
                        } else {
                            const int nb = std::min(128, std::max(1, (scnt[c_recv] + 255) / 256));
                            k_hy4_add_f4<<<nb, 256, 0, st>>>(sum4 + s0[c_recv], d_ring_tmp[rank], scnt[c_recv]);
                        }
                    }
                    DCK(cudaEventRecord(ev_ring_step[rank][2 * s + 1], st));
                    bar.wait(rank);
                }

                // Phase 2: All-Gather (ngpu - 1 steps)
                const int ag_ev0 = 2 * (ngpu - 1);
                for (int s = 0; s < ngpu - 1; s++) {
                    const int c_send = (rpos + 1 - s + ngpu) % ngpu;
                    const int c_recv = (rpos - s + ngpu) % ngpu;
                    const int prev_ev = (s == 0) ? (2 * (ngpu - 2) + 1) : (ag_ev0 + 2 * (s - 1) + 1);
                    DCK(cudaStreamWaitEvent(st, ev_ring_step[dst_r][prev_ev], 0));
                    if (scnt[c_send] > 0) {
                        if (sm_bf16) {
                            const int n8 = scnt[c_send] >> 1;
                            const int nb = std::min(64, std::max(1, (n8 + 255) / 256));
                            k_hy4_p2p_push_bf16<<<nb, 256, 0, st>>>(
                                sum4 + s0[c_send], reinterpret_cast<uint4*>(d_ring_tmp[dst_r]), n8);
                        } else {
                            const int nb = std::min(64, std::max(1, (scnt[c_send] + 255) / 256));
                            k_hy4_p2p_push_f4<<<nb, 256, 0, st>>>(sum4 + s0[c_send], d_ring_tmp[dst_r], scnt[c_send]);
                        }
                    }
                    DCK(cudaEventRecord(ev_ring_step[rank][ag_ev0 + 2 * s], st));
                    bar.wait(rank);

                    DCK(cudaStreamWaitEvent(st, ev_ring_step[src_r][ag_ev0 + 2 * s], 0));
                    if (scnt[c_recv] > 0) {
                        if (sm_bf16) {
                            const int n8 = scnt[c_recv] >> 1;
                            const int nb = std::min(128, std::max(1, (n8 + 255) / 256));
                            k_hy4_unpack_bf16_to_f4<<<nb, 256, 0, st>>>(
                                sum4 + s0[c_recv], reinterpret_cast<const uint4*>(d_ring_tmp[rank]), n8);
                        } else {
                            const int nb = std::min(128, std::max(1, (scnt[c_recv] + 255) / 256));
                            k_hy4_copy_f4<<<nb, 256, 0, st>>>(sum4 + s0[c_recv], d_ring_tmp[rank], scnt[c_recv]);
                        }
                    }
                    DCK(cudaEventRecord(ev_ring_step[rank][ag_ev0 + 2 * s + 1], st));
                    bar.wait(rank);
                }
                continue;
            }

            // Phase 1: Reduce-Scatter (DMA fallback along ring_ord)
            for (int s = 0; s < ngpu - 1; s++) {
                const int c_recv = (rpos - s - 1 + ngpu) % ngpu;
                DCK(cudaStreamWaitEvent(st, (s == 0) ? ev_ring_in[src_r] : ev_ring_step[src_r][s - 1], 0));
                if (scnt[c_recv] > 0) {
                    DCK(cudaMemcpyPeerAsync(d_ring_tmp[rank], devs[rank],
                                            peer_ring_sum[src_r] + s0[c_recv], devs[src_r],
                                            (size_t)scnt[c_recv] * sizeof(float4), st));
                    const int nb = std::min(128, std::max(1, (scnt[c_recv] + 255) / 256));
                    k_hy4_add_f4<<<nb, 256, 0, st>>>(sum4 + s0[c_recv], d_ring_tmp[rank], scnt[c_recv]);
                }
                DCK(cudaEventRecord(ev_ring_step[rank][s], st));
                bar.wait(rank);
            }

            // Ensure dst_r finished reading our RS chunks before we overwrite them during AG
            DCK(cudaStreamWaitEvent(st, ev_ring_step[dst_r][ngpu - 2], 0));

            // Phase 2: All-Gather (DMA fallback along ring_ord)
            for (int s = 0; s < ngpu - 1; s++) {
                const int c_ag = (rpos - s + ngpu) % ngpu;
                DCK(cudaStreamWaitEvent(st, ev_ring_step[src_r][ngpu - 2 + s], 0));
                if (scnt[c_ag] > 0) {
                    DCK(cudaMemcpyPeerAsync(sum4 + s0[c_ag], devs[rank],
                                            peer_ring_sum[src_r] + s0[c_ag], devs[src_r],
                                            (size_t)scnt[c_ag] * sizeof(float4), st));
                }
                DCK(cudaEventRecord(ev_ring_step[rank][ngpu - 1 + s], st));
                bar.wait(rank);
            }

            // Ensure dst_r finished pulling our final AG chunk before caller mutates `sum`
            DCK(cudaStreamWaitEvent(st, ev_ring_step[dst_r][2 * ngpu - 3], 0));
            bar.wait(rank);
        }
        return;
    }

    // No-P2P bulk prefill AllReduce: single-shot D2H -> parallel FP32 sum into h_bulk_out -> async H2D.
    // Separate h_bulk_out lets the final H2D return async with zero trailing sync/barrier (the next
    // collective's D2H + sync + bar strictly precedes any overwrite of h_bulk_out).
    const size_t slice = bulk_slice_floats;
    for (size_t off = 0; off < (size_t)n_elems; off += slice) {
        const size_t cnt = std::min(slice, (size_t)n_elems - off);
        DCK(cudaMemcpyAsync(h_bulk[rank], part + off, cnt * sizeof(float), cudaMemcpyDeviceToHost, st));
        DCK(cudaStreamSynchronize(st));
        bar.wait(rank);
        if (rank == 0) sump->sum(h_bulk, h_bulk_out, ngpu, cnt);
        bar.wait(rank);
        DCK(cudaMemcpyAsync(sum + off, h_bulk_out, cnt * sizeof(float), cudaMemcpyHostToDevice, st));
        if (off + slice < (size_t)n_elems) {
            DCK(cudaStreamSynchronize(st));
            bar.wait(rank);
        }
    }
}

void Hy4Comm::bcast_i32(int rank, int root, const int* src, int* dst, int n_elems, cudaStream_t st) {
    if (ngpu <= 1) {
        if (dst != src)
            DCK(cudaMemcpyAsync(dst, src, (size_t)n_elems * sizeof(int), cudaMemcpyDeviceToDevice, st));
        return;
    }
    DCHECK(n_elems > 0 && (n_elems & 3) == 0, "hy4_bcast: n_elems=%d must be positive multiple of 4", n_elems);

    // Fast GPU-side path for decode / verify (<= MAXR * ITOPK = 16,384 int32s = 64 KB)
    if (n_elems <= dec_max_n4 * 4) {
        const int n4 = n_elems >> 2;
        if (p2p_dec) {
            uint32_t tag = ++pbcast_seq[rank];
            if (tag == 0) tag = ++pbcast_seq[rank];
            const uint32_t prev_tag = (tag > (uint32_t)AR_SLOTS) ? (tag - (uint32_t)AR_SLOTS) : 0u;
            const int slot = (int)((tag - 1u) & (AR_SLOTS - 1));
            P2pBcastPtrs ptrs{};
            for (int g = 0; g < ngpu; g++) {
                ptrs.rb[g] = d_pbcast_rbuf[g];
                ptrs.fl[g] = d_pbcast_flag[g];
                ptrs.done[g] = d_pbcast_done[g];
            }
            // Fixed grid AR_HBLK so every block updates d_pbcast_done even when n_elems varies
            // between 1-row decode (2048) and multi-row speculative verify (up to 16384).
            k_hy4_bcast_i32_p2p<<<AR_HBLK, 256, 0, st>>>(
                reinterpret_cast<const int4*>(src), reinterpret_cast<int4*>(dst), n4,
                ptrs, rank, root, ngpu, dec_max_n4, slot, tag, prev_tag);
            return;
        }
        const int nblk = std::min(AR_HBLK, std::max(1, (n4 + 1023) / 1024));
        uint32_t tag = ++tag_seq[rank];
        if (tag == 0) tag = ++tag_seq[rank];
        const int slot = (int)((tag - 1u) & (AR_SLOTS - 1));
        k_hy4_bcast_i32_host<<<nblk, 256, 0, st>>>(
            reinterpret_cast<const int4*>(src), reinterpret_cast<int4*>(dst), n4,
            reinterpret_cast<int4*>(d_dec_buf[rank]), d_dec_flag[rank],
            rank, root, ngpu, dec_max_n4, slot, tag);
        return;
    }

    // Direct GPU-to-GPU bulk broadcast when P2P is active (SM posted-write via d_ring_tmp when p2p_pf_sm,
    // avoiding peer SM writes to CUDA VMM caller buffers and using 0 DMA copy engine!)
    if (p2p_pf) {
        if (p2p_pf_sm) {
            const int total4 = n_elems >> 2;
            const int cap4 = ring_shard_n4;
            for (int off4 = 0; off4 < total4; off4 += cap4) {
                const int cnt4 = std::min(cap4, total4 - off4);
                const int nb = std::min(64, std::max(1, (cnt4 + 255) / 256));
                DCK(cudaEventRecord(ev_ring_in[rank], st));
                bar.wait(rank);
                if (rank == root) {
                    const int4* s4 = reinterpret_cast<const int4*>(src) + off4;
                    for (int g = 0; g < ngpu; g++) {
                        if (g == root) continue;
                        DCK(cudaStreamWaitEvent(st, ev_ring_in[g], 0));
                        k_hy4_p2p_push_i4<<<nb, 256, 0, st>>>(s4, reinterpret_cast<int4*>(d_ring_tmp[g]), cnt4);
                    }
                    if (dst != src) {
                        k_hy4_copy_f4<<<nb, 256, 0, st>>>(
                            reinterpret_cast<float4*>(dst) + off4, reinterpret_cast<const float4*>(src) + off4, cnt4);
                    }
                    DCK(cudaEventRecord(ev_ag_done[root], st));
                }
                bar.wait(rank);
                if (rank != root) {
                    DCK(cudaStreamWaitEvent(st, ev_ag_done[root], 0));
                    k_hy4_copy_f4<<<nb, 256, 0, st>>>(
                        reinterpret_cast<float4*>(dst) + off4, d_ring_tmp[rank], cnt4);
                }
            }
            return;
        }
        if (rank == root) {
            peer_ag_buf[root] = const_cast<int*>(src);
            DCK(cudaEventRecord(ev_ag_rdy[root], st));
            if (dst != src)
                DCK(cudaMemcpyAsync(dst, src, (size_t)n_elems * sizeof(int), cudaMemcpyDeviceToDevice, st));
        }
        bar.wait(rank);
        if (rank != root) {
            DCK(cudaStreamWaitEvent(st, ev_ag_rdy[root], 0));
            DCK(cudaMemcpyPeerAsync(dst, devs[rank], peer_ag_buf[root], devs[root],
                                    (size_t)n_elems * sizeof(int), st));
            DCK(cudaEventRecord(ev_ag_done[rank], st));
        }
        bar.wait(rank);
        if (rank == root) {
            for (int g = 0; g < ngpu; g++) {
                if (g != root) DCK(cudaStreamWaitEvent(st, ev_ag_done[g], 0));
            }
        }
        return;
    }

    // Bulk prefill broadcast via h_bulk[0] in slices
    const size_t slice = bulk_slice_floats;  // sizeof(float) == sizeof(int) == 4
    int* hbuf = reinterpret_cast<int*>(h_bulk[0]);
    for (size_t off = 0; off < (size_t)n_elems; off += slice) {
        const size_t cnt = std::min(slice, (size_t)n_elems - off);
        if (rank == root) {
            DCK(cudaMemcpyAsync(hbuf, src + off, cnt * sizeof(int), cudaMemcpyDeviceToHost, st));
            if (dst != src)
                DCK(cudaMemcpyAsync(dst + off, src + off, cnt * sizeof(int), cudaMemcpyDeviceToDevice, st));
            DCK(cudaStreamSynchronize(st));
        }
        bar.wait(rank);
        if (rank != root) {
            DCK(cudaMemcpyAsync(dst + off, hbuf, cnt * sizeof(int), cudaMemcpyHostToDevice, st));
            DCK(cudaStreamSynchronize(st));
        }
        bar.wait(rank);
    }
}

void Hy4Comm::allgather_i32_slices(int rank, int* buf, const int* off_elems, const int* cnt_elems, cudaStream_t st) {
    if (ngpu <= 1) return;
    // Direct GPU-to-GPU allgather when P2P is active (SM posted-write via cudaMalloc d_ring_tmp when p2p_pf_sm
    // -> 0 DMA copy engine AND safe for CUDA VMM-backed caller buffers!)
    if (p2p_pf) {
        bool aligned4 = true;
        int max_cnt4 = 0;
        for (int g = 0; g < ngpu; g++) {
            if ((off_elems[g] & 3) || (cnt_elems[g] & 3)) aligned4 = false;
            max_cnt4 = std::max(max_cnt4, cnt_elems[g] >> 2);
        }
        if (p2p_pf_sm && aligned4) {
            const int cap4 = ring_shard_n4;
            const int my_off4 = off_elems[rank] >> 2;
            const int my_cnt4 = cnt_elems[rank] >> 2;
            for (int s = 1; s < ngpu; s++) {
                const int dst_g = (rank + s) % ngpu;
                const int src_g = (rank - s + ngpu) % ngpu;
                const int src_off4 = off_elems[src_g] >> 2;
                const int src_cnt4 = cnt_elems[src_g] >> 2;
                for (int c0 = 0; c0 < max_cnt4; c0 += cap4) {
                    const int send4 = std::max(0, std::min(cap4, my_cnt4 - c0));
                    const int recv4 = std::max(0, std::min(cap4, src_cnt4 - c0));
                    DCK(cudaEventRecord(ev_ring_in[rank], st));
                    bar.wait(rank);
                    DCK(cudaStreamWaitEvent(st, ev_ring_in[dst_g], 0));
                    if (send4 > 0) {
                        const int nb = std::min(64, std::max(1, (send4 + 255) / 256));
                        k_hy4_p2p_push_i4<<<nb, 256, 0, st>>>(
                            reinterpret_cast<const int4*>(buf) + my_off4 + c0,
                            reinterpret_cast<int4*>(d_ring_tmp[dst_g]), send4);
                    }
                    DCK(cudaEventRecord(ev_ag_done[rank], st));
                    bar.wait(rank);
                    DCK(cudaStreamWaitEvent(st, ev_ag_done[src_g], 0));
                    if (recv4 > 0) {
                        const int nb = std::min(128, std::max(1, (recv4 + 255) / 256));
                        k_hy4_copy_f4<<<nb, 256, 0, st>>>(
                            reinterpret_cast<float4*>(buf) + src_off4 + c0, d_ring_tmp[rank], recv4);
                    }
                }
            }
            return;
        }
        peer_ag_buf[rank] = buf;
        DCK(cudaEventRecord(ev_ag_rdy[rank], st));
        bar.wait(rank);
        for (int g = 0; g < ngpu; g++) {
            if (g == rank || cnt_elems[g] <= 0) continue;
            DCK(cudaStreamWaitEvent(st, ev_ag_rdy[g], 0));
            DCK(cudaMemcpyPeerAsync(buf + off_elems[g], devs[rank], peer_ag_buf[g] + off_elems[g], devs[g],
                                    (size_t)cnt_elems[g] * sizeof(int), st));
        }
        DCK(cudaEventRecord(ev_ag_done[rank], st));
        bar.wait(rank);
        for (int g = 0; g < ngpu; g++) {
            if (g != rank) DCK(cudaStreamWaitEvent(st, ev_ag_done[g], 0));
        }
        return;
    }
    const size_t slice = bulk_slice_floats;  // sizeof(float) == sizeof(int) == 4
    size_t max_cnt = 0;
    for (int g = 0; g < ngpu; g++) max_cnt = std::max(max_cnt, (size_t)std::max(0, cnt_elems[g]));
    for (size_t off = 0; off < max_cnt; off += slice) {
        if (cnt_elems[rank] > 0 && off < (size_t)cnt_elems[rank]) {
            const size_t cnt = std::min(slice, (size_t)cnt_elems[rank] - off);
            DCK(cudaMemcpyAsync(reinterpret_cast<int*>(h_bulk[rank]), buf + off_elems[rank] + off,
                                cnt * sizeof(int), cudaMemcpyDeviceToHost, st));
            DCK(cudaStreamSynchronize(st));
        }
        bar.wait(rank);
        bool did_h2d = false;
        for (int g = 0; g < ngpu; g++) {
            if (g == rank || cnt_elems[g] <= 0 || off >= (size_t)cnt_elems[g]) continue;
            const size_t cnt = std::min(slice, (size_t)cnt_elems[g] - off);
            DCK(cudaMemcpyAsync(buf + off_elems[g] + off, reinterpret_cast<const int*>(h_bulk[g]),
                                cnt * sizeof(int), cudaMemcpyHostToDevice, st));
            did_h2d = true;
        }
        if (did_h2d) DCK(cudaStreamSynchronize(st));
        bar.wait(rank);
    }
}

// Level 2 Model Wisdom collective micro-benchmark:
//  1) Real R=6 verify decode AllReduce (18,432 floats = 36 KiB BF16, 32-iter CUDA graph) comparing
//     Host-BF16x8 vs P2P-BF16x8-PUSH vs P2P-BF16x8-RSAG UNDER live >= 2x L3 DDR4 streaming load.
//  2) Topology-optimal Hamiltonian Ring discovery for P2P prefill AllReduce (4096 * D = 48 MB FP32 / 24 MB BF16)
//     across all 3 distinct 4-GPU cycles ({0,1,2,3}, {0,2,1,3}, {0,1,3,2}) + stride-2 for 6/8 GPUs,
//     comparing SM-posted k_hy4_p2p_push_bf16 Ring vs PeerDMA Ring vs Host D2H+H2D.
// Zero persistent VRAM: every buffer is freed before returning.
void hy4_bench_collectives_l2(const std::vector<int>& devs, bool p2p_active, int cpu_physical,
                              int l3_effective_mib, Hy4CommL2Bench& out) {
    const int ng = (int)devs.size();
    if (ng < 2 || ng > HY4_MAX_GPUS) return;

    // Ensure peer access is enabled when L2 runs with a cached L1 profile (before build_tp_plan).
    if (p2p_active) {
        std::vector<std::pair<int, int>> enabled_now;
        bool all_ok = true;
        for (int i = 0; i < ng && all_ok; i++) {
            cudaSetDevice(devs[i]);
            for (int j = 0; j < ng && all_ok; j++) {
                if (i == j) continue;
                int can = 0;
                if (cudaDeviceCanAccessPeer(&can, devs[i], devs[j]) != cudaSuccess || !can) {
                    all_ok = false;
                    break;
                }
                cudaError_t pe = cudaDeviceEnablePeerAccess(devs[j], 0);
                if (pe == cudaSuccess) {
                    enabled_now.push_back({devs[i], devs[j]});
                } else if (pe == cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                } else {
                    cudaGetLastError();
                    all_ok = false;
                    break;
                }
            }
        }
        if (!all_ok) {
            for (const auto& pr : enabled_now) {
                cudaSetDevice(pr.first);
                cudaDeviceDisablePeerAccess(pr.second);
            }
            cudaGetLastError();
            p2p_active = false;
        }
    }

    auto median_d = [](std::vector<double>& v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    // Enable P2P temporarily only if caller says P2P is active; never throw/abort on errors.
    constexpr int DEC_N = 6 * D;  // Representative speculative verify payload (18,432 floats = 36 KiB BF16)
    constexpr int DEC_N8 = DEC_N >> 3;
    constexpr int DEC_N4 = (MAXR * D + 3) / 4;
    constexpr int PF_ROWS = 4096;
    constexpr int PF_N = PF_ROWS * D;  // 12,582,912 floats = 48 MB FP32 / 24 MB BF16
    const int shard_n4 = (((PF_N >> 2) + ng - 1) / ng + 1) & ~1;
    const size_t shard_bytes = (size_t)shard_n4 * sizeof(float4);

    std::vector<cudaStream_t> sts(ng, nullptr);
    std::vector<float*> d_pf(ng, nullptr);
    std::vector<float4*> d_rtmp(ng, nullptr);
    std::vector<uint4*> d_par(ng, nullptr);
    std::vector<uint32_t*> d_pfl(ng, nullptr), d_gt(ng, nullptr), h_gt(ng, nullptr);
    std::vector<void*> h_stg(ng, nullptr);
    std::vector<cudaEvent_t> ev0(ng, nullptr), ev1(ng, nullptr);
    float4* h_dbuf = nullptr;
    uint32_t* h_dflg = nullptr;
    std::vector<float4*> d_dbuf(ng, nullptr);
    std::vector<uint32_t*> d_dflg(ng, nullptr);

    const size_t hbuf_b = (size_t)AR_SLOTS * ng * DEC_N4 * sizeof(float4);
    const size_t hflg_b = (size_t)AR_SLOTS * ng * AR_HFL_STRIDE * sizeof(uint32_t);
    const size_t par_b  = (size_t)AR_SLOTS * ng * ((MAXR * D + 7) / 8) * sizeof(uint4);
    const size_t paf_b  = (size_t)AR_SLOTS * 2 * ng * AR_HFL_STRIDE * sizeof(uint32_t);
    bool ok = (cudaHostAlloc((void**)&h_dbuf, hbuf_b, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
               cudaHostAlloc((void**)&h_dflg, hflg_b, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess);
    if (ok) {
        memset(h_dflg, 0, hflg_b);
        for (int r = 0; r < ng && ok; r++) {
            if (cudaSetDevice(devs[r]) != cudaSuccess ||
                cudaStreamCreateWithFlags(&sts[r], cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev0[r], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev1[r], cudaEventDisableTiming) != cudaSuccess ||
                cudaMalloc(&d_pf[r], (size_t)PF_N * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_rtmp[r], shard_bytes) != cudaSuccess ||
                cudaMalloc(&d_gt[r], sizeof(uint32_t)) != cudaSuccess ||
                cudaHostAlloc((void**)&h_gt[r], sizeof(uint32_t), cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(&h_stg[r], shard_bytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer((void**)&d_dbuf[r], h_dbuf, 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**)&d_dflg[r], h_dflg, 0) != cudaSuccess) {
                ok = false;
            } else {
                cudaMemsetAsync(d_pf[r], 0, (size_t)PF_N * sizeof(float), sts[r]);
                cudaMemsetAsync(d_gt[r], 0, sizeof(uint32_t), sts[r]);
                if (p2p_active) {
                    if (cudaMalloc(&d_par[r], par_b) != cudaSuccess ||
                        cudaMalloc(&d_pfl[r], paf_b) != cudaSuccess) {
                        ok = false;
                    } else {
                        cudaMemsetAsync(d_par[r], 0, par_b, sts[r]);
                        cudaMemsetAsync(d_pfl[r], 0, paf_b, sts[r]);
                    }
                }
            }
        }
    }

    auto sync_all = [&]() {
        for (int r = 0; r < ng; r++) { cudaSetDevice(devs[r]); cudaStreamSynchronize(sts[r]); }
    };

    if (ok) {
        sync_all();
        // ---- 1. DDR4-Contended Decode AR Benchmark (Host vs P2P PUSH vs P2P RSAG) ----
        const int n_burn = std::clamp(cpu_physical / 2, 4, 24);
        const size_t burn_mb = std::max<size_t>(256, (size_t)std::max(64, l3_effective_mib) * 2);
        const size_t burn_n = (burn_mb << 20) / sizeof(uint64_t);
        std::vector<uint64_t> burn_buf(burn_n, 0x55AA55AAULL);
        std::atomic<bool> burn_stop{false};
        std::atomic<uint64_t> burn_sink{0};
        std::vector<std::thread> burn_th;
        burn_th.reserve(n_burn);
        for (int t = 0; t < n_burn; t++) {
            burn_th.emplace_back([&, t]() {
                const size_t s0 = (burn_n * (size_t)t) / (size_t)n_burn;
                const size_t s1 = (burn_n * (size_t)(t + 1)) / (size_t)n_burn;
                uint64_t acc = 0;
                while (!burn_stop.load(std::memory_order_relaxed)) {
                    for (size_t i = s0; i < s1; i += 8) acc += burn_buf[i];
                }
                burn_sink.fetch_add(acc, std::memory_order_relaxed);
            });
        }

        P2pArPtrs ptrs{};
        for (int g = 0; g < ng; g++) { ptrs.rb[g] = d_par[g]; ptrs.fl[g] = d_pfl[g]; }
        const int dec_max_n8 = (MAXR * D + 7) / 8;

        auto bench_dec_mode = [&](int mode) -> double {
            constexpr int kIters = 32;
            std::vector<cudaGraph_t> gr(ng, nullptr);
            std::vector<cudaGraphExec_t> ge(ng, nullptr);
            bool gok = true;
            for (int r = 0; r < ng && gok; r++) {
                cudaSetDevice(devs[r]);
                if (cudaStreamBeginCapture(sts[r], cudaStreamCaptureModeThreadLocal) != cudaSuccess) { gok = false; break; }
                for (int it = 0; it < kIters; it++) {
                    if (mode == 0) {
                        k_hy4_ar_host_bf16x8_1b<1024><<<1, 1024, 0, sts[r]>>>(
                            reinterpret_cast<const float4*>(d_pf[r]), reinterpret_cast<float4*>(d_pf[r]),
                            DEC_N8, reinterpret_cast<uint4*>(d_dbuf[r]), d_dflg[r],
                            r, ng, DEC_N4, 0, 1u, d_gt[r], (uint32_t)it);
                    } else if (mode == 1) {
                        k_hy4_ar_p2p_bf16_push<1024, false><<<1, 1024, 0, sts[r]>>>(
                            reinterpret_cast<const float4*>(d_pf[r]), reinterpret_cast<float4*>(d_pf[r]),
                            DEC_N8, ptrs, r, ng, dec_max_n8, 0, 1u, d_gt[r], (uint32_t)it);
                    } else {
                        k_hy4_ar_p2p_bf16_rsag<512><<<1, 512, 0, sts[r]>>>(
                            reinterpret_cast<const float4*>(d_pf[r]), reinterpret_cast<float4*>(d_pf[r]),
                            DEC_N8, ptrs, r, ng, dec_max_n8, 0, 1u, d_gt[r], (uint32_t)it);
                    }
                }
                if (cudaStreamEndCapture(sts[r], &gr[r]) != cudaSuccess ||
                    cudaGraphInstantiate(&ge[r], gr[r], 0) != cudaSuccess) gok = false;
            }
            std::vector<double> us;
            if (gok) {
                auto run1 = [&](uint32_t bt) -> double {
                    for (int r = 0; r < ng; r++) {
                        cudaSetDevice(devs[r]);
                        *h_gt[r] = bt;
                        cudaMemcpyAsync(d_gt[r], h_gt[r], sizeof(uint32_t), cudaMemcpyHostToDevice, sts[r]);
                    }
                    sync_all();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < ng; r++) { cudaSetDevice(devs[r]); cudaGraphLaunch(ge[r], sts[r]); }
                    sync_all();
                    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                };
                uint32_t bt = 0x600001u + (uint32_t)mode * 1024u;
                run1(bt);
                for (int rep = 0; rep < 3; rep++) {
                    double d = run1(bt + (uint32_t)(rep + 1) * 64u);
                    if (d > 1.0) us.push_back(d / (double)kIters);
                }
            }
            for (int r = 0; r < ng; r++) {
                cudaSetDevice(devs[r]);
                if (ge[r]) cudaGraphExecDestroy(ge[r]);
                if (gr[r]) cudaGraphDestroy(gr[r]);
            }
            cudaGetLastError();
            return median_d(us);
        };

        out.dec_ar_host_us = bench_dec_mode(0);
        if (p2p_active) {
            out.dec_ar_p2p_push_us = bench_dec_mode(1);
            if (ng >= 3) out.dec_ar_p2p_rsag_us = bench_dec_mode(2);
        }
        burn_stop.store(true, std::memory_order_relaxed);
        for (auto& th : burn_th) th.join();
        (void)burn_sink.load(std::memory_order_relaxed);

        // ---- 2. Topology-Optimal Hamiltonian Ring Discovery for Prefill AR (SM-push vs DMA vs Host) ----
        auto measure_pf = [&](auto fn, int warmup, int reps) -> double {
            for (int w = 0; w < warmup; w++) fn();
            std::vector<double> us;
            for (int i = 0; i < reps; i++) {
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                const double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (dt > 1.0) us.push_back(dt);
            }
            return median_d(us);
        };

        if (p2p_active) {
            std::vector<std::vector<int>> cands;
            if (ng == 4) {
                cands = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 1, 3, 2}};
            } else {
                std::vector<int> id(ng);
                for (int r = 0; r < ng; r++) id[r] = r;
                cands.push_back(id);
                if (ng == 6) cands.push_back({0, 2, 4, 1, 3, 5});
                if (ng == 8) cands.push_back({0, 2, 4, 6, 1, 3, 5, 7});
            }
            const int nhops = 2 * (ng - 1);
            const int n8 = shard_n4 >> 1;
            const int nb_sm = std::min(64, std::max(1, (n8 + 255) / 256));
            double best_sm = 1e18, best_dma = 1e18;
            std::vector<int> best_ord = cands[0];
            for (const auto& ord : cands) {
                std::vector<int> nxt(ng), prv(ng);
                for (int k = 0; k < ng; k++) { nxt[ord[k]] = ord[(k + 1) % ng]; prv[ord[k]] = ord[(k + ng - 1) % ng]; }
                // SM-posted BF16x8 Ring (Hy4's actual zero-copy-engine prefill collective)
                const double u_sm = measure_pf([&]() {
                    for (int h = 0; h < nhops; h++) {
                        auto& ev_cur = (h & 1) ? ev1 : ev0;
                        auto& ev_prv = (h & 1) ? ev0 : ev1;
                        for (int r = 0; r < ng; r++) {
                            cudaSetDevice(devs[r]);
                            if (h > 0) cudaStreamWaitEvent(sts[r], ev_prv[prv[r]], 0);
                            k_hy4_p2p_push_bf16<<<nb_sm, 256, 0, sts[r]>>>(
                                reinterpret_cast<const float4*>(d_pf[r]), reinterpret_cast<uint4*>(d_rtmp[nxt[r]]), n8);
                            cudaEventRecord(ev_cur[r], sts[r]);
                        }
                    }
                    sync_all();
                }, 1, 4);
                // PeerDMA FP32 Ring comparison
                const double u_dma = measure_pf([&]() {
                    for (int h = 0; h < nhops; h++) {
                        auto& ev_cur = (h & 1) ? ev1 : ev0;
                        auto& ev_prv = (h & 1) ? ev0 : ev1;
                        for (int r = 0; r < ng; r++) {
                            cudaSetDevice(devs[r]);
                            if (h > 0) cudaStreamWaitEvent(sts[r], ev_prv[prv[r]], 0);
                            cudaMemcpyPeerAsync(d_rtmp[nxt[r]], devs[nxt[r]], d_pf[r], devs[r], shard_bytes, sts[r]);
                            cudaEventRecord(ev_cur[r], sts[r]);
                        }
                    }
                    sync_all();
                }, 1, 3);
                if (u_sm > 1.0 && u_sm < best_sm) { best_sm = u_sm; best_ord = ord; }
                if (u_dma > 1.0 && u_dma < best_dma) best_dma = u_dma;
            }
            if (best_sm < 1e17) out.pf_ar_sm_us = best_sm;
            if (best_dma < 1e17) out.pf_ar_dma_us = best_dma;
            out.best_ring_order = best_ord;
        }

        // Equivalent simultaneous R-way Host D2H + H2D for 4096*D FP32 slice
        out.pf_ar_host_us = measure_pf([&]() {
            for (int s = 0; s < ng; s++) {
                for (int r = 0; r < ng; r++) {
                    cudaSetDevice(devs[r]);
                    cudaMemcpyAsync(h_stg[r], d_pf[r], shard_bytes, cudaMemcpyDeviceToHost, sts[r]);
                    cudaMemcpyAsync(d_rtmp[r], h_stg[r], shard_bytes, cudaMemcpyHostToDevice, sts[r]);
                }
            }
            sync_all();
        }, 1, 3);
    }

    for (int r = 0; r < ng; r++) {
        cudaSetDevice(devs[r]);
        if (d_pf[r]) cudaFree(d_pf[r]);
        if (d_rtmp[r]) cudaFree(d_rtmp[r]);
        if (d_par[r]) cudaFree(d_par[r]);
        if (d_pfl[r]) cudaFree(d_pfl[r]);
        if (d_gt[r]) cudaFree(d_gt[r]);
        if (h_gt[r]) cudaFreeHost(h_gt[r]);
        if (h_stg[r]) cudaFreeHost(h_stg[r]);
        if (ev0[r]) cudaEventDestroy(ev0[r]);
        if (ev1[r]) cudaEventDestroy(ev1[r]);
        if (sts[r]) cudaStreamDestroy(sts[r]);
    }
    if (h_dbuf) cudaFreeHost(h_dbuf);
    if (h_dflg) cudaFreeHost(h_dflg);
    cudaSetDevice(devs[0]);
    cudaGetLastError();
}

}  // namespace hy4
