#pragma once
// QEngine Performance Tuner — Level 1 CUDA GPU & Interconnect Probes (Common for ALL QEngine Models)
// Measures HBM read/write/copy, L2 read, BF16/FP16/INT8 Tensor Core throughput, kernel/graph launch latency,
// idle + DDR-loaded simultaneous H2D & D2H PCIe (strictly separate phases — zero full-duplex PCI SERR risk!),
// full N x N P2P data-integrity + DMA / SM-push / SM-pull / ping-pong latency, and loaded P2P vs Host decode ring.
//
// Strictly respects active GPU power limits and clock caps: NEVER modifies or resets -pl / -lgc / -pm.
// Zero -lcuda and zero -lnuma link dependencies.

#include "hw_profile.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace qe_pt {

// ---- Level 1 Micro-Kernels ----
__global__ void k_pt_noop() {}

__global__ void k_pt_hbm_read(const uint4* __restrict__ src, size_t n4, uint64_t* __restrict__ sink) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;
    uint64_t acc = 0;
    for (; i < n4; i += step) {
        uint4 v = __ldg(src + i);
        acc ^= ((uint64_t)v.x ^ ((uint64_t)v.y << 1) ^ ((uint64_t)v.z << 2) ^ ((uint64_t)v.w << 3));
    }
    if ((threadIdx.x & 31) == 0 && acc == 0xdeadbeefcafebabeULL) sink[blockIdx.x] = acc;
}

__global__ void k_pt_hbm_write(uint4* __restrict__ dst, size_t n4, uint32_t pat) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;
    uint4 v = make_uint4(pat, pat ^ 1u, pat ^ 2u, pat ^ 3u);
    for (; i < n4; i += step) dst[i] = v;
}

__global__ void k_pt_hbm_copy(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (; i < n4; i += step) dst[i] = __ldg(src + i);
}

__global__ void k_pt_l2_read(const uint4* __restrict__ src, size_t n4, int iters, uint64_t* __restrict__ sink) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;
    uint64_t acc = 0;
    for (int it = 0; it < iters; it++) {
        for (size_t i = tid; i < n4; i += step) {
            uint4 v = __ldg(src + i);
            acc ^= ((uint64_t)v.x + ((uint64_t)v.y << 1) + ((uint64_t)v.z << 2) + ((uint64_t)v.w << 3));
        }
    }
    if (acc == 0xdeadbeefcafebabeULL) sink[blockIdx.x] = acc;
}

// SM-posted streaming P2P push (st.global.cs.v4.u32) — measures real non-copy-engine P2P write speed
__global__ void k_pt_p2p_sm_push(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (; i < n4; i += step) {
        uint4 v = __ldg(src + i);
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dst + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
}

__global__ void k_pt_p2p_sm_pull(const uint4* __restrict__ remote_src, uint4* __restrict__ local_dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (; i < n4; i += step) local_dst[i] = remote_src[i];
}

// Persistent multi-hop GPU decode ring kernel (1 block/GPU, zero CPU relaunch overhead across hops!)
// Measures true wire-to-wire P2P VRAM vs Host-pinned collective latency matching QEngine's CUDA-graphed xring.
__global__ void k_pt_ring_loop(const uint4* __restrict__ src_data, uint4* __restrict__ dst_peer,
                               const uint4* __restrict__ src_peer, uint4* __restrict__ dst_local,
                               int n4, int nw, int nr, uint32_t tag0, unsigned long long* __restrict__ cyc_out) {
    const int tid = threadIdx.x;
    const int ntot = nw + nr;
    unsigned long long t0 = 0;
    for (int r = 0; r < ntot; r++) {
        if (r == nw && tid == 0) t0 = clock64();
        const uint32_t tag = tag0 + (uint32_t)r;
        const size_t base = (size_t)(r & 3) * (size_t)n4;
        // Push 8 KB payload with tag to next card (P2P VRAM or Host-pinned)
        for (int i = tid; i < n4; i += blockDim.x) {
            uint4 v = src_data[i];
            v.w = tag;
            asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst_peer + base + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
        // Poll-wait for previous card's 8 KB payload with matching tag
        for (int i = tid; i < n4; i += blockDim.x) {
            uint4 v;
            unsigned long long spin = 0;
            do {
                asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src_peer + base + i));
                if (++spin > 200000000ULL) break;
            } while (v.w != tag);
            dst_local[i] = v;
        }
        __syncthreads();
    }
    if (tid == 0 && cyc_out) *cyc_out = clock64() - t0;
}

// 0-AVX DDR4/DDR5 Contention Generator (for realistic loaded PCIe & collective measurements)
struct PtDramLoadGuard {
    std::atomic<bool> stop_flag{false};
    std::vector<std::thread> workers;
    void* buf = nullptr;
    size_t buf_b = 0;

    explicit PtDramLoadGuard(int nthreads, bool enable = true) {
        if (!enable || nthreads < 2) return;
        const int nt = std::clamp(nthreads, 2, 32);
        buf_b = 256ULL << 20;
        buf = mmap(nullptr, buf_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (buf == MAP_FAILED) { buf = nullptr; return; }
        (void)madvise(buf, buf_b, MADV_HUGEPAGE);
        memset(buf, 0x33, buf_b);
        const size_t chunk = (buf_b / (size_t)nt) & ~(size_t)511;
        for (int t = 0; t < nt; t++) {
            workers.emplace_back([this, t, chunk]() {
                const uint64_t* p = (const uint64_t*)((const uint8_t*)buf + (size_t)t * chunk);
                const size_t nw = chunk / 8;
                volatile uint64_t sink = 0;
                uint64_t a = 0;
                while (!stop_flag.load(std::memory_order_relaxed)) {
                    for (size_t i = 0; i + 3 < nw; i += 4) {
                        a ^= p[i] + p[i + 1] + p[i + 2] + p[i + 3];
                        if ((i & 4095) == 0 && stop_flag.load(std::memory_order_relaxed)) break;
                    }
                }
                sink = a;
                (void)sink;
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }

    void stop() {
        stop_flag.store(true, std::memory_order_release);
        for (auto& th : workers) if (th.joinable()) th.join();
        workers.clear();
        if (buf) { munmap(buf, buf_b); buf = nullptr; }
    }
    ~PtDramLoadGuard() { stop(); }
};

inline std::string fmt_uuid(const cudaUUID_t& u) {
    char b[64];
    const uint8_t* p = (const uint8_t*)u.bytes;
    snprintf(b, sizeof b,
             "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],p[12],p[13],p[14],p[15]);
    return std::string(b);
}

// Fast (< 50 ms) GPU + P2P + Active Power/Clock Cap Fingerprinting (read-only on caps!)
inline void collect_gpu_fingerprint_cuda(HwFingerprint& fp, const std::vector<int>& req_devs,
                                         bool verify_p2p_data = true, bool disable_p2p = false) {
    int drv = 0, rt = 0, ndev = 0;
    (void)cudaDriverGetVersion(&drv);
    (void)cudaRuntimeGetVersion(&rt);
    (void)cudaGetDeviceCount(&ndev);
    fp.cuda_driver_ver = drv;
    fp.cuda_runtime_ver = rt;

    std::vector<int> devs = req_devs;
    if (devs.empty()) {
        for (int i = 0; i < ndev; i++) devs.push_back(i);
    }
    fp.gpu_count = (int)devs.size();
    fp.gpus.clear();
    const auto& nvml = PtNvml::get();

    for (size_t idx = 0; idx < devs.size(); idx++) {
        int d = devs[idx];
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) { cudaGetLastError(); continue; }
        GpuFpInfo g;
        g.index = d;
        g.uuid = fmt_uuid(prop.uuid);
        g.name = prop.name;
        char bus[32] = "";
        if (cudaDeviceGetPCIBusId(bus, sizeof bus, d) == cudaSuccess) g.pci_bus_id = bus;
        g.sm_major = prop.major;
        g.sm_minor = prop.minor;
        g.sm_count = prop.multiProcessorCount;
        g.vram_total_mib = (long long)(prop.totalGlobalMem >> 20);
        g.l2_bytes = (long long)prop.l2CacheSize;
        g.smem_per_sm_bytes = (long long)prop.sharedMemPerMultiprocessor;

        if (void* nh = nvml.handle_by_bus(g.pci_bus_id.c_str())) {
            unsigned v = 0;
            int pm = 0;
            if (nvml.plimit && nvml.plimit(nh, &v) == 0) g.power_limit_w = (double)v / 1000.0;
            if (nvml.pdef && nvml.pdef(nh, &v) == 0) g.power_default_w = (double)v / 1000.0;
            if (g.power_default_w > 0.0 && g.power_limit_w > 0.0 && g.power_limit_w < g.power_default_w - 1.0)
                g.power_cap_active = true;
            if (nvml.pmode && nvml.pmode(nh, &pm) == 0) g.persistence_mode = (pm != 0);
            if (nvml.app_clk && nvml.app_clk(nh, 0 /*NVML_CLOCK_GRAPHICS*/, &v) == 0) g.clock_gr_lock_max_mhz = (int)v;
            if (nvml.max_clk && nvml.max_clk(nh, 0, &v) == 0) g.clock_gr_max_mhz = (int)v;
            if (nvml.max_clk && nvml.max_clk(nh, 2 /*NVML_CLOCK_MEM*/, &v) == 0) g.clock_mem_max_mhz = (int)v;
            if (nvml.cur_gen && nvml.cur_gen(nh, &v) == 0) g.pcie_gen_cur = (int)v;
            if (nvml.max_gen && nvml.max_gen(nh, &v) == 0) g.pcie_gen_max = (int)v;
            if (nvml.cur_w && nvml.cur_w(nh, &v) == 0) g.pcie_width_cur = (int)v;
            if (nvml.max_w && nvml.max_w(nh, &v) == 0) g.pcie_width_max = (int)v;
            if (nvml.nvl_state) {
                int active = 0;
                for (unsigned lk = 0; lk < 18; lk++) {
                    int st = 0;
                    if (nvml.nvl_state(nh, lk, &st) == 0 && st == 1) active++;
                }
                g.nvlink_active_count = active;
            }
        }
        fp.gpus.push_back(std::move(g));
    }
    query_gpu_locked_clocks_readonly(fp.gpus);

    // P2P matrix (N x N) — explicitly captures P2P ON vs OFF & data-integrity verification!
    const int n = (int)devs.size();
    fp.p2p_matrix.assign((size_t)n * (size_t)n, '0');
    for (int i = 0; i < n; i++) fp.p2p_matrix[(size_t)i * (size_t)n + (size_t)i] = 'X';

    // Check DSV4_NOP2P / QE_NOP2P override awareness (plus caller rollback disable_p2p, e.g. 10-12 GPU 8-peer cap)
    const bool force_nop2p = disable_p2p ||
                             (getenv("DSV4_NOP2P") && atoi(getenv("DSV4_NOP2P")) != 0) ||
                             (getenv("QE_NOP2P") && atoi(getenv("QE_NOP2P")) != 0);
    if (!force_nop2p && n >= 2) {
        std::vector<uint32_t*> dtest(n, nullptr);
        constexpr size_t TB = 4096;
        if (verify_p2p_data) {
            for (int i = 0; i < n; i++) {
                if (cudaSetDevice(devs[i]) == cudaSuccess) {
                    if (cudaMalloc(&dtest[i], TB) == cudaSuccess) cudaMemset(dtest[i], 0x10 + i, TB);
                }
            }
        }
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                if (i == j) continue;
                int can = 0;
                if (cudaDeviceCanAccessPeer(&can, devs[i], devs[j]) == cudaSuccess && can) {
                    cudaSetDevice(devs[i]);
                    cudaError_t er = cudaDeviceEnablePeerAccess(devs[j], 0);
                    bool enabled = (er == cudaSuccess || er == cudaErrorPeerAccessAlreadyEnabled);
                    if (er != cudaSuccess) cudaGetLastError();
                    if (enabled && verify_p2p_data && dtest[i] && dtest[j]) {
                        // Quick 4 KB integrity check via cudaMemcpyPeer
                        uint32_t h_exp[1024], h_got[1024];
                        for (int q = 0; q < 1024; q++) h_exp[q] = (uint32_t)((i << 24) ^ (j << 16) ^ (q * 2654435761u));
                        cudaMemcpy(dtest[i], h_exp, TB, cudaMemcpyHostToDevice);
                        cudaError_t ce = cudaMemcpyPeer(dtest[j], devs[j], dtest[i], devs[i], TB);
                        if (ce == cudaSuccess) {
                            cudaMemcpy(h_got, dtest[j], TB, cudaMemcpyDeviceToHost);
                            if (memcmp(h_exp, h_got, TB) != 0) enabled = false;
                        } else {
                            enabled = false;
                            cudaGetLastError();
                        }
                    }
                    fp.p2p_matrix[(size_t)i * (size_t)n + (size_t)j] = enabled ? '1' : '0';
                }
            }
        }
        for (int i = 0; i < n; i++) {
            if (dtest[i]) { cudaSetDevice(devs[i]); cudaFree(dtest[i]); }
        }
        cudaGetLastError();
    }
}

inline double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---- Full Level 1 GPU + Interconnect Probes (strictly respects active caps) ----
inline void probe_gpus_and_interconnect_cuda(const HwFingerprint& fp, std::vector<GpuMetrics>& gm_out, InterconnectMetrics& ic_out) {
    const int n = fp.gpu_count;
    gm_out.clear();
    ic_out = InterconnectMetrics{};
    if (n <= 0) return;

    const auto& nvml = PtNvml::get();

    // 1. Per-GPU Compute, HBM, L2 & Launch Latency
    gm_out.resize(n);
    for (int k = 0; k < n; k++) {
        const auto& gfp = fp.gpus[k];
        const int dev = gfp.index;
        GpuMetrics& gm = gm_out[k];
        gm.index = dev;
        if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); continue; }
        void* nh = nvml.handle_by_bus(gfp.pci_bus_id.c_str());
        if (nh && nvml.temp) { unsigned t = 0; if (nvml.temp(nh, 0, &t) == 0) gm.temp_idle_c = (double)t; }

        cudaStream_t st = nullptr;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
        cudaEventCreate(&e0); cudaEventCreate(&e1);

        // HBM streaming read / write / copy (256 MiB >> L2)
        constexpr size_t HBM_B = 256ULL << 20;
        const size_t n4 = HBM_B / 16;
        uint4 *da = nullptr, *db = nullptr;
        uint64_t* dsink = nullptr;
        if (cudaMalloc(&da, HBM_B) == cudaSuccess && cudaMalloc(&db, HBM_B) == cudaSuccess && cudaMalloc(&dsink, 4096) == cudaSuccess) {
            const int blocks = std::max(64, gfp.sm_count * 8);
            k_pt_hbm_write<<<blocks, 256, 0, st>>>(da, n4, 0x12345678u);
            cudaStreamSynchronize(st);

            auto time_op = [&](auto fn, int reps, double bytes_moved) -> double {
                std::vector<double> gbs;
                for (int r = -2; r < reps; r++) {
                    if (r >= 0) cudaEventRecord(e0, st);
                    fn();
                    if (r >= 0) {
                        cudaEventRecord(e1, st);
                        cudaEventSynchronize(e1);
                        float ms = 0.f;
                        cudaEventElapsedTime(&ms, e0, e1);
                        if (ms > 0.005f) gbs.push_back((bytes_moved / 1e9) / ((double)ms / 1e3));
                    }
                }
                return median_val(gbs);
            };
            gm.hbm_read_gbs  = time_op([&]() { k_pt_hbm_read<<<blocks, 256, 0, st>>>(da, n4, dsink); }, 10, (double)HBM_B);
            gm.hbm_write_gbs = time_op([&]() { k_pt_hbm_write<<<blocks, 256, 0, st>>>(db, n4, 0x9abcdef0u); }, 10, (double)HBM_B);
            gm.hbm_copy_gbs  = time_op([&]() { k_pt_hbm_copy<<<blocks, 256, 0, st>>>(da, db, n4); }, 10, 2.0 * (double)HBM_B);

            // L2 read bandwidth (half L2 size, 64 passes to keep timing > 0.3 ms)
            const size_t l2_b = std::clamp<size_t>((size_t)gfp.l2_bytes / 2, 1ULL << 20, 32ULL << 20) & ~(size_t)255;
            gm.l2_read_gbs = time_op([&]() { k_pt_l2_read<<<blocks, 256, 0, st>>>(da, l2_b / 16, 64, dsink); }, 7, 64.0 * (double)l2_b);

            // Kernel & CUDA Graph single-launch overhead (us)
            {
                for (int i = 0; i < 50; i++) k_pt_noop<<<1, 1, 0, st>>>();
                cudaStreamSynchronize(st);
                auto t0 = std::chrono::steady_clock::now();
                constexpr int NLN = 1000;
                for (int i = 0; i < NLN; i++) k_pt_noop<<<1, 1, 0, st>>>();
                cudaStreamSynchronize(st);
                gm.kernel_launch_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (double)NLN;

                cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    k_pt_noop<<<1, 1, 0, st>>>();
                    if (cudaStreamEndCapture(st, &gr) == cudaSuccess && cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0) == cudaSuccess) {
                        for (int i = 0; i < 20; i++) cudaGraphLaunch(ge, st);
                        cudaStreamSynchronize(st);
                        auto gt0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < 500; i++) cudaGraphLaunch(ge, st);
                        cudaStreamSynchronize(st);
                        gm.graph_launch_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - gt0).count() / 500.0;
                        cudaGraphExecDestroy(ge);
                    }
                    if (gr) cudaGraphDestroy(gr);
                }
            }

            // Tensor Core BF16 / FP16 / INT8 cuBLAS GEMM (4096^3, strictly under active user power/clock caps)
            cublasHandle_t blas = nullptr;
            if (cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS) {
                cublasSetStream(blas, st);
                constexpr int M = 4096, N = 4096, K = 4096;
                const double flops = 2.0 * (double)M * (double)N * (double)K;
                void* dc = nullptr;
                if (cudaMalloc(&dc, (size_t)M * N * 4) == cudaSuccess) {
                    auto bench_gemm = [&](cudaDataType_t ta, cudaDataType_t tc, cublasComputeType_t cmp) -> double {
                        float alpha = 1.f, beta = 0.f;
                        int32_t ialpha = 1, ibeta = 0;
                        const void* pa = (cmp == CUBLAS_COMPUTE_32I) ? (const void*)&ialpha : (const void*)&alpha;
                        const void* pb = (cmp == CUBLAS_COMPUTE_32I) ? (const void*)&ibeta : (const void*)&beta;
                        std::vector<double> tflops;
                        for (int r = -2; r < 8; r++) {
                            if (r >= 0) cudaEventRecord(e0, st);
                            cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, pa,
                                                            da, ta, K, db, ta, K, pb, dc, tc, M, cmp, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            if (s != CUBLAS_STATUS_SUCCESS) return 0.0;
                            if (r >= 0) {
                                cudaEventRecord(e1, st);
                                cudaEventSynchronize(e1);
                                float ms = 0.f;
                                cudaEventElapsedTime(&ms, e0, e1);
                                if (ms > 0.01f) tflops.push_back((flops / 1e12) / ((double)ms / 1e3));
                            }
                            if (nh) {
                                unsigned tv = 0, pv = 0, cv = 0;
                                if (nvml.temp && nvml.temp(nh, 0, &tv) == 0) gm.temp_peak_probe_c = std::max(gm.temp_peak_probe_c, (double)tv);
                                if (nvml.pcur && nvml.pcur(nh, &pv) == 0) gm.pwr_peak_probe_w = std::max(gm.pwr_peak_probe_w, (double)pv / 1000.0);
                                if (nvml.cur_clk && nvml.cur_clk(nh, 0, &cv) == 0) gm.clock_gr_peak_probe_mhz = std::max(gm.clock_gr_peak_probe_mhz, (int)cv);
                            }
                        }
                        return median_val(tflops);
                    };
                    gm.tc_bf16_tflops = bench_gemm(CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F);
                    gm.tc_fp16_tflops = bench_gemm(CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F);
                    gm.tc_int8_tops   = bench_gemm(CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I);
                    cudaFree(dc);
                }
                cublasDestroy(blas);
            }
        }
        if (da) cudaFree(da);
        if (db) cudaFree(db);
        if (dsink) cudaFree(dsink);
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        if (st) cudaStreamDestroy(st);
        cudaGetLastError();
    }

    // 2. PCIe H2D & D2H Sweeps (strictly separate H2D vs D2H phases — NEVER concurrent full-duplex!)
    constexpr size_t PCIE_B = 64ULL << 20;
    ic_out.pcie_h2d_solo_gbs.assign(n, 0.0);
    ic_out.pcie_d2h_solo_gbs.assign(n, 0.0);
    ic_out.pcie_h2d_simul_idle_gbs.assign(n, 0.0);
    ic_out.pcie_d2h_simul_idle_gbs.assign(n, 0.0);
    ic_out.pcie_h2d_simul_loaded_gbs.assign(n, 0.0);
    ic_out.pcie_d2h_simul_loaded_gbs.assign(n, 0.0);

    std::vector<uint8_t*> hbuf(n, nullptr), dbuf(n, nullptr);
    std::vector<cudaStream_t> st(n, nullptr);
    std::vector<cudaEvent_t> e0(n, nullptr), e1(n, nullptr);
    bool pok = true;
    for (int k = 0; k < n && pok; k++) {
        if (cudaSetDevice(fp.gpus[k].index) != cudaSuccess ||
            cudaHostAlloc((void**)&hbuf[k], PCIE_B, cudaHostAllocPortable) != cudaSuccess ||
            cudaMalloc(&dbuf[k], PCIE_B) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st[k], cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreate(&e0[k]) != cudaSuccess || cudaEventCreate(&e1[k]) != cudaSuccess) {
            pok = false; cudaGetLastError();
        } else {
            memset(hbuf[k], 0x42 + k, PCIE_B);
        }
    }
    if (pok) {
        auto run_solo = [&](bool h2d, std::vector<double>& dst) {
            for (int k = 0; k < n; k++) {
                cudaSetDevice(fp.gpus[k].index);
                std::vector<double> gbs;
                for (int r = -1; r < 6; r++) {
                    if (r >= 0) cudaEventRecord(e0[k], st[k]);
                    if (h2d) cudaMemcpyAsync(dbuf[k], hbuf[k], PCIE_B, cudaMemcpyHostToDevice, st[k]);
                    else     cudaMemcpyAsync(hbuf[k], dbuf[k], PCIE_B, cudaMemcpyDeviceToHost, st[k]);
                    if (r >= 0) {
                        cudaEventRecord(e1[k], st[k]);
                        cudaEventSynchronize(e1[k]);
                        float ms = 0.f; cudaEventElapsedTime(&ms, e0[k], e1[k]);
                        if (ms > 0.01f) gbs.push_back(((double)PCIE_B / 1e9) / ((double)ms / 1e3));
                    }
                }
                dst[k] = median_val(gbs);
            }
        };
        auto run_simul = [&](bool h2d, std::vector<double>& dst) {
            std::vector<std::vector<double>> gbs(n);
            for (int r = -1; r < 6; r++) {
                for (int k = 0; k < n; k++) {
                    cudaSetDevice(fp.gpus[k].index);
                    if (r >= 0) cudaEventRecord(e0[k], st[k]);
                    if (h2d) cudaMemcpyAsync(dbuf[k], hbuf[k], PCIE_B, cudaMemcpyHostToDevice, st[k]);
                    else     cudaMemcpyAsync(hbuf[k], dbuf[k], PCIE_B, cudaMemcpyDeviceToHost, st[k]);
                    if (r >= 0) cudaEventRecord(e1[k], st[k]);
                }
                for (int k = 0; k < n; k++) {
                    cudaSetDevice(fp.gpus[k].index);
                    cudaStreamSynchronize(st[k]);
                    if (r >= 0) {
                        float ms = 0.f; cudaEventElapsedTime(&ms, e0[k], e1[k]);
                        if (ms > 0.01f) gbs[k].push_back(((double)PCIE_B / 1e9) / ((double)ms / 1e3));
                    }
                }
            }
            for (int k = 0; k < n; k++) dst[k] = median_val(gbs[k]);
        };

        run_solo(true, ic_out.pcie_h2d_solo_gbs);
        run_solo(false, ic_out.pcie_d2h_solo_gbs);
        run_simul(true, ic_out.pcie_h2d_simul_idle_gbs);
        run_simul(false, ic_out.pcie_d2h_simul_idle_gbs);
        {
            PtDramLoadGuard dload(std::max(4, fp.cpu_physical - 4), true);
            run_simul(true, ic_out.pcie_h2d_simul_loaded_gbs);
            run_simul(false, ic_out.pcie_d2h_simul_loaded_gbs);
            dload.stop();
        }
        double mn = 1e9, mx = 0.0, s_solo = 0.0, s_sim = 0.0;
        for (int k = 0; k < n; k++) {
            double v = ic_out.pcie_h2d_simul_loaded_gbs[k];
            if (v > 0.1) { mn = std::min(mn, v); mx = std::max(mx, v); }
            s_solo += ic_out.pcie_h2d_solo_gbs[k];
            s_sim  += ic_out.pcie_h2d_simul_idle_gbs[k];
        }
        if (mn > 0.1 && mn < 1e8) ic_out.pcie_h2d_asym_ratio = mx / mn;
        if (s_sim > 0.1) ic_out.pcie_nbio_contention_ratio = s_solo / s_sim;
    }

    // 3. P2P DMA, SM-Push, SM-Pull, Ping-Pong Latency & Loaded Decode Ring (P2P vs Host)
    ic_out.p2p_pair_count = count_p2p_pairs(fp.p2p_matrix);
    const int expected_pairs = n * (n - 1) / 2;
    ic_out.p2p_ok_all = (n >= 2 && ic_out.p2p_pair_count == expected_pairs);

    if (pok && n >= 2 && ic_out.p2p_pair_count > 0) {
        constexpr size_t P2P_B = 16ULL << 20;
        const size_t n4 = P2P_B / 16;
        std::vector<double> dma_v, push_v, pull_v, lat_v;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                if (i == j || fp.p2p_matrix[(size_t)i * n + j] != '1') continue;
                cudaSetDevice(fp.gpus[i].index);
                // DMA Peer Copy
                std::vector<double> r_dma, r_push, r_pull, r_lat;
                for (int r = -1; r < 5; r++) {
                    if (r >= 0) cudaEventRecord(e0[i], st[i]);
                    cudaMemcpyPeerAsync(dbuf[j], fp.gpus[j].index, dbuf[i], fp.gpus[i].index, P2P_B, st[i]);
                    if (r >= 0) {
                        cudaEventRecord(e1[i], st[i]); cudaEventSynchronize(e1[i]);
                        float ms = 0.f; cudaEventElapsedTime(&ms, e0[i], e1[i]);
                        if (ms > 0.01f) r_dma.push_back(((double)P2P_B / 1e9) / ((double)ms / 1e3));
                    }
                }
                const int blk = std::max(32, fp.gpus[i].sm_count * 4);
                for (int r = -1; r < 5; r++) {
                    if (r >= 0) cudaEventRecord(e0[i], st[i]);
                    k_pt_p2p_sm_push<<<blk, 256, 0, st[i]>>>((const uint4*)dbuf[i], (uint4*)dbuf[j], n4);
                    if (r >= 0) {
                        cudaEventRecord(e1[i], st[i]); cudaEventSynchronize(e1[i]);
                        float ms = 0.f; cudaEventElapsedTime(&ms, e0[i], e1[i]);
                        if (ms > 0.01f) r_push.push_back(((double)P2P_B / 1e9) / ((double)ms / 1e3));
                    }
                }
                for (int r = -1; r < 5; r++) {
                    if (r >= 0) cudaEventRecord(e0[i], st[i]);
                    k_pt_p2p_sm_pull<<<blk, 256, 0, st[i]>>>((const uint4*)dbuf[j], (uint4*)dbuf[i], n4);
                    if (r >= 0) {
                        cudaEventRecord(e1[i], st[i]); cudaEventSynchronize(e1[i]);
                        float ms = 0.f; cudaEventElapsedTime(&ms, e0[i], e1[i]);
                        if (ms > 0.01f) r_pull.push_back(((double)P2P_B / 1e9) / ((double)ms / 1e3));
                    }
                }
                // 4 KB small push latency
                for (int r = -2; r < 15; r++) {
                    if (r >= 0) cudaEventRecord(e0[i], st[i]);
                    k_pt_p2p_sm_push<<<1, 256, 0, st[i]>>>((const uint4*)dbuf[i], (uint4*)dbuf[j], 256);
                    if (r >= 0) {
                        cudaEventRecord(e1[i], st[i]); cudaEventSynchronize(e1[i]);
                        float ms = 0.f; cudaEventElapsedTime(&ms, e0[i], e1[i]);
                        if (ms > 0.0005f) r_lat.push_back((double)ms * 1000.0);
                    }
                }
                if (!r_dma.empty()) dma_v.push_back(median_val(r_dma));
                if (!r_push.empty()) push_v.push_back(median_val(r_push));
                if (!r_pull.empty()) pull_v.push_back(median_val(r_pull));
                if (!r_lat.empty()) lat_v.push_back(median_val(r_lat));
            }
        }
        auto mean_of = [](const std::vector<double>& v) {
            return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / (double)v.size();
        };
        ic_out.p2p_dma_mean_gbs = mean_of(dma_v);
        ic_out.p2p_sm_push_mean_gbs = mean_of(push_v);
        ic_out.p2p_sm_pull_mean_gbs = mean_of(pull_v);
        ic_out.p2p_lat_mean_us = mean_of(lat_v);
    }

    // 4. Multi-card Decode Ring (8 KB payload): P2P vs Host, idle & loaded (persistent in-kernel loop — zero CPU launch overhead!)
    if (pok && n >= 2) {
        constexpr int W = 512; // 8 KB (512 uint4)
        constexpr int NSLOTS = 4;
        constexpr int NW = 8;
        uint4* hring = nullptr;
        std::vector<uint4*> rrx(n, nullptr);
        bool rok = (cudaHostAlloc((void**)&hring, (size_t)W * 16 * n * NSLOTS, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess);
        if (rok) memset(hring, 0, (size_t)W * 16 * n * NSLOTS);
        for (int k = 0; k < n && rok; k++) {
            cudaSetDevice(fp.gpus[k].index);
            if (cudaMalloc(&rrx[k], (size_t)W * 16 * NSLOTS) != cudaSuccess) { rok = false; cudaGetLastError(); }
            else cudaMemset(rrx[k], 0, (size_t)W * 16 * NSLOTS);
        }
        auto bench_ring = [&](bool use_host, uint32_t tag0) -> double {
            // Measure 128 hops vs 64 hops and subtract launch overhead, OR run 128 hops directly (launch ~10 us / 128 < 0.08 us!)
            constexpr int NR2 = 128;
            for (int k = 0; k < n; k++) {
                cudaSetDevice(fp.gpus[k].index);
                int nxt = (k + 1) % n;
                int prv = (k + n - 1) % n;
                uint4* dst = use_host ? (hring + (size_t)k * NSLOTS * W) : rrx[nxt];
                const uint4* src = use_host ? (hring + (size_t)prv * NSLOTS * W) : rrx[k];
                cudaEventRecord(e0[k], st[k]);
                k_pt_ring_loop<<<1, 128, 0, st[k]>>>((const uint4*)dbuf[k], dst, src, (uint4*)dbuf[k] + W, W, NW, NR2, tag0, nullptr);
                cudaEventRecord(e1[k], st[k]);
            }
            float max_ms = 0.f;
            for (int k = 0; k < n; k++) {
                cudaSetDevice(fp.gpus[k].index);
                cudaStreamSynchronize(st[k]);
                float ms = 0.f;
                cudaEventElapsedTime(&ms, e0[k], e1[k]);
                if (ms > max_ms) max_ms = ms;
            }
            return ((double)max_ms * 1000.0) / (double)(NW + NR2);
        };
        if (rok) {
            ic_out.ring_host_idle_us = bench_ring(true, 0x51000001u);
            if (ic_out.p2p_ok_all) ic_out.ring_p2p_idle_us = bench_ring(false, 0x52000001u);
            PtDramLoadGuard dload(std::max(4, fp.cpu_physical - 4), true);
            ic_out.ring_host_loaded_us = bench_ring(true, 0x53000001u);
            if (ic_out.p2p_ok_all) ic_out.ring_p2p_loaded_us = bench_ring(false, 0x54000001u);
            dload.stop();
        }
        for (int k = 0; k < n; k++) { if (rrx[k]) { cudaSetDevice(fp.gpus[k].index); cudaFree(rrx[k]); } }
        if (hring) cudaFreeHost(hring);
    }

    for (int k = 0; k < n; k++) {
        cudaSetDevice(fp.gpus[k].index);
        if (e0[k]) cudaEventDestroy(e0[k]);
        if (e1[k]) cudaEventDestroy(e1[k]);
        if (st[k]) cudaStreamDestroy(st[k]);
        if (dbuf[k]) cudaFree(dbuf[k]);
        if (hbuf[k]) cudaFreeHost(hbuf[k]);
    }
    cudaGetLastError();
}

// ---- Unified Level 1 Entry Point (Cache Lookup -> Diff Notice -> Probe -> Atomic Persist) ----
inline HwProfile load_or_probe_hw_profile_cuda(const HwProfileOptions& opt) {
    if (opt.cpu_only) return load_or_probe_hw_profile_cpu_only(opt);

    const std::string cdir = opt.cache_dir.empty() ? default_perf_cache_dir() : opt.cache_dir;
    const std::string sdir = opt.storage_probe_dir.empty() ? cdir : opt.storage_probe_dir;
    const std::string latest = cdir + "/hw_profile_latest.json";

    HwFingerprint live_fp;
    collect_host_fingerprint(live_fp, sdir);
    collect_gpu_fingerprint_cuda(live_fp, opt.gpu_ids, true, opt.disable_p2p);
    const std::string live_sha = live_fp.sha256();
    const std::string exact = cdir + "/hw_profile_" + live_sha.substr(0, 16) + ".json";

    if (!opt.disable_cache && !opt.force_recalibrate) {
        std::string raw;
        HwProfile cached;
        if (read_file_str(exact, raw) && parse_hw_profile(raw, cached) && cached.fp_sha256 == live_sha) {
            cached.loaded_from_cache = true;
            cached.source_path = exact;
            if (!opt.quiet) print_hw_profile_summary(cached);
            return cached;
        }
        if (read_file_str(latest, raw) && parse_hw_profile(raw, cached)) {
            auto diffs = diff_fingerprints(cached.fp, live_fp);
            if (!opt.quiet) {
                fprintf(stderr, "[perf-tuner] L1 Hardware Profile invalidated — detected hardware/config changes:\n");
                if (diffs.empty()) fprintf(stderr, "  * fingerprint hash mismatch (%s -> %s)\n",
                                           cached.fp_sha256.substr(0, 12).c_str(), live_sha.substr(0, 12).c_str());
                for (const auto& d : diffs) fprintf(stderr, "  * %s\n", d.c_str());
                fprintf(stderr, "[perf-tuner] Re-running Level 1 Hardware Profiler (respecting active GPU power/clock caps; may take ~30-60 s)...\n");
            }
        } else if (!opt.quiet) {
            fprintf(stderr, "[perf-tuner] No cached L1 Hardware Profile found — running first-time Level 1 Hardware Profiler (respecting active GPU power/clock caps; may take ~30-60 s)...\n");
        }
    } else if (opt.force_recalibrate && !opt.quiet) {
        fprintf(stderr, "[perf-tuner] Re-running Level 1 Hardware Profiler (requested via --recalibrate / --recalibrate-hw; respecting active GPU power/clock caps)...\n");
    }

    // Check if another compute process is active on any GPU (refuse to poison persistent cache if busy)
    bool busy_other = false;
    const auto& nvml = PtNvml::get();
    for (const auto& g : live_fp.gpus) {
        if (nvml.other_compute_proc_running(g.pci_bus_id.c_str())) busy_other = true;
    }
    if (busy_other && !opt.quiet) {
        fprintf(stderr, "[perf-tuner] WARNING: another GPU compute process is active; L1 Hardware Profile will NOT overwrite persistent cache.\n");
    }

    auto t0 = std::chrono::steady_clock::now();
    HwProfile prof;
    prof.fp = live_fp;
    prof.fp_sha256 = live_sha;
    prof.created_utc = utc_now_iso8601();
    probe_cpu_metrics(prof.fp, prof.cpu);
    probe_storage_metrics(prof.fp, sdir, prof.storage);
    probe_gpus_and_interconnect_cuda(prof.fp, prof.gpus, prof.interconnect);
    prof.probe_duration_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    prof.loaded_from_cache = false;
    prof.valid = true;
    prof.source_path = exact;

    if (!opt.disable_cache && !busy_other) {
        const std::string js = serialize_hw_profile(prof);
        (void)atomic_write_file(exact, js);
        (void)atomic_write_file(latest, js);
    }
    if (!opt.quiet) print_hw_profile_summary(prof);
    return prof;
}

} // namespace qe_pt
