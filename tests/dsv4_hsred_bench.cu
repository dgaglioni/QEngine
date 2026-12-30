// P2-3.3 Microbenchmark: 4-card disjoint-thirds hsred P2P combine (current peer-read vs SM-posted peer-write FP32 & BF16)
// Evaluates exact DSV4.1 prefill partial-sum sizes: n = 4096, 10240, 16384, D = 5120 on 4 GPUs.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int D = 5120;
constexpr int NC = 4;

__global__ void k_add4(float4* __restrict__ a, const float4* __restrict__ b, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 x = a[i], y = b[i];
        x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
        a[i] = x;
    }
}

// SM-posted peer write (st.global.cs.v4.u32) FP32 -> remote staging buffer
__global__ void k_push_fp32(uint4* __restrict__ dst_peer, const uint4* __restrict__ src_loc, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        uint4 v = src_loc[i];
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst_peer + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
}

// SM-posted peer write BF16 (8 bf16 per uint4 -> 2x fewer PCIe bytes!)
__global__ void k_push_bf16(uint4* __restrict__ dst_peer, const float4* __restrict__ src_loc, size_t n8) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n8) {
        float4 a = src_loc[2 * i], b = src_loc[2 * i + 1];
        __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
        __nv_bfloat162 p2 = __floats2bfloat162_rn(b.x, b.y);
        __nv_bfloat162 p3 = __floats2bfloat162_rn(b.z, b.w);
        uint4 v;
        v.x = *reinterpret_cast<unsigned int*>(&p0);
        v.y = *reinterpret_cast<unsigned int*>(&p1);
        v.z = *reinterpret_cast<unsigned int*>(&p2);
        v.w = *reinterpret_cast<unsigned int*>(&p3);
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst_peer + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
}

__global__ void k_add_bf16(float4* __restrict__ a, const uint4* __restrict__ b, size_t n8) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n8) {
        uint4 v = b[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.w));
        float4 x0 = a[2 * i], x1 = a[2 * i + 1];
        x0.x += f0.x; x0.y += f0.y; x0.z += f1.x; x0.w += f1.y;
        x1.x += f2.x; x1.y += f2.y; x1.z += f3.x; x1.w += f3.y;
        a[2 * i] = x0; a[2 * i + 1] = x1;
    }
}

static size_t cdiv(size_t a, size_t b) { return (a + b - 1) / b; }

int main() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 4) { printf("Need 4 GPUs (found %d)\n", ndev); return 0; }
    for (int i = 0; i < NC; i++) {
        CK(cudaSetDevice(i));
        for (int j = 0; j < NC; j++) {
            if (i == j) continue;
            int can = 0;
            CK(cudaDeviceCanAccessPeer(&can, i, j));
            if (!can) { printf("No P2P %d->%d\n", i, j); return 1; }
            cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
            cudaGetLastError();
        }
    }

    const int max_n = 16384;
    const size_t max_bytes = (size_t)max_n * D * sizeof(float);
    float *S[NC], *ao, *stg[NC], *stg2[NC];
    cudaStream_t st[NC];
    cudaEvent_t ev_hr[NC][16];
    for (int k = 0; k < NC; k++) {
        CK(cudaSetDevice(k));
        CK(cudaMalloc(&S[k], max_bytes));
        CK(cudaMalloc(&stg[k], max_bytes));
        CK(cudaMalloc(&stg2[k], max_bytes));
        CK(cudaStreamCreateWithFlags(&st[k], cudaStreamNonBlocking));
        for (int c = 0; c < 16; c++) CK(cudaEventCreateWithFlags(&ev_hr[k][c], cudaEventDisableTiming));
    }
    CK(cudaSetDevice(0));
    CK(cudaMalloc(&ao, max_bytes));

    // Fill deterministic inputs on cards 1,2,3 (owner=0)
    std::vector<float> h_in(max_n * D);
    for (int k = 1; k < NC; k++) {
        for (size_t i = 0; i < h_in.size(); i++) h_in[i] = 0.01f * (float)((k * 7 + (int)(i % 19)) - 9);
        CK(cudaSetDevice(k));
        CK(cudaMemcpy(S[k], h_in.data(), max_bytes, cudaMemcpyHostToDevice));
    }

    const int nch = 4;
    const int owner = 0;
    const int H[3] = {1, 2, 3};

    for (int n : {4096, 10240, 16384}) {
        auto rr3 = [&](int part, int ci, int& r0, int& r1) {
            int a = (int)((long)n * part / 3), b = (int)((long)n * (part + 1) / 3);
            r0 = a + (int)((long)(b - a) * ci / nch);
            r1 = a + (int)((long)(b - a) * (ci + 1) / nch);
        };

        // ---- Mode 0: Current disjoint-thirds peer-read (k_add4) ----
        auto run_peer_read = [&]() {
            for (int part = 0; part < 3; part++) {
                int x = H[part], y1 = H[(part + 1) % 3], y2 = H[(part + 2) % 3];
                CK(cudaSetDevice(x));
                for (int ci = 0; ci < nch; ci++) {
                    int r0, r1; rr3(part, ci, r0, r1);
                    size_t n4 = (size_t)(r1 - r0) * D / 4;
                    // Write into stg[x] (preserving S[x] across benchmark reps)
                    CK(cudaMemcpyAsync(stg[x] + (size_t)r0 * D, S[x] + (size_t)r0 * D, (size_t)(r1 - r0) * D * 4, cudaMemcpyDeviceToDevice, st[x]));
                    k_add4<<<cdiv(n4, 256), 256, 0, st[x]>>>((float4*)(stg[x] + (size_t)r0 * D), (const float4*)(S[y1] + (size_t)r0 * D), n4);
                    k_add4<<<cdiv(n4, 256), 256, 0, st[x]>>>((float4*)(stg[x] + (size_t)r0 * D), (const float4*)(S[y2] + (size_t)r0 * D), n4);
                    CK(cudaEventRecord(ev_hr[x][ci], st[x]));
                }
            }
            CK(cudaSetDevice(owner));
            for (int ci = 0; ci < nch; ci++) {
                for (int part = 0; part < 3; part++) {
                    int x = H[part], r0, r1; rr3(part, ci, r0, r1);
                    CK(cudaStreamWaitEvent(st[owner], ev_hr[x][ci], 0));
                    size_t n4 = (size_t)(r1 - r0) * D / 4;
                    k_add4<<<cdiv(n4, 256), 256, 0, st[owner]>>>((float4*)(ao + (size_t)r0 * D), (const float4*)(stg[x] + (size_t)r0 * D), n4);
                }
            }
            CK(cudaStreamSynchronize(st[owner]));
        };

        // ---- Mode 1: SM-posted peer-write FP32 (every helper pushes its slice directly to owner stg/stg2? Or tree-push!) ----
        // Disjoint-thirds SM-posted tree push: y1 pushes part to x's stg[x], y2 pushes to stg2[x]; x sums locally + pushes to owner stg[0]; owner adds locally!
        auto run_sm_push_fp32 = [&]() {
            // Phase 1: each helper pushes its non-owned thirds to their target combiner's staging buffer (posted writes!)
            for (int src_p = 0; src_p < 3; src_p++) {
                int src = H[src_p];
                CK(cudaSetDevice(src));
                for (int d = 1; d <= 2; d++) {
                    int dst_p = (src_p + d) % 3;
                    int dst = H[dst_p];
                    float* dst_buf = (d == 1) ? stg[dst] : stg2[dst];
                    int r0 = (int)((long)n * dst_p / 3), r1 = (int)((long)n * (dst_p + 1) / 3);
                    size_t n4 = (size_t)(r1 - r0) * D / 4;
                    k_push_fp32<<<cdiv(n4, 256), 256, 0, st[src]>>>((uint4*)(dst_buf + (size_t)r0 * D), (const uint4*)(S[src] + (size_t)r0 * D), n4);
                }
                CK(cudaEventRecord(ev_hr[src][0], st[src]));
            }
            // Phase 2: each helper adds local staging into S_comb and SM-pushes its third directly into owner stg[owner]
            for (int part = 0; part < 3; part++) {
                int x = H[part], y1 = H[(part + 1) % 3], y2 = H[(part + 2) % 3];
                CK(cudaSetDevice(x));
                CK(cudaStreamWaitEvent(st[x], ev_hr[y1][0], 0));
                CK(cudaStreamWaitEvent(st[x], ev_hr[y2][0], 0));
                int r0 = (int)((long)n * part / 3), r1 = (int)((long)n * (part + 1) / 3);
                size_t n4 = (size_t)(r1 - r0) * D / 4;
                k_add4<<<cdiv(n4, 256), 256, 0, st[x]>>>((float4*)(stg[x] + (size_t)r0 * D), (const float4*)(S[x] + (size_t)r0 * D), n4);
                k_add4<<<cdiv(n4, 256), 256, 0, st[x]>>>((float4*)(stg[x] + (size_t)r0 * D), (const float4*)(stg2[x] + (size_t)r0 * D), n4);
                k_push_fp32<<<cdiv(n4, 256), 256, 0, st[x]>>>((uint4*)(stg[owner] + (size_t)r0 * D), (const uint4*)(stg[x] + (size_t)r0 * D), n4);
                CK(cudaEventRecord(ev_hr[x][1], st[x]));
            }
            CK(cudaSetDevice(owner));
            for (int part = 0; part < 3; part++) {
                int x = H[part];
                int r0 = (int)((long)n * part / 3), r1 = (int)((long)n * (part + 1) / 3);
                CK(cudaStreamWaitEvent(st[owner], ev_hr[x][1], 0));
                size_t n4 = (size_t)(r1 - r0) * D / 4;
                k_add4<<<cdiv(n4, 256), 256, 0, st[owner]>>>((float4*)(ao + (size_t)r0 * D), (const float4*)(stg[owner] + (size_t)r0 * D), n4);
            }
            CK(cudaStreamSynchronize(st[owner]));
        };

        // ---- Mode 2: SM-posted peer-write BF16 (2x fewer PCIe bytes, exact BF16 sum) ----
        auto run_sm_push_bf16 = [&]() {
            for (int src_p = 0; src_p < 3; src_p++) {
                int src = H[src_p];
                CK(cudaSetDevice(src));
                for (int d = 1; d <= 2; d++) {
                    int dst_p = (src_p + d) % 3;
                    int dst = H[dst_p];
                    uint4* dst_buf = (uint4*)((d == 1) ? stg[dst] : stg2[dst]);
                    int r0 = (int)((long)n * dst_p / 3), r1 = (int)((long)n * (dst_p + 1) / 3);
                    size_t n8 = (size_t)(r1 - r0) * D / 8;
                    k_push_bf16<<<cdiv(n8, 256), 256, 0, st[src]>>>(dst_buf + (size_t)r0 * (D / 8), (const float4*)(S[src] + (size_t)r0 * D), n8);
                }
                CK(cudaEventRecord(ev_hr[src][0], st[src]));
            }
            for (int part = 0; part < 3; part++) {
                int x = H[part], y1 = H[(part + 1) % 3], y2 = H[(part + 2) % 3];
                CK(cudaSetDevice(x));
                CK(cudaStreamWaitEvent(st[x], ev_hr[y1][0], 0));
                CK(cudaStreamWaitEvent(st[x], ev_hr[y2][0], 0));
                int r0 = (int)((long)n * part / 3), r1 = (int)((long)n * (part + 1) / 3);
                size_t n8 = (size_t)(r1 - r0) * D / 8;
                // Reuse stg2 upper half as FP32 local accum? Use ao-sized local buf -> copy S[x] into stg2+half? No, use S[x] read-only into stg[owner] via staging!
                // Wait: stg[x] and stg2[x] hold BF16 in first half (only 50% of FP32 size!), so upper half of stg[x] is FREE FP32 scratch!
                float* acc = stg[x] + (size_t)max_n * (D / 2);
                // Actually for n=16384, a third is 5461 rows -> FP32 needs 5461*5120*4 = 111MB < half of 335MB (167MB)!
                size_t rlen = (size_t)(r1 - r0);
                CK(cudaMemcpyAsync(acc, S[x] + (size_t)r0 * D, rlen * D * 4, cudaMemcpyDeviceToDevice, st[x]));
                k_add_bf16<<<cdiv(n8, 256), 256, 0, st[x]>>>((float4*)acc, ((const uint4*)stg[x]) + (size_t)r0 * (D / 8), n8);
                k_add_bf16<<<cdiv(n8, 256), 256, 0, st[x]>>>((float4*)acc, ((const uint4*)stg2[x]) + (size_t)r0 * (D / 8), n8);
                k_push_bf16<<<cdiv(n8, 256), 256, 0, st[x]>>>(((uint4*)stg[owner]) + (size_t)r0 * (D / 8), (const float4*)acc, n8);
                CK(cudaEventRecord(ev_hr[x][1], st[x]));
            }
            CK(cudaSetDevice(owner));
            for (int part = 0; part < 3; part++) {
                int x = H[part];
                int r0 = (int)((long)n * part / 3), r1 = (int)((long)n * (part + 1) / 3);
                CK(cudaStreamWaitEvent(st[owner], ev_hr[x][1], 0));
                size_t n8 = (size_t)(r1 - r0) * D / 8;
                k_add_bf16<<<cdiv(n8, 256), 256, 0, st[owner]>>>((float4*)(ao + (size_t)r0 * D), ((const uint4*)stg[owner]) + (size_t)r0 * (D / 8), n8);
            }
            CK(cudaStreamSynchronize(st[owner]));
        };

        auto bench = [&](auto&& fn, std::vector<float>& out) {
            CK(cudaSetDevice(owner));
            CK(cudaMemset(ao, 0, (size_t)n * D * 4));
            fn();
            out.resize((size_t)n * D);
            CK(cudaSetDevice(owner));
            CK(cudaMemcpy(out.data(), ao, (size_t)n * D * 4, cudaMemcpyDeviceToHost));
            // Warmup + 15 timed reps
            for (int w = 0; w < 3; w++) fn();
            std::vector<float> times;
            cudaEvent_t t0, t1;
            CK(cudaSetDevice(owner));
            CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
            for (int r = 0; r < 15; r++) {
                for (int k = 0; k < NC; k++) { CK(cudaSetDevice(k)); CK(cudaDeviceSynchronize()); }
                CK(cudaSetDevice(owner));
                CK(cudaEventRecord(t0, st[owner]));
                fn();
                CK(cudaEventRecord(t1, st[owner]));
                CK(cudaEventSynchronize(t1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, t0, t1));
                times.push_back(ms);
            }
            CK(cudaEventDestroy(t0)); CK(cudaEventDestroy(t1));
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };

        // ---- Mode 3: Zero-extra-VRAM double-buffered pipelined SM-posted FP32 push (pre-created events!) ----
        // Uses ONLY <= n/2 FP32 rows of staging per card (exact size of free (bf16*)phase xq buffer!)
        cudaEvent_t ev_p1_free[NC][2], ev_ow_free[2];
        for (int k = 0; k < NC; k++) {
            CK(cudaSetDevice(k));
            for (int b = 0; b < 2; b++) CK(cudaEventCreateWithFlags(&ev_p1_free[k][b], cudaEventDisableTiming));
        }
        CK(cudaSetDevice(owner));
        for (int b = 0; b < 2; b++) CK(cudaEventCreateWithFlags(&ev_ow_free[b], cudaEventDisableTiming));
        // Note: use 2 streams per helper so Stage 1 pushes don't block Stage 2 local-add+owner-push!
        cudaStream_t st_p2[NC];
        for (int k = 0; k < NC; k++) { CK(cudaSetDevice(k)); CK(cudaStreamCreateWithFlags(&st_p2[k], cudaStreamNonBlocking)); }

        auto run_sm_pipe_fp32 = [&]() {
            const int NCH = 6;
            const size_t max_cr = (size_t)((n / 3 + 2 + NCH - 1) / NCH);
            auto rr_p = [&](int part, int ci, int& r0, int& r1) {
                int a = (int)((long)n * part / 3), b = (int)((long)n * (part + 1) / 3);
                r0 = a + (int)((long)(b - a) * ci / NCH);
                r1 = a + (int)((long)(b - a) * (ci + 1) / NCH);
            };
            for (int ci = 0; ci < NCH; ci++) {
                const int slot = ci & 1;
                // Stage 1 (on st[src]): every helper pushes its 2 non-owned chunks for `ci` into peers' staging[slot]
                for (int src_p = 0; src_p < 3; src_p++) {
                    int src = H[src_p];
                    CK(cudaSetDevice(src));
                    for (int d = 1; d <= 2; d++) {
                        int dst_p = (src_p + d) % 3;
                        int dst = H[dst_p];
                        if (ci >= 2) CK(cudaStreamWaitEvent(st[src], ev_p1_free[dst][slot], 0));
                        int r0, r1; rr_p(dst_p, ci, r0, r1);
                        size_t n4 = (size_t)(r1 - r0) * D / 4;
                        float* dst_buf = stg[dst] + ((size_t)(slot * 2 + (d - 1)) * max_cr) * D;
                        k_push_fp32<<<cdiv(n4, 256), 256, 0, st[src]>>>((uint4*)dst_buf, (const uint4*)(S[src] + (size_t)r0 * D), n4);
                    }
                    CK(cudaEventRecord(ev_hr[src][ci], st[src]));
                }
                // Stage 2 (on st_p2[x]): overlaps with Stage 1 of ci+1! Local add + push to owner staging[slot]
                for (int part = 0; part < 3; part++) {
                    int x = H[part], y1 = H[(part + 1) % 3], y2 = H[(part + 2) % 3];
                    CK(cudaSetDevice(x));
                    CK(cudaStreamWaitEvent(st_p2[x], ev_hr[y1][ci], 0));
                    CK(cudaStreamWaitEvent(st_p2[x], ev_hr[y2][ci], 0));
                    if (ci >= 2) CK(cudaStreamWaitEvent(st_p2[x], ev_ow_free[slot], 0));
                    int r0, r1; rr_p(part, ci, r0, r1);
                    size_t n4 = (size_t)(r1 - r0) * D / 4;
                    float* in0 = stg[x] + ((size_t)(slot * 2 + 0) * max_cr) * D;
                    float* in1 = stg[x] + ((size_t)(slot * 2 + 1) * max_cr) * D;
                    k_add4<<<cdiv(n4, 256), 256, 0, st_p2[x]>>>((float4*)in0, (const float4*)(S[x] + (size_t)r0 * D), n4);
                    k_add4<<<cdiv(n4, 256), 256, 0, st_p2[x]>>>((float4*)in0, (const float4*)in1, n4);
                    float* ow_buf = stg[owner] + ((size_t)(slot * 3 + part) * max_cr) * D;
                    k_push_fp32<<<cdiv(n4, 256), 256, 0, st_p2[x]>>>((uint4*)ow_buf, (const uint4*)in0, n4);
                    CK(cudaEventRecord(ev_p1_free[x][slot], st_p2[x]));
                    CK(cudaEventRecord(ev_hr[x][6 + ci], st_p2[x]));
                }
                // Stage 3 (on st[owner]): owner adds all 3 incoming chunks locally into ao
                CK(cudaSetDevice(owner));
                for (int part = 0; part < 3; part++) {
                    int x = H[part];
                    CK(cudaStreamWaitEvent(st[owner], ev_hr[x][6 + ci], 0));
                    int r0, r1; rr_p(part, ci, r0, r1);
                    size_t n4 = (size_t)(r1 - r0) * D / 4;
                    float* ow_buf = stg[owner] + ((size_t)(slot * 3 + part) * max_cr) * D;
                    k_add4<<<cdiv(n4, 256), 256, 0, st[owner]>>>((float4*)(ao + (size_t)r0 * D), (const float4*)ow_buf, n4);
                }
                CK(cudaEventRecord(ev_ow_free[slot], st[owner]));
            }
            CK(cudaStreamSynchronize(st[owner]));
        };

        std::vector<float> o_rd, o_p32, o_p16, o_pipe;
        float ms_rd   = bench(run_peer_read, o_rd);
        float ms_p32  = bench(run_sm_push_fp32, o_p32);
        float ms_pipe = bench(run_sm_pipe_fp32, o_pipe);
        float ms_p16  = bench(run_sm_push_bf16, o_p16);

        for (int k = 0; k < NC; k++) {
            CK(cudaSetDevice(k));
            CK(cudaStreamDestroy(st_p2[k]));
            for (int b = 0; b < 2; b++) CK(cudaEventDestroy(ev_p1_free[k][b]));
        }
        CK(cudaSetDevice(owner));
        for (int b = 0; b < 2; b++) CK(cudaEventDestroy(ev_ow_free[b]));

        double max_p32 = 0, max_p16 = 0, max_pipe = 0;
        for (size_t i = 0; i < o_rd.size(); i++) {
            max_p32  = std::max(max_p32, (double)std::fabs(o_rd[i] - o_p32[i]));
            max_pipe = std::max(max_pipe, (double)std::fabs(o_rd[i] - o_pipe[i]));
            max_p16  = std::max(max_p16, (double)std::fabs(o_rd[i] - o_p16[i]));
        }
        printf("n=%5d (%5.1f MB/card): peer-read=%.2f ms | sm-push-fp32=%.2f ms (%.2fx) | sm-pipe6-0vram=%.2f ms (%.2fx, diff=%.1e) | sm-push-bf16=%.2f ms (%.2fx)\n",
               n, (double)n * D * 4 / 1e6, ms_rd, ms_p32, ms_rd / ms_p32, ms_pipe, ms_rd / ms_pipe, max_pipe, ms_p16, ms_rd / ms_p16);
    }
    return 0;
}
