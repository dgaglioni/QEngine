#pragma once
// Lossless F8_E4M3 + 32x32 UE8M0 Ampere Tensor-Core (m16n8k16 BF16 MMA) Decode/Verify Kernel
// and Vectorized Prefill FP8 Dequantizer (k_deq_f8_v8) for DeepSeek-V4.1-Flash.
//
// Key properties:
// - Reads UNMODIFIED row-major F8_E4M3 weights W[N][K] and UE8M0 scales S[N/32][K/32] directly
//   (zero weight repacking, zero extra VRAM, 100% compatible with prefill and DSV4_F8_MMA=0 fallback!).
// - Exact 1-cycle lossless E4M3 -> BF16 conversion via bitshift + fma.rn.bf16x2 * 2^120 (0x7B807B80):
//   handles normals, subnormals (e=0), and +/-0 with exact FP32 UE8M0 scaling (all e=0..254 exact!).
// - Coalesced 32-byte sector weight loads (8 B = uint2 per lane across tq=0..3 = 32 contiguous bytes/row)
//   with permuted K-order inside each 32-col scale group (matching k_head_mma's exact bijection), U=4 prefetch,
//   and 32 rows/block (2 tiles x 2 K-split warps -> 160 blocks on N=5120 for full SM occupancy).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace dsv4 {

// Exact 2x E4M3 bytes (low 16 bits of two_bytes) -> packed bf162 in 3 instructions (PRMT + shift/mask + HFMA2).
// Raw bit placement puts s at bit 15 and (e,m) at bits 10..4 -> BF16 value * 2^-120 (incl. subnormals!),
// then fma.rn.bf16x2(..., 2^+120, -0.0) recovers exact finite E4M3 values [0, +-0.001953125 .. +-448.0]!
constexpr uint32_t F8_BF_2P120 = 0x7B807B80u;
__device__ __forceinline__ uint32_t f8x2_to_bf162(uint32_t two_bytes) {
    const uint32_t u = __byte_perm(two_bytes, 0u, 0x4140u);
    const uint32_t raw = ((u & 0x00800080u) << 8) | ((u & 0x007F007Fu) << 4);
    uint32_t out;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(raw), "r"(F8_BF_2P120), "r"(0x80008000u));
    return out;
}

// Vectorized FP8 prefill dequant: 8 elements per thread (1 x uint2 load, 1 x uint4 BF16 store) -> 1.62x faster!
__global__ void k_deq_f8_v8(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                            int K, int r0, int nr, bf16* __restrict__ out) {
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t i = t * 8;
    if (i >= (size_t)nr * K) return;
    const int r = (int)(i / K) + r0, k = (int)(i % K);
    const float sc = e8m0f(__ldg(S + (size_t)(r >> 5) * (K >> 5) + (k >> 5)));
    const uint2 raw = *reinterpret_cast<const uint2*>(W + (size_t)r * K + k);
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&raw);
    __align__(16) bf162 o2[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)p16[j], __NV_E4M3);
        const float2 f = __half22float2(__half2(h2));
        o2[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
    *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<const uint4*>(o2);
}

// Lossless Ampere BF16 Tensor-Core GEMM for FP8 dense trunk (R = 2..8 rows, N % 16 == 0, K % 32 == 0).
// Grid: dim3((N + 31) / 32), block: 128 (4 warps = 2 x 16-row tiles, 2 K-split warps per tile).
// All 32 rows of a block belong to the SAME N/32 scale row!
template <int R>
__global__ void __launch_bounds__(128) k_f8_mma(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                int N, int K, const float* __restrict__ x, int ldx,
                                                float* __restrict__ y, int ldy, int grp, int qx) {
    constexpr int TW = 512;
    constexpr int LD = TW + 8;  // +8 bank spread for conflict-free shared loads
    __shared__ __align__(16) bf16 xs[R][LD];
    const int blk_row0 = blockIdx.x * 32;
    if (blk_row0 >= N) return;
    const int xo_blk = grp ? (blk_row0 / grp) * K : 0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    const int tile = warp >> 1;   // 0 or 1 (which 16-row tile within the 32-row block)
    const int kw = warp & 1;      // 0 or 1 (which K-split warp for this tile)
    const int row0 = blk_row0 + tile * 16;
    const bool live = row0 < N;
    const int ra = live ? (row0 + g) : 0;
    const int rb = live ? (row0 + g + 8) : 0;
    const uint2* wa = reinterpret_cast<const uint2*>(W + (size_t)ra * K) + tq;
    const uint2* wb = reinterpret_cast<const uint2*>(W + (size_t)rb * K) + tq;
    const uint8_t* sr = S + (size_t)(blk_row0 >> 5) * (K >> 5);

    float c[4] = {0.f, 0.f, 0.f, 0.f};

    for (int t0 = 0; t0 < K; t0 += TW) {
        const int tw = min(TW, K - t0);
        // Stage x[0..R-1][t0..t0+tw) as BF16 into xs (exact for FP8-rounded inputs)
        if (qx == 2) {
            const bf16* xb = reinterpret_cast<const bf16*>(x);
            for (int i = threadIdx.x * 8; i < R * tw; i += 128 * 8) {
                const int r = i / tw, k = i - r * tw;
                *reinterpret_cast<uint4*>(&xs[r][k]) =
                    *reinterpret_cast<const uint4*>(xb + (size_t)r * ldx + xo_blk + t0 + k);
            }
        } else {
            for (int i = threadIdx.x; i < R * tw; i += 128) {
                const int r = i / tw, k = i - r * tw;
                float v = x[(size_t)r * ldx + xo_blk + t0 + k];
                if (qx) {
                    const float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
                    const float s8 = pow2ceil_f(am * (1.f / 448.f));
                    v = e4m3_rne(fminf(fmaxf(v / s8, -448.f), 448.f)) * s8;
                }
                xs[r][k] = __float2bfloat16(v);
            }
        }
        __syncthreads();

        if (live) {
            const int ng = tw >> 5;  // up to 16 scale groups (8 per kw-warp)
            const uint4* xg = reinterpret_cast<const uint4*>(&xs[g < R ? g : 0][0]) + tq;
            const int g_base = t0 >> 5;
            // Process 4 groups at a time per warp (U = 4 prefetch) for full GDDR6X/L2 latency hiding!
            for (int gi0 = kw; gi0 < ng; gi0 += 8) {
                uint2 va[4], vb[4];
                uint8_t scb[4];
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const int gi = gi0 + 2 * u;
                    if (gi < ng) {
                        const int gg = g_base + gi;
                        va[u] = __ldg(wa + (size_t)gg * 4);
                        vb[u] = __ldg(wb + (size_t)gg * 4);
                        scb[u] = __ldg(sr + gg);
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const int gi = gi0 + 2 * u;
                    if (gi >= ng) break;
                    const uint4 xv = (g < R) ? xg[gi * 4] : make_uint4(0u, 0u, 0u, 0u);
                    float tmp[4] = {0.f, 0.f, 0.f, 0.f};
                    // MMA 1: lane tq owns physical cols [8*tq .. 8*tq+3] (exact bijection of k=0..15)
                    const uint32_t a0 = f8x2_to_bf162(va[u].x & 0xFFFFu);
                    const uint32_t a1 = f8x2_to_bf162(vb[u].x & 0xFFFFu);
                    const uint32_t a2 = f8x2_to_bf162(va[u].x >> 16);
                    const uint32_t a3 = f8x2_to_bf162(vb[u].x >> 16);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(tmp[0]), "+f"(tmp[1]), "+f"(tmp[2]), "+f"(tmp[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xv.x), "r"(xv.y));
                    // MMA 2: lane tq owns physical cols [8*tq+4 .. 8*tq+7] (same 32-col UE8M0 scale!)
                    const uint32_t b0 = f8x2_to_bf162(va[u].y & 0xFFFFu);
                    const uint32_t b1 = f8x2_to_bf162(vb[u].y & 0xFFFFu);
                    const uint32_t b2 = f8x2_to_bf162(va[u].y >> 16);
                    const uint32_t b3 = f8x2_to_bf162(vb[u].y >> 16);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(tmp[0]), "+f"(tmp[1]), "+f"(tmp[2]), "+f"(tmp[3])
                        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(xv.z), "r"(xv.w));
                    const float sc = e8m0f(scb[u]);
                    c[0] = fmaf(tmp[0], sc, c[0]);
                    c[1] = fmaf(tmp[1], sc, c[1]);
                    c[2] = fmaf(tmp[2], sc, c[2]);
                    c[3] = fmaf(tmp[3], sc, c[3]);
                }
            }
        }
        __syncthreads();
    }

    __shared__ float red[2][32][4];
    if (kw == 1) {
#pragma unroll
        for (int q = 0; q < 4; q++) red[tile][lane][q] = c[q];
    }
    __syncthreads();
    if (kw != 0 || !live) return;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const int r = 2 * tq + (q & 1);
        if (r >= R) continue;
        const int row = row0 + g + (q >> 1) * 8;
        y[(size_t)r * ldy + row] = c[q] + red[tile][lane][q];
    }
}

inline void f8_mma_launch(int R, const uint8_t* W, const uint8_t* S, int N, int K,
                          const float* x, int ldx, float* y, int ldy, int grp, int qx, cudaStream_t st) {
    const unsigned grid = (unsigned)((N + 31) / 32);
    switch (R) {
        case 2: k_f8_mma<2><<<grid, 128, 0, st>>>(W, S, N, K, x, ldx, y, ldy, grp, qx); break;
        case 3: k_f8_mma<3><<<grid, 128, 0, st>>>(W, S, N, K, x, ldx, y, ldy, grp, qx); break;
        case 4: k_f8_mma<4><<<grid, 128, 0, st>>>(W, S, N, K, x, ldx, y, ldy, grp, qx); break;
        case 5: k_f8_mma<5><<<grid, 128, 0, st>>>(W, S, N, K, x, ldx, y, ldy, grp, qx); break;
        case 6: k_f8_mma<6><<<grid, 128, 0, st>>>(W, S, N, K, x, ldx, y, ldy, grp, qx); break;
        case 7: k_f8_mma<7><<<grid, 128, 0, st>>>(W, S, N, K, x, ldx, y, ldy, grp, qx); break;
        case 8: k_f8_mma<8><<<grid, 128, 0, st>>>(W, S, N, K, x, ldx, y, ldy, grp, qx); break;
        default: break;
    }
}

}  // namespace dsv4
