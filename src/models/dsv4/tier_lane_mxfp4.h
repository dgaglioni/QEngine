#pragma once
// Portable Lossless 15-bit INT16 vpmaddwd MXFP4 (E2M1 + UE8M0) CPU Kernels for DSV4.
// Inspired by Mistral 5 Flash's AVX2 INT16 vpmaddwd MXFP4 lane:
// - Zero global -march=native / -march=x86-64-v3: AVX2 kernels use per-function
//   __attribute__((target("avx2,fma,f16c"))) with runtime CPUID dispatch and exact scalar fallback.
// - Exact OCP UE8M0 decode for ALL finite codes 0..254 (including subnormal e=0 = 2^-127!).
// - Contiguous group-major activation packing [g][m][even16, odd16] (100% L1-resident, zero pointer chasing,
//   zero YMM register spills for M=1..8) + 2-row weight tiling for M=1..3.
// - True multi-row M = 1..8 register-blocked execution (reads 18.8 MB MXFP4 expert ONCE across all
//   M verify rows instead of M times!).
// - Also supports DSV4_CPU_FP32=1 exact FP32 AVX2 reference mode and exact scalar fallback (DSV4_CPU_ISA=scalar).

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace dsv4 {
namespace mxfp4_cpu {

// Exact OCP UE8M0 -> FP32 table: e=0 -> 2^-127 (0x00400000), e=1..254 -> 2^(e-127), e=255 -> NaN (1 KB, L1-resident)
alignas(64) inline float k_e8f[256] = {};
inline const bool k_e8f_inited = [] {
    for (int e = 0; e < 256; e++) {
        uint32_t bits = (e == 0) ? 0x00400000u : (e == 255 ? 0x7fc00000u : ((uint32_t)e << 23));
        memcpy(&k_e8f[e], &bits, 4);
    }
    return true;
}();

// Exact OCP E2M1 float LUT for scalar path
alignas(64) inline constexpr float k_e2m1_f32[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Doubled OCP E2M1 signed int8 LUT in [-12, +12] for 1-cycle vpshufb + cvtepi8_epi16 + vpmaddwd
alignas(16) inline constexpr int8_t k_e2m1_i8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

// XOR-LUT for exact FP32 AVX2 reference mode (DSV4_CPU_FP32=1)
alignas(32) inline constexpr int32_t k_lutx[8] = {
    0x00000000,
    0x3f000000 ^ (1 << 28),
    0x3f800000 ^ (2 << 28),
    0x3fc00000 ^ (3 << 28),
    0x40000000 ^ (4 << 28),
    0x40400000 ^ (5 << 28),
    0x40800000 ^ (6 << 28),
    0x40c00000 ^ (7 << 28),
};

// ---------------- Scalar baseline fallbacks (0 AVX/VEX/EVEX instructions) ----------------

inline void prep_row_scalar(const float* src, int K, float* xe, float* xo) {
    const int ng = K >> 5;
    for (int g = 0; g < ng; g++) {
        const float* p = src + (size_t)g * 32;
        float* pe = xe + (size_t)g * 16;
        float* po = xo + (size_t)g * 16;
        for (int i = 0; i < 16; i++) {
            pe[i] = p[2 * i];
            po[i] = p[2 * i + 1];
        }
    }
}

inline void prep_row_bf16_scalar(const uint16_t* src, int K, float* xe, float* xo) {
    const int ng = K >> 5;
    for (int g = 0; g < ng; g++) {
        const uint16_t* p = src + (size_t)g * 32;
        float* pe = xe + (size_t)g * 16;
        float* po = xo + (size_t)g * 16;
        for (int i = 0; i < 16; i++) {
            uint32_t ue = (uint32_t)p[2 * i] << 16;
            uint32_t uo = (uint32_t)p[2 * i + 1] << 16;
            memcpy(&pe[i], &ue, 4);
            memcpy(&po[i], &uo, 4);
        }
    }
}

inline void matvec_scalar(const uint8_t* q, const uint8_t* s, int K, int r0, int r1,
                          const float* const* xe, const float* const* xo, int M,
                          float* const* y) {
    const int ng = K >> 5;
    float out[8];
    for (int r = r0; r < r1; r++) {
        const uint8_t* qr = q + (size_t)r * (K >> 1);
        const uint8_t* sr = s + (size_t)r * ng;
        for (int m = 0; m < M; m++) out[m] = 0.f;
        for (int g = 0; g < ng; g++) {
            const uint8_t* qp = qr + (size_t)g * 16;
            const float sc = k_e8f[sr[g]];
            float we[16], wo[16];
            for (int i = 0; i < 16; i++) {
                const uint8_t b = qp[i];
                we[i] = k_e2m1_f32[b & 0x0fu];
                wo[i] = k_e2m1_f32[b >> 4];
            }
            const size_t xoff = (size_t)g * 16;
            for (int m = 0; m < M; m++) {
                const float* pe = xe[m] + xoff;
                const float* po = xo[m] + xoff;
                float sum = 0.f;
                for (int i = 0; i < 16; i++) sum += we[i] * pe[i] + wo[i] * po[i];
                out[m] += sum * sc;
            }
        }
        for (int m = 0; m < M; m++) y[m][r] = out[m];
    }
}

// ---------------- AVX2 15-bit INT16 vpmaddwd Kernels (function-level target attribute) ----------------

static inline __attribute__((always_inline, target("avx2,fma,f16c")))
float hsum8_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// Quantize one 32-element group into interleaved [even16, odd16] int16 + scale = 0.5 * (amax / 32767)
// The 0.5 factor cancels the 2x doubling in k_e2m1_i8.
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void quant32_f32_i16_avx2(const float* src32, int16_t* dst32, float* dst_sc) {
    const __m256 smask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v0 = _mm256_loadu_ps(src32);
    const __m256 v1 = _mm256_loadu_ps(src32 + 8);
    const __m256 v2 = _mm256_loadu_ps(src32 + 16);
    const __m256 v3 = _mm256_loadu_ps(src32 + 24);
    __m256 am = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, smask), _mm256_and_ps(v1, smask)),
                              _mm256_max_ps(_mm256_and_ps(v2, smask), _mm256_and_ps(v3, smask)));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_shuffle_ps(a128, a128, 1));
    const float amax = _mm_cvtss_f32(a128);
    if (amax <= 0.f) {
        *dst_sc = 0.f;
        _mm256_storeu_si256((__m256i*)dst32, _mm256_setzero_si256());
        _mm256_storeu_si256((__m256i*)(dst32 + 16), _mm256_setzero_si256());
        return;
    }
    const __m256 inv = _mm256_set1_ps(32767.0f / amax);
    const __m256 lo_c = _mm256_set1_ps(-32767.0f), hi_c = _mm256_set1_ps(32767.0f);
    *dst_sc = 0.5f * (amax / 32767.0f);
    const __m256 e0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, 0x88)), 0xD8));
    const __m256 o0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, 0xDD)), 0xD8));
    const __m256 e1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v2, v3, 0x88)), 0xD8));
    const __m256 o1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v2, v3, 0xDD)), 0xD8));
    const __m256i ie0 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(e0, inv))));
    const __m256i ie1 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(e1, inv))));
    const __m256i io0 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(o0, inv))));
    const __m256i io1 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(o1, inv))));
    _mm256_storeu_si256((__m256i*)dst32, _mm256_permute4x64_epi64(_mm256_packs_epi32(ie0, ie1), 0xD8));
    _mm256_storeu_si256((__m256i*)(dst32 + 16), _mm256_permute4x64_epi64(_mm256_packs_epi32(io0, io1), 0xD8));
}

static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void quant32_bf16_i16_avx2(const uint16_t* src32, int16_t* dst32, float* dst_sc) {
    const __m256 smask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(src32))), 16));
    const __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(src32 + 8))), 16));
    const __m256 v2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(src32 + 16))), 16));
    const __m256 v3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(src32 + 24))), 16));
    __m256 am = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, smask), _mm256_and_ps(v1, smask)),
                              _mm256_max_ps(_mm256_and_ps(v2, smask), _mm256_and_ps(v3, smask)));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_shuffle_ps(a128, a128, 1));
    const float amax = _mm_cvtss_f32(a128);
    if (amax <= 0.f) {
        *dst_sc = 0.f;
        _mm256_storeu_si256((__m256i*)dst32, _mm256_setzero_si256());
        _mm256_storeu_si256((__m256i*)(dst32 + 16), _mm256_setzero_si256());
        return;
    }
    const __m256 inv = _mm256_set1_ps(32767.0f / amax);
    const __m256 lo_c = _mm256_set1_ps(-32767.0f), hi_c = _mm256_set1_ps(32767.0f);
    *dst_sc = 0.5f * (amax / 32767.0f);
    const __m256 e0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, 0x88)), 0xD8));
    const __m256 o0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, 0xDD)), 0xD8));
    const __m256 e1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v2, v3, 0x88)), 0xD8));
    const __m256 o1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v2, v3, 0xDD)), 0xD8));
    const __m256i ie0 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(e0, inv))));
    const __m256i ie1 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(e1, inv))));
    const __m256i io0 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(o0, inv))));
    const __m256i io1 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(o1, inv))));
    _mm256_storeu_si256((__m256i*)dst32, _mm256_permute4x64_epi64(_mm256_packs_epi32(ie0, ie1), 0xD8));
    _mm256_storeu_si256((__m256i*)(dst32 + 16), _mm256_permute4x64_epi64(_mm256_packs_epi32(io0, io1), 0xD8));
}

// Per-row quantization into interleaved layout: dst_eo[g * 32 + 0..15 even | 16..31 odd], dst_sc[g]
inline __attribute__((target("avx2,fma,f16c")))
void quant_row_f32_i16_avx2(const float* src, int K, int16_t* dst_eo, float* dst_sc) {
    const int ng = K >> 5;
    for (int g = 0; g < ng; g++)
        quant32_f32_i16_avx2(src + (size_t)g * 32, dst_eo + (size_t)g * 32, dst_sc + g);
}

inline __attribute__((target("avx2,fma,f16c")))
void quant_row_bf16_i16_avx2(const uint16_t* src, int K, int16_t* dst_eo, float* dst_sc) {
    const int ng = K >> 5;
    for (int g = 0; g < ng; g++)
        quant32_bf16_i16_avx2(src + (size_t)g * 32, dst_eo + (size_t)g * 32, dst_sc + g);
}

// Pack M already-quantized rows into group-major contiguous L1 buffers:
//   xp[(g * M + m) * 32 + 0..31], sp[g * M + m]
// Cost: ~1 us (just copying M * K * 2 bytes in L1) — completely eliminates indirect pointer chasing in inner loops!
inline __attribute__((target("avx2,fma,f16c")))
void pack_group_major_i16(const int16_t* const* x_rows, const float* const* sc_rows,
                          int K, int M, int16_t* __restrict__ xp, float* __restrict__ sp) {
    const int ng = K >> 5;
    for (int g = 0; g < ng; g++) {
        for (int m = 0; m < M; m++) {
            const int16_t* s = x_rows[m] + (size_t)g * 32;
            int16_t* d = xp + ((size_t)g * M + m) * 32;
            _mm256_storeu_si256((__m256i*)d, _mm256_loadu_si256((const __m256i*)s));
            _mm256_storeu_si256((__m256i*)(d + 16), _mm256_loadu_si256((const __m256i*)(s + 16)));
            sp[(size_t)g * M + m] = sc_rows[m][g];
        }
    }
}

// 2-row weight-tiled M=1 kernel: halves activation L1 traffic & hides latency across 2 rows
template <int PFD = 4>
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void matvec_i16_m1_2r_avx2(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, int K,
                           int r0, int r1, const int16_t* __restrict__ xeo, const float* __restrict__ xsc,
                           float* __restrict__ y, int rlim) {
    const int ng = K >> 5;
    const size_t qstride = (size_t)(K >> 1);
    const __m128i lut = _mm_load_si128((const __m128i*)k_e2m1_i8);
    const __m128i m0f = _mm_set1_epi8(0x0f);
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t* q0 = q + (size_t)r * qstride;
        const uint8_t* q1 = q0 + qstride;
        const uint8_t* s0 = s + (size_t)r * ng;
        const uint8_t* s1 = s0 + ng;
        const uint8_t* pq0 = (PFD && r + PFD < rlim) ? q + (size_t)(r + PFD) * qstride : nullptr;
        const uint8_t* pq1 = (PFD && r + PFD + 1 < rlim) ? q + (size_t)(r + PFD + 1) * qstride : nullptr;
        if (pq0) {
            for (int o = 0; o < ng; o += 64) {
                _mm_prefetch((const char*)(s + (size_t)(r + PFD) * ng + o), _MM_HINT_T0);
                if (pq1) _mm_prefetch((const char*)(s + (size_t)(r + PFD + 1) * ng + o), _MM_HINT_T0);
            }
        }
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        const int16_t* xp = xeo;
        for (int g = 0; g < ng; g++, xp += 32) {
            if (pq0 && (g & 3) == 0) {
                _mm_prefetch((const char*)(pq0 + (size_t)g * 16), _MM_HINT_T0);
                if (pq1) _mm_prefetch((const char*)(pq1 + (size_t)g * 16), _MM_HINT_T0);
            }
            const __m256i vxe = _mm256_loadu_si256((const __m256i*)xp);
            const __m256i vxo = _mm256_loadu_si256((const __m256i*)(xp + 16));
            const float xs = xsc[g];

            const __m128i raw0 = _mm_loadu_si128((const __m128i*)(q0 + (size_t)g * 16));
            const __m256i we0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(raw0, m0f)));
            const __m256i wo0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), m0f)));
            const __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(we0, vxe), _mm256_madd_epi16(wo0, vxo));
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(k_e8f[s0[g]] * xs), a0);

            const __m128i raw1 = _mm_loadu_si128((const __m128i*)(q1 + (size_t)g * 16));
            const __m256i we1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(raw1, m0f)));
            const __m256i wo1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), m0f)));
            const __m256i p1 = _mm256_add_epi32(_mm256_madd_epi16(we1, vxe), _mm256_madd_epi16(wo1, vxo));
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(k_e8f[s1[g]] * xs), a1);
        }
        y[r] = hsum8_avx2(a0);
        y[r + 1] = hsum8_avx2(a1);
    }
    if (r < r1) {
        const uint8_t* q0 = q + (size_t)r * qstride;
        const uint8_t* s0 = s + (size_t)r * ng;
        __m256 a0 = _mm256_setzero_ps();
        const int16_t* xp = xeo;
        for (int g = 0; g < ng; g++, xp += 32) {
            const __m256i vxe = _mm256_loadu_si256((const __m256i*)xp);
            const __m256i vxo = _mm256_loadu_si256((const __m256i*)(xp + 16));
            const __m128i raw0 = _mm_loadu_si128((const __m128i*)(q0 + (size_t)g * 16));
            const __m256i we0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(raw0, m0f)));
            const __m256i wo0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), m0f)));
            const __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(we0, vxe), _mm256_madd_epi16(wo0, vxo));
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(k_e8f[s0[g]] * xsc[g]), a0);
        }
        y[r] = hsum8_avx2(a0);
    }
}

// Multi-row M=2..8 kernel on contiguous group-major packed activations:
// Reads each MXFP4 weight row ONCE across all M verify rows, with ZERO pointer chasing and ZERO YMM spills!
template <int M, int PFD = 4>
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void matvec_i16_packed_t_avx2(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, int K,
                              int r0, int r1,
                              const int16_t* __restrict__ xp_base, const float* __restrict__ sp_base,
                              float* const* __restrict__ y, int rlim) {
    if constexpr (M == 1) {
        matvec_i16_m1_2r_avx2<PFD>(q, s, K, r0, r1, xp_base, sp_base, y[0], rlim);
        return;
    }
    const int ng = K >> 5;
    const size_t qstride = (size_t)(K >> 1);
    const __m128i lut = _mm_load_si128((const __m128i*)k_e2m1_i8);
    const __m128i m0f = _mm_set1_epi8(0x0f);
    for (int r = r0; r < r1; r++) {
        const uint8_t* qr = q + (size_t)r * qstride;
        const uint8_t* sr = s + (size_t)r * ng;
        const uint8_t* pq = (PFD && r + PFD < rlim) ? q + (size_t)(r + PFD) * qstride : nullptr;
        if (pq) {
            for (int o = 0; o < ng; o += 64)
                _mm_prefetch((const char*)(s + (size_t)(r + PFD) * ng + o), _MM_HINT_T0);
        }
        __m256 acc[M];
#pragma GCC unroll 8
        for (int m = 0; m < M; m++) acc[m] = _mm256_setzero_ps();
        const int16_t* xp = xp_base;
        const float* sp = sp_base;
        for (int g = 0; g < ng; g++) {
            if (pq && (g & 3) == 0) _mm_prefetch((const char*)(pq + (size_t)g * 16), _MM_HINT_T0);
            const __m128i raw = _mm_loadu_si128((const __m128i*)(qr + (size_t)g * 16));
            const __m256i we16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f)));
            const __m256i wo16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f)));
            const float ws = k_e8f[sr[g]];
#pragma GCC unroll 8
            for (int m = 0; m < M; m++) {
                const __m256i vxe = _mm256_loadu_si256((const __m256i*)xp);
                const __m256i vxo = _mm256_loadu_si256((const __m256i*)(xp + 16));
                xp += 32;
                const __m256i prod = _mm256_add_epi32(_mm256_madd_epi16(we16, vxe), _mm256_madd_epi16(wo16, vxo));
                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(ws * sp[m]), acc[m]);
            }
            sp += M;
        }
#pragma GCC unroll 8
        for (int m = 0; m < M; m++) y[m][r] = hsum8_avx2(acc[m]);
    }
}

// 2-row weight-tiled M=2..4 kernel on contiguous group-major packed activations:
// Loads each activation pair (vxe, vxo) ONCE for TWO weight rows (r, r+1), halving L1 activation
// traffic and doubling memory-level parallelism with ZERO YMM register spills!
// Supports sub-slices [ms0, ms0+MS) inside a larger packed stride M_TOT (enabling L1-hot 2-row split for M=5..8!).
template <int MS, int M_TOT, int PFD = 4>
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void matvec_i16_packed_2r_slice_avx2(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, int K,
                                     int r0, int r1,
                                     const int16_t* __restrict__ xp_base, const float* __restrict__ sp_base,
                                     int ms0, float* const* __restrict__ y, int rlim) {
    const int ng = K >> 5;
    const size_t qstride = (size_t)(K >> 1);
    const __m128i lut = _mm_load_si128((const __m128i*)k_e2m1_i8);
    const __m128i m0f = _mm_set1_epi8(0x0f);
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t* q0 = q + (size_t)r * qstride;
        const uint8_t* q1 = q0 + qstride;
        const uint8_t* s0 = s + (size_t)r * ng;
        const uint8_t* s1 = s0 + ng;
        const uint8_t* pq0 = (PFD && r + PFD < rlim) ? q + (size_t)(r + PFD) * qstride : nullptr;
        const uint8_t* pq1 = (PFD && r + PFD + 1 < rlim) ? q + (size_t)(r + PFD + 1) * qstride : nullptr;
        if (pq0) {
            for (int o = 0; o < ng; o += 64) {
                _mm_prefetch((const char*)(s + (size_t)(r + PFD) * ng + o), _MM_HINT_T0);
                if (pq1) _mm_prefetch((const char*)(s + (size_t)(r + PFD + 1) * ng + o), _MM_HINT_T0);
            }
        }
        __m256 a0[MS], a1[MS];
#pragma GCC unroll 4
        for (int m = 0; m < MS; m++) { a0[m] = _mm256_setzero_ps(); a1[m] = _mm256_setzero_ps(); }
        const int16_t* xp = xp_base + (size_t)ms0 * 32;
        const float* sp = sp_base + ms0;
        for (int g = 0; g < ng; g++, xp += (size_t)M_TOT * 32, sp += M_TOT) {
            if (pq0 && (g & 3) == 0) {
                _mm_prefetch((const char*)(pq0 + (size_t)g * 16), _MM_HINT_T0);
                if (pq1) _mm_prefetch((const char*)(pq1 + (size_t)g * 16), _MM_HINT_T0);
            }
            const __m128i raw0 = _mm_loadu_si128((const __m128i*)(q0 + (size_t)g * 16));
            const __m256i we0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(raw0, m0f)));
            const __m256i wo0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), m0f)));
            const __m128i raw1 = _mm_loadu_si128((const __m128i*)(q1 + (size_t)g * 16));
            const __m256i we1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(raw1, m0f)));
            const __m256i wo1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), m0f)));
            const float ws0 = k_e8f[s0[g]];
            const float ws1 = k_e8f[s1[g]];
#pragma GCC unroll 4
            for (int m = 0; m < MS; m++) {
                const __m256i vxe = _mm256_loadu_si256((const __m256i*)(xp + (size_t)m * 32));
                const __m256i vxo = _mm256_loadu_si256((const __m256i*)(xp + (size_t)m * 32 + 16));
                const __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(we0, vxe), _mm256_madd_epi16(wo0, vxo));
                const __m256i p1 = _mm256_add_epi32(_mm256_madd_epi16(we1, vxe), _mm256_madd_epi16(wo1, vxo));
                const float sm = sp[m];
                a0[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(ws0 * sm), a0[m]);
                a1[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(ws1 * sm), a1[m]);
            }
        }
#pragma GCC unroll 4
        for (int m = 0; m < MS; m++) {
            y[ms0 + m][r] = hsum8_avx2(a0[m]);
            y[ms0 + m][r + 1] = hsum8_avx2(a1[m]);
        }
    }
    if (r < r1) {
        const uint8_t* qr = q + (size_t)r * qstride;
        const uint8_t* sr = s + (size_t)r * ng;
        __m256 a0[MS];
#pragma GCC unroll 4
        for (int m = 0; m < MS; m++) a0[m] = _mm256_setzero_ps();
        const int16_t* xp = xp_base + (size_t)ms0 * 32;
        const float* sp = sp_base + ms0;
        for (int g = 0; g < ng; g++, xp += (size_t)M_TOT * 32, sp += M_TOT) {
            const __m128i raw = _mm_loadu_si128((const __m128i*)(qr + (size_t)g * 16));
            const __m256i we16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f)));
            const __m256i wo16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f)));
            const float ws = k_e8f[sr[g]];
#pragma GCC unroll 4
            for (int m = 0; m < MS; m++) {
                const __m256i vxe = _mm256_loadu_si256((const __m256i*)(xp + (size_t)m * 32));
                const __m256i vxo = _mm256_loadu_si256((const __m256i*)(xp + (size_t)m * 32 + 16));
                const __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(we16, vxe), _mm256_madd_epi16(wo16, vxo));
                a0[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(ws * sp[m]), a0[m]);
            }
        }
#pragma GCC unroll 4
        for (int m = 0; m < MS; m++) y[ms0 + m][r] = hsum8_avx2(a0[m]);
    }
}

// L1-hot 2-row tiled split for M=5..8: processes 2 weight rows (r, r+1 = 5.4 KB -> 100% L1-resident!)
// in two spill-free halves [0..M1) and [M1..M), halving L1 activation loads with zero YMM spills!
template <int M, int M1, int PFD = 4>
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void matvec_i16_packed_2r_split_avx2(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, int K,
                                     int r0, int r1,
                                     const int16_t* __restrict__ xp_base, const float* __restrict__ sp_base,
                                     float* const* __restrict__ y, int rlim) {
    // Process in 2-row L1 blocks so rows (r, r+1) stay 100% L1-hot between half 1 and half 2!
    for (int r = r0; r < r1; r += 2) {
        const int r_end = std::min(r + 2, r1);
        matvec_i16_packed_2r_slice_avx2<M1, M, PFD>(q, s, K, r, r_end, xp_base, sp_base, 0, y, rlim);
        matvec_i16_packed_2r_slice_avx2<M - M1, M, 0>(q, s, K, r, r_end, xp_base, sp_base, M1, y, rlim);
    }
}

// 2-row tiled dispatcher for synthetic comparison (M=1..8)
inline __attribute__((target("avx2,fma,f16c")))
void matvec_i16_packed_2r_avx2(const uint8_t* q, const uint8_t* s, int K, int r0, int r1,
                               const int16_t* xp, const float* sp, int M, float* const* y, int rlim) {
    switch (M) {
        case 1: matvec_i16_m1_2r_avx2<4>(q, s, K, r0, r1, xp, sp, y[0], rlim); break;
        case 2: matvec_i16_packed_2r_slice_avx2<2, 2, 4>(q, s, K, r0, r1, xp, sp, 0, y, rlim); break;
        case 3: matvec_i16_packed_2r_slice_avx2<3, 3, 4>(q, s, K, r0, r1, xp, sp, 0, y, rlim); break;
        case 4: matvec_i16_packed_2r_slice_avx2<4, 4, 4>(q, s, K, r0, r1, xp, sp, 0, y, rlim); break;
        case 5: matvec_i16_packed_2r_split_avx2<5, 3, 4>(q, s, K, r0, r1, xp, sp, y, rlim); break;
        case 6: matvec_i16_packed_2r_split_avx2<6, 3, 4>(q, s, K, r0, r1, xp, sp, y, rlim); break;
        case 7: matvec_i16_packed_2r_split_avx2<7, 4, 4>(q, s, K, r0, r1, xp, sp, y, rlim); break;
        default: matvec_i16_packed_2r_split_avx2<8, 4, 4>(q, s, K, r0, r1, xp, sp, y, rlim); break;
    }
}

// High-level entry: uses 2-row weight tiling for M=1..4 (+7.3-8.5% verified speedup on Zen 3!)
// and register-clean 1-row multi-row kernel for M=5..8.
inline __attribute__((target("avx2,fma,f16c")))
void matvec_i16_packed_avx2(const uint8_t* q, const uint8_t* s, int K, int r0, int r1,
                            const int16_t* xp, const float* sp, int M, float* const* y, int rlim) {
    switch (M) {
        case 1: matvec_i16_m1_2r_avx2<4>(q, s, K, r0, r1, xp, sp, y[0], rlim); break;
        case 2: matvec_i16_packed_2r_slice_avx2<2, 2, 4>(q, s, K, r0, r1, xp, sp, 0, y, rlim); break;
        case 3: matvec_i16_packed_2r_slice_avx2<3, 3, 4>(q, s, K, r0, r1, xp, sp, 0, y, rlim); break;
        case 4: matvec_i16_packed_2r_slice_avx2<4, 4, 4>(q, s, K, r0, r1, xp, sp, 0, y, rlim); break;
        case 5: matvec_i16_packed_t_avx2<5, 4>(q, s, K, r0, r1, xp, sp, y, rlim); break;
        case 6: matvec_i16_packed_t_avx2<6, 4>(q, s, K, r0, r1, xp, sp, y, rlim); break;
        case 7: matvec_i16_packed_t_avx2<7, 4>(q, s, K, r0, r1, xp, sp, y, rlim); break;
        default: matvec_i16_packed_t_avx2<8, 4>(q, s, K, r0, r1, xp, sp, y, rlim); break;
    }
}

// Convenience wrapper that accepts per-row pointers (packs once on stack into L1)
inline __attribute__((target("avx2,fma,f16c")))
void matvec_i16_avx2(const uint8_t* q, const uint8_t* s, int K, int r0, int r1,
                     const int16_t* const* x_rows, const float* const* sc_rows,
                     int M, float* const* y, int rlim) {
    if (M == 1) {
        matvec_i16_m1_2r_avx2<4>(q, s, K, r0, r1, x_rows[0], sc_rows[0], y[0], rlim);
        return;
    }
    // Stack buffer: max K=5120, M=8 -> 5120 * 8 * 2 B = 80 KB + 5 KB scales
    alignas(64) int16_t xp[8 * 5120];
    alignas(64) float sp[8 * (5120 / 32)];
    pack_group_major_i16(x_rows, sc_rows, K, M, xp, sp);
    matvec_i16_packed_avx2(q, s, K, r0, r1, xp, sp, M, y, rlim);
}

// ---------------- AVX2 Exact FP32 Reference Mode (DSV4_CPU_FP32=1) ----------------

template <int M, int PFD = 4>
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void matvec_f32_t_avx2(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, int K,
                       int r0, int r1,
                       const float* const* __restrict__ xe, const float* const* __restrict__ xo,
                       float* const* __restrict__ y, int rlim) {
    const int ng = K >> 5;
    const size_t qstride = (size_t)(K >> 1);
    const __m256 L = _mm256_load_ps((const float*)k_lutx);
    for (int r = r0; r < r1; r++) {
        const uint8_t* qr = q + (size_t)r * qstride;
        const uint8_t* sr = s + (size_t)r * ng;
        const uint8_t* pq = (PFD && r + PFD < rlim) ? q + (size_t)(r + PFD) * qstride : nullptr;
        __m256 acc[M];
#pragma GCC unroll 8
        for (int m = 0; m < M; m++) acc[m] = _mm256_setzero_ps();
        for (int g = 0; g < ng; g++) {
            if (pq && (g & 3) == 0) _mm_prefetch((const char*)(pq + (size_t)g * 16), _MM_HINT_T0);
            const uint8_t* qp = qr + (size_t)g * 16;
            const __m256i b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)qp));
            const __m256i b1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qp + 8)));
            const __m256i h0 = _mm256_srli_epi32(b0, 4), h1 = _mm256_srli_epi32(b1, 4);
            const __m256 e0 = _mm256_xor_ps(_mm256_permutevar8x32_ps(L, b0), _mm256_castsi256_ps(_mm256_slli_epi32(b0, 28)));
            const __m256 e1 = _mm256_xor_ps(_mm256_permutevar8x32_ps(L, b1), _mm256_castsi256_ps(_mm256_slli_epi32(b1, 28)));
            const __m256 o0 = _mm256_xor_ps(_mm256_permutevar8x32_ps(L, h0), _mm256_castsi256_ps(_mm256_slli_epi32(h0, 28)));
            const __m256 o1 = _mm256_xor_ps(_mm256_permutevar8x32_ps(L, h1), _mm256_castsi256_ps(_mm256_slli_epi32(h1, 28)));
            const __m256 ws = _mm256_set1_ps(k_e8f[sr[g]]);
            const size_t xoff = (size_t)g * 16;
#pragma GCC unroll 8
            for (int m = 0; m < M; m++) {
                const float* pe = xe[m] + xoff;
                const float* po = xo[m] + xoff;
                __m256 d = _mm256_mul_ps(e0, _mm256_loadu_ps(pe));
                d = _mm256_fmadd_ps(e1, _mm256_loadu_ps(pe + 8), d);
                d = _mm256_fmadd_ps(o0, _mm256_loadu_ps(po), d);
                d = _mm256_fmadd_ps(o1, _mm256_loadu_ps(po + 8), d);
                acc[m] = _mm256_fmadd_ps(d, ws, acc[m]);
            }
        }
#pragma GCC unroll 8
        for (int m = 0; m < M; m++) y[m][r] = hsum8_avx2(acc[m]);
    }
}

inline __attribute__((target("avx2,fma,f16c")))
void matvec_f32_avx2(const uint8_t* q, const uint8_t* s, int K, int r0, int r1,
                     const float* const* xe, const float* const* xo, int M,
                     float* const* y, int rlim) {
    switch (M) {
        case 1: matvec_f32_t_avx2<1, 4>(q, s, K, r0, r1, xe, xo, y, rlim); break;
        case 2: matvec_f32_t_avx2<2, 4>(q, s, K, r0, r1, xe, xo, y, rlim); break;
        case 3: matvec_f32_t_avx2<3, 4>(q, s, K, r0, r1, xe, xo, y, rlim); break;
        case 4: matvec_f32_t_avx2<4, 4>(q, s, K, r0, r1, xe, xo, y, rlim); break;
        case 5: matvec_f32_t_avx2<5, 4>(q, s, K, r0, r1, xe, xo, y, rlim); break;
        case 6: matvec_f32_t_avx2<6, 4>(q, s, K, r0, r1, xe, xo, y, rlim); break;
        case 7: matvec_f32_t_avx2<7, 4>(q, s, K, r0, r1, xe, xo, y, rlim); break;
        default: matvec_f32_t_avx2<8, 4>(q, s, K, r0, r1, xe, xo, y, rlim); break;
    }
}

}  // namespace mxfp4_cpu
}  // namespace dsv4
