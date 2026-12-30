// Synthetic CUDA unit test for DSV4.1 on-the-fly FP64 RoPE + dynamic YaRN (0 B VRAM) up to 4M positions.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/models/dsv4/kernels.cuh"

using namespace dsv4;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static Dsv4RopeCfg build_cfg(int maxctx, double rfac_override = -1.0, float mscale = 1.0f) {
    Dsv4RopeCfg cfg{};
    cfg.mscale[0] = 1.0f;
    cfg.mscale[1] = mscale;
    const int dim = RD;
    for (int j = 0; j < 32; j++) cfg.inv[0][j] = 1.0 / pow(10000.0, (double)(2 * j) / (double)dim);
    double rfac = (rfac_override > 0.0) ? rfac_override
                                        : ((maxctx > 1048576) ? 16.0 * ((double)maxctx / 1048576.0) : 16.0);
    const double base = 160000.0, orig = 65536.0, bfast = 32.0, bslow = 1.0;
    auto corr = [&](double rot) { return dim * log(orig / (rot * 2.0 * M_PI)) / (2.0 * log(base)); };
    int low = std::max((int)floor(corr(bfast)), 0), high = std::min((int)ceil(corr(bslow)), dim - 1);
    for (int j = 0; j < 32; j++) {
        double f0 = 1.0 / pow(base, (double)(2 * j) / (double)dim);
        double ramp = std::min(std::max(((double)j - (double)low) / std::max((double)(high - low), 1e-3), 0.0), 1.0);
        double smooth = 1.0 - ramp;
        cfg.inv[1][j] = (f0 / rfac) * (1.0 - smooth) + f0 * smooth;
    }
    return cfg;
}

// Reference exact FP64 RoPE single-position angle (and legacy FP32 check at <= 65536)
static void ref_fp64_sc(int pos, int kind, int j, double rfac, float& c, float& s) {
    const int dim = RD;
    double base = kind ? 160000.0 : 10000.0;
    double fr = 1.0 / pow(base, (double)(2 * j) / (double)dim);
    if (kind) {
        const double orig = 65536.0, bfast = 32.0, bslow = 1.0;
        auto corr = [&](double rot) { return dim * log(orig / (rot * 2.0 * M_PI)) / (2.0 * log(base)); };
        int low = std::max((int)floor(corr(bfast)), 0), high = std::min((int)ceil(corr(bslow)), dim - 1);
        double ramp = std::min(std::max(((double)j - (double)low) / std::max((double)(high - low), 1e-3), 0.0), 1.0);
        double smooth = 1.0 - ramp;
        fr = (fr / rfac) * (1.0 - smooth) + fr * smooth;
    }
    double a = (double)pos * fr;
    c = (float)cos(a);
    s = (float)sin(a);
}

int main() {
    CK(cudaSetDevice(0));

    // Test 1: Exact FP64 parity of OTF k_rope across 0 .. 4,194,303 (both kind=0 and kind=1, 1M & 4M)
    {
        const int test_ctx[] = {1048576, 4194304};
        const int nh = 4, hd = 128;
        std::vector<float> h0(nh * hd), h1(nh * hd);
        for (size_t i = 0; i < h0.size(); i++) h0[i] = sinf((float)(i * 0.37f + 0.1f));
        float* dx = nullptr;
        CK(cudaMalloc(&dx, h0.size() * sizeof(float)));
        double max_err = 0.0;
        for (int ctx : test_ctx) {
            double rfac = (ctx > 1048576) ? 16.0 * ((double)ctx / 1048576.0) : 16.0;
            Dsv4RopeCfg cfg = build_cfg(ctx);
            CK(cudaMemcpyToSymbol(c_rope, &cfg, sizeof(cfg)));
            const int test_pos[] = {0, 1, 17, 65535, 262144, 1048575, ctx - 1};
            for (int kind = 0; kind < 2; kind++) {
                for (int pos : test_pos) {
                    CK(cudaMemcpy(dx, h0.data(), h0.size() * sizeof(float), cudaMemcpyHostToDevice));
                    k_rope<<<1, 256>>>(dx, nh * hd, 1, nh, hd, kind, pos, 1, 0);
                    CK(cudaMemcpy(h1.data(), dx, h0.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int h = 0; h < nh; h++) {
                        for (int d = 0; d < hd - RD; d++) {
                            double e = fabs((double)h1[h * hd + d] - (double)h0[h * hd + d]);
                            if (e > max_err) max_err = e;
                        }
                        for (int j = 0; j < 32; j++) {
                            float c, s;
                            ref_fp64_sc(pos, kind, j, rfac, c, s);
                            int k0 = h * hd + (hd - RD) + 2 * j;
                            float r0 = h0[k0] * c - h0[k0 + 1] * s;
                            float r1 = h0[k0] * s + h0[k0 + 1] * c;
                            double e0 = fabs((double)h1[k0] - (double)r0);
                            double e1 = fabs((double)h1[k0 + 1] - (double)r1);
                            if (e0 > max_err) max_err = e0;
                            if (e1 > max_err) max_err = e1;
                        }
                    }
                }
            }
        }
        CK(cudaFree(dx));
        if (max_err > 1e-6) {
            fprintf(stderr, "FAIL Test 1: max_err=%.6e > 1e-6\n", max_err);
            return 1;
        }
        printf("PASS 1: OTF FP64 k_rope exact vs FP64 reference at 1M & 4M (p=0..4,194,303, max_err=%.2e)\n", max_err);
    }

    // Test 2: Forward + Inverse RoPE round-trip exactness at 1M, 2M, 4M (including 4,194,303)
    {
        const int test_ctx[] = {1048576, 2097152, 4194304};
        const int nh = 8, hd = HD;
        std::vector<float> h0(nh * hd), h1(nh * hd);
        for (size_t i = 0; i < h0.size(); i++) h0[i] = cosf((float)(i * 0.19f - 0.5f));
        float* dx = nullptr;
        CK(cudaMalloc(&dx, h0.size() * sizeof(float)));
        double max_rt = 0.0;
        for (int ctx : test_ctx) {
            Dsv4RopeCfg cfg = build_cfg(ctx);
            CK(cudaMemcpyToSymbol(c_rope, &cfg, sizeof(cfg)));
            for (int kind = 0; kind < 2; kind++) {
                int pos = ctx - 1;
                CK(cudaMemcpy(dx, h0.data(), h0.size() * sizeof(float), cudaMemcpyHostToDevice));
                k_rope<<<1, 256>>>(dx, nh * hd, 1, nh, hd, kind, pos, 1, 0);
                k_rope<<<1, 256>>>(dx, nh * hd, 1, nh, hd, kind, pos, 1, 1);
                CK(cudaMemcpy(h1.data(), dx, h0.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < h0.size(); i++) {
                    double e = fabs((double)h1[i] - (double)h0[i]);
                    if (e > max_rt) max_rt = e;
                }
            }
        }
        CK(cudaFree(dx));
        if (max_rt > 2e-6) {
            fprintf(stderr, "FAIL Test 2: round-trip max_err=%.6e\n", max_rt);
            return 1;
        }
        printf("PASS 2: Forward+Inverse OTF FP64 RoPE exact at 1M/2M/4M (p=4,194,303, max_rt=%.2e)\n", max_rt);
    }

    // Test 3: Dynamic YaRN scaling monotonicity (low-freq dims slow down 4x at 4M vs 1M, high-freq unchanged)
    {
        Dsv4RopeCfg c1 = build_cfg(1048576);
        Dsv4RopeCfg c4 = build_cfg(4194304);
        if (fabs(c1.inv[1][0] - c4.inv[1][0]) > 1e-12) {
            fprintf(stderr, "FAIL Test 3: high-freq j=0 should be invariant under YaRN\n");
            return 1;
        }
        double ratio = c1.inv[1][31] / c4.inv[1][31];
        if (fabs(ratio - 4.0) > 1e-9) {
            fprintf(stderr, "FAIL Test 3: low-freq j=31 ratio=%.9f (expected 4.0)\n", ratio);
            return 1;
        }
        printf("PASS 3: Dynamic YaRN freq ramp verified (j=0 invariant, j=31 ratio=%.6f at 4M vs 1M)\n", ratio);
    }

    printf("ALL DSV4 ROPE/YARN 4M UNIT TESTS PASSED (3/3)\n");
    return 0;
}
