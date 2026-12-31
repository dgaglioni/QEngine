// Synthetic unit test for DsparkOpt per-R exponentially-weighted binned WLS + calibration.
// Verifies immunity to narrow-R slope collapse, fast convergence on both hybrid and all-VRAM rigs,
// and robustness against 200 ms OS/thermal jitter spikes.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace dsv4 {
static constexpr int NL = 40;
static constexpr int MAXR = 8;
static constexpr int TOPK = 6;
}
#include "src/models/dsv4/xray_dsv4.h"

int main() {
    using namespace dsv4;
    int fails = 0;

    // Test 1: Hybrid 4x3090 rig (true a=10.3, b=12.5) with 60 consecutive narrow R=2..3 passes after initial exploration
    {
        DsparkOpt opt;
        opt.reset();
        // Initial spread across R=1..6 (like warmup)
        for (int r = 1; r <= 6; r++)
            for (int k = 0; k < 4; k++)
                opt.observe_pass(r, 10.3 + 12.5 * r + ((k & 1) ? 1.5 : -1.5));
        // Now 60 consecutive narrow R=2..3 passes (previously collapsed b from 12.5 -> 5.56!)
        for (int i = 0; i < 60; i++) {
            int r = (i % 3 == 0) ? 3 : 2;
            double noise = ((i % 5) - 2) * 2.0;  // realistic +/-4 ms hit-rate jitter
            opt.observe_pass(r, 10.3 + 12.5 * r + noise);
        }
        bool ok = std::abs(opt.a - 10.3) < 1.5 && std::abs(opt.b - 12.5) < 1.5;
        printf("[%s] Test 1 (Hybrid narrow-R stability): a=%.2f (true 10.3), b=%.2f (true 12.5)\n",
               ok ? "PASS" : "FAIL", opt.a, opt.b);
        if (!ok) fails++;

        // Verify choose_nd picks optimal k* against true rate on calibrated probabilities
        float p_low[5] = {0.45f, 0.80f, 0.80f, 0.80f, 0.80f};
        int k_low = opt.choose_nd(5, p_low);
        // At a=10.3, b=12.5: k=0 -> 1/22.8=0.0439; k=1 -> 1.45/35.3=0.0411 -> must prune to 0!
        float p_hi[5] = {0.95f, 0.92f, 0.90f, 0.30f, 0.20f};
        int k_hi = opt.choose_nd(5, p_hi);
        // k=0: 1/22.8=.0439; k=1: 1.95/35.3=.0552; k=2: 2.824/47.8=.0591; k=3: 3.611/60.3=.0599; k=4: 3.847/72.8=.0528 -> k*=3!
        bool ok_k = (k_low == 0 && k_hi == 3);
        printf("[%s] Test 1b (choose_nd optimality): k_low=%d (want 0), k_hi=%d (want 3)\n",
               ok_k ? "PASS" : "FAIL", k_low, k_hi);
        if (!ok_k) fails++;
    }

    // Test 2: All-VRAM / high-BW rig (true a=8.0, b=1.5) adapts cleanly from hybrid prior (11, 11)
    {
        DsparkOpt opt;
        opt.reset();
        for (int i = 0; i < 40; i++) {
            int r = 1 + (i % 6);
            opt.observe_pass(r, 8.0 + 1.5 * r + ((i & 1) ? 0.3 : -0.3));
        }
        bool ok = std::abs(opt.a - 8.0) < 1.0 && std::abs(opt.b - 1.5) < 0.8;
        printf("[%s] Test 2 (All-VRAM adaptation): a=%.2f (true 8.0), b=%.2f (true 1.5)\n",
               ok ? "PASS" : "FAIL", opt.a, opt.b);
        if (!ok) fails++;

        // On all-VRAM (b=1.5), even p=0.45 is profitable: 1/9.5=0.1053 vs 1.45/11.0=0.1318!
        float p_med[5] = {0.45f, 0.50f, 0.50f, 0.10f, 0.10f};
        int k_vram = opt.choose_nd(5, p_med);
        bool ok_v = (k_vram >= 1 && k_vram <= 3);
        printf("[%s] Test 2b (All-VRAM aggressiveness): k_vram=%d (want 1..3)\n",
               ok_v ? "PASS" : "FAIL", k_vram);
        if (!ok_v) fails++;
    }

    // Test 3: Severe 250 ms OS/GC jitter spikes suppressed by Huber clipping
    {
        DsparkOpt opt;
        opt.reset();
        for (int i = 0; i < 60; i++) {
            int r = 1 + (i % 6);
            double spike = (i % 15 == 7) ? 250.0 : 0.0;
            opt.observe_pass(r, 10.0 + 12.0 * r + spike);
        }
        bool ok = std::abs(opt.a - 10.0) < 2.5 && std::abs(opt.b - 12.0) < 2.0;
        printf("[%s] Test 3 (250 ms spike immunity): a=%.2f (true 10.0), b=%.2f (true 12.0)\n",
               ok ? "PASS" : "FAIL", opt.a, opt.b);
        if (!ok) fails++;
    }

    // Test 4: DsparkOpt v2 (mode=2, GLM DFlashOpt v2 RLS + online cal_eff) collinear stability & bias correction
    {
        DsparkOpt opt;
        opt.mode = 2;
        opt.enabled = true;
        opt.reset();
        for (int i = 0; i < 60; i++) {
            int r = (i % 4 == 0) ? 1 : (i % 4 == 1) ? 3 : 6;
            double spike = (i == 20) ? 180.0 : 0.0;
            opt.observe_pass(r, 12.0 + 9.5 * r + spike);
        }
        bool ok_rls = std::abs(opt.a - 12.0) < 2.0 && std::abs(opt.b - 9.5) < 1.5;
        // Feed over-confident raw_p (raw 0.90 but actual accept only ~0.45): cal_eff must rise > 1.25 to discount!
        float p_over[5] = {0.90f, 0.90f, 0.90f, 0.90f, 0.90f};
        for (int i = 0; i < 40; i++) opt.observe_accept(5, (i % 2 == 0) ? 1 : 0, p_over);
        bool ok_cal = (opt.cal_eff > 1.25 && opt.cal_eff <= 2.20);
        int k_disc = opt.choose_nd(5, p_over);
        bool ok_k = (k_disc <= 2);
        printf("[%s] Test 4 (DsparkOpt v2 RLS + cal_eff): a=%.2f (12.0) b=%.2f (9.5) cal_eff=%.2f k=%d\n",
               (ok_rls && ok_cal && ok_k) ? "PASS" : "FAIL", opt.a, opt.b, opt.cal_eff, k_disc);
        if (!(ok_rls && ok_cal && ok_k)) fails++;
    }

    printf("dsv4_dfopt_unit: %s (failures=%d)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}
