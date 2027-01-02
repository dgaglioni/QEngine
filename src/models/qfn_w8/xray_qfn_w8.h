#pragma once
// Qwen3.8-Flash-Next W8A16 X-Ray Diagnostics v2.1, Behavioral/Numerical Telemetry,
// Multi-GPU %globaltimer Rank-Skew Stamping, and Online Huber-Clamped 2-Param RLS Speculative Pruning.
//
// Zero-bloat contract:
// - Set -DQFN_W8_XRAY_BUILD=0 (prod CMake default: -DQE_QFN_W8_XRAY_BUILD=OFF) to compile-strip ALL X-Ray
//   device kernels, host state updates, and diagnostic hooks cleanly (0 X-Ray symbols in libqflash_w8.so).
// - When QFN_W8_XRAY_BUILD=1 and FLASH_XRAY=0 / FLASH_XRAY_BEH=0 / FLASH_STAMP=0 (runtime default),
//   every hook sits behind a single QFN_W8_XRAY_UNLIKELY(g_qfn_xray_any) branch with 0 B VRAM allocated.
//
// Controls (reloadable live via qe_reload_knobs()):
//   FLASH_XRAY=1              : Per-layer (48 trunk + MTP), per-R OLS, CPU worker straggler & EC telemetry
//   FLASH_XRAY_BEH=1          : Target-logit Shannon entropy H(p), top-1 prob, top1-top2 margin (split by
//                               accepted vs draft-rejection point) + 48-layer residual RMS / abs_max / NaN sentinel
//   FLASH_XRAY_STEPS=N        : Auto-dump summary every N steps (0 = C API / destroy only)
//   FLASH_XRAY_LAYER_TRACE=1  : Embed per-layer deltas (+ RMS/abs_max if BEH=1) into JSONL flight recorder
//   FLASH_XRAY_JSONL=PATH     : Per-step JSONL flight recorder
//   FLASH_FUTREC=PATH         : Routing + residency binary dump for Belady optimal cache oracle
//   FLASH_STAMP=4             : Multi-GPU %globaltimer barrier-anchored rank-skew -> FLASH_STAMP_DUMP
//   FLASH_DF_OPT=0|1|2        : Online Huber-clamped (+-30 ms) 2-param RLS marginal-cost draft pruning (default 0)

#ifndef QFN_W8_XRAY_BUILD
#define QFN_W8_XRAY_BUILD 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define QFN_W8_XRAY_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define QFN_W8_XRAY_UNLIKELY(x) (!!(x))
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace flash {

// ---- Always-compiled: Online Huber-Clamped (+-30 ms) 2-Param RLS Speculative Pruning (FLASH_DF_OPT=0|1|2) ----
// Models single-seq verify-pass latency T(R) = a + b * R (R = 1 + k verified rows) with Huber clamping (+-30 ms)
// so transient host/PCIe jitter never corrupts slope b, paired with online per-position conditional acceptance
// probabilities p_j = P(accept draft j | accepted 0..j-1). Zero KL impact (pure draft count selection).
struct QfnDfOpt {
    static constexpr int kMaxK = 8;
    int mode = 0;                 // 0 = off, 1 = binned Huber WLS, 2 = Huber RLS (anchored at R=1,6)
    double a = 7.0;               // fixed pass overhead (ms)
    double b = 2.5;               // marginal cost per extra verify row (ms)
    double a0 = 7.0, b0 = 2.5;
    double huber_delta = 30.0;    // +-30 ms Huber outlier clamp
    double bin_t[kMaxK + 2] = {};
    double bin_w[kMaxK + 2] = {};
    double bin_decay = 0.985;
    double rls_w = 0.0, rls_m = 0.0, rls_m2 = 0.0, rls_y = 0.0, rls_my = 0.0;
    double rls_decay = 0.97;
    double acc_num[kMaxK] = {};   // smoothed conditional acceptance hits at draft pos j
    double acc_den[kMaxK] = {};   // smoothed conditional acceptance trials at draft pos j
    long n_obs = 0;
    long k_hist[kMaxK + 1] = {};
    double pred_err_sum = 0.0;

    QfnDfOpt() { reset(); }

    void reset() {
        a = a0; b = b0;
        for (int r = 1; r <= kMaxK + 1; r++) { bin_t[r] = a0 + b0 * (double)r; bin_w[r] = 0.0; }
        rls_w = rls_m = rls_m2 = rls_y = rls_my = 0.0;
        for (int j = 0; j < kMaxK; j++) { acc_num[j] = 4.0 * std::pow(0.78, j + 1); acc_den[j] = 4.0; }
        for (int k = 0; k <= kMaxK; k++) k_hist[k] = 0;
        n_obs = 0;
        pred_err_sum = 0.0;
    }

    void refit() {
        if (mode == 2 && rls_w > 0.5) {
            const double w_pr = 1.0;
            const double y1 = a0 + 1.0 * b0, y6 = a0 + 6.0 * b0;
            const double Sw  = rls_w  + 2.0 * w_pr;
            const double Sm  = rls_m  + w_pr * (1.0 + 6.0);
            const double Sm2 = rls_m2 + w_pr * (1.0 + 36.0);
            const double Sy  = rls_y  + w_pr * (y1 + y6);
            const double Smy = rls_my + w_pr * (1.0 * y1 + 6.0 * y6);
            const double det = Sw * Sm2 - Sm * Sm;
            if (det > 1e-6) {
                const double slope = (Sw * Smy - Sm * Sy) / det;
                const double inter = (Sy - slope * Sm) / Sw;
                a = std::clamp(inter, 1.5, 250.0);
                b = std::clamp(slope, 0.1, 80.0);
            }
            return;
        }
        double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        int nbins = 0;
        for (int r = 1; r <= kMaxK + 1; r++) {
            if (bin_w[r] <= 0.0) continue;
            nbins++;
            const double w = std::min(bin_w[r], 25.0);
            const double x = (double)r, y = bin_t[r];
            sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
        }
        const double wp = (nbins >= 2 && sw >= 10.0) ? (0.25 / (1.0 + 0.1 * sw)) : 0.5;
        for (int r : {1, 6}) {
            const double yr = a0 + b0 * (double)r;
            sw += wp; sx += wp * r; sy += wp * yr; sxx += wp * r * r; sxy += wp * r * yr;
        }
        const double det = sw * sxx - sx * sx;
        if (det > 1e-9) {
            a = std::clamp((sxx * sy - sx * sxy) / det, 1.5, 250.0);
            b = std::clamp((sw * sxy - sx * sy) / det, 0.1, 80.0);
        }
    }

    void observe(int k_ver, double pass_ms, int accepted) {
        const int R = k_ver + 1;
        if (R >= 1 && R <= kMaxK + 1 && pass_ms > 0.1 && pass_ms < 5000.0) {
            const double yhat = a + b * (double)R;
            const double err = pass_ms - yhat;
            pred_err_sum += std::abs(err);
            const double hw = (std::abs(err) <= huber_delta) ? 1.0 : (huber_delta / std::abs(err));
            if (mode == 2) {
                rls_w  = rls_w  * rls_decay + hw;
                rls_m  = rls_m  * rls_decay + hw * (double)R;
                rls_m2 = rls_m2 * rls_decay + hw * (double)R * (double)R;
                rls_y  = rls_y  * rls_decay + hw * pass_ms;
                rls_my = rls_my * rls_decay + hw * (double)R * pass_ms;
            }
            if (bin_w[R] <= 0.0) { bin_t[R] = pass_ms; bin_w[R] = 1.0; }
            else {
                const double berr = pass_ms - bin_t[R];
                const double bhw = (std::abs(berr) <= huber_delta) ? 1.0 : (huber_delta / std::abs(berr));
                const double nw = bin_w[R] * bin_decay + bhw;
                bin_t[R] = (bin_t[R] * bin_w[R] * bin_decay + pass_ms * bhw) / nw;
                bin_w[R] = std::min(nw, 50.0);
            }
            n_obs++;
            refit();
        }
        // Conditional acceptance update: draft position j was tested iff j < k_ver && j <= accepted
        const int acc = std::clamp(accepted, 0, std::max(0, k_ver));
        for (int j = 0; j < k_ver && j < kMaxK; j++) {
            if (j <= acc) {
                acc_num[j] = 0.97 * acc_num[j] + (j < acc ? 1.0 : 0.0);
                acc_den[j] = 0.97 * acc_den[j] + 1.0;
            }
        }
    }

    int choose_k(int kmin, int kmax) {
        const int lo = std::clamp(kmin, 0, kMaxK);
        const int hi = std::clamp(kmax, lo, kMaxK);
        double best_rate = -1.0;
        int best_k = lo;
        double cum = 1.0, etok = 1.0;
        for (int k = 0; k <= hi; k++) {
            if (k > 0) {
                const double pj = std::clamp(acc_num[k - 1] / std::max(0.5, acc_den[k - 1]), 0.05, 0.98);
                cum *= pj;
                etok += cum;
            }
            if (k >= lo) {
                const double cost = std::max(0.5, a + b * (double)(k + 1));
                const double rate = etok / cost;
                if (rate > best_rate) { best_rate = rate; best_k = k; }
            }
        }
        // Gentle periodic exploration (+1 every 32 steps) so OLS sees multiple R points cleanly
        if (n_obs > 0 && (n_obs & 31) == 0 && best_k < hi) best_k++;
        if (best_k >= 0 && best_k <= kMaxK) k_hist[best_k]++;
        return best_k;
    }
};

// ---- Behavioral Telemetry Shared Device/Host Buffer Layouts (POD) ----
static constexpr int kQfnXrayMaxLayers = 49;  // 48 trunk + 1 MTP
static constexpr int kQfnXrayMaxRows = 17;    // MAXP verify rows
static constexpr uint32_t kQfnStampMagic = 0x38574651u;   // "QFW8"
static constexpr uint32_t kQfnFutrecMagic = 0x384E4651u;  // "QFN8"

// Per-layer residual sentinel written by k_qfn_xray_hstate_rms (FLASH_XRAY_BEH=1)
struct alignas(16) XrayLayerBeh {
    float sum_sq;
    float abs_max;
    uint32_t nan_inf;
    uint32_t count;
};

// Per-row target-logit partial statistics on one TP vocab shard (aggregated across TP ranks on host)
struct alignas(16) XrayLogitRowPartial {
    float max1;
    float max2;
    double sum_exp;
    double sum_p_logp;  // sum( (logit - max1) * exp(logit - max1) )
    uint32_t nan_inf;
    uint32_t count;
};

struct alignas(64) XrayBehBuf {
    XrayLayerBeh layers[kQfnXrayMaxLayers];
    XrayLogitRowPartial logits[kQfnXrayMaxRows];
    int last_rows;
};

struct XrayStampRec {
    uint64_t gt_ns;      // %globaltimer nanoseconds
    uint32_t step;
    uint16_t site;       // 0=step_begin, 1=layer_begin, 2=post_attn, 3=post_moe, 4=head_end, 5=step_end
    uint16_t layer;
};

#if QFN_W8_XRAY_BUILD

inline bool g_qfn_xray_any = false;

struct XrayLayerAcc {
    long calls = 0;
    long ec_touch = 0;
    long ec_miss = 0;
    long cpu_jobs = 0;
    double rms_sum = 0.0;
    float abs_max = 0.0f;
    long nan_inf = 0;
};

struct XrayRAcc {
    long calls = 0;
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
    long tok_emitted = 0;
    long ec_miss = 0;
};

struct XrayBehAcc {
    long acc_rows = 0, rej_rows = 0;
    double acc_H_bits = 0.0, rej_H_bits = 0.0;
    double acc_top1 = 0.0, rej_top1 = 0.0;
    double acc_margin = 0.0, rej_margin = 0.0;
    long logit_nan_inf = 0;
};

struct XrayQfnState {
    bool on = false;
    bool beh_on = false;
    bool layer_trace = false;
    int dump_every = 0;
    int stamp_mode = 0;       // 0 = off, 4 = %globaltimer
    std::string jsonl_path;
    std::string futrec_path;
    std::string stamp_path;
    FILE* jsonl_fp = nullptr;
    FILE* futrec_fp = nullptr;
    int rank = 0;
    int ngpu = 1;
    long steps = 0;
    XrayLayerAcc layer[kQfnXrayMaxLayers];
    XrayRAcc by_r[kQfnXrayMaxRows + 1];
    XrayBehAcc beh;
    XrayBehBuf* beh_h = nullptr;
    XrayBehBuf* beh_d = nullptr;
    XrayStampRec* stamps_h = nullptr;
    XrayStampRec* stamps_d = nullptr;
    uint32_t* stamp_idx_d = nullptr;
    uint32_t stamp_cap = 0;
    std::mutex mu;

    void configure_from_env(int r, int ng) {
        rank = r; ngpu = ng;
        auto ei = [](const char* k, int d) {
            const char* v = getenv(k);
            return (v && *v) ? atoi(v) : d;
        };
        on = ei("FLASH_XRAY", 0) != 0;
        beh_on = ei("FLASH_XRAY_BEH", 0) != 0;
        layer_trace = ei("FLASH_XRAY_LAYER_TRACE", 0) != 0;
        dump_every = std::max(0, ei("FLASH_XRAY_STEPS", 0));
        stamp_mode = std::max(0, ei("FLASH_STAMP", 0));
        if (const char* p = getenv("FLASH_XRAY_JSONL"); p && *p) jsonl_path = p;
        else jsonl_path.clear();
        if (const char* p = getenv("FLASH_FUTREC"); p && *p) futrec_path = p;
        else futrec_path.clear();
        if (const char* p = getenv("FLASH_STAMP_DUMP"); p && *p) stamp_path = p;
        else stamp_path.clear();
        if (beh_on || !jsonl_path.empty() || !futrec_path.empty()) on = true;
        g_qfn_xray_any = on || beh_on || (stamp_mode > 0);
        if (rank == 0 && !jsonl_path.empty() && !jsonl_fp) {
            jsonl_fp = fopen(jsonl_path.c_str(), "a");
        }
        if (futrec_fp) { fclose(futrec_fp); futrec_fp = nullptr; }
        if (!futrec_path.empty()) {
            const std::string fp = (ngpu > 1) ? (futrec_path + ".r" + std::to_string(rank) + ".bin") : futrec_path;
            futrec_fp = fopen(fp.c_str(), "wb");
            if (futrec_fp) {
                const uint32_t hdr[4] = {kQfnFutrecMagic, (uint32_t)rank, (uint32_t)ngpu, 48u};
                fwrite(hdr, sizeof(uint32_t), 4, futrec_fp);
                fflush(futrec_fp);
            }
        }
    }

    void record_layer_ec(int li, long touch, long miss) {
        if (li >= 0 && li < kQfnXrayMaxLayers) {
            layer[li].ec_touch += touch;
            layer[li].ec_miss += miss;
        }
    }

    // Write compact per-layer Belady cache-oracle trace record:
    //   [u32 step, u16 layer, u16 n_touched, u16 n_cold_total, u16 n_resident] + n_touched * [u16 local_gid, u16 was_res]
    void write_futrec(uint32_t step, uint16_t li, uint16_t n_cold_tot, uint16_t n_res,
                      const std::vector<uint32_t>& items) {
        if (!futrec_fp || items.empty()) return;
        const uint32_t rec_hdr[3] = {
            step,
            ((uint32_t)li) | (((uint32_t)items.size()) << 16),
            ((uint32_t)n_cold_tot) | (((uint32_t)n_res) << 16)
        };
        fwrite(rec_hdr, sizeof(uint32_t), 3, futrec_fp);
        fwrite(items.data(), sizeof(uint32_t), items.size(), futrec_fp);
        fflush(futrec_fp);
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu);
        steps = 0;
        for (int i = 0; i < kQfnXrayMaxLayers; i++) layer[i] = XrayLayerAcc{};
        for (int r = 0; r <= kQfnXrayMaxRows; r++) by_r[r] = XrayRAcc{};
        beh = XrayBehAcc{};
    }

    void record_step(int R, double wall_ms, double gpu_ms, int emitted, long ec_miss,
                     const double* row_H = nullptr, const double* row_p1 = nullptr,
                     const double* row_mg = nullptr, long logit_nf = 0) {
        std::lock_guard<std::mutex> lk(mu);
        steps++;
        const int ri = std::clamp(R, 0, kQfnXrayMaxRows);
        by_r[ri].calls++;
        by_r[ri].wall_ms += wall_ms;
        by_r[ri].gpu_ms += gpu_ms;
        by_r[ri].tok_emitted += emitted;
        by_r[ri].ec_miss += ec_miss;
        if (beh_on && beh_h) {
            for (int li = 0; li < kQfnXrayMaxLayers; li++) {
                const auto& lb = beh_h->layers[li];
                if (lb.count > 0) {
                    layer[li].calls++;
                    layer[li].rms_sum += std::sqrt((double)lb.sum_sq / (double)lb.count);
                    layer[li].abs_max = std::max(layer[li].abs_max, lb.abs_max);
                    layer[li].nan_inf += (long)lb.nan_inf;
                }
            }
            if (row_H && row_p1 && row_mg) {
                beh.logit_nan_inf += logit_nf;
                // Emitted tokens = 1 + accepted drafts; rows [0, accepted) are accepted drafts,
                // row [accepted] (when accepted < R - 1) is the exact draft-rejection point!
                const int accepted = std::max(0, emitted - 1);
                for (int r = 0; r < R && r < kQfnXrayMaxRows; r++) {
                    if (r < accepted) {
                        beh.acc_rows++;
                        beh.acc_H_bits += row_H[r];
                        beh.acc_top1 += row_p1[r];
                        beh.acc_margin += row_mg[r];
                    } else if (r == accepted) {
                        beh.rej_rows++;
                        beh.rej_H_bits += row_H[r];
                        beh.rej_top1 += row_p1[r];
                        beh.rej_margin += row_mg[r];
                    }
                }
            }
        }
        if (rank == 0 && jsonl_fp) {
            fprintf(jsonl_fp,
                    "{\"type\":\"decode_step\",\"step\":%ld,\"R\":%d,\"emitted\":%d,\"wall_ms\":%.3f,\"gpu_ms\":%.3f,\"ec_miss\":%ld",
                    steps, R, emitted, wall_ms, gpu_ms, ec_miss);
            if (beh_on && row_H) {
                fprintf(jsonl_fp, ",\"H0_bits\":%.4f,\"top1_0\":%.4f,\"margin_0\":%.4f", row_H[0], row_p1[0], row_mg[0]);
            }
            if (layer_trace && beh_on && beh_h) {
                fprintf(jsonl_fp, ",\"layer_rms\":[");
                for (int li = 0; li < 48; li++) {
                    const auto& lb = beh_h->layers[li];
                    const double rms = lb.count > 0 ? std::sqrt((double)lb.sum_sq / (double)lb.count) : 0.0;
                    fprintf(jsonl_fp, "%s%.3f", li ? "," : "", rms);
                }
                fprintf(jsonl_fp, "]");
            }
            fprintf(jsonl_fp, "}\n");
            fflush(jsonl_fp);
        }
        if (rank == 0 && dump_every > 0 && (steps % dump_every) == 0) {
            const std::string s = format_summary_json();
            fprintf(stderr, "[qfn-xray] step %ld: %s\n", steps, s.c_str());
        }
    }

    std::string format_summary_json(const QfnDfOpt* dfo = nullptr) const {
        std::ostringstream o;
        o << "{\"schema\":\"qfn-w8-xray-2.1\",\"rank\":" << rank << ",\"ngpu\":" << ngpu
          << ",\"steps\":" << steps << ",\"beh_on\":" << (beh_on ? "true" : "false") << ",\"by_r\":{";
        bool first = true;
        for (int r = 1; r <= kQfnXrayMaxRows; r++) {
            const auto& x = by_r[r];
            if (!x.calls) continue;
            if (!first) o << ",";
            first = false;
            o << "\"" << r << "\":{\"calls\":" << x.calls
              << ",\"wall_ms\":" << (x.wall_ms / x.calls)
              << ",\"gpu_ms\":" << (x.gpu_ms / x.calls)
              << ",\"tok_per_step\":" << ((double)x.tok_emitted / x.calls)
              << ",\"ec_miss\":" << ((double)x.ec_miss / x.calls) << "}";
        }
        o << "},\"layers\":[";
        for (int li = 0; li < 48; li++) {
            if (li) o << ",";
            const auto& L = layer[li];
            const double rms = (L.calls > 0) ? (L.rms_sum / L.calls) : 0.0;
            o << "{\"l\":" << li << ",\"ec_touch\":" << L.ec_touch << ",\"ec_miss\":" << L.ec_miss
              << ",\"rms\":" << rms << ",\"abs_max\":" << L.abs_max << ",\"nan_inf\":" << L.nan_inf << "}";
        }
        o << "]";
        if (beh_on) {
            long h_nan = 0;
            double max_rms = 0.0;
            float max_abs = 0.0f;
            for (int li = 0; li < 48; li++) {
                h_nan += layer[li].nan_inf;
                if (layer[li].calls > 0) max_rms = std::max(max_rms, layer[li].rms_sum / layer[li].calls);
                max_abs = std::max(max_abs, layer[li].abs_max);
            }
            o << ",\"behavioral\":{\"acc_rows\":" << beh.acc_rows
              << ",\"acc_H_bits\":" << (beh.acc_rows ? beh.acc_H_bits / beh.acc_rows : 0.0)
              << ",\"acc_top1\":" << (beh.acc_rows ? beh.acc_top1 / beh.acc_rows : 0.0)
              << ",\"acc_margin\":" << (beh.acc_rows ? beh.acc_margin / beh.acc_rows : 0.0)
              << ",\"rej_rows\":" << beh.rej_rows
              << ",\"rej_H_bits\":" << (beh.rej_rows ? beh.rej_H_bits / beh.rej_rows : 0.0)
              << ",\"rej_top1\":" << (beh.rej_rows ? beh.rej_top1 / beh.rej_rows : 0.0)
              << ",\"rej_margin\":" << (beh.rej_rows ? beh.rej_margin / beh.rej_rows : 0.0)
              << ",\"logit_nan_inf\":" << beh.logit_nan_inf
              << ",\"hstate_max_rms\":" << max_rms
              << ",\"hstate_max_abs\":" << max_abs
              << ",\"hstate_nan_inf\":" << h_nan << "}";
        }
        if (dfo && dfo->mode > 0) {
            o << ",\"df_opt\":{\"mode\":" << dfo->mode << ",\"a_ms\":" << dfo->a << ",\"b_ms\":" << dfo->b
              << ",\"n_obs\":" << dfo->n_obs << "}";
        }
        o << "}";
        return o.str();
    }

    ~XrayQfnState() {
        if (jsonl_fp) { fclose(jsonl_fp); jsonl_fp = nullptr; }
        if (futrec_fp) { fclose(futrec_fp); futrec_fp = nullptr; }
    }
};

#define QFN_W8_XRAY_ACTIVE(st) (QFN_W8_XRAY_UNLIKELY(g_qfn_xray_any) && QFN_W8_XRAY_UNLIKELY((st).on))
#define QFN_W8_XRAY_BEH_ACTIVE(st) (QFN_W8_XRAY_UNLIKELY(g_qfn_xray_any) && QFN_W8_XRAY_UNLIKELY((st).beh_on))
#define QFN_W8_XRAY_STAMP_ACTIVE(st) (QFN_W8_XRAY_UNLIKELY(g_qfn_xray_any) && QFN_W8_XRAY_UNLIKELY((st).stamp_mode == 4))

#else  // QFN_W8_XRAY_BUILD == 0: 100% compile-stripped zero-bloat production build!

inline constexpr bool g_qfn_xray_any = false;

struct XrayQfnState {
    static constexpr bool on = false;
    static constexpr bool beh_on = false;
    static constexpr int stamp_mode = 0;
    XrayBehBuf* beh_h = nullptr;
    XrayBehBuf* beh_d = nullptr;
    void configure_from_env(int, int) {}
    void reset() {}
    std::string format_summary_json(const QfnDfOpt* = nullptr) const {
        return "{\"schema\":\"qfn-w8-xray-2.1\",\"compiled\":false}";
    }
};

#define QFN_W8_XRAY_ACTIVE(st) (false)
#define QFN_W8_XRAY_BEH_ACTIVE(st) (false)
#define QFN_W8_XRAY_STAMP_ACTIVE(st) (false)

#endif  // QFN_W8_XRAY_BUILD

}  // namespace flash
