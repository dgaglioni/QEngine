#pragma once
// Tencent Hy4 / Hy4.1-Flash Zero-Bloat Compile-Strippable Telemetry & Behavioral Hooks + Adaptive DFly2.1 Optimizer.
//
// Zero-bloat contract:
// - Set -DHY4_XRAY_BUILD=0 (production default via CMake -DQE_HY4_XRAY_BUILD=OFF) to strip ALL telemetry
//   instrumentation and GPU kernels to 0 B binary footprint.
// - At runtime with HY4_XRAY_BUILD=1 and HY4_XRAY=0 / HY4_XRAY_BEH=0 (production default), every hook
//   executes a single predicted-not-taken HY4_XRAY_UNLIKELY(...) scalar branch (0.00% overhead, 0 B extra VRAM).
//
// Controls (reloadable live via hy4_reload_knobs() when compiled with HY4_XRAY_BUILD=1):
// - HY4_XRAY=1              : Per-layer, per-R, CPU straggler, L3, Engram & DFly2/DFly2.1 counters
// - HY4_XRAY_BEH=1          : Behavioral hooks: (1) target-logit Shannon entropy H(p), top-1 prob & top1-top2 margin,
//                             (2) 42-layer post-FFN residual-stream RMS, peak abs_max & NaN/Inf sentinel
// - HY4_XRAY_STEPS=N        : Auto-dump summary every N decode passes (0 = C API / destroy only)
// - HY4_XRAY_LAYER_TRACE=1  : Embed 42-layer per-step deltas (+ RMS/abs_max if BEH=1) in JSONL flight recorder
// - HY4_XRAY_JSONL=PATH     : Per-step JSONL flight recorder (first_token + decode_step)
// - HY4_STAMP=4             : Multi-GPU %globaltimer barrier-anchored rank skew -> HY4_STAMP_DUMP
// - HY4_FUTREC=PATH         : Binary routing + residency bitmap recorder for Belady optimal cache oracle
// - HY4_DF_OPT=0|1|2        : Adaptive 2-param verify latency model + online p_cal(k) draft pruning

#ifndef HY4_XRAY_BUILD
#define HY4_XRAY_BUILD 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define HY4_XRAY_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define HY4_XRAY_UNLIKELY(x) (!!(x))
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

namespace hy4 {

// ---- Adaptive 2-Parameter Verify-Pass Latency Model + Online Acceptance Calibration (HY4_DF_OPT=0|1|2) ----
// Always compiled (part of DFly2/DFly2.1 runtime optimizer; 0 overhead when enabled == false).
struct Hy4DfOpt {
    bool enabled = false;  // Default false (stock --dfly-tau 0.45 + HY4_DFLY_ADAPT=1)
    int mode = 0;          // 0=off, 1=binned Huber WLS, 2=Huber-clamped RLS + online [1.0, 1.8] cal_eff
    int k_min = 0;         // HY4_DF_KMIN
    double a = 19.0;       // fixed pass overhead ms (attention + dense + head + draft)
    double b = 3.8;        // marginal verify cost per extra draft row ms
    double a0 = 19.0, b0 = 3.8;
    double bin_t[9] = {};
    double bin_w[9] = {};
    double bin_decay = 0.985;
    double huber_delta = 25.0;
    double rls_w = 0.0, rls_m = 0.0, rls_m2 = 0.0, rls_y = 0.0, rls_my = 0.0;
    double rls_decay = 0.97;
    double cal_eff = 1.25; // clamped to [1.0, 1.8] to prevent m=1 calibration death spiral
    double cal_obs_acc = 0.0, cal_obs_pred = 0.0;
    long n_obs = 0;
    double cal_num[8] = {8, 8, 8, 8, 8, 8, 8, 8};
    double cal_den[8] = {8, 8, 8, 8, 8, 8, 8, 8};
    long k_hist[8] = {};

    Hy4DfOpt() { reset(); }

    void reset() {
        a = a0; b = b0;
        for (int r = 1; r <= 8; r++) { bin_t[r] = a0 + b0 * (double)(r - 1); bin_w[r] = 0.0; }
        rls_w = rls_m = rls_m2 = rls_y = rls_my = 0.0;
        cal_eff = 1.25;
        if (const char* s = getenv("HY4_DF_CAL_INIT"); s && *s) cal_eff = std::clamp(atof(s), 1.0, 1.8);
        cal_obs_acc = 0.0; cal_obs_pred = 0.0;
        n_obs = 0;
        for (int i = 0; i < 8; i++) { cal_num[i] = 8.0; cal_den[i] = 8.0; k_hist[i] = 0; }
    }

    void refit() {
        if (mode == 2 && rls_w > 0.5) {
            const double w_pr = 1.0;
            const double y1 = a0, y8 = a0 + 7.0 * b0;
            const double Sw  = rls_w  + 2.0 * w_pr;
            const double Sm  = rls_m  + w_pr * (1.0 + 8.0);
            const double Sm2 = rls_m2 + w_pr * (1.0 + 64.0);
            const double Sy  = rls_y  + w_pr * (y1 + y8);
            const double Smy = rls_my + w_pr * (1.0 * y1 + 8.0 * y8);
            const double det = Sw * Sm2 - Sm * Sm;
            if (det > 1e-6) {
                const double slope = (Sw * Smy - Sm * Sy) / det;
                const double inter = (Sy - slope * Sm) / Sw;
                a = std::clamp(inter + slope, 4.0, 200.0); // T(R=1)
                b = std::clamp(slope, 0.4, 80.0);
            }
            return;
        }
        double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        int nbins = 0;
        for (int r = 1; r <= 8; r++) {
            if (bin_w[r] <= 0.0) continue;
            nbins++;
            const double w = std::min(bin_w[r], 25.0);
            const double x = (double)(r - 1);
            const double y = bin_t[r];
            sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
        }
        const double wp = (nbins >= 2 && sw >= 10.0) ? (0.25 / (1.0 + 0.1 * sw)) : 0.5;
        for (int r : {1, 8}) {
            const double x = (double)(r - 1);
            const double yr = a0 + b0 * x;
            sw += wp; sx += wp * x; sy += wp * yr; sxx += wp * x * x; sxy += wp * x * yr;
        }
        const double det = sw * sxx - sx * sx;
        if (det > 1e-6) {
            const double slope = (sw * sxy - sx * sy) / det;
            const double inter = (sy - slope * sx) / sw;
            a = std::clamp(inter, 4.0, 200.0);
            b = std::clamp(slope, 0.4, 80.0);
        }
    }

    // Choose optimal draft count k in [k_min .. max_k] maximizing expected tokens / ms
    int pick_k(const float* dconf_logits, int max_k, double draft_ms_est) {
        max_k = std::clamp(max_k, 0, 7);
        int best_k = std::min(k_min, max_k);
        double best_rate = -1.0;
        double cum_p = 1.0;
        double exp_acc = 0.0;
        for (int k = 0; k <= max_k; k++) {
            if (k > 0) {
                const double p_raw = 1.0 / (1.0 + std::exp(-(double)dconf_logits[k - 1]));
                const double p_adj = (mode == 2)
                                         ? std::pow(std::clamp(p_raw, 1e-4, 1.0), cal_eff)
                                         : std::clamp(p_raw * (cal_num[k - 1] / std::max(1.0, cal_den[k - 1])), 1e-4, 1.0);
                cum_p *= p_adj;
                exp_acc += cum_p;
            }
            if (k < k_min) continue;
            const double t_ms = a + b * (double)k + (k > 0 ? draft_ms_est : 0.0);
            const double rate = (1.0 + exp_acc) / std::max(1.0, t_ms);
            if (rate > best_rate) { best_rate = rate; best_k = k; }
        }
        k_hist[std::clamp(best_k, 0, 7)]++;
        return best_k;
    }

    // Observe completed verify step (skipping graph-capture outliers)
    void observe(int R, double wall_ms, int nd, int accepted, const float* dconf_logits, bool skip_timing = false) {
        n_obs++;
        if (!skip_timing && R >= 1 && R <= 8 && wall_ms > 2.0 && wall_ms < 400.0) {
            const double pred = a + b * (double)(R - 1);
            const double err = wall_ms - pred;
            const double clamped = pred + std::clamp(err, -huber_delta, huber_delta);
            if (mode == 2) {
                rls_w  = rls_w  * rls_decay + 1.0;
                rls_m  = rls_m  * rls_decay + (double)R;
                rls_m2 = rls_m2 * rls_decay + (double)(R * R);
                rls_y  = rls_y  * rls_decay + clamped;
                rls_my = rls_my * rls_decay + (double)R * clamped;
            } else {
                const double w_new = bin_w[R] * bin_decay + 1.0;
                bin_t[R] = (bin_t[R] * bin_w[R] * bin_decay + clamped) / w_new;
                bin_w[R] = w_new;
            }
            refit();
        }
        if (nd > 0 && dconf_logits) {
            double cum = 1.0, pred_acc = 0.0;
            for (int k = 0; k < nd && k < 7; k++) {
                const double p_raw = 1.0 / (1.0 + std::exp(-(double)dconf_logits[k]));
                const double p_cal = std::pow(std::clamp(p_raw, 1e-4, 1.0), cal_eff);
                cum *= p_cal;
                pred_acc += cum;
                if (k <= accepted) {
                    cal_den[k] = cal_den[k] * 0.99 + p_raw;
                    cal_num[k] = cal_num[k] * 0.99 + (k < accepted ? 1.0 : 0.0);
                }
            }
            cal_obs_acc = cal_obs_acc * 0.95 + (double)accepted;
            cal_obs_pred = cal_obs_pred * 0.95 + pred_acc;
            if (mode == 2 && (n_obs % 8) == 0 && cal_obs_pred > 0.2) {
                const double ratio = cal_obs_acc / cal_obs_pred;
                if (ratio < 0.90) cal_eff = std::min(1.8, cal_eff + 0.08);
                else if (ratio > 1.12) cal_eff = std::max(1.0, cal_eff - 0.08);
            }
        }
    }
};

#if HY4_XRAY_BUILD

struct Hy4XrayLayer {
    double route_wait_ms = 0.0;
    double lane_ms = 0.0;
    double engram_ms = 0.0;
    double gpu_attn_ms = 0.0;
    double gpu_moe_ms = 0.0;
    long calls = 0;
    long n_cold_jobs = 0;
    long n_hot_jobs = 0;
    long n_uniq_cold = 0;
    double lane_bytes = 0.0;
    long n_admit = 0;
    long n_pred_hit = 0, n_pred_tot = 0;
};

struct Hy4XrayM {
    long calls = 0;
    double wall_ms = 0.0;
    double draft_ms = 0.0;
    double route_wait_ms = 0.0;
    double lane_ms = 0.0;
    double head_ms = 0.0;
    double dyn_ms = 0.0;
    long tok_emitted = 0;
    long n_cold = 0;
    long n_hot = 0;
    double lane_bytes = 0.0;
};

struct Hy4XrayStepLayerDelta {
    int l = 0;
    double route_ms = 0.0;
    double lane_ms = 0.0;
    int cold = 0;
    int hot = 0;
    int ucold = 0;
    float h_rms = 0.0f;
    float h_amax = 0.0f;
    float h_bad = 0.0f;
};

struct Hy4XrayState {
    static constexpr int STAMP_MAX_STEPS = 128;
    static constexpr int STAMP_SLOTS = 4;      // 0=layer_in, 1=attn_out, 2=moe_out, 3=layer_out
    static constexpr int BEH_LAYER_FLOATS = 4; // {rms, abs_max, mean, nan_inf_cnt}
    static constexpr int BEH_LOGIT_FLOATS = 6; // {top1_prob, margin, entropy_bits, top1_logit, logit_rms, nan_inf_cnt}

    bool on = false;
    bool beh_on = false;
    bool layer_trace = false;
    bool tier_freeze = false;
    int dump_every = 0;
    int stamp = 0;
    int stamp_ngpu = 0;
    int stamp_step = 0;
    std::string jsonl_path;
    std::string stamp_dump_path;
    std::string futrec_path;
    FILE* jsonl_fp = nullptr;
    FILE* futrec_fp = nullptr;

    Hy4XrayLayer layers[NL] = {};
    Hy4XrayM by_m[MAXR + 1] = {};
    long total_passes = 0;
    long total_tok = 0;
    long total_plain = 0;
    long total_spec = 0;
    long total_lk = 0;
    long pf_chunks = 0;
    double pf_wall_ms = 0.0;
    long pf_toks = 0;

    // Mapped GPU buffers (allocated ONLY when stamp == 4 or beh_on == true; 0 B in production)
    uint64_t* stamp_host[HY4_MAX_GPUS] = {};
    uint64_t* stamp_dev[HY4_MAX_GPUS] = {};
    float* beh_layer_host = nullptr;    // [NL * 4] mapped host floats on rank 0
    float* beh_layer_dev = nullptr;
    float* beh_logit_part_h[HY4_MAX_GPUS] = {}; // [MAXR * 8] per-rank partial logit stats
    float* beh_logit_part_d[HY4_MAX_GPUS] = {};

    // Running behavioral summary counters
    long beh_acc_rows = 0, beh_rej_rows = 0, beh_logit_nan = 0, beh_hidden_nan = 0;
    double beh_acc_ent_sum = 0.0, beh_acc_top1_sum = 0.0, beh_acc_margin_sum = 0.0;
    double beh_rej_ent_sum = 0.0, beh_rej_top1_sum = 0.0, beh_rej_margin_sum = 0.0;
    float beh_layer_rms_sum[NL] = {};
    float beh_layer_amax_max[NL] = {};
    long beh_layer_cnt[NL] = {};

    // Per-step delta scratch
    double cur_layer_route[NL] = {};
    double cur_layer_lane[NL] = {};
    int cur_layer_cold[NL] = {};
    int cur_layer_hot[NL] = {};
    int cur_layer_ucold[NL] = {};

    void init_from_env() {
        on = getenv("HY4_XRAY") && atoi(getenv("HY4_XRAY")) != 0;
        beh_on = getenv("HY4_XRAY_BEH") && atoi(getenv("HY4_XRAY_BEH")) != 0;
        if (beh_on) on = true;
        layer_trace = getenv("HY4_XRAY_LAYER_TRACE") && atoi(getenv("HY4_XRAY_LAYER_TRACE")) != 0;
        if (const char* s = getenv("HY4_XRAY_STEPS"); s && *s) dump_every = std::max(0, atoi(s));
        if (const char* s = getenv("HY4_STAMP"); s && *s) stamp = atoi(s);
        if (const char* s = getenv("HY4_STAMP_DUMP"); s && *s) stamp_dump_path = s;
        if (const char* s = getenv("HY4_XRAY_JSONL"); s && *s) {
            on = true;
            if (jsonl_path != s || !jsonl_fp) open_jsonl(s);
        }
        if (const char* s = getenv("HY4_FUTREC"); s && *s) {
            if (futrec_path != s || !futrec_fp) open_futrec(s);
        }
    }

    void open_jsonl(const std::string& p) {
        if (jsonl_fp) { fclose(jsonl_fp); jsonl_fp = nullptr; }
        jsonl_path = p;
        if (!p.empty()) jsonl_fp = fopen(p.c_str(), "w");
    }

    void open_futrec(const std::string& p) {
        if (futrec_fp) { fclose(futrec_fp); futrec_fp = nullptr; }
        futrec_path = p;
        if (!p.empty()) {
            futrec_fp = fopen(p.c_str(), "wb");
            if (futrec_fp) {
                // Header: magic "HY4F", version=1, NL, NE, TOPK
                const uint32_t hdr[5] = {0x46345948u, 1u, (uint32_t)NL, (uint32_t)NE, (uint32_t)TOPK};
                fwrite(hdr, sizeof(uint32_t), 5, futrec_fp);
            }
        }
    }

    void reset() {
        memset(layers, 0, sizeof(layers));
        memset(by_m, 0, sizeof(by_m));
        total_passes = total_tok = total_plain = total_spec = total_lk = 0;
        pf_chunks = pf_toks = 0; pf_wall_ms = 0.0;
        stamp_step = 0;
        beh_acc_rows = beh_rej_rows = beh_logit_nan = beh_hidden_nan = 0;
        beh_acc_ent_sum = beh_acc_top1_sum = beh_acc_margin_sum = 0.0;
        beh_rej_ent_sum = beh_rej_top1_sum = beh_rej_margin_sum = 0.0;
        memset(beh_layer_rms_sum, 0, sizeof(beh_layer_rms_sum));
        memset(beh_layer_amax_max, 0, sizeof(beh_layer_amax_max));
        memset(beh_layer_cnt, 0, sizeof(beh_layer_cnt));
    }

    void close_files() {
        if (jsonl_fp) { fflush(jsonl_fp); fclose(jsonl_fp); jsonl_fp = nullptr; }
        if (futrec_fp) { fflush(futrec_fp); fclose(futrec_fp); futrec_fp = nullptr; }
    }

    // Record compact routing + residency bitmap record for Probe H (Belady cache oracle)
    void record_futrec(int step_id, int l, int R, int accepted, const int* rids, const int* h_dslot) {
        if (!futrec_fp || l < 1 || l >= NL || R < 1 || R > MAXR) return;
        // 512 experts -> 8 x uint64 residency bitmap
        uint64_t res_bits[NE / 64] = {};
        if (h_dslot) {
            for (int e = 0; e < NE; e++)
                if (h_dslot[e] >= 0) res_bits[e >> 6] |= (1ULL << (e & 63));
        }
        const uint32_t rec_hdr[4] = {(uint32_t)step_id, (uint32_t)l, (uint32_t)R, (uint32_t)accepted};
        fwrite(rec_hdr, sizeof(uint32_t), 4, futrec_fp);
        fwrite(res_bits, sizeof(uint64_t), NE / 64, futrec_fp);
        fwrite(rids, sizeof(int), (size_t)R * TOPK, futrec_fp);
    }

    void begin_step_layers() {
        memset(cur_layer_route, 0, sizeof(cur_layer_route));
        memset(cur_layer_lane, 0, sizeof(cur_layer_lane));
        memset(cur_layer_cold, 0, sizeof(cur_layer_cold));
        memset(cur_layer_hot, 0, sizeof(cur_layer_hot));
        memset(cur_layer_ucold, 0, sizeof(cur_layer_ucold));
    }

    void record_layer_moe(int l, double route_ms, double lane_ms, int cold, int hot, int ucold, uint64_t bytes) {
        if (l < 0 || l >= NL) return;
        auto& L = layers[l];
        L.calls++;
        L.route_wait_ms += route_ms;
        L.lane_ms += lane_ms;
        L.n_cold_jobs += cold;
        L.n_hot_jobs += hot;
        L.n_uniq_cold += ucold;
        L.lane_bytes += (double)bytes;
        cur_layer_route[l] = route_ms;
        cur_layer_lane[l] = lane_ms;
        cur_layer_cold[l] = cold;
        cur_layer_hot[l] = hot;
        cur_layer_ucold[l] = ucold;
    }

    void record_step(int R, int emitted, int pos, double wall_ms, double draft_ms, double route_ms,
                     double lane_ms, double head_ms, double dyn_ms, int ncold, int nhot, uint64_t lbytes,
                     bool is_spec, bool is_lk, const float* logit_stats6 = nullptr) {
        total_passes++;
        total_tok += emitted;
        if (is_spec) total_spec++; else total_plain++;
        if (is_lk) total_lk++;
        const int rm = std::clamp(R, 1, MAXR);
        auto& M = by_m[rm];
        M.calls++;
        M.wall_ms += wall_ms;
        M.draft_ms += draft_ms;
        M.route_wait_ms += route_wait_ms_fix(route_ms);
        M.lane_ms += lane_ms;
        M.head_ms += head_ms;
        M.dyn_ms += dyn_ms;
        M.tok_emitted += emitted;
        M.n_cold += ncold;
        M.n_hot += nhot;
        M.lane_bytes += (double)lbytes;

        if (beh_on && beh_layer_host) {
            for (int l = 0; l < NL; l++) {
                const float* o4 = beh_layer_host + l * BEH_LAYER_FLOATS;
                beh_layer_rms_sum[l] += o4[0];
                if (o4[1] > beh_layer_amax_max[l]) beh_layer_amax_max[l] = o4[1];
                if (o4[3] > 0.0f) beh_hidden_nan += (long)o4[3];
                beh_layer_cnt[l]++;
            }
        }
        if (beh_on && logit_stats6) {
            const int acc = std::max(0, emitted - 1);
            for (int r = 0; r < R; r++) {
                const float* o6 = logit_stats6 + r * BEH_LOGIT_FLOATS;
                if (o6[5] > 0.0f) beh_logit_nan += (long)o6[5];
                if (r < acc) {
                    beh_acc_rows++;
                    beh_acc_top1_sum += o6[0];
                    beh_acc_margin_sum += o6[1];
                    beh_acc_ent_sum += o6[2];
                } else if (r == acc) {
                    beh_rej_rows++;
                    beh_rej_top1_sum += o6[0];
                    beh_rej_margin_sum += o6[1];
                    beh_rej_ent_sum += o6[2];
                }
            }
        }

        if (jsonl_fp) {
            fprintf(jsonl_fp,
                    "{\"type\":\"decode_step\",\"step\":%ld,\"pos\":%d,\"R\":%d,\"emitted\":%d,"
                    "\"wall_ms\":%.3f,\"draft_ms\":%.3f,\"route_ms\":%.3f,\"lane_ms\":%.3f,"
                    "\"head_ms\":%.3f,\"dyn_ms\":%.3f,\"cold\":%d,\"hot\":%d,\"lane_mb\":%.3f,"
                    "\"spec\":%d,\"lk\":%d",
                    total_passes, pos, R, emitted, wall_ms, draft_ms, route_ms, lane_ms,
                    head_ms, dyn_ms, ncold, nhot, (double)lbytes / 1e6, is_spec ? 1 : 0, is_lk ? 1 : 0);
            if (beh_on && logit_stats6) {
                const int rej_r = std::clamp(emitted - 1, 0, R - 1);
                const float* o6 = logit_stats6 + rej_r * BEH_LOGIT_FLOATS;
                fprintf(jsonl_fp, ",\"beh_top1_p\":%.5f,\"beh_margin\":%.4f,\"beh_ent_bits\":%.4f,\"beh_nan\":%.0f",
                        o6[0], o6[1], o6[2], o6[5]);
            }
            if (layer_trace) {
                fprintf(jsonl_fp, ",\"layers\":[");
                for (int l = 0; l < NL; l++) {
                    const float rms = (beh_on && beh_layer_host) ? beh_layer_host[l * 4 + 0] : 0.f;
                    const float amx = (beh_on && beh_layer_host) ? beh_layer_host[l * 4 + 1] : 0.f;
                    fprintf(jsonl_fp, "%s{\"l\":%d,\"rt\":%.3f,\"ln\":%.3f,\"c\":%d,\"h\":%d,\"rms\":%.3f,\"amx\":%.3f}",
                            l ? "," : "", l, cur_layer_route[l], cur_layer_lane[l],
                            cur_layer_cold[l], cur_layer_hot[l], rms, amx);
                }
                fprintf(jsonl_fp, "]");
            }
            fprintf(jsonl_fp, "}\n");
        }
        if (stamp == 4 && stamp_step < STAMP_MAX_STEPS) stamp_step++;
    }

    static double route_wait_ms_fix(double x) { return std::isfinite(x) && x >= 0.0 ? x : 0.0; }

    std::string dump_json() const {
        std::ostringstream s;
        s << "{\n";
        s << "  \"total_passes\": " << total_passes << ", \"total_tok\": " << total_tok
          << ", \"total_plain\": " << total_plain << ", \"total_spec\": " << total_spec
          << ", \"total_lk\": " << total_lk << ",\n";
        s << "  \"pf_chunks\": " << pf_chunks << ", \"pf_toks\": " << pf_toks
          << ", \"pf_wall_ms\": " << pf_wall_ms << ",\n";
        s << "  \"by_m\": {\n";
        bool first_m = true;
        for (int r = 1; r <= MAXR; r++) {
            const auto& m = by_m[r];
            if (m.calls == 0) continue;
            if (!first_m) s << ",\n";
            first_m = false;
            s << "    \"" << r << "\": {\"calls\": " << m.calls
              << ", \"wall_ms\": " << (m.wall_ms / m.calls)
              << ", \"draft_ms\": " << (m.draft_ms / m.calls)
              << ", \"route_ms\": " << (m.route_wait_ms / m.calls)
              << ", \"lane_ms\": " << (m.lane_ms / m.calls)
              << ", \"head_ms\": " << (m.head_ms / m.calls)
              << ", \"dyn_ms\": " << (m.dyn_ms / m.calls)
              << ", \"tok_per_pass\": " << ((double)m.tok_emitted / m.calls)
              << ", \"lane_gb_s\": " << (m.lane_ms > 1e-3 ? (m.lane_bytes / 1e9) / (m.lane_ms / 1e3) : 0.0)
              << "}";
        }
        s << "\n  },\n";
        s << "  \"layers\": [\n";
        for (int l = 0; l < NL; l++) {
            const auto& L = layers[l];
            const double c = (double)std::max(1L, L.calls);
            const double rms = beh_layer_cnt[l] > 0 ? (double)beh_layer_rms_sum[l] / (double)beh_layer_cnt[l] : 0.0;
            s << "    {\"l\": " << l << ", \"calls\": " << L.calls
              << ", \"route_ms\": " << (L.route_wait_ms / c)
              << ", \"lane_ms\": " << (L.lane_ms / c)
              << ", \"cold\": " << ((double)L.n_cold_jobs / c)
              << ", \"hot\": " << ((double)L.n_hot_jobs / c)
              << ", \"lane_gb_s\": " << (L.lane_ms > 1e-3 ? (L.lane_bytes / 1e9) / (L.lane_ms / 1e3) : 0.0)
              << ", \"rms\": " << rms << ", \"abs_max\": " << beh_layer_amax_max[l] << "}"
              << (l + 1 < NL ? ",\n" : "\n");
        }
        s << "  ],\n";
        s << "  \"beh\": {\"on\": " << (beh_on ? "true" : "false")
          << ", \"acc_rows\": " << beh_acc_rows << ", \"rej_rows\": " << beh_rej_rows
          << ", \"acc_ent_bits\": " << (beh_acc_rows ? beh_acc_ent_sum / beh_acc_rows : 0.0)
          << ", \"rej_ent_bits\": " << (beh_rej_rows ? beh_rej_ent_sum / beh_rej_rows : 0.0)
          << ", \"acc_top1_p\": " << (beh_acc_rows ? beh_acc_top1_sum / beh_acc_rows : 0.0)
          << ", \"rej_top1_p\": " << (beh_rej_rows ? beh_rej_top1_sum / beh_rej_rows : 0.0)
          << ", \"acc_margin\": " << (beh_acc_rows ? beh_acc_margin_sum / beh_acc_rows : 0.0)
          << ", \"rej_margin\": " << (beh_rej_rows ? beh_rej_margin_sum / beh_rej_rows : 0.0)
          << ", \"logit_nan\": " << beh_logit_nan << ", \"hidden_nan\": " << beh_hidden_nan << "}\n";
        s << "}\n";
        return s.str();
    }

    void dump_to_file(const char* path) const {
        const std::string js = dump_json();
        if (path && *path) {
            if (FILE* f = fopen(path, "w")) { fwrite(js.data(), 1, js.size(), f); fclose(f); }
        } else {
            fprintf(stderr, "HY4_XRAY_SUMMARY %s\n", js.c_str());
        }
    }

    void dump_stamps() const {
        if (stamp != 4 || stamp_step <= 0 || stamp_dump_path.empty()) return;
        FILE* f = fopen(stamp_dump_path.c_str(), "w");
        if (!f) return;
        fprintf(f, "{\"ngpu\":%d,\"nl\":%d,\"steps\":%d,\"slots\":%d,\"stamps\":[",
                stamp_ngpu, NL, stamp_step, STAMP_SLOTS);
        bool first = true;
        for (int st = 0; st < stamp_step; st++) {
            for (int l = 0; l < NL; l++) {
                if (!first) fprintf(f, ",");
                first = false;
                fprintf(f, "{\"s\":%d,\"l\":%d,\"t\":[", st, l);
                for (int r = 0; r < stamp_ngpu; r++) {
                    const size_t base = (((size_t)st * (size_t)stamp_ngpu + (size_t)r) * (size_t)NL + (size_t)l) * (size_t)STAMP_SLOTS;
                    const uint64_t* p = stamp_host[r] ? (stamp_host[r] + base) : nullptr;
                    fprintf(f, "%s[%llu,%llu,%llu,%llu]", r ? "," : "",
                            (unsigned long long)(p ? p[0] : 0ULL), (unsigned long long)(p ? p[1] : 0ULL),
                            (unsigned long long)(p ? p[2] : 0ULL), (unsigned long long)(p ? p[3] : 0ULL));
                }
                fprintf(f, "]}");
            }
        }
        fprintf(f, "]}\n");
        fclose(f);
    }
};

#else  // HY4_XRAY_BUILD == 0 (Production zero-bloat stripped build)

struct Hy4XrayState {
    static constexpr int BEH_LOGIT_FLOATS = 6;
    static constexpr bool on = false;
    static constexpr bool beh_on = false;
    static constexpr bool tier_freeze = false;
    void init_from_env() {}
    void reset() {}
    void close_files() {}
    void dump_to_file(const char*) const {}
    void dump_stamps() const {}
};

#endif

}  // namespace hy4
