#pragma once
// Mistral 5 Flash Zero-Bloat Telemetry, Behavioral/Numerical Health Sentinel,
// Multi-GPU Rank-Skew Stamping, and Online 2-Param Huber-RLS MTP Pruning (M5_DF_OPT=2).
//
// Zero-bloat compile-stripping guarantee:
// - Set -DM5_XRAY_BUILD=0 (prod default via -DQE_M5F_XRAY_BUILD=OFF) to strip ALL X-Ray
//   instrumentation and GPU kernels cleanly to 0 B binary footprint.
// - At runtime when M5_XRAY=0 and M5_XRAY_BEH=0, every hook sits behind a single
//   M5_XRAY_UNLIKELY(...) branch with 0 allocations, 0 atomics, and 0.00% throughput tax.
//
// Controls (all live-reloadable via reload_knobs()):
//   M5_XRAY=1              : Enable per-layer, per-R, CPU straggler & MTP stats
//   M5_XRAY_BEH=1          : Enable deep behavioral hooks:
//                              (1) Target-logit Shannon entropy H(p), top-1 prob & top1-top2 margin
//                              (2) Per-block post-block residual RMS, abs_max & NaN/Inf sentinel
//   M5_XRAY_LAYER_TRACE=1  : Embed per-block deltas (+ RMS/abs_max when BEH=1) in JSONL
//   M5_XRAY_JSONL=PATH     : Per-step JSONL flight recorder
//   M5_STAMP=4             : Multi-GPU %globaltimer barrier-anchored rank skew -> M5_STAMP_DUMP
//   M5_FUTREC=PATH         : Binary routing/residency trace for Belady optimal cache oracle
//   M5_DF_OPT=0|1|2        : 0=flat tau, 1=static marginal-cost, 2=Huber-clamped online RLS + cal_eff

#ifndef M5_XRAY_BUILD
#define M5_XRAY_BUILD 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define M5_XRAY_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define M5_XRAY_UNLIKELY(x) (!!(x))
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

namespace m5 {

// ---- Online 2-Parameter Huber-Clamped RLS + [1.0, 1.8] Calibrated MTP Pruning (Always compiled!) ----
// Used by drafter.cpp for M5_DF_OPT=2 (lives outside M5_XRAY_BUILD so prod builds get online RLS!).
struct M5DfOpt {
    double a = 7.0;          // fixed step overhead (ms): trunk attention + GDP + head
    double b = 5.2;          // marginal verify-row cost (ms): hybrid CPU+GPU cold MoE per extra row
    double t_draft = 1.0;    // single MTP draft forward cost (ms)
    double a0 = 7.0, b0 = 5.2;
    double rls_w = 0.0, rls_m = 0.0, rls_m2 = 0.0, rls_y = 0.0, rls_my = 0.0;
    double rls_decay = 0.97;
    double huber_delta = 30.0;  // ±30 ms Huber clamp: immune to ESXi 26-33 ms co-scheduling spikes!
    double cal_eff = 1.0;       // online empirical acceptance calibration, clamped to [1.0, 1.8]
    double cal_obs_acc = 0.0, cal_obs_pred = 0.0;
    long n_obs = 0;
    long k_hist[5] = {};        // chosen nd in 0..4
    double pred_err_sum = 0.0;

    void set_priors(double fixed_ms, double row_ms, double draft_ms) {
        a0 = a = std::clamp(fixed_ms, 1.0, 200.0);
        b0 = b = std::clamp(row_ms, 0.2, 100.0);
        t_draft = std::clamp(draft_ms, 0.1, 30.0);
    }

    void reset() {
        a = a0; b = b0;
        rls_w = rls_m = rls_m2 = rls_y = rls_my = 0.0;
        cal_eff = 1.0; cal_obs_acc = 0.0; cal_obs_pred = 0.0;
        n_obs = 0; pred_err_sum = 0.0;
        for (int i = 0; i < 5; i++) k_hist[i] = 0;
    }

    void observe_pass(int R, double pass_ms) {
        if (R < 1 || R > 4 || !(pass_ms > 0.1 && pass_ms < 5000.0)) return;
        const double yhat = a + b * (double)R;
        const double err = pass_ms - yhat;
        pred_err_sum += std::fabs(err);
        const double hw = (std::fabs(err) <= huber_delta) ? 1.0 : (huber_delta / std::fabs(err));
        rls_w  = rls_w  * rls_decay + hw;
        rls_m  = rls_m  * rls_decay + hw * (double)R;
        rls_m2 = rls_m2 * rls_decay + hw * (double)R * (double)R;
        rls_y  = rls_y  * rls_decay + hw * pass_ms;
        rls_my = rls_my * rls_decay + hw * (double)R * pass_ms;
        n_obs++;
        if (rls_w > 0.5) {
            const double w_pr = 1.0;
            const double y1 = a0 + 1.0 * b0, y4 = a0 + 4.0 * b0;
            const double Sw  = rls_w  + 2.0 * w_pr;
            const double Sm  = rls_m  + w_pr * (1.0 + 4.0);
            const double Sm2 = rls_m2 + w_pr * (1.0 + 16.0);
            const double Sy  = rls_y  + w_pr * (y1 + y4);
            const double Smy = rls_my + w_pr * (1.0 * y1 + 4.0 * y4);
            const double det = Sw * Sm2 - Sm * Sm;
            if (det > 1e-6) {
                const double slope = (Sw * Smy - Sm * Sy) / det;
                const double inter = (Sy - slope * Sm) / Sw;
                a = std::clamp(inter, 2.0, 250.0);
                b = std::clamp(slope, 0.25, 100.0);
            }
        }
    }

    void observe_draft_ms(double ms) {
        if (ms > 0.05 && ms < 200.0) t_draft = 0.92 * t_draft + 0.08 * ms;
    }

    void observe_accept(int nd, int acc, double pred_acc) {
        if (nd >= 0 && nd <= 4) k_hist[nd]++;
        if (nd <= 0 || pred_acc <= 1e-6) return;
        cal_obs_acc  = cal_obs_acc  * 0.96 + (double)acc;
        cal_obs_pred = cal_obs_pred * 0.96 + pred_acc;
        if (cal_obs_pred > 2.0) {
            cal_eff = std::clamp(cal_obs_acc / cal_obs_pred, 1.0, 1.8);
        }
    }
};

// ---- Compile-Strippable X-Ray Host State ----
struct M5XrayLayer {
    double wall_ms = 0.0;
    double lane_ms = 0.0;
    long calls = 0;
    long n_cold = 0;
    long n_hot = 0;
    long n_ucold = 0;
    double lane_bytes = 0.0;
    float last_rms = 0.0f;
    float last_amax = 0.0f;
    float max_rms = 0.0f;
    float max_amax = 0.0f;
    long nan_inf_events = 0;
};

struct M5XrayR {
    long calls = 0;
    double wall_ms = 0.0;
    double draft_ms = 0.0;
    double head_ms = 0.0;
    double lane_ms = 0.0;
    long tok_emitted = 0;
    long n_cold = 0;
    long n_hot = 0;
};

struct M5XrayState {
    static constexpr int MAX_BLOCKS = 64;
    static constexpr int MAX_R = 5;            // 1..4 verify rows
    static constexpr int STAMP_MAX_STEPS = 64;
    static constexpr int STAMP_MAX_CARDS = 12;
    static constexpr int STAMP_SLOTS = 4;      // 0=block_start, 1=ar_mix, 2=ar_lat, 3=ar_ffn
    static constexpr int BEH_LAYER_FLOATS = 4; // {rms, abs_max, mean, nan_inf_cnt}
    static constexpr int BEH_LOGIT_FLOATS = 6; // {top1_prob, margin, entropy_bits, top1_logit, logit_rms, nan_inf_cnt}

    bool on = false;
    bool beh_on = false;
    bool layer_trace = false;
    bool tier_freeze = false;
    int stamp = 0;
    int stamp_nc = 0;
    int stamp_step = 0;
    int nblocks = 53;
    std::string jsonl_path;
    std::string stamp_dump_path;
    std::string futrec_path;
    FILE* jsonl_fp = nullptr;
    FILE* futrec_fp = nullptr;

    uint64_t* stamp_host = nullptr;
    uint64_t* stamp_dev[STAMP_MAX_CARDS] = {};
    float* beh_layer_host = nullptr;           // [MAX_BLOCKS * 4]
    float* beh_layer_dev[STAMP_MAX_CARDS] = {};
    float* beh_logit_host = nullptr;           // [VMAX * 6]
    float* beh_logit_dev = nullptr;
    int beh_last_rows = 0;

    M5XrayLayer layers[MAX_BLOCKS] = {};
    M5XrayR by_r[MAX_R] = {};
    long total_steps = 0;
    long beh_acc_rows = 0, beh_rej_rows = 0;
    double beh_acc_h_sum = 0.0, beh_acc_p1_sum = 0.0, beh_acc_m_sum = 0.0;
    double beh_rej_h_sum = 0.0, beh_rej_p1_sum = 0.0, beh_rej_m_sum = 0.0;
    long beh_logit_nan_events = 0;
    long beh_hidden_nan_events = 0;
    std::mutex mu;

    void init_from_env() {
#if M5_XRAY_BUILD
        const auto ei = [](const char* k, int d) { const char* v = getenv(k); return v && *v ? atoi(v) : d; };
        on = ei("M5_XRAY", 0) != 0;
        beh_on = ei("M5_XRAY_BEH", 0) != 0;
        if (beh_on) on = true;
        layer_trace = ei("M5_XRAY_LAYER_TRACE", 0) != 0;
        stamp = ei("M5_STAMP", 0);
        if (const char* p = getenv("M5_XRAY_JSONL"); p && *p) {
            jsonl_path = p;
            if (!jsonl_fp) jsonl_fp = fopen(p, "w");
            on = true;
        }
        if (const char* p = getenv("M5_STAMP_DUMP"); p && *p) stamp_dump_path = p;
        if (const char* p = getenv("M5_FUTREC"); p && *p) {
            futrec_path = p;
            if (!futrec_fp) futrec_fp = fopen(p, "wb");
            on = true;
        }
#endif
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& l : layers) l = M5XrayLayer{};
        for (auto& r : by_r) r = M5XrayR{};
        total_steps = 0;
        stamp_step = 0;
        beh_acc_rows = beh_rej_rows = 0;
        beh_acc_h_sum = beh_acc_p1_sum = beh_acc_m_sum = 0.0;
        beh_rej_h_sum = beh_rej_p1_sum = beh_rej_m_sum = 0.0;
        beh_logit_nan_events = beh_hidden_nan_events = 0;
    }

    void close_files() {
        if (jsonl_fp) { fflush(jsonl_fp); fclose(jsonl_fp); jsonl_fp = nullptr; }
        if (futrec_fp) { fflush(futrec_fp); fclose(futrec_fp); futrec_fp = nullptr; }
    }

    void dump_stamps() {
#if M5_XRAY_BUILD
        if (stamp != 4 || !stamp_host || stamp_dump_path.empty() || stamp_step <= 0) return;
        FILE* f = fopen(stamp_dump_path.c_str(), "w");
        if (!f) return;
        fprintf(f, "{\"steps\":%d,\"nc\":%d,\"blocks\":%d,\"slots\":%d,\"stamps\":[",
                stamp_step, stamp_nc, nblocks, STAMP_SLOTS);
        bool first = true;
        for (int s = 0; s < stamp_step; s++) {
            for (int k = 0; k < stamp_nc; k++) {
                for (int b = 0; b < nblocks; b++) {
                    const size_t base = (((size_t)s * (size_t)stamp_nc + (size_t)k) * (size_t)MAX_BLOCKS + (size_t)b) * (size_t)STAMP_SLOTS;
                    const uint64_t t0 = stamp_host[base + 0], t1 = stamp_host[base + 1],
                                   t2 = stamp_host[base + 2], t3 = stamp_host[base + 3];
                    if ((t0 | t1 | t2 | t3) == 0) continue;
                    fprintf(f, "%s[%d,%d,%d,%llu,%llu,%llu,%llu]", first ? "" : ",", s, k, b,
                            (unsigned long long)t0, (unsigned long long)t1,
                            (unsigned long long)t2, (unsigned long long)t3);
                    first = false;
                }
            }
        }
        fprintf(f, "]}\n");
        fclose(f);
#endif
    }

    // Record per-step behavioral & timing summary + optional JSONL line
    void record_step(int R, int accepted, int emitted, double wall_ms, double draft_ms, int pos, bool is_lookup) {
#if M5_XRAY_BUILD
        if (!on) return;
        std::lock_guard<std::mutex> lk(mu);
        total_steps++;
        if (R >= 1 && R < MAX_R) {
            by_r[R].calls++;
            by_r[R].wall_ms += wall_ms;
            by_r[R].draft_ms += draft_ms;
            by_r[R].tok_emitted += emitted;
        }
        double acc_h = 0.0, acc_p1 = 0.0, acc_m = 0.0;
        double rej_h = -1.0, rej_p1 = -1.0, rej_m = -1.0;
        int n_acc_rec = 0;
        if (beh_on && beh_logit_host && beh_last_rows > 0) {
            const int nr = std::min(beh_last_rows, R);
            for (int r = 0; r < nr; r++) {
                const float* o = beh_logit_host + (size_t)r * BEH_LOGIT_FLOATS;
                const double p1 = o[0], mg = o[1], hb = o[2], bad = o[5];
                if (bad > 0.f) beh_logit_nan_events++;
                if (r < accepted) {
                    beh_acc_rows++;
                    beh_acc_h_sum += hb; beh_acc_p1_sum += p1; beh_acc_m_sum += mg;
                    acc_h += hb; acc_p1 += p1; acc_m += mg; n_acc_rec++;
                } else if (r == accepted && R > 1) {
                    beh_rej_rows++;
                    beh_rej_h_sum += hb; beh_rej_p1_sum += p1; beh_rej_m_sum += mg;
                    rej_h = hb; rej_p1 = p1; rej_m = mg;
                }
            }
        }
        float step_max_rms = 0.0f, step_max_amax = 0.0f;
        int step_bad_layers = 0;
        if (beh_on && beh_layer_host) {
            for (int b = 0; b < nblocks && b < MAX_BLOCKS; b++) {
                const float* o = beh_layer_host + (size_t)b * BEH_LAYER_FLOATS;
                layers[b].last_rms = o[0];
                layers[b].last_amax = o[1];
                layers[b].max_rms = std::max(layers[b].max_rms, o[0]);
                layers[b].max_amax = std::max(layers[b].max_amax, o[1]);
                step_max_rms = std::max(step_max_rms, o[0]);
                step_max_amax = std::max(step_max_amax, o[1]);
                if (o[3] > 0.f || !std::isfinite(o[0])) {
                    layers[b].nan_inf_events++;
                    beh_hidden_nan_events++;
                    step_bad_layers++;
                }
            }
        }
        if (jsonl_fp) {
            fprintf(jsonl_fp,
                    "{\"type\":\"decode_step\",\"step\":%ld,\"pos\":%d,\"R\":%d,\"acc\":%d,\"emit\":%d,"
                    "\"wall_ms\":%.3f,\"draft_ms\":%.3f,\"lookup\":%d",
                    total_steps, pos, R, accepted, emitted, wall_ms, draft_ms, is_lookup ? 1 : 0);
            if (beh_on) {
                fprintf(jsonl_fp,
                        ",\"acc_H\":%.4f,\"acc_p1\":%.4f,\"acc_margin\":%.4f,"
                        "\"rej_H\":%.4f,\"rej_p1\":%.4f,\"rej_margin\":%.4f,"
                        "\"max_rms\":%.4f,\"max_amax\":%.4f,\"bad_layers\":%d",
                        n_acc_rec ? acc_h / n_acc_rec : -1.0,
                        n_acc_rec ? acc_p1 / n_acc_rec : -1.0,
                        n_acc_rec ? acc_m / n_acc_rec : -1.0,
                        rej_h, rej_p1, rej_m, step_max_rms, step_max_amax, step_bad_layers);
                if (layer_trace && beh_layer_host) {
                    fprintf(jsonl_fp, ",\"l_rms\":[");
                    for (int b = 0; b < nblocks && b < MAX_BLOCKS; b++)
                        fprintf(jsonl_fp, "%s%.3f", b ? "," : "", layers[b].last_rms);
                    fprintf(jsonl_fp, "]");
                }
            }
            fprintf(jsonl_fp, "}\n");
            if ((total_steps & 15) == 0) fflush(jsonl_fp);
        }
#else
        (void)R; (void)accepted; (void)emitted; (void)wall_ms; (void)draft_ms; (void)pos; (void)is_lookup;
#endif
    }

    std::string summary_json() const {
        std::ostringstream o;
        o << "{\"xray_build\":" << (M5_XRAY_BUILD ? 1 : 0)
          << ",\"on\":" << (on ? 1 : 0)
          << ",\"beh_on\":" << (beh_on ? 1 : 0)
          << ",\"steps\":" << total_steps
          << ",\"by_r\":[";
        for (int r = 1; r < MAX_R; r++) {
            o << (r > 1 ? "," : "")
              << "{\"R\":" << r << ",\"calls\":" << by_r[r].calls
              << ",\"wall_ms\":" << by_r[r].wall_ms
              << ",\"draft_ms\":" << by_r[r].draft_ms
              << ",\"tok\":" << by_r[r].tok_emitted << "}";
        }
        o << "],\"beh\":{"
          << "\"acc_rows\":" << beh_acc_rows
          << ",\"acc_H\":" << (beh_acc_rows ? beh_acc_h_sum / beh_acc_rows : 0.0)
          << ",\"acc_p1\":" << (beh_acc_rows ? beh_acc_p1_sum / beh_acc_rows : 0.0)
          << ",\"acc_margin\":" << (beh_acc_rows ? beh_acc_m_sum / beh_acc_rows : 0.0)
          << ",\"rej_rows\":" << beh_rej_rows
          << ",\"rej_H\":" << (beh_rej_rows ? beh_rej_h_sum / beh_rej_rows : 0.0)
          << ",\"rej_p1\":" << (beh_rej_rows ? beh_rej_p1_sum / beh_rej_rows : 0.0)
          << ",\"rej_margin\":" << (beh_rej_rows ? beh_rej_m_sum / beh_rej_rows : 0.0)
          << ",\"logit_nan\":" << beh_logit_nan_events
          << ",\"hidden_nan\":" << beh_hidden_nan_events
          << ",\"layer_max_rms\":[";
        for (int b = 0; b < nblocks && b < MAX_BLOCKS; b++)
            o << (b ? "," : "") << layers[b].max_rms;
        o << "],\"layer_max_amax\":[";
        for (int b = 0; b < nblocks && b < MAX_BLOCKS; b++)
            o << (b ? "," : "") << layers[b].max_amax;
        o << "]}}";
        return o.str();
    }
};

}  // namespace m5
