#pragma once
// DSV4.1 X-Ray Diagnostics, Live Knob Reload, Multi-GPU Barrier-Anchored Rank-Skew Stamping,
// and Adaptive DSpark Optimal-Pruning (Huber RLS).
// Upgraded to full GLM-5.3-Flash X-Ray parity with zero overhead when DSV4_XRAY=0 / unset!
//
// Controls (all reloadable live via dsv4_reload_knobs() for single-load multi-probe sweeps!):
// - DSV4_XRAY=1              : Enable per-layer, per-R, per-thread CPU straggler, L3 prefetch, Engram, and DSpark telemetry
// - DSV4_XRAY_STEPS=N        : Auto-dump summary every N passes (0 = dump only via C API / destroy)
// - DSV4_XRAY_LAYER_TRACE=1  : Embed 40-layer per-step deltas inside each decode_step JSONL record
// - DSV4_XRAY_JSONL=PATH     : Per-step JSONL flight recorder (first_token + decode_step records)
// - DSV4_STAMP=4             : Multi-GPU %globaltimer barrier-anchored rank-skew stamping -> DSV4_STAMP_DUMP binary file
// - DSV4_CPU_VERIFY=1|2      : Startup live CPU-vs-GPU MXFP4 numerical parity verification (0 = off)
// - DSV4_DF_OPT=1            : Enable adaptive 2-param Huber RLS + online p_cal(k) optimal DSpark pruning
// - DSV4_FP4_MMA=1|0         : Toggle GPU MXFP4 Tensor-Core MMA vs legacy k_moe_gemv5
// - DSV4_F8_MMA=1|0          : Toggle GPU FP8 dense Tensor-Core MMA (R>=2) vs k_gemv_f8
// - DSV4_L3_MB=N             : Override aggregate L3 size (MiB) for L3-bounded prefetch cap (75%)
// - DSV4_PREFETCH / DSV4_PF_EARLY / DSV4_EARLYMR / DSV4_NOBARTOUCH : Reloadable L3 prefetch controls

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

namespace dsv4 {

struct XrayLayer {
    double route_wait_ms = 0.0;
    double lane_ms = 0.0;
    double lane_ph[5] = {};      // prep, gate_up, glu, down, combine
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
    long n_pred_early_hit = 0, n_pred_early_tot = 0;
    double pf_mb = 0.0;
};

struct XrayM {
    long calls = 0;
    double wall_ms = 0.0;
    double draft_ms = 0.0;
    double route_wait_ms = 0.0;
    double lane_ms = 0.0;
    double head_ms = 0.0;
    double commit_ms = 0.0;
    double engram_ms = 0.0;
    long tok_emitted = 0;
    long n_cold = 0;
    long n_hot = 0;
    double lane_bytes = 0.0;
};

struct XrayStepLayerDelta {
    int l = 0;
    double route_ms = 0.0;
    double lane_ms = 0.0;
    double eg_ms = 0.0;
    int cold = 0;
    int hot = 0;
    int ucold = 0;
    int pf_hit = 0;
    int pf_tot = 0;
};

// Adaptive 2-parameter verify-pass latency model T(R) = a + b * R + online acceptance calibration.
// DSV4_DF_OPT=0: off (stock dspark_tau); 1: binned Huber WLS; 2: v2 RLS (anchored at R=1,6) + online cal_eff exponent!
struct DsparkOpt {
    bool enabled = false;  // Opt-in via DSV4_DF_OPT=1|2
    int mode = 0;          // 0=off, 1=binned WLS, 2=RLS + online cal_eff (GLM DFlashOpt v2)
    int k_min = 0;         // DSV4_DF_KMIN
    double a = 11.0;       // fixed pass overhead ms (attention + dense + head + draft)
    double b = 11.0;       // marginal cost per extra verify row ms (hybrid CPU cold MoE)
    double a0 = 11.0, b0 = 11.0;
    double bin_t[7] = {0.0, 22.0, 33.0, 44.0, 55.0, 66.0, 77.0};
    double bin_w[7] = {};
    double bin_decay = 0.985;
    double huber_delta = 15.0;
    // Mode 2 (DFlashOpt v2) exponentially-weighted 2-param RLS accumulators + online calibration exponent
    double rls_w = 0.0, rls_m = 0.0, rls_m2 = 0.0, rls_y = 0.0, rls_my = 0.0;
    double rls_decay = 0.97;
    double cal_eff = 1.0;   // online exponent on cum_p (actual vs predicted acceptance rate)
    double cal_obs_acc = 0.0, cal_obs_pred = 0.0;
    long n_obs = 0;
    double cal_num[5] = {8.0, 8.0, 8.0, 8.0, 8.0};
    double cal_den[5] = {8.0, 8.0, 8.0, 8.0, 8.0};
    long k_hist[6] = {};
    double pred_err_sum = 0.0;

    void reset() {
        a = a0; b = b0;
        for (int r = 1; r <= 6; r++) { bin_t[r] = a0 + b0 * (double)r; bin_w[r] = 0.0; }
        rls_w = rls_m = rls_m2 = rls_y = rls_my = 0.0;
        cal_eff = 1.0; cal_obs_acc = 0.0; cal_obs_pred = 0.0;
        n_obs = 0; pred_err_sum = 0.0;
        for (int i = 0; i < 5; i++) { cal_num[i] = 8.0; cal_den[i] = 8.0; }
        for (int i = 0; i < 6; i++) k_hist[i] = 0;
    }

    void refit() {
        if (mode == 2 && rls_w > 0.5) {
            // Weakly anchored at R=1 and R=6 to hardware prior (a0, b0) so narrow single-R runs stay stable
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
                a = std::clamp(inter, 4.0, 200.0);
                b = std::clamp(slope, 0.5, 80.0);
            }
            return;
        }
        double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        int nbins = 0;
        for (int r = 1; r <= 6; r++) {
            if (bin_w[r] <= 0.0) continue;
            nbins++;
            const double w = std::min(bin_w[r], 25.0);
            const double x = (double)r;
            const double y = bin_t[r];
            sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
        }
        const double wp = (nbins >= 2 && sw >= 10.0) ? (0.25 / (1.0 + 0.1 * sw)) : 0.5;
        for (int r : {1, 6}) {
            const double yr = a0 + b0 * (double)r;
            sw += wp; sx += wp * r; sy += wp * yr; sxx += wp * r * r; sxy += wp * r * yr;
        }
        const double det = sw * sxx - sx * sx;
        if (det > 1e-9) {
            const double na = (sxx * sy - sx * sxy) / det;
            const double nb = (sw * sxy - sx * sy) / det;
            a = std::clamp(na, 1.0, 500.0);
            b = std::clamp(nb, 0.05, 100.0);
        }
    }

    void observe_pass(int R, double pass_ms) {
        if (R < 1 || R > 6 || !(pass_ms > 0.1 && pass_ms < 5000.0)) return;
        const double yhat = a + b * (double)R;
        const double err = pass_ms - yhat;
        pred_err_sum += std::abs(err);
        if (mode == 2) {
            const double hw = (std::abs(err) <= huber_delta) ? 1.0 : (huber_delta / std::abs(err));
            rls_w  = rls_w  * rls_decay + hw;
            rls_m  = rls_m  * rls_decay + hw * (double)R;
            rls_m2 = rls_m2 * rls_decay + hw * (double)R * (double)R;
            rls_y  = rls_y  * rls_decay + hw * pass_ms;
            rls_my = rls_my * rls_decay + hw * (double)R * pass_ms;
        }
        if (bin_w[R] <= 0.0) {
            bin_t[R] = pass_ms;
            bin_w[R] = 1.0;
        } else {
            const double berr = pass_ms - bin_t[R];
            const double hw = (std::abs(berr) <= huber_delta) ? 1.0 : (huber_delta / std::abs(berr));
            const double nw = bin_w[R] * bin_decay + hw;
            bin_t[R] = (bin_t[R] * bin_w[R] * bin_decay + pass_ms * hw) / nw;
            bin_w[R] = std::min(nw, 50.0);
        }
        n_obs++;
        refit();
    }

    void observe_accept(int nd, int accepted, const float* raw_p) {
        double step_pred = 0.0, cum = 1.0;
        for (int j = 0; j < nd && j < 5; j++) {
            const double rp = std::clamp((double)raw_p[j], 0.01, 0.999);
            cum *= rp;
            step_pred += cum;
            if (j <= accepted) {
                const double hit = (j < accepted) ? 1.0 : 0.0;
                cal_num[j] = 0.98 * cal_num[j] + hit;
                cal_den[j] = 0.98 * cal_den[j] + rp;
            }
        }
        if (nd > 0) {
            cal_obs_acc  = 0.96 * cal_obs_acc  + (double)accepted;
            cal_obs_pred = 0.96 * cal_obs_pred + step_pred;
            if (cal_obs_pred > 4.0) {
                // If actual < predicted, exponent > 1 discounts optimistic cum_p; if actual > predicted, exponent < 1
                const double ratio = std::clamp(cal_obs_acc / std::max(0.25, cal_obs_pred), 0.35, 1.50);
                const double target_exp = std::clamp(1.0 / ratio, 0.65, 2.20);
                cal_eff = 0.85 * cal_eff + 0.15 * target_exp;
            }
        }
    }

    int choose_nd(int max_nd, const float* raw_p) {
        max_nd = std::clamp(max_nd, 0, 5);
        const int lo_k = std::clamp(k_min, 0, max_nd);
        double best_rate = -1.0;
        int best_k = lo_k;
        double cum_p = 1.0;
        double exp_toks = 1.0;
        for (int k = 0; k <= max_nd; k++) {
            if (k > 0) {
                if (mode == 2) {
                    const double scale = std::clamp(cal_num[k - 1] / std::max(1e-6, cal_den[k - 1]), 0.55, 1.15);
                    const double pj = std::clamp((double)raw_p[k - 1] * scale, 1e-4, 0.995);
                    cum_p *= pj;
                    exp_toks += std::pow(std::max(1e-6, cum_p), cal_eff);
                } else {
                    const double scale = std::clamp(cal_num[k - 1] / std::max(1e-6, cal_den[k - 1]), 0.40, 1.00);
                    const double pj = std::clamp((double)raw_p[k - 1] * scale, 0.0, 0.995);
                    cum_p *= pj;
                    exp_toks += cum_p;
                }
            }
            if (k < lo_k) continue;
            const double t_ms = std::max(0.5, a + b * (double)(k + 1));
            const double rate = exp_toks / t_ms;
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        k_hist[best_k]++;
        return best_k;
    }
};

struct XrayState {
    static constexpr int STAMP_MAX_STEPS = 256;
    static constexpr int STAMP_SLOTS = 4;  // 0=pre_x2, 1=post_x2(barrier), 2=pre_x5, 3=post_x5

    bool on = false;
    bool tier_freeze = false;
    bool layer_trace = false;
    int dump_every = 0;
    int stamp = 0;
    std::string stamp_dump_path;
    std::string jsonl_path;
    FILE* jsonl_fp = nullptr;
    std::mutex mu;

    long passes = 0;
    long tokens = 0;
    long step_idx = 0;
    double total_ms = 0.0;
    double prefill_ms = 0.0;
    long prefill_toks = 0;
    long prefill_calls = 0;

    // Hardware / L3 telemetry
    int l3_mb = 0;
    std::string l3_src = "probed";
    size_t l3_cap_bytes = 0;
    long pf_cap_hits = 0;

    // Engram telemetry
    std::atomic<long long> eg_cache_hits{0};
    std::atomic<long long> eg_cache_misses{0};
    std::atomic<long long> eg_nvme_reads{0};
    std::atomic<long long> eg_scale_ram_hits{0};

    // GPU kernel mode counters
    std::atomic<long long> mxfp4_mma_calls{0};
    std::atomic<long long> f8_mma_calls{0};

    // Per-layer & per-R breakdowns
    XrayLayer layers[NL] = {};
    XrayM by_r[MAXR + 1] = {};

    // Per-position DSpark calibration telemetry (independent of DsparkOpt enabled/disabled!)
    long pos_tested[5] = {};
    long pos_acc[5] = {};
    double pos_pcal_sum[5] = {};

    // CPU lane per-worker straggler stats (synced from CpuLane::copy_worker_prof in xray_dump)
    static constexpr int MAX_W = 64;
    int n_workers = 0;
    double worker_gu_ms[MAX_W] = {};
    double worker_dn_ms[MAX_W] = {};
    double worker_busy_ms[MAX_W] = {};
    double worker_wait_ms[MAX_W] = {};
    long worker_runs = 0;
    long stolen1 = 0;
    long stolen3 = 0;

    // Multi-GPU %globaltimer rank-skew stamp buffer (allocated ONLY when DSV4_STAMP=4)
    static constexpr int STAMP_MAX_CARDS = 8;
    int stamp_nc = 0;
    int stamp_step = 0;
    uint64_t* stamp_host = nullptr;   // pinned mapped [STAMP_MAX_STEPS][stamp_nc][NL][STAMP_SLOTS]
    uint64_t* stamp_dev[STAMP_MAX_CARDS] = {};

    // Adaptive DSpark optimizer
    DsparkOpt df_opt;

    void reload_env() {
        std::lock_guard<std::mutex> lk(mu);
        const char* v = getenv("DSV4_XRAY");
        on = v && *v && atoi(v) != 0;
        const char* lt = getenv("DSV4_XRAY_LAYER_TRACE");
        layer_trace = lt && *lt && atoi(lt) != 0;
        const char* ds = getenv("DSV4_XRAY_STEPS");
        dump_every = (ds && *ds) ? std::max(0, atoi(ds)) : 0;
        const char* st = getenv("DSV4_STAMP");
        stamp = (st && *st) ? atoi(st) : 0;
        const char* sp = getenv("DSV4_STAMP_DUMP");
        if (sp && *sp) stamp_dump_path = sp;
        const char* dfo = getenv("DSV4_DF_OPT");
        df_opt.mode = (dfo && *dfo) ? std::clamp(atoi(dfo), 0, 2) : 0;
        df_opt.enabled = df_opt.mode > 0;
        if (const char* km = getenv("DSV4_DF_KMIN"); km && *km) df_opt.k_min = std::clamp(atoi(km), 0, 5);
        if (const char* fx = getenv("DSV4_DF_FIXED_MS"); fx && *fx) df_opt.a0 = std::clamp(atof(fx), 1.0, 200.0);
        if (const char* rw = getenv("DSV4_DF_ROW_MS"); rw && *rw) df_opt.b0 = std::clamp(atof(rw), 0.5, 80.0);
        const char* jp = getenv("DSV4_XRAY_JSONL");
        std::string np = (jp && *jp) ? jp : "";
        if (np != jsonl_path) {
            if (jsonl_fp) { fclose(jsonl_fp); jsonl_fp = nullptr; }
            jsonl_path = np;
            if (!jsonl_path.empty()) jsonl_fp = fopen(jsonl_path.c_str(), "a");
        }
    }

    void set_trace(const char* path) {
        std::lock_guard<std::mutex> lk(mu);
        if (jsonl_fp) { fclose(jsonl_fp); jsonl_fp = nullptr; }
        jsonl_path = (path && *path) ? path : "";
        step_idx = 0;
        if (!jsonl_path.empty()) {
            jsonl_fp = fopen(jsonl_path.c_str(), "w");
            on = true;
        }
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu);
        passes = 0; tokens = 0; step_idx = 0; total_ms = 0.0;
        prefill_ms = 0.0; prefill_toks = 0; prefill_calls = 0;
        eg_cache_hits = 0; eg_cache_misses = 0; eg_nvme_reads = 0; eg_scale_ram_hits = 0;
        mxfp4_mma_calls = 0; f8_mma_calls = 0;
        pf_cap_hits = 0; stolen1 = 0; stolen3 = 0;
        for (int l = 0; l < NL; l++) layers[l] = XrayLayer{};
        for (int r = 0; r <= MAXR; r++) by_r[r] = XrayM{};
        for (int j = 0; j < 5; j++) { pos_tested[j] = 0; pos_acc[j] = 0; pos_pcal_sum[j] = 0.0; }
        for (int w = 0; w < MAX_W; w++) {
            worker_gu_ms[w] = 0.0; worker_dn_ms[w] = 0.0;
            worker_busy_ms[w] = 0.0; worker_wait_ms[w] = 0.0;
        }
        worker_runs = 0;
        stamp_step = 0;
    }

    void flush_stamps() {
        if (!stamp_host || stamp_step <= 0 || stamp_dump_path.empty()) return;
        FILE* f = fopen(stamp_dump_path.c_str(), "wb");
        if (!f) return;
        // Binary header: magic(4), version(4), steps(4), nc(4), nl(4), slots(4) = 24 bytes
        const uint32_t hdr[6] = {0x34565344u, 1u, (uint32_t)stamp_step, (uint32_t)stamp_nc, (uint32_t)NL, (uint32_t)STAMP_SLOTS};
        fwrite(hdr, sizeof(uint32_t), 6, f);
        const size_t nvals = (size_t)stamp_step * (size_t)stamp_nc * (size_t)NL * (size_t)STAMP_SLOTS;
        fwrite(stamp_host, sizeof(uint64_t), nvals, f);
        fclose(f);
    }

    void log_first_token_jsonl(const char* tag, const char* drafter, int prompt_len, int first_tok,
                               double pf_ms, double draft_ms, int first_k) {
        if (!jsonl_fp) return;
        std::lock_guard<std::mutex> lk(mu);
        if (!jsonl_fp) return;
        fprintf(jsonl_fp,
                "{\"type\":\"first_token\",\"tag\":\"%s\",\"drafter\":\"%s\",\"prompt_len\":%d,"
                "\"first_tok\":%d,\"pf_ms\":%.3f,\"first_draft_ms\":%.3f,\"first_k\":%d}\n",
                tag ? tag : "", drafter ? drafter : "dspark", prompt_len, first_tok, pf_ms, draft_ms, first_k);
        fflush(jsonl_fp);
    }

    void log_step_jsonl(int pos, int R, int accepted, const char* drafter,
                        double wall_ms, double draft_ms, double route_ms, double lane_ms,
                        double head_ms, double commit_ms, double eg_ms,
                        int ncold, int nhot, int ucold, double lane_bytes,
                        int pf_hit, int pf_tot, const float* p_cal, int nd_cal,
                        const XrayStepLayerDelta* ldelta = nullptr) {
        if (!jsonl_fp) return;
        std::lock_guard<std::mutex> lk(mu);
        if (!jsonl_fp) return;
        const long idx = ++step_idx;
        const double bw = lane_ms > 1e-6 ? (lane_bytes / 1e6 / lane_ms) : 0.0;
        fprintf(jsonl_fp,
                "{\"type\":\"decode_step\",\"idx\":%ld,\"pos\":%d,\"drafter\":\"%s\",\"R\":%d,\"acc\":%d,"
                "\"wall_ms\":%.3f,\"draft_ms\":%.3f,\"route_ms\":%.3f,\"lane_ms\":%.3f,"
                "\"head_ms\":%.3f,\"commit_ms\":%.3f,\"eg_ms\":%.3f,"
                "\"ncold\":%d,\"nhot\":%d,\"ucold\":%d,\"lane_mb\":%.2f,\"lane_gb_s\":%.1f,"
                "\"pf_hit\":%d,\"pf_tot\":%d,\"df_a\":%.3f,\"df_b\":%.3f,\"p_cal\":[",
                idx, pos, drafter ? drafter : "dspark", R, accepted,
                wall_ms, draft_ms, route_ms, lane_ms, head_ms, commit_ms, eg_ms,
                ncold, nhot, ucold, lane_bytes / 1e6, bw, pf_hit, pf_tot, df_opt.a, df_opt.b);
        for (int j = 0; j < nd_cal && j < 5; j++) {
            if (j) fputc(',', jsonl_fp);
            fprintf(jsonl_fp, "%.4f", p_cal ? p_cal[j] : 0.0f);
        }
        fputc(']', jsonl_fp);
        if (ldelta && layer_trace) {
            fputs(",\"layers\":[", jsonl_fp);
            for (int l = 0; l < NL; l++) {
                if (l) fputc(',', jsonl_fp);
                const auto& d = ldelta[l];
                fprintf(jsonl_fp, "{\"l\":%d,\"r\":%.3f,\"ln\":%.3f,\"eg\":%.3f,\"c\":%d,\"h\":%d,\"u\":%d,\"ph\":%d,\"pt\":%d}",
                        d.l, d.route_ms, d.lane_ms, d.eg_ms, d.cold, d.hot, d.ucold, d.pf_hit, d.pf_tot);
            }
            fputc(']', jsonl_fp);
        }
        fputs("}\n", jsonl_fp);
        fflush(jsonl_fp);
    }

    static double calc_imbal(const double* vals, int n, double div) {
        if (n <= 1 || div <= 0.0) return 1.0;
        std::vector<double> v;
        v.reserve(n);
        for (int i = 0; i < n; i++) v.push_back(vals[i] / div);
        std::sort(v.begin(), v.end());
        const double med = v[n / 2];
        return med > 1e-6 ? (v.back() / med) : 1.0;
    }

    std::string dump_json() {
        std::lock_guard<std::mutex> lk(mu);
        std::ostringstream o;
        const double tps = total_ms > 0.0 ? (1000.0 * tokens / total_ms) : 0.0;
        const double pf_tps = prefill_ms > 0.0 ? (1000.0 * prefill_toks / prefill_ms) : 0.0;
        const long long egh = eg_cache_hits.load(), egm = eg_cache_misses.load();
        const double eg_hr = (egh + egm) > 0 ? (double)egh / (double)(egh + egm) : 0.0;
        long tot_pt = 0, tot_ph = 0, tot_et = 0, tot_eh = 0;
        double tot_pf_mb = 0.0;
        for (int l = 0; l < NL; l++) {
            tot_pt += layers[l].n_pred_tot;
            tot_ph += layers[l].n_pred_hit;
            tot_et += layers[l].n_pred_early_tot;
            tot_eh += layers[l].n_pred_early_hit;
            tot_pf_mb += layers[l].pf_mb;
        }
        const double pf_hr = tot_pt > 0 ? (double)tot_ph / (double)tot_pt : 0.0;
        const double pfe_hr = tot_et > 0 ? (double)tot_eh / (double)tot_et : 0.0;

        o << "{";
        o << "\"passes\":" << passes << ",\"tokens\":" << tokens
          << ",\"total_ms\":" << total_ms << ",\"tok_s\":" << tps
          << ",\"prefill_calls\":" << prefill_calls << ",\"prefill_toks\":" << prefill_toks
          << ",\"prefill_ms\":" << prefill_ms << ",\"prefill_tok_s\":" << pf_tps
          << ",\"mxfp4_mma_calls\":" << mxfp4_mma_calls.load()
          << ",\"f8_mma_calls\":" << f8_mma_calls.load()
          << ",\"l3\":{\"l3_mb\":" << l3_mb << ",\"src\":\"" << l3_src << "\",\"cap_mb\":" << (l3_cap_bytes >> 20)
          << ",\"pf_cap_hits\":" << pf_cap_hits << ",\"pf_tot\":" << tot_pt << ",\"pf_hit\":" << tot_ph
          << ",\"pf_hit_rate\":" << pf_hr << ",\"pfe_tot\":" << tot_et << ",\"pfe_hit\":" << tot_eh
          << ",\"pfe_hit_rate\":" << pfe_hr << ",\"pf_mb_per_pass\":" << (passes > 0 ? tot_pf_mb / passes : 0.0) << "}"
          << ",\"engram\":{\"cache_hits\":" << egh << ",\"cache_misses\":" << egm
          << ",\"cache_hit_rate\":" << eg_hr << ",\"nvme_reads\":" << eg_nvme_reads.load()
          << ",\"scale_ram_hits\":" << eg_scale_ram_hits.load() << "}";
        o << ",\"dspark_opt\":{\"enabled\":" << (df_opt.enabled ? "true" : "false")
          << ",\"a_ms\":" << df_opt.a << ",\"b_ms\":" << df_opt.b << ",\"obs\":" << df_opt.n_obs
          << ",\"k_hist\":[" << df_opt.k_hist[0] << "," << df_opt.k_hist[1] << "," << df_opt.k_hist[2]
          << "," << df_opt.k_hist[3] << "," << df_opt.k_hist[4] << "," << df_opt.k_hist[5] << "]}";
        o << ",\"df_pos\":[";
        for (int j = 0; j < 5; j++) {
            if (j) o << ",";
            const double cnt = (double)pos_tested[j];
            const double pred = cnt > 0 ? pos_pcal_sum[j] / cnt : 0.0;
            const double act = cnt > 0 ? (double)pos_acc[j] / cnt : 0.0;
            const double ratio = pred > 1e-6 ? (act / pred) : 1.0;
            o << "{\"pos\":" << j << ",\"cnt\":" << pos_tested[j]
              << ",\"pred_pcal\":" << pred << ",\"actual_acc\":" << act << ",\"ratio\":" << ratio << "}";
        }
        o << "],\"by_r\":{";
        bool first = true;
        for (int r = 1; r <= MAXR; r++) {
            const auto& m = by_r[r];
            if (m.calls == 0) continue;
            if (!first) o << ",";
            first = false;
            const double c = (double)m.calls;
            const double bw = m.lane_ms > 0.0 ? (m.lane_bytes / 1e6 / m.lane_ms) : 0.0;
            o << "\"" << r << "\":{\"calls\":" << m.calls
              << ",\"wall_ms\":" << (m.wall_ms / c) << ",\"draft_ms\":" << (m.draft_ms / c)
              << ",\"route_ms\":" << (m.route_wait_ms / c) << ",\"lane_ms\":" << (m.lane_ms / c)
              << ",\"head_ms\":" << (m.head_ms / c) << ",\"commit_ms\":" << (m.commit_ms / c)
              << ",\"engram_ms\":" << (m.engram_ms / c)
              << ",\"avg_toks\":" << (m.tok_emitted / c)
              << ",\"avg_cold\":" << (m.n_cold / c) << ",\"avg_hot\":" << (m.n_hot / c)
              << ",\"lane_gb_s\":" << bw << "}";
        }
        o << "},\"layers\":[";
        for (int l = 0; l < NL; l++) {
            const auto& L = layers[l];
            const double c = std::max(1.0, (double)L.calls);
            const double bw = L.lane_ms > 0.0 ? (L.lane_bytes / 1e6 / L.lane_ms) : 0.0;
            if (l) o << ",";
            o << "{\"l\":" << l << ",\"calls\":" << L.calls
              << ",\"route_ms\":" << (L.route_wait_ms / c)
              << ",\"lane_ms\":" << (L.lane_ms / c)
              << ",\"engram_ms\":" << (L.engram_ms / c)
              << ",\"cold\":" << (L.n_cold_jobs / c)
              << ",\"hot\":" << (L.n_hot_jobs / c)
              << ",\"ucold\":" << (L.n_uniq_cold / c)
              << ",\"lane_gb_s\":" << bw
              << ",\"admit\":" << L.n_admit
              << ",\"pf_hit\":" << L.n_pred_hit << ",\"pf_tot\":" << L.n_pred_tot
              << ",\"ph\":[" << (L.lane_ph[0] / c) << "," << (L.lane_ph[1] / c) << ","
              << (L.lane_ph[2] / c) << "," << (L.lane_ph[3] / c) << "," << (L.lane_ph[4] / c) << "]}";
        }
        const double wc = std::max(1.0, (double)worker_runs);
        const double gu_imbal = calc_imbal(worker_gu_ms, n_workers, wc);
        const double dn_imbal = calc_imbal(worker_dn_ms, n_workers, wc);
        const double busy_imbal = calc_imbal(worker_busy_ms, n_workers, wc);
        o << "],\"workers\":{\"n\":" << n_workers << ",\"runs\":" << worker_runs
          << ",\"gu_imbal\":" << gu_imbal << ",\"dn_imbal\":" << dn_imbal << ",\"busy_imbal\":" << busy_imbal
          << ",\"stolen1\":" << stolen1 << ",\"stolen3\":" << stolen3 << ",\"gu_ms\":[";
        for (int w = 0; w < n_workers && w < MAX_W; w++) { if (w) o << ","; o << (worker_gu_ms[w] / wc); }
        o << "],\"dn_ms\":[";
        for (int w = 0; w < n_workers && w < MAX_W; w++) { if (w) o << ","; o << (worker_dn_ms[w] / wc); }
        o << "],\"busy_ms\":[";
        for (int w = 0; w < n_workers && w < MAX_W; w++) { if (w) o << ","; o << (worker_busy_ms[w] / wc); }
        o << "],\"wait_ms\":[";
        for (int w = 0; w < n_workers && w < MAX_W; w++) { if (w) o << ","; o << (worker_wait_ms[w] / wc); }
        o << "]}}";
        return o.str();
    }
};

}  // namespace dsv4
