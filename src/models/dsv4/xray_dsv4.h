#pragma once
// DSV4.1 X-Ray Diagnostics, Live Knob Reload, and Adaptive DSpark Optimal-Pruning (Huber RLS).
// Ported from GLM-5.3-Flash (tools/glm/glm_xray_diag.py + glm_step.cu + glm_dflash2_engine.cu)
// with zero overhead when DSV4_XRAY=0 / unset!
//
// Controls (all reloadable live via dsv4_reload_knobs() for single-load multi-probe sweeps!):
// - DSV4_XRAY=1              : Enable per-layer, per-m, per-thread CPU straggler, Engram, and DSpark telemetry
// - DSV4_XRAY_STEPS=N        : Auto-dump summary every N passes (0 = dump only via C API / destroy)
// - DSV4_XRAY_JSONL=PATH     : Per-step JSONL flight recorder (pos, R, accepted, draft_ms, attn_ms, moe_ms, lane_ms, eg_ms, cold)
// - DSV4_STAMP=0..5          : Step-level phase timestamps & GPU event syncs
// - DSV4_DF_OPT=1            : Enable adaptive 2-param Huber RLS + online p_cal(k) optimal DSpark pruning (default 0 for deterministic greedy)
// - DSV4_DF_EFF_MIN=0.80     : Minimum efficiency threshold for pruning
// - DSV4_FP4_MMA=1|0         : Toggle GPU MXFP4 Tensor-Core MMA vs legacy k_moe_gemv5
// - DSV4_F8_MMA=1|0          : Toggle GPU FP8 dense Tensor-Core MMA (R>=2) vs k_gemv_f8
// - DSV4_EG_SCALE_RAM=1|0    : Toggle native Engram scales preloaded in RAM (2x fewer NVMe IOPS)
// - DSV4_EG_CACHE_GIB=auto|N : Hot-row Engram FP8 weight cache size in GiB (0 = off)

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

// Adaptive 2-parameter per-R exponentially-weighted binned WLS model of verify pass latency T(R) = a + b * R
// + online per-position conditional acceptance calibration p_cal(j).
// Each R in [1..6] keeps independent bin memory so narrow-R stretches never collapse the slope b,
// and Huber outlier clipping (delta=15 ms) suppresses OS/thermal spikes without clipping genuine hit-rate variance.
struct DsparkOpt {
    bool enabled = false;  // Opt-in via DSV4_DF_OPT=1 (stock dspark_tau=0.50 won Probe C A/B on narrative+code)
    double a = 11.0;      // fixed pass overhead ms (attention + dense + head + draft)
    double b = 11.0;      // marginal cost per extra verify row ms (hybrid CPU cold MoE; adapts to any rig)
    double a0 = 11.0, b0 = 11.0;   // gentle prior anchor
    double bin_t[7] = {0.0, 22.0, 33.0, 44.0, 55.0, 66.0, 77.0};
    double bin_w[7] = {};
    double bin_decay = 0.985;
    double huber_delta = 15.0;
    long n_obs = 0;
    // Per-depth calibration scale: ratio of realized accept to raw sigmoid(dconf)
    double cal_num[5] = {8.0, 8.0, 8.0, 8.0, 8.0};
    double cal_den[5] = {8.0, 8.0, 8.0, 8.0, 8.0};
    long k_hist[6] = {};
    double pred_err_sum = 0.0;

    void reset() {
        a = a0; b = b0;
        for (int r = 1; r <= 6; r++) { bin_t[r] = a0 + b0 * (double)r; bin_w[r] = 0.0; }
        n_obs = 0; pred_err_sum = 0.0;
        for (int i = 0; i < 5; i++) { cal_num[i] = 8.0; cal_den[i] = 8.0; }
        for (int i = 0; i < 6; i++) k_hist[i] = 0;
    }

    void refit() {
        // Weighted least squares over per-R bins + adaptive prior anchor (vanishes once >=2 R bins have data!)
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
        for (int j = 0; j < nd && j <= accepted && j < 5; j++) {
            const double rp = std::clamp((double)raw_p[j], 0.01, 0.999);
            const double hit = (j < accepted) ? 1.0 : 0.0;
            cal_num[j] = 0.98 * cal_num[j] + hit;
            cal_den[j] = 0.98 * cal_den[j] + rp;
        }
    }

    // Choose optimal draft count k* in [0..max_nd] maximizing expected tokens / ms = (1 + sum_{j<k} prod_{i<=j} p_cal[i]) / T(k+1)
    int choose_nd(int max_nd, const float* raw_p) {
        max_nd = std::clamp(max_nd, 0, 5);
        double best_rate = -1.0;
        int best_k = 0;
        double cum_p = 1.0;
        double exp_toks = 1.0;
        for (int k = 0; k <= max_nd; k++) {
            if (k > 0) {
                // Clamp calibration scale <= 1.0 so high-confidence (0.9->1.0) hits never over-inflate boundary drafts!
                const double scale = std::clamp(cal_num[k - 1] / std::max(1e-6, cal_den[k - 1]), 0.40, 1.00);
                const double pj = std::clamp((double)raw_p[k - 1] * scale, 0.0, 0.995);
                cum_p *= pj;
                exp_toks += cum_p;
            }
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
    bool on = false;
    int dump_every = 0;
    int stamp = 0;
    std::string jsonl_path;
    FILE* jsonl_fp = nullptr;
    std::mutex mu;

    long passes = 0;
    long tokens = 0;
    double total_ms = 0.0;
    double prefill_ms = 0.0;
    long prefill_toks = 0;
    long prefill_calls = 0;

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

    // CPU lane per-worker straggler stats (rdtsc cycles)
    static constexpr int MAX_W = 64;
    int n_workers = 0;
    double worker_busy_ms[MAX_W] = {};
    double worker_wait_ms[MAX_W] = {};
    long worker_runs = 0;

    // Adaptive DSpark optimizer
    DsparkOpt df_opt;

    void reload_env() {
        std::lock_guard<std::mutex> lk(mu);
        const char* v = getenv("DSV4_XRAY");
        on = v && *v && atoi(v) != 0;
        const char* ds = getenv("DSV4_XRAY_STEPS");
        dump_every = (ds && *ds) ? std::max(0, atoi(ds)) : 0;
        const char* st = getenv("DSV4_STAMP");
        stamp = (st && *st) ? atoi(st) : 0;
        const char* dfo = getenv("DSV4_DF_OPT");
        df_opt.enabled = (dfo && *dfo && atoi(dfo) != 0);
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
        if (!jsonl_path.empty()) {
            jsonl_fp = fopen(jsonl_path.c_str(), "w");
            on = true;
        }
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu);
        passes = 0; tokens = 0; total_ms = 0.0;
        prefill_ms = 0.0; prefill_toks = 0; prefill_calls = 0;
        eg_cache_hits = 0; eg_cache_misses = 0; eg_nvme_reads = 0; eg_scale_ram_hits = 0;
        mxfp4_mma_calls = 0; f8_mma_calls = 0;
        for (int l = 0; l < NL; l++) layers[l] = XrayLayer{};
        for (int r = 0; r <= MAXR; r++) by_r[r] = XrayM{};
        for (int w = 0; w < MAX_W; w++) { worker_busy_ms[w] = 0.0; worker_wait_ms[w] = 0.0; }
        worker_runs = 0;
    }

    void log_step_jsonl(int pos, int R, int accepted, double wall_ms, double draft_ms,
                        double route_ms, double lane_ms, double head_ms, double eg_ms,
                        int ncold, int nhot, double lane_bytes) {
        if (!jsonl_fp) return;
        std::lock_guard<std::mutex> lk(mu);
        if (!jsonl_fp) return;
        fprintf(jsonl_fp,
                "{\"pos\":%d,\"R\":%d,\"acc\":%d,\"wall_ms\":%.3f,\"draft_ms\":%.3f,"
                "\"route_ms\":%.3f,\"lane_ms\":%.3f,\"head_ms\":%.3f,\"eg_ms\":%.3f,"
                "\"ncold\":%d,\"nhot\":%d,\"lane_mb\":%.2f,\"df_a\":%.3f,\"df_b\":%.3f}\n",
                pos, R, accepted, wall_ms, draft_ms, route_ms, lane_ms, head_ms, eg_ms,
                ncold, nhot, lane_bytes / 1e6, df_opt.a, df_opt.b);
        fflush(jsonl_fp);
    }

    std::string dump_json() {
        std::lock_guard<std::mutex> lk(mu);
        std::ostringstream o;
        const double tps = total_ms > 0.0 ? (1000.0 * tokens / total_ms) : 0.0;
        const double pf_tps = prefill_ms > 0.0 ? (1000.0 * prefill_toks / prefill_ms) : 0.0;
        const long long egh = eg_cache_hits.load(), egm = eg_cache_misses.load();
        const double eg_hr = (egh + egm) > 0 ? (double)egh / (double)(egh + egm) : 0.0;
        o << "{";
        o << "\"passes\":" << passes << ",\"tokens\":" << tokens
          << ",\"total_ms\":" << total_ms << ",\"tok_s\":" << tps
          << ",\"prefill_calls\":" << prefill_calls << ",\"prefill_toks\":" << prefill_toks
          << ",\"prefill_ms\":" << prefill_ms << ",\"prefill_tok_s\":" << pf_tps
          << ",\"mxfp4_mma_calls\":" << mxfp4_mma_calls.load()
          << ",\"f8_mma_calls\":" << f8_mma_calls.load()
          << ",\"engram\":{\"cache_hits\":" << egh << ",\"cache_misses\":" << egm
          << ",\"cache_hit_rate\":" << eg_hr << ",\"nvme_reads\":" << eg_nvme_reads.load()
          << ",\"scale_ram_hits\":" << eg_scale_ram_hits.load() << "}";
        o << ",\"dspark_opt\":{\"enabled\":" << (df_opt.enabled ? "true" : "false")
          << ",\"a_ms\":" << df_opt.a << ",\"b_ms\":" << df_opt.b << ",\"obs\":" << df_opt.n_obs
          << ",\"k_hist\":[" << df_opt.k_hist[0] << "," << df_opt.k_hist[1] << "," << df_opt.k_hist[2]
          << "," << df_opt.k_hist[3] << "," << df_opt.k_hist[4] << "," << df_opt.k_hist[5] << "]}";
        o << ",\"by_r\":{";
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
              << ",\"ph\":[" << (L.lane_ph[0] / c) << "," << (L.lane_ph[1] / c) << ","
              << (L.lane_ph[2] / c) << "," << (L.lane_ph[3] / c) << "," << (L.lane_ph[4] / c) << "]}";
        }
        o << "],\"workers\":{\"n\":" << n_workers << ",\"runs\":" << worker_runs << ",\"busy_ms\":[";
        const double wc = std::max(1.0, (double)worker_runs);
        for (int w = 0; w < n_workers && w < MAX_W; w++) {
            if (w) o << ",";
            o << (worker_busy_ms[w] / wc);
        }
        o << "],\"wait_ms\":[";
        for (int w = 0; w < n_workers && w < MAX_W; w++) {
            if (w) o << ",";
            o << (worker_wait_ms[w] / wc);
        }
        o << "]}}";
        return o.str();
    }
};

}  // namespace dsv4
