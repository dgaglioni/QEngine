#pragma once
// Split plan of the DSV4 engine: what each card holds for a given card count (attention heads by wo_a group, wo_b rows,
// output head rows, the layer cut). Pure host arithmetic, no CUDA: tests/dsv4_plan_unit.cpp runs it on the CPU.
// 3 cards give the numbers the engine always had; the arithmetic and engine support 1..MAXCARDS (1..12 GPUs).
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace dsv4 {

constexpr int MAXCARDS = 12;  // size of every array indexed by a card (supports 1..12 GPUs)
constexpr int WOB_UNIT = 32;  // wo_b rows go in blocks of 32 (the weight's scale blocks)

// Shares by position: position 0 = the layer's owner, then the other cards in ascending order.
struct AttnShares {
    int nc = 0;
    int g0[MAXCARDS] = {}, ng[MAXCARDS] = {};   // wo_a groups (8 heads each)
    int n0[MAXCARDS] = {}, nn[MAXCARDS] = {};   // wo_b rows
};
// groups: an even split, the spare groups on the last positions (the owner also runs the layer's unsplit work);
// rows: cumulative rounding of rows / unit * i / nc (3 cards: 1696 / 1728 / 1696)
inline AttnShares attn_shares(int nc, int groups, int rows) {
    AttnShares s;
    s.nc = nc;
    const int base = groups / nc, spare = groups % nc, u = rows / WOB_UNIT;
    auto cut = [&](int i) { return (2 * u * i + nc) / (2 * nc) * WOB_UNIT; };   // round(u * i / nc)
    for (int i = 0, g = 0; i < nc; i++) {
        s.g0[i] = g;
        s.ng[i] = base + (i >= nc - spare ? 1 : 0);
        g += s.ng[i];
        s.n0[i] = cut(i);
        s.nn[i] = cut(i + 1) - cut(i);
    }
    return s;
}

// [dsv4-nc2] The largest share any card can get for nc cards, from attn_shares' own formulas (one source of
// truth). The LL12 / GEMV row strides and the exchange buffers must fit the widest share of the card count that
// runs, not one card count's share hardcoded as if universal: NC=2's shares are wider than NC=3's (wo_b 2560 rows
// > 1728, wo_a 4 groups > 3), so sizing by the 3-card owner's share overflows them. NC=3 reproduces the historical
// constants exactly (its widest share IS 1728 rows / 3 groups); NC=4 shrinks (1280 / 2, the extra slot capacity is
// never read); NC=2 is the fix (2560 / 4). rows and groups are the model's (D rows, OG groups); the engine passes
// them from engine.h.
constexpr int att_max_rows(int nc, int rows) {   // max_i nn[i]: cut(i) = round(u * i / nc) * WOB_UNIT
    const int u = rows / WOB_UNIT;
    int m = 0;
    for (int i = 0; i < nc; i++) {
        const int c0 = (2 * u * i + nc) / (2 * nc) * WOB_UNIT, c1 = (2 * u * (i + 1) + nc) / (2 * nc) * WOB_UNIT;
        m = std::max(m, c1 - c0);
    }
    return m;
}
constexpr int att_max_groups(int nc, int groups) {   // max_i ng[i], mirroring attn_shares' split
    const int base = groups / nc, spare = groups % nc;
    int m = 0;
    for (int i = 0; i < nc; i++) m = std::max(m, base + (i >= nc - spare ? 1 : 0));
    return m;
}
// [dsv4-nc2] compile-time proof of the non-regression: NC=3 keeps the historical share maxima bit for bit
static_assert(att_max_rows(3, 5120) == 1728 && att_max_groups(3, 8) == 3, "NC=3 share maxima must not change");
static_assert(att_max_rows(2, 5120) == 2560 && att_max_groups(2, 8) == 4, "NC=2 share maxima (the fix)");
static_assert(att_max_rows(4, 5120) == 1280 && att_max_groups(4, 8) == 2, "NC=4 share maxima (shrinks, safe)");
static_assert(att_max_rows(1, 5120) == 5120 && att_max_groups(1, 8) == 8, "NC=1 share maxima (single GPU)");
static_assert(att_max_rows(12, 5120) == 448 && att_max_groups(12, 8) == 1, "NC=12 share maxima (12 GPUs)");
// cards in share order: the owner, then the others ascending
inline void share_order(int nc, int owner, int* order) {
    int q = 0;
    order[q++] = owner;
    for (int k = 0; k < nc; k++)
        if (k != owner) order[q++] = k;
}
// first vocabulary row of card k's head slice (multiples of 8 = the GEMV's rows per block); k = nc: the end
inline int head_row(int nc, int k, int vocab) { return k == nc ? vocab : (int)((size_t)vocab * k / nc / 8 * 8); }

// Bytes the per-layer estimate (a layer's full wq_b / wo_a / wo_b on its owner) is off for a card that owns L of nl
// layers once these matrices are shared, + staging and rings
inline double share_correction(int nc, int L, int nl) {
    if (nc <= 1) return 0.0;
    const double full = 117.4e6;
    double own = 32.7e6, other = 42.3e6;   // 3 cards: the measured shares
    if (nc != 3) {
        const AttnShares s = attn_shares(nc, 8, 5120);
        own = 75.5e6 * s.ng[0] / 8 + 41.9e6 * s.nn[0] / 5120;   // wq_b + wo_a by heads, wo_b by rows
        other = (full - own) / (nc - 1);
    }
    return 124e6 + other * (nl - L) - (full - own) * L;
}

// The layer cut that maximizes the smallest value over the cards: cut[0] = 0 < cut[1] < .. < cut[nc] = nl, card k runs
// [cut[k], cut[k + 1]). value(k, a, b) = how well card k fares with layers [a, b). Ties: the lexicographically first
// cut. last_max: the last card starts at this layer or before. Returns the smallest value (-1e30 and an even start
// 0, 1, 2, .. when no cut beats that). Exact O(nc * nl^2) minimax DP (scales cleanly up to MAXCARDS = 12).
template <class F>
double layer_cut(int nc, int nl, int last_max, F value, std::vector<int>& cut) {
    cut.resize(std::max(nc, 0) + 1);
    for (int k = 0; k < nc; k++) cut[k] = k;
    cut[std::max(nc, 0)] = nl;
    if (nc < 1 || nc > nl) return -1e30;
    if (nc == 1) {
        if (0 > last_max) return -1e30;
        const double v = value(0, 0, nl);
        return v > -1e30 ? v : -1e30;
    }
    const int stride = nl + 1;
    std::vector<double> dp((size_t)nc * stride, -1e300);
    for (int a = nc - 1; a <= std::min(nl - 1, last_max); a++)
        dp[(size_t)(nc - 1) * stride + a] = value(nc - 1, a, nl);
    for (int k = nc - 2; k >= 0; k--) {
        const int a_min = (k == 0) ? 0 : k;
        const int a_max = (k == 0) ? 0 : (nl - (nc - k));
        const int b_lim = nl - (nc - 1 - k);
        for (int a = a_min; a <= a_max; a++) {
            double best_a = -1e300;
            for (int b = a + 1; b <= b_lim; b++) {
                const double nxt = dp[(size_t)(k + 1) * stride + b];
                if (!(nxt > best_a)) continue;
                const double cand = std::min(value(k, a, b), nxt);
                if (cand > best_a) best_a = cand;
            }
            dp[(size_t)k * stride + a] = best_a;
        }
    }
    const double best = dp[0];
    if (!(best > -1e30)) return -1e30;
    // Reconstruct the lexicographically smallest cut achieving `best`
    cut[0] = 0;
    for (int k = 0; k < nc - 1; k++) {
        const int a = cut[k];
        const int b_lim = nl - (nc - 1 - k);
        for (int b = a + 1; b <= b_lim; b++) {
            const double nxt = dp[(size_t)(k + 1) * stride + b];
            if (nxt >= best && value(k, a, b) >= best) {
                cut[k + 1] = b;
                break;
            }
        }
    }
    cut[nc] = nl;
    return best;
}

// DSV4_NC: unset / empty / "auto" = auto-detect clamp(visible, 1, MAXCARDS) so any 1..12 GPU rig works out of the
// box across dsv4_run, libqdsv4, and server; explicit "1".."12" pins strictly. Returns card count, or 0 + err.
inline int card_count(const char* v, int visible, std::string& err) {
    if (!v || !*v || std::string(v) == "auto") {
        if (visible < 1) {
            err = "DeepSeek-V4.1-Flash needs at least 1 visible GPU, found " + std::to_string(visible) +
                  " (CUDA_VISIBLE_DEVICES)";
            return 0;
        }
        return std::min(visible, MAXCARDS);
    }
    char* end = nullptr;
    const long n = strtol(v, &end, 10);
    if (end == v || *end || n < 1 || n > MAXCARDS) {
        err = std::string("DSV4_NC=") + v +
              ": DeepSeek runs on 1.." + std::to_string(MAXCARDS) +
              " cards (or unset / auto to use all visible GPUs up to " + std::to_string(MAXCARDS) + ")";
        return 0;
    }
    if (visible < n) {
        err = std::string("DSV4_NC=") + v + " needs " + std::to_string(n) + " visible GPUs, found " + std::to_string(visible) +
              " (CUDA_VISIBLE_DEVICES); unset DSV4_NC to auto-detect";
        return 0;
    }
    return (int)n;
}

}  // namespace dsv4
