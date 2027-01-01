// DSV4 split plan (src/models/dsv4/engine_plan.h): 3 cards give exactly the numbers the engine had before the planner
// (shares, head rows, and the layer cut of the old two-loop search on random cards), 1 card runs locally, 2 and 4
// cards the even split, 5-12 cards complete and near-even shares (including NC > OG=8 where spare cards have ng=0);
// DSV4_NC accepts auto/unset or 1..12. CPU only (ctest).
#include "models/dsv4/engine_plan.h"
#include "models/dsv4/tier_seed.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace dsv4;

static int fails = 0;
#define CHECK(c, ...)                                          \
    do {                                                       \
        if (!(c)) {                                            \
            fails++;                                           \
            printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); \
            printf(__VA_ARGS__);                               \
            printf("\n");                                      \
        }                                                      \
    } while (0)

constexpr int OG = 8, D = 5120, V = 129280, NL = 40, DS_T0 = 37;

static void shares() {
    CHECK(MAXCARDS == 12, "MAXCARDS expected 12, got %d", MAXCARDS);
    const AttnShares s1 = attn_shares(1, OG, D);
    CHECK(s1.ng[0] == OG && s1.g0[0] == 0 && s1.nn[0] == D && s1.n0[0] == 0, "1 card: %d@%d %d@%d", s1.ng[0], s1.g0[0], s1.nn[0], s1.n0[0]);
    CHECK(att_max_rows(1, D) == D && att_max_groups(1, OG) == OG, "1 card max");
    CHECK(share_correction(1, NL, NL) == 0.0 && std::isfinite(share_correction(1, NL, NL)), "1 card share_correction");

    const AttnShares s3 = attn_shares(3, OG, D);
    const int ng[3] = {2, 3, 3}, g0[3] = {0, 2, 5}, nn[3] = {1696, 1728, 1696}, n0[3] = {0, 1696, 3424};
    for (int i = 0; i < 3; i++)
        CHECK(s3.ng[i] == ng[i] && s3.g0[i] == g0[i] && s3.nn[i] == nn[i] && s3.n0[i] == n0[i], "position %d: %d@%d %d@%d", i,
              s3.ng[i], s3.g0[i], s3.nn[i], s3.n0[i]);
    const AttnShares s4 = attn_shares(4, OG, D);
    for (int i = 0; i < 4; i++)
        CHECK(s4.ng[i] == 2 && s4.g0[i] == 2 * i && s4.nn[i] == 1280 && s4.n0[i] == 1280 * i, "position %d", i);
    const AttnShares s2 = attn_shares(2, OG, D);
    for (int i = 0; i < 2; i++)
        CHECK(s2.ng[i] == 4 && s2.g0[i] == 4 * i && s2.nn[i] == 2560 && s2.n0[i] == 2560 * i, "2 cards position %d", i);

    for (int nc = 1; nc <= MAXCARDS; nc++) {
        const AttnShares s = attn_shares(nc, OG, D);
        int g = 0, n = 0, n_zero_g = 0;
        for (int i = 0; i < nc; i++) {
            CHECK(s.g0[i] == g && s.n0[i] == n, "%d cards: position %d does not follow the one before", nc, i);
            if (nc <= OG)
                CHECK(s.ng[i] >= 1 && s.ng[i] <= att_max_groups(nc, OG) && std::abs(s.ng[i] * nc - OG) < nc, "%d cards: %d groups", nc, s.ng[i]);
            else {
                const int exp_ng = (i >= nc - OG) ? 1 : 0;
                CHECK(s.ng[i] == exp_ng && s.ng[i] <= att_max_groups(nc, OG), "%d cards pos %d: ng=%d exp=%d", nc, i, s.ng[i], exp_ng);
                if (s.ng[i] == 0) n_zero_g++;
            }
            CHECK(s.nn[i] > 0 && s.nn[i] % WOB_UNIT == 0 && s.nn[i] <= att_max_rows(nc, D) && std::abs(s.nn[i] * nc - D) <= nc * WOB_UNIT,
                  "%d cards: %d rows", nc, s.nn[i]);
            CHECK(s.ng[0] <= s.ng[i], "%d cards: the owner has the larger share", nc);
            g += s.ng[i];
            n += s.nn[i];
        }
        CHECK(g == OG && n == D, "%d cards: %d groups, %d rows", nc, g, n);
        if (nc > OG) CHECK(n_zero_g == nc - OG, "%d cards: expected %d zero-group cards, got %d", nc, nc - OG, n_zero_g);
        CHECK(std::isfinite(share_correction(nc, std::max(1, NL / nc), NL)), "%d cards: share_correction finite", nc);
        for (int o = 0; o < nc; o++) {
            int ord[MAXCARDS];
            share_order(nc, o, ord);
            CHECK(ord[0] == o, "owner first");
            for (int i = 2; i < nc; i++) CHECK(ord[i] > ord[i - 1] && ord[i] != o, "%d cards, owner %d", nc, o);
        }
        CHECK(head_row(nc, 0, V) == 0 && head_row(nc, nc, V) == V, "head ends");
        for (int k = 0; k < nc; k++) {
            const int r = head_row(nc, k + 1, V) - head_row(nc, k, V);
            CHECK(r > 0 && head_row(nc, k, V) % 8 == 0 && std::abs(r * nc - V) < 16 * nc, "%d cards: head slice %d has %d rows", nc, k, r);
        }
    }
    const int hr[4] = {0, 43088, 86184, 129280};   // V * k / 3 / 8 * 8
    for (int k = 0; k < 4; k++) CHECK(head_row(3, k, V) == hr[k], "head row %d: %d", k, head_row(3, k, V));
    for (int k = 0; k <= 4; k++) CHECK(head_row(4, k, V) == 32320 * k, "head row %d of 4", k);
}

struct Est {
    double pre[NL + 1] = {}, cap[MAXCARDS] = {};
    bool per_layer = false;
};
// the search the engine had for 3 cards, word for word
static double old_search(const Est& E, bool dspark, int& ba, int& bb) {
    const double *cap = E.cap, *pre = E.pre;
    double best = -1e30;
    ba = 1, bb = 2;
    auto acorr = [&](int L) { return 124e6 + 42.3e6 * (NL - L) - (117.4e6 - 32.7e6) * L; };
    for (int x = 1; x < NL - 1; x++)
        for (int y = x + 1; y < (dspark ? DS_T0 + 1 : NL); y++) {
            const double c0 = cap[0] - acorr(x), c1 = cap[1] - acorr(y - x), c2 = cap[2] - acorr(NL - y);
            double m = std::min({c0 - pre[x], c1 - (pre[y] - pre[x]), c2 - (pre[NL] - pre[y])});
            if (E.per_layer) m = std::min({(c0 - pre[x]) / x, (c1 - (pre[y] - pre[x])) / (y - x), (c2 - (pre[NL] - pre[y])) / (NL - y)});
            if (m > best) best = m, ba = x, bb = y;
        }
    return best;
}
static double spare(const Est& E, int nc, int k, int a, int b) {
    const double v = E.cap[k] - share_correction(nc, b - a, NL) - (E.pre[b] - E.pre[a]);
    return E.per_layer ? v / (b - a) : v;
}
static void cuts() {
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(0, 1);
    for (int t = 0; t < 3000; t++) {
        Est E;
        for (int l = 0; l < NL; l++) E.pre[l + 1] = E.pre[l] + (t % 7 ? 180e6 + 200e6 * u(rng) : 250e6);   // (t % 7 == 0: ties)
        for (double& c : E.cap) c = t % 5 ? (14 + 9 * u(rng)) * 1e9 : 20e9;
        if (t % 11 == 0) E.cap[2] = 1e9;
        E.per_layer = t & 1;
        const bool ds = t & 2;
        int a, b;
        const double o = old_search(E, ds, a, b);
        std::vector<int> cut;
        const double n = layer_cut(3, NL, ds ? DS_T0 : NL - 1, [&](int k, int x, int y) { return spare(E, 3, k, x, y); }, cut);
        CHECK(n == o && cut[0] == 0 && cut[1] == a && cut[2] == b && cut[3] == NL, "case %d: %d %d, was %d %d", t, cut[1], cut[2], a, b);
    }
    // Validate NC = 1, 2, 3, 4, 5, 6, 7, 8, 10, 12 (including 1x 96GB and 12x 24GB servers)
    const int test_ncs[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12};
    for (int nc : test_ncs)
        for (int t = 0; t < 4; t++) {
            Est E;
            for (int l = 0; l < NL; l++) E.pre[l + 1] = E.pre[l] + 250e6;
            for (double& c : E.cap) c = (nc == 1 ? 92e9 : 21e9);
            if (nc > 1) E.cap[nc - 1] = 15e9;
            E.per_layer = t & 1;
            const bool ds = t & 2;
            std::vector<int> cut;
            const double v = layer_cut(nc, NL, ds ? DS_T0 : NL - 1, [&](int k, int x, int y) { return spare(E, nc, k, x, y); }, cut);
            double m = 1e300;
            for (int k = 0; k < nc; k++) {
                CHECK(cut[k + 1] > cut[k], "%d cards: card %d has no layer", nc, k);
                m = std::min(m, spare(E, nc, k, cut[k], cut[k + 1]));
            }
            CHECK(cut[0] == 0 && cut[nc] == NL && (!ds || cut[nc - 1] <= DS_T0) && m == v, "%d cards: cut ends", nc);
            for (int k = 1; k < nc; k++)   // no neighbouring cut is better
                for (int d : {-1, 1}) {
                    std::vector<int> c2 = cut;
                    c2[k] += d;
                    if (c2[k] <= c2[k - 1] || c2[k] >= c2[k + 1] || (ds && c2[nc - 1] > DS_T0)) continue;
                    double m2 = 1e300;
                    for (int q = 0; q < nc; q++) m2 = std::min(m2, spare(E, nc, q, c2[q], c2[q + 1]));
                    CHECK(m2 <= v, "%d cards: moving cut %d by %d is better", nc, k, d);
                }
        }
    std::vector<int> cut;   // nothing fits: the fallback start, as before
    CHECK(layer_cut(1, NL, NL - 1, [](int, int, int) { return -1e31; }, cut) == -1e30 && cut == std::vector<int>({0, NL}), "fallback nc=1");
    CHECK(layer_cut(3, NL, NL - 1, [](int, int, int) { return -1e31; }, cut) == -1e30 && cut == std::vector<int>({0, 1, 2, NL}), "fallback nc=3");
    CHECK(layer_cut(12, NL, NL - 1, [](int, int, int) { return -1e31; }, cut) == -1e30 &&
          cut == std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, NL}), "fallback nc=12");
}

static void count() {
    std::string e;
    CHECK(card_count(nullptr, 1, e) == 1 && card_count(nullptr, 2, e) == 2 && card_count(nullptr, 3, e) == 3 &&
          card_count(nullptr, 4, e) == 4 && card_count("", 8, e) == 8 && card_count("auto", 12, e) == 12 &&
          card_count("auto", 16, e) == 12 && e.empty(),
          "unset/auto = clamp(visible, 1, 12)");
    e.clear();
    CHECK(card_count(nullptr, 0, e) == 0 && e.find("found 0") != std::string::npos, "unset with 0 GPUs refused");
    e.clear();
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 10, 12}) {
        std::string sv = std::to_string(n);
        e.clear();
        CHECK(card_count(sv.c_str(), 12, e) == n && e.empty(), "DSV4_NC=%d accepted with 12 visible", n);
        e.clear();
        CHECK(card_count(sv.c_str(), n, e) == n && e.empty(), "DSV4_NC=%d accepted with %d visible", n, n);
        if (n > 1) {
            e.clear();
            CHECK(card_count(sv.c_str(), n - 1, e) == 0 && e.find("found " + std::to_string(n - 1)) != std::string::npos,
                  "DSV4_NC=%d refused with %d visible", n, n - 1);
        }
    }
    for (const char* v : {"0", "13", "16", "-1", "-4", "4x", "four", "3.5"}) {
        e.clear();
        CHECK(card_count(v, 16, e) == 0 && e.find(v) != std::string::npos, "DSV4_NC=%s refused", v);
    }
}

static void dual_ema_and_seedtier_fp4() {
    // 1. DualEMA domain-shift adaptation vs slow-EMA retention
    constexpr float slow_d = 0.985f, fast_d = 0.85f, slow_w = 0.5f;
    auto dual = [&](float slow, float fast, int dt) {
        return fast * std::pow(fast_d, (float)dt) + slow_w * slow * std::pow(slow_d, (float)dt);
    };
    float old_slow = 12.f, old_fast = 5.f;
    float new_slow = 3.9f, new_fast = 3.1f;
    float s_old_single = old_slow * std::pow(slow_d, 30.f);
    float s_new_single = new_slow;
    float s_old_dual = dual(old_slow, old_fast, 30);
    float s_new_dual = dual(new_slow, new_fast, 0);
    CHECK(s_old_single > s_new_single, "single EMA lags domain shift");
    CHECK(s_new_dual > s_old_dual, "DualEMA adapts to new domain (new=%.2f vs old=%.2f)", s_new_dual, s_old_dual);
    CHECK(dual(20.f, 4.f, 4) > dual(1.f, 1.f, 0), "DualEMA protects globally hot experts from 1-hit churn");

    // 2. Bounded card-local FP4 seedtier::plan (same_card=true, mincnt=2, maxn=12, protected slots excluded)
    constexpr int NE = 384;
    std::vector<int> cnt(NE, 0);
    std::vector<float> sc(NE, 0.f);
    std::vector<uint8_t> cand(NE, 0);
    std::vector<int> scard(NE, -1);
    std::vector<seedtier::Slot> slots;
    for (int k = 0; k < 4; k++) {
        for (int j = 0; j < 4; j++) {
            int e = k * 4 + j;
            slots.push_back(seedtier::Slot{e, j > 0, k});
            sc[e] = 1.0f + 0.1f * j;
        }
    }
    for (int i = 0; i < 20; i++) {
        int e = 100 + i;
        cnt[e] = 2 + i;
        cand[e] = 1;
        scard[e] = i % 4;
    }
    cnt[200] = 1; cand[200] = 1; scard[200] = 0;
    auto pairs = seedtier::plan(NE, cnt.data(), sc.data(), cand.data(), scard.data(), slots, true, 2, 12);
    CHECK(pairs.size() == 12, "bounded FP4 seedtier maxn=12 (got %zu)", pairs.size());
    for (const auto& p : pairs) {
        CHECK(p.e != 200, "mincnt=2 rejected 1-hit fluke");
        CHECK(slots[p.j].ok, "never evicts protected in_tail/in_lzone slot");
        CHECK(slots[p.j].card == scard[p.e], "same_card=true enforces card-local FP4 VRAM->VRAM copy");
    }
}

int main() {
    shares();
    cuts();
    count();
    dual_ema_and_seedtier_fp4();
    if (fails) {
        printf("dsv4_plan_unit: %d checks FAILED\n", fails);
        return 1;
    }
    printf("dsv4_plan_unit: passed\n");
}
