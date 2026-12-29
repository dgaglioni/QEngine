#pragma once
// Native lossless safetensors checkpoint loader for DeepSeek-V4.1-Flash-1214 (--ckpt DIR, no --packed required).
// Included INSIDE namespace dsv4 of engine.cu, right after load_gguf_model.h (all headers already included at top of engine.cu).
//
// Features:
// - Reads config.json and validates architecture constants against DSV4 engine compile-time dims.
// - Discovers all safetensors shards dynamically via model.safetensors.index.json (or *.safetensors scan)
//   instead of hardcoding 48 shard names.
// - Synthesizes per-model derived cache dir (<cache_dir>/<fnv64>): codebooks.json, pack.json (all XF_FP4,
//   engram source = "checkpoint"), and engram_hash.bin (auto-invoking tools/dsv4/make_engram_hash.py if absent,
//   never mutating the read-only checkpoint directory!).
// - Parallel non-expert warmup (16 threads pread) to eliminate single-threaded 4 KB mmap faults on dense/embed/head/DSpark.
// - Parallel zero-page-cache FP4 cold-expert loader (16 threads pread + POSIX_FADV_DONTNEED + SYS_mbind NUMA interleave).
// - Parallel double-buffered VRAM slot loader for resident MXFP4 experts.
// - Checks RLIMIT_MEMLOCK and logs actionable warning if tight.

static bool ckpt_file_exists(const std::string& p, size_t exact_size = (size_t)-1) {
    struct stat sb;
    return stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode) &&
           (exact_size == (size_t)-1 || (size_t)sb.st_size == exact_size);
}

static std::vector<std::string> ckpt_discover_shards(const std::string& dir) {
    std::vector<std::string> shards;
    const std::string idx_path = dir + "/model.safetensors.index.json";
    if (ckpt_file_exists(idx_path)) {
        Json j = Json::parse(rd_file(idx_path));
        if (j.has("weight_map") && j["weight_map"].type == Json::Obj) {
            std::set<std::string> uniq;
            for (const auto& kv : j["weight_map"].obj) {
                if (kv.second.type == Json::Str && !kv.second.str.empty()) uniq.insert(kv.second.str);
            }
            for (const auto& s : uniq) shards.push_back(dir + "/" + s);
        }
    }
    if (shards.empty()) {
        DIR* dp = opendir(dir.c_str());
        DCHECK(dp != nullptr, "cannot open checkpoint dir %s: %s", dir.c_str(), strerror(errno));
        while (struct dirent* de = readdir(dp)) {
            std::string nm(de->d_name);
            if (nm.size() > 12 && nm.substr(nm.size() - 12) == ".safetensors")
                shards.push_back(dir + "/" + nm);
        }
        closedir(dp);
        std::sort(shards.begin(), shards.end());
    }
    DCHECK(!shards.empty(), "--ckpt %s: no .safetensors files found", dir.c_str());
    return shards;
}

static std::string ckpt_find_hash_tool() {
    const char* env_p = getenv("DSV4_ENGRAM_HASH_TOOL");
    if (env_p && *env_p && ckpt_file_exists(env_p)) return env_p;
    // Try relative to cwd and common repo layouts
    const char* cands[] = {
        "tools/dsv4/make_engram_hash.py",
        "../tools/dsv4/make_engram_hash.py",
        "../../tools/dsv4/make_engram_hash.py",
        "../../../tools/dsv4/make_engram_hash.py",
        "/app/tools/dsv4/make_engram_hash.py",
    };
    for (const char* p : cands)
        if (ckpt_file_exists(p)) return p;
    // Try relative to /proc/self/exe (e.g., <repo>/build_dsv4/dsv4_run -> <repo>/tools/dsv4/make_engram_hash.py)
    char exe[4096] = {};
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        std::string s(exe, (size_t)n);
        for (int up = 0; up < 3; up++) {
            size_t sl = s.rfind('/');
            if (sl == std::string::npos) break;
            s.resize(sl);
            std::string p = s + "/tools/dsv4/make_engram_hash.py";
            if (ckpt_file_exists(p)) return p;
        }
    }
    return "";
}

static void ckpt_ensure_engram_hash(const std::string& ckpt_dir, const std::string& cache_dir) {
    const size_t want_bytes = (size_t)V * 4 + 8 + (48 + 8 + 48) * 8;  // 517,960 B
    const std::string dst = cache_dir + "/engram_hash.bin";
    if (ckpt_file_exists(dst, want_bytes)) return;
    // Check if checkpoint dir or parent cache dir already has a valid copy
    for (const std::string& src : {ckpt_dir + "/engram_hash.bin"}) {
        if (ckpt_file_exists(src, want_bytes)) {
            std::string b = rd_file(src);
            gm_write(dst, b.data(), b.size());
            return;
        }
    }
    const std::string tool = ckpt_find_hash_tool();
    DCHECK(!tool.empty(),
           "missing %s (517960 B) and cannot find tools/dsv4/make_engram_hash.py; run:\n"
           "  python3 tools/dsv4/make_engram_hash.py --ckpt %s --out %s",
           dst.c_str(), ckpt_dir.c_str(), dst.c_str());
    logf_("first start: generating %s via %s ...\n", dst.c_str(), tool.c_str());
    const std::string tmp = dst + ".tmp." + std::to_string((long)getpid());
    const char* py = getenv("DSV4_PYTHON") && *getenv("DSV4_PYTHON") ? getenv("DSV4_PYTHON") : "python3";
    pid_t pid = fork();
    DCHECK(pid >= 0, "fork failed generating engram_hash.bin");
    if (pid == 0) {
        execlp(py, py, tool.c_str(), "--ckpt", ckpt_dir.c_str(), "--out", tmp.c_str(), (char*)nullptr);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || !ckpt_file_exists(tmp, want_bytes)) {
        unlink(tmp.c_str());
        DCHECK(false,
               "failed to generate engram_hash.bin (exit %d); ensure python3 + tokenizers + numpy are installed "
               "or pre-generate it with:\n  python3 %s --ckpt %s --out %s",
               WIFEXITED(status) ? WEXITSTATUS(status) : -1, tool.c_str(), ckpt_dir.c_str(), dst.c_str());
    }
    DCHECK(rename(tmp.c_str(), dst.c_str()) == 0, "rename %s -> %s: %s", tmp.c_str(), dst.c_str(), strerror(errno));
}

// Parallel pread warmup of non-expert, non-Engram tensors (~7-15 GB: dense trunk, embed, head, DSpark)
// so load_layers / load_dspark don't stall on single-threaded 4 KB mmap page faults.
static void ckpt_warm(Engine* E) {
    if (getenv("DSV4_NOWARM") && atoi(getenv("DSV4_NOWARM")) != 0) return;
    const auto t0 = clk::now();
    struct Pc { std::string path; off_t o; size_t n; };
    std::map<std::string, std::vector<std::pair<size_t, size_t>>> by_file;
    size_t tot = 0;
    for (const auto& kv : E->stf.all()) {
        const std::string& name = kv.first;
        const TensorInfo& t = kv.second;
        if (name.find(".ffn.experts.") != std::string::npos) continue;
        if (name.find(".engram.embed.") != std::string::npos) continue;
        if (name.rfind("vision.", 0) == 0 || name.rfind("aligner.", 0) == 0) continue;
        size_t foff = 0;
        std::string path = E->stf.file_of(t.data, &foff);
        if (path.empty()) continue;
        by_file[path].push_back({foff, foff + t.nbytes});
        tot += t.nbytes;
    }
    std::vector<Pc> pcs;
    const size_t P = 32u << 20;
    for (auto& kv : by_file) {
        auto& v = kv.second;
        std::sort(v.begin(), v.end());
        size_t cur_a = 0, cur_b = 0;
        for (const auto& r : v) {
            if (cur_b == 0) { cur_a = r.first & ~(size_t)4095; cur_b = r.second; }
            else if (r.first <= cur_b + (4u << 20)) cur_b = std::max(cur_b, r.second);
            else {
                for (size_t o = cur_a; o < cur_b; o += P)
                    pcs.push_back({kv.first, (off_t)o, std::min(P, cur_b - o)});
                cur_a = r.first & ~(size_t)4095;
                cur_b = r.second;
            }
        }
        if (cur_b > cur_a) {
            for (size_t o = cur_a; o < cur_b; o += P)
                pcs.push_back({kv.first, (off_t)o, std::min(P, cur_b - o)});
        }
    }
    if (pcs.empty()) return;
    std::atomic<size_t> next{0};
    const int nt = std::min<int>(16, (int)pcs.size());
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) {
        th.emplace_back([&] {
            std::map<std::string, int> fds;
            std::vector<uint8_t> buf(P);
            for (size_t i2; (i2 = next.fetch_add(1)) < pcs.size();) {
                auto it = fds.find(pcs[i2].path);
                if (it == fds.end()) {
                    int fd = open(pcs[i2].path.c_str(), O_RDONLY);
                    if (fd < 0) continue;
                    it = fds.emplace(pcs[i2].path, fd).first;
                }
                size_t got = 0;
                while (got < pcs[i2].n) {
                    ssize_t r = pread(it->second, buf.data(), pcs[i2].n - got, pcs[i2].o + (off_t)got);
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) break;
                    got += (size_t)r;
                }
            }
            for (auto& kv : fds) close(kv.second);
        });
    }
    for (auto& t : th) t.join();
    logf_("native ckpt non-expert tensors read ahead: %.2f GB in %.1f s (%d threads)\n",
          tot / 1e9, ms_since(t0) / 1e3, nt);
}

// Parallel zero-page-cache pread of a list of native MXFP4 experts for layer l:
// todo = [(expert_id, dst_ptr)] where dst_ptr holds expert_bytes(XF_FP4) = 18,800,640 B in expert_views layout.
// Issues POSIX_FADV_DONTNEED per tensor so loading 200+ GiB never balloons page cache or triggers swap!
static void ckpt_read_fp4_experts(Engine* E, int l, const std::vector<std::pair<int, uint8_t*>>& todo) {
    if (todo.empty()) return;
    const size_t XB = expert_bytes(XF_FP4);
    std::atomic<size_t> next{0};
    const int nt = std::min<int>(16, std::max<int>(1, (int)todo.size()));
    std::vector<std::thread> th;
    for (int ti = 0; ti < nt; ti++) {
        th.emplace_back([&] {
            std::map<std::string, int> fds;
            for (size_t idx; (idx = next.fetch_add(1)) < todo.size();) {
                const int e = todo[idx].first;
                uint8_t* dst = todo[idx].second;
                const std::string px = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".";
                size_t off = 0;
                for (const char* wn : {"w1", "w3", "w2"}) {
                    for (const char* kn : {".weight", ".scale"}) {
                        const TensorInfo& t = E->stf.get(px + wn + kn);
                        size_t foff = 0;
                        const std::string path = E->stf.file_of(t.data, &foff);
                        DCHECK(!path.empty(), "ckpt_read_fp4: no file for %s%s%s", px.c_str(), wn, kn);
                        auto it = fds.find(path);
                        if (it == fds.end()) {
                            int fd = open(path.c_str(), O_RDONLY);
                            DCHECK(fd >= 0, "open %s: %s", path.c_str(), strerror(errno));
                            it = fds.emplace(path, fd).first;
                        }
                        size_t got = 0;
                        while (got < t.nbytes) {
                            ssize_t r = pread(it->second, dst + off + got, t.nbytes - got, (off_t)(foff + got));
                            if (r < 0 && errno == EINTR) continue;
                            DCHECK(r > 0, "pread %s off %zu: %s", path.c_str(), foff + got, strerror(errno));
                            got += (size_t)r;
                        }
                        posix_fadvise(it->second, (off_t)foff, (off_t)t.nbytes, POSIX_FADV_DONTNEED);
                        off += t.nbytes;
                    }
                }
                DCHECK(off == XB, "ckpt_read_fp4: layer %d expert %d bytes %zu != %zu", l, e, off, XB);
            }
            for (auto& kv : fds) close(kv.second);
        });
    }
    for (auto& t : th) t.join();
}

// Parallel pread for mixed (layer, expert) lists (used by VRAM slot seeding in load_slots.cuh).
static void ckpt_read_fp4_mixed(Engine* E, const std::vector<std::tuple<int, int, uint8_t*>>& todo) {
    if (todo.empty()) return;
    const size_t XB = expert_bytes(XF_FP4);
    std::atomic<size_t> next{0};
    const int nt = std::min<int>(16, std::max<int>(1, (int)todo.size()));
    std::vector<std::thread> th;
    for (int ti = 0; ti < nt; ti++) {
        th.emplace_back([&] {
            std::map<std::string, int> fds;
            for (size_t idx; (idx = next.fetch_add(1)) < todo.size();) {
                const int l = std::get<0>(todo[idx]);
                const int e = std::get<1>(todo[idx]);
                uint8_t* dst = std::get<2>(todo[idx]);
                const std::string px = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".";
                size_t off = 0;
                for (const char* wn : {"w1", "w3", "w2"}) {
                    for (const char* kn : {".weight", ".scale"}) {
                        const TensorInfo& t = E->stf.get(px + wn + kn);
                        size_t foff = 0;
                        const std::string path = E->stf.file_of(t.data, &foff);
                        DCHECK(!path.empty(), "ckpt_read_fp4_mixed: no file for %s%s%s", px.c_str(), wn, kn);
                        auto it = fds.find(path);
                        if (it == fds.end()) {
                            int fd = open(path.c_str(), O_RDONLY);
                            DCHECK(fd >= 0, "open %s: %s", path.c_str(), strerror(errno));
                            it = fds.emplace(path, fd).first;
                        }
                        size_t got = 0;
                        while (got < t.nbytes) {
                            ssize_t r = pread(it->second, dst + off + got, t.nbytes - got, (off_t)(foff + got));
                            if (r < 0 && errno == EINTR) continue;
                            DCHECK(r > 0, "pread %s off %zu: %s", path.c_str(), foff + got, strerror(errno));
                            got += (size_t)r;
                        }
                        posix_fadvise(it->second, (off_t)foff, (off_t)t.nbytes, POSIX_FADV_DONTNEED);
                        off += t.nbytes;
                    }
                }
                DCHECK(off == XB, "ckpt_read_fp4_mixed: layer %d expert %d bytes %zu != %zu", l, e, off, XB);
            }
            for (auto& kv : fds) close(kv.second);
        });
    }
    for (auto& t : th) t.join();
}

// Entry point for native --ckpt mode (called from load.cuh when o.gguf_model.empty()).
// Opens all discovered shards into E->stf, validates config.json, synthesizes cache dir
// (pack.json, codebooks.json, engram_hash.bin) if o.packed is empty, and warms non-expert tensors.
static void ckpt_prepare(Engine* E) {
    Options& o = E->o;
    check_memlock_rlimit(220.0);
    // 1. Validate config.json if present
    const std::string cfg_path = o.ckpt + "/config.json";
    if (ckpt_file_exists(cfg_path)) {
        Json cfg = Json::parse(rd_file(cfg_path));
        if (cfg.has("model_type")) {
            const std::string& mt = cfg["model_type"].str;
            DCHECK(mt == "deepseek_v41" || mt == "deepseek_v4" || mt == "deepseek_v4_flash",
                   "--ckpt: unexpected model_type '%s' (deepseek_v41 expected)", mt.c_str());
        }
        auto chk = [&](const char* k, long long want) {
            if (cfg.has(k)) DCHECK(cfg[k].i() == want, "--ckpt: config.%s=%lld != %lld", k, cfg[k].i(), want);
        };
        chk("hidden_size", D);
        chk("num_hidden_layers", NL);
        chk("vocab_size", V);
        chk("num_routed_experts", NE);
        chk("num_experts_per_tok", TOPK);
        chk("moe_intermediate_size", INTER);
    }
    // 2. Discover & open all safetensors shards
    std::vector<std::string> shards = ckpt_discover_shards(o.ckpt);
    for (const auto& sp : shards) E->stf.open(sp);
    // 3. If user gave explicit --packed (legacy pack dir), keep it; otherwise synthesize native FP4 pack metadata
    if (!o.packed.empty() && ckpt_file_exists(o.packed + "/pack.json")) {
        logf_("native ckpt: %s (%zu shards) + explicit pack %s\n", o.ckpt.c_str(), shards.size(), o.packed.c_str());
        return;
    }
    E->ckpt_native = true;
    // Compute deterministic cache key from shard filenames + sizes
    uint64_t h = 1469598103934665603ull;
    for (const auto& sp : shards) {
        struct stat sb;
        size_t sz = (stat(sp.c_str(), &sb) == 0) ? (size_t)sb.st_size : 0;
        const size_t sl = sp.rfind('/');
        const std::string bn = sl == std::string::npos ? sp : sp.substr(sl + 1);
        h = gm_fnv(h, bn.data(), bn.size());
        h = gm_fnv(h, &sz, sizeof(sz));
    }
    if (o.cache_dir.empty()) {
        const char* x = getenv("XDG_CACHE_HOME");
        const char* hm = getenv("HOME");
        o.cache_dir = std::string(x && *x ? x : (std::string(hm ? hm : "/tmp") + "/.cache")) + "/qengine/dsv4";
    }
    char hx[24];
    snprintf(hx, sizeof(hx), "ckpt_%016llx", (unsigned long long)h);
    const std::string cache = o.cache_dir + "/" + hx;
    DCHECK(gm_mkdirs(cache), "cache dir %s: %s", cache.c_str(), strerror(errno));
    E->ckpt_cache = cache;
    // Write codebooks.json (used only if user enables cb3 drafter; lossless FP4 path ignores codebooks)
    gm_write(cache + "/codebooks.json", GM_CODEBOOKS, strlen(GM_CODEBOOKS));
    // Ensure engram_hash.bin (exact 517,960 B)
    ckpt_ensure_engram_hash(o.ckpt, cache);
    // Read expert usage ranks from --profile if provided (supports --profile learned + DSV4_SAVE_PROFILE)
    std::vector<std::vector<double>> cnt;
    std::string prof_src;
    const bool learned = o.profile == "learned";
    const std::string learned_file = cache + "/expert_profile.txt";
    if (!learned && !o.profile.empty()) {
        if (gm_read_profile(o.profile, cnt)) prof_src = o.profile;
        else if (ckpt_file_exists(o.profile)) {
            Json pj = Json::parse(rd_file(o.profile));
            if (pj.has("rank")) {
                cnt.assign(NL, std::vector<double>(NE, 0.0));
                for (int l = 0; l < NL; l++)
                    for (int e = 0; e < NE; e++) cnt[l][e] = (double)(NL * NE - pj["rank"][l][e].i());
                prof_src = o.profile + " (pack ranks)";
            }
        }
    } else if (learned && gm_read_profile(learned_file, cnt)) {
        prof_src = learned_file + " (learned, persisted)";
    }
    const char* save_prof = getenv("DSV4_SAVE_PROFILE");
    if (save_prof && *save_prof) {
        // Fresh zero-initialized routing count accumulator for clean profile calibration
        E->use_cnt.assign(NL, std::vector<double>(NE, 0.0));
    } else if (learned) {
        E->use_cnt = cnt.empty() ? std::vector<std::vector<double>>(NL, std::vector<double>(NE, 0.0)) : cnt;
    }
    // Global cross-layer ranking [0 .. NL*NE-1] across all 40x384 experts.
    // For genuine routing-count profiles (dsv4-profile 1), normalize each layer by its total hit count so the global
    // sort orders by exact conditional hit probability P(e | l) = cnt[l][e] / sum_e cnt[l][e]: mathematically maximizes
    // expected VRAM hit rate sum_l sum_{e in VRAM} P(e | l) AND stays 100% immune to causal-cone / unequal layer counts!
    // (Legacy rank-encoded profiles like expert_profile_maya_s.txt store 15360 - global_rank: unique integers 0..15359.)
    std::vector<std::vector<int>> rank(NL, std::vector<int>(NE));
    if (!cnt.empty()) {
        std::vector<double> lsum(NL, 0.0);
        double mxv = 0.0;
        bool is_rank_perm = true;
        std::vector<uint8_t> seen_r(NL * NE + 1, 0);
        for (int l = 0; l < NL; l++) {
            for (int e = 0; e < NE; e++) {
                const double v = std::max(0.0, cnt[l][e]);
                lsum[l] += v;
                if (v > mxv) mxv = v;
                const long long iv = (long long)llround(v);
                if (is_rank_perm) {
                    if (std::abs(v - (double)iv) > 1e-6 || iv < 0 || iv > NL * NE || seen_r[(size_t)iv])
                        is_rank_perm = false;
                    else seen_r[(size_t)iv] = 1;
                }
            }
            if (lsum[l] <= 0.0) lsum[l] = 1.0;
        }
        std::vector<double> score(NL * NE, 0.0);
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++) {
                const double v = std::max(0.0, cnt[l][e]);
                score[l * NE + e] = is_rank_perm ? v : (v / lsum[l]);
            }
        std::vector<int> gord(NL * NE);
        std::iota(gord.begin(), gord.end(), 0);
        std::stable_sort(gord.begin(), gord.end(), [&](int a, int b) {
            return score[a] > score[b];
        });
        for (int r = 0; r < NL * NE; r++) rank[gord[r] / NE][gord[r] % NE] = r;
    } else {
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++) rank[l][e] = e * NL + l;
    }
    // Synthesize usage.json (per-layer normalized traffic share) for optimal multi-GPU expert split balancing
    if (!cnt.empty()) {
        std::string us = "{\"share\":[";
        char num[32];
        for (int l = 0; l < NL; l++) {
            double sum = 0.0;
            for (int e = 0; e < NE; e++) sum += std::max(0.0, cnt[l][e]);
            if (sum <= 0.0) sum = (double)NE;
            us += l ? ",[" : "[";
            for (int e = 0; e < NE; e++) {
                const double sh = (cnt[l][e] > 0.0 ? cnt[l][e] : 0.0) / sum;
                snprintf(num, sizeof num, "%.6g", sh);
                if (e) us += ",";
                us += num;
            }
            us += "]";
        }
        us += "]}";
        gm_write(cache + "/usage.json", us.data(), us.size());
    }
    // Determine exact Engram row counts directly from checkpoint tensor shapes
    const TensorInfo& eg0 = E->stf.get("layers.1.engram.embed.weight");
    const TensorInfo& eg1 = E->stf.get("layers.14.engram.embed.weight");
    const long long eg_rows0 = eg0.shape[0], eg_rows1 = eg1.shape[0];
    // Synthesize pack.json: all 15,360 routed experts as native XF_FP4 (0), hot=0 (all VRAM slots dynamic + swap=1)
    {
        std::string s = "{\"hot\":0,\"cold\":\"fp4_native\",\"engram\":{\"bits\":8,\"hot_bits\":0,\"rows\":[" +
                        std::to_string(eg_rows0) + "," + std::to_string(eg_rows1) +
                        "],\"source\":\"checkpoint\"},\"rank\":[";
        for (int l = 0; l < NL; l++) {
            s += l ? ",[" : "[";
            for (int e = 0; e < NE; e++) s += (e ? "," : "") + std::to_string(rank[l][e]);
            s += "]";
        }
        s += "],\"fmt\":[";
        for (int l = 0; l < NL; l++) {
            s += l ? ",[" : "[";
            for (int e = 0; e < NE; e++) s += e ? ",0" : "0";
            s += "]";
        }
        s += "]}";
        gm_write(cache + "/pack.json", s.data(), s.size());
    }
    o.packed = cache;
    // Check DSpark native weights presence (mtp.0..2 in checkpoint)
    if (o.dspark && !E->stf.has("mtp.0.main_proj.weight")) {
        logf_("warning: --ckpt %s has no mtp.0.* tensors: DSpark off\n", o.ckpt.c_str());
        o.dspark = 0;
    }
    // Native lossless ckpt uses native MXFP4 drafter by default (no cb3 lossy conversion unless explicitly requested)
    if (!getenv("DSV4_DSPARK_CB3") || atoi(getenv("DSV4_DSPARK_CB3")) == 0) o.dspark_cb3 = 0;
    logf_("native lossless ckpt: %s (%zu shards), Engram rows [%lld, %lld], profile %s, cache %s\n",
          o.ckpt.c_str(), shards.size(), eg_rows0, eg_rows1,
          prof_src.empty() ? "id-order" : prof_src.c_str(), cache.c_str());
    // Warm non-expert tensors in parallel
    ckpt_warm(E);
}
