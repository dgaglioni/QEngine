// Synthetic CPU unit tests for Phase P2-3.1 (dsv4_disk::DiskCache) and P2-3.2 (dsv4::EgWeightRam).
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#include <vector>

#include "../src/models/dsv4/kv_disk.h"
#include "../src/models/dsv4/engram_cache.h"

static int test_reusable(const std::vector<int>& toks, int next, const std::vector<int>& snap, bool snap_ok,
                         const int* ids, int n, int* mode) {
    int k = 0;
    const int m = (int)toks.size();
    while (k < m && k < n && toks[k] == ids[k]) k++;
    if (k != m) k = 0;
    if (k && next >= 0 && k < n && ids[k] != next) k = 0;
    if (k == n) k = 0;
    *mode = k ? 1 : 0;
    const int P = (int)snap.size();
    if (snap_ok && k < P && P < n && std::equal(snap.begin(), snap.end(), ids)) {
        k = P;
        *mode = 2;
    }
    return k;
}

static std::string make_tmpdir(const char* tag) {
    char tpl[128];
    snprintf(tpl, sizeof tpl, "/tmp/dsv4_p2_%s_XXXXXX", tag);
    char* d = mkdtemp(tpl);
    assert(d != nullptr);
    return std::string(d);
}

static void rm_dir_files(const std::string& dir) {
    if (DIR* d = opendir(dir.c_str())) {
        while (dirent* de = readdir(d)) {
            if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
            unlink((dir + "/" + de->d_name).c_str());
        }
        closedir(d);
    }
    rmdir(dir.c_str());
}

int main() {
    // ---- P2-3.1 DiskCache tests ----
    const std::string dir = make_tmpdir("disk");
    const std::string fp = dsv4_disk::checkpoint_fingerprint(dir, 129280, 40, true, 1);
    const std::string fp_other = dsv4_disk::checkpoint_fingerprint(dir, 129280, 40, false, 1);
    assert(fp != fp_other);

    // Plant stale .part and foreign .hy4k file before open
    {
        int f1 = open((dir + "/stale.dsv4k.part").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        assert(f1 >= 0);
        (void)write(f1, "junk", 4);
        close(f1);
        int f2 = open((dir + "/other.hy4k").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        assert(f2 >= 0);
        (void)write(f2, "HY4K0001xxxx", 12);
        close(f2);
    }

    std::vector<int> t1(64), t2(96), snap1(48);
    for (int i = 0; i < 96; i++) {
        if (i < 64) t1[i] = 100 + i;
        t2[i] = 100 + i;
        if (i < 48) snap1[i] = 100 + i;
    }
    auto b1 = std::make_shared<std::vector<uint8_t>>(16384);
    auto b2 = std::make_shared<std::vector<uint8_t>>(24576);
    for (size_t i = 0; i < b1->size(); i++) (*b1)[i] = (uint8_t)((i * 37 + 11) & 0xff);
    for (size_t i = 0; i < b2->size(); i++) (*b2)[i] = (uint8_t)((i * 53 + 29) & 0xff);

    // PASS 1 & 4: open, exclusive lock check, atomic write, flush, restart reopen, exact load
    {
        dsv4_disk::DiskCache dc;
        assert(dc.open_dir(dir, fp, 1.0, 0.01, 32, 262144));
        // Stale .part removed, foreign .hy4k untouched
        struct stat st{};
        assert(stat((dir + "/stale.dsv4k.part").c_str(), &st) != 0);
        assert(stat((dir + "/other.hy4k").c_str(), &st) == 0);

        // Second server on same dir refused by flock
        dsv4_disk::DiskCache dc_dup;
        assert(!dc_dup.open_dir(dir, fp, 1.0, 0.01, 32, 262144));

        assert(dc.enqueue(t1, 164, snap1, 1, 0, b1, true));
        assert(dc.flush(5.0));
        assert(dc.num_archives() == 1);

        // PASS 2: Superseded prefix deletion + shared prefix preserved
        std::vector<int> tpfx(t1.begin(), t1.begin() + 40);
        auto bpfx = std::make_shared<std::vector<uint8_t>>(8192, 0x5a);
        assert(dc.enqueue(tpfx, -1, {}, 0, 1, bpfx, true));
        assert(dc.flush(5.0));
        assert(dc.num_archives() == 2);

        // Enqueue longer continuation t2 (supersedes t1, preserves tpfx because pfx=1)
        assert(dc.enqueue(t2, 196, snap1, 1, 0, b2, true));
        assert(dc.flush(5.0));
        assert(dc.num_archives() == 2);
        dc.stop(false);
    }

    // Reopen across simulated restart with higher max_ctx (1M!)
    std::string entry_path;
    {
        dsv4_disk::DiskCache dc2;
        assert(dc2.open_dir(dir, fp, 1.0, 0.01, 32, 1048576));
        assert(dc2.num_archives() == 2);

        std::vector<int> query = t2;
        query.push_back(196);
        query.push_back(777);
        auto dm = dc2.best_match(query.data(), (int)query.size(), test_reusable);
        assert(dm.first != nullptr && dm.second == 96);
        entry_path = dm.first->path;

        std::vector<uint8_t> loaded;
        assert(dc2.load_entry(dm.first, loaded));
        assert(loaded == *b2);

        // Fingerprint mismatch sees 0 own archives
        dc2.stop(false);
        dsv4_disk::DiskCache dc_other;
        assert(dc_other.open_dir(dir, fp_other, 1.0, 0.01, 32, 1048576));
        assert(dc_other.num_archives() == 0);
        dc_other.stop(false);
    }
    printf("PASS 1-2 & 4: DiskCache atomic write, flock, prefix superseding, restart reload, fingerprint isolation\n");

    // PASS 3: Corrupt 1 byte of data -> refused & removed
    {
        int fd = open(entry_path.c_str(), O_RDWR);
        assert(fd >= 0);
        struct stat st{};
        assert(fstat(fd, &st) == 0 && st.st_size > 32);
        uint8_t byte = 0;
        assert(pread(fd, &byte, 1, st.st_size - 7) == 1);
        byte ^= 0x01;
        assert(pwrite(fd, &byte, 1, st.st_size - 7) == 1);
        close(fd);

        dsv4_disk::DiskCache dc3;
        assert(dc3.open_dir(dir, fp, 1.0, 0.01, 32, 1048576));
        std::vector<int> query = t2;
        query.push_back(196);
        query.push_back(777);
        auto dm = dc3.best_match(query.data(), (int)query.size(), test_reusable);
        assert(dm.first != nullptr && dm.second == 96);
        std::vector<uint8_t> loaded;
        assert(!dc3.load_entry(dm.first, loaded));   // checksum failure
        assert(dc3.num_archives() == 1);             // damaged entry dropped & unlinked
        struct stat st2{};
        assert(stat(entry_path.c_str(), &st2) != 0);
        dc3.stop(false);
    }
    printf("PASS 3: DiskCache 4-lane 64-bit checksum catches 1-bit corruption and unlinks damaged file\n");

    // PASS 5: LRU budget eviction
    {
        const std::string ldir = make_tmpdir("lru");
        dsv4_disk::DiskCache dl;
        // Budget ~0.0001 GiB (~107 KB): fits 2 blobs of 40 KB, evicts oldest on 3rd
        assert(dl.open_dir(ldir, fp, 100000.0 / (double)(1ull << 30), 0.001, 16, 262144));
        auto mk = [](int base) {
            std::vector<int> v(32);
            for (int i = 0; i < 32; i++) v[i] = base + i;
            return v;
        };
        auto bl = std::make_shared<std::vector<uint8_t>>(40000, 0x33);
        assert(dl.enqueue(mk(1000), -1, {}, 0, 0, bl, true));
        assert(dl.flush(5.0));
        usleep(20000);
        assert(dl.enqueue(mk(2000), -1, {}, 0, 0, bl, true));
        assert(dl.flush(5.0));
        usleep(20000);
        assert(dl.enqueue(mk(3000), -1, {}, 0, 0, bl, true));
        assert(dl.flush(5.0));
        assert(dl.num_archives() == 2);
        // Oldest (1000) evicted, newest (3000) kept
        auto q1 = mk(1000); q1.push_back(9);
        auto q3 = mk(3000); q3.push_back(9);
        assert(dl.best_match(q1.data(), (int)q1.size(), test_reusable).first == nullptr);
        assert(dl.best_match(q3.data(), (int)q3.size(), test_reusable).first != nullptr);
        dl.stop(false);
        rm_dir_files(ldir);
    }
    rm_dir_files(dir);
    printf("PASS 5: DiskCache LRU budget eviction preserves newest and drops oldest\n");

    // ---- P2-3.2 EgWeightRam tests ----
    // PASS 6: Headroom guard
    assert(!dsv4::EgWeightRam::check_headroom(183.1, 70.0, 24.0));    // 348 GiB rig: refused cleanly!
    assert(!dsv4::EgWeightRam::check_headroom(183.1, 207.0, 24.0));   // just short of 24 GiB headroom
    assert(dsv4::EgWeightRam::check_headroom(183.1, 207.2, 24.0));    // 512 GiB+ rig: allowed!
    assert(!dsv4::EgWeightRam::check_headroom(183.1, -1.0, 24.0));    // unknown MemAvailable: refused!
    printf("PASS 6: EgWeightRam strict 24 GiB headroom guard verified\n");

    // PASS 7: Parallel pread load + bit-exact read_weight for both 256B FP8 and 210B Q6_K
    const std::string edir = make_tmpdir("egram");
    for (size_t rb : {size_t(256), size_t(210)}) {
        const size_t nrows = 4096;
        const size_t off0 = 4096, off1 = 4096 + nrows * rb + 128;
        const std::string p = edir + "/eg_" + std::to_string(rb) + ".bin";
        std::vector<uint8_t> fdata(off1 + nrows * rb + 64, 0);
        for (size_t r = 0; r < nrows; r++) {
            for (size_t j = 0; j < rb; j++) {
                fdata[off0 + r * rb + j] = (uint8_t)((r * 13 + j * 7 + 1) & 0xff);
                fdata[off1 + r * rb + j] = (uint8_t)((r * 29 + j * 11 + 3) & 0xff);
            }
        }
        int fd = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        assert(fd >= 0);
        assert(dsv4_disk::write_all(fd, fdata.data(), fdata.size()));
        close(fd);

        dsv4::EgWeightRam wr;
        assert(wr.load(0, p, off0, nrows, rb, 4));
        assert(!wr.active);
        assert(wr.load(1, p, off1, nrows, rb, 4));
        assert(wr.active);
        uint8_t got[256];
        for (size_t r : {size_t(0), size_t(1), size_t(123), size_t(2047), size_t(4095)}) {
            assert(wr.read_weight(0, (int64_t)r, got));
            assert(memcmp(got, fdata.data() + off0 + r * rb, rb) == 0);
            assert(wr.read_weight(1, (int64_t)r, got));
            assert(memcmp(got, fdata.data() + off1 + r * rb, rb) == 0);
        }
        assert(!wr.read_weight(0, -1, got));
        assert(!wr.read_weight(1, (int64_t)nrows, got));
        wr.release();
        assert(!wr.active);
    }
    rm_dir_files(edir);
    printf("PASS 7: EgWeightRam parallel pread + bit-exact lookup verified for 256B FP8 and 210B Q6_K\n");

    // PASS 8: YaRN RoPE scaling fingerprint isolation (1M native vs 2M/4M YaRN vs mscale)
    {
        const std::string ydir = "/tmp/fake_dsv4_yarn_fp_dir";
        const std::string fp_def = dsv4_disk::checkpoint_fingerprint(ydir, 129280, 40, true, 1);
        const std::string fp_1m = dsv4_disk::checkpoint_fingerprint(ydir, 129280, 40, true, 1, 16.0, 1.0f);
        const std::string fp_2m = dsv4_disk::checkpoint_fingerprint(ydir, 129280, 40, true, 1, 32.0, 1.0f);
        const std::string fp_4m = dsv4_disk::checkpoint_fingerprint(ydir, 129280, 40, true, 1, 64.0, 1.0f);
        const std::string fp_4m_ms = dsv4_disk::checkpoint_fingerprint(ydir, 129280, 40, true, 1, 64.0, 1.15f);
        assert(fp_def == fp_1m);            // native 1M preserves exact legacy fingerprint
        assert(fp_1m != fp_2m);
        assert(fp_2m != fp_4m);
        assert(fp_4m != fp_4m_ms);
        assert(fp_4m.find(":yf64.000:ym1.0000") != std::string::npos);
    }
    printf("PASS 8: YaRN fingerprint isolation verified (1M native == legacy, 2M/4M/mscale isolated)\n");
    printf("ALL DSV4 P2 DISK CACHE & ENGRAM RAM UNIT TESTS PASSED (8/8)\n");
    return 0;
}
