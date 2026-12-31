// Standalone QEngine Level 1 Hardware Profiler CLI (`qe_hwprobe`)
// Usage:
//   qe_hwprobe [--recalibrate] [--cpu-only] [--show] [--cache-dir DIR] [--storage-dir DIR] [--devices 0,1,2,3]
#include "hw_probe_cuda.cuh"
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    qe_pt::HwProfileOptions opt;
    bool show_json = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--recalibrate" || a == "--recalibrate-hw") opt.force_recalibrate = true;
        else if (a == "--no-cache") opt.disable_cache = true;
        else if (a == "--cpu-only") opt.cpu_only = true;
        else if (a == "--show" || a == "--json") show_json = true;
        else if (a == "--quiet") opt.quiet = true;
        else if (a == "--cache-dir") opt.cache_dir = nx();
        else if (a == "--storage-dir") opt.storage_probe_dir = nx();
        else if (a == "--devices") {
            std::istringstream ss(nx());
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) opt.gpu_ids.push_back(atoi(tok.c_str()));
        } else if (a == "-h" || a == "--help") {
            printf("QEngine Performance Tunner — Level 1 Hardware Profiler (schema %s)\n"
                   "Usage: qe_hwprobe [--recalibrate] [--cpu-only] [--show] [--cache-dir DIR] [--storage-dir DIR] [--devices 0,1,...]\n",
                   qe_pt::HW_PROFILE_SCHEMA);
            return 0;
        }
    }
    qe_pt::HwProfile prof = qe_pt::load_or_probe_hw_profile_cuda(opt);
    if (show_json) {
        std::cout << qe_pt::serialize_hw_profile(prof);
    }
    return prof.valid ? 0 : 1;
}
