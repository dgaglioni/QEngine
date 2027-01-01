# Tencent Hy4.1-Flash & Hy4-Flash

Back to the [README](../../README.md). Settings for every model: [common settings](../advanced.md#common-settings).

**Tencent Hy4.1-Flash** (and **Hy4-Flash** — both auto-detected by the same binary): `220B` total / `11.3B` active text + `0.43B` SigLIP2-So400m vision, `1M` native context (engine ready for **`2M–4M`** via `--max-ctx` + lazy VMM `x_ik` / host-RAM DSA KV), 4-layer Engram conditional memory, and built-in **DFly2.1** (7-layer) / **DFly2** (5-layer) speculative drafter, served by QEngine's standalone N-GPU tensor-parallel CUDA engine (`src/models/hy4/`, `build_hy4/libqhy4.so`) across **1–12 NVIDIA GPUs** (P2P or no-P2P).

## Supported Checkpoints (Auto-Detected by the Same Binary)

Every tensor's quantization format (BF16 vs W8A16, BF16 vs INT8 Engram, DFly2 5-layer vs DFly2.1 7-layer) is auto-detected at load time with zero extra flags:

| Checkpoint | Non-Routed Trunk + Drafter | Engram Format | Disk Footprint | Best Suited For |
|---|---|---|---:|---|
| [**`dgaglioni/Hy4.1-Flash-W8A16`**](https://huggingface.co/dgaglioni/Hy4.1-Flash-W8A16) | **Full W8A16 group-128** + DFly2.1 (7 drafts) + bundled `expert_prior.bin` | **Original `BF16`** (`118.02 GiB`) | `~269 GiB` | Default Hy4.1 checkpoint: zero Engram quantization loss; runs on NVMe (`--engram-ram 0`) or RAM (`--engram-ram 1` on `≥384 GB` hosts) |
| [**`dgaglioni/Hy4.1-Flash-W8A16-EngramINT8`**](https://huggingface.co/dgaglioni/Hy4.1-Flash-W8A16-EngramINT8) | **Full W8A16 group-128** + DFly2.1 (7 drafts) + bundled `expert_prior.bin` | **Per-row `INT8` + `BF16` scales** (`60.24 GiB`) | `~211 GiB` | Hosts with **`256 GB` RAM** wanting `--engram-ram 1`, or smaller NVMe drives (`-58 GiB` RAM & disk vs BF16 Engram) |
| [**`dgaglioni/Hy4-Flash-FullW8A16-EngramINT8`**](https://huggingface.co/dgaglioni/Hy4-Flash-FullW8A16-EngramINT8) | Full W8A16 + DFly2 (5 drafts) + `expert_prior.bin` | `INT8` (`60.24 GiB`) | `211.04 GiB` | Hy4.0 legacy checkpoint (also supported automatically) |
| [**`dgaglioni/Hy4-Flash-W8A16-EngramINT8`**](https://huggingface.co/dgaglioni/Hy4-Flash-W8A16-EngramINT8) | Unquantized `BF16` trunk + DFly2 | `INT8` (`60.24 GiB`) | `216.32 GiB` | Hy4.0 legacy checkpoint (also supported automatically) |

---

## Hardware Requirements & Scaling

### 1. Multi-GPU VRAM & Minimum Host RAM (`1M` Context Default, `HY4_KV=ram`)

Hy4 / Hy4.1 shards routed MoE experts across `NGRP = 12` 128-wide intermediate groups. Exact divisors (**`2, 3, 4, 6, 12` GPUs**) distribute VRAM uniformly across all cards. On **`8×` or `10×` 24 GB** cards, lower ranks hold `2` groups while upper ranks hold `1` group, capping uniform VRAM pool residency to `~85–86%` unless higher-VRAM GPUs occupy the lower ranks (`HY4_TP_GROUPS`).

| GPU Configuration | VRAM Experts / 512 | Host Expert RAM (`prior` / no-prior) | Min RAM @ **1M** (`--engram-ram 0`, NVMe) | Min RAM @ **1M** (`--engram-ram 1`, **INT8** Engram `60.2 GiB`) | Min RAM @ **1M** (`--engram-ram 1`, **BF16** Engram `118.0 GiB`) | CPU Decode (`--cpu-lane auto`) |
|---|---:|---:|---:|---:|---:|---|
| **2× 24 GB** (48 GB) | `122` (23.8%) | `129.9 / 140.5 GiB` | `152 GiB` *(192 GB rec)* | `213 GiB` *(256 GB rec)* | `270 GiB` *(384 GB rec)* | **ON** |
| **3× 24 GB** (72 GB) | `198` (38.7%) | `121.5 / 140.5 GiB` | `144 GiB` *(192 GB rec)* | `205 GiB` *(256 GB rec)* | `262 GiB` *(384 GB rec)* | **ON** |
| **4× 24 GB** (96 GB) | **`283` (55.3%)** | **`113.6 / 140.5 GiB`** *(86 @ `STATIC_FRAC=0.8`)* | `135 GiB` *(108 w/ `0.8`, 192 GB rec)* | `195 GiB` *(256 GB rec)* | **`253 GiB`** *(384 GB rec)* | **ON** |
| **6× 24 GB** (144 GB) | `426` (83.2%) | `96.5 / 140.5 GiB` | `119 GiB` *(128–192 GB rec)* | `180 GiB` *(256 GB rec)* | `237 GiB` *(384 GB rec)* | **ON** *(light)* |
| **8× 24 GB** (192 GB) | `433` (84.6%) | `95.7 / 140.5 GiB` | `118 GiB` *(128–192 GB rec)* | `179 GiB` *(256 GB rec)* | `236 GiB` *(384 GB rec)* | **OFF (`auto`)**, `--cpu-lane 1` opt-in |
| **10× 24 GB** (240 GB) | `438` (85.5%) | `95.2 / 140.5 GiB` | `117 GiB` *(128–192 GB rec)* | `178 GiB` *(256 GB rec)* | `235 GiB` *(384 GB rec)* | **OFF (`auto`)**, `--cpu-lane 1` opt-in |
| **12× 24 GB** (288 GB) | **`512` (100% `all_vram`)** | **`0.0 GiB`** | **`23 GiB`** *(32–64 GB rec)* | **`84 GiB`** *(128 GB rec)* | **`141 GiB`** *(192 GB rec)* | **OFF (`all_vram`)** |
| **`≥192 GB` uniform VRAM**<br>*(2×96, 4×48, 6×32, 8×32, 3–4×80 GB)* | **`512` (100% `all_vram`)** | **`0.0 GiB`** | **`23 GiB`** *(32–64 GB rec)* | **`84 GiB`** *(128 GB rec)* | **`141 GiB`** *(192 GB rec)* | **OFF (`all_vram`)** |

*Notes:*
- *Active host-RAM DSA KV (`HY4_KV=ram`, BF16 default): `13.50 GiB` KV + `0.75 GiB` indexer mirror (`14.25 GiB`) per `1M` active context (`28.5 GiB` @ `2M`, `57.0 GiB` @ `4M`). Opt-in `HY4_KV_FMT=q8` shrinks active KV to **`7.69 GiB` per `1M`** (`-43%`). Extra archived conversations (`--kv-ram-tokens > --max-ctx`) grow lazily (pass `--archive-gib 0` on tight-RAM hosts).*
- *`--engram-ram 1` preloads all 4 Engram tables in parallel (`36.7 s` @ `3.3 GB/s` for BF16 `118.02 GiB`; `~19 s` for INT8 `60.24 GiB`), with a `4 GiB` `MemAvailable` guard that automatically falls back to NVMe if host RAM is short.*
- *128 GB RAM + `4× 24 GB` tip: pass `-e HY4_STATIC_FRAC=0.80` with `expert_prior.bin`, `--engram-ram 0`, and `--archive-gib 0` to keep host expert RAM at `~86 GiB` so `1M` context fits inside `128 GB` RAM with `0 B` swap.*

### 2. CPU, L3 Cache, Memory Channels, NUMA & PCIe / P2P Guidance

- **Supported CPUs (`AVX2 + FMA + F16C`, runtime CPUID checked):**
  - **AMD:** EPYC 7002 (Rome) / 7003 (Milan) / 9004 (Genoa) / 9005 (Turin), Threadripper / PRO 3000 / 5000 / 7000 / 9000, Ryzen 3000 / 5000 / 7000 / 9000 (including X3D).
  - **Intel:** Xeon E5 v3 (Haswell-EP) / v4 (Broadwell-EP) / Scalable (Skylake through Granite Rapids), Intel Core i5/i7/i9 6th Gen (first DDR4 gen) through 14th Gen & Core Ultra.
  - Pre-AVX2 CPUs safely fall back to GPU-only execution (no `SIGILL`: `src/models/hy4/tier_lane.cpp` compiles baseline x86-64 with function-level `target("avx2,fma,f16c")` + runtime CPUID check).
  - The 15-bit `INT16` `vpmaddwd` kernel uses **integer AVX2** (Intel license L1), avoiding heavy FP/AVX-512 turbo downclocking on Xeon v3/v4 and Skylake-SP while halving instruction count vs FP32 FMA.
- **Topology-aware core pinning (`build_cpu_core_map()`):**
  - **Bare-metal SMT/HT deduplication:** Reads Linux `sysfs` `physical_package_id` and `core_id` to place at most 1 AVX2 lane worker per physical core.
  - **Real L3 / CCD domain striping:** Reads `cache/index3/shared_cpu_list` to spread threads evenly across CCDs/sockets (falling back to 8-core striping when a hypervisor flattens virtual L3 topology).
  - **Intel Hybrid (P-cores + E-cores):** Detects `/sys/devices/cpu_core/cpus` and `/sys/devices/cpu_atom/cpus`, placing `os_cpus` on E-cores and `tp_cpus` + `lane_cpus` strictly on physical P-cores (opt-in `HY4_CPU_ECORES=1`).
  - **Compact low-core & capped high-core scaling:** Automatically sets `HY4_CPU_SPIN_US=0` whenever `tp_cpus` and `lane_cpus` share physical cores; caps auto lane threads at `32` (1P) / `48` (2P+) on 64–192C servers (override with `--cpu-threads`).
- **L3 Cache & 3D V-Cache behavior:** Consumer Ryzen X3D (`96–128 MB`) gives ~0–3% decode gain (cold pool is `86–140 GiB`), whereas L3 benefits DFly2.1 multi-row (`R=1..8`) activation/weight-group reuse, `bar_touch` Down-proj prefetch, hot Engram n-grams (`MADV_HUGEPAGE`), no-P2P `SumPool`, and server-scale L3 (`300 MB–1.1 GB`).
- **Multi-socket NUMA (2P EPYC / 2P Xeon):** Auto-detected via `/sys/devices/system/node/online`; invokes `mbind(MPOL_INTERLEAVE)` on pinned host buffers (`HY4_NUMA_INTERLEAVE=0` disables; pass `--cap-add=SYS_NICE` in Docker).
- **P2P & PCIe guidance:**
  - **Full GPU P2P (direct / PHB / NVLink):** Automatically detected and enables direct-write P2P AllReduce (`AR_P2P_DIRECT`) for decode plus **SM-driven P2P AllReduce (`HY4_PF_AR_SM=1`)** and **INT8-activated prefill MoE (`HY4_PF_MOE_I8=1`)** for prefill.
  - **No-P2P / Linux 8-peer rollback (`10–12×` GPUs):** Automatically falls back to pinned host-RAM collectives with zero configuration (`HY4_NOP2P=1` forces no-P2P for testing).
  - **Narrow / mixed PCIe:** During decode, CPU cold-expert decode moves 0 expert weight bytes over PCIe (`HY4_CPU_PCT_R1=95..100` hides x4/x8 risers); `HY4_TP_GROUPS` (12 groups total, e.g. `4,4,2,2`) supports mixed-VRAM / mixed-PCIe rigs.
- **Linux `memlock`:** Pinning `113–155 GiB` host RAM requires `--ulimit memlock=-1` (Docker) or `ulimit -l unlimited` (bare metal); startup warns early if `RLIMIT_MEMLOCK` is too low.

---

## Quickstart (Docker)

```bash
docker build --build-arg CUDA_ARCHS=86 --build-arg VISION=1 --build-arg REVISION=$(git rev-parse HEAD) -t qengine .

# Hy4.1-Flash-W8A16 (BF16 Engram; use --engram-ram 0 on <384 GB RAM hosts, or use Hy4.1-Flash-W8A16-EngramINT8 with --engram-ram 1 on 256 GB RAM)
docker run -d --name qengine-hy41 \
  --gpus all --ipc=host --ulimit memlock=-1 --restart unless-stopped \
  -p 127.0.0.1:8080:8080 -p 127.0.0.1:9393:9393 \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/kv-cache:/kv-cache" \
  -v qengine-cache:/root/.cache/qengine \
  -e QE_MODEL=/app/models/Hy4.1-Flash-W8A16 \
  -e HY4_KV=ram \
  -e HY4_KV_RAM_TOKENS=4M \
  -e HY4_STATS=1 \
  qengine --served-name hy4.1-flash-w8a16 --max-ctx 1M --think 1 --reasoning-effort high --thinking-budget 0 \
  --disk-cache /kv-cache --disk-cache-gb 200 --persist-idle 120 --preempt-max 16384 \
  --vision 1 --max-image-pixels 8400000 --engram-ram 1
```

*(Omit `QE_GPUS` to use all visible GPUs automatically across `1–12` cards, or pass `-e QE_GPUS=0,1,...` to select specific GPUs. For dual-socket NUMA servers in Docker, add `--cap-add=SYS_NICE` so automatic `mbind(MPOL_INTERLEAVE)` succeeds without warning.)*

---

## Complete Hy4 / Hy4.1 Flags & Environment Variables Reference

### Server CLI Flags (`server/app.py`)

| Flag | Default | Description |
|---|---|---|
| `--recalibrate` / `--recalibrate-hw` / `--recalibrate-model` | *(off)* | Force full Level 1+2, Level 1 (`Hardware_Profiler`), or Level 2 (`Model_Wisdom`) Performance Tuner recalibration (otherwise cached under `--cache-dir/perf_tuner/` for `< 1 ms` reload) |
| `--no-perf-tuner` / `--perf-cache-dir DIR` | *(off)* / `<cache>/perf_tuner` | Disable Performance Tuner L1+L2 overrides, or specify custom cache directory for profiles |
| `--max-ctx` | `1048576` (`1M`) | Active context per conversation (supports up to **`2M–4M`** with `--kv-ram ram` + lazy VMM `x_ik`) |
| `--kv-ram {auto,ram,vram,0,1}` | `auto` | Active DSA KV cache placement (`auto` = host RAM when `--max-ctx > 65536` or `HY4_KV=ram`; `ram`/`1` = shared pinned host RAM; `vram`/`0` = lazy CUDA VMM GPU VRAM, `HY4_KV_VMM=1`) |
| `--kv-ram-tokens N` | `4M` | Total host-RAM KV capacity across active (`--max-ctx`) + archived conversations (`HY4_KV_RAM_TOKENS`) |
| `--archive-gib F` | `32.0` *(auto-sized from `--kv-ram-tokens`)* | Explicit cap on host-RAM KV conversation archive (`0` disables RAM archive on tight-RAM hosts) |
| `--disk-cache DIR` | *(off)* | Persistent NVMe disk KV cache directory (v2 `.hy4k` format with embedded 32K partial-prefix checkpoints) |
| `--disk-cache-gb F` | `200` | Disk KV cache budget in GB (`HY4_DISK_CACHE_GB`) |
| `--persist-idle S` | `120` | Seconds idle before live conversations persist to `--disk-cache` |
| `--disk-eager` | *(off)* | Async persist every finished turn `>= HY4_DISK_MIN_TOKENS` immediately after reply (`HY4_DISK_EAGER=1`) |
| `--cpu-lane {auto,0,1}` | `auto` | AVX2 CPU cold-expert decode lane (`auto` = ON for 2–6 GPU hybrid, OFF for `all_vram` or `TP >= 8` with `>= 75%` VRAM residency; `0` = GPU-only; `1` = force ON) |
| `--no-cpu-lane` | *(off)* | Shorthand for `--cpu-lane 0` |
| `--cpu-threads N` | `0` *(auto)* | Explicit CPU cold-expert lane worker count (`0` = topology-aware physical-core auto; also `HY4_CPU_THREADS`) |
| `--engram-ram {0,1}` | `0` | `0` = on-demand NVMe Engram (`0 GiB` RAM); `1` = parallel 16-thread `pread()` preload into host RAM (`118.02 GiB` BF16 / `60.24 GiB` INT8) |
| `--no-dfly` | *(off)* | Disable built-in DFly2.1 (7-layer) / DFly2 (5-layer) speculative drafter |
| `--dfly-tau F` | `0.45` | DFly2/DFly2.1 confidence-head survival threshold (`0` = always verify all draft tokens) |
| `--think {0,1}` / `--reasoning-effort` | `1` / `high` | Hy4/Hy4.1 chat template supports `high` (full reasoning) and `no_think`; pair with `--thinking-budget 0` for unbounded reasoning |
| `--vision {0,1}` / `--vision-device` / `--max-image-pixels` | `0` / `cpu` / `8400000` | SigLIP2-So400m vision encoder (`cpu` default = 0 MiB VRAM; `--vision-device cuda:N` defaults to on-demand pinned-host streaming via `hy4_vram_lend` with 0 permanent MoE slot loss) |
| `--max-active N` / `--serial` | `8` / *(off)* | Concurrent time-sliced requests (`--serial` forces 1 at a time) |
| `--route-margin F` / `--drop-w F` | *(off / 0)* | Optional lossy cache-aware routing / adaptive top-k (both OFF / exact routing by default) |

### Key Engine Environment Variables (`HY4_*`)

| Variable | Default | Description |
|---|---|---|
| `HY4_TP` / `HY4_TP_GROUPS` | all visible GPUs / balanced | Override TP GPU count (`1..12`) or heterogeneous per-rank expert group split summing to `12` |
| `HY4_NOP2P` | `0` | `1` = force no-P2P host-RAM collectives even when P2P is available |
| `HY4_PF_AR_SM` | `1` (P2P) | Zero-copy-engine SM-driven P2P Hamiltonian Ring AllReduce during prefill (auto-selects fastest ring permutation via Level 2 Model Wisdom; automatic PeerDMA / host fallback) |
| `HY4_PF_MOE_I8` | `1` (Ampere+) | Per-row INT8 activations × INT8 weights (`dp4a`/`imma`) MoE prefill GEMM (exact W8A16 weights, `+26–32%` prefill tok/s, `0.000` PPL regression) |
| `HY4_PF_HYBRID` / `HY4_PF_ADAPT` / `HY4_PF_CPU_MAX_M` | `0` / `1` / `auto` | Opt-in closed-loop adaptive hybrid CPU+GPU tail-expert prefill offload (zero extra VRAM; reuses phase scratch) |
| `HY4_Q8_H16` | `1` (Full-W8) | High-throughput `H16` (`mma.sync.m16n8k16` FP16/INT8) decode GEMM kernel for Full-W8A16 trunk & experts (gated by L2 `R=1` & `R=6` crossover) |
| `HY4_DF_OPT` / `HY4_WARMUP_GRAPHS` | `0` / `0` | Opt-in online marginal-cost speculative draft-length optimizer (`1`=binned WLS, `2`=Huber-RLS + online `cal_eff`); opt-in startup decode CUDA Graph pre-capture |
| `HY4_DYN_DECAY` / `HY4_DYN_MARGIN` / `HY4_DYN_WINDOW` | `0.999` / `1.0` / `16` | Dynamic LFU expert-cache score decay, eviction hysteresis margin, and re-miss admission window |
| `HY4_DFLY_W4` | `0` | Optional INT4-packed DFly2.1 drafter weights (default `0` = W8A16/BF16 exact) |
| `HY4_KV` / `HY4_KV_RAM_TOKENS` | `auto` / `4M` | Host-RAM DSA KV mode (`ram`/`vram`) and total token pool |
| `HY4_KV_FMT` | `bf16` | Active DSA KV storage format: `bf16` (`13.50 GiB / 1M`, default) or `q8` (`7.69 GiB / 1M`, opt-in INT8 KV) |
| `HY4_XIK_FMT` | `q8` | DSA compressed-indexer key (`x_ik`) format: `q8` (`2×` smaller VRAM, supports `2M–4M` ctx seamlessly) or `bf16` |
| `HY4_KV_VMM` / `HY4_KV_BASE_CTX` | `1` / `8192` | Lazy CUDA VMM for VRAM-resident DSA KV (`--kv-ram vram`) |
| `HY4_XIK_VMM` / `HY4_XIK_BASE_CTX` | `1` / `32768` | Lazy CUDA VMM for DSA compressed-indexer keys `W.x_ik` (grows on demand up to `--max-ctx` via `dpool_vmm` tail handover, shrinks on `reset()`) |
| `HY4_BORROW` / `HY4_BLAS_WS_MB` | `1` / `8` | Borrow prefill activation slab from `c.dpool` tail (`1`) and return 100% of slots to decode; cuBLAS workspace in MiB |
| `HY4_EXPERT_PRIOR` / `HY4_STATIC_FRAC` / `HY4_NO_PRIOR` | `<ckpt>/expert_prior.bin` / `0.40` / `0` | Routing prior path, static VRAM pinning fraction (`0.80` shrinks 4×3090 host expert RAM to `~86 GiB` for 128 GB hosts), or disable |
| `HY4_QABS_W8` | `1` (Full-W8) / `0` (BF16) | Load-time W8 quantization of post-absorption MLA `a_wq_abs` |
| `HY4_PF_WARM` / `HY4_PF_WARM_CAP` / `HY4_PF_WARM_MIN_HIT` | `1` / `64` / `0.85` | Post-prefill MoE cache warm with cap and hit-rate skip gate |
| `HY4_CPU_LANE` / `HY4_CPU_THREADS` / `HY4_OS_CPUS` | `auto` / `0` / `auto` | CPU lane enable (`auto`/`0`/`1`), explicit worker count, explicit OS core reservation (also `HY4_OS_CORES`) |
| `HY4_CPU_PCT_R1` / `HY4_CPU_PCT_BATCH` | `80/85` (`>=14` th) or `70/65` (`<14` th) | Percentage of cold experts offloaded to CPU at `R=1` and `R>1` |
| `HY4_CPU_ISA` / `HY4_CPU_VERIFY` | `auto` / `0` | Diagnostic CPU ISA override (`auto`/`avx2`/`scalar`); `1` = runtime INT16-vs-FP32 CPU-lane parity verifier |
| `HY4_CPU_ECORES` / `HY4_CPU_SMT` / `HY4_CPU_FP32` / `HY4_CPU_SPIN_US` | `0` / `0` / `0` / `auto` | Opt-in Intel E-cores, SMT siblings, FP32 FMA (`1`), or busy-spin window in µs |
| `HY4_NUMA_INTERLEAVE` | `1` | Auto `mbind(MPOL_INTERLEAVE)` on multi-NUMA hosts (`0` disables) |
| `HY4_CP_STEP` / `HY4_DISK_EAGER_TOKS` / `HY4_DISK_EAGER` | `32768` / `65536` / `0` | Periodic partial-prefix KV checkpoint stride, large-prefill eager persist threshold, and per-turn eager persist toggle |
| `HY4_KV_BIG_STAGE` / `HY4_AR_EARLY` / `HY4_BG_BOUND` | `1` / `1` / `1` | Long-context prefill KV staging, early MoE AllReduce overlap, post-drafter H2D deferral |
| `HY4_ENGRAM_THREADS` / `HY4_ENGRAM_SCALE` | `clamp(ncpu/2,4,16)` / `0` | Parallel `pread()` thread count for `--engram-ram 1`; force explicit scale load in NVMe mode |
| `HY4_DFLY_ADAPT` / `HY4_GRAPH` / `HY4_STATS` | `1` / `1` / `0` | Adaptive drafter EMA cooldown, decode CUDA Graphs, per-request telemetry |
| `HY4_CHECK_POOL` | `0` | `1` = runtime pool integrity checker across dynamic evictions, VMM grow/shrink, and vision lending |
| `QE_VISION_ONDEMAND` / `QE_VISION_WAIT_S` / `QE_ASYNC_PROMPT` | `1` / `600` / `0` | On-demand CUDA vision (`hy4_vram_lend`); max wait for lent pages; `1` = always offload text `prompt()` via worker thread |

### Source Build Overrides & Portability Self-Tests

`src/models/hy4/build.sh` and `src/models/hy4/CMakeLists.txt` support portable cross-rig builds (no `-march=native`):

```bash
# Default: auto-detect host GPUs via nvidia-smi (always including sm_86), generic x86-64 tuning
bash src/models/hy4/build.sh

# Multi-arch SASS + PTX (Ampere A100/3090, Ada 4090, Hopper H100, Blackwell 5090/PRO 6000) + custom CUDA toolkit root
CU=/usr/local/cuda CUDA_ARCH="80;86;89;90;120" CPU_TUNE=generic OUT=/path/to/build_hy4 bash src/models/hy4/build.sh

# CPU-only portability, ISA & Model Wisdom verification (no GPU required)
cmake --build build_hy4 --target hy4_topo_unit hy4_wisdom_unit hy4_isa_audit kv_disk_unit
ctest --test-dir build_hy4 -R '^(hy4_topo_unit|hy4_wisdom_unit|hy4_isa_audit|kv_disk_unit)$' --output-on-failure
```

- `hy4_topo_unit` verifies `build_cpu_core_map_from_topo()` across bare-metal EPYC, ESXi/KVM flattened-L3 VMs, 1-CCD/2-CCD Ryzen X3D, Intel Hybrid P+E (with & without HT), 2P Xeon/EPYC (44C–192C), 12-GPU high-TP, plus INT16 vs FP32 Q8 CPU-lane slice parity.
- `hy4_isa_audit` (`tests/test_hy4_isa.py`) runs `objdump -d -C` on compiled `tier_lane.cpp.o` objects and enforces **0** unauthorized AVX/VEX/EVEX instructions outside target-attributed `*_avx2` / `*_avx512` functions.

---

## Verified Benchmarks (Hy4.1-Flash-W8A16)

Measured on **4× NVIDIA GeForce RTX 3090** (24 GB, 290 W cap, PCIe Gen4 x16, **PHB P2P enabled**), **1× AMD EPYC 7R13** (dedicated `16C/32T` across 6 CCDs, 8-channel DDR4-3200), `1M` context, `HY4_KV=ram` (`4M` pool), `--engram-ram 1`, Vision ON (CPU), Thinking ON (`--think 1 --reasoning-effort high --thinking-budget 0`), **`dgaglioni/Hy4.1-Flash-W8A16`** (Full-W8A16 + original BF16 Engram, `283.2/512` = `55.3%` VRAM experts):

- **Startup, Perf-Tuner & Engram preload:** Level 1 `Hardware_Profiler` (`~3.5 s`) + Level 2 `MW_Hy4.1_W8A16` (`~0.8 s`) calibrate once and reload in **`< 1 ms`** thereafter; `118.02 GiB` BF16 Engram preloaded in **`36.7 s`** (`3,289 MB/s`, 16 threads), `0 B` swap (`60.24 GiB` INT8 Engram in `~19 s`).
- **[`club-3090`](https://github.com/noonghunna/club-3090) `bench.sh` (Thinking ON, `1M` context, `--engram-ram 1`):**
  - Narrative (`n=5`, 1K tok): **`93.26–96.00 tok/s`** mean (peak `96.85–99.15`, `CV 2.0–2.9%`, TTFT `37 ms`)
  - Code (`n=5`, 800 tok): **`120.44–123.09 tok/s`** mean (peak `123.95–131.52`, `CV 4.1–5.6%`, TTFT `34 ms`)
  - Overall engine decode (`n=20`): **`109.54 tok/s`** mean / **`108.34 tok/s`** median (`0.0%` client/engine divergence)
  - 10K Prefill / Decode (`n=3`): **`2,648.03 tok/s`** (`TTFT 3.91 s`, `CV 0.2%`) / **`126.24 tok/s`** (peak `137.08`)
  - 90K Prefill / Decode (`83.6K–94.0K` tok): **`3,340.72 tok/s`** (`TTFT 25.02 s`, `warm-1 3,526.58`, engine peak **`3,548.52 tok/s`**) / **`162.59 tok/s`**
  - Extended Context (`--max-ctx 4M`, `--engram-ram 0`, `0 B` swap): **`2,304.2 tok/s`** cold prefill at `1.00M` (`62.29 tok/s` decode), **`1,539.9 tok/s`** at `1.25M` (`82.27 tok/s` decode), **`1,173.0 tok/s`** at `2.00M`, **`878.0 tok/s`** at `3.00M`, **`811.4 tok/s`** at `3.99M` (`4,182,829` tok, lazy VMM `x_ik` `2 → 144 → 2 MiB/layer`, clean reset reclaim; native unmodified `rope_type="default"` `theta=1e7` retains 100% long-range exact recall through `1.25M`).
  - Synthetic peak chunk (`8K`): **`3,604 tok/s`** · 10K PPL (`10,302` pos): **`6.8802`** (`top1 0.5766`) · `tfgr 0/16` & `snapchk 0/17` bit-identical · `HY4_CHECK_POOL=1`: `0` errors · `HY4_CPU_VERIFY=1`: `worst_rel 2.04e-4` · `0 B` swap.
- **Full 7-Domain / 169-Task Quality Suite via [`local-llm-quality-pack`](https://github.com/dgaglioni/local-llm-quality-pack) (Thinking ON, `--reasoning-effort high --thinking-budget 0`, `max_tokens=16384`, 400 reqs, `1.18M` completion tokens, `91.27 tok/s` marathon avg, `3h 36m 22s`, `0` errors, `0 B` swap):**
  - **`131 / 169` (77.5%)**:
    - [LiveCodeBench v6](https://github.com/LiveCodeBench/LiveCodeBench): **`30/30` (100.0%)** pass@1 (`0/30` truncations, `37m 36s`)
    - [llm-devops-benchmark](https://github.com/miguelcallejasp/llm-devops-benchmark): **`33/44` (75.0%)** (`shell_agent 6/6`) + **`7/8` (87.5%)**
    - [llm-security-benchmark](https://github.com/rapticore/llm-security-benchmark) + [PinchBench](https://github.com/pinchbench/skill) forensics: **`18/37` (48.6%)**, mean `0.701`
    - [PeeringLLM-Bench](https://github.com/PeeringLLM-Bench/PeeringLLM-Bench) + [NetOps](https://github.com/dgaglioni/local-llm-quality-pack): **`18/18` (100.0%)**, mean `0.954`
    - [PinchBench](https://github.com/pinchbench/skill) Agent: **`9/10` (90.0%)**, mean `0.861`
    - [WritingBench](https://github.com/X-PLUG/WritingBench) + [PinchBench](https://github.com/pinchbench/skill) Docs: **`10/12` (83.3%)**, mean `0.890`
    - [Multi-hop WebSearch](https://github.com/dgaglioni/local-llm-quality-pack): **`6/10` (60.0%)**, mean `0.730`
