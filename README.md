# Multi-GPU HPC Fork of QEngine

**HPC-focused fork of [`bpx03/QEngine`](https://github.com/bpx03/QEngine)** engineered for multi-GPU Linux workstations and servers with **4× RTX 3090 (96 GB VRAM) or larger**, targeting **unquantized (native MXFP4/FP8/BF16) or INT6–INT8 quantized models** for peak throughput and numerical accuracy on **NVIDIA Ampere (`sm_86` / `sm_80`)**, while remaining portable and compatible across **Ada (`sm_89`)**, **Hopper (`sm_90`)**, and **Blackwell (`sm_120` + forward PTX)**.

## Highlights & Improvements Over Upstream QEngine

1. **HPC Multi-GPU Model Lineup (Native Unquantized & Lossless INT6–INT8 Engines):** Extends QEngine beyond small 2–4 bit checkpoints with full server-integrated, Ampere-tuned backends for large recent MoE models running in native precision (`MXFP4` / `FP8` / `BF16`) or high-precision `INT6–INT8` (`W8A16` / `W6A16`) — including **DeepSeek-V4.1-Flash** (native lossless `--ckpt` safetensors + `--gguf`), **Mistral 5 Flash (422B MXFP4)**, **Tencent Hy4 / Hy4.1-Flash (Full-W8A16)**, **Qwen3.8-Flash-Next (W8A16 + INT8 KV)**, and **GLM-5.3-Flash (W8A16 / W6A16)**. *(Other models are being promoted sequentially onto this fork.)*

2. **Two-Layer Performance Tuner (`Perf-Tuner`: Level 1 Hardware Profiler + Level 2 Model Wisdom):** Replaces hardcoded single-rig tuning constants with a persistent two-layer calibration stack (`src/common/perf_tuner/` + per-model `Model_Wisdom`). Level 1 profiles pure CPU/L3/DRAM/HBM/Tensor-Core/PCIe/P2P/NVMe physics once and caches it via SHA-256 fingerprint (`< 1 ms` reload); Level 2 runs model-exact micro-benchmarks to derive optimal kernel crossovers, collective choices, graph budgets, and scheduler parameters. Automatically respects active GPU power/clock caps, detects hardware/P2P/cap/context changes with itemized notices, and exposes `--recalibrate`, `--recalibrate-hw`, `--recalibrate-model`, `--no-perf-tuner`, and `--perf-cache-dir`.

3. **High-Throughput Ampere Tensor-Core Kernels for Native MXFP4, FP8 & INT6–INT8:** Custom persistent work-stealing MXFP4 MMA kernels, split-K FP8 dense MMA, load-time GPU W8A16 trunk repacking, zero-FP8 symmetric INT8 KV caches, and fused residual/boundary kernels — compiled across 5 CUDA architectures (`sm_80;86;89;90;120` + forward PTX) across all HPC engines (lifting upstream's `sm_86`-only restriction on DeepSeek-V4.1).

4. **Up-to-`4M` Extended Context, Tiered NVMe Disk KV Cache & Persistent Reply Token Cache:** Extends long-context support beyond upstream's `262K` caps up to **`4M` tokens** (`max_ctx_hard=4M` with dynamic YaRN / NoPE scaling, on-the-fly FP64 RoPE, and lazy CUDA VMM / unified host-RAM KV pools), expands persistent NVMe `--disk-cache` across the HPC model lineup (beyond upstream's Qwen-only limit), and adds opt-in async `--disk-replies-mb` reply token-ID persistence to preserve exact BPE splits across server restarts.

5. **Multi-GPU Equal-Area Long-Context Prefill Indexer & Tensor-Core INT8 Indexer Scoring:** Eliminates multi-million-token prefill slowdowns via 2D key-splitting and equal-area causal query sharding across **all active GPUs (`NC ≥ 2`, P2P and non-P2P)**, paired with zero-FP8 4-group symmetric INT8 IMMA sparse-attention indexer kernels.

6. **Reusable Multi-`R` CUDA Graphs, Sharded Warp-Bitonic Sampling & Marginal-Cost Speculative Pruning:** Parameterized reusable decode and speculative-drafter CUDA graphs across verify widths (`R = 1..8`, greedy and sampled), shared register warp-bitonic top-k (`~20 µs` on sharded vocabularies) with multi-GPU sharded head gathering (`1–3 KB` vs. full-vocab D2H), overlapped async host feed/SSE (`QE_ASYNC_FEED=1`), and online marginal-cost speculative draft-length pruning across drafter architectures (DSpark, MTP, DFlash2, DFly2).

7. **Lossless 15-Bit `INT16 vpmaddwd` AVX2/AVX-512/Scalar CPU Lanes, Flat-VM L3 Auto-Detection & Hybrid Prefill:** Unified spill-free integer-AVX2 / AVX-512 / scalar cold-expert CPU decode lanes (Intel license L1 — avoiding FP/AVX-512 turbo downclocking across MXFP4, W8, W6, and W4), live pinned L3 knee probing that detects real multi-CCD L3 even inside flattened KVM/ESXi VMs, L3-bounded gate/up-first prefetching, barrier-wait tile pre-touch, and closed-loop adaptive hybrid CPU+GPU tail-expert prefill.

8. **Dual SM-Posted P2P & Write-Through Host-RAM Collectives, Arbitrary `TP=1..12` & Mixed-Hardware Auto-Balancing:** Single-block `BF16x8` P2P PUSH/RSAG and write-through Host-RAM decode all-reduces with DDR4-contended startup auto-selection, zero-copy-engine SM-posted P2P prefill collectives, arbitrary `TP = 1..12` scaling (including odd counts and heterogeneous splits), and simultaneous H2D PCIe + free-VRAM asymmetry probing for mixed-VRAM or asymmetric-PCIe rigs.

9. **Multi-Rig Topology Portability, Dual Engram Placement (`--engram-ram 0|1`), Zero-Swap Guards & Unified Zero-VRAM-Tax Vision:** Portable `-mtune=generic` host binaries (`0` unauthorized baseline AVX instructions, verified via `objdump`), Intel hybrid P-core / E-core isolation with shared-core spin auto-disable (`spin_us=0`), upfront exact `RLIMIT_MEMLOCK` + zero-swap memory tiering, dual RAM-pinned vs. `O_DIRECT`/`io_uring` NVMe placement (`--engram-ram 0|1`) for models with large Engram/N-gram tables, and uniform zero-VRAM-tax multimodal vision (native FP32 CPU default + lazy on-demand CUDA block streaming with `0 MiB` permanent VRAM tax and full recovery health checks) across all supported vision models.

## Quick Start — DeepSeek-V4.1-Flash (Native Lossless `--ckpt`, up to `4M` Context)

> *Quick Start currently covers **DeepSeek-V4.1-Flash-1214**, **Mistral 5 Flash (422B MXFP4)**, **Tencent Hy4 / Hy4.1-Flash (Full-W8A16)**, and **Qwen3.8-Flash-Next (W8A16 + INT8 KV)**; other model ports are being promoted sequentially onto this fork.*

### Hardware & Minimum Host RAM Requirements (`4× 24 GB / 96 GB VRAM+`)

Official `deepseek-ai/DeepSeek-V4.1-Flash-1214` is **476 GB** on disk (no offline conversion needed): `268.95 GiB` native MXFP4 routed experts + `183.11 GiB` native FP8 Engram weights + `5.72 GiB` Engram FP8 scales + `~11 GiB` dense/attention/head/vision/DSpark weights.

| Engram Mode | Flag | Minimum Host RAM | Recommended Host RAM (Zero-Swap) | Storage & Behavior |
| :--- | :--- | :---: | :---: | :--- |
| **Engram on NVMe (Default)** | `--engram-ram 0` | **`256 GiB`** | **`320–384 GiB`** | Fast NVMe required (`O_DIRECT` + `io_uring`, `5.72 GiB` FP8 scales preloaded in RAM). `256 GiB` runs in swap-tier mode (`~201 GiB` cold experts); `320–384 GiB` keeps all `268.95 GiB` MXFP4 host copies + `~17 GiB` hot-row `EgRowCache` in RAM (`0 B` swap, zero D2H traffic). |
| **Engram in Host RAM (Opt-In)** | `--engram-ram 1` | **`448–512 GiB`** | **`512–768 GiB`** | Preloads the full **`183.11 GiB`** FP8 Engram tables into host RAM (`0` NVMe IOPS during inference), enforced behind a strict **`24 GiB` `MemAvailable` guard** (auto-falls back to NVMe + `EgRowCache` with `0 B` swap if RAM is insufficient). |

- **GPUs:** Any `1..12` NVIDIA GPUs (Ampere `sm_80/86`, Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_120` + forward PTX), including single `96 GB+` GPUs (`DSV4_NC=1`) and `5–12` GPU servers. PCIe P2P enables zero-VRAM SM-posted prefill combine and persistent decode ring collectives automatically; non-P2P rigs (and `10–12` GPU servers hitting Linux's 8-peer limit) fall back cleanly to write-through host-RAM collectives and per-card local CUDA VMM (`1M` default context, up to `4M` dynamic YaRN on both P2P and non-P2P).
- **Measured Performance (4× RTX 3090 P2P, `290 W @ 1590 MHz`, EPYC 16C/32T DDR4):**
  - **Decode:** `79.5 tok/s` narrative, **`97.0 tok/s`** code, **`43.9 tok/s`** @ `4.00M` (`0 B` swap).
  - **Prefill:** **`3,301 tok/s`** @ 10K, **`4,231 tok/s`** @ 90K, **`3,551 tok/s`** @ `1.00M` cold, **`2,111 tok/s`** @ `2.25M`, **`1,478–1,498 tok/s`** @ `3.99M`.

### 1. Download Weights

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /path/to/models/DeepSeek-V4.1-Flash-1214
```

### 2. Build from Source (or Docker Image)

```bash
# Multi-arch build (default: Ampere sm_80/86, Ada sm_89, Hopper sm_90, Blackwell sm_120 + forward PTX)
cmake -S . -B build_dsv4 -DCMAKE_BUILD_TYPE=Release \
  -DQE_DSV4_CUDA_ARCHS="80;86;89;90;120"
cmake --build build_dsv4 --target qdsv4 dsv4_run qe_hwprobe -j"$(nproc)"
```

Or build the Docker image directly:

```bash
docker build -t qengine-hpc .                       # full multi-arch (80;86;89;90;120 + PTX)
docker build -t qengine-hpc --build-arg CUDA_ARCHS=86 --build-arg DSV4_CUDA_ARCHS=86 .  # faster RTX 3090-only build
```

### 3. Run the OpenAI + Metrics Server

```bash
# Example: 4x 24 GB GPUs, 2M context (dynamic YaRN), 128 GB NVMe KV disk cache, Engram on NVMe (default)
# Add --engram-ram 1 on >= 512 GiB RAM hosts to pin full FP8 Engram tables in RAM (0 NVMe IOPS).
docker run -d --name qengine-dsv4 --restart unless-stopped \
  --gpus all --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 --init \
  -p 8080:8080 -p 9393:9393 \
  -v /path/to/models:/models:ro \
  -v /path/to/qengine-cache:/cache \
  qengine-hpc \
  python3 server/app.py \
    --host 0.0.0.0 --port 8080 --metrics-host 0.0.0.0 --metrics-port 9393 \
    --devices 0,1,2,3 \
    --model /models/DeepSeek-V4.1-Flash-1214 \
    --cache-dir /cache \
    --disk-cache /cache/kv_disk --disk-cache-gb 128 --disk-replies-mb 64 \
    --max-ctx 2M --engram-ram 0 \
    --vision 1 --vision-device cpu
```

- **First boot:** Runs Level 1 Hardware Profile (`~3.5 s`) + Level 2 Model Wisdom (`MW_DSV4.1_1214`, `~0.4 s`) automatically and caches both under `/cache/perf_tuner/`; every subsequent boot reloads in **`< 1 ms`**. Pass `--recalibrate` (`--recalibrate-hw` / `--recalibrate-model`) to force re-tuning at any time.
- **Endpoints:** OpenAI API at `http://localhost:8080/v1` (`/health`), live metrics & web dashboard at `http://localhost:9393/` (`/metrics`, `/api/stats`).

## Quick Start — Mistral 5 Flash (Native MXFP4 + W8A16 Trunk, up to `4M` Context)

### Hardware & Minimum Host RAM Requirements (`4× 24 GB / 96 GB VRAM+`)

Official `mistralai/NemoChonk-Flash-422B-A24B-Preview` is **240.5 GiB** on disk (no offline conversion needed; **no Engram/N-gram table**): `206.4 GiB` native MXFP4 routed experts + `31.0 GiB` dense trunk (quantized on-the-fly to W8A16 INT8 at load time, `M5_INT8=0` for pure BF16) + unified native **BF16** host-RAM KV cache (`~16.4 GiB` per `1M` tokens).

| Context Target | Flag | Minimum Host RAM | Recommended Host RAM (Zero-Swap) | Storage & Behavior |
| :--- | :--- | :---: | :---: | :--- |
| **Native `1M` Context (Default)** | `--max-ctx 1048576` | **`256 GiB`** | **`320–384 GiB`** | `206.4 GiB` pinned MXFP4 experts + `~16.4 GiB` BF16 KV (`1M`) + `--archive-gib 16..32` RAM archive (`0 B` swap). |
| **Extended `2M–4M` Context (NoPE)** | `--max-ctx 4194304` | **`320 GiB`** | **`384 GiB+`** | `206.4 GiB` pinned MXFP4 experts + `~65.5 GiB` BF16 KV (`4M`) + `MemAvailable` snapshot guard (`0 B` swap). |

- **GPUs:** Any `1..12` NVIDIA GPUs (Ampere `sm_80/86`, Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_120` + forward PTX). PCIe P2P enables GPU0-Hub P2P decode AR and topology-optimal Ring PeerDMA prefill AR automatically; non-P2P rigs fall back cleanly to write-through host-RAM collectives.
- **Measured Performance (4× RTX 3090 P2P, `290 W @ 1590 MHz`, EPYC 16C/32T DDR4):**
  - **Decode:** `104.8–106.3 tok/s` narrative (`max 109.3`), **`122.1–123.3 tok/s`** code (`max 130.7`), **`126.3 tok/s`** @ 90K depth, **`62–93.5 tok/s`** across `1M → 3.99M` (`68.2 tok/s` @ `4.19M`).
  - **Prefill:** **`2,000–2,033 tok/s`** @ 10K, **`2,307 tok/s`** @ 90K (`95%` GPU SM util), **`1,841 tok/s`** @ `1.00M` cold, **`1,110 tok/s`** @ `3.99M` (`4,185,146` tok).

### 1. Download Weights

```bash
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview \
  --local-dir /path/to/models/NemoChonk-Flash-422B-A24B-Preview
```

### 2. Build from Source (or Docker Image)

```bash
# Multi-arch build (default: Ampere sm_80/86, Ada sm_89, Hopper sm_90, Blackwell sm_120 + forward PTX)
cmake -S . -B build_mistral5_flash -DCMAKE_BUILD_TYPE=Release
cmake --build build_mistral5_flash --target qm5flash m5flash_run -j"$(nproc)"
```

Or build the Docker image directly:

```bash
docker build -t qengine-hpc .                       # full multi-arch (80;86;89;90;120 + PTX)
docker build -t qengine-hpc --build-arg CUDA_ARCHS=86 .  # faster RTX 3090-only build
```

### 3. Run the OpenAI + Metrics Server

```bash
# Example: 4x 24 GB GPUs, native 1M context (pass --max-ctx 4194304 for up to 4M), lazy 0-VRAM Pixtral vision, NVMe .m5k disk cache
docker run -d --name qengine-mistral5 --restart unless-stopped \
  --gpus all --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 --init \
  -p 8080:8080 -p 9393:9393 \
  -v /path/to/models:/models:ro \
  -v /path/to/qengine-cache:/cache \
  qengine-hpc \
  python3 server/app.py \
    --host 0.0.0.0 --port 8080 --metrics-host 0.0.0.0 --metrics-port 9393 \
    --devices 0,1,2,3 \
    --model /models/NemoChonk-Flash-422B-A24B-Preview \
    --cache-dir /cache \
    --max-ctx 1048576 --archive-gib 32 --mtp-k 3 \
    --disk-cache /cache/m5_kv --disk-cache-gb 200 --disk-replies-mb 64 --persist-idle 15 \
    --vision 1
```

- **First boot:** Runs Level 1 Hardware Profile (`~3.2 s`) + Level 2 Model Wisdom (`MW_Mistral5_Flash`, `~0.68 s`) automatically and caches both under `/cache/perf_tuner/`; every subsequent boot reloads in **`< 1 ms`**. Pass `--recalibrate` (`--recalibrate-hw` / `--recalibrate-model`) to force re-tuning at any time. See [docs/models/mistral-5-flash.md](docs/models/mistral-5-flash.md) for full tuning flags.
- **Endpoints:** OpenAI API at `http://localhost:8080/v1` (`/health`), live metrics & web dashboard at `http://localhost:9393/` (`/metrics`, `/api/stats`).

## Quick Start — Tencent Hy4 / Hy4.1-Flash (Full-W8A16, up to `4M` Context)

### Hardware & Minimum Host RAM Requirements (`4× 24 GB / 96 GB VRAM+`)

Official `dgaglioni/Hy4.1-Flash-W8A16` is **269 GiB** on disk (Full-W8A16 group-128 + DFly2.1 7-draft speculative drafter + bundled `expert_prior.bin` + original BF16 Engram; `dgaglioni/Hy4.1-Flash-W8A16-EngramINT8` is **211 GiB** with per-row INT8 Engram — auto-detected by the same binary): `140.5 GiB` W8A16 routed experts (`~113.5 GiB` compact cold host arena with static prior) + `118.02 GiB` BF16 Engram (`60.24 GiB` INT8 Engram) + `~10.5 GiB` dense trunk/attention/DFly2.1/SigLIP2 vision + unified **BF16** host-RAM DSA KV cache (`14.25 GiB` per `1M` tokens, or `7.69 GiB` with `HY4_KV_FMT=q8`).

| Engram Mode | Flag | Minimum Host RAM | Recommended Host RAM (Zero-Swap) | Storage & Behavior |
| :--- | :--- | :---: | :---: | :--- |
| **Engram on NVMe (Default)** | `--engram-ram 0` | **`192 GiB`** *(128 GiB w/ `HY4_STATIC_FRAC=0.80`)* | **`256 GiB`** | Fast NVMe required (`EgAsyncPrefetch` overlaps layers 1/11/21/31); keeps routed experts + `1M–4M` host-RAM DSA KV in RAM with `0 B` swap. |
| **Engram in Host RAM (INT8)** | `--engram-ram 1` | **`256 GiB`** | **`256–320 GiB`** | Uses `dgaglioni/Hy4.1-Flash-W8A16-EngramINT8` (`60.24 GiB` INT8 Engram preloaded into RAM via parallel `pread()`, `0` NVMe IOPS during inference, automatic NVMe fallback if `MemAvailable` is short). |
| **Engram in Host RAM (BF16)** | `--engram-ram 1` | **`320 GiB`** | **`384 GiB+`** | Uses `dgaglioni/Hy4.1-Flash-W8A16` (`118.02 GiB` original BF16 Engram preloaded into RAM via parallel `pread()`, `0` NVMe IOPS during inference, `0 B` swap). |

- **GPUs:** Any `1..12` NVIDIA GPUs (Ampere `sm_80/86`, Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_120` + forward PTX; `≥192 GB` uniform VRAM runs `100%` `all_vram` with `0 GiB` host expert RAM). PCIe P2P enables zero-copy-engine SM-posted Hamiltonian Ring prefill collectives and DDR4-loaded P2P/Host-L3 decode collectives automatically; non-P2P rigs fall back cleanly to write-through host-RAM collectives.
- **Measured Performance (4× RTX 3090 P2P, `290 W @ 1590 MHz`, EPYC 16C/32T DDR4):**
  - **Decode:** `93.3–96.0 tok/s` narrative (`max 99.2`), **`120.4–123.1 tok/s`** code (`max 131.5`), **`108.3 tok/s`** median across runs, **`126.2 tok/s`** @ 10K depth, **`162.6 tok/s`** @ 90K depth, `62.3–82.3 tok/s` @ `1.00M–1.25M` (`0 B` swap).
  - **Prefill:** **`2,648 tok/s`** @ 10K (`TTFT 3.91 s`), **`3,341 tok/s`** @ 90K (engine peak **`3,549 tok/s`**), **`2,304 tok/s`** @ `1.00M` cold, **`1,540 tok/s`** @ `1.25M`, **`1,173 tok/s`** @ `2.00M`, **`811 tok/s`** @ `3.99M` (`0 B` swap).

### 1. Download Weights

```bash
# Full-W8A16 with original BF16 Engram (or dgaglioni/Hy4.1-Flash-W8A16-EngramINT8 for 256 GiB RAM hosts)
hf download dgaglioni/Hy4.1-Flash-W8A16 \
  --local-dir /path/to/models/Hy4.1-Flash-W8A16
```

### 2. Build from Source (or Docker Image)

```bash
# Multi-arch build (default: Ampere sm_80/86, Ada sm_89, Hopper sm_90, Blackwell sm_120 + forward PTX)
cmake -S . -B build_hy4 -DCMAKE_BUILD_TYPE=Release
cmake --build build_hy4 --target qhy4 hy4_run qe_hwprobe -j"$(nproc)"
```

Or build the Docker image directly:

```bash
docker build -t qengine-hpc .                       # full multi-arch (80;86;89;90;120 + PTX)
docker build -t qengine-hpc --build-arg CUDA_ARCHS=86 .  # faster RTX 3090-only build
```

### 3. Run the OpenAI + Metrics Server

```bash
# Example: 4x 24 GB GPUs, 1M default context (supports --max-ctx 2M / 4M), NVMe .hy4k disk cache, CPU SigLIP2 vision (0 MiB VRAM)
# Pass --engram-ram 1 on >= 384 GiB RAM hosts (or >= 256 GiB with Hy4.1-Flash-W8A16-EngramINT8) to pin Engram in RAM.
docker run -d --name qengine-hy4 --restart unless-stopped \
  --gpus all --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 --init \
  -p 8080:8080 -p 9393:9393 \
  -v /path/to/models:/models:ro \
  -v /path/to/qengine-cache:/cache \
  qengine-hpc \
  python3 server/app.py \
    --host 0.0.0.0 --port 8080 --metrics-host 0.0.0.0 --metrics-port 9393 \
    --devices 0,1,2,3 \
    --model /models/Hy4.1-Flash-W8A16 \
    --cache-dir /cache \
    --max-ctx 1M --kv-ram ram --archive-gib 32 \
    --disk-cache /cache/hy4_kv --disk-cache-gb 200 --disk-replies-mb 64 --persist-idle 120 \
    --think 1 --reasoning-effort high --thinking-budget 0 \
    --engram-ram 0 --vision 1 --vision-device cpu
```

- **First boot:** Runs Level 1 Hardware Profile (`~3.5 s`) + Level 2 Model Wisdom (`MW_Hy4.1_W8A16`, `~0.8 s`) automatically (calibrating CPU Q8 bandwidth, DDR4-contended decode collectives, topology-optimal SM-posted Hamiltonian prefill ring, `q8_h16` `R=1`/`R=6` crossover, prefill IMMA crossover, and dynamic L3 prefetch cap) and caches both under `/cache/perf_tuner/`; every subsequent boot reloads in **`< 1 ms`**. Pass `--recalibrate` (`--recalibrate-hw` / `--recalibrate-model`) to force re-tuning at any time. See [docs/models/hy4-flash.md](docs/models/hy4-flash.md) for full tuning flags.
- **Endpoints:** OpenAI API at `http://localhost:8080/v1` (`/health`), live metrics & web dashboard at `http://localhost:9393/` (`/metrics`, `/api/stats`).

## Quick Start — Qwen3.8-Flash-Next (W8A16 + INT8 KV, up to `4M` Context)

### Hardware & Minimum Host RAM Requirements (`4× 24 GB / 96 GB VRAM+`)

Official `dgaglioni/Qwen3.8-Flash-Next-W8A16-NGramINT8` is **173 GiB** on disk (native offset-binary `qfn-int8-v2` W8A16 weights + self-contained per-row INT8 PLE n-gram table + 1-layer W8A16 MTP drafter + BF16 27-layer Qwen ViT; zero FP8 and zero FP4 anywhere): `~121.3 GiB` W8A16 routed experts and dense/attention/vision weights + `2.5 GiB` W8A16 MTP drafter + `48.3 GiB` (`51.84 GB`) per-row INT8 PLE n-gram table + pinned host-RAM symmetric per-head **INT8** QSA KV cache (`~14.2 GiB` per `1M` tokens, `~56.7 GiB` at `4M`).

| Engram Mode | Flag | Minimum Host RAM | Recommended Host RAM (Zero-Swap) | Storage & Behavior |
| :--- | :--- | :---: | :---: | :--- |
| **N-Gram on NVMe / Page Cache (Default)** | `--engram-ram 0` | **`128 GiB`** *(192 GiB at `4M` KV)* | **`192–256 GiB`** | Fast NVMe recommended; keeps host-backed W8A16 experts + `1M–4M` pinned INT8 QSA KV in RAM (`0 B` swap). |
| **N-Gram in Host RAM (Opt-In)** | `--engram-ram 1` | **`192 GiB`** *(256 GiB at `4M` KV)* | **`256–320 GiB`** | Preloads the full **`48.3 GiB`** (`51.84 GB`) per-row INT8 PLE n-gram table into pinned host RAM (`0` NVMe IOPS during inference, `0 B` swap). |

- **GPUs:** `1..4` TP NVIDIA GPUs plus `PP` / `PP×TP` scaling up to `16` GPUs (Ampere `sm_80/86`, Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_120` + forward PTX). PCIe P2P enables copy-engine prefill exchanges and optional 1-block BF16x8 P2P decode collectives automatically; non-P2P rigs fall back cleanly to single-flag write-through host-RAM collectives (`FLASH_AR_HOST_FAST=1`) with auto-TP4 under `--kv-ram ram`.
- **Measured Performance (4× RTX 3090 P2P, `320 W` unlocked, EPYC 16C/32T DDR4):**
  - **Decode:** **`228–231 tok/s`** narrative (peak `238.7`), **`313–326 tok/s`** code (peak `333.8`), **`211–219 tok/s`** @ 10K depth, **`211–277 tok/s`** @ 90K depth (`0 B` swap; at `290 W @ 1590 MHz`: `213.6` narrative, `291.9` code, `228.7` @ 90K).
  - **Prefill:** **`5,008–5,017 tok/s`** @ 10K (`TTFT 2.03 s`), **`6,084–6,128 tok/s`** @ 90K (`TTFT 14.69 s`), **`4,060 tok/s`** @ `1.00M`, **`3,402 tok/s`** @ `2.00M`, **`2,670 tok/s`** @ `4.10M` (`0 B` swap).

### 1. Download Weights

```bash
hf download dgaglioni/Qwen3.8-Flash-Next-W8A16-NGramINT8 \
  --local-dir /path/to/models/Qwen3.8-Flash-Next-W8A16
```

### 2. Build from Source (or Docker Image)

```bash
# Multi-arch build (default: Ampere sm_80/86, Ada sm_89, Hopper sm_90, Blackwell sm_120 + forward PTX)
cmake -S . -B build_qfn_w8 -DCMAKE_BUILD_TYPE=Release
cmake --build build_qfn_w8 --target qflash_w8 flash_w8_run qe_hwprobe -j"$(nproc)"
```

Or build the Docker image directly:

```bash
docker build -t qengine-hpc .                       # full multi-arch (80;86;89;90;120 + PTX)
docker build -t qengine-hpc --build-arg CUDA_ARCHS=86 .  # faster RTX 3090-only build
```

### 3. Run the OpenAI + Metrics Server

```bash
# Example: 4x 24 GB GPUs, 1M default context (pass --max-ctx 2M or 4M for dynamic YaRN up to 4M), INT8 streaming RAM KV, lazy 0-VRAM vision
# Pass --engram-ram 1 on >= 256 GiB RAM hosts to pin the 51.84 GB INT8 n-gram table in RAM (0 NVMe IOPS).
docker run -d --name qengine-qfn-w8 --restart unless-stopped \
  --gpus all --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 --init \
  -p 8080:8080 -p 9393:9393 \
  -v /path/to/models:/models:ro \
  -v /path/to/qengine-cache:/cache \
  qengine-hpc \
  python3 server/app.py \
    --host 0.0.0.0 --port 8080 --metrics-host 0.0.0.0 --metrics-port 9393 \
    --devices 0,1,2,3 \
    --model /models/Qwen3.8-Flash-Next-W8A16 \
    --cache-dir /cache \
    --max-ctx 1048576 --kv-ram ram \
    --disk-cache /cache/qfn_kv --disk-cache-gb 200 --disk-replies-mb 64 \
    --engram-ram 0 --vision 1
```

- **First boot:** Runs Level 1 Hardware Profile (`~3–12 s`) + Level 2 Model Wisdom (`MW_QFN3.8_W8A16`, `~0.2 s`) automatically (calibrating zero-spill AVX2 INT16 CPU lane bandwidth, DDR4-contended decode collectives, simultaneous PCIe/VRAM expert balancing, prefill batch/checkpoint cadence, and sparse-indexer crossover) and caches both under `/cache/perf_tuner/`; every subsequent boot reloads in **`< 1 ms`**. Pass `--recalibrate` (`--recalibrate-hw` / `--recalibrate-model`) to force re-tuning at any time. See [docs/models/qwen3.8-flash-next.md](docs/models/qwen3.8-flash-next.md) for full tuning flags.
- **Endpoints:** OpenAI API at `http://localhost:8080/v1` (`/health`), live metrics & web dashboard at `http://localhost:9393/` (`/metrics`, `/api/stats`).

---

## License & Attribution

This project is an independent HPC fork of [`bpx03/QEngine`](https://github.com/bpx03/QEngine), released under the [MIT License](LICENSE). Model weights are distributed by their respective authors under their own licenses.
