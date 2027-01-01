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

> *Quick Start currently covers **DeepSeek-V4.1-Flash-1214**, **Mistral 5 Flash (422B MXFP4)**, and **Tencent Hy4 / Hy4.1-Flash (Full-W8A16)**; other model ports are being promoted sequentially onto this fork.*

### Hardware & Minimum Host RAM Requirements (`4× 24 GB / 96 GB VRAM+`)

Official `deepseek-ai/DeepSeek-V4.1-Flash-1214` is **476 GB** on disk (no offline conversion needed): `268.95 GiB` native MXFP4 routed experts + `183.11 GiB` native FP8 Engram weights + `5.72 GiB` Engram FP8 scales + `~11 GiB` dense/attention/head/vision/DSpark weights.

| Engram Mode | Flag | Minimum Host RAM | Recommended Host RAM (Zero-Swap) | Storage & Behavior |
| :--- | :--- | :---: | :---: | :--- |
| **Engram on NVMe (Default)** | `--engram-ram 0` | **`256 GiB`** | **`320–384 GiB`** | Fast NVMe required (`O_DIRECT` + `io_uring`, `5.72 GiB` FP8 scales preloaded in RAM). `256 GiB` runs in swap-tier mode (`~201 GiB` cold experts); `320–384 GiB` keeps all `268.95 GiB` MXFP4 host copies + `~17 GiB` hot-row `EgRowCache` in RAM (`0 B` swap, zero D2H traffic). |
| **Engram in Host RAM (Opt-In)** | `--engram-ram 1` | **`448–512 GiB`** | **`512–768 GiB`** | Preloads the full **`183.11 GiB`** FP8 Engram tables into host RAM (`0` NVMe IOPS during inference), enforced behind a strict **`24 GiB` `MemAvailable` guard** (auto-falls back to NVMe + `EgRowCache` with `0 B` swap if RAM is insufficient). |

- **GPUs:** `2–4` NVIDIA GPUs (Ampere `sm_80/86`, Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_120` + forward PTX). PCIe P2P enables zero-VRAM SM-posted prefill combine and persistent decode ring collectives automatically; non-P2P rigs fall back cleanly to write-through host-RAM collectives and per-card local CUDA VMM (`1M` default context, up to `4M` dynamic YaRN on both P2P and non-P2P).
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

---

# QEngine

[Quick start](#quick-start) · [Supported models](#supported-models) · [Configuration](#configuration) · [Usage
examples](#usage-examples) · [Documentation](#documentation) · [Buy me a coffee](https://buymeacoffee.com/bpx03)

<p align="center">
  <a href="https://buymeacoffee.com/bpx03"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy me a coffee" height="60"></a>
  <br>
  <sub>Built and tested on one home machine. If QEngine helps you, a coffee keeps it going.</sub>
  <br><br>
  <sub><b>🏆 Hall of Fame</b>: thank you to everyone who supports QEngine<br>
  Hazelhof, bolhaskutya, Predictor Andrzej (also known as Jensen Huang and Sam Altman), HenryK, paul, voidwalker, cristianflorett, eddietheengineer, Jun, L2892, shaxs, zhanmu-tw and an anonymous supporter</sub>
</p>

QEngine runs large language models on your own NVIDIA cards (RTX 3000, 4000 and 5000 series), on Linux and Windows.

<p align="center">
  <a href="https://youtu.be/p_ROGwewRIw"><img src="docs/img/film-mistral-vs-glimmer.jpg" alt="Video: Mistral 5 Nano and Muse Glimmer 1.5 on one, two and three RTX 3090" width="640"></a>
  <br>
  <sub><b><a href="https://youtu.be/p_ROGwewRIw">Watch it run</a></b> (2:26): Mistral 5 Nano and Muse Glimmer 1.5 build a pagoda garden from the same prompt,<br>
  on one, two and three RTX 3090. Which one would you choose?</sub>
</p>

**Models by the cards they need:**

- **One 24 GB card:** [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) (also on 8 to 16 GB, slower), [Muse Glimmer
  1.5](docs/models/muse-glimmer-1.5.md), [Mistral 5 Nano](docs/models/mistral-5-nano.md#one-card) (with 64 GB of RAM, Linux)
  and [Inkling-2-Mini](docs/models/inkling-2-mini.md)
- **Two 24 GB cards:** [Qwen3.8-27B](docs/models/qwen3.8-27b.md) and [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md) ([W8A16 + INT8 N-gram](docs/flash-next-int8.md))
- **Three 24 GB cards:** [DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md), [GLM-5.3-Flash](docs/models/glm-5.3-flash.md)
  and [gpt-oss-120B](docs/models/gpt-oss-120b.md)
- **Three to four 24 GB cards (or 1–12 GPUs):** [Tencent Hy4 / Hy4.1-Flash](docs/models/hy4-flash.md) and
  [Mistral 5 Flash](docs/models/mistral-5-flash.md) (Linux, local Docker or source build)

Speeds, memory and download sizes are under [Supported models](#supported-models).

**What you get:**

- **Fast on one card:** about 490 tokens per second on code with Qwen4-35B-A3B on a single RTX 3090
- **OpenAI and Anthropic APIs,** with streaming, tool calls and, on most models, structured output
- **Automatic setup:** context, number of conversations and memory use are fitted to the cards, the links between them
  and the free memory
- **Several conversations at once,** with a prompt cache and idle conversations kept in RAM
- **Speculative decoding** on every model
- **Long context,** up to 1M tokens on most models
- **Image input** on five models, **video input** on one (Muse Glimmer 1.5) and **steering vectors** on seven
- **Windows installer** with a chat page and model downloads

The [feature matrix](docs/features.md) lists what each model supports. The current release is 2.7.0
([release notes](https://github.com/bpx03/QEngine/releases)).

## Quick start

This example runs Qwen4-35B-A3B on one 24 GB card, such as an RTX 3090 or 4090. Cards with 8 to 16 GB run the same
model with the same steps, at lower speed.

Requirements:

- 32 GB of RAM (64 GB recommended)
- 60 GB of free disk space
- an NVIDIA [driver](https://www.nvidia.com/en-us/drivers/) with CUDA 13.1 or newer; `nvidia-smi` shows the version in
  its top lines

### Windows

1. Download and run the
   [installer](https://github.com/bpx03/QEngine/releases/download/v2.7.0/QEngine-2.7.0-win-x64-setup.exe). It is not
   signed. If Windows shows a warning, select "More info", then "Run anyway".
2. Open QEngine from the desktop and download the recommended model on the Models page.
3. Open the Chat page and send a message. The first reply takes longer, because the model has to load.

See the [Windows guide](docs/windows.md) for the other pages of the panel.

### Linux with Docker

<a id="2a-run-with-docker"></a>Install Docker and the [NVIDIA Container
Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Then configure
Docker for it and check that the card is visible in a container:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all ubuntu nvidia-smi
```

If Docker reports "permission denied", run the `docker` commands with `sudo`.

Create a folder for QEngine on a drive with enough space and run all following commands in it. Download the model
(46 GB); on Ubuntu and Debian, run `sudo apt install python3-venv` first:

```bash
python3 -m venv qe-env
qe-env/bin/pip install huggingface_hub
qe-env/bin/hf download bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine \
  --exclude "qengine-assets/*" --local-dir models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine
```

The download is larger than the card's memory, because a 21 GB lookup table and the least used parts of the model stay
in RAM. The excluded folder is only needed to [convert models](docs/convert.md).

Start the server:

```bash
docker run -d --name qengine --restart unless-stopped \
  --gpus all --ipc=host --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 -p 127.0.0.1:9393:9393 \
  -v "$PWD/models:/app/models:ro" -v qengine-cache:/root/.cache/qengine \
  -e QE_MODEL=/app/models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine \
  ghcr.io/bpx03/qengine:latest
```

On Fedora and RHEL, add `--security-opt label=disable` after `docker run`.

Follow the log with `docker logs -f qengine` (Ctrl+C closes it). The server is ready when the log shows
`[server] ready`. The first start takes longer than later ones:
it also downloads a 0.8 GB draft model that speeds up decoding.

Send a request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-qengine",
  "messages": [{"role": "user", "content": "Write a haiku about PCIe."}]
}'
```

The reply is in `content`, the model's reasoning in `reasoning_content`. For a chat interface in the browser, see
[Chat and coding applications](#chat-and-coding-applications).

The container starts again after a reboot. Use `docker stop qengine` to free the card and `docker start qengine` to
start it again. To update, run `docker pull ghcr.io/bpx03/qengine:latest`, remove the container with
`docker rm -f qengine` and repeat the `docker run` command. The [Docker page](docs/docker.md) covers the other
options, image tags and Compose.

### Linux from source

<a id="2b-or-build-from-source"></a>Install the [build requirements](docs/build.md#requirements) and download the
model as above. In the same folder, run:

```bash
git clone https://github.com/bpx03/QEngine
cmake -S QEngine -B QEngine/build -G Ninja
cmake --build QEngine/build --target qflash_q35
source qe-env/bin/activate
pip install -r QEngine/requirements.txt
QEngine/server/run.sh 8080 --model "$PWD/models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine"
```

`qflash_q35` is the engine for Qwen4-35B-A3B. See [Build from source](docs/build.md) for the other models.

## Supported models

<a id="models"></a><a id="which-model-for-my-cards"></a>

| Model | Requirements | Download | Text / code, tok/s |
|---|---|---:|---:|
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1 × 24 GB (8-16 GB: slower) | 46 GB | 298 / 487 |
| [Inkling-2-Mini](docs/models/inkling-2-mini.md) | 1 × 24 GB, RTX 3000 only | 20 GB | 162 / 223 |
| [Muse Glimmer 1.5](docs/models/muse-glimmer-1.5.md) | 1 × 24 GB, or 2-3 × 16 GB and more; RTX 4000 and 5000 untested | 17.8 GB | 160 / 288 (2 cards: 243 / 411, 3 cards: 339 / 590) |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) | 2-3 × 24 GB (1: experimental) | 19.5 GB | 275 / 524 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md) | 2 or more × 24 GB, 140 GB RAM recommended | 129 GB | 315 / 480 |
| [Qwen3.8-Flash-Next W8A16](docs/flash-next-int8.md) | 2–4 × 24 GB (or 2–16 GPUs), 192–340 GB RAM (Linux) | 173 GB | 203 / 261 (4 cards, no P2P, 1M ctx) |
| [gpt-oss-120B](docs/models/gpt-oss-120b.md) | 3 × 24 GB, RTX 3000 (4000 untested) | 65 GB | 301 / 301 |
| [GLM-5.3-Flash](docs/models/glm-5.3-flash.md) | 3 × 24 GB, 192 GB RAM | 186 GB | 110 / 92 |
| [DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md) | 3 × 24 GB (not RTX 5000), 170 GB free RAM | 344 GB | 96 / 123 |
| [Tencent Hy4 / Hy4.1-Flash](docs/models/hy4-flash.md) | 2-12 × 24 GB (4 × 24 GB + 192 GB RAM sweet spot) | 227-269 GB | 96 / 123 (4 cards, P2P) |
| [Mistral 5 Nano](docs/models/mistral-5-nano.md) | 3 × 24 GB, or [2](docs/models/mistral-5-nano.md#two-cards) × 24 GB, or [1](docs/models/mistral-5-nano.md#one-card) × 24 GB with 64 GB RAM (Linux), or, experimental, [4](docs/models/mistral-5-nano.md#four-cards) × 16 GB; RTX 5000 only seen with 4 cards, RTX 4000 untested | 59 GB | 535 / 671 (2 cards: 333 / 379, 1 card: 151 / 151) |
| [Mistral 5 Flash](docs/models/mistral-5-flash.md) | 1–12 GPUs (tested on 4 × 24 GB), ~225 GB RAM | 241 GB | 86 / 107 (4 cards, MTP k=3; 1.2K tok/s prefill) |

Decode speed of a single conversation, measured on RTX 3090 cards: one card for the first three models, three cards
for the others. See [Benchmarks](docs/benchmarks.md) for prompt speed, quality and method.

The rows of Mistral 5 Nano and Muse Glimmer 1.5 are from December 24, 2026 (2.7). On Mistral 5 Nano a short message in a
conversation of 200,000 tokens gets its first token after 0.07 seconds (3 cards; [more numbers](docs/models/mistral-5-nano.md#long-conversations)).

Each model page has the download command, the limits and the settings of that model. Windows supports Qwen4-35B-A3B,
Qwen3.8-27B, Qwen3.8-Flash-Next, Mistral 5 Nano (two cards or more) and, as an experiment, Muse Glimmer 1.5; the other models need Linux.

Results from other hardware are collected in
[Discussions](https://github.com/bpx03/QEngine/discussions/categories/benchmarks). Contributions are welcome.

## Configuration

<a id="settings"></a><a id="main-settings"></a>The defaults are fitted to the machine at startup, so no configuration
is required. On Windows, the basic settings are on the Settings page of the panel.

Settings have one of two forms: `NAME=value` is an environment variable, `--name value` is a server option. With
Docker, variables go before the image name with `-e`, and options go at the end. This example allows at most four
conversations at once, limits the RAM for idle conversations to 16 GB and turns thinking off:

```bash
docker rm -f qengine
docker run -d --name qengine --restart unless-stopped \
  --gpus all --ipc=host --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 -p 127.0.0.1:9393:9393 \
  -v "$PWD/models:/app/models:ro" -v qengine-cache:/root/.cache/qengine \
  -e QE_MODEL=/app/models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine \
  -e QE_MAX_SEQS=4 -e QE_KV_ARCHIVE_GB=16 \
  ghcr.io/bpx03/qengine:latest --think 0
```

A container keeps the settings it was created with, so every change needs `docker rm -f qengine` first. The models and
the cache volume are not affected.

From source, variables go in front of the command:

```bash
QE_MAX_SEQS=4 QE_KV_ARCHIVE_GB=16 QEngine/server/run.sh 8080 \
  --model "$PWD/models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine" --think 0
```

The most common settings:

| Purpose | Setting | Default |
|---|---|---|
| **Basics** | | |
| Model | `QE_MODEL=/app/models/NAME` (source: `--model DIR`) | Qwen3.8-27B if unset |
| GPUs | `QE_DEVICES=0,2` | all cards |
| Port | `-p 127.0.0.1:9000:8080` (source: `run.sh 9000`) | 8080 |
| Access from other computers | `-p 8080:8080` (source: `--host 0.0.0.0`) | this computer only |
| **Memory** | | |
| Context per conversation | `--max-ctx 128K` | 256K on most models, if it fits |
| Conversations at once | `QE_MAX_SEQS=4` | 8 to 32, fewer on small cards |
| RAM for idle conversations, in GB | `QE_KV_ARCHIVE_GB=16` | grows with the machine's RAM (about 50 to 140 on 256 GB), less with little RAM |
| Conversations on disk | `--disk-cache /kv-cache` ([example](#keep-conversations-across-restarts)) | off |
| KV cache bits | `QE_KV_BITS=4` (more context in VRAM) | 8 |
| Free VRAM for a display | `FLASH_EC_MARGIN_MB=2048` (Qwen3.8-27B, Mistral 5 Nano: `QE_RESERVE_GB=3`) | 256 MB (Qwen3.8-27B: 1.5 GB; Mistral 5 Nano: 0.75 GiB, 1.25 on a display card) |
| **Replies** | | |
| Thinking | `--think 0` | on |
| Reasoning effort | `--reasoning-effort low` | set by the model |
| Sampling, if the request sends none | `--temperature 0.6 --top-p 0.95` | set by the model |
| Image input | `--vision 1` | off (Muse Glimmer 1.5: on, videos too) |
| **Multiple GPUs** | | |
| Transfer path between cards | `QE_COMM=p2p`, `ce` (copy engine) or `host` | chosen at startup |

`QE_KV_BITS` applies to the Qwen models only, `--disk-cache` to the Qwen models, Hy4 / Hy4.1-Flash and Mistral 5 Flash,
and `QE_COMM`, the display reserve and `--vision 1` to the Qwen models and Mistral 5 Nano (with `--vision 1` also on
Hy4 / Hy4.1-Flash and Mistral 5 Flash). On Muse Glimmer 1.5, `GLIMMER_POOL_GB` limits the card memory for conversations. A setting
the loaded model does not support is reported in the log and ignored. If `QE_MAX_SEQS` is too high for the model or
the card, the server uses a number that fits and logs a warning. The `[server] ready` line shows the context and the
number of conversations in use.

See [Advanced settings](docs/advanced.md) for the full list.

## Usage examples

With Docker, examples that change the start command need `docker rm -f qengine` first.

### Chat and coding applications

<a id="connect-your-apps"></a>Any application that supports a custom OpenAI endpoint works with QEngine:

| | Linux | Windows |
|---|---|---|
| Base URL | `http://127.0.0.1:8080/v1` | `http://127.0.0.1:9292/v1` |
| API key | any value | any value |

For a chat interface in the browser, start [Open WebUI](https://github.com/open-webui/open-webui) and open
`http://127.0.0.1:3000`:

```bash
docker run -d --name open-webui --network host -v open-webui:/app/backend/data \
  -e HOST=127.0.0.1 -e PORT=3000 \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 -e OPENAI_API_KEY=none \
  ghcr.io/open-webui/open-webui:main
```

Claude Code connects through the Anthropic API:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=dummy CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
```

See [Clients](docs/clients.md) for model names and for switching models with llama-swap.

### Monitoring

The dashboard at `http://127.0.0.1:9393` shows speed, conversations and GPU use. Prometheus metrics are available at
`/metrics` on the same port.

### Access from other computers

With Docker, replace `-p 127.0.0.1:8080:8080` with `-p 8080:8080`. From source, add `--host 0.0.0.0`. Clients then use
`http://ADDRESS:8080/v1`, where `ADDRESS` is the address printed by `hostname -I` on the server.

The server does not check API keys. Expose the port only on a trusted network, or put an authenticating proxy in
front.

### Image input

Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.8-Flash-Next, Hy4 / Hy4.1-Flash, Mistral 5 Nano and Mistral 5 Flash accept images.
With Docker, use the image `ghcr.io/bpx03/qengine:vision` (or build locally with `docker build -t qengine .` for Hy4
and Mistral 5 Flash) and add `--vision 1` at the end of the command. From source, add `--vision 1`. On
Windows, PyTorch has to be [installed separately](docs/windows.md#images). Muse Glimmer 1.5 accepts images too and needs
none of this: image input is on, in every Docker image and on Windows.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-qengine",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/bpx03/QEngine/main/docs/img/qengine.jpg"}}]}]
}'
```

Local files are sent as `data:image/jpeg;base64,...` in the `url` field.

Muse Glimmer 1.5 also reads videos, without their sound: see [how to send one](docs/api.md#videos).

### Long context

`--max-ctx 1M` raises the limit to about one million tokens per conversation:

| Model | Requirements for 1M |
|---|---|
| Qwen4-35B-A3B | 2 × 24 GB |
| Qwen3.8-27B | 3 × 24 GB |
| Qwen3.8-Flash-Next | 2 or 3 × 24 GB and `FLASH_KV=ram` |
| Muse Glimmer 1.5 | 1 × 24 GB |
| DeepSeek-V4.1-Flash | 3 × 24 GB |
| Mistral 5 Nano | 3 × 24 GB: about 750K with a desktop on one card, about 1.04M without, the full 1,048,576 with `M5_KV=ram`; 2 × 24 GB: 974,848; 1 × 24 GB: about 1,007,616 |
| Mistral 5 Flash | 3–4 × 24 GB + ~225 GB RAM: full 1,048,576 native context (unified host KV + lazy line cache; explicit `--max-ctx` up to 4M) |

The two Qwen3.8 models are extended beyond their trained length, which can lower quality on short prompts as well. For
long documents with these models, start a separate server. See
[Context up to 1M tokens](docs/advanced.md#context-up-to-1m-tokens-yarn-opt-in).

### Keep conversations across restarts

Idle conversations are kept in RAM and are lost when the server stops. The Qwen models, Hy4 / Hy4.1-Flash and Mistral 5
Flash can also store them on disk.
With Docker, add `-v "$PWD/kv-cache:/kv-cache"` before the image name and `--disk-cache /kv-cache` at the end (add
`--disk-replies-mb 64` to also persist generated reply token IDs across restarts). From
source, add `--disk-cache DIR`. The cache uses up to 200 GB; `--disk-cache-gb` sets another limit. See [Disk
cache](docs/advanced.md#disk-cache).

### Multiple GPUs

QEngine uses all cards by default. `QE_DEVICES=0,1` selects specific ones. Inkling-2-Mini runs on one card unless
`QE_DEVICES` names two. See [Recipes by card count](docs/hardware.md#recipes-by-card-count).

GPU P2P lets the cards exchange data directly instead of through host RAM, which speeds up long prompts. On GeForce
cards it requires a patched Linux driver. P2P is detected at startup and needs no setting. Without it, all
models work, some of them slower; only Inkling-2-Mini on more than one card and the `--lsa` option of Qwen3.8-27B
need it. See
[With and without GPU P2P](docs/hardware.md#with-and-without-gpu-p2p).

### Steering vectors

<a id="activation-steering"></a>A steering vector changes one trait of the model's replies, such as tone or language,
without a change to the prompt. All models support them except Qwen4-35B-A3B and gpt-oss-120B.

QEngine includes one vector for Qwen3.8-Flash-Next, which makes the model refuse far fewer requests. It is off by
default, and the user is responsible for the output.

| | Docker | From source |
|---|---|---|
| Included vector | `-e QE_STEERING=1` | `QE_STEER=vectors/refusal_projection.gguf` |
| Own vectors | `-v /path/to/vectors:/vectors:ro -e QE_STEERING=NAME` | `QE_STEER_DIR=/path/to/vectors QE_STEER_DEFAULT=NAME` |

From source, relative paths start in the QEngine folder. Each vector consists of a `.gguf` file and a `.json` file
that describes it. A request selects a vector with `"steering": "NAME"` or turns steering off with
`"steering": false`. See [Activation steering](docs/advanced.md#activation-steering) for the file format.

### Custom models

<a id="bring-your-own-model"></a>`tools/qengine_convert.py` converts fine-tunes and LoRA adapters of Qwen4-35B-A3B,
and imports 4-bit exports of the Qwen models. See [Bring your own model](docs/convert.md).

## Troubleshooting

<a id="troubleshooting-and-faq"></a><a id="if-something-goes-wrong"></a>The log (`docker logs qengine`) names the
cause of most problems.

| Problem | Solution |
|---|---|
| Docker does not find the GPU | Install and configure the NVIDIA Container Toolkit, then restart Docker. |
| `model not found at ...` | Start the container in the folder that contains `models`, and check `QE_MODEL`. |
| The desktop stutters | Set `FLASH_EC_MARGIN_MB=2048`, or `QE_RESERVE_GB=3` for Qwen3.8-27B; Mistral 5 Nano: `QE_RESERVE_GB=0.8,2,0.8`; Muse Glimmer 1.5: a smaller `GLIMMER_POOL_GB`. |
| The reply contains only reasoning, or an agent stops early | Raise `max_tokens` in the client, or add `--thinking-budget 4096`. |

See [Troubleshooting](docs/advanced.md#troubleshooting) for more cases. To report a problem, open an
[issue](https://github.com/bpx03/QEngine/issues) and attach the log.

## Documentation

- <a id="hardware-and-interconnect"></a><a id="3-recipes-by-card-count"></a><a id="host-memory-flash-next"></a>[Hardware](docs/hardware.md): tested cards, small cards, P2P, host memory
- [Docker](docs/docker.md), [Windows](docs/windows.md), [Build from source](docs/build.md)
- [Clients](docs/clients.md): model names, Claude Code, llama-swap
- <a id="api"></a>[API](docs/api.md): endpoints, tool calls, thinking, images
- <a id="conversations-at-once-dynamic-slots"></a>[Conversations at once](docs/api.md#conversations-at-once-dynamic-slots): dynamic slots
- [Advanced settings](docs/advanced.md): all settings and the troubleshooting table
- <a id="feature-matrix"></a>[Feature matrix](docs/features.md): support by model
- <a id="benchmarks"></a>[Benchmarks](docs/benchmarks.md): speed, quality and method
- <a id="dflash2-block-drafter-27b-on-when-it-fits"></a>[DFlash2 drafter](docs/models/qwen3.8-27b.md#dflash2-block-drafter-27b-on-when-it-fits) for Qwen3.8-27B
- [Checkpoint formats](docs/formats.md): file layouts
- <a id="changelog"></a>[Releases](https://github.com/bpx03/QEngine/releases): changes by version

## Contributors

I build QEngine on one home machine, but not alone. These people wrote code that is in the engine:

<table>
  <tr>
    <td align="center" valign="top" width="25%"><a href="https://github.com/lh2892"><img src="https://github.com/lh2892.png?size=144" width="72" height="72" alt="lh2892" title="lh2892"></a><br><a href="https://github.com/lh2892"><b>lh2892</b></a><br><sub>the 6-bit n-gram table (<a href="https://github.com/bpx03/QEngine/pull/56">#56</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/noonghunna"><img src="https://github.com/noonghunna.png?size=144" width="72" height="72" alt="noonghunna" title="noonghunna"></a><br><a href="https://github.com/noonghunna"><b>noonghunna</b></a><br><sub>the converter for AutoRound exports of Qwen4-35B-A3B (<a href="https://github.com/bpx03/QEngine/pull/76">#76</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/jorgermp"><img src="https://github.com/jorgermp.png?size=144" width="72" height="72" alt="jorgermp" title="jorgermp"></a><br><a href="https://github.com/jorgermp"><b>jorgermp</b></a><br><sub>GLM-5.3-Flash on four cards (<a href="https://github.com/bpx03/QEngine/pull/43">#43</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/Hazelhof"><img src="https://github.com/Hazelhof.png?size=144" width="72" height="72" alt="Hazelhof" title="Hazelhof"></a><br><a href="https://github.com/Hazelhof"><b>Hazelhof</b></a><br><sub>DeepSeek's context in 3.6x less memory (<a href="https://github.com/bpx03/QEngine/pull/194">#194</a>), Flash-Next's draft limit (<a href="https://github.com/bpx03/QEngine/pull/166">#166</a>)</sub></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%"><a href="https://github.com/Berberian007"><img src="https://github.com/Berberian007.png?size=144" width="72" height="72" alt="Berberian007" title="Berberian007"></a><br><a href="https://github.com/Berberian007"><b>Berberian007</b></a><br><sub>more W4A16 exports in the Flash-Next converter (<a href="https://github.com/bpx03/QEngine/pull/23">#23</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/aarisr"><img src="https://github.com/aarisr.png?size=144" width="72" height="72" alt="aarisr" title="aarisr"></a><br><a href="https://github.com/aarisr"><b>aarisr</b></a><br><sub>a fix in the NaN diagnostics (<a href="https://github.com/bpx03/QEngine/pull/45">#45</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/liqlos"><img src="https://github.com/liqlos.png?size=144" width="72" height="72" alt="liqlos" title="liqlos"></a><br><a href="https://github.com/liqlos"><b>liqlos</b></a><br><sub>lookup drafts on pipeline stages (<a href="https://github.com/bpx03/QEngine/pull/124">#124</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/zhanmu-tw"><img src="https://github.com/zhanmu-tw.png?size=144" width="72" height="72" alt="zhanmu-tw" title="zhanmu-tw"></a><br><a href="https://github.com/zhanmu-tw"><b>zhanmu-tw</b></a><br><sub>dashboard statistics that can be selected and copied (<a href="https://github.com/bpx03/QEngine/pull/143">#143</a>)</sub></td>
  </tr>
</table>

And these people made it better with bug reports, ideas and tests, often on hardware I do not own:

<a href="https://github.com/paulp83"><img src="https://github.com/paulp83.png?size=96" width="48" height="48" alt="paulp83" title="paulp83"></a>
<a href="https://github.com/eddietheengineer"><img src="https://github.com/eddietheengineer.png?size=96" width="48" height="48" alt="eddietheengineer" title="eddietheengineer"></a>
<a href="https://github.com/henrykrinkle01"><img src="https://github.com/henrykrinkle01.png?size=96" width="48" height="48" alt="henrykrinkle01" title="henrykrinkle01"></a>
<a href="https://github.com/scrugo-labs"><img src="https://github.com/scrugo-labs.png?size=96" width="48" height="48" alt="scrugo-labs" title="scrugo-labs"></a>
<a href="https://github.com/cristianflorett"><img src="https://github.com/cristianflorett.png?size=96" width="48" height="48" alt="cristianflorett" title="cristianflorett"></a>
<a href="https://github.com/tvhdc"><img src="https://github.com/tvhdc.png?size=96" width="48" height="48" alt="tvhdc" title="tvhdc"></a>
<a href="https://github.com/chimpera"><img src="https://github.com/chimpera.png?size=96" width="48" height="48" alt="chimpera" title="chimpera"></a>
<a href="https://github.com/FurudeErika"><img src="https://github.com/FurudeErika.png?size=96" width="48" height="48" alt="FurudeErika" title="FurudeErika"></a>
<a href="https://github.com/dgaglioni"><img src="https://github.com/dgaglioni.png?size=96" width="48" height="48" alt="dgaglioni" title="dgaglioni"></a>
<a href="https://github.com/gbinka"><img src="https://github.com/gbinka.png?size=96" width="48" height="48" alt="gbinka" title="gbinka"></a>
<a href="https://github.com/pancakeseo"><img src="https://github.com/pancakeseo.png?size=96" width="48" height="48" alt="pancakeseo" title="pancakeseo"></a>
<a href="https://github.com/andrew-d"><img src="https://github.com/andrew-d.png?size=96" width="48" height="48" alt="andrew-d" title="andrew-d"></a>
<a href="https://github.com/turnavies"><img src="https://github.com/turnavies.png?size=96" width="48" height="48" alt="turnavies" title="turnavies"></a>
<a href="https://github.com/fricwalter"><img src="https://github.com/fricwalter.png?size=96" width="48" height="48" alt="fricwalter" title="fricwalter"></a>
<a href="https://github.com/MistyMoonR"><img src="https://github.com/MistyMoonR.png?size=96" width="48" height="48" alt="MistyMoonR" title="MistyMoonR"></a>
<a href="https://github.com/mdxl"><img src="https://github.com/mdxl.png?size=96" width="48" height="48" alt="mdxl" title="mdxl"></a>
<a href="https://github.com/spirkaa"><img src="https://github.com/spirkaa.png?size=96" width="48" height="48" alt="spirkaa" title="spirkaa"></a>
<a href="https://github.com/NasonZ"><img src="https://github.com/NasonZ.png?size=96" width="48" height="48" alt="NasonZ" title="NasonZ"></a>
<a href="https://github.com/rboliver70"><img src="https://github.com/rboliver70.png?size=96" width="48" height="48" alt="rboliver70" title="rboliver70"></a>
<a href="https://github.com/phuongncn"><img src="https://github.com/phuongncn.png?size=96" width="48" height="48" alt="phuongncn" title="phuongncn"></a>
<a href="https://github.com/neilitalia"><img src="https://github.com/neilitalia.png?size=96" width="48" height="48" alt="neilitalia" title="neilitalia"></a>
<a href="https://github.com/JanTren"><img src="https://github.com/JanTren.png?size=96" width="48" height="48" alt="JanTren" title="JanTren"></a>
<a href="https://github.com/pewu78"><img src="https://github.com/pewu78.png?size=96" width="48" height="48" alt="pewu78" title="pewu78"></a>
<a href="https://github.com/hshamilt"><img src="https://github.com/hshamilt.png?size=96" width="48" height="48" alt="hshamilt" title="hshamilt"></a>
<a href="https://github.com/wannagoxuf"><img src="https://github.com/wannagoxuf.png?size=96" width="48" height="48" alt="wannagoxuf" title="wannagoxuf"></a>
<a href="https://github.com/ben0112"><img src="https://github.com/ben0112.png?size=96" width="48" height="48" alt="ben0112" title="ben0112"></a>
<a href="https://github.com/3dh-de"><img src="https://github.com/3dh-de.png?size=96" width="48" height="48" alt="3dh-de" title="3dh-de"></a>

Thank you also to [club-3090](https://github.com/noonghunna/club-3090): around noonghunna's project a great community has grown,
on GitHub and on Discord, and its benchmark and quality tests are part of my own release tests.

Who did what is in [docs/contributors.md](docs/contributors.md). If your work is in the engine and your name is missing,
please open an [issue](https://github.com/bpx03/QEngine/issues).

## Contributing

Bug reports, benchmark results and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) describes what a pull
request needs, and [AGENTS.md](AGENTS.md) maps the source code.

## Support

<p align="center"><a href="https://buymeacoffee.com/bpx03"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy me a coffee" height="50"></a></p>

QEngine is built and tested on one machine at home, and every release goes through long benchmark, quality and
stress runs before it ships. If it saves you money or lets you run something you couldn't before, you can
[buy me a coffee](https://buymeacoffee.com/bpx03). Most of it goes into tokens for the AI agents that help me
write, review and test the code, the rest into power, and disks and memory for new models. Bug reports and benchmark results from your own hardware help just as much.

## License

QEngine is released under the [MIT License](LICENSE). Versions up to 1.3.5.7 were released under the PolyForm
Noncommercial License 1.0.0. Model weights are distributed by their authors under their own licenses. The included
[steering vector](docs/advanced.md#included-vector-flash-next) is covered by the license of its model.

The software is provided "as is", without warranty of any kind. The author is not liable for damage, data loss or
incorrect model output. Results on other hardware may differ from the published ones.
