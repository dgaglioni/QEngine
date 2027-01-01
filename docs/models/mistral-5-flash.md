# Mistral 5 Flash

Back to the [README](../../README.md). Settings for every model: [common settings](../advanced.md#common-settings).

**Mistral 5 Flash** runs Mistral's official checkpoint
[mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) directly
as published (240.5 GiB SafeTensors, no offline conversion): a 422B-parameter / 24B-active sparse MoE with 40 recurrent
GDP layers, 13 sparse DSA NoPE MQA attention layers (`max_position_embeddings = 1,048,576`, extended up to `4,194,304`),
37 MoE layers (512 routed MXFP4 experts, top-10 + shared expert), 15 dense FFNs, 1-layer MoE MTP drafter, 30-layer
Pixtral vision encoder, and a native **1M context** (verified `13/13` up to **4M**).

## How it runs

- **Two-Layer Performance Tuner (`Hardware_Profiler` L1 + `MW_Mistral5_Flash` L2):**
  - Automatically profiles CPU/L3/DRAM, GPU HBM/BF16, PCIe H2D, P2P mesh, and NVMe once (`~3.9 s` cold, `< 1 ms` cached
    reload) while strictly respecting active GPU power/clock caps.
  - Level 2 `MW_Mistral5_Flash` (`src/models/mistral5_flash/m5flash_wisdom*.{h,cuh}`) derives optimal prefill chunk
    (`16384` / `8192` / `4096`), DDR4-contended decode AllReduce transport (GPU0-Hub P2P vs. pinned host RAM),
    topology-optimal Hamiltonian Ring PeerDMA prefill order (`0-1-3-2` / `0-2-1-3`), SM-capped `k_moe_relayout_n`
    blocks, heterogeneous `M5_TP_GROUPS` weights, CPU lane thread count & spin budget (`0 µs` on shared P+E cores),
    adaptive hybrid CPU+GPU prefill crossover, online Huber-RLS `M5_DF_OPT=2` drafter priors, and KV placement.
  - CLI/env controls: `--recalibrate`, `--recalibrate-hw`, `--recalibrate-model`, `--no-perf-tuner`,
    `--perf-cache-dir` (or `QE_PERF_TUNER=0`, `QE_RECALIBRATE*`, `QE_PERF_CACHE_DIR`).
- **Engine (`src/models/mistral5_flash/`):**
  - **Multi-GPU & P2P:** Arbitrary **`1..12` GPU tensor parallelism** (including odd counts like `TP=3` and asymmetric
    splits via `M5_TP_GROUPS`), dynamic CUDA VMM expert caching (zero `-lcuda` stub link dependency), verified all-pairs
    P2P probe with mid-way rollback, GPU0-Hub P2P decode AllReduce (`M5_DECODE_COMM=p2p|host`), and zero-copy-engine
    topology-ordered Ring PeerDMA prefill AllReduce (`M5_PF_COMM=p2p|host`).
  - **Long-Context Prefill & `4M` Unified KV:** Single-call whole-prompt prefill when alone in service (eliminating
    multi-chunk `lend/unlend` thrashing while keeping live progress and abort per internal `16K` chunk), upfront batched
    THP `kv_fit()`, Tensor-Core `2tile R64 N768 U2` packed-`uint2` (`LDS.64`) CTA-interleaved symmetric INT8-144B
    indexer scoring (`M5_IK_I8=1`, `KL ~ 1e-8` vs. BF16, `0` CTA-slice fallbacks), adaptive lazy tiered 4-way
    set-associative **`512K` VRAM line cache** (`M5_KV_LCACHE=524288`, `0 B` extra VRAM below `256K`, protected by a
    `>= 2,560` expert-slot floor), chunkwise-32 parallel TF32/FP32 GDP prefill (`M5_GDP_CHUNK=1`), 4-split
    Tensor-Core MQA prefill with contiguous line-cache bypass, and closed-loop adaptive hybrid CPU+GPU tail-expert
    prefill (`M5_PF_HYBRID=1`, double-buffered async `pf_lat_cpu[2]`).
  - **Decode, MTP & Cache Scheduling:** Pre-warmed CUDA graphs (`T=1..4` + MTP), windowed MTP attention over the last
    2,048 VRAM-ring rows (`M5_MTP_WIN=1`), online Huber-RLS marginal-cost draft pruning (`M5_DF_OPT=2`), host-side
    4-gram prompt-lookup drafting (`M5_LOOKUP=1`), DualEMA expert residency with true **`M5_MTP_FLOOR=256`** lower-pool
    pinning (immune to `lend()` shrink and prefill count flooding), always-parallel `pool_run()` expert uploads, bounded
    synchronous post-prefill refill (`M5_ADMIT_PF_SYNC=512`) + overlapped async decode free-slot refill
    (`M5_ADMIT_FREE=256`), and hard `MemAvailable` snapshot OOM guard + `250 ms` busy-debounced pausable `.m5k` disk
    cache writer (`kv_disk.h`).
  - **Portable CPU Cold-Expert Lane (`tier_lane.cpp`):** Compiled strictly with `-O3 -mtune=generic` (`0` unauthorized
    baseline AVX instructions), per-function `__attribute__((target(...)))` runtime CPUID dispatch across AVX-512 VNNI,
    integer AVX2 `vpmaddwd` (15-bit signed INT16 activations, avoiding Intel AVX-512/FP turbo downclocking), and exact
    scalar fallback (`M5_CPU_ISA=auto|avx512|avx2|scalar`), using column-major zero-skipping `W2` tiles (`M5_W2_COL=1`,
    0 extra bytes) sustaining `133–143 GB/s` effective DRAM+L3 bandwidth.
- **Precision:**
  - **Routed MoE experts (206.4 GiB):** 100% native **MXFP4** (unpacked lossless into BF16 Tensor Cores on GPU; lossless
    15-bit signed INT16 activations on CPU, `M5_CPU_FP32=1` for FP32 reference).
  - **Dense trunk projections (31.0 GiB):** Quantized on-the-fly at load (~1.8 s on 4 GPUs) from BF16 → **W8A16 INT8**
    (group size 128, BF16 scales, FP32 accumulation; `M5_INT8=1` default, `M5_INT8=0` pure native BF16 trunk).
  - **K/V cache rows (ring, 4-way line cache, overflow, unified host RAM):** **100% native `BF16`** (never FP8).
  - **Indexer keys (`ik`):** Per-128-dim symmetric INT8 (`144 B/row`, `M5_IK_I8=1`, 7-bit mantissa = `16×` finer than
    Mistral 5's native trained FP8 E4M3 indexer, `KL ~ 1e-8`; `M5_IK_I8=0` for BF16).
  - **Routers, norms, embeddings, GDP state, and Pixtral vision:** Native **BF16 / FP32**.
- **Server (`server/m5flash_engine.py`):** Plugs directly into QEngine's unified server (`server/app.py`), sharing
  `server/formats/tekken.py` (zero `mistral_common` dependency), `server/formats/mistral.py` (v15 Tekken format,
  `reasoning_effort` `low`/`medium`/`high`/`max`, tool calling with broken-argument mending, structured JSON output,
  thinking budgets), `server/features/vision_mistral.py` (lazy 0-VRAM on-demand Pixtral via `vram_lend`), OpenAI
  `/v1/chat/completions`, Anthropic `/v1/messages`, `:9393` live dashboard, and TP-independent RAM + NVMe `.m5k`
  conversation archiving.

## Hardware requirements

- **GPUs:** Any `1..12` NVIDIA GPUs (Ampere `sm_80;86`, Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_120` + forward PTX).
  On 4× 24 GB (96 GB VRAM), ~34.5% of routed experts stay hot-cached in VRAM (`~6,614` slots/GPU at 8K, `~5,960` at
  98K, `~3,464` at `4.19M`); scales down to 1–3 cards and up to 12× 24–96 GB cards.
- **Host RAM:** **`256 GiB` minimum** (`320–384 GiB` recommended for zero-swap `1M–4M` operation: `206.4 GiB` pinned
  MXFP4 routed experts + `~16.4 GiB` unified BF16 KV per `1M` tokens + `--archive-gib`). Multi-socket systems
  automatically interleave host arenas via NUMA (`M5_NUMA_INTERLEAVE=1`).
- **GPU P2P is optional:** Probed and data-integrity-verified automatically at startup; falls back cleanly to
  write-through host-RAM collectives without P2P (`M5_NOP2P=1` forces host-RAM).

## Docker

```bash
# Download official checkpoint (240.5 GiB, no conversion needed)
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir models/NemoChonk-Flash-422B-A24B-Preview

# Build the QEngine image (add --build-arg CUDA_ARCHS=86 for RTX 3090 only, or --build-arg VISION=0 for text-only)
docker build -t qengine --build-arg REVISION=$(git rev-parse HEAD) .

# Run with standard QEngine mounts, lazy 0-VRAM vision, and persistent NVMe disk cache
# (pass --max-ctx 4194304 for extended 4M context on >= 320 GiB RAM hosts)
docker run -d --name qengine --restart unless-stopped \
  --gpus all --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 --init \
  -p 127.0.0.1:8080:8080 -p 127.0.0.1:9393:9393 \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/kv-cache:/kv-cache" \
  -v qengine-cache:/root/.cache/qengine \
  -e QE_MODEL=/app/models/NemoChonk-Flash-422B-A24B-Preview \
  qengine --vision 1 --archive-gib 32 --mtp-k 3 \
  --disk-cache /kv-cache --disk-cache-gb 200 --disk-replies-mb 64 --persist-idle 15
```

- Omit `--disk-cache ...` (and its `-v "$PWD/kv-cache:/kv-cache"` mount) if you only want in-RAM conversation archiving.
  `--disk-replies-mb` is off by default (`0`); passing e.g. `64` asynchronously persists generated reply token IDs so
  multi-turn conversations reproduce exact BPE splits and hit `.m5k` disk archives after a restart.
- Pass `-e QE_GPUS=0,1,2` (or `QE_DEVICES`) to pick specific cards; for multi-socket NUMA servers add
  `--cap-add=SYS_NICE` so automatic `mbind(MPOL_INTERLEAVE)` succeeds without warning. On SELinux hosts add
  `--security-opt label=disable`.

## Build and start from source

```bash
# Multi-arch build (default: sm_80;86;89;90;120 + PTX, CPU_TUNE=generic)
cmake -S . -B build_mistral5_flash -DCMAKE_BUILD_TYPE=Release
cmake --build build_mistral5_flash --target m5flash_run qm5flash -j"$(nproc)"
# Or via helper script:
bash src/models/mistral5_flash/build.sh

# Start unified QEngine server (OpenAI + Anthropic + :9393 dashboard + lazy vision + RAM/NVMe archive)
server/run.sh 8080 --model "$PWD/models/NemoChonk-Flash-422B-A24B-Preview" \
  --vision 1 --archive-gib 32 --mtp-k 3 \
  --disk-cache "$PWD/kv-cache" --disk-cache-gb 200 --disk-replies-mb 64 --persist-idle 15
```

## Measured performance (4× RTX 3090 P2P, `290 W @ 1590 MHz`, EPYC 16C/32T DDR4)

- **Live unified server (`bench.sh`, `T=0.6, top_p=0.95, top_k=20, min_p=0.0`, `0 MiB` swap, `-24 MiB` VRAM delta):**
  - **Narrative decode** (`n=5`, 1,000 tok): **`104.8–106.3 decode_TPS`** (`max 109.3`, TTFT `610–624 ms`)
  - **Code decode** (`n=5`): **`122.1–123.3 decode_TPS`** (`max 130.7`, engine median `125.0 tok/s`)
  - **Prefill-10K** (`n=3`, cache-busted fresh haystack): **`2,000.3–2,032.9 tok/s`** (`CV 0.1–1.1%`, TTFT `4.94 s`)
  - **Prefill-90K** (`90,002` fresh tokens): **`2,307.4 tok/s`** (`95.0%` GPU SM util, engine peak **`2,318.1 tok/s`**,
    TTFT `39.0 s`), **decode @ 90K depth: `126.3 tok/s`**
- **Extended `1.00M → 3.99M` long-context needle verification (`--max-ctx 4194304`, `--reasoning-effort medium`, `0 MB` swap across all 13 checkpoints, `RECLAIM OK` restoring `4,194,304 → 8,192` positions & `3,464 → 6,585` expert slots/GPU):**
  - **Score:** **`13/13 PASS` (`78/78` = `100.0%` unique needles across `Start`, `25%`, `50%`, `1M`, `75%`, `Tail`; `26/26` random codes; `13/13` math/comparison; `0.0` repetition)**
  - **Throughput:**
    - `1.00M` (`1,050,510` cold): **`1,840.8 tok/s`** prefill · **`79.8 tok/s`** decode
    - `1.50M` (`1,571,180`): **`1,441.0 tok/s`** prefill · **`93.5 tok/s`** decode
    - `2.00M` (`2,096,114`): **`1,313.6 tok/s`** prefill · **`78.4 tok/s`** decode
    - `3.00M` (`3,144,801`): **`1,261.5 tok/s`** prefill · **`79.4 tok/s`** decode
    - `3.99M` (`4,185,146`): **`1,109.7 tok/s`** prefill (`1,118.6` engine) · **`68.2 tok/s`** decode (`68.9` engine)
- **Numerical & behavioral parity:**
  - Wave 6B/6C INT8-144B indexer & `512K` 4-way line cache parity at `2.50M` context: `KL = 1.46e-8`–`8.07e-8`, `5/5`
    exact top-5 match, `0` CTA-slice fallbacks; `0` slot/byte mismatches under `M5_CHECK_POOL=1` across VMM grow/shrink;
    `0` NaN/Inf across all layers.
  - Full quality suite (150 scenarios, 392 requests, 0 server errors, 0 verify alerts): **129/150 pass@1 (86.0%) /
    137/150 pass@3 (91.3%)** (`instructfollow-15` 15/15, `bugfind-15` 15/15, `reasonmath-15` 14/15 pass@1 & 15/15
    pass@3).

## Key settings

| Setting | Default | Purpose |
|---|---|---|
| `--recalibrate` / `--no-perf-tuner` | auto | Control L1 `Hardware_Profiler` + L2 `MW_Mistral5_Flash` calibration (`--recalibrate-hw`, `--recalibrate-model`, `--perf-cache-dir`) |
| `M5_INT8` | `1` | Load-time W8A16 INT8 dense trunk (`0` = pure native BF16 trunk) |
| `M5_IK_I8` | `1` | Per-128-dim symmetric INT8-144B indexer keys + `2tile R64 N768 U2` IMMA scorer (`KL ~ 1e-8`; `0` = BF16) |
| `M5_KV_LCACHE` | `524288` | Adaptive lazy 4-way set-associative VRAM KV line cache cap (`0 B` extra VRAM `<=256K`, `>=2,560` expert-slot floor) |
| `M5_DECODE_COMM` / `M5_PF_COMM` | `auto` | Collective transport (`auto` = L2-calibrated GPU0-Hub P2P decode AR & Ring PeerDMA prefill AR, or `p2p` / `host`) |
| `M5_PF_HYBRID` | `1` | Closed-loop adaptive hybrid CPU+GPU tail-expert prefill (`0` = GPU-only prefill) |
| `M5_MTP_FLOOR` | `256` | True lower-pool VRAM slot floor for MTP drafter `L36` (clamped `<= ns/6`, immune to `lend()` & prefill flood) |
| `M5_ADMIT_PF_SYNC` / `M5_ADMIT_FREE` | `512` / `256` | Bounded sync post-prefill refill + overlapped async decode free-slot refill (`0` = unlimited) |
| `M5_W2_COL` | `1` | Column-major zero-skipping `W2` expert tiles (`0` extra bytes, `133–143 GB/s` CPU lane BW; `0` = row-major) |
| `M5_GDP_CHUNK` | `1` | Chunkwise-32 parallel TF32/FP32 GDP prefill for `T >= 256` (`0` decode VRAM; `0` = serial scan) |
| `M5_MTP_WIN` | `1` | Windowed MTP attention over last 2,048 VRAM-ring rows (zero indexer/fill; `0` = full DSA indexer) |
| `M5_LOOKUP` | `1` | Host-side 4-gram prompt-lookup drafting for greedy decode (`M5_LK_MIN=6`, `M5_LK_HI=12`, `M5_LK_MAX=3`; `0` = off) |
| `M5_DF_OPT` | `2` | Adaptive MTP draft depth (`2` = online Huber-RLS marginal-cost pruning seeded by L2, `1` = static, `0` = fixed) |
| `--no-mtp` / `--mtp-k` | `3` | Disable or cap MTP speculative draft depth (`0..3`) |
| `--cpu-lane auto\|0\|1` / `--no-cpu-lane` | `auto` | CPU cold-expert lane (`0` = GPU PCIe UVA fallback; auto disables on all-VRAM or pre-AVX2) |
| `M5_CPU_ISA` | `auto` | CPU lane ISA dispatch: `auto`, `avx512`, `avx2`, or `scalar` (`0` unauthorized baseline AVX) |
| `M5_CPU_FP32` | `0` | `1` = FP32 AVX2 reference math in CPU lane (default `0` = lossless 15-bit INT16 `vpmaddwd`) |
| `--cpu-threads` / `M5_CPU_THREADS` | `0` | CPU lane worker threads (`0` = L1/L2 topology-aware auto: cgroup, SMT dedup, L3 striping, P+E split) |
| `M5_TP_GROUPS` | auto | Comma-separated heterogeneous GPU expert-column weights (e.g. `4,4,2,2`; auto-derived by L2 on asymmetric rigs) |
| `M5_NOP2P` | `0` | `1` = disable GPU P2P and force host-RAM collectives |
| `--kv-ram auto\|ram\|vram` | `auto` | KV placement (`auto`/`ram` = unified host BF16 KV + lazy line cache; `vram` = VMM VRAM) |
| `--archive-gib` / `QE_KV_ARCHIVE_GB` | `32` | Host RAM LRU budget (GiB) for idle conversation KV+GDP archives (`M5_RAM_FLOOR_GIB=8` hard OOM guard) |
| `--disk-cache` / `--disk-cache-gb` | off | Persistent TP-independent `.m5k` NVMe conversation cache (busy-debounced `250 ms` pausable writer) |
| `--disk-replies-mb` / `QE_DISK_REPLIES_MB` | `0` (off) | Opt-in async disk persistence of generated reply token IDs (MB cap, e.g. `64`) |
| `M5_CHECK_POOL` | `0` | Opt-in VRAM expert-pool integrity auditor (`1` = sampled bytes, `2` = full) |
| `M5_CPU_VERIFY` | `0` | Opt-in CPU-vs-GPU numerical verification of cold-expert jobs |
