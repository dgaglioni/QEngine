#!/usr/bin/env python3
"""Deep Synthetic X-Ray Diagnostic Suite v2.0 for DeepSeek-V4.1-Flash (libqdsv4.so).

Comprehensive hardware, kernel, routing, roofline, timeline, and behavioral diagnostic
suite tailored to DeepSeek-V4.1-Flash-1214:
  - 40 layers (CSA2 4-source sparse attention with packed 4-bit KV, 2-layer FP8 Engram at
    L1/L14, 384-expert/top-6 native OCP MXFP4 MoE, FP8 E4M3 32x32 UE8M0 dense trunk,
    3-stage DSpark speculative drafter, multi-row INT16 AVX2/AVX-512/scalar CPU lane,
    auto-detected L3 prefetch, dynamic FP4 VMM tier, and P2P/non-P2P multi-GPU splits).

Probes:
  A - Startup hardware, L3, P2P, VRAM, power/clock safety gate & live parity (CPU_VERIFY + SWAPCHK)
  B - Isolated forced-R verify-pass OLS regression (R=1..6 @ 1K, R=1,3,6 @ 10K, frozen tier)
  C - Live zero-reload frozen-tier knob A/B sweeps (F8_MMA, L3_MB cap, EARLYMR, BARTOUCH, DF_OPT)
  D - Per-domain decode, 40-layer breakdown, CPU worker stragglers, DSpark calibration & output audit
  E - Context-depth scaling (1K..90K), 10K cliff, full DSV4_PPROF=1/2 micro-phases, link overlap,
      host-lag bubbles, MHIST row-bins & BLASLOG lazy-load stall audit
  F - Deep GPU micro-profilers (DPROF + DRPROF + HPROF + EGPROF + QE_LEDGER Roofline/Floor-Gap
      ROI Ledger + %globaltimer barrier-anchored X2/X5 rank skew + Perfetto GPU stamp timeline)
  G - Side-by-side DSpark vs Plain flight recorder on 5 natural prompts + greedy token divergence
      & degeneration audit + Perfetto Chrome Trace JSON export + step_by_step_report.md
  H - MoE Routing Dynamics & Belady Optimal Cache Oracle (DSV4_FUTREC: router entropy, Gini,
      dead experts, working-set growth, Actual vs Static vs LRU vs LFU vs Belady ceiling,
      pending-admission lag, predictor recall & speculative cold-expert tax)
  I - Deep Behavioral & Numerical Health Probe (DSV4_XRAY_BEH=1: target logit Shannon entropy
      H(p), top-1 prob & top1-top2 margin split by accepted vs rejected draft rows + 40-layer
      post-FFN residual-stream RMS, peak abs_max & NaN/Inf sentinel + Perfetto uncertainty tracks)

Offline Modes (Zero GPU):
  --parse-only --out <dir>              Re-parse logs/traces/stamps/futrec/ledger/telemetry
  --diff <base_dir> <cand_dir> --out <d> Run-to-run A/B comparison & regression gate (xray_diff.md)
  --self-test                           Run full synthetic verification of all v2.0 analyzers
"""

import argparse
import collections
import ctypes
import heapq
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


XRAY_VERSION = "2.1.0"
NL = 40
NE = 384
TOPK = 6
EXPERT_BYTES_FP4 = 18_800_640.0        # Exact DSV4.1-Flash MXFP4 expert: 3*5120*2304 * 17/32 = 18.80 MB
SHARED_EXPERT_BYTES_FP8 = 36_495_360.0 # Exact DSV4.1-Flash FP8 shared expert: 3*5120*2304 * 33/32 = 36.50 MB
ATTN_SPLIT_BYTES_PER_LAYER = 77_850_000.0  # wq_b + wo_a FP8 split across NC GPUs (~77.9 MB/layer)
ATTN_OWNER_BYTES_PER_LAYER = 20_500_000.0  # wq_a + wkv + wo_b + indexer FP8 on owner GPU (~20.5 MB/layer)
HEAD_BYTES_R1 = 5120 * 129280 * 2.0    # BF16 LM head (~1.32 GB split across GPUs)
DRAFT_PASS_BYTES = 180_000_000.0       # 3-stage INT8 DSpark draft block + window

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_CANDIDATES = [
    Path(os.environ["QENGINE_DIR"]) if os.environ.get("QENGINE_DIR") else None,
    SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) >= 2 and (SCRIPT_DIR.parents[1] / "src" / "models" / "dsv4").is_dir() else None,
    Path("/src"),
    Path("/app"),
    Path("/opt/qengine_dsv4.1_1214"),
    Path("/opt/qengine"),
]

# Reference GPU HBM bandwidth (GB/s) and FP16/BF16 Tensor-Core TFLOPS for Roofline modeling
GPU_SPEC_TABLE = [
    ("RTX 3090", 936.0, 142.0),
    ("RTX 4090", 1008.0, 330.0),
    ("RTX 5090", 1792.0, 419.0),
    ("RTX PRO 6000", 1792.0, 503.0),
    ("RTX 6000 Ada", 960.0, 364.0),
    ("A100", 2039.0, 312.0),
    ("H100", 3350.0, 989.0),
    ("H200", 4800.0, 989.0),
    ("L40S", 864.0, 362.0),
    ("B200", 8000.0, 2250.0),
]


def discover_lib_and_profile(qengine_arg: str, lib_arg: str, profile_arg: str, cache_arg: str) -> Tuple[Path, Optional[Path], Path]:
    roots: List[Path] = []
    if qengine_arg:
        roots.append(Path(qengine_arg))
    for cand in DEFAULT_REPO_CANDIDATES:
        if cand is not None and cand not in roots:
            roots.append(cand)

    lib_path: Optional[Path] = Path(lib_arg) if lib_arg else None
    if lib_path is None:
        for r in roots:
            for sub in ("build_dsv4/libqdsv4.so", "build/libqdsv4.so"):
                p = r / sub
                if p.is_file():
                    lib_path = p
                    break
            if lib_path is not None:
                break
    if lib_path is None:
        lib_path = (roots[0] if roots else Path("/opt/qengine_dsv4.1_1214")) / "build_dsv4" / "libqdsv4.so"

    prof_path: Optional[Path] = Path(profile_arg) if profile_arg else None
    if prof_path is None:
        for r in roots:
            for sub in ("data/dsv4/expert_profile_1214.txt", "data/dsv4/expert_profile_maya_s.txt"):
                p = r / sub
                if p.is_file():
                    prof_path = p
                    break
            if prof_path is not None:
                break

    if cache_arg:
        cache_dir = Path(cache_arg)
    else:
        base = lib_path.parents[1] if len(lib_path.parents) >= 2 else Path("/tmp")
        cache_dir = base / ".cache_dsv4"
    return lib_path, prof_path, cache_dir


# Realistic domain prompts (DeepSeek-V4.1 chat format, thinking closed for clean throughput probes)
DOMAIN_SEEDS = {
    "narrative": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Chapter One: The Observatory at the Edge of the Salt Flats.\n"
        "For thirty years the mirrors of the high-altitude array had tracked faint radio pulses "
        "drifting across the southern meridian. Every evening at dusk, Elena climbed the iron "
        "staircase to the dome catwalk, checked the cryogenic pressure gauges, and logged the "
        "barometric drift in a leather notebook whose margins were crowded with pencil sketches "
        "of interference fringes. Tonight the wind carried dust from the dry basin, humming "
        "against the tension cables while the backup generator idled beneath the concrete pier. "
        "Continue this detailed story with vivid physical descriptions and dialogue."
        "<｜Assistant｜></think>"
    ),
    "python_code": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Write a production-grade Python module implementing an asynchronous lock-free ring "
        "buffer, a sliding-window rate limiter with token-bucket burst smoothing, and a "
        "deterministic binary frame codec with CRC32C checksums, type annotations, and unit tests."
        "<｜Assistant｜></think>"
    ),
    "math_reasoning": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Solve the following multi-step mathematics problem rigorously, showing every algebraic "
        "identity, inequality bound, and verification step:\n"
        "Let a_n be a sequence of positive real numbers satisfying a_{n+1} = a_n + 1 / (a_n^2) "
        "with a_1 = 1. Determine the exact asymptotic expansion of a_n as n -> infinity up to "
        "o(n^{-2/3}), prove strict upper and lower sandwich bounds for all n >= 1, and evaluate "
        "the convergence of sum_{n=1}^{infty} (a_{n+1}^3 - a_n^3 - 3) / n."
        "<｜Assistant｜></think>"
    ),
    "repetitive_json": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Generate a structured JSON inventory log of 40 compute nodes following this exact schema, "
        "preserving key ordering and incrementing hostnames, PCIe bus IDs, thermal telemetry, "
        "and ECC counters consistently:\n"
        '{"cluster":"epyc-nv-01","schema_version":4,"nodes":[\n'
        '  {"id":"node-0001","rack":"R01","slot":1,"pcie_gen":4,"lanes":16,"temp_c":42.5,"ecc_sbe":0,"ecc_dbe":0,"status":"healthy"},\n'
        '  {"id":"node-0002","rack":"R01","slot":2,"pcie_gen":4,"lanes":16,"temp_c":43.1,"ecc_sbe":0,"ecc_dbe":0,"status":"healthy"},\n'
        "<｜Assistant｜></think>"
    ),
}

NATURAL_PROMPTS = {
    "natural_story": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Write an original, atmospheric opening scene set in a misty harbor town in 1923 where a "
        "retired cartographer discovers an unsigned brass astrolabe locked inside a tide-worn sea chest. "
        "Include sensory details, internal thoughts, and an unexpected knock at the workshop door."
        "<｜Assistant｜></think>"
    ),
    "natural_code": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Implement a thread-safe LRU cache in Python with O(1) get/put, per-entry TTL expiration, "
        "explicit memory-byte capacity tracking, and a stats() method returning hit rate and eviction count. "
        "Do not use functools.lru_cache."
        "<｜Assistant｜></think>"
    ),
    "natural_math": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Prove that there are infinitely many primes congruent to 3 modulo 4, then explain clearly why the "
        "exact same elementary proof fails for primes congruent to 1 modulo 4 and what quadratic reciprocity "
        "fact fixes it."
        "<｜Assistant｜></think>"
    ),
}

LONG_CTX_PARAGRAPHS = [
    (
        "Section {idx}: Distributed Memory Hierarchy and PCIe Peer-to-Peer Coherency.\n"
        "In multi-GPU pipeline and tensor-parallel inference over PCIe Gen4 switches, the critical path alternates "
        "between FP8 dense projections, sparse MXFP4 mixture-of-experts dispatch, conditional Engram memory lookups, "
        "and cross-card peer exchanges. When cold experts reside in pinned host DRAM and hot experts sit in VRAM "
        "fragment slots, every cache miss triggers an AVX2/AVX-512 host lane matvec across physical CCDs while "
        "hot experts run on Ampere BF16 Tensor Cores. Tracking per-layer cold rates, CPU lane stragglers, and "
        "Engram IOPS is essential to expose hidden stalls.\n"
    ),
    (
        "def analyze_layer_trace_{idx}(records: list[dict], threshold_us: float = 120.0) -> dict:\n"
        "    totals = {{'route': 0.0, 'lane': 0.0, 'engram': 0.0, 'hot': 0.0, 'cold': 0.0}}\n"
        "    outliers = []\n"
        "    for rec in records:\n"
        "        for k in totals:\n"
        "            totals[k] += float(rec.get(k, 0.0))\n"
        "        if rec.get('lane', 0.0) > threshold_us:\n"
        "            outliers.append((rec['layer'], rec['lane'], rec.get('cold', 0)))\n"
        "    return {{'section': {idx}, 'totals': totals, 'outliers': outliers}}\n\n"
    ),
    (
        '{{"record_id": {idx}, "subsystem": "dsv4_csa2_engram", "depth_tokens": {depth}, '
        '"evictions": {ev}, "dram_bw_gbs": 135.4, "l3_effective_mib": 160, "notes": '
        '"verify MXFP4 fragment slot residency, packed 4-bit KV, and io_uring Engram prefetch"}}\n'
    ),
]


# ============================================================================
# Section 1: Math helpers & Hardware Safety / Telemetry Sidecar
# ============================================================================

def median_val(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s)
    return s[m // 2] if m % 2 == 1 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def percentile_val(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[idx]


def ols_linear_fit(xs: List[float], ys: List[float]) -> Tuple[float, float, float]:
    n = len(xs)
    if n < 2:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return my, 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    return intercept, slope, r2


def gini_coeff(counts: List[float]) -> float:
    vals = sorted(max(0.0, float(x)) for x in counts)
    n = len(vals)
    tot = sum(vals)
    if n <= 1 or tot <= 1e-12:
        return 0.0
    num = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(vals))
    return num / (n * tot)


def lookup_gpu_specs(gpu_name: str) -> Tuple[float, float]:
    """Return approximate (HBM GB/s, FP16/BF16 Tensor TFLOPS) for roofline modeling."""
    up = gpu_name.upper()
    for pat, bw, tflops in GPU_SPEC_TABLE:
        if pat.upper() in up:
            return bw, tflops
    return 936.0, 142.0


def query_nvidia_smi_snapshot() -> List[Dict[str, Any]]:
    """Zero-CUDA-context GPU telemetry snapshot via nvidia-smi."""
    fields = [
        "index", "name", "persistence_mode", "power.draw", "power.limit",
        "clocks.gr", "clocks.mem", "temperature.gpu", "utilization.gpu",
        "utilization.memory", "pcie.link.gen.current", "pcie.link.width.current",
        "clocks_event_reasons.active",
    ]
    cmd = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5)
    except Exception:
        # Older drivers use clocks_throttle_reasons.active instead of clocks_event_reasons.active
        fields[-1] = "clocks_throttle_reasons.active"
        cmd[1] = f"--query-gpu={','.join(fields)}"
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5)
        except Exception:
            return []
    rows = []
    for ln in out.strip().splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 12:
            continue
        def ffloat(s: str) -> float:
            try:
                return float(s)
            except Exception:
                return 0.0
        def fint(s: str) -> int:
            try:
                return int(float(s))
            except Exception:
                return 0
        rows.append({
            "idx": fint(parts[0]),
            "name": parts[1],
            "pm": parts[2],
            "pwr_w": ffloat(parts[3]),
            "pl_w": ffloat(parts[4]),
            "clk_gr": ffloat(parts[5]),
            "clk_mem": ffloat(parts[6]),
            "temp_c": ffloat(parts[7]),
            "util_gpu": ffloat(parts[8]),
            "util_mem": ffloat(parts[9]),
            "pcie_gen": fint(parts[10]),
            "pcie_width": fint(parts[11]),
            "throttle_mask": parts[12] if len(parts) > 12 else "0x0",
        })
    return rows


def read_host_mem_mb() -> Tuple[float, float]:
    """Return (mem_avail_mb, swap_used_mb) from /proc/meminfo."""
    try:
        mi: Dict[str, int] = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            p = ln.split()
            if len(p) >= 2:
                mi[p[0].rstrip(":")] = int(p[1])
        avail = mi.get("MemAvailable", 0) / 1024.0
        swap_used = (mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024.0
        return round(avail, 1), round(max(0.0, swap_used), 1)
    except Exception:
        return 0.0, 0.0


def verify_gpu_safety_preflight(max_power_w: float, max_clock_mhz: float) -> Tuple[bool, str, List[Dict[str, Any]]]:
    """Enforce mandatory hardware safety pre-flight before ANY GPU workload starts."""
    snaps = query_nvidia_smi_snapshot()
    if not snaps:
        return False, "nvidia-smi returned no GPUs (cannot verify power/clock caps)", []
    errs = []
    for g in snaps:
        if g["pm"].lower() not in ("enabled", "on"):
            errs.append(f"GPU {g['idx']} persistence_mode={g['pm']} (expected Enabled)")
        if g["pl_w"] <= 0.0 or g["pl_w"] > max_power_w + 0.5:
            errs.append(f"GPU {g['idx']} power.limit={g['pl_w']:.1f}W > {max_power_w:.1f}W")
        if g["clk_gr"] > max_clock_mhz + 15.0:
            errs.append(f"GPU {g['idx']} clocks.gr={g['clk_gr']:.0f}MHz > {max_clock_mhz:.0f}MHz")
    if errs:
        return False, "; ".join(errs), snaps
    return True, f"VERIFIED {len(snaps)} GPUs: Persistence=Enabled, PL<={max_power_w:.0f}W, Clk<={max_clock_mhz:.0f}MHz", snaps


class GpuTelemetryMonitor:
    """Zero-CUDA-context background GPU & host memory telemetry sidecar (NVSentinel / throttLL-eM style)."""

    def __init__(self, out_path: Path, interval_s: float = 0.5):
        self.out_path = out_path
        self.interval_s = max(0.2, interval_s)
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None
        self.phase_tag = "idle"
        self.samples = 0

    def start(self):
        self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=3.0)

    def _loop(self):
        t0 = time.monotonic()
        with open(self.out_path, "w") as fp:
            while not self._stop.is_set():
                gpus = query_nvidia_smi_snapshot()
                avail_mb, swap_mb = read_host_mem_mb()
                if gpus:
                    rec = {
                        "t_s": round(time.monotonic() - t0, 3),
                        "phase": self.phase_tag,
                        "mem_avail_mb": avail_mb,
                        "swap_used_mb": swap_mb,
                        "gpus": gpus,
                    }
                    fp.write(json.dumps(rec) + "\n")
                    fp.flush()
                    self.samples += 1
                self._stop.wait(self.interval_s)


def parse_hw_telemetry(jsonl_path: Path, max_power_w: float = 290.0, max_clock_mhz: float = 1600.0) -> Optional[Dict[str, Any]]:
    """Aggregate hw_telemetry.jsonl into per-GPU power/clock/thermal/PCIe/throttle stats."""
    if not jsonl_path.is_file():
        return None
    per_gpu: Dict[int, Dict[str, Any]] = {}
    swap_max_mb = 0.0
    mem_avail_min_mb = 1e18
    total_pwr_samples: List[float] = []
    n_samples = 0
    for ln in jsonl_path.read_text(errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        n_samples += 1
        swap_max_mb = max(swap_max_mb, float(rec.get("swap_used_mb", 0.0)))
        am = float(rec.get("mem_avail_mb", 0.0))
        if am > 0:
            mem_avail_min_mb = min(mem_avail_min_mb, am)
        tot_p = 0.0
        for g in rec.get("gpus", []):
            idx = int(g["idx"])
            st = per_gpu.setdefault(idx, {
                "name": g.get("name", "GPU"),
                "pwr": [], "pl": [], "clk_gr": [], "clk_mem": [], "temp": [],
                "util_gpu": [], "util_mem": [], "pcie_gen": [], "pcie_width": [],
                "pwr_throttle_n": 0, "therm_throttle_n": 0, "clk_viol_n": 0, "pl_viol_n": 0,
            })
            pw = float(g.get("pwr_w", 0.0))
            pl = float(g.get("pl_w", 0.0))
            ck = float(g.get("clk_gr", 0.0))
            tot_p += pw
            st["pwr"].append(pw)
            st["pl"].append(pl)
            st["clk_gr"].append(ck)
            st["clk_mem"].append(float(g.get("clk_mem", 0.0)))
            st["temp"].append(float(g.get("temp_c", 0.0)))
            st["util_gpu"].append(float(g.get("util_gpu", 0.0)))
            st["util_mem"].append(float(g.get("util_mem", 0.0)))
            st["pcie_gen"].append(int(g.get("pcie_gen", 0)))
            st["pcie_width"].append(int(g.get("pcie_width", 0)))
            if ck > max_clock_mhz + 15.0:
                st["clk_viol_n"] += 1
            if pl > max_power_w + 0.5:
                st["pl_viol_n"] += 1
            tm = str(g.get("throttle_mask", "0x0")).strip()
            try:
                mask = int(tm, 16) if tm.startswith("0x") else int(tm)
            except Exception:
                mask = 0
            # NVML clocksThrottleReason: 0x4=SwPowerCap, 0x20=SwThermalSlowdown, 0x40=HwThermalSlowdown, 0x80=HwPowerBrake
            if mask & (0x04 | 0x80):
                st["pwr_throttle_n"] += 1
            if mask & (0x20 | 0x40):
                st["therm_throttle_n"] += 1
        if tot_p > 0:
            total_pwr_samples.append(tot_p)

    if n_samples == 0:
        return None
    gpu_summary = {}
    for idx in sorted(per_gpu):
        st = per_gpu[idx]
        active_gens = [x for x in st["pcie_gen"] if x > 0]
        active_widths = [x for x in st["pcie_width"] if x > 0]
        busy_gens = [g for g, u in zip(st["pcie_gen"], st["util_gpu"]) if u >= 60.0 and g > 0]
        max_gen = max(active_gens) if active_gens else 0
        busy_low_n = sum(1 for g in busy_gens if g < max_gen)
        busy_low_pct = round(100.0 * busy_low_n / max(1, len(busy_gens)), 1) if busy_gens else 0.0
        gpu_summary[str(idx)] = {
            "name": st["name"],
            "pwr_med_w": round(median_val(st["pwr"]), 1),
            "pwr_p95_w": round(percentile_val(st["pwr"], 0.95), 1),
            "pwr_max_w": round(max(st["pwr"]), 1),
            "pl_max_w": round(max(st["pl"]), 1),
            "clk_gr_med_mhz": round(median_val(st["clk_gr"]), 0),
            "clk_gr_max_mhz": round(max(st["clk_gr"]), 0),
            "temp_med_c": round(median_val(st["temp"]), 1),
            "temp_max_c": round(max(st["temp"]), 1),
            "util_gpu_med_pct": round(median_val(st["util_gpu"]), 1),
            "util_mem_med_pct": round(median_val(st["util_mem"]), 1),
            "pcie_gen_busy_min": min(busy_gens) if busy_gens else (min(active_gens) if active_gens else 0),
            "pcie_gen_busy_low_pct": busy_low_pct,
            "pcie_gen_max": max_gen,
            "pcie_width_min": min(active_widths) if active_widths else 0,
            "pwr_throttle_pct": round(100.0 * st["pwr_throttle_n"] / max(1, len(st["pwr"])), 1),
            "therm_throttle_pct": round(100.0 * st["therm_throttle_n"] / max(1, len(st["pwr"])), 1),
            "clk_viol_n": st["clk_viol_n"],
            "pl_viol_n": st["pl_viol_n"],
        }
    return {
        "samples": n_samples,
        "swap_max_mb": round(swap_max_mb, 1),
        "mem_avail_min_mb": round(mem_avail_min_mb, 1) if mem_avail_min_mb < 1e17 else 0.0,
        "total_gpu_pwr_med_w": round(median_val(total_pwr_samples), 1),
        "total_gpu_pwr_p95_w": round(percentile_val(total_pwr_samples, 0.95), 1),
        "total_gpu_pwr_max_w": round(max(total_pwr_samples), 1) if total_pwr_samples else 0.0,
        "gpus": gpu_summary,
    }


# ============================================================================
# Section 2: Tokenizer, C-API Binding & Token Generation + Behavioral Audit
# ============================================================================

def load_tokenizer(model_dir: Path):
    tok_json = model_dir / "tokenizer.json"
    from tokenizers import Tokenizer  # type: ignore

    tok = Tokenizer.from_file(str(tok_json))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tok.decode(ids, skip_special_tokens=False)
    return enc, dec


def build_token_prompt(encode_fn, text: str, target_len: int) -> List[int]:
    if target_len <= 0:
        return encode_fn(text)
    prefix = "<｜begin▁of▁sentence｜><｜User｜>Analyze the following technical document and answer thoroughly:\n\n"
    suffix = "\n\nSummarize the key architectural findings and bottlenecks.<｜Assistant｜></think>"
    pre_ids = encode_fn(prefix)
    suf_ids = encode_fn(suffix)
    ids = list(pre_ids)
    body = text.replace("<｜begin▁of▁sentence｜>", "").replace("<｜User｜>", "").replace("<｜Assistant｜></think>", "")
    ids.extend(encode_fn(body))
    idx = 1
    while len(ids) + len(suf_ids) < target_len:
        tpl = LONG_CTX_PARAGRAPHS[idx % len(LONG_CTX_PARAGRAPHS)]
        seg = tpl.format(idx=idx, depth=idx * 128, ev=(idx * 7) % 512)
        ids.extend(encode_fn(seg))
        idx += 1
    return ids[: max(1, target_len - len(suf_ids))] + suf_ids


def analyze_token_behavior(tok_ids: List[int], decode_fn=None, eos_id: int = -1) -> Dict[str, Any]:
    """Deep LLM output behavioral health audit: n-gram loops, unigram entropy, collapse detection."""
    n = len(tok_ids)
    if n == 0:
        return {"n_toks": 0, "rep4": 0.0, "rep8": 0.0, "uniq_ratio": 0.0, "tok_entropy_bits": 0.0, "max_consec": 0, "hit_eos": False}
    hit_eos = (eos_id >= 0 and tok_ids[-1] == eos_id)
    body = tok_ids[:-1] if hit_eos and n > 1 else tok_ids
    m = len(body)
    cnt = collections.Counter(body)
    ent = -sum((c / m) * math.log2(c / m) for c in cnt.values() if c > 0)
    max_consec = 1
    cur = 1
    for i in range(1, m):
        if body[i] == body[i - 1]:
            cur += 1
            if cur > max_consec:
                max_consec = cur
        else:
            cur = 1
    def ngram_rep(k: int) -> float:
        if m < k + 1:
            return 0.0
        grams = [tuple(body[i : i + k]) for i in range(m - k + 1)]
        return round(1.0 - (len(set(grams)) / len(grams)), 4)

    preview = ""
    if decode_fn is not None:
        try:
            preview = decode_fn(body[:48]).replace("\n", "\\n")[:180]
        except Exception:
            preview = ""
    return {
        "n_toks": n,
        "rep4": ngram_rep(4),
        "rep8": ngram_rep(8),
        "uniq_ratio": round(len(cnt) / max(1, m), 4),
        "tok_entropy_bits": round(ent, 3),
        "max_consec": max_consec,
        "hit_eos": hit_eos,
        "preview": preview,
    }


def compare_greedy_tokens(dspark_ids: List[int], plain_ids: List[int], decode_fn=None) -> Dict[str, Any]:
    """Compare DSpark vs Plain greedy (T=0.0) token streams to catch speculative verification drift."""
    n = min(len(dspark_ids), len(plain_ids))
    if n == 0:
        return {"compared": 0, "exact_prefix": 0, "first_diff_idx": -1, "match_pct": 100.0}
    first_diff = -1
    matches = 0
    for i in range(n):
        if dspark_ids[i] == plain_ids[i]:
            matches += 1
        elif first_diff < 0:
            first_diff = i
    exact_prefix = n if first_diff < 0 else first_diff
    res: Dict[str, Any] = {
        "compared": n,
        "exact_prefix": exact_prefix,
        "first_diff_idx": first_diff,
        "match_pct": round(100.0 * matches / n, 2),
        "exact_equal": (first_diff < 0 and len(dspark_ids) == len(plain_ids)),
    }
    if first_diff >= 0:
        res["dspark_tok"] = dspark_ids[first_diff]
        res["plain_tok"] = plain_ids[first_diff]
        if decode_fn is not None:
            lo = max(0, first_diff - 4)
            hi = min(n, first_diff + 5)
            try:
                res["dspark_ctx"] = decode_fn(dspark_ids[lo:hi]).replace("\n", "\\n")
                res["plain_ctx"] = decode_fn(plain_ids[lo:hi]).replace("\n", "\\n")
            except Exception:
                pass
    return res


def bind_library(lib_path: Path):
    L = ctypes.CDLL(str(lib_path))
    L.dsv4_create.argtypes = [ctypes.c_char_p]
    L.dsv4_create.restype = ctypes.c_void_p
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy.argtypes = [ctypes.c_void_p]
        L.dsv4_destroy.restype = None
    L.dsv4_start.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    L.dsv4_start.restype = ctypes.c_int
    L.dsv4_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    L.dsv4_step.restype = ctypes.c_int
    L.dsv4_reset.argtypes = [ctypes.c_void_p]
    L.dsv4_reset.restype = None
    L.dsv4_set_nocache.argtypes = [ctypes.c_void_p]
    L.dsv4_set_nocache.restype = None
    L.dsv4_pos.argtypes = [ctypes.c_void_p]
    L.dsv4_pos.restype = ctypes.c_int
    L.dsv4_max_ctx.argtypes = [ctypes.c_void_p]
    L.dsv4_max_ctx.restype = ctypes.c_int
    L.dsv4_set_sampling.argtypes = [
        ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_ulonglong,
    ]
    L.dsv4_set_sampling.restype = None
    L.dsv4_xray_reset.argtypes = [ctypes.c_void_p]
    L.dsv4_xray_reset.restype = None
    L.dsv4_xray_dump.argtypes = [ctypes.c_void_p]
    L.dsv4_xray_dump.restype = ctypes.c_char_p
    L.dsv4_xray_set_trace.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    L.dsv4_xray_set_trace.restype = None
    if hasattr(L, "dsv4_xray_set_tier_freeze"):
        L.dsv4_xray_set_tier_freeze.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.dsv4_xray_set_tier_freeze.restype = None
    if hasattr(L, "dsv4_xray_log_first_token"):
        L.dsv4_xray_log_first_token.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ]
        L.dsv4_xray_log_first_token.restype = None
    if hasattr(L, "dsv4_xray_flush_stamps"):
        L.dsv4_xray_flush_stamps.argtypes = [ctypes.c_void_p]
        L.dsv4_xray_flush_stamps.restype = None
    if hasattr(L, "dsv4_verify_fixed_r"):
        L.dsv4_verify_fixed_r.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.dsv4_verify_fixed_r.restype = ctypes.c_int
    L.dsv4_reload_knobs.argtypes = [ctypes.c_void_p]
    L.dsv4_reload_knobs.restype = None
    L.dsv4_eos.argtypes = []
    L.dsv4_eos.restype = ctypes.c_int
    return L


def get_libc():
    libc = ctypes.CDLL(None)
    libc.setenv.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    libc.setenv.restype = ctypes.c_int
    libc.unsetenv.argtypes = [ctypes.c_char_p]
    libc.unsetenv.restype = ctypes.c_int
    return libc


def set_c_env(libc, key: str, val: Optional[str]):
    if val is None:
        libc.unsetenv(key.encode("utf-8"))
        os.environ.pop(key, None)
    else:
        libc.setenv(key.encode("utf-8"), val.encode("utf-8"), 1)
        os.environ[key] = val


def to_c_ints(arr: List[int]):
    return (ctypes.c_int * len(arr))(*arr)


def generate_tokens(
    L, h, prompt_ids: List[int], max_new: int, eos_id: int,
    log_first_tag: Optional[str] = None, drafter_name: str = "dspark",
) -> Tuple[int, float, float, int, int, List[int]]:
    """Run fresh no-cache prefill + decode loop; returns (ntoks, pf_s, dec_s, passes, reuse, gen_ids)."""
    L.dsv4_set_nocache(h)
    reuse = ctypes.c_int(0)
    t0 = time.perf_counter()
    first = L.dsv4_start(h, to_c_ints(prompt_ids), len(prompt_ids), ctypes.byref(reuse))
    pf_s = time.perf_counter() - t0
    if first < 0:
        raise RuntimeError(f"dsv4_start failed with rc={first} (prompt_len={len(prompt_ids)})")
    if log_first_tag and hasattr(L, "dsv4_xray_log_first_token"):
        L.dsv4_xray_log_first_token(
            h, log_first_tag.encode("utf-8"), drafter_name.encode("utf-8"),
            len(prompt_ids), int(first), pf_s * 1000.0, 0.0, 5 if drafter_name == "dspark" else 0,
        )
    out_buf = (ctypes.c_int * 32)()
    gen_ids: List[int] = [int(first)]
    gen = 1
    passes = 0
    t1 = time.perf_counter()
    while gen < max_new:
        rem = min(32, max_new - gen)
        got = L.dsv4_step(h, out_buf, rem)
        if got <= 0:
            break
        passes += 1
        hit_eos = False
        for i in range(got):
            tid = int(out_buf[i])
            gen_ids.append(tid)
            gen += 1
            if tid == eos_id:
                hit_eos = True
                break
        if hit_eos:
            break
    dec_s = time.perf_counter() - t1
    return gen, pf_s, dec_s, passes, reuse.value, gen_ids


def dump_xray(L, h) -> Dict[str, Any]:
    raw = L.dsv4_xray_dump(h)
    if not raw:
        return {}
    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        return {}


def build_create_args(args, dspark: int = 1) -> str:
    s = f"--ckpt {args.model} --ctx {args.ctx} --dspark {dspark} --archive-gib 0"
    if args.cache_dir:
        s += f" --cache-dir {args.cache_dir}"
    if args.profile and os.path.isfile(args.profile):
        s += f" --profile {args.profile}"
    return s


# ============================================================================
# Section 3: GPU Worker Processes (Probes A-H)
# ============================================================================

def run_worker_main(args):
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    out_dir = Path(args.out)
    probes = set(p.strip().upper() for p in args.probes.split(",") if p.strip())
    encode_fn, decode_fn = load_tokenizer(model_dir)
    libc = get_libc()
    L = bind_library(lib_path)
    eos_id = L.dsv4_eos()

    cargs = build_create_args(args, dspark=1)
    print(f"[xray_runner] v{XRAY_VERSION} loading model={model_dir.name} args='{cargs}' probes={sorted(probes)}", file=sys.stderr, flush=True)
    t0 = time.perf_counter()
    h = L.dsv4_create(cargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create returned NULL")
    load_s = time.perf_counter() - t0
    print(f"[xray_runner] model_loaded_s={load_s:.2f} max_ctx={L.dsv4_max_ctx(h)}", file=sys.stderr, flush=True)

    results: Dict[str, Any] = {
        "xray_version": XRAY_VERSION,
        "model": model_dir.name,
        "load_s": round(load_s, 2),
        "max_ctx": L.dsv4_max_ctx(h),
        "cases": {},
        "probeB_1k": {},
        "probeB_10k": {},
    }

    # Warmup (2K prefill + 64 decode tokens so dynamic tier & Engram cache settle)
    warm_ids = build_token_prompt(encode_fn, DOMAIN_SEEDS["narrative"], 2048)
    print("[xray_case] name=warmup_2k", file=sys.stderr, flush=True)
    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
    generate_tokens(L, h, warm_ids, 64, eos_id)
    if "A" in probes:
        set_c_env(libc, "DSV4_SWAPCHK", "0")
        L.dsv4_reload_knobs(h)
    L.dsv4_reset(h)

    p1k_narr = build_token_prompt(encode_fn, DOMAIN_SEEDS["narrative"], 1024)
    p1k_code = build_token_prompt(encode_fn, DOMAIN_SEEDS["python_code"], 1024)

    # Probe B: Isolated Forced-R Verify-Pass Cost Regression (frozen tier, zero drafter variance)
    if "B" in probes and hasattr(L, "dsv4_verify_fixed_r"):
        print("[xray_section] Probe B: Isolated Forced-R Regression (R=1..6 @ 1K, R=1,3,6 @ 10K)", file=sys.stderr, flush=True)
        L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
        if hasattr(L, "dsv4_xray_set_tier_freeze"):
            L.dsv4_xray_set_tier_freeze(h, 1)
        for depth_tag, depth_toks, r_list, n_steps in [
            ("probeB_1k", 1024, [1, 2, 3, 4, 5, 6], 16),
            ("probeB_10k", 10000, [1, 3, 6], 12),
        ]:
            if depth_toks + 128 > int(args.ctx):
                continue
            pids = build_token_prompt(encode_fn, DOMAIN_SEEDS["narrative"], depth_toks)
            L.dsv4_reset(h)
            L.dsv4_set_nocache(h)
            reuse = ctypes.c_int(0)
            L.dsv4_start(h, to_c_ints(pids), len(pids), ctypes.byref(reuse))
            for _ in range(2):
                L.dsv4_verify_fixed_r(h, 1)
            L.dsv4_xray_reset(h)
            for r in r_list:
                print(f"[xray_case] name={depth_tag}_R{r} steps={n_steps}", file=sys.stderr, flush=True)
                for _ in range(n_steps):
                    rc = L.dsv4_verify_fixed_r(h, r)
                    if rc < 0:
                        break
            xd = dump_xray(L, h)
            results[depth_tag] = xd.get("by_r", {})
            results["cases"][depth_tag] = {"prompt_len": len(pids), "xray": xd}
        if hasattr(L, "dsv4_xray_set_tier_freeze"):
            L.dsv4_xray_set_tier_freeze(h, 0)

    # Probe C: Controlled Zero-Reload Frozen-Tier Knob A/B Sweeps
    if "C" in probes:
        print("[xray_section] Probe C: Controlled Frozen-Tier Zero-Reload Knob A/B Sweep", file=sys.stderr, flush=True)
        L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
        if hasattr(L, "dsv4_xray_set_tier_freeze"):
            L.dsv4_xray_set_tier_freeze(h, 1)
        # Pre-warm Engram hot-row cache and static CUDA graphs on both Probe C prompts so case 0 has zero cold-cache bias
        for wp in (p1k_narr, p1k_code):
            L.dsv4_reset(h)
            generate_tokens(L, h, wp, 32, eos_id)
        knob_matrix = [
            ("probeC_default_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_f8mma0_narr", {"DSV4_F8_MMA": "0", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_earlymr0_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "0", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_nobartouch_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "1", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_l3cap32_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": "32"}, p1k_narr, 160),
            ("probeC_l3cap160_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": "160"}, p1k_narr, 160),
            ("probeC_l3uncap_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": "0"}, p1k_narr, 160),
            ("probeC_dfopt1_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "1", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_dfopt2_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "2", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_dfopt0_code", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_code, 160),
            ("probeC_dfopt2_code", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "2", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_code, 160),
        ]
        for tag, env_map, pids, ngen in knob_matrix:
            for k, v in env_map.items():
                set_c_env(libc, k, v)
            L.dsv4_reload_knobs(h)
            L.dsv4_reset(h)
            L.dsv4_xray_reset(h)
            print(f"[xray_case] name={tag}", file=sys.stderr, flush=True)
            ntok, pf_s, dec_s, passes, _, _ = generate_tokens(L, h, pids, ngen, eos_id)
            xd = dump_xray(L, h)
            results["cases"][tag] = {
                "prompt_len": len(pids),
                "tokens": ntok,
                "passes": passes,
                "pf_s": round(pf_s, 4),
                "dec_s": round(dec_s, 4),
                "dec_tok_s": round(max(0, ntok - 1) / max(1e-6, dec_s), 2),
                "pf_tok_s": round(len(pids) / max(1e-6, pf_s), 1),
                "xray": xd,
            }
            print(
                f"[xray_timing] case={tag} toks={ntok} passes={passes} dec_tok_s={results['cases'][tag]['dec_tok_s']:.2f}",
                file=sys.stderr, flush=True,
            )
        for k, v in [("DSV4_F8_MMA", "1"), ("DSV4_DF_OPT", "0"), ("DSV4_EARLYMR", "1"), ("DSV4_NOBARTOUCH", "0"), ("DSV4_L3_MB", None)]:
            set_c_env(libc, k, v)
        L.dsv4_reload_knobs(h)
        if hasattr(L, "dsv4_xray_set_tier_freeze"):
            L.dsv4_xray_set_tier_freeze(h, 0)

    # Probe D: Per-Domain Decode, 40-Layer Profile, CPU Worker Stragglers, DSpark Calibration & Output Behavior Audit
    if "D" in probes:
        print("[xray_section] Probe D: Per-Domain Decode, Thread Stragglers, DSpark Calibration & Output Audit", file=sys.stderr, flush=True)
        domain_runs = [
            ("narrative", 0.0, 200),
            ("python_code", 0.0, 200),
            ("math_reasoning", 0.0, 200),
            ("repetitive_json", 0.0, 200),
            ("narrative", 0.6, 200),
            ("python_code", 0.6, 200),
        ]
        for dom, temp, ngen in domain_runs:
            pids = encode_fn(DOMAIN_SEEDS[dom])
            L.dsv4_reset(h)
            if temp > 0.0:
                L.dsv4_set_sampling(h, float(temp), 0.95, 20, 0.0, 42)
            else:
                L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
            L.dsv4_xray_reset(h)
            tag = f"probeD_{dom}_T{str(temp).replace('.', 'p')}"
            print(f"[xray_case] name={tag} prompt_len={len(pids)}", file=sys.stderr, flush=True)
            ntok, pf_s, dec_s, passes, _, gen_ids = generate_tokens(L, h, pids, ngen, eos_id)
            xd = dump_xray(L, h)
            beh = analyze_token_behavior(gen_ids, decode_fn, eos_id)
            results["cases"][tag] = {
                "prompt_len": len(pids),
                "tokens": ntok,
                "passes": passes,
                "pf_s": round(pf_s, 4),
                "dec_s": round(dec_s, 4),
                "dec_tok_s": round(max(0, ntok - 1) / max(1e-6, dec_s), 2),
                "pf_tok_s": round(len(pids) / max(1e-6, pf_s), 1),
                "behavior": beh,
                "xray": xd,
            }
            print(
                f"[xray_timing] case={tag} toks={ntok} passes={passes} dec_tok_s={results['cases'][tag]['dec_tok_s']:.2f} "
                f"rep4={beh['rep4']:.3f} ent={beh['tok_entropy_bits']:.2f}",
                file=sys.stderr, flush=True,
            )

    # Probe E: Context-Depth Prefill, Chunk-Boundary Cliff & Full GPU Prefill Micro-Phases (DSV4_PPROF=1/2)
    if "E" in probes:
        print(f"[xray_section] Probe E: Context-Depth Scaling & Prefill Micro-Phases (DSV4_PPROF={args.pprof_level})", file=sys.stderr, flush=True)
        L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
        depths = [1024, 4096, 10000, 10500, 32768, 90000]
        for depth in depths:
            if depth + 256 > int(args.ctx):
                continue
            # Use pprof_level=2 only on >=10K depths if requested (avoids unnecessary overhead on 1K/4K)
            lvl = args.pprof_level if (args.pprof_level >= 2 and depth in (10000, 90000)) else 1
            set_c_env(libc, "DSV4_PPROF", str(lvl))
            L.dsv4_reload_knobs(h)
            pids = build_token_prompt(encode_fn, DOMAIN_SEEDS["narrative"], depth)
            L.dsv4_reset(h)
            L.dsv4_xray_reset(h)
            tag = f"probeE_ctx{depth}"
            print(f"[xray_case] name={tag} depth={depth} pprof={lvl}", file=sys.stderr, flush=True)
            ntok, pf_s, dec_s, passes, _, _ = generate_tokens(L, h, pids, 96, eos_id)
            xd = dump_xray(L, h)
            results["cases"][tag] = {
                "prompt_len": len(pids),
                "tokens": ntok,
                "passes": passes,
                "pf_s": round(pf_s, 4),
                "dec_s": round(dec_s, 4),
                "dec_tok_s": round(max(0, ntok - 1) / max(1e-6, dec_s), 2),
                "pf_tok_s": round(len(pids) / max(1e-6, pf_s), 1),
                "pprof_level": lvl,
                "xray": xd,
            }
            print(
                f"[xray_timing] case={tag} depth={depth} pf_tok_s={results['cases'][tag]['pf_tok_s']:.1f} "
                f"dec_tok_s={results['cases'][tag]['dec_tok_s']:.2f}",
                file=sys.stderr, flush=True,
            )
        set_c_env(libc, "DSV4_PPROF", "0")
        L.dsv4_reload_knobs(h)

    (out_dir / "main_cases.json").write_text(json.dumps(results, indent=2))
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy(h)


def run_worker_i(args):
    """Probe I: Item-3 Behavioral & Numerical Health Probe (DSV4_XRAY_BEH=1: logit uncertainty + 40L hidden RMS/NaN)."""
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    out_dir = Path(args.out)
    encode_fn, decode_fn = load_tokenizer(model_dir)
    L = bind_library(lib_path)
    eos_id = L.dsv4_eos()

    cargs = build_create_args(args, dspark=1)
    h = L.dsv4_create(cargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create returned NULL")

    trace_file = out_dir / "trace_beh.jsonl"
    if trace_file.exists():
        trace_file.unlink()
    L.dsv4_xray_set_trace(h, str(trace_file).encode("utf-8"))
    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)

    beh_cases: Dict[str, Any] = {}
    probe_list = [
        ("beh_narrative_1k", "narrative", 1024, 120),
        ("beh_python_code_1k", "python_code", 1024, 120),
        ("beh_math_1k", "math_reasoning", 1024, 120),
        ("beh_narrative_10k", "narrative", 10000, 96),
    ]
    for tag, dom, depth, ngen in probe_list:
        if depth + 128 > int(args.ctx):
            continue
        pids = build_token_prompt(encode_fn, DOMAIN_SEEDS[dom], depth)
        L.dsv4_reset(h)
        L.dsv4_xray_reset(h)
        print(f"[xray_case] name={tag} depth={depth}", file=sys.stderr, flush=True)
        ntok, pf_s, dec_s, passes, _, gen_ids = generate_tokens(
            L, h, pids, ngen, eos_id, log_first_tag=tag, drafter_name="dspark",
        )
        xd = dump_xray(L, h)
        beh_cases[tag] = {
            "prompt_len": len(pids),
            "tokens": ntok,
            "passes": passes,
            "dec_tok_s": round(max(0, ntok - 1) / max(1e-6, dec_s), 2),
            "output_behavior": analyze_token_behavior(gen_ids, decode_fn, eos_id),
            "beh": xd.get("beh", {}),
        }
    L.dsv4_xray_set_trace(h, b"")
    (out_dir / "probeI_beh.json").write_text(json.dumps(beh_cases, indent=2))
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy(h)


def run_worker_f(args):
    """Probe F: DPROF + DRPROF + HPROF + EGPROF + QE_LEDGER + %globaltimer barrier-anchored rank skew (DSV4_STAMP=4)."""
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    encode_fn, _ = load_tokenizer(model_dir)
    L = bind_library(lib_path)
    eos_id = L.dsv4_eos()

    cargs = build_create_args(args, dspark=1)
    h = L.dsv4_create(cargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create returned NULL")
    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
    for dom in ("narrative", "python_code"):
        pids = build_token_prompt(encode_fn, DOMAIN_SEEDS[dom], 1024)
        L.dsv4_reset(h)
        print(f"[xray_case] name=probeF_dprof_stamp_{dom}", file=sys.stderr, flush=True)
        generate_tokens(L, h, pids, 140, eos_id)
    if hasattr(L, "dsv4_xray_flush_stamps"):
        L.dsv4_xray_flush_stamps(h)
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy(h)


def run_worker_i(args):
    """Probe I: Item-3 Behavioral & Numerical Health Probe (DSV4_XRAY_BEH=1: logit uncertainty + 40L hidden RMS/NaN)."""
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    out_dir = Path(args.out)
    encode_fn, decode_fn = load_tokenizer(model_dir)
    L = bind_library(lib_path)
    eos_id = L.dsv4_eos()

    cargs = build_create_args(args, dspark=1)
    h = L.dsv4_create(cargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create returned NULL")

    trace_file = out_dir / "trace_beh.jsonl"
    if trace_file.exists():
        trace_file.unlink()
    L.dsv4_xray_set_trace(h, str(trace_file).encode("utf-8"))
    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)

    beh_cases: Dict[str, Any] = {}
    probe_list = [
        ("beh_narrative_1k", "narrative", 1024, 120),
        ("beh_python_code_1k", "python_code", 1024, 120),
        ("beh_math_1k", "math_reasoning", 1024, 120),
        ("beh_narrative_10k", "narrative", 10000, 96),
    ]
    for tag, dom, depth, ngen in probe_list:
        if depth + 128 > int(args.ctx):
            continue
        pids = build_token_prompt(encode_fn, DOMAIN_SEEDS[dom], depth)
        L.dsv4_reset(h)
        L.dsv4_xray_reset(h)
        print(f"[xray_case] name={tag} depth={depth}", file=sys.stderr, flush=True)
        ntok, pf_s, dec_s, passes, _, gen_ids = generate_tokens(
            L, h, pids, ngen, eos_id, log_first_tag=tag, drafter_name="dspark",
        )
        xd = dump_xray(L, h)
        beh_cases[tag] = {
            "prompt_len": len(pids),
            "tokens": ntok,
            "passes": passes,
            "dec_tok_s": round(max(0, ntok - 1) / max(1e-6, dec_s), 2),
            "output_behavior": analyze_token_behavior(gen_ids, decode_fn, eos_id),
            "beh": xd.get("beh", {}),
        }
    L.dsv4_xray_set_trace(h, b"")
    (out_dir / "probeI_beh.json").write_text(json.dumps(beh_cases, indent=2))
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy(h)


def run_worker_g(args, drafter_mode: str):
    """Probe G: Step-by-step & layer-by-layer JSONL flight recorder + greedy token parity audit (DSpark vs Plain)."""
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    out_dir = Path(args.out)
    encode_fn, decode_fn = load_tokenizer(model_dir)
    L = bind_library(lib_path)
    eos_id = L.dsv4_eos()
    use_dspark = 1 if drafter_mode == "dspark" else 0
    cargs = build_create_args(args, dspark=use_dspark)
    h = L.dsv4_create(cargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create returned NULL")

    g_cases = [
        ("natural_story", 0.0),
        ("natural_story", 0.6),
        ("natural_code", 0.0),
        ("natural_code", 0.6),
        ("natural_math", 0.0),
    ]
    trace_file = out_dir / f"trace_{drafter_mode}.jsonl"
    if trace_file.exists():
        trace_file.unlink()
    L.dsv4_xray_set_trace(h, str(trace_file).encode("utf-8"))

    g_meta: List[Dict[str, Any]] = []
    for pname, temp in g_cases:
        pids = encode_fn(NATURAL_PROMPTS[pname])
        tag = f"{pname}_T{str(temp).replace('.', 'p')}"
        L.dsv4_reset(h)
        if temp > 0.0:
            L.dsv4_set_sampling(h, float(temp), 0.95, 20, 0.0, 42)
        else:
            L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
        L.dsv4_xray_reset(h)
        print(f"[xray_case] name=probeG_{drafter_mode}_{tag} prompt_len={len(pids)}", file=sys.stderr, flush=True)
        ntok, pf_s, dec_s, passes, _, gen_ids = generate_tokens(
            L, h, pids, 110, eos_id, log_first_tag=tag, drafter_name=drafter_mode,
        )
        xd = dump_xray(L, h)
        beh = analyze_token_behavior(gen_ids, decode_fn, eos_id)
        g_meta.append({
            "tag": tag,
            "drafter": drafter_mode,
            "temp": temp,
            "prompt_len": len(pids),
            "tokens": ntok,
            "passes": passes,
            "pf_ms": round(pf_s * 1000.0, 2),
            "dec_s": round(dec_s, 4),
            "net_tok_s": round(max(0, ntok - 1) / max(1e-6, dec_s), 2),
            "gen_ids": gen_ids,
            "behavior": beh,
            "xray": xd,
        })
    L.dsv4_xray_set_trace(h, b"")
    (out_dir / f"g_{drafter_mode}_cases.json").write_text(json.dumps(g_meta, indent=2))
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy(h)


def run_worker_i(args):
    """Probe I: Item-3 Behavioral & Numerical Health Probe (DSV4_XRAY_BEH=1: logit uncertainty + 40L hidden RMS/NaN)."""
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    out_dir = Path(args.out)
    encode_fn, decode_fn = load_tokenizer(model_dir)
    L = bind_library(lib_path)
    eos_id = L.dsv4_eos()

    cargs = build_create_args(args, dspark=1)
    h = L.dsv4_create(cargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create returned NULL")

    trace_file = out_dir / "trace_beh.jsonl"
    if trace_file.exists():
        trace_file.unlink()
    L.dsv4_xray_set_trace(h, str(trace_file).encode("utf-8"))
    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)

    beh_cases: Dict[str, Any] = {}
    probe_list = [
        ("beh_narrative_1k", "narrative", 1024, 120),
        ("beh_python_code_1k", "python_code", 1024, 120),
        ("beh_math_1k", "math_reasoning", 1024, 120),
        ("beh_narrative_10k", "narrative", 10000, 96),
    ]
    for tag, dom, depth, ngen in probe_list:
        if depth + 128 > int(args.ctx):
            continue
        pids = build_token_prompt(encode_fn, DOMAIN_SEEDS[dom], depth)
        L.dsv4_reset(h)
        L.dsv4_xray_reset(h)
        print(f"[xray_case] name={tag} depth={depth}", file=sys.stderr, flush=True)
        ntok, pf_s, dec_s, passes, _, gen_ids = generate_tokens(
            L, h, pids, ngen, eos_id, log_first_tag=tag, drafter_name="dspark",
        )
        xd = dump_xray(L, h)
        beh_cases[tag] = {
            "prompt_len": len(pids),
            "tokens": ntok,
            "passes": passes,
            "dec_tok_s": round(max(0, ntok - 1) / max(1e-6, dec_s), 2),
            "output_behavior": analyze_token_behavior(gen_ids, decode_fn, eos_id),
            "beh": xd.get("beh", {}),
        }
    L.dsv4_xray_set_trace(h, b"")
    (out_dir / "probeI_beh.json").write_text(json.dumps(beh_cases, indent=2))
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy(h)


def run_worker_h(args):
    """Probe H: MoE Routing Trace Recorder (DSV4_FUTREC) for Entropy, Working-Set & Belady Optimal Cache Oracle."""
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    encode_fn, _ = load_tokenizer(model_dir)
    L = bind_library(lib_path)
    eos_id = L.dsv4_eos()

    cargs = build_create_args(args, dspark=1)
    h = L.dsv4_create(cargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create returned NULL")
    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
    # Run 4 distinct domains (~140 tokens each) so dynamic tier swaps & cross-domain routing are richly sampled
    for dom in ("narrative", "python_code", "math_reasoning", "repetitive_json"):
        pids = build_token_prompt(encode_fn, DOMAIN_SEEDS[dom], 1024)
        L.dsv4_reset(h)
        print(f"[xray_case] name=probeH_futrec_{dom}", file=sys.stderr, flush=True)
        generate_tokens(L, h, pids, 140, eos_id)
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy(h)


def run_worker_i(args):
    """Probe I: Item-3 Behavioral & Numerical Health Probe (DSV4_XRAY_BEH=1: logit uncertainty + 40L hidden RMS/NaN)."""
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    out_dir = Path(args.out)
    encode_fn, decode_fn = load_tokenizer(model_dir)
    L = bind_library(lib_path)
    eos_id = L.dsv4_eos()

    cargs = build_create_args(args, dspark=1)
    h = L.dsv4_create(cargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create returned NULL")

    trace_file = out_dir / "trace_beh.jsonl"
    if trace_file.exists():
        trace_file.unlink()
    L.dsv4_xray_set_trace(h, str(trace_file).encode("utf-8"))
    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)

    beh_cases: Dict[str, Any] = {}
    probe_list = [
        ("beh_narrative_1k", "narrative", 1024, 120),
        ("beh_python_code_1k", "python_code", 1024, 120),
        ("beh_math_1k", "math_reasoning", 1024, 120),
        ("beh_narrative_10k", "narrative", 10000, 96),
    ]
    for tag, dom, depth, ngen in probe_list:
        if depth + 128 > int(args.ctx):
            continue
        pids = build_token_prompt(encode_fn, DOMAIN_SEEDS[dom], depth)
        L.dsv4_reset(h)
        L.dsv4_xray_reset(h)
        print(f"[xray_case] name={tag} depth={depth}", file=sys.stderr, flush=True)
        ntok, pf_s, dec_s, passes, _, gen_ids = generate_tokens(
            L, h, pids, ngen, eos_id, log_first_tag=tag, drafter_name="dspark",
        )
        xd = dump_xray(L, h)
        beh_cases[tag] = {
            "prompt_len": len(pids),
            "tokens": ntok,
            "passes": passes,
            "dec_tok_s": round(max(0, ntok - 1) / max(1e-6, dec_s), 2),
            "output_behavior": analyze_token_behavior(gen_ids, decode_fn, eos_id),
            "beh": xd.get("beh", {}),
        }
    L.dsv4_xray_set_trace(h, b"")
    (out_dir / "probeI_beh.json").write_text(json.dumps(beh_cases, indent=2))
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy(h)


# ============================================================================
# Section 4: Deep Parsers — Prefill PPROF, Decode DPROF/DRPROF/HPROF/EGPROF,
#            QE_LEDGER Roofline, STAMP X2/X5, FUTREC Belady Oracle & Perfetto
# ============================================================================

def parse_pprof_log(log_text: str) -> List[Dict[str, Any]]:
    """Parse all DSV4_PPROF=1/2 blocks from main.log into structured critical-path, overlap & sub-stage reports."""
    blocks: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    in_totals = False
    in_sampled = False

    re_hdr = re.compile(
        r"pprof:\s+(\d+)\s+tokens,\s+(\d+)\s+chunk\(s\),\s+level\s+(\d+),\s+(\d+)\s+events;\s+"
        r"wall\s+([0-9.]+)\s+ms;\s+forward\s+([0-9.]+)\s+ms\s+\(host\);\s+host thread on CPU\s+(-?\d+)\s*->\s*(-?\d+)\s+\((\d+)\s+CPUs seen\)"
    )
    re_host = re.compile(
        r"pprof host:\s+embed\+H2D\+sync\s+([0-9.]+),\s+engram submit\s+([0-9.]+)\s+\((\d+)\s+unique rows,\s+"
        r"batch done at\s+([-0-9.]+)\s+ms.*?borrow on\s+([0-9.]+)\s*/\s*off\s+([0-9.]+),\s+"
        r"draft window\s+([0-9.]+),\s+head\s+([0-9.]+),\s+ring sync\s+([0-9.]+)\s+ms"
    )
    re_tot = re.compile(r"pprof\s{3}(.+?)\s+([0-9.]+)\s+ms\s+lag\s+([0-9.]+)$")
    re_crit = re.compile(
        r"pprof critical path:\s+embed\s+([0-9.]+)\s*\+\s*layers\s+([0-9.]+)\s*\+\s*pipe waits\s+([0-9.]+)\s*\+\s*tail\s+([0-9.]+)\s*=\s*([0-9.]+)\s+ms;\s+"
        r"GPU span\s+([0-9.]+)\s+ms;\s+wall\s+([0-9.]+)\s+ms"
    )
    re_card = re.compile(
        r"pprof card (\d+):\s+own layers\s+([0-9.]+)\s+ms,\s+remote experts\s+([0-9.]+)\s+ms\s+\(\+\s*([0-9.]+)\s+wait\),\s+"
        r"link busy\s+([0-9.]+)\s+ms for\s+([0-9.]+)\s+GB\s+\(([0-9.]+)\s+GB/s while busy\)"
    )
    re_link_dma = re.compile(
        r"pprof link (\d+) host copies:\s+DMA\s+([0-9.]+)\s+ms for\s+([0-9.]+)\s+GB\s*=\s*([0-9.]+)\s+GB/s.*"
        r"copy stream idle before\s+(\d+)\s+copies\s+([0-9.]+)\s+ms\s+\(host lag <=\s*([0-9.]+)\)"
    )
    re_link_ph = re.compile(
        r"pprof link (\d+) by phase:\s+dense\s+([0-9.]+)\s+of\s+([0-9.]+)\s+ms busy,\s+MoE\s+([0-9.]+),\s+other\s+([0-9.]+);\s+"
        r"prefetch copies\s+([0-9.]+)\s+GB\s+\(([0-9.]+)\s+ms in dense,\s+([0-9.]+)\s+in MoE\)"
    )
    re_pfx_t = re.compile(
        r"pprof prefetch timing:\s+first copy starts\s+([-0-9.]+)\s+ms after the dense window start,\s+"
        r"last ends\s+([-0-9.]+)\s+ms after its end\s+\(mean of\s+([0-9.]+)\s+layers;\s+dense window\s+([0-9.]+)\s+ms mean\)"
    )
    re_hsum = re.compile(
        r"pprof host sums:\s+route sync\s+([0-9.]+),\s+list build\s+([0-9.]+),\s+MoE enqueue\s+([0-9.]+),\s+"
        r"stage_src blocked\s+([0-9.]+)\s+ms over\s+(\d+)\s+copy-less experts"
    )
    re_samp = re.compile(
        r"pprof\s{3}(owner-local|owner-staged|remote-resident|remote-staged)\s+(\S+)\s+n\s+(\d+):\s+"
        r"wait\s+([0-9.]+)\s+dq\s+([0-9.]+)\s+g13\s+([0-9.]+)\s+glu\s+([0-9.]+)\s+g2\s+([0-9.]+)\s+sc\s+([0-9.]+)\s+\|\s+([0-9.]+)"
    )

    for raw_ln in log_text.splitlines():
        s = raw_ln.strip()
        m = re_hdr.search(s)
        if m:
            if cur is not None:
                blocks.append(cur)
            cur = {
                "ntok": int(m.group(1)),
                "nchunk": int(m.group(2)),
                "level": int(m.group(3)),
                "events": int(m.group(4)),
                "wall_ms": float(m.group(5)),
                "fwd_ms": float(m.group(6)),
                "cpu_migrations": int(m.group(9)),
                "host": {},
                "stages": [],
                "critical_path": {},
                "cards": {},
                "links_dma": {},
                "links_phase": {},
                "prefetch_timing": {},
                "host_sums": {},
                "sampled_experts": [],
            }
            in_totals = False
            in_sampled = False
            continue
        if cur is None:
            continue
        if "pprof totals" in s:
            in_totals = True
            in_sampled = False
            continue
        if "pprof sampled experts" in s:
            in_sampled = True
            in_totals = False
            continue
        m = re_host.search(s)
        if m:
            cur["host"] = {
                "embed_ms": float(m.group(1)), "eg_sub_ms": float(m.group(2)), "eg_rows": int(m.group(3)),
                "eg_done_ms": float(m.group(4)), "borrow_on_ms": float(m.group(5)), "borrow_off_ms": float(m.group(6)),
                "draft_ms": float(m.group(7)), "head_ms": float(m.group(8)), "ring_ms": float(m.group(9)),
            }
            continue
        if in_totals:
            m = re_tot.search(s)
            if m:
                cur["stages"].append({"stage": m.group(1).strip(), "ms": float(m.group(2)), "lag_ms": float(m.group(3))})
                continue
        m = re_crit.search(s)
        if m:
            in_totals = False
            cur["critical_path"] = {
                "embed_ms": float(m.group(1)), "layers_ms": float(m.group(2)), "pipe_wait_ms": float(m.group(3)),
                "tail_ms": float(m.group(4)), "sum_ms": float(m.group(5)), "gpu_span_ms": float(m.group(6)),
                "wall_ms": float(m.group(7)),
            }
            continue
        m = re_card.search(s)
        if m:
            cur["cards"][m.group(1)] = {
                "own_ms": float(m.group(2)), "remote_ms": float(m.group(3)), "remote_wait_ms": float(m.group(4)),
                "link_busy_ms": float(m.group(5)), "link_gb": float(m.group(6)), "link_gbs": float(m.group(7)),
            }
            continue
        m = re_link_dma.search(s)
        if m:
            cur["links_dma"][m.group(1)] = {
                "dma_ms": float(m.group(2)), "dma_gb": float(m.group(3)), "dma_gbs": float(m.group(4)),
                "idle_gaps_n": int(m.group(5)), "idle_gap_ms": float(m.group(6)), "host_lag_ms": float(m.group(7)),
            }
            continue
        m = re_link_ph.search(s)
        if m:
            cur["links_phase"][m.group(1)] = {
                "dense_busy_ms": float(m.group(2)), "dense_tot_ms": float(m.group(3)),
                "moe_busy_ms": float(m.group(4)), "other_ms": float(m.group(5)),
                "pfx_gb": float(m.group(6)), "pfx_dense_ms": float(m.group(7)), "pfx_moe_ms": float(m.group(8)),
            }
            continue
        m = re_pfx_t.search(s)
        if m:
            cur["prefetch_timing"] = {
                "first_after_dense_start_ms": float(m.group(1)),
                "last_after_dense_end_ms": float(m.group(2)),
                "layers": int(float(m.group(3))),
                "dense_window_mean_ms": float(m.group(4)),
            }
            continue
        m = re_hsum.search(s)
        if m:
            cur["host_sums"] = {
                "route_sync_ms": float(m.group(1)), "list_build_ms": float(m.group(2)),
                "moe_enq_ms": float(m.group(3)), "stage_src_blk_ms": float(m.group(4)),
                "copyless_ex": int(m.group(5)),
            }
            continue
        if in_sampled:
            m = re_samp.search(s)
            if m:
                cur["sampled_experts"].append({
                    "cls": m.group(1), "rows_bin": m.group(2), "n": int(m.group(3)),
                    "wait_us": float(m.group(4)), "dq_us": float(m.group(5)), "g13_us": float(m.group(6)),
                    "glu_us": float(m.group(7)), "g2_us": float(m.group(8)), "sc_us": float(m.group(9)),
                    "compute_us": float(m.group(10)),
                })
                continue
    if cur is not None:
        blocks.append(cur)
    return blocks


def parse_mhist_and_blaslog(log_text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Parse DSV4_MHIST=1 expert row-bin histogram, DSV4_BLASLOG=1 lazy cuBLAS stalls, and seedtier totals."""
    mhist = []
    blas_stalls = []
    seedtier = None
    re_mh = re.compile(r"mhist\s+(<=8|9-32|33-112|113-256|257-448|449-1024|1025-2048|>2048):\s+(\d+)\s+experts,\s+(\d+)\s+rows")
    re_bl = re.compile(r"BLASLOG\s+(\S+)\s+dev\s+(\d+)\s+n\s+(\d+)\s+N\s+(\d+)\s+K\s+(\d+):\s+enqueue\s+([0-9.]+)\s+ms")
    re_st = re.compile(
        r"seedtier totals:\s+(\d+)\s+seeds copied from VRAM staging\s+\(owner\s+(\d+)\s*/\s*helper\s+(\d+)\s*/\s*prefetch\s+(\d+),\s+([0-9.]+)\s+GB\),\s+(\d+)\s+evictions;\s+"
        r"end plans still wanted\s+(\d+)\s+\(CPU class\s+(\d+),\s+not staged\s+(\d+),\s+not chosen\s+(\d+),\s+evicted again\s+(\d+)\);\s+"
        r"host copies queued\s+(\d+),\s+issued\s+([0-9.]+)\s+GB"
    )
    for ln in log_text.splitlines():
        s = ln.strip()
        m = re_mh.search(s)
        if m:
            mhist.append({"bin": m.group(1), "experts": int(m.group(2)), "rows": int(m.group(3))})
        m = re_bl.search(s)
        if m:
            blas_stalls.append({
                "op": m.group(1), "dev": int(m.group(2)), "n": int(m.group(3)),
                "N": int(m.group(4)), "K": int(m.group(5)), "enq_ms": float(m.group(6)),
            })
        m = re_st.search(s)
        if m:
            seedtier = {
                "seeds_vram": int(m.group(1)), "owner": int(m.group(2)), "helper": int(m.group(3)),
                "prefetch": int(m.group(4)), "vram_gb": float(m.group(5)), "evictions": int(m.group(6)),
                "still_wanted": int(m.group(7)), "host_queued": int(m.group(12)), "host_gb": float(m.group(13)),
            }
    return mhist, blas_stalls, seedtier


def parse_dspark_conf_calibration(log_text: str) -> Optional[Dict[str, Any]]:
    """Parse g_conf sigmoid calibration buckets and compute Expected Calibration Error (ECE)."""
    m = re.search(r"DSpark confidence calibration \(sigmoid bucket: tested, accepted rate\):(.*)", log_text)
    if not m:
        return None
    buckets = []
    tot_n = 0
    ece_num = 0.0
    for bm in re.finditer(r"([0-9.]+):\s+(\d+)\s+([0-9.]+)", m.group(1)):
        lo = float(bm.group(1))
        n = int(bm.group(2))
        acc = float(bm.group(3))
        mid = min(0.95, lo + 0.05)
        buckets.append({"bucket": round(lo, 1), "mid": round(mid, 2), "tested": n, "acc_rate": acc, "gap": round(acc - mid, 3)})
        tot_n += n
        ece_num += n * abs(acc - mid)
    if tot_n == 0:
        return None
    return {"total_tested": tot_n, "ece": round(ece_num / tot_n, 4), "buckets": buckets}


def parse_probe_f_micro(f_log: str) -> Dict[str, Any]:
    """Parse DSV4_DPROF, DSV4_DRPROF, DSV4_HPROF, and DSV4_EGPROF from Probe F log."""
    out: Dict[str, Any] = {"dprof_by_r": {}, "drprof": None, "hprof": [], "egprof": {"batches": [], "layers": []}}
    # 1. DPROF verify-pass lines
    for m in re.finditer(
        r"verify-pass GPU profile R=(\d+) over (\d+) passes \(ms per pass, 40 layers, owner streams; total ([0-9.]+)\):(.*)",
        f_log,
    ):
        r = int(m.group(1))
        phases = {}
        for part in m.group(4).split(";"):
            part = part.strip()
            if not part:
                continue
            pm = re.match(r"(.+?)\s+([0-9.]+)$", part)
            if pm:
                phases[pm.group(1).strip()] = float(pm.group(2))
        out["dprof_by_r"][str(r)] = {"passes": int(m.group(2)), "total_ms": float(m.group(3)), "phases": phases}

    # 2. DRPROF drafter profile
    lines = f_log.splitlines()
    for i, ln in enumerate(lines):
        m = re.search(
            r"drafter profile over (\d+) calls \(window \+ block, card (\d+) stream, ms per call\): GPU ([0-9.]+), host enqueue ([0-9.]+)",
            ln,
        )
        if m:
            dr: Dict[str, Any] = {
                "calls": int(m.group(1)), "card": int(m.group(2)),
                "gpu_ms": float(m.group(3)), "host_enq_ms": float(m.group(4)),
                "stages": [], "head_shares_ms": [], "moe_distinct": None,
            }
            for sub in lines[i + 1 : i + 45]:
                if not sub.startswith("  "):
                    break
                s = sub.strip()
                mh = re.search(r"head GEMV share card .* \(own streams\)\s+([0-9./ ]+)", s)
                mm = re.search(r"drafter MoE:\s+([0-9.]+) distinct experts of ([0-9.]+) row choices", s)
                if mh:
                    dr["head_shares_ms"] = [float(x.strip()) for x in mh.group(1).split("/") if x.strip()]
                elif mm:
                    dr["moe_distinct"] = {"distinct": float(mm.group(1)), "choices": float(mm.group(2))}
                else:
                    ms = re.match(r"(.+?)\s+([0-9.]+)$", s)
                    if ms:
                        dr["stages"].append({"stage": ms.group(1).strip(), "ms": float(ms.group(2))})
            out["drprof"] = dr
            break

    # 3. HPROF split LM head per card
    for m in re.finditer(r"head profile (target|drafter) R=(\d+) over (\d+) calls \(ms per card, GEMV only\):(.*)", f_log):
        vals = [float(x.strip()) for x in m.group(4).split("/") if x.strip()]
        skew = (max(vals) / max(1e-6, min(vals))) if len(vals) >= 2 else 1.0
        out["hprof"].append({
            "kind": m.group(1), "R": int(m.group(2)), "calls": int(m.group(3)),
            "card_ms": vals, "max_ms": round(max(vals), 3) if vals else 0.0,
            "imbal": round(skew, 2),
        })

    # 4. EGPROF decode Engram latencies (take last printed cumulative snapshot)
    for m in re.finditer(r"EGPROF \(ms after submit, mean\):(.*)", f_log):
        batches = []
        for bm in re.finditer(r"R(\d+)\s+n\s+(\d+)\s+rows\s+([0-9.]+):\s+L1 rows done\s+([0-9.]+),\s+host at layer 1\s+([0-9.]+),\s+wait end\s+([0-9.]+)", m.group(1)):
            batches.append({
                "R": int(bm.group(1)), "n": int(bm.group(2)), "rows": float(bm.group(3)),
                "l1_done_ms": float(bm.group(4)), "host_at_l1_ms": float(bm.group(5)), "wait_end_ms": float(bm.group(6)),
                "stall_ms": round(max(0.0, float(bm.group(6)) - float(bm.group(5))), 3),
            })
        if batches:
            out["egprof"]["batches"] = batches
    eg_layers = {}
    for m in re.finditer(
        r"EGPROF layer (\d+) host ms per call: wait \+ evsync ([0-9.]+), of it evsync ([0-9.]+), stage \+ H2D enqueue ([0-9.]+) \(([0-9.]+) calls\)",
        f_log,
    ):
        eg_layers[int(m.group(1))] = {
            "layer": int(m.group(1)), "wait_evsync_ms": float(m.group(2)),
            "evsync_ms": float(m.group(3)), "stage_h2d_ms": float(m.group(4)), "calls": int(float(m.group(5))),
        }
    out["egprof"]["layers"] = [eg_layers[k] for k in sorted(eg_layers)]
    return out


def build_roofline_ledger(
    ledger_path: Path,
    hw_telem: Optional[Dict[str, Any]],
    dram_bw_gbs: float,
    probe_b_table: List[Dict[str, Any]],
    f_micro: Dict[str, Any],
    cases: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """TraceLens / LLMRoofline-inspired Hardware Floor & Optimization ROI Gap Ledger from QE_LEDGER + Probe D/F."""
    nc = 4
    gpu_name = "RTX 3090"
    if hw_telem and hw_telem.get("gpus"):
        nc = len(hw_telem["gpus"])
        gpu_name = next(iter(hw_telem["gpus"].values())).get("name", gpu_name)
    hbm_bw_per_card, _ = lookup_gpu_specs(gpu_name)
    eff_hbm_gbs = hbm_bw_per_card * 0.94

    # Extract apples-to-apples dynamic-tier traffic (ucold, hot, lane_gb_s) from Probe D (unfrozen tier, matches Probe F!)
    dyn_ucold_per_pass = 0.0
    dyn_hot_jobs_per_pass = 0.0
    dyn_lane_gbs = 0.0
    if cases:
        d_layers_list = [
            cd.get("xray", {}).get("layers", [])
            for cn, cd in cases.items()
            if cn.startswith("probeD_") and cd.get("xray", {}).get("layers")
        ]
        if d_layers_list:
            uc_vals = [sum(float(l.get("ucold", 0.0)) for l in ly) for ly in d_layers_list]
            ht_vals = [sum(float(l.get("hot", 0.0)) for l in ly) for ly in d_layers_list]
            bw_vals = [float(l.get("lane_gb_s", 0.0)) for ly in d_layers_list for l in ly if float(l.get("lane_ms", 0.0)) > 0.05]
            dyn_ucold_per_pass = median_val(uc_vals)
            dyn_hot_jobs_per_pass = median_val(ht_vals)
            if bw_vals:
                dyn_lane_gbs = percentile_val(bw_vals, 0.90)
    eff_dram_gbs = max(dram_bw_gbs if dram_bw_gbs > 15.0 else 112.0, dyn_lane_gbs)

    # Source 1: QE_LEDGER JSON (exact per-phase GPU timings across all cards)
    led_phases: Dict[str, Dict[str, float]] = {}
    led_kind_used = ""
    if ledger_path.is_file():
        try:
            lj = json.loads(ledger_path.read_text())
            kinds = lj.get("kinds", {})
            best_k, best_s = "", 0
            for kn, kv in kinds.items():
                smp = int(kv.get("sampled", 0))
                if smp > best_s:
                    best_k, best_s = kn, smp
            if best_k and best_s > 0:
                led_kind_used = best_k
                for cell in lj.get("cells", []):
                    if cell.get("kind") != best_k:
                        continue
                    ph = str(cell.get("phase", "?"))
                    rec = led_phases.setdefault(ph, {"gpu_ms": 0.0, "host_ms": 0.0, "bytes": 0.0})
                    rec["gpu_ms"] += float(cell.get("gpu_ms", 0.0)) / best_s
                    rec["host_ms"] += float(cell.get("host_ms", 0.0)) / max(1, int(kinds[best_k].get("steps", best_s)))
                    rec["bytes"] += float(cell.get("bytes", 0.0)) / best_s
        except Exception:
            pass

    # Source 2: Fallback / complement from Probe F DPROF + Probe B R=4
    ref_r_row = next((r for r in probe_b_table if r["R"] == 4), None) or (probe_b_table[-1] if probe_b_table else None)
    ref_r = ref_r_row["R"] if ref_r_row else 4
    dprof_r = f_micro.get("dprof_by_r", {}).get(str(ref_r)) or next(iter(f_micro.get("dprof_by_r", {}).values()), None)

    rows: List[Dict[str, Any]] = []

    def add_row(phase: str, res: str, meas_ms: float, floor_ms: float, note: str):
        if meas_ms <= 0.01:
            return
        sol_pct = min(100.0, 100.0 * floor_ms / meas_ms) if floor_ms > 0 else 0.0
        gap_x = (meas_ms / floor_ms) if floor_ms > 1e-6 else 0.0
        recov = max(0.0, meas_ms - floor_ms)
        rows.append({
            "phase": phase, "resource": res, "measured_ms": round(meas_ms, 2),
            "floor_ms": round(floor_ms, 2), "sol_pct": round(sol_pct, 1),
            "gap_x": round(gap_x, 2), "recoverable_ms": round(recov, 2), "note": note,
        })

    # Physically exact DSV4.1-Flash hardware floors (40 layers, nc GPUs):
    # - Attention trunk: 40L * (77.9 MB split / nc + 20.5 MB owner) / eff_hbm_gbs
    attn_floor_ms = NL * (ATTN_SPLIT_BYTES_PER_LAYER / max(1, nc) + ATTN_OWNER_BYTES_PER_LAYER) / (eff_hbm_gbs * 1e6)
    # - GPU MoE: 40L FP8 shared (36.5 MB on owner) + unique hot MXFP4 experts (18.8 MB, parallel across ~min(nc, 3.2) cards)
    uniq_hot_est = (dyn_hot_jobs_per_pass * 0.68) if dyn_hot_jobs_per_pass > 10.0 else (340.0 if ref_r >= 3 else 180.0)
    moe_gpu_floor_ms = (NL * SHARED_EXPERT_BYTES_FP8 / (eff_hbm_gbs * 1e6)) + (
        uniq_hot_est * EXPERT_BYTES_FP4 / (min(float(nc), 3.2) * eff_hbm_gbs * 1e6)
    )
    # - CPU Cold Lane: unique cold experts (18.8 MB each) streamed at effective DDR+L3 BW
    uniq_cold_est = dyn_ucold_per_pass if dyn_ucold_per_pass > 1.0 else ((ref_r_row["cold"] * 0.55) if ref_r_row else 85.0)
    lane_floor_ms = (uniq_cold_est * EXPERT_BYTES_FP4) / (eff_dram_gbs * 1e6)

    if led_phases:
        attn_ms = sum(led_phases.get(k, {}).get("gpu_ms", 0.0) for k in ("attention_proj", "attention_indexer", "attention", "attention_out"))
        hc_ms = sum(led_phases.get(k, {}).get("gpu_ms", 0.0) for k in ("hc_pre", "hc_post", "router"))
        moe_gpu_ms = led_phases.get("moe", {}).get("gpu_ms", 0.0)
        lane_wait_ms = led_phases.get("tier_lane_wait", {}).get("gpu_ms", 0.0)
        eg_ms = led_phases.get("engram", {}).get("gpu_ms", 0.0)
        add_row("attention_trunk (proj+idx+attn+out)", "VRAM HBM", attn_ms, attn_floor_ms, f"40L split+owner FP8 @ {eff_hbm_gbs:.0f} GB/s")
        add_row("hc_mhc + router_pub (launch latency)", "Kernel/P2P Lat", hc_ms, 1.8, "40L fused mHC + routing D2H")
        add_row("gpu_moe (hot + shared MXFP4)", "VRAM HBM", moe_gpu_ms, moe_gpu_floor_ms, f"40L shared + ~{uniq_hot_est:.0f} uniq hot")
        if lane_wait_ms > 0.1:
            add_row("cpu_lane_wait (cold MXFP4 DRAM)", "Host DRAM+L3", lane_wait_ms, lane_floor_ms, f"~{uniq_cold_est:.0f} ucold @ {eff_dram_gbs:.0f} GB/s")
        if eg_ms > 0.05:
            add_row("engram (L1+L14 NVMe/cache + gate)", "NVMe/RAM", eg_ms, 0.35, "2 layers x 24 rows/tok")
    elif dprof_r:
        ph = dprof_r["phases"]
        attn_ms = sum(ph.get(k, 0.0) for k in ("q / kv proj", "compressor + indexer", "wq_b + attention", "wo_a + wo_b"))
        hc_ms = sum(ph.get(k, 0.0) for k in ("hc mixes + pre", "hc post + ffn mixes + pre", "router + route D2H"))
        moe_ms = ph.get("GPU hot + shared experts", 0.0)
        lw_ms = ph.get("lane wait + combine + post", 0.0)
        eg_ms = ph.get("engram", 0.0)
        add_row("attention_trunk (proj+idx+attn+out)", "VRAM HBM", attn_ms, attn_floor_ms, f"40L split+owner FP8 @ {eff_hbm_gbs:.0f} GB/s")
        add_row("hc_mhc + router_pub (launch latency)", "Kernel/P2P Lat", hc_ms, 1.8, "40L fused mHC + routing D2H")
        add_row("gpu_moe (hot + shared MXFP4)", "VRAM HBM", moe_ms, moe_gpu_floor_ms, f"40L shared + ~{uniq_hot_est:.0f} uniq hot")
        if lw_ms > 0.1:
            add_row("cpu_lane_wait (cold MXFP4 DRAM)", "Host DRAM+L3", lw_ms, lane_floor_ms, f"~{uniq_cold_est:.0f} ucold @ {eff_dram_gbs:.0f} GB/s")
        if eg_ms > 0.05:
            add_row("engram (L1+L14 NVMe/cache + gate)", "NVMe/RAM", eg_ms, 0.35, "2 layers x 24 rows/tok")

    if ref_r_row and ref_r_row.get("head_ms", 0) > 0.05:
        head_floor_ms = HEAD_BYTES_R1 / (nc * eff_hbm_gbs * 1e6)
        add_row("lm_head (split BF16 GEMV)", "VRAM HBM", ref_r_row["head_ms"], head_floor_ms, f"1.32 GB / {nc} GPUs")
    if f_micro.get("drprof"):
        dr_ms = float(f_micro["drprof"]["gpu_ms"])
        dr_floor_ms = DRAFT_PASS_BYTES / (eff_hbm_gbs * 1e6) + 0.6
        add_row("dspark_drafter (3-stage INT8)", "VRAM HBM+Lat", dr_ms, dr_floor_ms, "1-card draft window+block")

    if not rows:
        return None
    tot_meas = sum(r["measured_ms"] for r in rows)
    for r in rows:
        r["share_pct"] = round(100.0 * r["measured_ms"] / max(1e-6, tot_meas), 1)
    rows.sort(key=lambda r: r["recoverable_ms"], reverse=True)
    return {
        "gpu_model": gpu_name,
        "nc": nc,
        "eff_hbm_gbs": round(eff_hbm_gbs, 1),
        "eff_dram_gbs": round(eff_dram_gbs, 1),
        "ledger_kind": led_kind_used or f"DPROF_R{ref_r}",
        "total_measured_ms": round(tot_meas, 2),
        "total_recoverable_ms": round(sum(r["recoverable_ms"] for r in rows), 2),
        "rows": rows,
    }


def parse_stamp_bin(stamp_path: Path) -> Optional[Dict[str, Any]]:
    """Parse DSV4_STAMP=4 binary %globaltimer dump (X2 & X5 barriers + per-layer skew hotspots + raw calibrated data)."""
    if not stamp_path.is_file():
        return None
    raw = stamp_path.read_bytes()
    if len(raw) < 24:
        return None
    magic, ver, steps, nc, nl, slots = struct.unpack("<6I", raw[:24])
    if magic != 0x34565344 or steps == 0 or nc < 2 or nl == 0 or slots < 2:
        return None
    expected = 24 + steps * nc * nl * slots * 8
    if len(raw) < expected:
        return None
    vals = struct.unpack(f"<{steps * nc * nl * slots}Q", raw[24:expected])

    def get(st: int, r: int, l: int, sl: int) -> int:
        return vals[(((st * nc + r) * nl + l) * slots) + sl]

    def analyze_pair(pre_sl: int, post_sl: int) -> Optional[Dict[str, Any]]:
        if post_sl >= slots:
            return None
        offsets = [0.0] * nc
        for r in range(1, nc):
            diffs = []
            for st in range(steps):
                for l in range(nl):
                    t0 = get(st, 0, l, post_sl)
                    tr = get(st, r, l, post_sl)
                    if t0 > 0 and tr > 0:
                        diffs.append(float(tr - t0))
            if not diffs:
                return None
            offsets[r] = median_val(diffs)

        skew_us_list: List[float] = []
        layer_skews: List[List[float]] = [[] for _ in range(nl)]
        rank_wait_us: List[List[float]] = [[] for _ in range(nc)]
        slowest_counts = [0] * nc
        for st in range(steps):
            for l in range(nl):
                pre_cal = []
                valid = True
                for r in range(nc):
                    t0 = get(st, r, l, pre_sl)
                    t1 = get(st, r, l, post_sl)
                    if t0 == 0 or t1 == 0 or t1 < t0:
                        valid = False
                        break
                    pre_cal.append((float(t0) - offsets[r]) / 1000.0)
                    rank_wait_us[r].append(float(t1 - t0) / 1000.0)
                if not valid:
                    continue
                sk = max(pre_cal) - min(pre_cal)
                skew_us_list.append(sk)
                layer_skews[l].append(sk)
                slowest_counts[max(range(nc), key=lambda r: pre_cal[r])] += 1

        if not skew_us_list:
            return None
        per_layer = [
            {"l": l, "med_us": round(median_val(layer_skews[l]), 2), "p95_us": round(percentile_val(layer_skews[l], 0.95), 2)}
            for l in range(nl) if layer_skews[l]
        ]
        worst_layers = sorted(per_layer, key=lambda x: x["med_us"], reverse=True)[:8]
        return {
            "offsets_us": [round(o / 1000.0, 2) for o in offsets],
            "median_skew_us": round(median_val(skew_us_list), 2),
            "p95_skew_us": round(percentile_val(skew_us_list, 0.95), 2),
            "mean_skew_us": round(sum(skew_us_list) / len(skew_us_list), 2),
            "rank_median_wait_us": [round(median_val(w), 2) for w in rank_wait_us],
            "slowest_rank_counts": slowest_counts,
            "worst_layers": worst_layers,
        }

    x2 = analyze_pair(0, 1)
    if x2 is None:
        return None
    x5 = analyze_pair(2, 3) if slots >= 4 else None
    return {
        "steps": steps,
        "nc": nc,
        "nl": nl,
        "offsets_us": x2["offsets_us"],
        "median_x2_skew_us": x2["median_skew_us"],
        "p95_x2_skew_us": x2["p95_skew_us"],
        "mean_x2_skew_us": x2["mean_skew_us"],
        "rank_median_x2_wait_us": x2["rank_median_wait_us"],
        "slowest_rank_counts": x2["slowest_rank_counts"],
        "worst_x2_layers": x2["worst_layers"],
        "x5": x5,
    }


def export_perfetto_stamps(stamp_path: Path, out_json: Path, max_steps: int = 8) -> bool:
    """Export calibrated multi-GPU %globaltimer X2 wait spans to Chrome Trace / Perfetto JSON."""
    if not stamp_path.is_file():
        return False
    raw = stamp_path.read_bytes()
    if len(raw) < 24:
        return False
    magic, _, steps, nc, nl, slots = struct.unpack("<6I", raw[:24])
    if magic != 0x34565344 or steps == 0 or nc < 2 or nl == 0 or slots < 2:
        return False
    expected = 24 + steps * nc * nl * slots * 8
    if len(raw) < expected:
        return False
    vals = struct.unpack(f"<{steps * nc * nl * slots}Q", raw[24:expected])

    def get(st: int, r: int, l: int, sl: int) -> int:
        return vals[(((st * nc + r) * nl + l) * slots) + sl]

    offsets = [0.0] * nc
    for r in range(1, nc):
        diffs = [float(get(st, r, l, 1) - get(st, 0, l, 1)) for st in range(steps) for l in range(nl) if get(st, 0, l, 1) > 0 and get(st, r, l, 1) > 0]
        offsets[r] = median_val(diffs)

    t_base = None
    events = []
    for r in range(nc):
        events.append({"name": "process_name", "ph": "M", "pid": r, "tid": 0, "args": {"name": f"GPU {r} (%globaltimer)"}})
    for st in range(min(steps, max_steps)):
        for l in range(nl):
            for r in range(nc):
                t0 = get(st, r, l, 0)
                t1 = get(st, r, l, 1)
                if t0 == 0 or t1 == 0 or t1 < t0:
                    continue
                c0 = (float(t0) - offsets[r]) / 1000.0
                c1 = (float(t1) - offsets[r]) / 1000.0
                if t_base is None:
                    t_base = c0
                events.append({
                    "name": f"L{l:02d}_X2_wait",
                    "cat": "p2p_x2",
                    "ph": "X",
                    "pid": r,
                    "tid": 0,
                    "ts": round(c0 - t_base, 2),
                    "dur": round(max(0.5, c1 - c0), 2),
                    "args": {"step": st, "layer": l, "wait_us": round(c1 - c0, 2)},
                })
    if len(events) <= nc:
        return False
    out_json.write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ms"}))
    return True


def export_perfetto_decode_trace(trace_jsonl: Path, out_json: Path, max_steps_per_prompt: int = 40) -> bool:
    """Export Probe G decode_step + per-layer JSONL trace to Perfetto / Chrome Trace JSON (ui.perfetto.dev)."""
    grouped = parse_trace_jsonl(trace_jsonl)
    if not grouped:
        return False
    events = [
        {"name": "process_name", "ph": "M", "pid": 1, "tid": 1, "args": {"name": "DSV4.1 Decode Timeline"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 1, "args": {"name": "Pass Phases (Wall)"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 2, "args": {"name": "GPU Route-Wait (40L)"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 3, "args": {"name": "CPU Cold Lane (40L)"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 4, "args": {"name": "Engram (L1+L14)"}},
    ]
    t_us = 0.0
    n_written = 0
    for tag, recs in grouped.items():
        steps = [r for r in recs if r.get("type") != "first_token"][:max_steps_per_prompt]
        if not steps:
            continue
        for s in steps:
            wall_us = float(s.get("wall_ms", 0.0)) * 1000.0
            if wall_us <= 0:
                continue
            r_val = int(s.get("R", 1))
            acc = int(s.get("acc", 0))
            draft_us = float(s.get("draft_ms", 0.0)) * 1000.0
            head_us = float(s.get("head_ms", 0.0)) * 1000.0
            cmt_us = float(s.get("commit_ms", 0.0)) * 1000.0
            nc = int(s.get("ncold", 0))
            nh = int(s.get("nhot", 0))
            hit_p = 100.0 * nh / max(1, nh + nc)
            pf_h = int(s.get("pf_hit", 0))
            pf_t = int(s.get("pf_tot", 0))
            step_tps = (acc + 1) * 1e6 / max(1.0, wall_us)

            events.append({
                "name": f"{tag}:step{s.get('idx', n_written)} R={r_val} acc={acc}",
                "cat": "pass", "ph": "X", "pid": 1, "tid": 1,
                "ts": round(t_us, 1), "dur": round(wall_us, 1),
                "args": {"pos": s.get("pos", 0), "R": r_val, "acc": acc, "hit_pct": round(hit_p, 1), "lane_gb_s": s.get("lane_gb_s", 0)},
            })
            # Counter tracks for visual bottleneck correlation in Perfetto
            events.append({"name": "Step tok/s", "ph": "C", "pid": 1, "ts": round(t_us, 1), "args": {"tok_s": round(step_tps, 1)}})
            events.append({"name": "VRAM Hit %", "ph": "C", "pid": 1, "ts": round(t_us, 1), "args": {"hit_pct": round(hit_p, 1)}})
            events.append({"name": "Cold Experts & Lane GB/s", "ph": "C", "pid": 1, "ts": round(t_us, 1), "args": {"cold": nc, "lane_gb_s": round(float(s.get("lane_gb_s", 0.0)), 1)}})
            if pf_t > 0:
                events.append({"name": "L3 Prefetch Hit %", "ph": "C", "pid": 1, "ts": round(t_us, 1), "args": {"pf_hit_pct": round(100.0 * pf_h / pf_t, 1)}})
            beh_s = s.get("beh")
            if isinstance(beh_s, dict):
                events.append({"name": "Logit Entropy (bits)", "ph": "C", "pid": 1, "ts": round(t_us, 1), "args": {"acc_ent_bits": round(float(beh_s.get("ent", 0.0)), 3)}})
                events.append({"name": "Logit Top1-Top2 Margin", "ph": "C", "pid": 1, "ts": round(t_us, 1), "args": {"acc_margin": round(float(beh_s.get("mgn", 0.0)), 3)}})
                if float(beh_s.get("rej_ent", -1.0)) >= 0.0:
                    events.append({"name": "Rejection-Point Entropy (bits)", "ph": "C", "pid": 1, "ts": round(t_us, 1), "args": {"rej_ent_bits": round(float(beh_s.get("rej_ent", 0.0)), 3)}})

            # Sub-layer slices when DSV4_XRAY_LAYER_TRACE=1 is embedded
            cur = t_us
            layers = s.get("layers", [])
            if layers:
                for ly in layers:
                    lid = int(ly.get("l", 0))
                    r_us = float(ly.get("r", 0.0)) * 1000.0
                    ln_us = float(ly.get("ln", 0.0)) * 1000.0
                    eg_us = float(ly.get("eg", 0.0)) * 1000.0
                    if eg_us > 1.0:
                        events.append({"name": f"L{lid:02d}_eg", "cat": "engram", "ph": "X", "pid": 1, "tid": 4, "ts": round(cur, 1), "dur": round(eg_us, 1)})
                    if r_us > 1.0:
                        events.append({"name": f"L{lid:02d}_gpu", "cat": "gpu_route", "ph": "X", "pid": 1, "tid": 2, "ts": round(cur, 1), "dur": round(r_us, 1), "args": {"hot": ly.get("h", 0)}})
                    cur += r_us
                    if ln_us > 1.0:
                        events.append({"name": f"L{lid:02d}_cpu", "cat": "cpu_lane", "ph": "X", "pid": 1, "tid": 3, "ts": round(cur, 1), "dur": round(ln_us, 1), "args": {"cold": ly.get("c", 0), "ucold": ly.get("u", 0)}})
                    cur += ln_us
            else:
                r_us = float(s.get("route_ms", 0.0)) * 1000.0
                ln_us = float(s.get("lane_ms", 0.0)) * 1000.0
                events.append({"name": "gpu_route_40L", "cat": "gpu_route", "ph": "X", "pid": 1, "tid": 2, "ts": round(cur, 1), "dur": round(r_us, 1)})
                events.append({"name": "cpu_lane_40L", "cat": "cpu_lane", "ph": "X", "pid": 1, "tid": 3, "ts": round(cur + r_us, 1), "dur": round(ln_us, 1)})
                cur += r_us + ln_us
            if head_us > 1.0:
                events.append({"name": "lm_head", "cat": "head", "ph": "X", "pid": 1, "tid": 2, "ts": round(cur, 1), "dur": round(head_us, 1)})
                cur += head_us
            if cmt_us > 1.0:
                events.append({"name": "tier_commit", "cat": "commit", "ph": "X", "pid": 1, "tid": 3, "ts": round(cur, 1), "dur": round(cmt_us, 1)})
                cur += cmt_us
            if draft_us > 1.0:
                events.append({"name": "dspark_draft", "cat": "draft", "ph": "X", "pid": 1, "tid": 2, "ts": round(cur, 1), "dur": round(draft_us, 1)})
            t_us += wall_us + 200.0
            n_written += 1
        t_us += 2000.0  # visual gap between prompts
    if n_written == 0:
        return False
    out_json.write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ms"}))
    return True


def _simulate_cache_policies(access_seq: List[int], capacity: int, init_res: List[int]) -> Dict[str, float]:
    """Compare Static-Top-K, LRU, LFU, and Belady Optimal Clairvoyant Oracle on exact routing trace."""
    n = len(access_seq)
    if n == 0 or capacity <= 0:
        return {"static_opt_pct": 0.0, "lru_pct": 0.0, "lfu_pct": 0.0, "belady_pct": 0.0}
    cap = min(capacity, NE)
    seed_set = list(dict.fromkeys(init_res))[:cap]

    # 1. Static Hindsight Top-cap ceiling
    freq = collections.Counter(access_seq)
    top_static = {e for e, _ in freq.most_common(cap)}
    static_hits = sum(1 for e in access_seq if e in top_static)

    # 2. LRU (starting from exact initial VRAM residency)
    lru: "collections.OrderedDict[int, None]" = collections.OrderedDict((e, None) for e in seed_set)
    lru_hits = 0
    for e in access_seq:
        if e in lru:
            lru_hits += 1
            lru.move_to_end(e)
        else:
            if len(lru) >= cap:
                lru.popitem(last=False)
            lru[e] = None

    # 3. LFU (decayed frequency with recency tiebreak, starting from initial VRAM residency)
    lfu_set = set(seed_set)
    lfu_cnt: Dict[int, float] = {e: 1.0 for e in seed_set}
    lfu_last: Dict[int, int] = {e: -1 for e in seed_set}
    lfu_hits = 0
    for step_i, e in enumerate(access_seq):
        lfu_cnt[e] = lfu_cnt.get(e, 0.0) + 1.0
        lfu_last[e] = step_i
        if e in lfu_set:
            lfu_hits += 1
        else:
            if len(lfu_set) >= cap:
                victim = min(lfu_set, key=lambda x: (lfu_cnt.get(x, 0.0), lfu_last.get(x, -1)))
                lfu_set.remove(victim)
            lfu_set.add(e)

    # 4. Belady's Optimal Clairvoyant Eviction (O(N log C) via lazy max-heap on next-use index)
    inf = n + 1
    next_use = [inf] * n
    last_seen: Dict[int, int] = {}
    for i in range(n - 1, -1, -1):
        e = access_seq[i]
        if e in last_seen:
            next_use[i] = last_seen[e]
        last_seen[e] = i

    bel_set = set(seed_set)
    bel_heap: List[Tuple[int, int]] = []
    bel_next: Dict[int, int] = {}
    for e in seed_set:
        nu = last_seen.get(e, inf)
        bel_next[e] = nu
        heapq.heappush(bel_heap, (-nu, e))
    bel_hits = 0
    for i, e in enumerate(access_seq):
        nu = next_use[i]
        if e in bel_set:
            bel_hits += 1
            bel_next[e] = nu
            heapq.heappush(bel_heap, (-nu, e))
        else:
            if len(bel_set) >= cap:
                while bel_heap:
                    neg_p, cand = heapq.heappop(bel_heap)
                    if cand in bel_set and bel_next.get(cand, -1) == -neg_p:
                        bel_set.remove(cand)
                        break
            bel_set.add(e)
            bel_next[e] = nu
            heapq.heappush(bel_heap, (-nu, e))

    return {
        "static_opt_pct": round(100.0 * static_hits / n, 2),
        "lru_pct": round(100.0 * lru_hits / n, 2),
        "lfu_pct": round(100.0 * lfu_hits / n, 2),
        "belady_pct": round(100.0 * bel_hits / n, 2),
    }


def parse_futrec_files(out_dir: Path) -> Optional[Dict[str, Any]]:
    """Parse DSV4_FUTREC binary traces (MoEWatch + Routing-Entropy + Belady Optimal Cache Oracle)."""
    files = sorted(out_dir.glob("futrec_*.bin"))
    if not files:
        return None

    # Per-layer decode accumulators
    layer_access: List[List[int]] = [[] for _ in range(NL)]
    layer_init_res: List[Optional[List[int]]] = [None] * NL
    layer_cap_sum = [0] * NL
    layer_cap_cnt = [0] * NL
    layer_act_hits = [0] * NL
    layer_act_tot = [0] * NL
    layer_pend_misses = [0] * NL
    layer_pred_hit = [0] * NL
    layer_pred_tot = [0] * NL
    layer_pass_sets: List[List[set]] = [[] for _ in range(NL)]

    # Speculative cold-expert tax tracking (correlate Tag 1 layer passes with Tag 2 commits)
    pending_pass_layers: List[Tuple[int, int, List[int], List[int]]] = []  # (l, R, ids, res_bitmap)
    spec_acc_cold = 0
    spec_rej_cold = 0
    spec_rej_uniq_cold = 0
    spec_commits = 0
    prefill_chunks = 0

    for fp in files:
        raw = fp.read_bytes()
        nwords = len(raw) // 4
        if nwords == 0:
            continue
        words = struct.unpack(f"<{nwords}i", raw[: nwords * 4])
        pos = 0
        while pos < nwords:
            tag = words[pos]
            if tag == 1:
                if pos + 6 > nwords:
                    break
                l = words[pos + 1]
                R = words[pos + 2]
                npred = words[pos + 5]
                need = 6 + R * TOPK + npred + 12 + 12
                if pos + need > nwords or not (0 <= l < NL) or R <= 0 or npred < 0:
                    break
                p_ids = pos + 6
                p_pred = p_ids + R * TOPK
                p_res = p_pred + npred
                p_pend = p_res + 12
                ids = list(words[p_ids : p_ids + R * TOPK])
                preds = set(e for e in words[p_pred : p_pred + npred] if 0 <= e < NE)
                res_bm = [words[p_res + k] & 0xFFFFFFFF for k in range(12)]
                pend_bm = [words[p_pend + k] & 0xFFFFFFFF for k in range(12)]
                pos += need

                res_list = []
                for k in range(12):
                    m = res_bm[k]
                    while m:
                        lsb = m & -m
                        res_list.append((k << 5) + (lsb.bit_length() - 1))
                        m ^= lsb
                if layer_init_res[l] is None:
                    layer_init_res[l] = res_list
                layer_cap_sum[l] += len(res_list)
                layer_cap_cnt[l] += 1

                valid_ids = [e for e in ids if 0 <= e < NE]
                layer_access[l].extend(valid_ids)
                layer_pass_sets[l].append(set(valid_ids))
                for e in valid_ids:
                    layer_act_tot[l] += 1
                    is_res = bool(res_bm[e >> 5] & (1 << (e & 31)))
                    if is_res:
                        layer_act_hits[l] += 1
                    else:
                        if pend_bm[e >> 5] & (1 << (e & 31)):
                            layer_pend_misses[l] += 1
                        if npred > 0:
                            layer_pred_tot[l] += 1
                            if e in preds:
                                layer_pred_hit[l] += 1
                pending_pass_layers.append((l, R, ids, res_bm))
            elif tag == 2:
                if pos + 7 > nwords:
                    break
                R = words[pos + 1]
                na = words[pos + 2]
                need = 7 + R + na
                if pos + need > nwords or R <= 0 or na < 0:
                    break
                pos += need
                spec_commits += 1
                # Charge cold experts in rows [0..na-1] as accepted, rows [na..R-1] as rejected speculative tax
                for l_i, r_i, ids_i, res_bm in pending_pass_layers:
                    if r_i != R:
                        continue
                    acc_cold_set = set()
                    rej_cold_set = set()
                    for row in range(r_i):
                        for k in range(TOPK):
                            e = ids_i[row * TOPK + k]
                            if not (0 <= e < NE):
                                continue
                            if not (res_bm[e >> 5] & (1 << (e & 31))):
                                if row < na:
                                    spec_acc_cold += 1
                                    acc_cold_set.add(e)
                                else:
                                    spec_rej_cold += 1
                                    rej_cold_set.add(e)
                    spec_rej_uniq_cold += len(rej_cold_set - acc_cold_set)
                pending_pass_layers.clear()
            elif tag == 3:
                need = 4 + NE
                if pos + need > nwords:
                    break
                prefill_chunks += 1
                pos += need
            else:
                break

    tot_acc = sum(layer_act_tot)
    if tot_acc == 0:
        return None

    per_layer = []
    tot_static = tot_lru = tot_lfu = tot_bel = 0.0
    tot_norm_ent = 0.0
    tot_gini = 0.0
    tot_dead = 0
    tot_slots = 0
    ws_windows = [1, 4, 16, 64]
    ws_acc = {w: [] for w in ws_windows}
    temporal_repeat_num = 0
    temporal_repeat_den = 0

    for l in range(NL):
        seq = layer_access[l]
        if not seq:
            continue
        cap = max(1, int(round(layer_cap_sum[l] / max(1, layer_cap_cnt[l]))))
        tot_slots += cap
        act_pct = round(100.0 * layer_act_hits[l] / max(1, layer_act_tot[l]), 2)
        sim = _simulate_cache_policies(seq, cap, layer_init_res[l] or [])

        # Router entropy, effective experts e^H, Gini, dead experts (MoEWatch / Routing-Entropy)
        cnt = collections.Counter(seq)
        m = len(seq)
        h_nat = -sum((c / m) * math.log(c / m) for c in cnt.values() if c > 0)
        norm_ent = h_nat / math.log(NE)
        eff_ex = math.exp(h_nat)
        full_counts = [cnt.get(e, 0) for e in range(NE)]
        gini = gini_coeff(full_counts)
        dead = sum(1 for c in full_counts if c == 0)
        max_to_mean = (max(full_counts) / (m / NE)) if m > 0 else 0.0

        # Working-set size over rolling windows of W passes & 1-step temporal overlap
        psets = layer_pass_sets[l]
        for w in ws_windows:
            if len(psets) >= w:
                sizes = [len(set().union(*psets[i : i + w])) for i in range(0, len(psets) - w + 1, max(1, w // 2))]
                ws_acc[w].append(sum(sizes) / len(sizes))
        for i in range(1, len(psets)):
            if psets[i]:
                temporal_repeat_num += len(psets[i] & psets[i - 1])
                temporal_repeat_den += len(psets[i])

        tot_static += sim["static_opt_pct"] * layer_act_tot[l]
        tot_lru += sim["lru_pct"] * layer_act_tot[l]
        tot_lfu += sim["lfu_pct"] * layer_act_tot[l]
        tot_bel += sim["belady_pct"] * layer_act_tot[l]
        tot_norm_ent += norm_ent
        tot_gini += gini
        tot_dead += dead

        per_layer.append({
            "l": l, "slots": cap, "accesses": layer_act_tot[l],
            "actual_hit_pct": act_pct, "static_opt_pct": sim["static_opt_pct"],
            "lru_pct": sim["lru_pct"], "lfu_pct": sim["lfu_pct"], "belady_pct": sim["belady_pct"],
            "belady_gap_pct": round(sim["belady_pct"] - act_pct, 2),
            "pend_miss_pct": round(100.0 * layer_pend_misses[l] / max(1, layer_act_tot[l] - layer_act_hits[l]), 1),
            "pred_recall_pct": round(100.0 * layer_pred_hit[l] / max(1, layer_pred_tot[l]), 1) if layer_pred_tot[l] > 0 else 0.0,
            "norm_entropy": round(norm_ent, 4), "eff_experts": round(eff_ex, 1),
            "gini": round(gini, 3), "max_to_mean": round(max_to_mean, 1), "dead_experts": dead,
        })

    n_l = max(1, len(per_layer))
    actual_glob = round(100.0 * sum(layer_act_hits) / tot_acc, 2)
    belady_glob = round(tot_bel / tot_acc, 2)
    tot_cold_all = spec_acc_cold + spec_rej_cold
    return {
        "files": len(files),
        "decode_accesses": tot_acc,
        "commits": spec_commits,
        "prefill_chunks": prefill_chunks,
        "mean_slots_per_layer": round(tot_slots / n_l, 1),
        "actual_hit_pct": actual_glob,
        "static_opt_pct": round(tot_static / tot_acc, 2),
        "lru_pct": round(tot_lru / tot_acc, 2),
        "lfu_pct": round(tot_lfu / tot_acc, 2),
        "belady_pct": belady_glob,
        "belady_gap_pct": round(belady_glob - actual_glob, 2),
        "pend_miss_pct": round(100.0 * sum(layer_pend_misses) / max(1, tot_acc - sum(layer_act_hits)), 2),
        "pred_cold_recall_pct": round(100.0 * sum(layer_pred_hit) / max(1, sum(layer_pred_tot)), 2) if sum(layer_pred_tot) > 0 else 0.0,
        "mean_norm_entropy": round(tot_norm_ent / n_l, 4),
        "mean_gini": round(tot_gini / n_l, 3),
        "mean_dead_experts": round(tot_dead / n_l, 1),
        "temporal_1step_overlap_pct": round(100.0 * temporal_repeat_num / max(1, temporal_repeat_den), 1),
        "working_set_mean": {str(w): round(sum(v) / len(v), 1) for w, v in ws_acc.items() if v},
        "spec_cold_tax": {
            "accepted_cold": spec_acc_cold,
            "rejected_cold": spec_rej_cold,
            "rejected_unique_cold": spec_rej_uniq_cold,
            "rejected_cold_share_pct": round(100.0 * spec_rej_cold / max(1, tot_cold_all), 1),
        },
        "worst_belady_gap_layers": sorted(per_layer, key=lambda x: x["belady_gap_pct"], reverse=True)[:10],
        "layers": per_layer,
    }


def parse_trace_jsonl(trace_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Group trace JSONL into per-prompt case sequences using first_token delimiters."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    if not trace_path.is_file():
        return grouped
    cur_tag = "default"
    for ln in trace_path.read_text(errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if rec.get("type") == "first_token":
            cur_tag = str(rec.get("tag", "default"))
            grouped.setdefault(cur_tag, []).append(rec)
        else:
            grouped.setdefault(cur_tag, []).append(rec)
    return grouped


def write_step_by_step_report(out_dir: Path, model_name: str, decode_fn=None) -> Dict[str, Any]:
    """Render step_by_step_report.md + step_summary.json + greedy DSpark-vs-Plain parity audit + Perfetto JSONs."""
    traces = {}
    metas = {}
    for mode in ("dspark", "plain"):
        tp = out_dir / f"trace_{mode}.jsonl"
        mp = out_dir / f"g_{mode}_cases.json"
        if tp.is_file():
            traces[mode] = parse_trace_jsonl(tp)
            export_perfetto_decode_trace(tp, out_dir / f"perfetto_decode_{mode}.json")
        if mp.is_file():
            metas[mode] = {c["tag"]: c for c in json.loads(mp.read_text())}
    if not traces:
        return {"rows": [], "greedy_parity": [], "speedups": []}

    step_summary = []
    md = [f"# DeepSeek-V4.1-Flash Step-by-Step Flight Recorder (`{model_name}`, X-Ray v{XRAY_VERSION})\n"]
    md.append("## 1. Side-by-Side Summary (DSpark vs Plain, Natural Unpadded Prompts)")
    md.append("| Prompt | Mode | Prompt Toks | Gen Toks | Passes | Mean R | Mean Acc | Prefill ms | Mean Wall ms | Mean Route ms | Mean Lane ms | Mean Hit% | Rep4 | Net tok/s |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    all_tags = []
    for mode in ("dspark", "plain"):
        for t in traces.get(mode, {}):
            if t not in all_tags:
                all_tags.append(t)

    net_by_tag: Dict[str, Dict[str, float]] = {}
    for tag in all_tags:
        for mode in ("dspark", "plain"):
            recs = traces.get(mode, {}).get(tag, [])
            if not recs:
                continue
            ft = next((r for r in recs if r.get("type") == "first_token"), None)
            steps = [r for r in recs if r.get("type") != "first_token"]
            if not steps:
                continue
            meta = metas.get(mode, {}).get(tag, {})
            n = len(steps)
            tot_w = sum(float(s.get("wall_ms", 0.0)) for s in steps)
            tot_tok = sum(int(s.get("acc", 0)) + 1 for s in steps)
            tot_c = sum(int(s.get("ncold", 0)) for s in steps)
            tot_h = sum(int(s.get("nhot", 0)) for s in steps)
            hit_p = 100.0 * tot_h / max(1, tot_h + tot_c)
            net_tps = meta.get("net_tok_s", round(tot_tok * 1000.0 / max(1e-6, tot_w), 2))
            pf_ms = float(ft["pf_ms"]) if ft else float(meta.get("pf_ms", 0.0))
            plen = int(ft["prompt_len"]) if ft else int(meta.get("prompt_len", 0))
            rep4 = float(meta.get("behavior", {}).get("rep4", 0.0))
            row = {
                "tag": tag, "drafter": mode, "prompt_len": plen, "steps": n, "toks": tot_tok + 1,
                "mean_r": round(sum(float(s.get("R", 1)) for s in steps) / n, 2),
                "mean_acc": round(sum(float(s.get("acc", 0)) for s in steps) / n, 2),
                "pf_ms": round(pf_ms, 2),
                "mean_wall_ms": round(tot_w / n, 2),
                "mean_route_ms": round(sum(float(s.get("route_ms", 0.0)) for s in steps) / n, 2),
                "mean_lane_ms": round(sum(float(s.get("lane_ms", 0.0)) for s in steps) / n, 2),
                "mean_hit_pct": round(hit_p, 1),
                "rep4": rep4,
                "net_tok_s": net_tps,
            }
            step_summary.append(row)
            net_by_tag.setdefault(tag, {})[mode] = float(net_tps)
            md.append(
                f"| `{tag}` | `{mode}` | {plen} | {row['toks']} | {n} | {row['mean_r']:.2f} | {row['mean_acc']:.2f} | "
                f"{row['pf_ms']:.1f} | {row['mean_wall_ms']:.2f} | {row['mean_route_ms']:.2f} | {row['mean_lane_ms']:.2f} | "
                f"{row['mean_hit_pct']:.1f}% | {rep4:.3f} | **{row['net_tok_s']:.2f}** |"
            )

    # Speedup + Greedy DSpark-vs-Plain token parity audit
    speedups = []
    greedy_parity = []
    if net_by_tag:
        md.append("\n## 2. Speculative Net Speedup & Greedy Token-Parity Audit (`T=0.0`)")
        md.append("| Prompt | DSpark tok/s | Plain tok/s | Net Speedup | Greedy Prefix Match | Token Agreement | First Diff |")
        md.append("|---|---:|---:|---:|---:|---:|---|")
        for tag in all_tags:
            ds_t = net_by_tag.get(tag, {}).get("dspark", 0.0)
            pl_t = net_by_tag.get(tag, {}).get("plain", 0.0)
            sp = round(ds_t / pl_t, 2) if (ds_t > 0 and pl_t > 0) else 0.0
            speedups.append({"tag": tag, "dspark_tok_s": ds_t, "plain_tok_s": pl_t, "speedup_x": sp})
            ds_m = metas.get("dspark", {}).get(tag, {})
            pl_m = metas.get("plain", {}).get(tag, {})
            if tag.endswith("T0p0") and ds_m.get("gen_ids") and pl_m.get("gen_ids"):
                cmp = compare_greedy_tokens(ds_m["gen_ids"], pl_m["gen_ids"], decode_fn)
                cmp["tag"] = tag
                greedy_parity.append(cmp)
                fd = "EXACT" if cmp["first_diff_idx"] < 0 else f"idx={cmp['first_diff_idx']} (`{cmp.get('dspark_tok')}` vs `{cmp.get('plain_tok')}`)"
                md.append(f"| `{tag}` | {ds_t:.2f} | {pl_t:.2f} | **{sp:.2f}x** | {cmp['exact_prefix']}/{cmp['compared']} | {cmp['match_pct']:.1f}% | {fd} |")
            else:
                md.append(f"| `{tag}` | {ds_t:.2f} | {pl_t:.2f} | **{sp:.2f}x** | — (T>0) | — | — |")

    md.append("\n## 3. Cold-Start (Passes 1-3) vs Warmup (Passes 4-10) vs Steady-State (Passes 11+)")
    md.append("| Prompt | Mode | Phase | Passes | Mean R | Mean Acc | Wall ms | Draft ms | Route ms | Lane ms | Eg ms | Hit% | Tok/s |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag in all_tags:
        for mode in ("dspark", "plain"):
            steps = [r for r in traces.get(mode, {}).get(tag, []) if r.get("type") != "first_token"]
            if not steps:
                continue
            for pname, sl in [("Passes 1-3", steps[:3]), ("Passes 4-10", steps[3:10]), ("Passes 11+", steps[10:])]:
                if not sl:
                    continue
                k = len(sl)
                tw = sum(float(s.get("wall_ms", 0.0)) for s in sl)
                ta = sum(int(s.get("acc", 0)) + 1 for s in sl)
                tc = sum(int(s.get("ncold", 0)) for s in sl)
                th = sum(int(s.get("nhot", 0)) for s in sl)
                md.append(
                    f"| `{tag}` | `{mode}` | {pname} | {k} | {sum(s['R'] for s in sl)/k:.2f} | {sum(s['acc'] for s in sl)/k:.2f} | "
                    f"{tw/k:.2f} | {sum(s.get('draft_ms', 0) for s in sl)/k:.2f} | {sum(s.get('route_ms', 0) for s in sl)/k:.2f} | "
                    f"{sum(s.get('lane_ms', 0) for s in sl)/k:.2f} | {sum(s.get('eg_ms', 0) for s in sl)/k:.2f} | "
                    f"{100.0 * th / max(1, th + tc):.1f}% | {ta * 1000.0 / max(1e-6, tw):.2f} |"
                )

    md.append("\n## 4. Full Step-by-Step Flight Tables (First 30 Passes per Prompt/Mode)")
    for tag in all_tags:
        for mode in ("dspark", "plain"):
            recs = traces.get(mode, {}).get(tag, [])
            steps = [r for r in recs if r.get("type") != "first_token"]
            if not steps:
                continue
            ft = next((r for r in recs if r.get("type") == "first_token"), None)
            md.append(f"\n### `{tag}` (`{mode}`)")
            if ft:
                md.append(f"- **Token #1**: `prompt_len={ft['prompt_len']}`, `first_tok={ft['first_tok']}`, `pf_ms={ft['pf_ms']:.2f} ms`")
            md.append("| Step | Pos | R | Acc | Wall | Draft | Route | Lane | Head | Cmt | Eg | Hit% | Cold | UCol | MB | GB/s | PF H/T | Step tok/s | Cum | p_cal |")
            md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|")
            cum = 1
            for idx, s in enumerate(steps[:30], 1):
                acc = int(s.get("acc", 0))
                cum += acc + 1
                nc = int(s.get("ncold", 0))
                nh = int(s.get("nhot", 0))
                hp = 100.0 * nh / max(1, nh + nc)
                wm = float(s.get("wall_ms", 0.0))
                stps = (acc + 1) * 1000.0 / max(1e-6, wm)
                pc = ",".join(f"{float(x):.2f}" for x in s.get("p_cal", []))
                md.append(
                    f"| {idx} | {s.get('pos', 0)} | {s.get('R', 1)} | {acc} | {wm:.2f} | {s.get('draft_ms', 0):.2f} | "
                    f"{s.get('route_ms', 0):.2f} | {s.get('lane_ms', 0):.2f} | {s.get('head_ms', 0):.2f} | "
                    f"{s.get('commit_ms', 0):.2f} | {s.get('eg_ms', 0):.2f} | {hp:.1f}% | {nc} | {s.get('ucold', 0)} | "
                    f"{s.get('lane_mb', 0):.1f} | {s.get('lane_gb_s', 0):.1f} | {s.get('pf_hit', 0)}/{s.get('pf_tot', 0)} | "
                    f"{stps:.1f} | {cum} | `{pc}` |"
                )

    (out_dir / "step_summary.json").write_text(json.dumps({"rows": step_summary, "speedups": speedups, "greedy_parity": greedy_parity}, indent=2))
    (out_dir / "step_by_step_report.md").write_text("\n".join(md) + "\n")
    return {"rows": step_summary, "speedups": speedups, "greedy_parity": greedy_parity}


# ============================================================================
# Section 5: Master Report Builder & 28 Automated Anomaly Detectors
# ============================================================================

def parse_and_report(out_dir: Path, model_name: str, max_power_w: float = 290.0, max_clock_mhz: float = 1600.0) -> Dict[str, Any]:
    main_log = (out_dir / "main.log").read_text(errors="replace") if (out_dir / "main.log").is_file() else ""
    f_log = (out_dir / "f_dprof.log").read_text(errors="replace") if (out_dir / "f_dprof.log").is_file() else ""
    g_ds_log = (out_dir / "g_dspark.log").read_text(errors="replace") if (out_dir / "g_dspark.log").is_file() else ""
    main_data = json.loads((out_dir / "main_cases.json").read_text()) if (out_dir / "main_cases.json").is_file() else {"cases": {}}

    startup: Dict[str, Any] = {"vram_free_gb": {}, "verify_lines": [], "swapchk_lines": [], "lines": [], "dram_bw_gbs": 0.0}
    for line in main_log.splitlines():
        s = line.strip()
        if s.startswith("[verify]"):
            startup["verify_lines"].append(s)
        if "SWAPCHK:" in s:
            startup["swapchk_lines"].append(s)
        if any(
            k in s
            for k in (
                "native lossless ckpt:", "MXFP4 VRAM experts:", "exchange test passed",
                "compressed K/V rows:", "expert split:", "engram:", "host RAM plan:",
                "swap tier:", "CPU lane:", "prefill CPU experts:", "engine ready in",
                "memory at ready:", "WARNING", "prefill prefetch arena", "non-P2P hostx",
                "RoPE:", "context reservation:", "DRAM BW",
            )
        ):
            startup["lines"].append(s)
        mdram = re.search(r"([0-9.]+)\s+GB/s", s)
        if mdram and ("DRAM" in s or "CPU lane:" in s):
            startup["dram_bw_gbs"] = max(startup["dram_bw_gbs"], float(mdram.group(1)))
        m1 = re.match(r"card (\d+): used ([0-9.]+) GB of ([0-9.]+), free ([0-9.]+)", s)
        m2 = re.match(r"card (\d+): \d+ expert slots \(([0-9.]+) GB\), free before ([0-9.]+) GB", s)
        if m1:
            startup["vram_free_gb"][int(m1.group(1))] = float(m1.group(4))
        elif m2 and int(m2.group(1)) not in startup["vram_free_gb"]:
            startup["vram_free_gb"][int(m2.group(1))] = round(max(0.0, float(m2.group(3)) - float(m2.group(2))), 2)

    cases = main_data.get("cases", {})

    def build_r_table(by_r_dict: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rows = []
        for rs in sorted(by_r_dict.keys(), key=lambda x: int(x)):
            rec = by_r_dict[rs]
            if int(rec.get("calls", 0)) <= 0:
                continue
            rows.append({
                "R": int(rs), "calls": int(rec["calls"]),
                "wall_ms": float(rec.get("wall_ms", 0.0)), "draft_ms": float(rec.get("draft_ms", 0.0)),
                "route_ms": float(rec.get("route_ms", 0.0)), "lane_ms": float(rec.get("lane_ms", 0.0)),
                "head_ms": float(rec.get("head_ms", 0.0)), "engram_ms": float(rec.get("engram_ms", 0.0)),
                "cold": float(rec.get("avg_cold", 0.0)), "hot": float(rec.get("avg_hot", 0.0)),
                "lane_gb_s": float(rec.get("lane_gb_s", 0.0)),
            })
        fit: Dict[str, Any] = {}
        if len(rows) >= 2:
            xs = [float(x["R"]) for x in rows]
            a_w, b_w, r2_w = ols_linear_fit(xs, [x["wall_ms"] for x in rows])
            a_l, b_l, r2_l = ols_linear_fit(xs, [x["lane_ms"] for x in rows])
            a_g, b_g, r2_g = ols_linear_fit(xs, [x["route_ms"] for x in rows])
            # Break-even accepted tokens for each R to beat R=1 throughput
            t1 = max(0.1, a_w + b_w)
            be_acc = {str(r): round(max(0.0, (a_w + b_w * r) / t1 - 1.0), 2) for r in range(2, 7)}
            fit = {
                "wall_a_ms": round(a_w, 3), "wall_b_ms": round(b_w, 3), "wall_r2": round(r2_w, 5),
                "lane_a_ms": round(a_l, 3), "lane_b_ms": round(b_l, 3), "lane_r2": round(r2_l, 5),
                "route_a_ms": round(a_g, 3), "route_b_ms": round(b_g, 3), "route_r2": round(r2_g, 5),
                "breakeven_acc": be_acc,
            }
        return rows, fit

    r_table_1k, r_fit_1k = build_r_table(main_data.get("probeB_1k", {}))
    r_table_10k, r_fit_10k = build_r_table(main_data.get("probeB_10k", {}))
    if not r_table_1k:
        agg_r: Dict[str, Dict[str, float]] = {}
        for cn, cd in cases.items():
            if not cn.startswith("probeD_"):
                continue
            for rs, rec in cd.get("xray", {}).get("by_r", {}).items():
                c = float(rec.get("calls", 0))
                if c <= 0:
                    continue
                dst = agg_r.setdefault(rs, {"calls": 0.0, "wall_ms": 0.0, "draft_ms": 0.0, "route_ms": 0.0, "lane_ms": 0.0, "head_ms": 0.0, "engram_ms": 0.0, "avg_cold": 0.0, "avg_hot": 0.0, "lane_gb_s": 0.0})
                for k in ("wall_ms", "draft_ms", "route_ms", "lane_ms", "head_ms", "engram_ms", "avg_cold", "avg_hot", "lane_gb_s"):
                    dst[k] = (dst[k] * dst["calls"] + float(rec.get(k, 0.0)) * c) / (dst["calls"] + c)
                dst["calls"] += c
        r_table_1k, r_fit_1k = build_r_table(agg_r)

    # Parse v2.0 Deep Telemetry Subsystems
    hw_telem = parse_hw_telemetry(out_dir / "hw_telemetry.jsonl", max_power_w, max_clock_mhz)
    pprof_blocks = parse_pprof_log(main_log)
    mhist, blas_stalls, seedtier = parse_mhist_and_blaslog(main_log)
    conf_cal = parse_dspark_conf_calibration(main_log + "\n" + f_log + "\n" + g_ds_log)
    f_micro = parse_probe_f_micro(f_log)
    rank_skew = parse_stamp_bin(out_dir / "stamp_dsv4.bin")
    if rank_skew:
        export_perfetto_stamps(out_dir / "stamp_dsv4.bin", out_dir / "perfetto_gpu_stamps.json")
    roofline = build_roofline_ledger(out_dir / "qe_ledger.json", hw_telem, startup["dram_bw_gbs"], r_table_1k, f_micro, cases)
    futrec = parse_futrec_files(out_dir)
    if futrec:
        (out_dir / "futrec_analysis.json").write_text(json.dumps(futrec, indent=2))
    if hw_telem:
        (out_dir / "hw_telemetry_summary.json").write_text(json.dumps(hw_telem, indent=2))
    step_info = write_step_by_step_report(out_dir, model_name)

    # ========================================================================
    # Automated Anomaly Detection (28 Detectors: Hardware + Kernel + MoE + LLM)
    # ========================================================================
    anomalies: List[str] = []

    # 1. CRITICAL: Startup CPU-vs-GPU parity failures
    for vl in startup["verify_lines"]:
        if "FAIL" in vl and "0 FAIL" not in vl:
            anomalies.append(f"CRITICAL_CPU_VERIFY: {vl}")

    # 2. CRITICAL: Swap integrity mismatches
    for sl in startup["swapchk_lines"] + [ln.strip() for ln in f_log.splitlines() if "SWAPCHK:" in ln]:
        m = re.search(r"SWAPCHK:\s*(\d+)\s*checks,\s*(\d+)\s*mismatches", sl)
        if m and int(m.group(2)) > 0:
            anomalies.append(f"CRITICAL_SWAPCHK: {sl}")

    # 3. Hardware telemetry safety & throttling detectors (NVSentinel / throttLL-eM)
    if hw_telem:
        if hw_telem["swap_max_mb"] > 1.0:
            anomalies.append(f"SWAP_USED_LIVE: peak host swap during run = {hw_telem['swap_max_mb']:.1f} MiB")
        for gid, gs in hw_telem["gpus"].items():
            if gs["clk_viol_n"] > 0:
                anomalies.append(f"CRITICAL_CLOCK_CAP_VIOLATION: GPU {gid} exceeded {max_clock_mhz:.0f} MHz ({gs['clk_gr_max_mhz']:.0f} MHz, {gs['clk_viol_n']} samples)")
            if gs["pl_viol_n"] > 0:
                anomalies.append(f"CRITICAL_POWER_CAP_VIOLATION: GPU {gid} PL exceeded {max_power_w:.0f} W ({gs['pl_max_w']:.1f} W)")
            if gs["therm_throttle_pct"] > 1.0 or gs["temp_max_c"] >= 83.0:
                anomalies.append(f"GPU_THERMAL_THROTTLE: GPU {gid} max={gs['temp_max_c']:.1f}C, thermal_throttle={gs['therm_throttle_pct']:.1f}%")
            if gs["pwr_throttle_pct"] > 15.0:
                anomalies.append(f"GPU_POWER_THROTTLE: GPU {gid} power-capped {gs['pwr_throttle_pct']:.1f}% of run (max {gs['pwr_max_w']:.1f}W)")
            if gs["pcie_gen_max"] >= 4 and 0 < gs["pcie_gen_busy_min"] < gs["pcie_gen_max"] and gs.get("pcie_gen_busy_low_pct", 100.0) >= 10.0:
                anomalies.append(f"PCIE_LINK_DOWNTRAIN: GPU {gid} dropped to Gen{gs['pcie_gen_busy_min']} for {gs.get('pcie_gen_busy_low_pct', 0.0):.1f}% of busy samples (max Gen{gs['pcie_gen_max']})")
            if 0 < gs["pcie_width_min"] < 16:
                anomalies.append(f"PCIE_WIDTH_NARROW: GPU {gid} link width x{gs['pcie_width_min']} (< x16)")

    # 4. VRAM headroom & io_uring & host swap
    for cid, fgb in startup["vram_free_gb"].items():
        if fgb < 0.128:
            anomalies.append(f"VRAM_HEADROOM_LOW: card {cid} has only {fgb * 1024:.0f} MB free VRAM (< 128 MB)")
    if "io_uring unavailable" in main_log:
        anomalies.append("IO_URING_DISABLED: Engram fell back to sync preads (pass --security-opt seccomp=unconfined)")
    _, cur_swap_mb = read_host_mem_mb()
    if not hw_telem and cur_swap_mb > 1.0:
        anomalies.append(f"SWAP_USED: host swap used = {cur_swap_mb:.1f} MiB (> 0 B)")

    # 5-13. Per-domain decode, stragglers, L3 caps, df_pos bias, Engram & behavioral degeneration
    for cn, cd in cases.items():
        if not cn.startswith("probeD_"):
            continue
        xd = cd.get("xray", {})
        layers = xd.get("layers", [])
        eg = xd.get("engram", {})
        workers = xd.get("workers", {})
        l3 = xd.get("l3", {})
        df_pos = xd.get("df_pos", [])
        beh = cd.get("behavior", {})

        if beh:
            if float(beh.get("rep4", 0.0)) > 0.35 and "repetitive" not in cn:
                anomalies.append(f"DEGENERATION_REP4 ({cn}): 4-gram repetition={beh['rep4']:.3f}, max_consec={beh.get('max_consec')}")
            if int(beh.get("max_consec", 0)) >= 8:
                anomalies.append(f"TOKEN_STUTTER ({cn}): max consecutive identical token = {beh['max_consec']}")

        if int(workers.get("runs", 0)) > 10:
            gui = float(workers.get("gu_imbal", 1.0))
            dni = float(workers.get("dn_imbal", 1.0))
            if gui > 1.15 or dni > 1.15:
                anomalies.append(f"CPU_STRAGGLER ({cn}): gu_imbal={gui:.2f}x, dn_imbal={dni:.2f}x (> 1.15x, workers={workers.get('n')})")

        if int(l3.get("pf_cap_hits", 0)) > 20 and int(l3.get("cap_mb", 0)) > 0:
            anomalies.append(f"L3_CAP_TRUNC ({cn}): pf_cap_hits={l3['pf_cap_hits']} at cap={l3['cap_mb']} MB (L3={l3.get('l3_mb')} MB)")

        for dp in df_pos:
            if int(dp.get("cnt", 0)) >= 10:
                rat = float(dp.get("ratio", 1.0))
                if rat < 0.75 or rat > 1.25:
                    anomalies.append(
                        f"DF_CAL_BIAS ({cn} pos={dp['pos']}): actual={dp['actual_acc']:.2f} vs pred={dp['pred_pcal']:.2f} "
                        f"(ratio={rat:.2f}, cnt={dp['cnt']})"
                    )

        eg_hr = float(eg.get("cache_hit_rate", 0.0)) * 100.0
        eg_tot = int(eg.get("cache_hits", 0)) + int(eg.get("cache_misses", 0))
        if eg_tot > 200 and eg_hr < 25.0:
            anomalies.append(f"ENGRAM_CACHE_LOW ({cn}): hit rate = {eg_hr:.1f}% ({eg.get('cache_hits')}/{eg_tot})")
        if layers:
            route_vals = [float(l["route_ms"]) for l in layers if l.get("calls", 0) > 0]
            lane_vals = [float(l["lane_ms"]) for l in layers if l.get("calls", 0) > 0]
            tot_route = sum(route_vals)
            tot_lane = sum(lane_vals)
            tot_cold = sum(float(l["cold"]) for l in layers)
            tot_hot = sum(float(l["hot"]) for l in layers)
            hit_pct = 100.0 * tot_hot / max(1e-9, tot_hot + tot_cold)
            if hit_pct < 70.0:
                anomalies.append(f"COLD_EXPERT_EXCESS ({cn}): effective VRAM expert hit = {hit_pct:.1f}% (< 70%)")
            if tot_route > 18.0:
                anomalies.append(f"ROUTE_WAIT_EXCESS ({cn}): GPU route wait = {tot_route:.2f} ms/pass (> 18 ms)")
            if route_vals:
                med_r = sorted(route_vals)[len(route_vals) // 2]
                hot_r = [(l["l"], round(l["route_ms"], 3)) for l in layers if l["route_ms"] > max(0.8, 1.5 * med_r)]
                if hot_r:
                    anomalies.append(f"LAYER_ROUTE_HOTSPOT ({cn}): median={med_r:.3f} ms, outliers={hot_r[:6]}")
            if lane_vals:
                med_l = sorted(lane_vals)[len(lane_vals) // 2]
                hot_l = [(l["l"], round(l["lane_ms"], 3), round(l["ucold"], 2)) for l in layers if l["lane_ms"] > max(1.2, 1.6 * med_l)]
                if hot_l:
                    anomalies.append(f"LAYER_LANE_HOTSPOT ({cn}): median={med_l:.3f} ms, outliers={hot_l[:6]}")
            bws = [float(l["lane_gb_s"]) for l in layers if l.get("lane_ms", 0) > 0.05]
            if bws and (sum(bws) / len(bws)) < 100.0:
                anomalies.append(f"CPU_LANE_BW_LOW ({cn}): mean CPU lane BW = {sum(bws)/len(bws):.1f} GB/s (< 100 GB/s)")
            ovh = sum(float(l["ph"][0]) + float(l["ph"][2]) + float(l["ph"][4]) for l in layers if len(l.get("ph", [])) == 5)
            if tot_lane > 1.0 and (ovh / tot_lane) > 0.10:
                anomalies.append(f"CPU_LANE_NON_GEMV_OVH ({cn}): prep+glu+combine = {ovh:.2f} ms ({100.0 * ovh / tot_lane:.1f}%)")
            eg_ms = sum(float(l.get("engram_ms", 0.0)) for l in layers)
            if eg_ms > 1.5:
                anomalies.append(f"ENGRAM_STALL ({cn}): engram_ms = {eg_ms:.2f} ms/pass")

    # 14-18. Prefill chunk cliff + PPROF host-lag bubbles + link underutil + BLASLOG stalls + PPROF=2 expert wait
    if "probeE_ctx10000" in cases and "probeE_ctx10500" in cases:
        p10 = float(cases["probeE_ctx10000"]["pf_tok_s"])
        p105 = float(cases["probeE_ctx10500"]["pf_tok_s"])
        if p10 > 0 and (p10 - p105) / p10 > 0.15:
            anomalies.append(f"PREFILL_CHUNK_CLIFF: ctx=10000 ({p10:.1f}) vs ctx=10500 ({p105:.1f} tok/s)")
    for pb in pprof_blocks:
        tot_lag = sum(st["lag_ms"] for st in pb["stages"])
        if pb["wall_ms"] > 100.0 and tot_lag / pb["wall_ms"] > 0.08:
            anomalies.append(f"PREFILL_HOST_LAG_BUBBLE (ntok={pb['ntok']}): host lag={tot_lag:.1f} ms ({100.0*tot_lag/pb['wall_ms']:.1f}% of {pb['wall_ms']:.1f} ms wall)")
        for cid, ld in pb["links_dma"].items():
            if ld["dma_gb"] > 1.0 and ld["dma_gbs"] < 14.0:
                anomalies.append(f"PREFILL_LINK_BW_LOW (ntok={pb['ntok']} card={cid}): host DMA={ld['dma_gbs']:.1f} GB/s over {ld['dma_gb']:.2f} GB")
        for se in pb["sampled_experts"]:
            if se["n"] >= 20 and se["wait_us"] > 1.5 * max(1.0, se["compute_us"]):
                anomalies.append(f"PREFILL_EXPERT_DMA_WAIT_BOUND (ntok={pb['ntok']} {se['cls']} rows={se['rows_bin']}): wait={se['wait_us']:.0f}us > 1.5x compute={se['compute_us']:.0f}us")
                break
    if blas_stalls:
        worst_bl = max(blas_stalls, key=lambda x: x["enq_ms"])
        anomalies.append(f"PREFILL_BLAS_LAZY_STALL: {len(blas_stalls)} cuBLAS calls >5ms (worst: {worst_bl['op']} dev={worst_bl['dev']} {worst_bl['enq_ms']:.1f} ms)")

    # 19-23. Probe C & Probe F: F8_MMA, X2/X5 GPU skew, Head skew, Engram stall, DSpark ECE
    if "probeC_default_narr" in cases and "probeC_f8mma0_narr" in cases:
        t_on = float(cases["probeC_default_narr"]["dec_tok_s"])
        t_off = float(cases["probeC_f8mma0_narr"]["dec_tok_s"])
        if t_on < t_off * 0.985:
            anomalies.append(f"F8_MMA_REGRESSION (frozen-tier): DSV4_F8_MMA=1 ({t_on:.2f}) < =0 ({t_off:.2f} tok/s)")
    if rank_skew and float(rank_skew["median_x2_skew_us"]) > 40.0:
        anomalies.append(
            f"GPU_AR_SKEW: median calibrated X2 arrival skew = {rank_skew['median_x2_skew_us']:.1f} us/layer "
            f"(p95={rank_skew['p95_x2_skew_us']:.1f} us, slowest_counts={rank_skew['slowest_rank_counts']})"
        )
    for hp in f_micro.get("hprof", []):
        if hp["imbal"] > 1.20 and hp["max_ms"] > 0.35:
            anomalies.append(f"HEAD_CARD_SKEW ({hp['kind']} R={hp['R']}): imbal={hp['imbal']:.2f}x, per_card={hp['card_ms']} ms")
    if conf_cal and conf_cal["ece"] > 0.12:
        anomalies.append(f"DSPARK_CONF_MISCALIBRATED: sigmoid ECE={conf_cal['ece']:.3f} (> 0.12 over {conf_cal['total_tested']} drafts)")

    # 24-28. Probe G & Probe H: Speculative efficiency, Greedy divergence, Belady Oracle gap, Router collapse, Speculative cold tax
    for sp in step_info.get("speedups", []):
        if sp["speedup_x"] > 0 and sp["speedup_x"] < 1.15:
            anomalies.append(f"SPEC_SPEEDUP_LOW ({sp['tag']}): DSpark/Plain = {sp['speedup_x']:.2f}x (< 1.15x)")
    for gp in step_info.get("greedy_parity", []):
        if gp["compared"] >= 20 and gp["exact_prefix"] < 10:
            anomalies.append(f"GREEDY_SPEC_EARLY_DIVERGENCE ({gp['tag']}): DSpark vs Plain diverged at tok {gp['first_diff_idx']} (agree={gp['match_pct']:.1f}%)")
    if futrec:
        if futrec["belady_gap_pct"] > 8.0:
            anomalies.append(
                f"MOE_CACHE_BELADY_GAP: Actual VRAM hit={futrec['actual_hit_pct']:.1f}% vs Belady Oracle={futrec['belady_pct']:.1f}% "
                f"(gap=+{futrec['belady_gap_pct']:.1f}%, LFU={futrec['lfu_pct']:.1f}%, LRU={futrec['lru_pct']:.1f}%)"
            )
        if futrec["pend_miss_pct"] > 15.0:
            anomalies.append(f"MOE_ADMISSION_TOO_LATE: {futrec['pend_miss_pct']:.1f}% of cold misses were already in-flight (pending admission)")
        if futrec["spec_cold_tax"]["rejected_cold_share_pct"] > 30.0:
            anomalies.append(f"SPEC_COLD_EXPERT_TAX: {futrec['spec_cold_tax']['rejected_cold_share_pct']:.1f}% of cold-expert loads came from REJECTED draft rows")
        if futrec["mean_norm_entropy"] < 0.45:
            anomalies.append(f"MOE_ROUTER_LOW_ENTROPY: normalized router entropy={futrec['mean_norm_entropy']:.3f} (possible expert collapse)")

    # 29-32. Probe I (Item-3 Behavioral & Numerical Health: Logit Uncertainty + 40L Hidden-State RMS/NaN Sentinel)
    beh_probe: Optional[Dict[str, Any]] = None
    beh_raw: Dict[str, Any] = {}
    if (out_dir / "probeI_beh.json").is_file():
        try:
            beh_raw = json.loads((out_dir / "probeI_beh.json").read_text())
        except Exception:
            beh_raw = {}
    if (out_dir / "trace_beh.jsonl").is_file():
        export_perfetto_decode_trace(out_dir / "trace_beh.jsonl", out_dir / "perfetto_decode_beh.json")
    # Also harvest any embedded "beh" payload from Probe D cases if run with DSV4_XRAY_BEH=1
    for cn, cd in cases.items():
        if cn.startswith("probeD_") and isinstance(cd.get("xray", {}).get("beh"), dict) and cd["xray"]["beh"].get("layer_steps", 0) > 0:
            beh_raw.setdefault(cn, {"prompt_len": cd.get("prompt_len", 0), "tokens": cd.get("tokens", 0), "beh": cd["xray"]["beh"]})
    if beh_raw:
        beh_rows = []
        tot_lnan = 0
        tot_gnan = 0
        rms_acc = [0.0] * NL
        rms_n = 0
        amax_max = [0.0] * NL
        lnan_by_l = [0] * NL
        for tag, rec in beh_raw.items():
            b = rec.get("beh", {})
            if not b:
                continue
            acc_e = float(b.get("acc_ent_bits", 0.0))
            acc_p1 = float(b.get("acc_top1_p", 0.0))
            acc_m = float(b.get("acc_margin", 0.0))
            rej_c = int(b.get("rej_cnt", 0))
            rej_e = float(b.get("rej_ent_bits", 0.0))
            rej_p1 = float(b.get("rej_top1_p", 0.0))
            rej_m = float(b.get("rej_margin", 0.0))
            gnan = int(b.get("logit_nans", 0))
            tot_gnan += gnan
            lrms = [float(x) for x in b.get("layer_rms", [])]
            lamx = [float(x) for x in b.get("layer_amax", [])]
            lnan = [int(x) for x in b.get("layer_nans", [])]
            if len(lrms) == NL:
                rms_n += 1
                for i in range(NL):
                    rms_acc[i] += lrms[i]
                    if i < len(lamx) and lamx[i] > amax_max[i]:
                        amax_max[i] = lamx[i]
                    if i < len(lnan):
                        lnan_by_l[i] += lnan[i]
                        tot_lnan += lnan[i]
            verdict = "NO_REJ"
            if rej_c > 0:
                if rej_e < 1.2 and rej_m > 2.5 and rej_c >= 10:
                    verdict = "LOW_ENTROPY_MISMATCH"
                    anomalies.append(
                        f"DSPARK_LOW_ENTROPY_REJECTION ({tag}): rej_ent={rej_e:.2f} bits, rej_margin={rej_m:.2f} "
                        f"over {rej_c} rejections (sharp target logits rejected by drafter!)"
                    )
                elif rej_e > max(1.0, 1.35 * acc_e):
                    verdict = "HIGH_ENTROPY_AMBIGUITY"
                else:
                    verdict = "NORMAL"
            beh_rows.append({
                "tag": tag, "prompt_len": int(rec.get("prompt_len", 0)),
                "acc_cnt": int(b.get("acc_cnt", 0)), "acc_ent_bits": round(acc_e, 3),
                "acc_top1_p": round(acc_p1, 3), "acc_margin": round(acc_m, 3),
                "rej_cnt": rej_c, "rej_ent_bits": round(rej_e, 3),
                "rej_top1_p": round(rej_p1, 3), "rej_margin": round(rej_m, 3),
                "logit_nans": gnan, "verdict": verdict,
            })
        mean_rms = [round(rms_acc[i] / max(1, rms_n), 3) for i in range(NL)] if rms_n > 0 else []
        max_jump_ratio = 1.0
        max_jump_l = -1
        for i in range(1, len(mean_rms)):
            if mean_rms[i - 1] > 1e-4:
                jr = mean_rms[i] / mean_rms[i - 1]
                if jr > max_jump_ratio:
                    max_jump_ratio = jr
                    max_jump_l = i
        peak_amax = max(amax_max) if amax_max else 0.0
        peak_amax_l = max(range(NL), key=lambda i: amax_max[i]) if amax_max else -1
        if tot_gnan > 0:
            anomalies.append(f"CRITICAL_LOGIT_NAN_INF: detected {tot_gnan} non-finite target logits!")
        if tot_lnan > 0:
            first_nan_l = next((i for i, v in enumerate(lnan_by_l) if v > 0), -1)
            anomalies.append(f"CRITICAL_HIDDEN_NAN_INF: detected {tot_lnan} non-finite hidden activations (first at L{first_nan_l:02d})!")
        # Native DSV4.1 L39 residual stream reaches ~6855 pre-final-norm (2.30x jump vs L38); flag true explosions only
        if max_jump_ratio > 3.5 or peak_amax > 10000.0:
            anomalies.append(
                f"LAYER_RMS_EXPLOSION: max_jump={max_jump_ratio:.2f}x at L{max_jump_l:02d}, "
                f"peak_abs_max={peak_amax:.1f} at L{peak_amax_l:02d}"
            )
        beh_probe = {
            "cases": beh_rows,
            "logit_nans": tot_gnan,
            "hidden_nans": tot_lnan,
            "max_rms_jump_x": round(max_jump_ratio, 2),
            "max_rms_jump_layer": max_jump_l,
            "peak_abs_max": round(peak_amax, 2),
            "peak_abs_max_layer": peak_amax_l,
            "mean_layer_rms": mean_rms,
            "max_layer_amax": [round(x, 2) for x in amax_max],
            "layer_nans": lnan_by_l,
        }

    summary = {
        "xray_version": XRAY_VERSION,
        "model": model_name,
        "load_s": main_data.get("load_s"),
        "max_ctx": main_data.get("max_ctx"),
        "startup": startup,
        "hw_telemetry": hw_telem,
        "probeB_1k_table": r_table_1k,
        "probeB_1k_fit": r_fit_1k,
        "probeB_10k_table": r_table_10k,
        "probeB_10k_fit": r_fit_10k,
        "cases": {k: {kk: vv for kk, vv in v.items() if kk != "xray"} for k, v in cases.items()},
        "pprof_blocks": pprof_blocks,
        "mhist": mhist,
        "blas_stalls": blas_stalls,
        "seedtier": seedtier,
        "dspark_conf_cal": conf_cal,
        "f_micro": f_micro,
        "f_rank_skew": rank_skew,
        "roofline_ledger": roofline,
        "futrec_summary": {k: v for k, v in futrec.items() if k != "layers"} if futrec else None,
        "behavior_telemetry": beh_probe,
        "step_speedups": step_info.get("speedups", []),
        "greedy_parity": step_info.get("greedy_parity", []),
        "anomalies": anomalies,
    }
    (out_dir / "xray_summary.json").write_text(json.dumps(summary, indent=2))

    # ========================================================================
    # Build Rich Markdown Report (xray_report.md)
    # ========================================================================
    md = [f"# Deep Synthetic X-Ray Report v{XRAY_VERSION}: `{model_name}` (DeepSeek-V4.1-Flash)\n"]

    md.append("## 1. Probe A: Startup Hardware, Safety Telemetry & Parity Gate")
    md.append(f"- **load_s**: `{main_data.get('load_s')} s`, **max_ctx**: `{main_data.get('max_ctx')}`, **VRAM free/card (GB)**: `{startup['vram_free_gb']}`")
    for l in startup["lines"]:
        md.append(f"- `{l}`")
    if startup["verify_lines"]:
        md.append("\n### Startup CPU-vs-GPU Numerical Parity (`DSV4_CPU_VERIFY`)")
        for vl in startup["verify_lines"]:
            md.append(f"- `{vl}`")
    if startup["swapchk_lines"]:
        md.append("\n### Swap Tier Byte-Exact Integrity (`DSV4_SWAPCHK=1`)")
        for sl in startup["swapchk_lines"]:
            md.append(f"- `{sl}`")
    if hw_telem:
        md.append(f"\n### Live Hardware Telemetry Sidecar (`{hw_telem['samples']}` samples, Total GPU Power med=`{hw_telem['total_gpu_pwr_med_w']:.0f}W` / max=`{hw_telem['total_gpu_pwr_max_w']:.0f}W`, Peak Host Swap=`{hw_telem['swap_max_mb']:.1f} MiB`)")
        md.append("| GPU | Model | Power Med/P95/Max (W) | PL Cap (W) | Clk Med/Max (MHz) | Temp Med/Max (C) | Util GPU/Mem% | PCIe Busy Gen/Width | Pwr/Therm Throttle% |")
        md.append("|---:|---|---:|---:|---:|---:|---:|---|---:|")
        for gid, gs in hw_telem["gpus"].items():
            md.append(
                f"| {gid} | `{gs['name']}` | {gs['pwr_med_w']:.0f}/{gs['pwr_p95_w']:.0f}/{gs['pwr_max_w']:.0f} | {gs['pl_max_w']:.0f} | "
                f"{gs['clk_gr_med_mhz']:.0f}/{gs['clk_gr_max_mhz']:.0f} | {gs['temp_med_c']:.0f}/{gs['temp_max_c']:.0f} | "
                f"{gs['util_gpu_med_pct']:.0f}%/{gs['util_mem_med_pct']:.0f}% | Gen{gs['pcie_gen_busy_min']} x{gs['pcie_width_min']} | "
                f"{gs['pwr_throttle_pct']:.1f}% / {gs['therm_throttle_pct']:.1f}% |"
            )

    if r_table_1k:
        md.append("\n## 2. Probe B: Isolated Forced-`R` Verify-Pass Cost Curve & OLS Regression")
        if r_fit_1k:
            md.append(f"- **1K Wall OLS (`T(R) = a + b*R`)**: `a = {r_fit_1k['wall_a_ms']:.3f} ms`, `b = {r_fit_1k['wall_b_ms']:.3f} ms/row`, `R^2 = {r_fit_1k['wall_r2']:.4f}`")
            md.append(f"- **1K CPU Lane OLS**: `a = {r_fit_1k['lane_a_ms']:.3f} ms`, `b = {r_fit_1k['lane_b_ms']:.3f} ms/row`, `R^2 = {r_fit_1k['lane_r2']:.4f}`")
            md.append(f"- **1K GPU Route-Wait OLS**: `a = {r_fit_1k['route_a_ms']:.3f} ms`, `b = {r_fit_1k['route_b_ms']:.3f} ms/row`, `R^2 = {r_fit_1k['route_r2']:.4f}`")
            md.append(f"- **Speculative Break-Even Accepted Tokens vs `R=1`**: `{r_fit_1k.get('breakeven_acc', {})}`\n")
        md.append("| R | calls | wall_ms | route_ms | lane_ms | head_ms | eg_ms | cold/pass | hot/pass | lane_GB/s |")
        md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in r_table_1k:
            md.append(
                f"| {r['R']} | {r['calls']} | {r['wall_ms']:.2f} | {r['route_ms']:.2f} | "
                f"{r['lane_ms']:.2f} | {r['head_ms']:.2f} | {r['engram_ms']:.2f} | {r['cold']:.1f} | {r['hot']:.1f} | {r['lane_gb_s']:.1f} |"
            )
        if r_table_10k:
            md.append("\n### Probe B @ 10K Context")
            if r_fit_10k:
                md.append(f"- **10K Wall OLS**: `a = {r_fit_10k['wall_a_ms']:.3f} ms`, `b = {r_fit_10k['wall_b_ms']:.3f} ms/row`, `R^2 = {r_fit_10k['wall_r2']:.4f}`\n")
            md.append("| R | calls | wall_ms | route_ms | lane_ms | head_ms | cold/pass | lane_GB/s |")
            md.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in r_table_10k:
                md.append(
                    f"| {r['R']} | {r['calls']} | {r['wall_ms']:.2f} | {r['route_ms']:.2f} | "
                    f"{r['lane_ms']:.2f} | {r['head_ms']:.2f} | {r['cold']:.1f} | {r['lane_gb_s']:.1f} |"
                )

    c_keys = [k for k in cases if k.startswith("probeC_")]
    if c_keys:
        md.append("\n## 3. Probe C: Controlled Frozen-Tier Zero-Reload Knob A/B Sweep")
        md.append("| Case | toks | passes | tok/pass | dec tok/s | F8_MMA | L3 cap MB | PF hit% | PF cap hits | PF MB/pass | Eg hit% |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cn in c_keys:
            cd = cases[cn]
            xd = cd.get("xray", {})
            l3 = xd.get("l3", {})
            eg = xd.get("engram", {})
            tpp = cd["tokens"] / max(1, cd["passes"])
            md.append(
                f"| `{cn}` | {cd['tokens']} | {cd['passes']} | {tpp:.2f} | **{cd['dec_tok_s']:.2f}** | "
                f"{xd.get('f8_mma_calls', 0)} | {l3.get('cap_mb', 0)} | {100.0 * l3.get('pf_hit_rate', 0):.1f}% | "
                f"{l3.get('pf_cap_hits', 0)} | {l3.get('pf_mb_per_pass', 0):.1f} | {100.0 * eg.get('cache_hit_rate', 0):.1f}% |"
            )

    d_keys = [k for k in cases if k.startswith("probeD_")]
    if d_keys:
        md.append("\n## 4. Probe D: Per-Domain Decode, Thread Stragglers, DSpark Calibration & Output Behavior")
        md.append("| Domain | toks | passes | tok/pass | dec tok/s | route ms | lane ms | ph_ovh% | lane GB/s | hit% | gu_imbal | dn_imbal | eg ms | rep4 | tok H (bits) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cn in d_keys:
            cd = cases[cn]
            xd = cd.get("xray", {})
            layers = xd.get("layers", [])
            wk = xd.get("workers", {})
            beh = cd.get("behavior", {})
            tot_r = sum(float(l["route_ms"]) for l in layers)
            tot_l = sum(float(l["lane_ms"]) for l in layers)
            tot_eg = sum(float(l["engram_ms"]) for l in layers)
            tot_c = sum(float(l["cold"]) for l in layers)
            tot_h = sum(float(l["hot"]) for l in layers)
            bws = [float(l["lane_gb_s"]) for l in layers if l.get("lane_ms", 0) > 0.05]
            avg_bw = sum(bws) / max(1, len(bws))
            ovh = sum(float(l["ph"][0]) + float(l["ph"][2]) + float(l["ph"][4]) for l in layers if len(l.get("ph", [])) == 5)
            ovh_p = 100.0 * ovh / max(1e-6, tot_l)
            hit_p = 100.0 * tot_h / max(1e-6, tot_h + tot_c)
            tpp = cd["tokens"] / max(1, cd["passes"])
            md.append(
                f"| `{cn}` | {cd['tokens']} | {cd['passes']} | {tpp:.2f} | **{cd['dec_tok_s']:.2f}** | "
                f"{tot_r:.2f} | {tot_l:.2f} | {ovh_p:.1f}% | {avg_bw:.1f} | {hit_p:.1f}% | "
                f"{wk.get('gu_imbal', 1.0):.2f}x | {wk.get('dn_imbal', 1.0):.2f}x | "
                f"{tot_eg:.2f} | {beh.get('rep4', 0.0):.3f} | {beh.get('tok_entropy_bits', 0.0):.2f} |"
            )

        # DSpark per-position calibration + sigmoid ECE
        pos_agg = [{"cnt": 0, "pred": 0.0, "acc": 0.0} for _ in range(5)]
        for cn in d_keys:
            for dp in cases[cn].get("xray", {}).get("df_pos", []):
                p = int(dp["pos"])
                c = int(dp["cnt"])
                if 0 <= p < 5 and c > 0:
                    pos_agg[p]["cnt"] += c
                    pos_agg[p]["pred"] += float(dp["pred_pcal"]) * c
                    pos_agg[p]["acc"] += float(dp["actual_acc"]) * c
        if any(x["cnt"] > 0 for x in pos_agg):
            md.append("\n### DSpark Per-Position Calibration (`df_pos`)")
            md.append("| Draft Pos | Tested | Mean Pred `p_cal` | Actual Acc | Ratio (`act/pred`) |")
            md.append("|---:|---:|---:|---:|---:|")
            for p, d in enumerate(pos_agg):
                if d["cnt"] <= 0:
                    continue
                mp = d["pred"] / d["cnt"]
                ma = d["acc"] / d["cnt"]
                md.append(f"| {p} | {d['cnt']} | {mp:.3f} | {ma:.3f} | {ma / max(1e-6, mp):.2f}x |")
        if conf_cal:
            md.append(f"\n- **DSpark Sigmoid Confidence ECE (`g_conf`, {conf_cal['total_tested']} drafts)**: **`ECE = {conf_cal['ece']:.4f}`**")

        ref_cn = "probeD_narrative_T0p0" if "probeD_narrative_T0p0" in cases else d_keys[0]
        wk = cases[ref_cn].get("xray", {}).get("workers", {})
        if int(wk.get("n", 0)) > 0 and wk.get("gu_ms"):
            gu, dn, wt = wk["gu_ms"], wk["dn_ms"], wk["wait_ms"]
            md.append(f"\n### CPU Lane Worker Straggler Summary (`{ref_cn}`, `n={wk['n']}`, `runs={wk['runs']}`)")
            md.append(f"- **Gate/Up (`ph1`)**: min=`{min(gu):.3f}`, p50=`{median_val(gu):.3f}`, max=`{max(gu):.3f}` ms (`imbal={wk.get('gu_imbal', 1.0):.2f}x`, `stolen1={wk.get('stolen1', 0)}`)")
            md.append(f"- **Down (`ph3`)**: min=`{min(dn):.3f}`, p50=`{median_val(dn):.3f}`, max=`{max(dn):.3f}` ms (`imbal={wk.get('dn_imbal', 1.0):.2f}x`, `stolen3={wk.get('stolen3', 0)}`)")
            md.append(f"- **Barrier Wait**: min=`{min(wt):.3f}`, p50=`{median_val(wt):.3f}`, max=`{max(wt):.3f}` ms")

        ref_layers = cases[ref_cn].get("xray", {}).get("layers", [])
        if ref_layers:
            md.append(f"\n### Per-Layer Breakdown (`{ref_cn}`, all 40 layers)")
            md.append("| L | route_ms | lane_ms | eg_ms | cold | ucold | hot | hit% | GB/s | prep | gate_up | glu | down | comb |")
            md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for l in ref_layers:
                hp = 100.0 * l["hot"] / max(1e-6, l["hot"] + l["cold"])
                ph = l.get("ph", [0, 0, 0, 0, 0])
                md.append(
                    f"| {l['l']} | {l['route_ms']:.3f} | {l['lane_ms']:.3f} | {l['engram_ms']:.3f} | "
                    f"{l['cold']:.2f} | {l['ucold']:.2f} | {l['hot']:.2f} | {hp:.1f}% | {l['lane_gb_s']:.1f} | "
                    f"{ph[0]:.3f} | {ph[1]:.3f} | {ph[2]:.3f} | {ph[3]:.3f} | {ph[4]:.3f} |"
                )

    e_keys = [k for k in cases if k.startswith("probeE_")]
    if e_keys or pprof_blocks:
        md.append("\n## 5. Probe E: Context-Depth Prefill, Host-Lag Bubbles & Compute/Link Overlap (`DSV4_PPROF`)")
        if e_keys:
            md.append("| Case | Prompt | Prefill s | Prefill tok/s | Decode tok/s | Passes | Tok/pass | Eg cache% |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for cn in e_keys:
                cd = cases[cn]
                eg = cd.get("xray", {}).get("engram", {})
                tpp = cd["tokens"] / max(1, cd["passes"])
                md.append(
                    f"| `{cn}` | {cd['prompt_len']} | {cd['pf_s']:.3f} | **{cd['pf_tok_s']:.1f}** | **{cd['dec_tok_s']:.2f}** | "
                    f"{cd['passes']} | {tpp:.2f} | {100.0 * eg.get('cache_hit_rate', 0):.1f}% |"
                )
        if pprof_blocks:
            # Show deep critical-path, stage-bubble, and card/link overlap for the largest profiled prefill
            pb = max(pprof_blocks, key=lambda x: x["ntok"])
            cp = pb.get("critical_path", {})
            hs = pb.get("host_sums", {})
            md.append(f"\n### Deep Prefill Critical-Path & Bubble Audit (`ntok={pb['ntok']}`, `chunks={pb['nchunk']}`, `PPROF={pb['level']}`)")
            if cp:
                md.append(
                    f"- **Critical Path**: embed=`{cp.get('embed_ms', 0):.1f}` + layers=`{cp.get('layers_ms', 0):.1f}` + "
                    f"pipe_wait=`{cp.get('pipe_wait_ms', 0):.1f}` + tail=`{cp.get('tail_ms', 0):.1f}` = **`{cp.get('sum_ms', 0):.1f} ms`** "
                    f"(GPU span=`{cp.get('gpu_span_ms', 0):.1f} ms`, wall=`{cp.get('wall_ms', 0):.1f} ms`)"
                )
            if hs:
                md.append(
                    f"- **Host Sums**: route_sync=`{hs.get('route_sync_ms', 0):.1f} ms`, list_build=`{hs.get('list_build_ms', 0):.1f} ms`, "
                    f"moe_enq=`{hs.get('moe_enq_ms', 0):.1f} ms`, stage_src_blocked=`{hs.get('stage_src_blk_ms', 0):.1f} ms` "
                    f"({hs.get('copyless_ex', 0)} copy-less experts, `{pb.get('cpu_migrations', 0)}` CPUs seen)"
                )
            if pb["stages"]:
                top_st = sorted(pb["stages"], key=lambda x: x["ms"], reverse=True)[:10]
                md.append("\n| Owner Stage (Top 10) | Time (ms) | Share% | Host-Lag Bubble (ms) |")
                md.append("|---|---:|---:|---:|")
                for st in top_st:
                    md.append(f"| `{st['stage']}` | {st['ms']:.1f} | {100.0 * st['ms'] / max(1e-6, pb['wall_ms']):.1f}% | {st['lag_ms']:.1f} |")
            if pb["cards"]:
                md.append("\n| Card | Own Layers (ms) | Remote Experts (ms) | Remote Wait (ms) | Link Busy (ms) | Link Data (GB) | Link BW (GB/s) | Dense/MoE Link Overlap (ms) |")
                md.append("|---:|---:|---:|---:|---:|---:|---:|---|")
                for cid in sorted(pb["cards"]):
                    c = pb["cards"][cid]
                    lp = pb["links_phase"].get(cid, {})
                    ov_s = f"{lp.get('dense_busy_ms', 0):.0f} / {lp.get('moe_busy_ms', 0):.0f}" if lp else "—"
                    md.append(
                        f"| {cid} | {c['own_ms']:.1f} | {c['remote_ms']:.1f} | {c['remote_wait_ms']:.1f} | "
                        f"{c['link_busy_ms']:.1f} | {c['link_gb']:.2f} | {c['link_gbs']:.1f} | {ov_s} |"
                    )
            if pb["sampled_experts"]:
                md.append("\n### `DSV4_PPROF=2` Sampled Routed-Expert Sub-Stages (mean us)")
                md.append("| Class | Rows Bin | n | Wait (us) | Dequant | G13 | GLU+Q | G2 | Scatter | Compute Sum |")
                md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
                for se in pb["sampled_experts"][:16]:
                    md.append(
                        f"| `{se['cls']}` | `{se['rows_bin']}` | {se['n']} | **{se['wait_us']:.1f}** | {se['dq_us']:.1f} | "
                        f"{se['g13_us']:.1f} | {se['glu_us']:.1f} | {se['g2_us']:.1f} | {se['sc_us']:.1f} | {se['compute_us']:.1f} |"
                    )
        if mhist:
            md.append("\n### GPU Routed-Expert Row-Bin Distribution (`DSV4_MHIST=1`)")
            md.append("| Row Bin | Experts | Rows |")
            md.append("|---|---:|---:|")
            for mh in mhist:
                md.append(f"| `{mh['bin']}` | {mh['experts']} | {mh['rows']} |")
        if seedtier:
            md.append(
                f"\n- **Zero-D2H SeedTier Totals**: `{seedtier['seeds_vram']}` VRAM seeds (`{seedtier['vram_gb']:.2f} GB`; "
                f"owner={seedtier['owner']}, helper={seedtier['helper']}, pfx={seedtier['prefetch']}), "
                f"evictions=`{seedtier['evictions']}`, host_queued=`{seedtier['host_queued']}` (`{seedtier['host_gb']:.2f} GB`)"
            )

    if roofline or f_micro.get("dprof_by_r") or f_micro.get("drprof") or f_micro.get("hprof") or rank_skew:
        md.append("\n## 6. Probe F: Hardware Roofline ROI Ledger, Sub-Profilers & Calibrated Rank Skew")
        if roofline:
            md.append(
                f"### Hardware Roofline & Floor-Gap Optimization ROI Ledger (`{roofline['gpu_model']}` x{roofline['nc']}, "
                f"HBM={roofline['eff_hbm_gbs']} GB/s, DDR={roofline['eff_dram_gbs']} GB/s, source=`{roofline['ledger_kind']}`)"
            )
            md.append("| Rank | Phase | Bottleneck Resource | Measured (ms) | HW Floor (ms) | SOL% | Gap (x Floor) | Share% | Recoverable (ms) |")
            md.append("|---:|---|---|---:|---:|---:|---:|---:|---:|")
            for rk, r in enumerate(roofline["rows"], 1):
                md.append(
                    f"| #{rk} | `{r['phase']}` | {r['resource']} | {r['measured_ms']:.2f} | {r['floor_ms']:.2f} | "
                    f"{r['sol_pct']:.1f}% | {r['gap_x']:.2f}x | {r['share_pct']:.1f}% | **{r['recoverable_ms']:.2f}** |"
                )
        if rank_skew:
            md.append(
                f"\n### Calibrated Multi-GPU Barrier Skew (`stamp_dsv4.bin`, {rank_skew['steps']} steps x {rank_skew['nc']} GPUs x {rank_skew['nl']} layers)"
            )
            md.append(
                f"- **X2 Arrival Skew**: median=`{rank_skew['median_x2_skew_us']:.2f} us`, p95=`{rank_skew['p95_x2_skew_us']:.2f} us`, "
                f"mean=`{rank_skew['mean_x2_skew_us']:.2f} us` | **Slowest Rank Counts**: `{rank_skew['slowest_rank_counts']}`"
            )
            md.append(f"- **Per-Rank Median X2 Wait (us)**: `{rank_skew['rank_median_x2_wait_us']}` | **Worst X2 Layers**: `{rank_skew['worst_x2_layers'][:5]}`")
            if rank_skew.get("x5"):
                x5 = rank_skew["x5"]
                md.append(f"- **X5 Arrival Skew**: median=`{x5['median_skew_us']:.2f} us`, p95=`{x5['p95_skew_us']:.2f} us` | **Per-Rank Wait**: `{x5['rank_median_wait_us']}`")
        if f_micro.get("drprof"):
            dr = f_micro["drprof"]
            md.append(
                f"\n### DSpark Drafter Micro-Profile (`DSV4_DRPROF=1`, {dr['calls']} calls on card {dr['card']}): "
                f"GPU=`{dr['gpu_ms']:.3f} ms`, host_enq=`{dr['host_enq_ms']:.3f} ms`, head_shares=`{dr['head_shares_ms']}`"
            )
            if dr["stages"]:
                top_dr = sorted(dr["stages"], key=lambda x: x["ms"], reverse=True)[:8]
                md.append("| Drafter Stage (Top 8) | Mean (ms) |")
                md.append("|---|---:|")
                for st in top_dr:
                    md.append(f"| `{st['stage']}` | {st['ms']:.3f} |")
        if f_micro.get("hprof"):
            md.append("\n### Split LM-Head Per-Card Profile (`DSV4_HPROF=1`)")
            md.append("| Kind | R | Calls | Per-Card GEMV (ms) | Imbalance |")
            md.append("|---|---:|---:|---|---:|")
            for hp in f_micro["hprof"]:
                md.append(f"| `{hp['kind']}` | {hp['R']} | {hp['calls']} | `{hp['card_ms']}` | {hp['imbal']:.2f}x |")
        if f_micro.get("egprof", {}).get("batches"):
            md.append("\n### Decode Engram Batch Profile (`DSV4_EGPROF=1`)")
            md.append("| R | Batches | Rows | L1 Done (ms) | Host@L1 (ms) | Wait End (ms) | Exposed Stall (ms) |")
            md.append("|---:|---:|---:|---:|---:|---:|---:|")
            for eb in f_micro["egprof"]["batches"]:
                md.append(f"| {eb['R']} | {eb['n']} | {eb['rows']:.0f} | {eb['l1_done_ms']:.3f} | {eb['host_at_l1_ms']:.3f} | {eb['wait_end_ms']:.3f} | **{eb['stall_ms']:.3f}** |")

    if step_info.get("rows"):
        md.append("\n## 7. Probe G: Flight Recorder, Speculative Speedup & Perfetto Timelines")
        md.append("- Full per-step tables: `step_by_step_report.md` & `step_summary.json`")
        md.append("- Interactive Perfetto / Chrome Traces (`https://ui.perfetto.dev`): `perfetto_decode_dspark.json`, `perfetto_decode_plain.json`, `perfetto_gpu_stamps.json`")

    if futrec:
        md.append("\n## 8. Probe H: MoE Routing Entropy, Working-Set & Belady Optimal Cache Oracle (`DSV4_FUTREC`)")
        md.append(
            f"- **Global VRAM Cache Policy Comparison** (`{futrec['decode_accesses']}` routed accesses, mean `{futrec['mean_slots_per_layer']}` VRAM slots/layer): "
            f"**Actual QEngine = `{futrec['actual_hit_pct']:.2f}%`** | Static-Opt = `{futrec['static_opt_pct']:.2f}%` | "
            f"LRU = `{futrec['lru_pct']:.2f}%` | LFU = `{futrec['lfu_pct']:.2f}%` | **Belady Clairvoyant Oracle = `{futrec['belady_pct']:.2f}%`** "
            f"(**Recoverable Gap = `+{futrec['belady_gap_pct']:.2f}%`**)"
        )
        md.append(
            f"- **Router Health (`MoEWatch` / `Routing-Entropy`)**: Norm Entropy = `{futrec['mean_norm_entropy']:.4f}`, "
            f"Gini = `{futrec['mean_gini']:.3f}`, Dead Experts/layer = `{futrec['mean_dead_experts']:.1f}`, "
            f"1-Step Temporal Overlap = `{futrec['temporal_1step_overlap_pct']:.1f}%`"
        )
        md.append(
            f"- **Working-Set Growth (Unique Experts / Layer over W passes)**: `{futrec['working_set_mean']}` | "
            f"**Pending-Admission Late Misses**: `{futrec['pend_miss_pct']:.1f}%` | **Predictor Cold Recall**: `{futrec['pred_cold_recall_pct']:.1f}%`"
        )
        sct = futrec["spec_cold_tax"]
        md.append(
            f"- **Speculative Cold-Expert Tax**: accepted_cold=`{sct['accepted_cold']}`, rejected_cold=`{sct['rejected_cold']}` "
            f"(**`{sct['rejected_cold_share_pct']:.1f}%`** of cold loads from rejected draft rows; `{sct['rejected_unique_cold']}` unique extra cold loads)"
        )
        md.append("\n### Top-10 Layers with Largest Belady Cache Gap")
        md.append("| Layer | Slots | Actual% | Static% | LRU% | LFU% | Belady% | Gap% | PendLate% | Norm H | Eff Exp | Gini | Dead |")
        md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ly in futrec["worst_belady_gap_layers"]:
            md.append(
                f"| L{ly['l']:02d} | {ly['slots']} | {ly['actual_hit_pct']:.1f}% | {ly['static_opt_pct']:.1f}% | "
                f"{ly['lru_pct']:.1f}% | {ly['lfu_pct']:.1f}% | **{ly['belady_pct']:.1f}%** | **+{ly['belady_gap_pct']:.1f}%** | "
                f"{ly['pend_miss_pct']:.1f}% | {ly['norm_entropy']:.3f} | {ly['eff_experts']:.1f} | {ly['gini']:.3f} | {ly['dead_experts']} |"
            )

    if beh_probe:
        md.append("\n## 9. Probe I: Deep Behavioral & Numerical Health (`DSV4_XRAY_BEH=1`: Logit Uncertainty + 40L Residual RMS)")
        md.append(
            f"- **Numerical Integrity Sentinel**: logit_NaNs=`{beh_probe['logit_nans']}`, hidden_NaNs=`{beh_probe['hidden_nans']}`, "
            f"max_adjacent_RMS_jump=`{beh_probe['max_rms_jump_x']:.2f}x` (`L{beh_probe['max_rms_jump_layer']:02d}`), "
            f"peak_abs_max=`{beh_probe['peak_abs_max']:.2f}` (`L{beh_probe['peak_abs_max_layer']:02d}`)"
        )
        md.append("\n### Target Logit Uncertainty & Speculative Rejection Anatomy (`Debug-XAI` / `LogTokU`)")
        md.append("| Case | Ctx | Acc Rows | Acc H(p) bits | Acc p1 | Acc Margin Δℓ | Rej Rows | Rej H(p) bits | Rej p1 | Rej Margin Δℓ | Diagnosis |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in beh_probe["cases"]:
            md.append(
                f"| `{r['tag']}` | {r['prompt_len']} | {r['acc_cnt']} | {r['acc_ent_bits']:.3f} | {r['acc_top1_p']:.3f} | "
                f"{r['acc_margin']:.2f} | {r['rej_cnt']} | {r['rej_ent_bits']:.3f} | {r['rej_top1_p']:.3f} | "
                f"{r['rej_margin']:.2f} | **{r['verdict']}** |"
            )
        if beh_probe["mean_layer_rms"]:
            md.append("\n### 40-Layer Residual-Stream RMS & Peak Outlier Trajectory (`TransformerLens`)")
            md.append("| Layer | Mean RMS | Peak abs_max | NaN/Inf | Layer | Mean RMS | Peak abs_max | NaN/Inf |")
            md.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for i in range(0, NL, 2):
                j = i + 1
                md.append(
                    f"| L{i:02d} | {beh_probe['mean_layer_rms'][i]:.3f} | {beh_probe['max_layer_amax'][i]:.2f} | {beh_probe['layer_nans'][i]} | "
                    f"L{j:02d} | {beh_probe['mean_layer_rms'][j]:.3f} | {beh_probe['max_layer_amax'][j]:.2f} | {beh_probe['layer_nans'][j]} |"
                )

    md.append(f"\n## 10. Automated Anomaly Detector ({len(anomalies)} findings)")
    if anomalies:
        for a in anomalies:
            md.append(f"- **{a}**")
    else:
        md.append("- No automated anomalies flagged.")

    (out_dir / "xray_report.md").write_text("\n".join(md) + "\n")
    return summary


# ============================================================================
# Section 6: Run-to-Run A/B Diff & Regression Gate (--diff)
# ============================================================================

def run_diff_mode(base_dir: Path, cand_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """Compare two X-Ray output directories and emit xray_diff.md + xray_diff.json (diffetto / nsys-ai style)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    b = json.loads((base_dir / "xray_summary.json").read_text())
    c = json.loads((cand_dir / "xray_summary.json").read_text())

    diff: Dict[str, Any] = {
        "base": str(base_dir), "candidate": str(cand_dir),
        "cases": [], "ols_1k": {}, "skew": {}, "belady": {},
        "anomalies_resolved": [], "anomalies_new": [],
    }
    md = [f"# DSV4.1 X-Ray A/B Diff & Regression Gate\n", f"- **Baseline**: `{base_dir}`", f"- **Candidate**: `{cand_dir}`\n"]

    # 1. Case-by-case throughput diff
    b_cases = b.get("cases", {})
    c_cases = c.get("cases", {})
    common_keys = [k for k in c_cases if k in b_cases and ("dec_tok_s" in c_cases[k] or "pf_tok_s" in c_cases[k])]
    if common_keys:
        md.append("## 1. Throughput Comparison (Prefill & Decode)")
        md.append("| Case | Base Dec tok/s | New Dec tok/s | Δ Dec% | Base PF tok/s | New PF tok/s | Δ PF% | Verdict |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for k in common_keys:
            bd = float(b_cases[k].get("dec_tok_s", 0.0))
            cd = float(c_cases[k].get("dec_tok_s", 0.0))
            bp = float(b_cases[k].get("pf_tok_s", 0.0))
            cp = float(c_cases[k].get("pf_tok_s", 0.0))
            dd = (100.0 * (cd - bd) / bd) if bd > 0 else 0.0
            dp = (100.0 * (cp - bp) / bp) if bp > 0 else 0.0
            primary = dp if k.startswith("probeE_") else dd
            verdict = "WIN" if primary >= 2.0 else ("REGRESS" if primary <= -2.0 else "FLAT")
            diff["cases"].append({"case": k, "base_dec": bd, "new_dec": cd, "delta_dec_pct": round(dd, 2), "base_pf": bp, "new_pf": cp, "delta_pf_pct": round(dp, 2), "verdict": verdict})
            md.append(f"| `{k}` | {bd:.2f} | {cd:.2f} | {dd:+.2f}% | {bp:.1f} | {cp:.1f} | {dp:+.2f}% | **{verdict}** |")

    # 2. OLS 1K Fit Diff
    bf, cf = b.get("probeB_1k_fit", {}), c.get("probeB_1k_fit", {})
    if bf and cf:
        md.append("\n## 2. Forced-`R` OLS Verify-Pass Cost Diff (`T(R) = a + b*R`)")
        for key, label in [("wall_a_ms", "Fixed `a` (ms)"), ("wall_b_ms", "Marginal `b` (ms/row)"), ("lane_b_ms", "CPU Lane `b` (ms/row)"), ("route_a_ms", "GPU Route `a` (ms)")]:
            bv, cv = float(bf.get(key, 0.0)), float(cf.get(key, 0.0))
            diff["ols_1k"][key] = {"base": bv, "new": cv, "delta_ms": round(cv - bv, 3)}
            md.append(f"- **{label}**: `{bv:.3f}` -> `{cv:.3f}` (`{cv - bv:+.3f} ms`)")

    # 3. Multi-GPU Skew & Belady Oracle Diff
    bsk, csk = b.get("f_rank_skew"), c.get("f_rank_skew")
    if bsk and csk:
        diff["skew"] = {"base_us": bsk["median_x2_skew_us"], "new_us": csk["median_x2_skew_us"], "delta_us": round(csk["median_x2_skew_us"] - bsk["median_x2_skew_us"], 2)}
        md.append(f"\n## 3. Calibrated Multi-GPU X2 Skew\n- Median X2 skew: `{bsk['median_x2_skew_us']:.2f}` -> `{csk['median_x2_skew_us']:.2f} us` (`{diff['skew']['delta_us']:+.2f} us`)")
    bfu, cfu = b.get("futrec_summary"), c.get("futrec_summary")
    if bfu and cfu:
        diff["belady"] = {
            "base_hit": bfu["actual_hit_pct"], "new_hit": cfu["actual_hit_pct"],
            "base_gap": bfu["belady_gap_pct"], "new_gap": cfu["belady_gap_pct"],
        }
        md.append(f"\n## 4. MoE VRAM Cache Hit vs Belady Oracle\n- Actual hit%: `{bfu['actual_hit_pct']:.2f}%` -> `{cfu['actual_hit_pct']:.2f}%` | Belady gap: `{bfu['belady_gap_pct']:.2f}%` -> `{cfu['belady_gap_pct']:.2f}%`")

    # 4. Anomaly Delta
    ba = set(a.split(":")[0] for a in b.get("anomalies", []))
    ca = set(a.split(":")[0] for a in c.get("anomalies", []))
    diff["anomalies_resolved"] = sorted(ba - ca)
    diff["anomalies_new"] = sorted(ca - ba)
    md.append("\n## 5. Anomaly Gate Delta")
    md.append(f"- **Resolved ({len(diff['anomalies_resolved'])})**: `{diff['anomalies_resolved']}`")
    md.append(f"- **New ({len(diff['anomalies_new'])})**: `{diff['anomalies_new']}`")

    (out_dir / "xray_diff.json").write_text(json.dumps(diff, indent=2))
    (out_dir / "xray_diff.md").write_text("\n".join(md) + "\n")
    print(f"[xray] DIFF DONE -> {out_dir / 'xray_diff.md'} (resolved={len(diff['anomalies_resolved'])}, new={len(diff['anomalies_new'])})", flush=True)
    return diff


# ============================================================================
# Section 7: Orchestrator & Offline --self-test Verification Suite
# ============================================================================

def run_orchestrator(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = Path(args.model).name if args.model else out_dir.name
    if args.parse_only:
        summary = parse_and_report(out_dir, model_name, args.max_power_w, args.max_clock_mhz)
        print(f"[xray] PARSE-ONLY DONE -> {out_dir / 'xray_report.md'} ({len(summary['anomalies'])} anomalies)", flush=True)
        return

    # Mandatory Hardware Safety Pre-Flight Check BEFORE starting any GPU worker
    if not args.skip_safety_check:
        ok, msg, _ = verify_gpu_safety_preflight(args.max_power_w, args.max_clock_mhz)
        print(f"[xray_safety] {msg}", flush=True)
        if not ok:
            raise RuntimeError(f"GPU SAFETY PRE-FLIGHT BLOCKED: {msg}")

    probes = set(p.strip().upper() for p in args.probes.split(",") if p.strip())
    telem = GpuTelemetryMonitor(out_dir / "hw_telemetry.jsonl", interval_s=0.5)
    telem.start()

    def launch(worker_mode: str, extra_env: Dict[str, str], log_file: Path):
        telem.phase_tag = worker_mode
        env = os.environ.copy()
        env.update(extra_env)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--model", str(args.model),
            "--lib", str(args.lib),
            "--ctx", str(args.ctx),
            "--out", str(out_dir),
            "--probes", args.probes,
            "--pprof-level", str(args.pprof_level),
            "--internal-worker", worker_mode,
        ]
        if args.cache_dir:
            cmd.extend(["--cache-dir", str(args.cache_dir)])
        if args.profile:
            cmd.extend(["--profile", str(args.profile)])
        print(f"[xray] launching worker={worker_mode} -> {log_file.name}", flush=True)
        t0 = time.perf_counter()
        with open(log_file, "w") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.perf_counter() - t0
        print(f"[xray] worker={worker_mode} rc={proc.returncode} elapsed={dt:.1f}s", flush=True)
        if proc.returncode != 0:
            tail = log_file.read_text(errors="replace").splitlines()[-40:]
            print("\n".join(tail), file=sys.stderr, flush=True)
            raise RuntimeError(f"worker {worker_mode} failed with rc={proc.returncode}")

    try:
        if probes & {"A", "B", "C", "D", "E"}:
            main_env = {
                "DSV4_XRAY": "1",
                "DSV4_LANEPROF": "1",
                "DSV4_MHIST": "1",
                "DSV4_BLASLOG": "1",
            }
            if "A" in probes:
                main_env["DSV4_CPU_VERIFY"] = os.environ.get("DSV4_CPU_VERIFY", "2")
                main_env["DSV4_SWAPCHK"] = os.environ.get("DSV4_SWAPCHK", "1")
            launch("main", main_env, out_dir / "main.log")

        if "F" in probes:
            launch(
                "f",
                {
                    "DSV4_DPROF": "1",
                    "DSV4_DRPROF": "1",
                    "DSV4_HPROF": "1",
                    "DSV4_EGPROF": "1",
                    "DSV4_STAMP": "4",
                    "DSV4_STAMP_DUMP": str(out_dir / "stamp_dsv4.bin"),
                    "QE_LEDGER": str(out_dir / "qe_ledger.json"),
                    "DSV4_LANEPROF": "1",
                },
                out_dir / "f_dprof.log",
            )

        if "G" in probes:
            g_env = {
                "DSV4_XRAY": "1",
                "DSV4_XRAY_LAYER_TRACE": os.environ.get("DSV4_XRAY_LAYER_TRACE", "1"),
                "DSV4_LANEPROF": "1",
            }
            if args.behavior:
                g_env["DSV4_XRAY_BEH"] = "1"
            launch("g_dspark", g_env, out_dir / "g_dspark.log")
            launch("g_plain", g_env, out_dir / "g_plain.log")

        if "H" in probes:
            for stale in out_dir.glob("futrec_*.bin"):
                stale.unlink()
            launch(
                "h",
                {
                    "DSV4_FUTREC": str(out_dir / "futrec"),
                },
                out_dir / "h_futrec.log",
            )

        if "I" in probes or args.behavior:
            launch(
                "i",
                {
                    "DSV4_XRAY": "1",
                    "DSV4_XRAY_BEH": "1",
                    "DSV4_XRAY_LAYER_TRACE": "1",
                },
                out_dir / "i_beh.log",
            )
    finally:
        telem.stop()

    summary = parse_and_report(out_dir, model_name, args.max_power_w, args.max_clock_mhz)
    print(f"[xray] DONE v{XRAY_VERSION} -> {out_dir / 'xray_report.md'} ({len(summary['anomalies'])} anomalies)", flush=True)


def run_self_test():
    """Zero-GPU comprehensive unit test of every X-Ray v2.0 analyzer, parser, oracle, Perfetto exporter & diff engine."""
    print(f"[self-test] Running DSV4.1-X-Ray v{XRAY_VERSION} synthetic verification (0% GPU)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="dsv4_xray_selftest_") as td:
        root = Path(td)
        d1 = root / "base"
        d2 = root / "cand"
        dd = root / "diff"
        d1.mkdir()
        d2.mkdir()

        # 1. Synthetic main.log (startup + PPROF=2 + MHIST + BLASLOG + seedtier + g_conf)
        (d1 / "main.log").write_text(
            "native lossless ckpt: DeepSeek-V4.1-Flash-1214\n"
            "CPU lane: 24 workers, DRAM BW 112.4 GB/s\n"
            "card 0: used 20.10 GB of 24.00, free 3.90\n"
            "[verify] L00 R=1 max_abs=1.2e-4 PASS\n"
            "SWAPCHK: 40 checks, 0 mismatches\n"
            "pprof: 10000 tokens, 1 chunk(s), level 2, 12345 events; wall 2950.0 ms; forward 2880.0 ms (host); host thread on CPU 3 -> 5 (3 CPUs seen)\n"
            "pprof host: embed+H2D+sync 12.1, engram submit 4.2 (8100 unique rows, batch done at 220.0 ms after the prefill start), borrow on 1.5 / off 1.2, draft window 3.1, head 2.2, ring sync 0.8 ms\n"
            "pprof totals (owner stream, ms; lag = host-latency upper bound inside the stage):\n"
            "pprof   MoE host                  1120.5 ms  lag    45.2\n"
            "pprof   attn core                  640.0 ms  lag    12.0\n"
            "pprof   compressor+indexer         310.0 ms  lag     8.5\n"
            "pprof critical path: embed 10.0 + layers 2700.0 + pipe waits 120.0 + tail 15.0 = 2845.0 ms; GPU span 2910.0 ms; wall 2950.0 ms\n"
            "pprof card 0: own layers 720.0 ms, remote experts 680.0 ms (+ 95.0 wait), link busy 810.0 ms for 17.82 GB (22.0 GB/s while busy)\n"
            "pprof link 0 host copies: DMA 760.0 ms for 16.72 GB = 22.0 GB/s (per copy > 6 MB 19.5 .. 23.8 GB/s); peer / borrowed copies 12: 50.0 ms for 1.10 GB; copy stream idle before 120 copies 90.0 ms (host lag <= 22.0)\n"
            "pprof link 0 by phase: dense 310.0 of 450.0 ms busy, MoE 480.0, other 20.0; prefetch copies 6.50 GB (295.0 ms in dense, 10.0 in MoE)\n"
            "pprof prefetch timing: first copy starts 1.20 ms after the dense window start, last ends 0.80 ms after its end (mean of 40 layers; dense window 11.20 ms mean)\n"
            "pprof host sums: route sync 18.2, list build 42.5, MoE enqueue 55.1, stage_src blocked 6.3 ms over 40 copy-less experts\n"
            "pprof sampled experts (1 in 8 per card; mean us): class / rows: n, wait, dequant, gather+gemm13, glu+q, gemm2, scatter|D2H, sum excl. wait\n"
            "pprof   owner-staged    17-32 n  120: wait   180.0 dq   22.0 g13   85.0 glu  15.0 g2   65.0 sc  18.0 |   205.0\n"
            "mhist <=8: 1200 experts, 4800 rows\n"
            "mhist 9-32: 950 experts, 18200 rows\n"
            "BLASLOG wq_b dev 0 n 10000 N 4096 K 1536: enqueue 18.4 ms\n"
            "seedtier totals: 120 seeds copied from VRAM staging (owner 40 / helper 60 / prefetch 20, 2.26 GB), 120 evictions; end plans still wanted 10 (CPU class 2, not staged 3, not chosen 4, evicted again 1); host copies queued 5, issued 0.09 GB\n"
            "DSpark confidence calibration (sigmoid bucket: tested, accepted rate): 0.0: 10 0.05 0.1: 12 0.15 0.2: 15 0.25 0.3: 20 0.34 0.4: 25 0.44 0.5: 30 0.52 0.6: 40 0.63 0.7: 60 0.72 0.8: 90 0.84 0.9: 150 0.93\n"
        )

        # 2. Synthetic f_dprof.log + qe_ledger.json + stamp_dsv4.bin (with 4 GPUs x 40 layers x 4 slots)
        (d1 / "f_dprof.log").write_text(
            "verify-pass GPU profile R=4 over 20 passes (ms per pass, 40 layers, owner streams; total 38.50): "
            "engram 0.80; hc mixes + pre 1.90; q / kv proj 2.40; compressor + indexer 2.10; wq_b + attention 5.20; "
            "wo_a + wo_b 2.80; hc post + ffn mixes + pre 1.60; router + route D2H 1.10; GPU hot + shared experts 8.40; "
            "lane wait + combine + post 12.20;\n"
            "drafter profile over 40 calls (window + block, card 3 stream, ms per call): GPU 4.820, host enqueue 1.150\n"
            "  embed                            0.120\n"
            "  hc mixes + pre (attn)            0.850\n"
            "  output head (3 cards)            1.420\n"
            "  markov + argmax x5               0.640\n"
            "  head GEMV share card 0 / 1 / 2 (own streams) 0.480 / 0.490 / 0.510\n"
            "  drafter MoE: 12.40 distinct experts of 15.00 row choices per stage\n"
            "head profile target R=4 over 40 calls (ms per card, GEMV only): 0.610 / 0.620 / 0.615 / 0.635\n"
            "EGPROF (ms after submit, mean): R4 n 64 rows 96: L1 rows done 0.320, host at layer 1 0.410, wait end 0.440;\n"
            "EGPROF layer 1 host ms per call: wait + evsync 0.080, of it evsync 0.020, stage + H2D enqueue 0.050 (64 calls)\n"
        )
        (d1 / "qe_ledger.json").write_text(json.dumps({
            "format": "qe-ledger-1", "model": "dsv4",
            "kinds": {"R4": {"steps": 20, "sampled": 20, "gpu_ms": 770.0, "host_ms": 800.0, "tokens": 60.0, "rows": 80.0}},
            "cells": [
                {"kind": "R4", "phase": "attention_proj", "card": 0, "gpu_ms": 48.0, "host_ms": 0, "bytes": 0, "n": 20},
                {"kind": "R4", "phase": "attention_indexer", "card": 0, "gpu_ms": 42.0, "host_ms": 0, "bytes": 0, "n": 20},
                {"kind": "R4", "phase": "attention", "card": 0, "gpu_ms": 104.0, "host_ms": 0, "bytes": 0, "n": 20},
                {"kind": "R4", "phase": "attention_out", "card": 0, "gpu_ms": 56.0, "host_ms": 0, "bytes": 0, "n": 20},
                {"kind": "R4", "phase": "hc_pre", "card": 0, "gpu_ms": 38.0, "host_ms": 0, "bytes": 0, "n": 20},
                {"kind": "R4", "phase": "hc_post", "card": 0, "gpu_ms": 32.0, "host_ms": 0, "bytes": 0, "n": 20},
                {"kind": "R4", "phase": "router", "card": 0, "gpu_ms": 22.0, "host_ms": 0, "bytes": 0, "n": 20},
                {"kind": "R4", "phase": "moe", "card": 0, "gpu_ms": 168.0, "host_ms": 0, "bytes": 0, "n": 20},
                {"kind": "R4", "phase": "tier_lane_wait", "card": 0, "gpu_ms": 244.0, "host_ms": 0, "bytes": 0, "n": 20},
                {"kind": "R4", "phase": "engram", "card": 0, "gpu_ms": 16.0, "host_ms": 0, "bytes": 0, "n": 20},
            ],
        }))

        # Build synthetic stamp_dsv4.bin (4 steps x 4 cards x 40 layers x 4 slots) with known 25 us X2 skew
        steps, nc, nl, slots = 4, 4, NL, 4
        hdr = struct.pack("<6I", 0x34565344, 1, steps, nc, nl, slots)
        body = []
        clock_off = [0, 500_000, 1_200_000, 2_000_000]  # static ns offsets
        for st in range(steps):
            for r in range(nc):
                for l in range(nl):
                    base_ns = (st * nl + l) * 500_000 + 10_000_000
                    # Card 3 arrives 25 us (25,000 ns) later than Card 0
                    t0 = base_ns + clock_off[r] + (25_000 if r == 3 else 0)
                    t1 = base_ns + clock_off[r] + 35_000
                    t2 = t1 + 100_000 + (12_000 if r == 2 else 0)
                    t3 = t1 + 120_000
                    body.extend([t0, t1, t2, t3])
        (d1 / "stamp_dsv4.bin").write_bytes(hdr + struct.pack(f"<{len(body)}Q", *body))

        # 3. Synthetic hw_telemetry.jsonl
        (d1 / "hw_telemetry.jsonl").write_text("\n".join(json.dumps({
            "t_s": i * 0.5, "phase": "main", "mem_avail_mb": 65000.0, "swap_used_mb": 0.0,
            "gpus": [
                {"idx": g, "name": "NVIDIA GeForce RTX 3090", "pm": "Enabled", "pwr_w": 175.0 + g * 5, "pl_w": 290.0,
                 "clk_gr": 1590.0, "clk_mem": 9501.0, "temp_c": 56.0 + g, "util_gpu": 82.0, "util_mem": 75.0,
                 "pcie_gen": 4, "pcie_width": 16, "throttle_mask": "0x0"}
                for g in range(4)
            ],
        }) for i in range(6)) + "\n")

        # 4. Synthetic FUTREC binary (Tag 1 + Tag 2 + Tag 3) testing Belady > LRU/LFU > Actual + Spec cold tax
        fut_words: List[int] = []
        # Prefill chunk tag 3
        fut_words.extend([3, 0, 1024, 1024] + [16] * NE)
        # 20 passes across 4 layers (0..3), 8 VRAM slots per layer (experts 0..7 resident), accessing 0..11 with pattern
        for p in range(20):
            R = 4
            na = 2  # rows 0..1 accepted, rows 2..3 rejected!
            for l in range(4):
                res_bm = [0] * 12
                for e in range(8):
                    res_bm[e >> 5] |= (1 << (e & 31))
                pend_bm = [0] * 12
                pend_bm[0] |= (1 << 8)  # expert 8 pending
                # Rows 0..1 hit 0..5 + cold 8; rows 2..3 hit cold 9, 10, 11 (speculative cold tax!)
                ids = [0, 1, 2, 3, 4, 8,  0, 1, 2, 5, 6, 8,  9, 10, 11, 2, 3, 4,  9, 10, 11, 5, 6, 7]
                preds = [8, 9, 10, 0, 1, 2]
                fut_words.extend([1, l, R, p, p * 2, len(preds)] + ids + preds + res_bm + pend_bm)
            fut_words.extend([2, R, na, p, p * 2, 100 + p * 2, 0] + [10, 11, 12, 13] + [10, 11])
        (d1 / "futrec_0.bin").write_bytes(struct.pack(f"<{len(fut_words)}i", *fut_words))

        # 5. Synthetic Probe G traces + greedy parity (EXACT match)
        for mode, tps, rval, acc in [("dspark", 82.0, 4, 2), ("plain", 36.0, 1, 0)]:
            tr_lines = [json.dumps({"type": "first_token", "tag": "natural_code_T0p0", "drafter": mode, "prompt_len": 80, "first_tok": 100, "pf_ms": 42.0})]
            for st in range(15):
                tr_lines.append(json.dumps({
                    "type": "decode_step", "idx": st + 1, "pos": 80 + st * (acc + 1), "drafter": mode,
                    "R": rval, "acc": acc, "wall_ms": 36.0 if mode == "dspark" else 27.5,
                    "draft_ms": 4.8 if mode == "dspark" else 0.0, "route_ms": 14.0, "lane_ms": 12.0,
                    "head_ms": 1.2, "commit_ms": 0.4, "eg_ms": 0.5, "ncold": 24, "nhot": 216, "ucold": 18,
                    "lane_mb": 340.0, "lane_gb_s": 115.0, "pf_hit": 12, "pf_tot": 18, "p_cal": [0.9, 0.7, 0.5],
                    "layers": [{"l": l, "r": 0.35, "ln": 0.30, "eg": 0.25 if l in (1, 14) else 0.0, "c": 1, "h": 5, "u": 1, "ph": 1, "pt": 1} for l in range(NL)],
                }))
            (d1 / f"trace_{mode}.jsonl").write_text("\n".join(tr_lines) + "\n")
            gids = list(range(100, 150))
            (d1 / f"g_{mode}_cases.json").write_text(json.dumps([{
                "tag": "natural_code_T0p0", "drafter": mode, "temp": 0.0, "prompt_len": 80, "tokens": 50,
                "passes": 15, "pf_ms": 42.0, "dec_s": 0.6, "net_tok_s": tps, "gen_ids": gids,
                "behavior": analyze_token_behavior(gids), "xray": {},
            }]))

        # 6. Synthetic main_cases.json
        mc = {
            "model": "DeepSeek-V4.1-Flash-1214", "load_s": 105.2, "max_ctx": 131072,
            "probeB_1k": {
                "1": {"calls": 16, "wall_ms": 22.0, "route_ms": 13.0, "lane_ms": 6.5, "head_ms": 1.1, "engram_ms": 0.4, "avg_cold": 14.0, "avg_hot": 226.0, "lane_gb_s": 118.0},
                "4": {"calls": 16, "wall_ms": 41.5, "route_ms": 16.0, "lane_ms": 21.5, "head_ms": 1.4, "engram_ms": 0.5, "avg_cold": 42.0, "avg_hot": 918.0, "lane_gb_s": 124.0},
                "6": {"calls": 16, "wall_ms": 54.5, "route_ms": 18.0, "lane_ms": 31.5, "head_ms": 1.6, "engram_ms": 0.6, "avg_cold": 60.0, "avg_hot": 1380.0, "lane_gb_s": 126.0},
            },
            "cases": {
                "probeD_narrative_T0p0": {
                    "prompt_len": 120, "tokens": 200, "passes": 70, "pf_s": 0.05, "dec_s": 2.9, "dec_tok_s": 68.6, "pf_tok_s": 2400.0,
                    "behavior": analyze_token_behavior(list(range(200))),
                    "xray": {"engram": {"cache_hits": 400, "cache_misses": 100, "cache_hit_rate": 0.8}, "workers": {"n": 24, "runs": 100, "gu_imbal": 1.05, "dn_imbal": 1.06, "gu_ms": [0.1] * 24, "dn_ms": [0.1] * 24, "wait_ms": [0.02] * 24}, "l3": {"l3_mb": 192, "cap_mb": 144, "pf_cap_hits": 0}, "df_pos": [{"pos": 0, "cnt": 50, "pred_pcal": 0.85, "actual_acc": 0.84, "ratio": 0.99}], "layers": [{"l": l, "calls": 70, "route_ms": 0.35, "lane_ms": 0.32, "engram_ms": 0.25 if l in (1, 14) else 0.0, "cold": 1.0, "hot": 17.0, "ucold": 0.8, "lane_gb_s": 122.0, "ph": [0.01, 0.16, 0.005, 0.13, 0.005]} for l in range(NL)]},
                },
                "probeE_ctx10000": {"prompt_len": 10000, "tokens": 96, "passes": 35, "pf_s": 2.95, "dec_s": 1.5, "dec_tok_s": 63.3, "pf_tok_s": 3389.8, "xray": {"engram": {"cache_hit_rate": 0.72}}},
            },
        }
        (d1 / "main_cases.json").write_text(json.dumps(mc))

        # 6b. Synthetic Probe I (Item-3 behavioral telemetry: logit uncertainty + 40L residual RMS/NaN sentinel)
        (d1 / "probeI_beh.json").write_text(json.dumps({
            "beh_narrative_1k": {
                "prompt_len": 1024, "tokens": 120, "passes": 42, "dec_tok_s": 68.5,
                "beh": {
                    "enabled": True, "acc_cnt": 95, "acc_ent_bits": 0.62, "acc_top1_p": 0.89, "acc_margin": 4.2,
                    "rej_cnt": 25, "rej_ent_bits": 2.45, "rej_top1_p": 0.44, "rej_margin": 0.85,
                    "logit_nans": 0, "layer_steps": 42,
                    "layer_rms": [round(1.0 + 0.08 * l, 3) for l in range(NL)],
                    "layer_amax": [round(12.0 + 1.5 * l, 2) for l in range(NL)],
                    "layer_nans": [0] * NL,
                },
            },
            "beh_low_ent_mismatch_test": {
                "prompt_len": 1024, "tokens": 120, "passes": 40, "dec_tok_s": 55.0,
                "beh": {
                    "enabled": True, "acc_cnt": 80, "acc_ent_bits": 0.50, "acc_top1_p": 0.91, "acc_margin": 4.5,
                    "rej_cnt": 20, "rej_ent_bits": 0.75, "rej_top1_p": 0.84, "rej_margin": 3.2,
                    "logit_nans": 0, "layer_steps": 40,
                    "layer_rms": [round(1.0 + 0.08 * l, 3) for l in range(NL)],
                    "layer_amax": [round(12.0 + 1.5 * l, 2) for l in range(NL)],
                    "layer_nans": [0] * NL,
                },
            },
        }))
        (d1 / "trace_beh.jsonl").write_text("\n".join([
            json.dumps({"type": "first_token", "tag": "beh_narrative_1k", "drafter": "dspark", "prompt_len": 1024, "first_tok": 100, "pf_ms": 310.0}),
            json.dumps({"type": "decode_step", "idx": 1, "pos": 1024, "drafter": "dspark", "R": 4, "acc": 2, "wall_ms": 35.0, "draft_ms": 4.5, "route_ms": 13.0, "lane_ms": 12.0, "head_ms": 1.1, "commit_ms": 0.4, "eg_ms": 0.5, "ncold": 20, "nhot": 220, "ucold": 16, "lane_mb": 300.0, "lane_gb_s": 125.0, "pf_hit": 10, "pf_tot": 15, "p_cal": [0.9, 0.7, 0.5], "beh": {"p1": 0.88, "mgn": 4.1, "ent": 0.65, "rej_ent": 2.30, "rej_mgn": 0.90, "nan": 0}}),
        ]) + "\n")

        # Run full parse_and_report on d1
        s1 = parse_and_report(d1, "DeepSeek-V4.1-Flash-1214")

        # Assertions on every single v2.1 analyzer!
        assert s1["hw_telemetry"]["samples"] == 6 and s1["hw_telemetry"]["swap_max_mb"] == 0.0
        assert len(s1["pprof_blocks"]) == 1 and s1["pprof_blocks"][0]["ntok"] == 10000
        assert len(s1["pprof_blocks"][0]["sampled_experts"]) == 1 and s1["pprof_blocks"][0]["sampled_experts"][0]["wait_us"] == 180.0
        assert len(s1["mhist"]) == 2 and len(s1["blas_stalls"]) == 1 and s1["seedtier"]["seeds_vram"] == 120
        assert s1["dspark_conf_cal"] is not None and s1["dspark_conf_cal"]["ece"] < 0.05
        assert s1["f_micro"]["drprof"]["gpu_ms"] == 4.82 and len(s1["f_micro"]["hprof"]) == 1
        assert len(s1["f_micro"]["egprof"]["batches"]) == 1 and abs(s1["f_micro"]["egprof"]["batches"][0]["stall_ms"] - 0.03) < 1e-6
        assert abs(s1["f_rank_skew"]["median_x2_skew_us"] - 25.0) < 0.1
        assert s1["f_rank_skew"]["x5"] is not None and abs(s1["f_rank_skew"]["x5"]["median_skew_us"] - 12.0) < 0.1
        assert s1["roofline_ledger"] is not None and len(s1["roofline_ledger"]["rows"]) >= 5
        assert s1["futrec_summary"] is not None
        assert s1["futrec_summary"]["belady_pct"] >= s1["futrec_summary"]["lru_pct"]
        assert s1["futrec_summary"]["belady_pct"] > s1["futrec_summary"]["actual_hit_pct"]
        assert s1["futrec_summary"]["spec_cold_tax"]["rejected_cold"] > 0
        assert len(s1["greedy_parity"]) == 1 and s1["greedy_parity"][0]["exact_equal"] is True
        assert abs(s1["step_speedups"][0]["speedup_x"] - round(82.0 / 36.0, 2)) < 0.01
        assert s1["behavior_telemetry"] is not None
        assert s1["behavior_telemetry"]["cases"][0]["verdict"] == "HIGH_ENTROPY_AMBIGUITY"
        assert s1["behavior_telemetry"]["cases"][1]["verdict"] == "LOW_ENTROPY_MISMATCH"
        assert any("DSPARK_LOW_ENTROPY_REJECTION" in a for a in s1["anomalies"])
        assert (d1 / "perfetto_decode_beh.json").is_file()
        pf_beh = json.loads((d1 / "perfetto_decode_beh.json").read_text())
        assert any(e.get("name") == "Logit Entropy (bits)" for e in pf_beh["traceEvents"])
        assert (d1 / "perfetto_decode_dspark.json").is_file() and (d1 / "perfetto_gpu_stamps.json").is_file()
        pf_j = json.loads((d1 / "perfetto_decode_dspark.json").read_text())
        assert len(pf_j["traceEvents"]) > 50
        assert (d1 / "xray_report.md").is_file() and (d1 / "step_by_step_report.md").is_file()

        # 7. Test --diff mode (candidate with +6% decode win & resolved BLASLOG anomaly)
        mc2 = json.loads(json.dumps(mc))
        mc2["cases"]["probeD_narrative_T0p0"]["dec_tok_s"] = 72.8
        mc2["probeB_1k"]["4"]["wall_ms"] = 39.0
        mc2["probeB_1k"]["6"]["wall_ms"] = 51.0
        (d2 / "main_cases.json").write_text(json.dumps(mc2))
        (d2 / "main.log").write_text((d1 / "main.log").read_text().replace("BLASLOG", "NO_STALL"))
        (d2 / "stamp_dsv4.bin").write_bytes((d1 / "stamp_dsv4.bin").read_bytes())
        (d2 / "futrec_0.bin").write_bytes((d1 / "futrec_0.bin").read_bytes())
        parse_and_report(d2, "DeepSeek-V4.1-Flash-1214")
        diff_res = run_diff_mode(d1, d2, dd)
        assert any(r["case"] == "probeD_narrative_T0p0" and r["verdict"] == "WIN" for r in diff_res["cases"])
        assert "PREFILL_BLAS_LAZY_STALL" in diff_res["anomalies_resolved"]
        assert (dd / "xray_diff.md").is_file()

    print("[self-test] ALL 19/19 X-RAY v2.1 SUBSYSTEM ASSERTIONS PASSED (0% GPU)!", flush=True)


def main():
    ap = argparse.ArgumentParser(description=f"DeepSeek-V4.1-Flash Deep Synthetic X-Ray Diagnostic Suite v{XRAY_VERSION}")
    ap.add_argument("--model", default="", help="Path to DeepSeek-V4.1-Flash checkpoint directory (required unless --parse-only / --diff / --self-test)")
    ap.add_argument("--qengine", default="", help="Path to QEngine repo root (default: $QENGINE_DIR or auto-discover)")
    ap.add_argument("--lib", default="", help="Explicit path to libqdsv4.so (overrides --qengine auto-discovery)")
    ap.add_argument("--cache-dir", default="", help="Engine derived cache directory")
    ap.add_argument("--profile", default="", help="Expert profile file (auto-discovers data/dsv4/expert_profile_1214.txt)")
    ap.add_argument("--ctx", type=int, default=131072, help="Context length (default 131072)")
    ap.add_argument("--out", default="", help="Output directory for raw logs, JSONL traces, Perfetto JSONs, JSON & Markdown reports")
    ap.add_argument("--probes", default="A,B,C,D,E,F", help="Comma-separated probe subset (A..F; add G=flight recorder, H=Belady MoE oracle, I=Item-3 logit/RMS behavior)")
    ap.add_argument("--pprof-level", type=int, default=1, choices=[1, 2], help="Prefill PPROF detail level (1=stages+links, 2=+sampled expert sub-stages on 10K/90K)")
    ap.add_argument("--behavior", action="store_true", help="Enable DSV4_XRAY_BEH=1 (Probe I + logit entropy/margin & 40L RMS in Probe G)")
    ap.add_argument("--max-power-w", type=float, default=290.0, help="Mandatory GPU safety pre-flight power limit ceiling in Watts (default 290)")
    ap.add_argument("--max-clock-mhz", type=float, default=1600.0, help="Mandatory GPU safety pre-flight graphics clock ceiling in MHz (default 1600)")
    ap.add_argument("--skip-safety-check", action="store_true", help="Skip pre-flight GPU power/clock verification (NOT recommended)")
    ap.add_argument("--parse-only", action="store_true", help="Re-parse existing logs/traces/stamps/futrec/ledger in --out without GPU")
    ap.add_argument("--diff", nargs=2, metavar=("BASE_DIR", "CAND_DIR"), help="Offline A/B regression diff between two X-Ray output dirs -> --out/xray_diff.md")
    ap.add_argument("--self-test", action="store_true", help="Run zero-GPU synthetic self-test verifying all v2.0 parsers, oracles, Perfetto & diff")
    ap.add_argument("--internal-worker", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.diff:
        out_dir = Path(args.out) if args.out else Path(args.diff[1])
        run_diff_mode(Path(args.diff[0]), Path(args.diff[1]), out_dir)
        return

    if not args.out:
        ap.error("--out is required unless --self-test or --diff is set")
    if not args.parse_only and not args.model:
        ap.error("--model is required unless --parse-only is set")

    lib_path, prof_path, cache_dir = discover_lib_and_profile(args.qengine, args.lib, args.profile, args.cache_dir)
    args.lib = str(lib_path)
    args.profile = str(prof_path) if prof_path else ""
    args.cache_dir = str(cache_dir)

    if args.internal_worker == "main":
        run_worker_main(args)
    elif args.internal_worker == "f":
        run_worker_f(args)
    elif args.internal_worker == "g_dspark":
        run_worker_g(args, "dspark")
    elif args.internal_worker == "g_plain":
        run_worker_g(args, "plain")
    elif args.internal_worker == "h":
        run_worker_h(args)
    elif args.internal_worker == "i":
        run_worker_i(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
