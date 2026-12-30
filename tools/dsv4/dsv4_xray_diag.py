#!/usr/bin/env python3
"""Deep Synthetic X-Ray Diagnostic Suite for DeepSeek-V4.1-Flash (libqdsv4.so).

Upgraded to full GLM-5.3-Flash X-Ray parity and tailored to DeepSeek-V4.1-Flash-1214:
40 layers (CSA2 4-source sparse attention with packed 4-bit KV, 2-layer FP8 Engram at
L1/L14, 384-expert/top-6 native OCP MXFP4 MoE, FP8 E4M3 32x32 UE8M0 dense trunk,
3-stage DSpark speculative drafter, multi-row INT16 AVX2/AVX-512/scalar CPU lane,
auto-detected L3 prefetch, and P2P/non-P2P multi-GPU splits).

Probes:
  A - Startup hardware, L3, P2P, VRAM & live parity gate (DSV4_CPU_VERIFY=2 + DSV4_SWAPCHK=1)
  B - Isolated forced-R verify-pass OLS regression (R=1..6 @ 1K, R=1,3,6 @ 10K, frozen tier)
  C - Live zero-reload frozen-tier knob A/B sweeps (F8_MMA, L3_MB cap, EARLYMR, BARTOUCH, DF_OPT)
  D - Per-domain decode, 40-layer breakdown, CPU worker stragglers & DSpark df_pos calibration
  E - Context-depth scaling (1K..90K), 10K chunk cliff & GPU prefill micro-phases (DSV4_PPROF=1)
  F - GPU event micro-phases (DSV4_DPROF=1) + %globaltimer barrier-anchored rank-skew (DSV4_STAMP=4)
  G - Side-by-side DSpark vs Plain flight recorder on 5 natural prompts + step_by_step_report.md

Supports `--parse-only` offline report generation and `--qengine` auto-library discovery.
"""

import argparse
import ctypes
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_CANDIDATES = [
    Path(os.environ["QENGINE_DIR"]) if os.environ.get("QENGINE_DIR") else None,
    SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) >= 2 and (SCRIPT_DIR.parents[1] / "src" / "models" / "dsv4").is_dir() else None,
    Path("/src"),
    Path("/app"),
    Path("/opt/qengine_dsv4.1_1214"),
    Path("/opt/qengine"),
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


def load_tokenizer(model_dir: Path):
    tok_json = model_dir / "tokenizer.json"
    from tokenizers import Tokenizer  # type: ignore

    tok = Tokenizer.from_file(str(tok_json))
    return lambda s: tok.encode(s, add_special_tokens=False).ids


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
) -> Tuple[int, float, float, int, int]:
    """Run fresh no-cache prefill + decode loop; returns (ntoks, pf_s, dec_s, passes, reuse)."""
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
            gen += 1
            if out_buf[i] == eos_id:
                hit_eos = True
                break
        if hit_eos:
            break
    dec_s = time.perf_counter() - t1
    return gen, pf_s, dec_s, passes, reuse.value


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


def run_worker_main(args):
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    out_dir = Path(args.out)
    probes = set(p.strip().upper() for p in args.probes.split(",") if p.strip())
    encode_fn = load_tokenizer(model_dir)
    libc = get_libc()
    L = bind_library(lib_path)
    eos_id = L.dsv4_eos()

    cargs = build_create_args(args, dspark=1)
    print(f"[xray_runner] loading model={model_dir.name} args='{cargs}' probes={sorted(probes)}", file=sys.stderr, flush=True)
    t0 = time.perf_counter()
    h = L.dsv4_create(cargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create returned NULL")
    load_s = time.perf_counter() - t0
    print(f"[xray_runner] model_loaded_s={load_s:.2f} max_ctx={L.dsv4_max_ctx(h)}", file=sys.stderr, flush=True)

    results: Dict[str, Any] = {
        "model": model_dir.name,
        "load_s": round(load_s, 2),
        "max_ctx": L.dsv4_max_ctx(h),
        "cases": {},
        "probeB_1k": {},
        "probeB_10k": {},
    }

    # Warmup (2K prefill + 64 decode tokens so dynamic tier & Engram cache settle)
    # Note: if Probe A enabled DSV4_SWAPCHK=1 at launch, run warmup with swap verification ON to verify live swaps,
    # then immediately disable DSV4_SWAPCHK before Probes B-E so synchronous 18.8 MB readbacks never pollute perf probes!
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

    # Probe B: Isolated Forced-R Verify-Pass Cost Regression (frozen tier, zero drafter variance!)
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
            # Untimed 2-step warmup excludes lazy first-step kernel/stream init from R=1 timing!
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

    # Probe C: Controlled Zero-Reload Frozen-Tier Knob A/B Sweeps (F8_MMA, L3_MB cap, EARLYMR, BARTOUCH, DF_OPT)
    if "C" in probes:
        print("[xray_section] Probe C: Controlled Frozen-Tier Zero-Reload Knob A/B Sweep", file=sys.stderr, flush=True)
        L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
        if hasattr(L, "dsv4_xray_set_tier_freeze"):
            L.dsv4_xray_set_tier_freeze(h, 1)
        knob_matrix = [
            ("probeC_default_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_f8mma0_narr", {"DSV4_F8_MMA": "0", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_earlymr0_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "0", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_nobartouch_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "1", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_l3cap32_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": "32"}, p1k_narr, 160),
            ("probeC_l3cap160_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": "160"}, p1k_narr, 160),
            ("probeC_l3uncap_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": "0"}, p1k_narr, 160),
            ("probeC_dfopt1_narr", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "1", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_narr, 160),
            ("probeC_dfopt0_code", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_code, 160),
            ("probeC_dfopt1_code", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "1", "DSV4_EARLYMR": "1", "DSV4_NOBARTOUCH": "0", "DSV4_L3_MB": None}, p1k_code, 160),
        ]
        for tag, env_map, pids, ngen in knob_matrix:
            for k, v in env_map.items():
                set_c_env(libc, k, v)
            L.dsv4_reload_knobs(h)
            L.dsv4_reset(h)
            L.dsv4_xray_reset(h)
            print(f"[xray_case] name={tag}", file=sys.stderr, flush=True)
            ntok, pf_s, dec_s, passes, _ = generate_tokens(L, h, pids, ngen, eos_id)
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
                file=sys.stderr,
                flush=True,
            )
        # Restore defaults & unfreeze tier
        for k, v in [("DSV4_F8_MMA", "1"), ("DSV4_DF_OPT", "0"), ("DSV4_EARLYMR", "1"), ("DSV4_NOBARTOUCH", "0"), ("DSV4_L3_MB", None)]:
            set_c_env(libc, k, v)
        L.dsv4_reload_knobs(h)
        if hasattr(L, "dsv4_xray_set_tier_freeze"):
            L.dsv4_xray_set_tier_freeze(h, 0)

    # Probe D: Per-Domain Decode, 40-Layer Profile, CPU Worker Stragglers & DSpark df_pos Calibration
    if "D" in probes:
        print("[xray_section] Probe D: Per-Domain Decode, Thread Stragglers & DSpark Calibration", file=sys.stderr, flush=True)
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
            ntok, pf_s, dec_s, passes, _ = generate_tokens(L, h, pids, ngen, eos_id)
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
                file=sys.stderr,
                flush=True,
            )

    # Probe E: Context-Depth Prefill, Chunk-Boundary Cliff & GPU Prefill Micro-Phases (DSV4_PPROF=1)
    if "E" in probes:
        print("[xray_section] Probe E: Context-Depth Scaling & Prefill Micro-Phases (DSV4_PPROF=1)", file=sys.stderr, flush=True)
        set_c_env(libc, "DSV4_PPROF", "1")
        L.dsv4_reload_knobs(h)
        L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
        depths = [1024, 4096, 10000, 10500, 32768, 90000]
        for depth in depths:
            if depth + 256 > int(args.ctx):
                continue
            pids = build_token_prompt(encode_fn, DOMAIN_SEEDS["narrative"], depth)
            L.dsv4_reset(h)
            L.dsv4_xray_reset(h)
            tag = f"probeE_ctx{depth}"
            print(f"[xray_case] name={tag} depth={depth}", file=sys.stderr, flush=True)
            ntok, pf_s, dec_s, passes, _ = generate_tokens(L, h, pids, 96, eos_id)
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
                f"[xray_timing] case={tag} depth={depth} pf_tok_s={results['cases'][tag]['pf_tok_s']:.1f} "
                f"dec_tok_s={results['cases'][tag]['dec_tok_s']:.2f}",
                file=sys.stderr,
                flush=True,
            )
        set_c_env(libc, "DSV4_PPROF", "0")
        L.dsv4_reload_knobs(h)

    (out_dir / "main_cases.json").write_text(json.dumps(results, indent=2))
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy(h)


def run_worker_f(args):
    """Probe F: GPU event micro-phases (DSV4_DPROF=1) + %globaltimer barrier-anchored rank skew (DSV4_STAMP=4)."""
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    encode_fn = load_tokenizer(model_dir)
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


def run_worker_g(args, drafter_mode: str):
    """Probe G: Step-by-step & layer-by-layer JSONL flight recorder (DSpark vs Plain on 5 natural prompts)."""
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    out_dir = Path(args.out)
    encode_fn = load_tokenizer(model_dir)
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
        ntok, pf_s, dec_s, passes, _ = generate_tokens(
            L, h, pids, 110, eos_id, log_first_tag=tag, drafter_name=drafter_mode,
        )
        xd = dump_xray(L, h)
        g_meta.append({
            "tag": tag,
            "drafter": drafter_mode,
            "prompt_len": len(pids),
            "tokens": ntok,
            "passes": passes,
            "pf_ms": round(pf_s * 1000.0, 2),
            "dec_s": round(dec_s, 4),
            "net_tok_s": round(max(0, ntok - 1) / max(1e-6, dec_s), 2),
            "xray": xd,
        })
    L.dsv4_xray_set_trace(h, b"")
    (out_dir / f"g_{drafter_mode}_cases.json").write_text(json.dumps(g_meta, indent=2))
    if hasattr(L, "dsv4_destroy"):
        L.dsv4_destroy(h)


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


def median_val(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s)
    return s[m // 2] if m % 2 == 1 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def parse_stamp_bin(stamp_path: Path) -> Optional[Dict[str, Any]]:
    """Parse DSV4_STAMP=4 binary %globaltimer dump with post-X2 barrier clock calibration."""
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

    # Calibrate static cross-GPU clock offset via post-X2 barrier (slot 1): offset[r] = median(t1[r,l] - t1[0,l])
    offsets = [0.0] * nc
    for r in range(1, nc):
        diffs = []
        for st in range(steps):
            for l in range(nl):
                t0 = get(st, 0, l, 1)
                tr = get(st, r, l, 1)
                if t0 > 0 and tr > 0:
                    diffs.append(float(tr - t0))
        offsets[r] = median_val(diffs)

    # Measure calibrated pre-X2 arrival skew (max_r(t0_cal) - min_r(t0_cal)) and per-rank wait (t1 - t0)
    skew_us_list: List[float] = []
    rank_wait_us = [[] for _ in range(nc)]
    slowest_counts = [0] * nc
    for st in range(steps):
        for l in range(nl):
            pre_cal = []
            valid = True
            for r in range(nc):
                t0 = get(st, r, l, 0)
                t1 = get(st, r, l, 1)
                if t0 == 0 or t1 == 0 or t1 < t0:
                    valid = False
                    break
                pre_cal.append((float(t0) - offsets[r]) / 1000.0)
                rank_wait_us[r].append(float(t1 - t0) / 1000.0)
            if not valid:
                continue
            skew_us_list.append(max(pre_cal) - min(pre_cal))
            slowest = max(range(nc), key=lambda r: pre_cal[r])
            slowest_counts[slowest] += 1

    if not skew_us_list:
        return None
    return {
        "steps": steps,
        "nc": nc,
        "nl": nl,
        "offsets_us": [round(o / 1000.0, 2) for o in offsets],
        "median_x2_skew_us": round(median_val(skew_us_list), 2),
        "p95_x2_skew_us": round(sorted(skew_us_list)[int(0.95 * (len(skew_us_list) - 1))], 2),
        "mean_x2_skew_us": round(sum(skew_us_list) / len(skew_us_list), 2),
        "rank_median_x2_wait_us": [round(median_val(w), 2) for w in rank_wait_us],
        "slowest_rank_counts": slowest_counts,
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


def write_step_by_step_report(out_dir: Path, model_name: str):
    """Render GLM-5.3-style step_by_step_report.md + step_summary.json from Probe G traces."""
    traces = {}
    metas = {}
    for mode in ("dspark", "plain"):
        tp = out_dir / f"trace_{mode}.jsonl"
        mp = out_dir / f"g_{mode}_cases.json"
        if tp.is_file():
            traces[mode] = parse_trace_jsonl(tp)
        if mp.is_file():
            metas[mode] = {c["tag"]: c for c in json.loads(mp.read_text())}
    if not traces:
        return

    step_summary = []
    md = [f"# DeepSeek-V4.1-Flash Step-by-Step Flight Recorder (`{model_name}`)\n"]
    md.append("## 1. Side-by-Side Summary (DSpark vs Plain, Natural Unpadded Prompts)")
    md.append("| Prompt | Mode | Prompt Toks | Gen Toks | Passes | Mean R | Mean Acc | Prefill ms | Mean Wall ms | Mean Route ms | Mean Lane ms | Mean Hit% | Net tok/s |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    all_tags = []
    for mode in ("dspark", "plain"):
        for t in traces.get(mode, {}):
            if t not in all_tags:
                all_tags.append(t)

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
            row = {
                "tag": tag,
                "drafter": mode,
                "prompt_len": plen,
                "steps": n,
                "toks": tot_tok + 1,
                "mean_r": round(sum(float(s.get("R", 1)) for s in steps) / n, 2),
                "mean_acc": round(sum(float(s.get("acc", 0)) for s in steps) / n, 2),
                "pf_ms": round(pf_ms, 2),
                "mean_wall_ms": round(tot_w / n, 2),
                "mean_route_ms": round(sum(float(s.get("route_ms", 0.0)) for s in steps) / n, 2),
                "mean_lane_ms": round(sum(float(s.get("lane_ms", 0.0)) for s in steps) / n, 2),
                "mean_hit_pct": round(hit_p, 1),
                "net_tok_s": net_tps,
            }
            step_summary.append(row)
            md.append(
                f"| `{tag}` | `{mode}` | {plen} | {row['toks']} | {n} | {row['mean_r']:.2f} | {row['mean_acc']:.2f} | "
                f"{row['pf_ms']:.1f} | {row['mean_wall_ms']:.2f} | {row['mean_route_ms']:.2f} | {row['mean_lane_ms']:.2f} | "
                f"{row['mean_hit_pct']:.1f}% | **{row['net_tok_s']:.2f}** |"
            )

    md.append("\n## 2. Cold-Start (Passes 1-3) vs Warmup (Passes 4-10) vs Steady-State (Passes 11+)")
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

    md.append("\n## 3. Full Step-by-Step Flight Tables (First 30 Passes per Prompt/Mode)")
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

    (out_dir / "step_summary.json").write_text(json.dumps(step_summary, indent=2))
    (out_dir / "step_by_step_report.md").write_text("\n".join(md) + "\n")


def parse_and_report(out_dir: Path, model_name: str) -> Dict[str, Any]:
    main_log = (out_dir / "main.log").read_text(errors="replace") if (out_dir / "main.log").is_file() else ""
    f_log = (out_dir / "f_dprof.log").read_text(errors="replace") if (out_dir / "f_dprof.log").is_file() else ""
    main_data = json.loads((out_dir / "main_cases.json").read_text()) if (out_dir / "main_cases.json").is_file() else {"cases": {}}

    startup: Dict[str, Any] = {"vram_free_gb": {}, "verify_lines": [], "swapchk_lines": [], "lines": []}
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
            )
        ):
            startup["lines"].append(s)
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
                "R": int(rs),
                "calls": int(rec["calls"]),
                "wall_ms": float(rec.get("wall_ms", 0.0)),
                "draft_ms": float(rec.get("draft_ms", 0.0)),
                "route_ms": float(rec.get("route_ms", 0.0)),
                "lane_ms": float(rec.get("lane_ms", 0.0)),
                "head_ms": float(rec.get("head_ms", 0.0)),
                "engram_ms": float(rec.get("engram_ms", 0.0)),
                "cold": float(rec.get("avg_cold", 0.0)),
                "hot": float(rec.get("avg_hot", 0.0)),
                "lane_gb_s": float(rec.get("lane_gb_s", 0.0)),
            })
        fit = {}
        if len(rows) >= 2:
            xs = [float(x["R"]) for x in rows]
            a_w, b_w, r2_w = ols_linear_fit(xs, [x["wall_ms"] for x in rows])
            a_l, b_l, r2_l = ols_linear_fit(xs, [x["lane_ms"] for x in rows])
            a_g, b_g, r2_g = ols_linear_fit(xs, [x["route_ms"] for x in rows])
            fit = {
                "wall_a_ms": round(a_w, 3), "wall_b_ms": round(b_w, 3), "wall_r2": round(r2_w, 5),
                "lane_a_ms": round(a_l, 3), "lane_b_ms": round(b_l, 3), "lane_r2": round(r2_l, 5),
                "route_a_ms": round(a_g, 3), "route_b_ms": round(b_g, 3), "route_r2": round(r2_g, 5),
            }
        return rows, fit

    # Prefer isolated forced-R Probe B data; fallback to Probe D aggregation if Probe B wasn't run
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

    # Parse Probe E PPROF prefill micro-phase lines from main.log
    pprof_lines = [
        ln.strip() for ln in main_log.splitlines()
        if any(k in ln for k in ("prefill profile", "list build", "MoE enqueue", "MoE resident", "host experts", "CPU lane prefill", "pprof:"))
    ]

    # Parse Probe F DPROF & calibrated stamp_dsv4.bin
    dprof_lines = [
        ln.strip() for ln in f_log.splitlines()
        if any(k in ln for k in ("verify-pass GPU profile", "decode GPU profile", "drafter profile", "SWAPCHK:"))
    ]
    rank_skew = parse_stamp_bin(out_dir / "stamp_dsv4.bin")

    # Automated Anomaly Detection (15+ GLM5.3 + DSV4.1 detectors)
    anomalies: List[str] = []

    # 1. CRITICAL: Startup CPU-vs-GPU parity failures
    for vl in startup["verify_lines"]:
        if "FAIL" in vl and "0 FAIL" not in vl:
            anomalies.append(f"CRITICAL_CPU_VERIFY: {vl}")

    # 2. CRITICAL: Swap integrity mismatches
    for sl in startup["swapchk_lines"] + dprof_lines:
        m = re.search(r"SWAPCHK:\s*(\d+)\s*checks,\s*(\d+)\s*mismatches", sl)
        if m and int(m.group(2)) > 0:
            anomalies.append(f"CRITICAL_SWAPCHK: {sl}")

    # 3. VRAM headroom
    for cid, fgb in startup["vram_free_gb"].items():
        if fgb < 0.128:
            anomalies.append(f"VRAM_HEADROOM_LOW: card {cid} has only {fgb * 1024:.0f} MB free VRAM (< 128 MB)")

    # 4. io_uring check
    if "io_uring unavailable" in main_log:
        anomalies.append("IO_URING_DISABLED: Engram fell back to sync preads (pass --security-opt seccomp=unconfined)")

    # 5. Swap check from /proc/meminfo
    try:
        mi = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            p = ln.split()
            if len(p) >= 2:
                mi[p[0].rstrip(":")] = int(p[1])
        swap_used_mb = (mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024.0
        if swap_used_mb > 1.0:
            anomalies.append(f"SWAP_USED: host swap used = {swap_used_mb:.1f} MiB (> 0 B)")
    except Exception:
        pass

    # 6-13. Per-domain decode, layer hotspots, CPU thread stragglers, L3 cap truncations, df_pos bias, Engram
    for cn, cd in cases.items():
        if not cn.startswith("probeD_"):
            continue
        xd = cd.get("xray", {})
        layers = xd.get("layers", [])
        eg = xd.get("engram", {})
        workers = xd.get("workers", {})
        l3 = xd.get("l3", {})
        df_pos = xd.get("df_pos", [])

        # CPU worker thread stragglers (GLM parity: gu_imbal / dn_imbal > 1.15)
        if int(workers.get("runs", 0)) > 10:
            gui = float(workers.get("gu_imbal", 1.0))
            dni = float(workers.get("dn_imbal", 1.0))
            if gui > 1.15 or dni > 1.15:
                anomalies.append(f"CPU_STRAGGLER ({cn}): gu_imbal={gui:.2f}x, dn_imbal={dni:.2f}x (> 1.15x, workers={workers.get('n')})")

        # L3 prefetch cap truncations
        if int(l3.get("pf_cap_hits", 0)) > 20 and int(l3.get("cap_mb", 0)) > 0:
            anomalies.append(f"L3_CAP_TRUNC ({cn}): pf_cap_hits={l3['pf_cap_hits']} at cap={l3['cap_mb']} MB (L3={l3.get('l3_mb')} MB)")

        # DSpark per-position calibration bias (GLM parity: outside [0.75, 1.25] for cnt >= 10)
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
            if bws:
                avg_bw = sum(bws) / len(bws)
                if avg_bw < 100.0:
                    anomalies.append(f"CPU_LANE_BW_LOW ({cn}): mean CPU lane BW = {avg_bw:.1f} GB/s (< 100 GB/s)")
            ovh = sum(float(l["ph"][0]) + float(l["ph"][2]) + float(l["ph"][4]) for l in layers if len(l.get("ph", [])) == 5)
            if tot_lane > 1.0 and (ovh / tot_lane) > 0.10:
                anomalies.append(f"CPU_LANE_NON_GEMV_OVH ({cn}): prep+glu+combine = {ovh:.2f} ms ({100.0 * ovh / tot_lane:.1f}%)")
            eg_ms = sum(float(l.get("engram_ms", 0.0)) for l in layers)
            if eg_ms > 1.5:
                anomalies.append(f"ENGRAM_STALL ({cn}): engram_ms = {eg_ms:.2f} ms/pass (L1={layers[1]['engram_ms']:.2f}, L14={layers[14]['engram_ms']:.2f})")

    # 14. Prefill chunk-boundary cliff (10000 vs 10500)
    if "probeE_ctx10000" in cases and "probeE_ctx10500" in cases:
        p10 = float(cases["probeE_ctx10000"]["pf_tok_s"])
        p105 = float(cases["probeE_ctx10500"]["pf_tok_s"])
        if p10 > 0 and (p10 - p105) / p10 > 0.15:
            anomalies.append(f"PREFILL_CHUNK_CLIFF: ctx=10000 ({p10:.1f}) vs ctx=10500 ({p105:.1f} tok/s)")

    # 15. Probe C frozen-tier F8_MMA regression check
    if "probeC_default_narr" in cases and "probeC_f8mma0_narr" in cases:
        t_on = float(cases["probeC_default_narr"]["dec_tok_s"])
        t_off = float(cases["probeC_f8mma0_narr"]["dec_tok_s"])
        if t_on < t_off * 0.985:
            anomalies.append(f"F8_MMA_REGRESSION (frozen-tier): DSV4_F8_MMA=1 ({t_on:.2f}) < =0 ({t_off:.2f} tok/s)")

    # 16. Multi-GPU calibrated AR/X2 skew (GLM parity: > 40 us/layer)
    if rank_skew and float(rank_skew["median_x2_skew_us"]) > 40.0:
        anomalies.append(
            f"GPU_AR_SKEW: median calibrated X2 arrival skew = {rank_skew['median_x2_skew_us']:.1f} us/layer "
            f"(p95={rank_skew['p95_x2_skew_us']:.1f} us, slowest_counts={rank_skew['slowest_rank_counts']})"
        )

    summary = {
        "model": model_name,
        "load_s": main_data.get("load_s"),
        "max_ctx": main_data.get("max_ctx"),
        "startup": startup,
        "probeB_1k_table": r_table_1k,
        "probeB_1k_fit": r_fit_1k,
        "probeB_10k_table": r_table_10k,
        "probeB_10k_fit": r_fit_10k,
        "cases": {k: {kk: vv for kk, vv in v.items() if kk != "xray"} for k, v in cases.items()},
        "pprof_lines": pprof_lines[:40],
        "dprof_lines": dprof_lines[:40],
        "f_rank_skew": rank_skew,
        "anomalies": anomalies,
    }
    (out_dir / "xray_summary.json").write_text(json.dumps(summary, indent=2))

    # Build Markdown report
    md = [f"# Deep Synthetic X-Ray Report: `{model_name}` (DeepSeek-V4.1-Flash)\n"]
    md.append("## 1. Probe A: Startup Hardware, Memory, Topology & Parity Gate")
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

    if r_table_1k:
        md.append("\n## 2. Probe B: Isolated Forced-`R` Verify-Pass Cost Curve & OLS Regression")
        if r_fit_1k:
            md.append(
                f"- **1K Wall OLS (`T(R) = a + b*R`)**: `a = {r_fit_1k['wall_a_ms']:.3f} ms`, `b = {r_fit_1k['wall_b_ms']:.3f} ms/row`, `R^2 = {r_fit_1k['wall_r2']:.4f}`"
            )
            md.append(
                f"- **1K CPU Lane OLS**: `a = {r_fit_1k['lane_a_ms']:.3f} ms`, `b = {r_fit_1k['lane_b_ms']:.3f} ms/row`, `R^2 = {r_fit_1k['lane_r2']:.4f}`"
            )
            md.append(
                f"- **1K GPU Route-Wait OLS**: `a = {r_fit_1k['route_a_ms']:.3f} ms`, `b = {r_fit_1k['route_b_ms']:.3f} ms/row`, `R^2 = {r_fit_1k['route_r2']:.4f}`\n"
            )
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
        md.append("\n## 4. Probe D: Per-Domain Decode, Thread Stragglers & DSpark Calibration")
        md.append("| Domain | toks | passes | tok/pass | dec tok/s | route ms | lane ms | ph_ovh% | lane GB/s | hit% | gu_imbal | dn_imbal | eg ms | eg cache% |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cn in d_keys:
            cd = cases[cn]
            xd = cd.get("xray", {})
            layers = xd.get("layers", [])
            eg = xd.get("engram", {})
            wk = xd.get("workers", {})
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
                f"{tot_eg:.2f} | {100.0 * eg.get('cache_hit_rate', 0):.1f}% |"
            )

        # DSpark per-position calibration table (aggregated across Probe D)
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
            md.append("\n### DSpark Per-Position Calibration (`df_pos`, aggregated across Probe D)")
            md.append("| Draft Pos | Tested | Mean Pred `p_cal` | Actual Acc | Ratio (`act/pred`) |")
            md.append("|---:|---:|---:|---:|---:|")
            for p, d in enumerate(pos_agg):
                if d["cnt"] <= 0:
                    continue
                mp = d["pred"] / d["cnt"]
                ma = d["acc"] / d["cnt"]
                md.append(f"| {p} | {d['cnt']} | {mp:.3f} | {ma:.3f} | {ma / max(1e-6, mp):.2f}x |")

        # Per-worker CPU straggler summary from reference domain
        ref_cn = "probeD_narrative_T0p0" if "probeD_narrative_T0p0" in cases else d_keys[0]
        wk = cases[ref_cn].get("xray", {}).get("workers", {})
        if int(wk.get("n", 0)) > 0 and wk.get("gu_ms"):
            gu = wk["gu_ms"]
            dn = wk["dn_ms"]
            wt = wk["wait_ms"]
            md.append(f"\n### CPU Lane Worker Straggler Summary (`{ref_cn}`, `n={wk['n']}`, `runs={wk['runs']}`)")
            md.append(
                f"- **Gate/Up (`ph1`)**: min=`{min(gu):.3f}`, p50=`{median_val(gu):.3f}`, max=`{max(gu):.3f}` ms (`imbal={wk.get('gu_imbal', 1.0):.2f}x`, `stolen1={wk.get('stolen1', 0)}`)"
            )
            md.append(
                f"- **Down (`ph3`)**: min=`{min(dn):.3f}`, p50=`{median_val(dn):.3f}`, max=`{max(dn):.3f}` ms (`imbal={wk.get('dn_imbal', 1.0):.2f}x`, `stolen3={wk.get('stolen3', 0)}`)"
            )
            md.append(
                f"- **Barrier Wait**: min=`{min(wt):.3f}`, p50=`{median_val(wt):.3f}`, max=`{max(wt):.3f}` ms"
            )

        # Print per-layer hotspot table from reference domain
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
    if e_keys:
        md.append("\n## 5. Probe E: Context-Depth Prefill, Chunk Cliff & Micro-Phases (`DSV4_PPROF=1`)")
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
        if pprof_lines:
            md.append("\n### Prefill Micro-Phase Lines (`DSV4_PPROF=1`)")
            for pl in pprof_lines[:24]:
                md.append(f"- `{pl}`")

    if dprof_lines or rank_skew:
        md.append("\n## 6. Probe F: GPU Event Micro-Phases (`DSV4_DPROF=1`) & Calibrated Multi-GPU Skew (`DSV4_STAMP=4`)")
        if rank_skew:
            md.append(
                f"- **Calibrated X2 Arrival Skew (`stamp_dsv4.bin`, {rank_skew['steps']} steps x {rank_skew['nc']} GPUs x {rank_skew['nl']} layers)**: "
                f"median=`{rank_skew['median_x2_skew_us']:.2f} us`, p95=`{rank_skew['p95_x2_skew_us']:.2f} us`, mean=`{rank_skew['mean_x2_skew_us']:.2f} us`"
            )
            md.append(f"- **Post-X2 Barrier Clock Offsets (us vs GPU 0)**: `{rank_skew['offsets_us']}`")
            md.append(f"- **Per-Rank Median X2 Wait (us)**: `{rank_skew['rank_median_x2_wait_us']}` | **Slowest Rank Counts**: `{rank_skew['slowest_rank_counts']}`")
        for l in dprof_lines[:25]:
            md.append(f"- `{l}`")

    write_step_by_step_report(out_dir, model_name)
    if (out_dir / "step_summary.json").is_file():
        md.append("\n## 7. Probe G: Side-by-Side Flight Recorder Summary (`step_by_step_report.md`)")
        md.append("See `step_by_step_report.md` and `step_summary.json` for full step-by-step DSpark vs Plain flight tables.")

    md.append(f"\n## 8. Automated Anomaly Detector ({len(anomalies)} findings)")
    if anomalies:
        for a in anomalies:
            md.append(f"- **{a}**")
    else:
        md.append("- No automated anomalies flagged.")

    (out_dir / "xray_report.md").write_text("\n".join(md) + "\n")
    return summary


def run_orchestrator(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = Path(args.model).name if args.model else out_dir.name
    if args.parse_only:
        summary = parse_and_report(out_dir, model_name)
        print(f"[xray] PARSE-ONLY DONE -> {out_dir / 'xray_report.md'} ({len(summary['anomalies'])} anomalies)", flush=True)
        return

    probes = set(p.strip().upper() for p in args.probes.split(",") if p.strip())

    def launch(worker_mode: str, extra_env: Dict[str, str], log_file: Path):
        env = os.environ.copy()
        env.update(extra_env)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--model", str(args.model),
            "--lib", str(args.lib),
            "--ctx", str(args.ctx),
            "--out", str(out_dir),
            "--probes", args.probes,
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

    if probes & {"A", "B", "C", "D", "E"}:
        main_env = {
            "DSV4_XRAY": "1",
            "DSV4_LANEPROF": "1",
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
                "DSV4_STAMP": "4",
                "DSV4_STAMP_DUMP": str(out_dir / "stamp_dsv4.bin"),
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
        launch("g_dspark", g_env, out_dir / "g_dspark.log")
        launch("g_plain", g_env, out_dir / "g_plain.log")

    summary = parse_and_report(out_dir, model_name)
    print(f"[xray] DONE -> {out_dir / 'xray_report.md'} ({len(summary['anomalies'])} anomalies)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash Deep Synthetic X-Ray Diagnostic Suite (GLM-5.3 Parity)")
    ap.add_argument("--model", default="", help="Path to DeepSeek-V4.1-Flash checkpoint directory (required unless --parse-only)")
    ap.add_argument("--qengine", default="", help="Path to QEngine repo root (default: $QENGINE_DIR or auto-discover)")
    ap.add_argument("--lib", default="", help="Explicit path to libqdsv4.so (overrides --qengine auto-discovery)")
    ap.add_argument("--cache-dir", default="", help="Engine derived cache directory")
    ap.add_argument("--profile", default="", help="Expert profile file (auto-discovers data/dsv4/expert_profile_1214.txt)")
    ap.add_argument("--ctx", type=int, default=131072, help="Context length (default 131072)")
    ap.add_argument("--out", required=True, help="Output directory for raw logs, JSONL traces, JSON, and Markdown reports")
    ap.add_argument("--probes", default="A,B,C,D,E,F", help="Comma-separated probe subset (A,B,C,D,E,F; add G for flight recorder)")
    ap.add_argument("--parse-only", action="store_true", help="Re-parse existing logs/traces/stamp_dsv4.bin in --out without GPU")
    ap.add_argument("--internal-worker", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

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
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
