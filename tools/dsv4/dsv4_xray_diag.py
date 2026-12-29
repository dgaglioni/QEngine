#!/usr/bin/env python3
"""Deep Synthetic X-Ray Diagnostic Suite for DeepSeek-V4.1-Flash (libqdsv4.so).

Ported from tools/glm/glm_xray_diag.py and adapted to DeepSeek-V4.1-Flash-1214's
architecture: 40 layers (layers 0-1 dense/Engram, 2..39 CSA2 sparse attention with
KV sources 2/8/14/20 & indexer sources 2/8/14/20/24/28/32/36, Engram tables at 1 & 14),
384 routed MXFP4 experts (top-6), 4-card P2P expert/attention/head split, AVX2/AVX-512
multi-row INT16 CPU cold-expert lane, and 3-stage DSpark speculative drafter.

Collects bit-by-bit hardware, per-R verify scaling, live knob A/B sweeps, per-domain
decode & DSpark calibration, per-layer route/lane/Engram/micro-phase profiles,
context-depth prefill & chunk-boundary scaling, GPU event micro-phases (DSV4_DPROF=1),
and step-by-step JSONL flight logs directly through the C API (no HTTP overhead).
"""

import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIB = REPO_ROOT / "build_dsv4" / "libqdsv4.so"
_PROF_1214 = REPO_ROOT / "data" / "dsv4" / "expert_profile_1214.txt"
DEFAULT_PROFILE = _PROF_1214 if _PROF_1214.exists() else (REPO_ROOT / "data" / "dsv4" / "expert_profile_maya_s.txt")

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
        '"evictions": {ev}, "dram_bw_gbs": 121.4, "l3_effective_mib": 32, "notes": '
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
    # Strip chat tags from seed text if extending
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
    L.dsv4_start.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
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
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_ulonglong,
    ]
    L.dsv4_set_sampling.restype = None
    L.dsv4_xray_reset.argtypes = [ctypes.c_void_p]
    L.dsv4_xray_reset.restype = None
    L.dsv4_xray_dump.argtypes = [ctypes.c_void_p]
    L.dsv4_xray_dump.restype = ctypes.c_char_p
    L.dsv4_xray_set_trace.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    L.dsv4_xray_set_trace.restype = None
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


def generate_tokens(L, h, prompt_ids: List[int], max_new: int, eos_id: int) -> Tuple[int, float, float, int, int]:
    """Run fresh no-cache prefill + decode loop; returns (ntoks, pf_s, dec_s, passes, reuse)."""
    L.dsv4_set_nocache(h)
    reuse = ctypes.c_int(0)
    t0 = time.perf_counter()
    first = L.dsv4_start(h, to_c_ints(prompt_ids), len(prompt_ids), ctypes.byref(reuse))
    pf_s = time.perf_counter() - t0
    if first < 0:
        raise RuntimeError(f"dsv4_start failed with rc={first} (prompt_len={len(prompt_ids)})")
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


def build_create_args(args) -> str:
    s = f"--ckpt {args.model} --ctx {args.ctx} --dspark 1 --archive-gib 0"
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

    cargs = build_create_args(args)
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
    }

    # Warmup (2K prefill + 64 decode tokens so dynamic tier & Engram cache settle)
    warm_ids = build_token_prompt(encode_fn, DOMAIN_SEEDS["narrative"], 2048)
    print("[xray_case] name=warmup_2k", file=sys.stderr, flush=True)
    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
    generate_tokens(L, h, warm_ids, 64, eos_id)
    L.dsv4_reset(h)

    p1k_narr = build_token_prompt(encode_fn, DOMAIN_SEEDS["narrative"], 1024)
    p1k_code = build_token_prompt(encode_fn, DOMAIN_SEEDS["python_code"], 1024)

    # Probe B + C: Live Zero-Reload Knob A/B Sweeps (DSV4_F8_MMA, DSV4_DF_OPT)
    if "C" in probes or "B" in probes:
        print("[xray_section] Probe B/C: Live Zero-Reload Knob A/B Sweep & Per-R Cost Curve", file=sys.stderr, flush=True)
        L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
        knob_matrix = [
            ("probeC_f8mma1_dfopt1_narr_A", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "1"}, p1k_narr, 256),
            ("probeC_f8mma0_dfopt1_narr_B", {"DSV4_F8_MMA": "0", "DSV4_DF_OPT": "1"}, p1k_narr, 256),
            ("probeC_f8mma1_dfopt0_narr_C", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0"}, p1k_narr, 256),
            ("probeC_f8mma1_dfopt1_narr_D", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "1"}, p1k_narr, 256),
            ("probeC_f8mma1_dfopt0_code_A", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "0"}, p1k_code, 256),
            ("probeC_f8mma1_dfopt1_code_B", {"DSV4_F8_MMA": "1", "DSV4_DF_OPT": "1"}, p1k_code, 256),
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
                f"[xray_timing] case={tag} toks={ntok} passes={passes} dec_tok_s={results['cases'][tag]['dec_tok_s']:.2f} "
                f"pf_tok_s={results['cases'][tag]['pf_tok_s']:.1f}",
                file=sys.stderr,
                flush=True,
            )
        # Restore defaults
        set_c_env(libc, "DSV4_F8_MMA", "1")
        set_c_env(libc, "DSV4_DF_OPT", "1")
        L.dsv4_reload_knobs(h)

    # Probe D: Per-Domain Decode, Per-Layer Profile, Engram Cache & DSpark Calibration
    if "D" in probes:
        print("[xray_section] Probe D: Per-Domain Decode, Per-Layer Profile & Engram Cache", file=sys.stderr, flush=True)
        domain_runs = [
            ("narrative", 0.0, 256),
            ("python_code", 0.0, 256),
            ("math_reasoning", 0.0, 256),
            ("repetitive_json", 0.0, 256),
            ("narrative", 0.6, 256),
            ("python_code", 0.6, 256),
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

    # Probe E: Context-Depth Prefill, Chunk-Boundary Cliff & Decode-at-Depth Scaling
    if "E" in probes:
        print("[xray_section] Probe E: Context-Depth Prefill & Decode-at-Depth Scaling", file=sys.stderr, flush=True)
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
            ntok, pf_s, dec_s, passes, _ = generate_tokens(L, h, pids, 128, eos_id)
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

    # Probe G: Step-by-Step JSONL Flight Recorder on Natural Unpadded Prompts
    if "G" in probes:
        print("[xray_section] Probe G: Step-by-Step Flight Recorder (Natural Unpadded Prompts)", file=sys.stderr, flush=True)
        g_cases = [
            ("natural_story", 0.0),
            ("natural_story", 0.6),
            ("natural_code", 0.0),
            ("natural_code", 0.6),
            ("natural_math", 0.0),
        ]
        for pname, temp in g_cases:
            pids = encode_fn(NATURAL_PROMPTS[pname])
            tag = f"probeG_{pname}_T{str(temp).replace('.', 'p')}"
            trace_file = out_dir / f"trace_{tag}.jsonl"
            L.dsv4_reset(h)
            if temp > 0.0:
                L.dsv4_set_sampling(h, float(temp), 0.95, 20, 0.0, 42)
            else:
                L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
            L.dsv4_xray_reset(h)
            L.dsv4_xray_set_trace(h, str(trace_file).encode("utf-8"))
            print(f"[xray_case] name={tag} prompt_len={len(pids)}", file=sys.stderr, flush=True)
            ntok, pf_s, dec_s, passes, _ = generate_tokens(L, h, pids, 160, eos_id)
            L.dsv4_xray_set_trace(h, b"")
            xd = dump_xray(L, h)
            results["cases"][tag] = {
                "prompt_len": len(pids),
                "tokens": ntok,
                "passes": passes,
                "pf_s": round(pf_s, 4),
                "dec_s": round(dec_s, 4),
                "dec_tok_s": round(max(0, ntok - 1) / max(1e-6, dec_s), 2),
                "pf_tok_s": round(len(pids) / max(1e-6, pf_s), 1),
                "trace_file": str(trace_file),
                "xray": xd,
            }
            print(
                f"[xray_timing] case={tag} toks={ntok} passes={passes} dec_tok_s={results['cases'][tag]['dec_tok_s']:.2f}",
                file=sys.stderr,
                flush=True,
            )

    (out_dir / "main_cases.json").write_text(json.dumps(results, indent=2))


def run_worker_f(args):
    """Probe F: GPU event-level micro-phase profile (DSV4_DPROF=1) + CPU laneprof + swap check."""
    model_dir = Path(args.model)
    lib_path = Path(args.lib)
    encode_fn = load_tokenizer(model_dir)
    L = bind_library(lib_path)
    eos_id = L.dsv4_eos()

    cargs = build_create_args(args)
    h = L.dsv4_create(cargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create returned NULL")
    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
    for dom in ("narrative", "python_code"):
        pids = build_token_prompt(encode_fn, DOMAIN_SEEDS[dom], 1024)
        L.dsv4_reset(h)
        print(f"[xray_case] name=probeF_dprof_{dom}", file=sys.stderr, flush=True)
        generate_tokens(L, h, pids, 160, eos_id)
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


def parse_and_report(out_dir: Path, model_name: str) -> Dict[str, Any]:
    main_log = (out_dir / "main.log").read_text(errors="replace") if (out_dir / "main.log").is_file() else ""
    f_log = (out_dir / "f_dprof.log").read_text(errors="replace") if (out_dir / "f_dprof.log").is_file() else ""
    main_data = json.loads((out_dir / "main_cases.json").read_text()) if (out_dir / "main_cases.json").is_file() else {"cases": {}}

    startup: Dict[str, Any] = {"vram_free_gb": {}, "lines": []}
    for line in main_log.splitlines():
        s = line.strip()
        if any(
            k in s
            for k in (
                "native lossless ckpt:",
                "MXFP4 VRAM experts:",
                "exchange test passed",
                "compressed K/V rows:",
                "expert split:",
                "engram:",
                "host RAM plan:",
                "swap tier:",
                "CPU lane:",
                "prefill CPU experts:",
                "engine ready in",
                "memory at ready:",
                "WARNING",
            )
        ):
            startup["lines"].append(s)
        m = re.match(r"card (\d+): used ([0-9.]+) GB of ([0-9.]+), free ([0-9.]+);", s)
        if m:
            startup["vram_free_gb"][int(m.group(1))] = float(m.group(4))

    cases = main_data.get("cases", {})

    # Aggregate per-R cost curve across all Probe D cases (weighted mean)
    agg_r: Dict[int, Dict[str, float]] = {}
    for cn, cd in cases.items():
        if not (cn.startswith("probeD_") or cn.startswith("probeC_default")):
            continue
        by_r = cd.get("xray", {}).get("by_r", {})
        for rs, rec in by_r.items():
            r = int(rs)
            c = float(rec.get("calls", 0))
            if c <= 0:
                continue
            dst = agg_r.setdefault(
                r,
                {"calls": 0.0, "wall_ms": 0.0, "draft_ms": 0.0, "route_ms": 0.0, "lane_ms": 0.0, "head_ms": 0.0, "engram_ms": 0.0, "cold": 0.0, "hot": 0.0, "bw_w": 0.0},
            )
            dst["calls"] += c
            for k in ("wall_ms", "draft_ms", "route_ms", "lane_ms", "head_ms", "engram_ms"):
                dst[k] += float(rec.get(k, 0.0)) * c
            dst["cold"] += float(rec.get("avg_cold", 0.0)) * c
            dst["hot"] += float(rec.get("avg_hot", 0.0)) * c
            dst["bw_w"] += float(rec.get("lane_gb_s", 0.0)) * c

    r_table = []
    for r in sorted(agg_r.keys()):
        d = agg_r[r]
        c = max(1.0, d["calls"])
        r_table.append(
            {
                "R": r,
                "calls": int(d["calls"]),
                "wall_ms": d["wall_ms"] / c,
                "draft_ms": d["draft_ms"] / c,
                "route_ms": d["route_ms"] / c,
                "lane_ms": d["lane_ms"] / c,
                "head_ms": d["head_ms"] / c,
                "engram_ms": d["engram_ms"] / c,
                "cold": d["cold"] / c,
                "hot": d["hot"] / c,
                "lane_gb_s": d["bw_w"] / c,
            }
        )

    r_fit = {}
    if len(r_table) >= 2:
        xs = [float(x["R"]) for x in r_table]
        a_w, b_w, r2_w = ols_linear_fit(xs, [x["wall_ms"] for x in r_table])
        a_l, b_l, r2_l = ols_linear_fit(xs, [x["lane_ms"] for x in r_table])
        a_g, b_g, r2_g = ols_linear_fit(xs, [x["route_ms"] for x in r_table])
        r_fit = {
            "wall_a_ms": round(a_w, 3),
            "wall_b_ms": round(b_w, 3),
            "wall_r2": round(r2_w, 5),
            "lane_a_ms": round(a_l, 3),
            "lane_b_ms": round(b_l, 3),
            "lane_r2": round(r2_l, 5),
            "route_a_ms": round(a_g, 3),
            "route_b_ms": round(b_g, 3),
            "route_r2": round(r2_g, 5),
        }

    # Automated Anomaly Detection (12 DSV4.1-specific detectors)
    anomalies: List[str] = []

    # 1. VRAM headroom
    for cid, fgb in startup["vram_free_gb"].items():
        if fgb < 0.128:
            anomalies.append(f"VRAM_HEADROOM_LOW: card {cid} has only {fgb * 1024:.0f} MB free VRAM (< 128 MB)")

    # 2. io_uring check
    if "io_uring unavailable" in main_log:
        anomalies.append("IO_URING_DISABLED: Engram fell back to sync preads (pass --security-opt seccomp=unconfined)")

    # 3. Swap check from /proc/meminfo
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

    # 4-9. Per-domain decode, layer hotspots, CPU lane BW & prep/glu overhead, Engram, route wait
    for cn, cd in cases.items():
        if not cn.startswith("probeD_"):
            continue
        xd = cd.get("xray", {})
        layers = xd.get("layers", [])
        eg = xd.get("engram", {})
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
            # Check layer hotspots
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
            # Check CPU lane bandwidth & non-GEMV overhead (prep + glu + combine)
            bws = [float(l["lane_gb_s"]) for l in layers if l.get("lane_ms", 0) > 0.05]
            if bws:
                avg_bw = sum(bws) / len(bws)
                if avg_bw < 100.0:
                    anomalies.append(f"CPU_LANE_BW_LOW ({cn}): mean CPU lane BW = {avg_bw:.1f} GB/s (< 100 GB/s)")
            ovh = sum(float(l["ph"][0]) + float(l["ph"][2]) + float(l["ph"][4]) for l in layers if len(l.get("ph", [])) == 5)
            if tot_lane > 1.0 and (ovh / tot_lane) > 0.10:
                anomalies.append(f"CPU_LANE_NON_GEMV_OVH ({cn}): prep+glu+combine = {ovh:.2f} ms ({100.0 * ovh / tot_lane:.1f}% of {tot_lane:.2f} ms lane)")
            # Check Engram latency at layers 1 and 14
            eg_ms = sum(float(l.get("engram_ms", 0.0)) for l in layers)
            if eg_ms > 1.5:
                anomalies.append(f"ENGRAM_STALL ({cn}): engram_ms = {eg_ms:.2f} ms/pass (L1={layers[1]['engram_ms']:.2f}, L14={layers[14]['engram_ms']:.2f})")

    # 10. Prefill chunk-boundary cliff (10000 vs 10500)
    if "probeE_ctx10000" in cases and "probeE_ctx10500" in cases:
        p10 = float(cases["probeE_ctx10000"]["pf_tok_s"])
        p105 = float(cases["probeE_ctx10500"]["pf_tok_s"])
        if p10 > 0 and (p10 - p105) / p10 > 0.15:
            anomalies.append(
                f"PREFILL_CHUNK_CLIFF: ctx=10000 prefill={p10:.1f} tok/s vs ctx=10500={p105:.1f} tok/s "
                f"(-{100.0 * (p10 - p105) / p10:.1f}% drop across 10240 chunk boundary!)"
            )

    # 11. Probe C knob regression check (F8_MMA)
    if "probeC_f8mma1_dfopt1_narr_D" in cases and "probeC_f8mma0_dfopt1_narr_B" in cases:
        t_on = float(cases["probeC_f8mma1_dfopt1_narr_D"]["dec_tok_s"])
        t_off = float(cases["probeC_f8mma0_dfopt1_narr_B"]["dec_tok_s"])
        if t_on < t_off * 0.985:
            anomalies.append(f"F8_MMA_REGRESSION: DSV4_F8_MMA=1 ({t_on:.2f} tok/s) slower than =0 ({t_off:.2f} tok/s)")

    # 12. Probe F DPROF lines
    dprof_lines = [l.strip() for l in f_log.splitlines() if any(k in l for k in ("DPROF", "R=", "ms/step", "engram", "attention", "moe", "lane", "route"))]

    summary = {
        "model": model_name,
        "load_s": main_data.get("load_s"),
        "max_ctx": main_data.get("max_ctx"),
        "startup": startup,
        "r_table": r_table,
        "r_fit": r_fit,
        "cases": {k: {kk: vv for kk, vv in v.items() if kk != "xray"} for k, v in cases.items()},
        "dprof_lines": dprof_lines[:40],
        "anomalies": anomalies,
    }
    (out_dir / "xray_summary.json").write_text(json.dumps(summary, indent=2))

    # Build Markdown report
    md = [f"# Deep Synthetic X-Ray Report: `{model_name}` (DeepSeek-V4.1-Flash)\n"]
    md.append("## 1. Startup Hardware, Memory & Topology Summary")
    md.append(f"- **load_s**: `{main_data.get('load_s')} s`, **max_ctx**: `{main_data.get('max_ctx')}`, **VRAM free/card (GB)**: `{startup['vram_free_gb']}`")
    for l in startup["lines"]:
        md.append(f"- `{l}`")

    if r_table:
        md.append("\n## 2. Probe B: Per-`R` Verify-Pass Cost Curve & OLS Regression")
        if r_fit:
            md.append(
                f"- **Wall OLS (`T(R) = a + b*R`)**: `a = {r_fit['wall_a_ms']:.3f} ms`, `b = {r_fit['wall_b_ms']:.3f} ms/row`, `R^2 = {r_fit['wall_r2']:.4f}`"
            )
            md.append(
                f"- **CPU Lane OLS**: `a = {r_fit['lane_a_ms']:.3f} ms`, `b = {r_fit['lane_b_ms']:.3f} ms/row`, `R^2 = {r_fit['lane_r2']:.4f}`"
            )
            md.append(
                f"- **GPU Route-Wait OLS**: `a = {r_fit['route_a_ms']:.3f} ms`, `b = {r_fit['route_b_ms']:.3f} ms/row`, `R^2 = {r_fit['route_r2']:.4f}`\n"
            )
        md.append("| R | calls | wall_ms | draft_ms | route_ms | lane_ms | head_ms | eg_ms | cold/pass | hot/pass | lane_GB/s |")
        md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in r_table:
            md.append(
                f"| {r['R']} | {r['calls']} | {r['wall_ms']:.2f} | {r['draft_ms']:.2f} | {r['route_ms']:.2f} | "
                f"{r['lane_ms']:.2f} | {r['head_ms']:.2f} | {r['engram_ms']:.2f} | {r['cold']:.1f} | {r['hot']:.1f} | {r['lane_gb_s']:.1f} |"
            )

    c_keys = [k for k in cases if k.startswith("probeC_")]
    if c_keys:
        md.append("\n## 3. Probe C: Live Zero-Reload Knob A/B Sweep (`dsv4_reload_knobs`)")
        md.append("| Case | toks | passes | tok/pass | dec tok/s | MXFP4_MMA | F8_MMA | DF_OPT (a, b) | Eg hit% |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---|---:|")
        for cn in c_keys:
            cd = cases[cn]
            xd = cd.get("xray", {})
            dfo = xd.get("dspark_opt", {})
            eg = xd.get("engram", {})
            tpp = cd["tokens"] / max(1, cd["passes"])
            md.append(
                f"| `{cn}` | {cd['tokens']} | {cd['passes']} | {tpp:.2f} | **{cd['dec_tok_s']:.2f}** | "
                f"{xd.get('mxfp4_mma_calls', 0)} | {xd.get('f8_mma_calls', 0)} | "
                f"`{dfo.get('enabled')}` ({dfo.get('a_ms', 0):.1f}, {dfo.get('b_ms', 0):.2f}) | {100.0 * eg.get('cache_hit_rate', 0):.1f}% |"
            )

    d_keys = [k for k in cases if k.startswith("probeD_")]
    if d_keys:
        md.append("\n## 4. Probe D: Per-Domain Decode, CPU Lane & Engram Breakdown")
        md.append("| Domain | toks | passes | tok/pass | dec tok/s | route ms | lane ms | ph_ovh% | lane GB/s | hit% | eg ms | eg cache% | nvme reads |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cn in d_keys:
            cd = cases[cn]
            xd = cd.get("xray", {})
            layers = xd.get("layers", [])
            eg = xd.get("engram", {})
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
                f"{tot_eg:.2f} | {100.0 * eg.get('cache_hit_rate', 0):.1f}% | {eg.get('nvme_reads', 0)} |"
            )

        # Print per-layer hotspot table from probeD_narrative_T0p0
        ref_cn = "probeD_narrative_T0p0" if "probeD_narrative_T0p0" in cases else d_keys[0]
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
        md.append("\n## 5. Probe E: Context-Depth Prefill, Chunk-Boundary Cliff & Decode-at-Depth")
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

    if dprof_lines:
        md.append("\n## 6. Probe F: GPU Event Micro-Phases (`DSV4_DPROF=1`)")
        for l in dprof_lines[:30]:
            md.append(f"- `{l}`")

    # Probe G step-by-step flight recorder
    g_keys = [k for k in cases if k.startswith("probeG_")]
    if g_keys:
        md.append("\n## 7. Probe G: Natural Unpadded Flight Recorder Trajectory (Cold-Start vs Warmup vs Steady)")
        md.append("| Case | Phase | Passes | Mean R | Mean acc | Wall ms | Draft ms | Route ms | Lane ms | Eg ms | Hit% | Tok/s |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cn in g_keys:
            tf = Path(cases[cn].get("trace_file", ""))
            if not tf.is_file():
                continue
            steps = [json.loads(ln) for ln in tf.read_text().splitlines() if ln.strip()]
            for pname, sl in [("Passes 1-3", steps[:3]), ("Passes 4-10", steps[3:10]), ("Passes 11+", steps[10:])]:
                if not sl:
                    continue
                k = len(sl)
                tw = sum(s["wall_ms"] for s in sl)
                ta = sum(s["acc"] + 1 for s in sl)
                tc = sum(s["ncold"] for s in sl)
                th = sum(s["nhot"] for s in sl)
                md.append(
                    f"| `{cn}` | {pname} | {k} | {sum(s['R'] for s in sl)/k:.2f} | {sum(s['acc'] for s in sl)/k:.2f} | "
                    f"{tw/k:.2f} | {sum(s['draft_ms'] for s in sl)/k:.2f} | {sum(s['route_ms'] for s in sl)/k:.2f} | "
                    f"{sum(s['lane_ms'] for s in sl)/k:.2f} | {sum(s['eg_ms'] for s in sl)/k:.2f} | "
                    f"{100.0 * th / max(1, th + tc):.1f}% | {ta * 1000.0 / max(1e-6, tw):.2f} |"
                )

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
    probes = set(p.strip().upper() for p in args.probes.split(",") if p.strip())

    def launch(worker_mode: str, extra_env: Dict[str, str], log_file: Path):
        env = os.environ.copy()
        env.update(extra_env)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--model",
            str(args.model),
            "--lib",
            str(args.lib),
            "--ctx",
            str(args.ctx),
            "--out",
            str(out_dir),
            "--probes",
            args.probes,
            "--internal-worker",
            worker_mode,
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

    if probes & {"A", "B", "C", "D", "E", "G"}:
        launch(
            "main",
            {
                "DSV4_NC": os.environ.get("DSV4_NC", "4"),
                "DSV4_XRAY": "1",
                "DSV4_LANEPROF": "1",
            },
            out_dir / "main.log",
        )

    if "F" in probes:
        launch(
            "f",
            {
                "DSV4_NC": os.environ.get("DSV4_NC", "4"),
                "DSV4_DPROF": "1",
                "DSV4_LANEPROF": "1",
            },
            out_dir / "f_dprof.log",
        )

    summary = parse_and_report(out_dir, Path(args.model).name)
    print(f"[xray] DONE -> {out_dir / 'xray_report.md'} ({len(summary['anomalies'])} anomalies)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash Deep Synthetic X-Ray Diagnostic Suite")
    ap.add_argument("--model", required=True, help="Path to DeepSeek-V4.1-Flash checkpoint directory")
    ap.add_argument("--lib", default=str(DEFAULT_LIB), help="Path to libqdsv4.so")
    ap.add_argument("--cache-dir", default=str(REPO_ROOT / ".cache_dsv4"), help="Engine derived cache directory")
    ap.add_argument("--profile", default=str(DEFAULT_PROFILE), help="Expert profile file")
    ap.add_argument("--ctx", type=int, default=131072, help="Context length (default 131072)")
    ap.add_argument("--out", required=True, help="Output directory for logs, JSON, and Markdown report")
    ap.add_argument("--probes", default="A,B,C,D,E,G", help="Comma-separated probe subset (A,B,C,D,E,F,G)")
    ap.add_argument("--internal-worker", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.internal_worker == "main":
        run_worker_main(args)
    elif args.internal_worker == "f":
        run_worker_f(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
