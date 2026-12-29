#!/usr/bin/env python3
"""Multi-domain expert router profile calibrator for DeepSeek-V4.1-Flash checkpoints.

Feeds a balanced ~24K-token multi-domain corpus (natural prose, Python/C++/SQL/Bash code,
mathematics & physics, structured JSON/OpenAPI/tool-calling schemas, systems/networking docs,
plus live multi-topic autoregressive generation) through libqdsv4.so with DSV4_SAVE_PROFILE
to record authentic [40 x 384] router selection counts in standard `dsv4-profile 1` format.

The calibration texts are completely independent of benchmark suites (club-3090, dsv4_xray_diag)
so the resulting profile captures genuine general-purpose checkpoint routing affinities and
heavy-tailed cross-layer traffic shares without benchmark overfitting.
"""

import argparse
import ctypes
import glob
import json
import os
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer


CORPUS_SEGMENTS = {
    "prose_history_science": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Summarize the historical evolution of maritime navigation, celestial chronometers, "
        "oceanic cartography, and modern satellite geodesy, focusing on how each technological "
        "leap reduced longitudinal uncertainty across transoceanic trade routes."
        "<｜Assistant｜><｜think｜>"
        "Maritime navigation evolved across several distinct eras. Early coastal pilots relied on "
        "dead reckoning, lead-line soundings, magnetic compass bearings, and portolan charts that "
        "mapped compass rhumb lines between Mediterranean ports. Determining latitude at sea became "
        "practical with the cross-staff, astrolabe, backstaff, and later the reflecting octant and "
        "sextant, which measured the meridian altitude of the Sun or Polaris above the horizon. "
        "Longitude remained far more elusive because the Earth rotates fifteen degrees per hour, "
        "meaning an error of four seconds in time translates to one nautical mile at the equator. "
        "In the eighteenth century, John Harrison constructed a sequence of marine chronometers "
        "incorporating bimetallic temperature compensation, caged roller bearings, and remontoire "
        "escapements to maintain steady rates despite pitch, roll, humidity, and tropical heat. "
        "In parallel, Tobias Mayer and Nevil Maskelyne developed the lunar-distance method published "
        "in the Nautical Almanac, allowing navigators to clear angular separations between the Moon "
        "and bright ecliptic stars for atmospheric refraction and horizontal parallax. Nineteenth-century "
        "hydrographic offices combined chronometer runs with triangulation networks to survey archipelagos, "
        "continental shelves, and submarine telegraph cables. Twentieth-century radio direction finding, "
        "hyperbolic Loran chains, and the Transit Doppler satellite system paved the way for multi-constellation "
        "GNSS receivers utilizing atomic clocks, relativistic frequency corrections, dual-frequency ionospheric "
        "delay cancellation, and carrier-phase integer ambiguity resolution for centimeter-level geodesy. "
        "Similarly, paleoclimatology reconstructs Holocene and Pleistocene atmospheric variability from "
        "Antarctic ice cores, benthic foraminifera oxygen-18 isotope ratios, speleothem uranium-thorium "
        "dating, and dendrochronology. In ecology, trophic cascades illustrate how apex predators shape "
        "herbivore foraging behavior, riparian vegetation structure, sediment retention, and watershed "
        "hydrology across temperate forests, kelp beds, and alpine valleys. Urban architecture and civil "
        "engineering also progressed from masonry barrel vaults and flying buttresses to riveted wrought-iron "
        "trusses, prestressed concrete box girders, suspension cables, and tuned mass dampers designed "
        "to dissipate seismic and aeroelastic vortex-shedding energy in supertall towers."
        "</think>Maritime navigation transformed global trade by solving the paired geometric problems of "
        "latitude and longitude through precision timekeeping, celestial mechanics, and satellite geodesy."
        "<｜end▁of▁sentence｜>"
    ),
    "math_physics_algorithms": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Derive the key theorems connecting singular value decomposition, convex optimization duality, "
        "Maxwell's equations in differential form, and amortized complexity of self-adjusting data structures."
        "<｜Assistant｜><｜think｜>"
        "Let A be a real m-by-n matrix of rank r. Because A^T A is symmetric positive semidefinite, "
        "the spectral theorem yields an orthonormal eigenbasis v_1, ..., v_n with eigenvalues lambda_i >= 0. "
        "Defining singular values sigma_i = sqrt(lambda_i) sorted in non-increasing order and left singular "
        "vectors u_i = (1 / sigma_i) A v_i for i <= r, extending {u_i} to an orthonormal basis of R^m yields "
        "A = U Sigma V^T. By the Eckart-Young-Mirsky theorem, the truncated rank-k approximation "
        "A_k = sum_{i=1}^k sigma_i u_i v_i^T minimizes ||A - B||_2 and ||A - B||_F over all rank-k matrices B, "
        "with spectral error sigma_{k+1} and Frobenius error sqrt(sum_{i>k} sigma_i^2). "
        "In convex optimization, consider minimizing f_0(x) subject to f_i(x) <= 0 and h_j(x) = 0. "
        "The Lagrangian L(x, lambda, nu) = f_0(x) + sum lambda_i f_i(x) + sum nu_j h_j(x) induces the "
        "concave dual function g(lambda, nu) = inf_x L(x, lambda, nu). Weak duality g(lambda, nu) <= p* "
        "always holds for lambda >= 0; under Slater's condition for convex problems, strong duality d* = p* "
        "and the Karush-Kuhn-Tucker conditions (primal feasibility, dual feasibility, complementary slackness "
        "lambda_i f_i(x*) = 0, and stationarity nabla L = 0) are both necessary and sufficient for global optimality. "
        "For stochastic gradient methods on L-smooth mu-strongly convex objectives, Nesterov acceleration achieves "
        "convergence rate O((1 - sqrt(mu / L))^k) compared to O((1 - mu / L)^k) for steepest descent, while "
        "conjugate gradients solve symmetric positive definite linear systems in at most n exact-arithmetic steps "
        "with error bounded by 2 ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k in the A-norm. "
        "In electromagnetism, Gauss's law div(E) = rho / eps_0, div(B) = 0, Faraday's law curl(E) = -dB/dt, "
        "and the Ampere-Maxwell law curl(B) = mu_0 J + mu_0 eps_0 dE/dt combine in vacuum to give the wave "
        "equation (nabla^2 - (1/c^2) d^2/dt^2) E = 0 with c = 1 / sqrt(mu_0 eps_0). "
        "In probability theory, Hoeffding's inequality bounds P(S_n - E[S_n] >= t) <= exp(-2 t^2 / sum (b_i - a_i)^2) "
        "for independent bounded random variables, whereas Bernstein's inequality incorporates variance sigma^2 "
        "for sharper concentration when second moments are small relative to the range. "
        "In algorithm analysis, the potential method assigns a non-negative potential Phi(D_i) to data structure "
        "states so amortized cost c_hat_i = c_i + Phi(D_i) - Phi(D_{i-1}) telescopes across any sequence of "
        "operations. For Fibonacci heaps, Phi = t(H) + 2 m(H) gives O(1) amortized insert, merge, and decrease-key "
        "and O(log n) extract-min; for splay trees, Phi = sum log(s(x)) proves the access lemma and O(log n) "
        "amortized search, insertion, and deletion with static optimality and working-set bounds."
        "</think>These foundational results unify spectral approximation, optimization duality, field equations, "
        "and amortized potential analysis across applied mathematics and theoretical computer science."
        "<｜end▁of▁sentence｜>"
    ),
    "json_sql_tools_schemas": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Design a relational schema, SQL analytical queries, OpenAPI JSON tool definitions, and "
        "multi-step structured tool invocations for a distributed telemetry and inventory pipeline."
        "<｜Assistant｜><｜think｜>"
        "We should provide normalized PostgreSQL DDL tables, window-function SQL aggregations, "
        "JSON Schema tool specs, and sample tool call/response payloads covering pagination, retries, "
        "and idempotency keys."
        "</think>"
        "```sql\n"
        "CREATE TABLE warehouses (\n"
        "  warehouse_id UUID PRIMARY KEY,\n"
        "  region_code TEXT NOT NULL,\n"
        "  capacity_units INTEGER NOT NULL CHECK (capacity_units > 0),\n"
        "  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()\n"
        ");\n"
        "CREATE TABLE inventory_ledger (\n"
        "  ledger_id BIGSERIAL PRIMARY KEY,\n"
        "  warehouse_id UUID NOT NULL REFERENCES warehouses(warehouse_id),\n"
        "  sku TEXT NOT NULL,\n"
        "  delta_qty INTEGER NOT NULL,\n"
        "  idempotency_key TEXT NOT NULL UNIQUE,\n"
        "  recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()\n"
        ");\n"
        "WITH running_stock AS (\n"
        "  SELECT warehouse_id, sku, recorded_at,\n"
        "         SUM(delta_qty) OVER (PARTITION BY warehouse_id, sku ORDER BY recorded_at, ledger_id) AS qty_on_hand,\n"
        "         ROW_NUMBER() OVER (PARTITION BY warehouse_id, sku ORDER BY recorded_at DESC, ledger_id DESC) AS rn\n"
        "  FROM inventory_ledger\n"
        ")\n"
        "SELECT w.region_code, r.sku, SUM(r.qty_on_hand) AS total_units,\n"
        "       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY r.qty_on_hand) AS p95_warehouse_units\n"
        "FROM running_stock r\n"
        "JOIN warehouses w ON w.warehouse_id = r.warehouse_id\n"
        "WHERE r.rn = 1\n"
        "GROUP BY w.region_code, r.sku\n"
        "HAVING SUM(r.qty_on_hand) < 500\n"
        "ORDER BY total_units ASC;\n"
        "```\n"
        "```json\n"
        "{\n"
        "  \"tools\": [\n"
        "    {\n"
        "      \"type\": \"function\",\n"
        "      \"function\": {\n"
        "        \"name\": \"query_inventory_metrics\",\n"
        "        \"description\": \"Fetch regional SKU inventory levels, replenishment alerts, and lead-time percentiles.\",\n"
        "        \"parameters\": {\n"
        "          \"type\": \"object\",\n"
        "          \"properties\": {\n"
        "            \"region_codes\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}},\n"
        "            \"sku_prefix\": {\"type\": \"string\"},\n"
        "            \"low_stock_threshold\": {\"type\": \"integer\", \"minimum\": 0, \"default\": 500},\n"
        "            \"include_in_transit\": {\"type\": \"boolean\", \"default\": true},\n"
        "            \"cursor\": {\"type\": [\"string\", \"null\"]}\n"
        "          },\n"
        "          \"required\": [\"region_codes\"]\n"
        "        }\n"
        "      }\n"
        "    },\n"
        "    {\n"
        "      \"type\": \"function\",\n"
        "      \"function\": {\n"
        "        \"name\": \"create_transfer_order\",\n"
        "        \"description\": \"Schedule an idempotent stock transfer between warehouses.\",\n"
        "        \"parameters\": {\n"
        "          \"type\": \"object\",\n"
        "          \"properties\": {\n"
        "            \"source_warehouse_id\": {\"type\": \"string\", \"format\": \"uuid\"},\n"
        "            \"target_warehouse_id\": {\"type\": \"string\", \"format\": \"uuid\"},\n"
        "            \"items\": {\n"
        "              \"type\": \"array\",\n"
        "              \"items\": {\n"
        "                \"type\": \"object\",\n"
        "                \"properties\": {\n"
        "                  \"sku\": {\"type\": \"string\"},\n"
        "                  \"quantity\": {\"type\": \"integer\", \"minimum\": 1}\n"
        "                },\n"
        "                \"required\": [\"sku\", \"quantity\"]\n"
        "              }\n"
        "            },\n"
        "            \"priority\": {\"type\": \"string\", \"enum\": [\"standard\", \"expedited\", \"critical\"]},\n"
        "            \"idempotency_key\": {\"type\": \"string\"}\n"
        "          },\n"
        "          \"required\": [\"source_warehouse_id\", \"target_warehouse_id\", \"items\", \"idempotency_key\"]\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "  ],\n"
        "  \"sample_response\": {\n"
        "    \"status\": \"ok\",\n"
        "    \"region_summary\": [\n"
        "      {\"region\": \"us-west\", \"sku\": \"CTRL-4401\", \"on_hand\": 182, \"in_transit\": 120, \"eta_hours\": 18.5},\n"
        "      {\"region\": \"eu-central\", \"sku\": \"SENS-8820\", \"on_hand\": 94, \"in_transit\": 250, \"eta_hours\": 11.2},\n"
        "      {\"region\": \"ap-northeast\", \"sku\": \"PWR-1095\", \"on_hand\": 310, \"in_transit\": 0, \"eta_hours\": null}\n"
        "    ],\n"
        "    \"next_cursor\": \"eyJwYWdlIjoyLCJ0cyI6MTc5ODUwMTIwMH0=\"\n"
        "  }\n"
        "}\n"
        "```"
        "<｜end▁of▁sentence｜>"
    ),
    "systems_linux_networking": (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Explain Linux virtual memory management, NVMe io_uring submission/completion rings, "
        "NUMA memory policies, TCP congestion control, and lock-free atomic memory ordering in C++20."
        "<｜Assistant｜><｜think｜>"
        "Let's walk carefully through kernel memory management, storage I/O rings, networking, and "
        "hardware memory models with concrete syscall names and concurrency semantics."
        "</think>"
        "On x86-64 Linux, virtual addresses translate through 4-level (or 5-level LA57) radix page tables "
        "(PGD, P4D, PUD, PMD, PTE) cached in per-core TLBs. Standard 4 KiB pages minimize internal fragmentation "
        "for small allocations, whereas 2 MiB transparent huge pages (madvise MADV_HUGEPAGE) and 1 GiB hugetlbfs "
        "mappings slash page-table walk latency across multi-hundred-gigabyte working sets. When physical memory "
        "tightens, kswapd scans active and inactive LRU lists (or MGLRU generations), reclaiming clean page-cache "
        "folios first before paging anonymous memory to swap. Pinning DMA buffers via cudaHostRegister or mlock "
        "locks pages in RAM so PCIe root complexes and GPU page tables can perform zero-copy scatter-gather transfers. "
        "Linux io_uring eliminates per-I/O syscall transitions by sharing two lockless ring buffers between user "
        "space and the kernel: the submission queue (SQ) and completion queue (CQ). With O_DIRECT, registered fixed "
        "buffers, and batched io_uring_enter calls, multiple worker threads sustain hundreds of thousands of random "
        "4 KiB NVMe reads per second at sub-100 microsecond tail latency while bypassing OS page-cache pollution. "
        "On multi-socket NUMA systems, interleaving read-mostly tables across nodes via MPOL_INTERLEAVE equalizes "
        "aggregate memory-channel bandwidth, whereas local allocation (MPOL_LOCAL) minimizes latency for thread-private "
        "scratchpads. In networking, TCP CUBIC grows congestion windows as a cubic function of time since the last "
        "packet loss, whereas BBR estimates bottleneck bandwidth and minimum round-trip propagation delay to pace "
        "transmissions near the Kleinrock optimal operating point without filling router buffers. Finally, C++20 "
        "atomic acquire-release pairs synchronize non-atomic writes across cores without full sequentially consistent "
        "MFENCE stalls, using relaxed loads inside spin loops with _mm_pause() to avoid pipeline flushes and "
        "inter-core cache-line ping-pong."
        "<｜end▁of▁sentence｜>"
    ),
}

LIVE_DECODE_PROMPTS = [
    (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Write a concise C++20 thread-safe bounded ring buffer template using atomics and explain memory ordering."
        "<｜Assistant｜><｜think｜>"
    ),
    (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Explain how B-trees differ from LSM-trees in write amplification, read amplification, and range scans."
        "<｜Assistant｜><｜think｜>"
    ),
    (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "A train leaves station A at 90 km/h and another leaves station B 420 km away thirty minutes later at 110 km/h "
        "heading toward A. At what time after the first train departs do they meet, and how far from A?"
        "<｜Assistant｜><｜think｜>"
    ),
    (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Write a short story paragraph describing a lighthouse keeper repairing a Fresnel lens during an autumn storm."
        "<｜Assistant｜><｜think｜>"
    ),
]


def load_stdlib_code_corpus(max_chars: int = 36000) -> str:
    """Gather diverse real Python stdlib modules (completely independent of benchmarks)."""
    candidates = [
        "/usr/lib/python3.12/heapq.py",
        "/usr/lib/python3.12/bisect.py",
        "/usr/lib/python3.12/functools.py",
        "/usr/lib/python3.12/dataclasses.py",
        "/usr/lib/python3.12/contextlib.py",
        "/usr/lib/python3.12/asyncio/locks.py",
        "/usr/lib/python3.12/collections/__init__.py",
    ]
    parts = [
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Review these standard-library Python implementations for algorithmic efficiency, edge cases, and concurrency safety:\n"
    ]
    total = 0
    for path in candidates:
        if not os.path.isfile(path):
            continue
        txt = Path(path).read_text(errors="ignore")
        take = txt[: min(len(txt), 5500)]
        parts.append(f"\n### File: {os.path.basename(path)}\n```python\n{take}\n```\n")
        total += len(take)
        if total >= max_chars:
            break
    parts.append(
        "<｜Assistant｜><｜think｜>The modules cleanly use C-accelerated fast paths, weak references, "
        "invariant-preserving siftup/siftdown heap routines, and re-entrant lock guards.</think>"
        "All reviewed modules maintain tight asymptotic bounds and clean exception safety.<｜end▁of▁sentence｜>"
    )
    return "".join(parts)


def load_cpp_code_corpus(max_chars: int = 24000) -> str:
    """Gather diverse C/C++ system headers and general utility headers (completely independent of benchmarks)."""
    candidates = [
        "/usr/include/c++/13/bits/stl_algo.h",
        "/usr/include/c++/13/bits/stl_heap.h",
        "/usr/include/c++/13/bits/atomic_base.h",
        "/usr/include/pthread.h",
        "/usr/include/stdio.h",
        "/usr/include/stdlib.h",
        "/usr/include/unistd.h",
        "/usr/include/sys/mman.h",
        "/usr/include/linux/io_uring.h",
    ]
    parts = [
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Analyze the template abstractions and POSIX interfaces in these C/C++ standard headers:\n"
    ]
    total = 0
    for path in candidates:
        if not os.path.isfile(path):
            continue
        txt = Path(path).read_text(errors="ignore")
        take = txt[: min(len(txt), 6000)]
        parts.append(f"\n### Header: {os.path.basename(path)}\n```cpp\n{take}\n```\n")
        total += len(take)
        if total >= max_chars:
            break
    parts.append(
        "<｜Assistant｜><｜think｜>These standard headers separate iterator traits, lock-free memory fences, "
        "and POSIX thread attribute descriptors cleanly.</think>Verified.<｜end▁of▁sentence｜>"
    )
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Checkpoint dir")
    ap.add_argument("--lib", required=True, help="Path to libqdsv4.so")
    ap.add_argument("--cache-dir", required=True, help="Cache dir")
    ap.add_argument("--out", required=True, help="Output dsv4-profile 1 file")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--decode-per-prompt", type=int, default=160)
    args = ap.parse_args()

    out_path = os.path.abspath(args.out)
    os.environ["DSV4_SAVE_PROFILE"] = out_path
    os.environ["DSV4_NOCONE"] = "1"  # Ensure ALL 40 layers L0..L39 observe 100% of tokens equally!

    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    eos_id = tok.token_to_id("<｜end▁of▁sentence｜>")
    if eos_id is None:
        eos_id = 1

    L = ctypes.CDLL(args.lib)
    L.dsv4_create.argtypes = [ctypes.c_char_p]
    L.dsv4_create.restype = ctypes.c_void_p
    L.dsv4_destroy.argtypes = [ctypes.c_void_p]
    L.dsv4_reset.argtypes = [ctypes.c_void_p]
    L.dsv4_set_nocache.argtypes = [ctypes.c_void_p]
    L.dsv4_set_sampling.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_ulonglong]
    L.dsv4_start.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    L.dsv4_start.restype = ctypes.c_int
    L.dsv4_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    L.dsv4_step.restype = ctypes.c_int
    L.dsv4_eos.argtypes = []
    L.dsv4_eos.restype = ctypes.c_int
    eos_id = int(L.dsv4_eos())

    eargs = f"--ckpt {args.model} --ctx {args.ctx} --dspark 1 --archive-gib 0 --cache-dir {args.cache_dir}"
    t0 = time.monotonic()
    h = L.dsv4_create(eargs.encode("utf-8"))
    if not h:
        raise RuntimeError("dsv4_create failed")
    print(f"[calibrate] engine loaded in {time.monotonic() - t0:.1f}s", flush=True)

    # Assemble balanced ~22K-28K token multi-domain prefill chunks (each capped cleanly below ctx)
    segments = list(CORPUS_SEGMENTS.items()) + [
        ("python_stdlib_code", load_stdlib_code_corpus()),
        ("cpp_system_headers", load_cpp_code_corpus()),
    ]
    tot_pf_toks = 0
    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, 42)
    for name, text in segments:
        ids = tok.encode(text, add_special_tokens=False).ids
        if name in ("prose_history_science", "math_physics_algorithms", "json_sql_tools_schemas", "systems_linux_networking"):
            ids = ids * 3
        ids = ids[: min(len(ids), args.ctx - 256)]
        L.dsv4_reset(h)
        L.dsv4_set_nocache(h)
        arr = (ctypes.c_int * len(ids))(*ids)
        reuse = ctypes.c_int(0)
        tp = time.monotonic()
        first = int(L.dsv4_start(h, arr, len(ids), ctypes.byref(reuse)))
        if first < 0:
            raise RuntimeError(f"prefill failed on {name}: rc={first}")
        dt = time.monotonic() - tp
        tot_pf_toks += len(ids)
        print(f"[calibrate] prefill {name:26s}: {len(ids):5d} toks in {dt:5.2f}s ({len(ids)/max(dt,1e-6):7.1f} tok/s)", flush=True)

    # Run live autoregressive generation across 4 diverse prompts (both greedy and T=0.6)
    tot_dec_toks = 0
    out_buf = (ctypes.c_int * 16)()
    for idx, prompt in enumerate(LIVE_DECODE_PROMPTS):
        temp = 0.0 if idx % 2 == 0 else 0.6
        L.dsv4_set_sampling(h, ctypes.c_float(temp), 0.95, 20, 0.0, 100 + idx)
        ids = tok.encode(prompt, add_special_tokens=False).ids
        L.dsv4_reset(h)
        L.dsv4_set_nocache(h)
        arr = (ctypes.c_int * len(ids))(*ids)
        reuse = ctypes.c_int(0)
        first = int(L.dsv4_start(h, arr, len(ids), ctypes.byref(reuse)))
        if first < 0:
            raise RuntimeError(f"decode prefill failed: rc={first}")
        gen = 1
        done = (first == eos_id)
        td = time.monotonic()
        while gen < args.decode_per_prompt and not done:
            cap = min(16, args.decode_per_prompt - gen)
            n = int(L.dsv4_step(h, out_buf, cap))
            if n <= 0:
                break
            for j in range(n):
                gen += 1
                if out_buf[j] == eos_id:
                    done = True
                    break
        dt = time.monotonic() - td
        tot_dec_toks += gen
        print(f"[calibrate] decode prompt_{idx} (T={temp}): {gen:4d} toks in {dt:5.2f}s ({max(0,gen-1)/max(dt,1e-6):6.1f} tok/s)", flush=True)

    L.dsv4_destroy(h)
    if not os.path.isfile(out_path):
        raise RuntimeError(f"profile not written to {out_path}")

    # Analyze & report profile summary statistics + verify uniform layer observation
    lines = Path(out_path).read_text().strip().splitlines()
    assert lines[0] == "dsv4-profile 1" and len(lines) == 41, f"unexpected profile shape: {len(lines)} lines"
    mat = [[float(x) for x in ln.split()] for ln in lines[1:]]
    layer_sums = [sum(row) for row in mat]
    ratio = min(layer_sums) / max(1.0, max(layer_sums))
    assert ratio > 0.99, f"unequal layer counts (causal cone still on?): min={min(layer_sums):.0f} max={max(layer_sums):.0f}"
    # Global top-3860 slot allocation coverage (exact P(e|l) cross-layer optimum for 4x 24GB!)
    pairs = sorted(((mat[l][e] / max(1.0, layer_sums[l]), l, e) for l in range(40) for e in range(384)), reverse=True)
    lcnt = [0] * 40
    lcov = [0.0] * 40
    for p, l, e in pairs[:3860]:
        lcnt[l] += 1
        lcov[l] += p
    print(
        f"[calibrate] DONE -> {out_path} ({tot_pf_toks} prefill + {tot_dec_toks} decode toks; "
        f"hits/layer min={min(layer_sums):.0f} max={max(layer_sums):.0f}; "
        f"global-3860 slots/layer: min={min(lcnt)} max={max(lcnt)}; "
        f"expected VRAM hit%: min={min(lcov)*100:.1f}% mean={sum(lcov)/40*100:.1f}% max={max(lcov)*100:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
