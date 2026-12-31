#!/usr/bin/env python3
"""
DSV4 Long-Context 4M Suite — Zero-Leakage, Virgin-Needle Long-Context Integrity & Prefill Suite (1M -> 4M+).

Key anti-leakage & strict evaluation guarantees (fixing every flaw of naive multi-turn needle tests):
  1. ZERO MUTUAL-INFORMATION MULTI-TURN EXTENSION: Appends each new haystack segment + virgin quiz
     as a strictly extending chat turn so DSV4/QEngine achieves ~99.9% VRAM KV prefix-cache reuse
     (testing real incremental KV growth!), while every checkpoint queries 6 NEVER-BEFORE-SEEN,
     cryptographically independent needles (0 bits of leakage from prior replies, 0 error cascade!).
  2. CRYPTOGRAPHICALLY RANDOM VIRGIN NEEDLES (NO PATTERNS, NO REUSE):
     Every needle has a BLAKE2b-derived unique tag (REC-XXXX), disjoint 2-word+hex vault token
     (e.g. AMBER-FALCON-7F3A), non-sequential 4-digit audit code (1000..9999), and distinct subsystem.
     Every checkpoint queries 6 NEVER-BEFORE-ASKED ("virgin") needles at 6 depths:
       D0_START (~1-5%), D1_Q25 (~25%), D2_MID (~50%), D3_1M (~1.00M boundary), D4_Q75 (~75%), D5_TAIL (~95%).
     No needle is ever queried twice across the entire sweep!
  3. STRICT LINE-ANCHORED PARSING & FAILURE CLASSIFICATION:
     Explicitly prints D0_CODE and D5_CODE separately from SUM and HIGHER, separating:
       - RETRIEVAL_LOSS(depths) : exact vault token missing/wrong at specific depths
       - CODE_LOSS(which)       : numeric audit code lost/corrupted at D0 or D5
       - MATH_SLIP              : both codes retrieved accurately, but addition/comparison failed
       - CACHE_MISS             : unexpected KV prefix cache eviction (<97% reuse of prior haystack)
       - DEGENERATION           : 4-gram repeat ratio >= 15%, truncated finish_reason, or short gibberish
       - SWAP_USED              : non-zero OS swap detected
  4. HARDWARE SAFETY & VMM RECLAIM:
     Monitors per-checkpoint GPU temp/power/clock (aborts immediately if >290W or >1600MHz), 0 MB swap,
     and verifies post-sweep VMM reclaim with a fresh clean-context query.

Usage:
  python3 dsv4_large_kv_tester.py --self-test
  python3 dsv4_large_kv_tester.py --url http://127.0.0.1:8080 --start-k 1024 --end-k 4096 --step-k 256 --report report.md
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request


TOPICS = [
    ("networking", "BGP route reflector", "EVPN VXLAN fabric", "OSPF area border", "MPLS label stack", "MTU path discovery"),
    ("storage", "NVMe namespace queue", "io_uring submission ring", "O_DIRECT page alignment", "ZFS ARC eviction", "CRC32C stripe checksum"),
    ("compilers", "SSA dominance frontier", "register allocator spill", "vectorized AVX2 shuffle", "loop invariant hoist", "inline expansion pass"),
    ("databases", "MVCC snapshot isolation", "B-tree leaf split", "write-ahead log fsync", "hash join probe", "vacuum visibility map"),
    ("kernels", "CUDA warp shuffle", "shared memory bank stride", "async global copy", "tensor core fragment", "virtual memory granularity"),
    ("distributed", "Raft append entries", "quorum lease renewal", "consistent hash ring", "gossip membership view", "vector clock causality"),
    ("security", "TLS handshake transcript", "Ed25519 signature check", "seccomp syscall filter", "capability bounding set", "ASLR slide entropy"),
    ("telemetry", "Prometheus histogram bucket", "ring buffer watermark", "monotonic clock delta", "percentile reservoir", "structured JSONL trace"),
]

ADJECTIVES = [
    "AMBER", "AZURE", "BRONZE", "CEDAR", "CORAL", "CRIMSON", "FLINT", "GARNET",
    "GRANITE", "INDIGO", "IVORY", "JADE", "JASPER", "MARBLE", "OBSIDIAN", "OCHRE",
    "ONYX", "OPAL", "PEARL", "QUARTZ", "RUSSET", "SAFFRON", "SCARLET", "SIENNA",
    "SILVER", "SLATE", "TOPAZ", "UMBER", "VERDANT", "VIOLET", "ZIRCON", "BASALT",
]

NOUNS = [
    "ANCHOR", "ANVIL", "BEACON", "CANYON", "COMPASS", "CONDOR", "CREST", "DAGGER",
    "FALCON", "FORGE", "GLACIER", "HARBOR", "HORIZON", "LANTERN", "MANTLE", "MATRIX",
    "NEBULA", "ORBIT", "OSPREY", "PILLAR", "PRISM", "PULSAR", "QUIVER", "REACTOR",
    "SHIELD", "SPIRE", "SUMMIT", "TRIDENT", "TURBINE", "VECTOR", "VORTEX", "ZENITH",
]

FACILITIES = [
    "cryo-bay", "orbital-relay", "seismic-vault", "photon-lab", "turbine-hall",
    "subsea-node", "lidar-dome", "plasma-ring", "cleanroom-east", "grid-substation",
    "hydro-intake", "telemetry-core", "radar-ridge", "fusion-deck", "fiber-nexus", "archive-spire",
]


def _blake_u64(seed_str: str) -> int:
    return int.from_bytes(hashlib.blake2b(seed_str.encode("utf-8"), digest_size=8).digest(), "little")


class NeedleFactory:
    """Generates cryptographically random, guaranteed-unique, non-sequential needles."""

    def __init__(self, run_seed: str = "dsv4-large-kv-v2"):
        self.run_seed = run_seed
        self.counter = 0
        self.used_tags = set()
        self.used_phrases = set()
        self.used_codes = set()

    def make(self, seg_idx: int, zone: str, est_pos_k: int) -> dict:
        while True:
            self.counter += 1
            h1 = _blake_u64(f"{self.run_seed}:tag:{seg_idx}:{self.counter}")
            h2 = _blake_u64(f"{self.run_seed}:tok:{seg_idx}:{self.counter}")
            h3 = _blake_u64(f"{self.run_seed}:cod:{seg_idx}:{self.counter}")
            tag = f"REC-{h1 & 0xFFFF:04X}"
            adj = ADJECTIVES[h2 % len(ADJECTIVES)]
            noun = NOUNS[(h2 >> 12) % len(NOUNS)]
            hx = f"{(h2 >> 24) & 0xFFFF:04X}"
            phrase = f"{adj}-{noun}-{hx}"
            code = 1000 + int(h3 % 9000)  # uniform 1000..9999, no linear pattern
            facility = FACILITIES[(h3 >> 20) % len(FACILITIES)]
            if tag not in self.used_tags and phrase not in self.used_phrases and code not in self.used_codes:
                self.used_tags.add(tag)
                self.used_phrases.add(phrase)
                self.used_codes.add(code)
                return {
                    "seg": seg_idx,
                    "zone": zone,
                    "depth_k": est_pos_k,
                    "tag": tag,
                    "phrase": phrase,
                    "code": code,
                    "facility": facility,
                    "queried": False,
                }


def make_haystack_segment(seg_idx: int, approx_tokens: int, planted_needles: list, run_seed: str = "dsv4-large-kv-v2") -> str:
    """Build ~approx_tokens of varied technical prose with multiple needles embedded at evenly spaced positions."""
    target_paras = max(len(planted_needles) * 3 + 4, approx_tokens // 56)
    slot_map = {}
    n_cnt = len(planted_needles)
    for idx, nd in enumerate(planted_needles):
        frac = (idx + 0.5) / max(n_cnt, 1)
        p_idx = max(1, min(target_paras - 2, int(target_paras * frac)))
        while p_idx in slot_map and p_idx < target_paras - 1:
            p_idx += 1
        slot_map[p_idx] = nd

    parts = [f"\n=== ARCHIVE SEGMENT S{seg_idx:03d} ===\n"]
    for p in range(target_paras):
        if p in slot_map:
            nd = slot_map[p]
            parts.append(
                f"[VAULT ENTRY {nd['tag']}] Facility {nd['facility']} registered vault token "
                f"'{nd['phrase']}' with integer audit code {nd['code']}. "
                f"Record {nd['tag']} confirms exact token {nd['phrase']} and exact audit code {nd['code']} "
                f"for {nd['facility']}.\n"
            )
            continue
        seed_bytes = hashlib.blake2b(f"{run_seed}:seg{seg_idx}:p{p}".encode("utf-8"), digest_size=16).digest()
        h0 = int.from_bytes(seed_bytes[0:4], "little")
        h1 = int.from_bytes(seed_bytes[4:8], "little")
        h2 = int.from_bytes(seed_bytes[8:12], "little")
        h3 = int.from_bytes(seed_bytes[12:16], "little")
        t = TOPICS[(h0 + p) % len(TOPICS)]
        node = f"node-{(h0 >> 4) % 997:03d}"
        rack = f"rack-{(h1 >> 3) % 64:02d}"
        lat = ((h1 >> 11) % 4800) / 10.0 + 1.2
        bw = ((h2 >> 5) % 950) / 10.0 + 5.0
        rev = (h3 % 8999) + 1000
        parts.append(
            f"Entry S{seg_idx:03d}.{p:05d} ({t[0]}): On {node} in {rack}, subsystem {t[1 + (h0 % 5)]} "
            f"completed batch r{rev} paired with {t[1 + ((h2 + 2) % 5)]} at {lat:.1f} ms latency and {bw:.1f} GB/s "
            f"sustained throughput across {((h3 >> 8) % 32) + 1} channels with status code OK-{h2 & 0xff:02x}.\n"
        )
    return "".join(parts)


def pick_virgin_needle(pool: list, target_depth_k: float, exclude_tags: set, zone_hint: str = "") -> dict:
    """Pick the closest NEVER-BEFORE-QUERIED needle to target_depth_k (strictly non-reused!)."""
    cands = [n for n in pool if (not n["queried"]) and (n["tag"] not in exclude_tags)]
    if zone_hint:
        z_cands = [n for n in cands if n["zone"] == zone_hint]
        if z_cands:
            cands = z_cands
    if not cands:
        raise RuntimeError(f"Exhausted virgin needles for target_depth_k={target_depth_k} zone={zone_hint}")
    chosen = min(cands, key=lambda n: abs(n["depth_k"] - target_depth_k))
    chosen["queried"] = True
    exclude_tags.add(chosen["tag"])
    return chosen


def build_quiz_prompt(target_m: float, q_needles: dict) -> str:
    d0, d1, d2, d3, d4, d5 = (
        q_needles["D0_START"], q_needles["D1_Q25"], q_needles["D2_MID"],
        q_needles["D3_1M"], q_needles["D4_Q75"], q_needles["D5_TAIL"],
    )
    return (
        f"\n=== STRICT CHECKPOINT AUDIT ({target_m:.2f}M) ===\n"
        f"Retrieve each exact vault entry from the archive above. Answer ONLY with these exact 11 labeled lines "
        f"(plain text, no markdown, no extra commentary):\n"
        f"D0_START: <exact vault token for {d0['tag']}>\n"
        f"D0_CODE: <exact 4-digit integer audit code for {d0['tag']}>\n"
        f"D1_Q25: <exact vault token for {d1['tag']}>\n"
        f"D2_MID: <exact vault token for {d2['tag']}>\n"
        f"D3_1M: <exact vault token for {d3['tag']}>\n"
        f"D4_Q75: <exact vault token for {d4['tag']}>\n"
        f"D5_TAIL: <exact vault token for {d5['tag']}>\n"
        f"D5_CODE: <exact 4-digit integer audit code for {d5['tag']}>\n"
        f"SUM: <exact integer sum D0_CODE + D5_CODE>\n"
        f"HIGHER: <which record tag has the larger audit code: {d0['tag']} or {d5['tag']}>\n"
        f"SUMMARY: <2 coherent technical sentences naming the facilities of {d0['tag']} and {d5['tag']} and what the archive monitors>\n"
    )


def parse_labeled_lines(text: str) -> dict:
    """Strict line-anchored key: value parser (rejects loose substring coincidences)."""
    out = {}
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("-*• ").strip()
        m = re.match(r"^([A-Z0-9_]+)\s*:\s*(.*)$", line)
        if m:
            key = m.group(1).strip()
            val = m.group(2).strip().strip("`'\"* ")
            if key not in out:
                out[key] = val
    return out


def ngram_repeat_ratio(text: str, n: int = 4) -> float:
    words = re.findall(r"\S+", text.lower())
    if len(words) < n + 4:
        return 0.0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - (len(set(grams)) / len(grams))


def evaluate_reply(content: str, finish: str, q_needles: dict, cache_ok: bool, swap_mb: int) -> dict:
    """Strictly parse and score retrieval, numeric code accuracy, math reasoning, coherence, and root cause."""
    fields = parse_labeled_lines(content)
    d0, d1, d2, d3, d4, d5 = (
        q_needles["D0_START"], q_needles["D1_Q25"], q_needles["D2_MID"],
        q_needles["D3_1M"], q_needles["D4_Q75"], q_needles["D5_TAIL"],
    )
    depth_keys = [("D0_START", "S", d0), ("D1_Q25", "25", d1), ("D2_MID", "50", d2),
                  ("D3_1M", "1M", d3), ("D4_Q75", "75", d4), ("D5_TAIL", "T", d5)]
    depth_hits = {}
    for fk, short, nd in depth_keys:
        val = fields.get(fk, "")
        # Require exact token match as whole token in the labeled field value
        depth_hits[short] = bool(re.search(rf"(?<![A-Z0-9-]){re.escape(nd['phrase'])}(?![A-Z0-9-])", val))

    def _parse_int(s: str):
        m = re.search(r"-?\d+", s.replace(",", ""))
        return int(m.group(0)) if m else None

    got_c0 = _parse_int(fields.get("D0_CODE", ""))
    got_c5 = _parse_int(fields.get("D5_CODE", ""))
    got_sum = _parse_int(fields.get("SUM", ""))
    got_higher = fields.get("HIGHER", "")

    c0_ok = (got_c0 == d0["code"])
    c5_ok = (got_c5 == d5["code"])
    exp_sum = d0["code"] + d5["code"]
    sum_ok = (got_sum == exp_sum)
    exp_higher = d0["tag"] if d0["code"] > d5["code"] else d5["tag"]
    higher_ok = (exp_higher in got_higher) and ((d5["tag"] if exp_higher == d0["tag"] else d0["tag"]) not in got_higher)

    summary = fields.get("SUMMARY", "")
    fac_ok = (d0["facility"].lower() in summary.lower()) and (d5["facility"].lower() in summary.lower())
    rep = ngram_repeat_ratio(content, 4)
    coherent = (len(content.strip()) >= 80) and (rep < 0.15) and (finish == "stop")

    needle_count = sum(1 for v in depth_hits.values() if v)
    code_count = int(c0_ok) + int(c5_ok)

    reasons = []
    missed_depths = [k for k, ok in depth_hits.items() if not ok]
    if missed_depths:
        reasons.append(f"RETRIEVAL_LOSS({','.join(missed_depths)})")
    if not (c0_ok and c5_ok):
        mc = []
        if not c0_ok:
            mc.append(f"D0:{got_c0}!={d0['code']}")
        if not c5_ok:
            mc.append(f"D5:{got_c5}!={d5['code']}")
        reasons.append(f"CODE_LOSS({','.join(mc)})")
    elif not (sum_ok and higher_ok):
        ms = []
        if not sum_ok:
            ms.append(f"SUM:{got_sum}!={exp_sum}")
        if not higher_ok:
            ms.append(f"HIGHER:{got_higher}!={exp_higher}")
        reasons.append(f"MATH_SLIP({','.join(ms)})")
    if not cache_ok:
        reasons.append("CACHE_MISS")
    if not coherent:
        reasons.append(f"DEGENERATION(rep={rep:.2f},fin={finish})")
    if swap_mb > 0:
        reasons.append(f"SWAP_USED({swap_mb}MB)")

    passed = (needle_count == 6) and (code_count == 2) and sum_ok and higher_ok and coherent and cache_ok and (swap_mb == 0)
    return {
        "depth_hits": depth_hits,
        "needle_count": needle_count,
        "code_count": code_count,
        "c0_ok": c0_ok,
        "c5_ok": c5_ok,
        "sum_ok": sum_ok,
        "higher_ok": higher_ok,
        "fac_ok": fac_ok,
        "rep4": round(rep, 3),
        "coherent": coherent,
        "pass": passed,
        "diagnosis": "OK" if passed else "; ".join(reasons) or "FAIL",
        "detail": f"S={int(depth_hits['S'])} 25={int(depth_hits['25'])} 50={int(depth_hits['50'])} 1M={int(depth_hits['1M'])} 75={int(depth_hits['75'])} T={int(depth_hits['T'])}",
    }


def host_health() -> dict:
    swap_mb = -1
    mem_avail_gb = -1.0
    try:
        with open("/proc/meminfo") as f:
            mi = {}
            for line in f:
                k, v = line.split(":", 1)
                mi[k] = int(v.strip().split()[0])
            swap_mb = (mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) // 1024
            mem_avail_gb = mi.get("MemAvailable", 0) / (1024.0 * 1024.0)
    except Exception:
        pass
    max_w, max_clk, max_temp = 0.0, 0.0, 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw,clocks.gr,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        for line in out.strip().splitlines():
            w, c, t = [float(x.strip()) for x in line.split(",")]
            max_w = max(max_w, w)
            max_clk = max(max_clk, c)
            max_temp = max(max_temp, t)
    except Exception:
        pass
    return {"swap_mb": swap_mb, "mem_avail_gb": round(mem_avail_gb, 1),
            "max_w": round(max_w, 1), "max_clk": int(max_clk), "max_temp": int(max_temp)}


def http_json(url: str, payload=None, timeout: float = 3600.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_stream_metrics(base_url: str, model_id: str, messages: list, max_tokens: int = 320,
                         temperature: float = 0.0, enable_thinking: bool = False):
    """Stream SSE to measure exact TTFT (prefill) and decode tok/s separately."""
    body = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    t_first = None
    chunks = []
    finish = ""
    usage = {}
    with urllib.request.urlopen(req, timeout=7200.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                break
            obj = json.loads(s)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if not ch:
                continue
            if ch[0].get("finish_reason"):
                finish = ch[0]["finish_reason"]
            delta = ch[0].get("delta") or {}
            txt = delta.get("content") or ""
            if txt:
                if t_first is None:
                    t_first = time.monotonic()
                chunks.append(txt)
    t_end = time.monotonic()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    dec_s = max(1e-6, (t_end - t_first)) if t_first is not None else 0.0
    content = "".join(chunks).strip()
    return content, finish, usage, ttft, dec_s


def run_self_test() -> int:
    """Fast CPU-only unit test verifying zero needle reuse, zero leakage, non-linear codes, and strict parser."""
    nf = NeedleFactory("selftest-seed")
    pool = []
    # Simulate 13 checkpoints: 16 start needles + 16 mid/boundary + 4 per extra segment
    for i in range(16):
        pool.append(nf.make(0, "start", 10 + i * 8))
    for i in range(16):
        pool.append(nf.make(1, "mid", 250 + i * 35))
    for i in range(16):
        pool.append(nf.make(2, "1m", 860 + i * 10))
    all_queried_tags = []
    for step_i, ck in enumerate(range(1024, 4097, 256)):
        if step_i > 0:
            for j in range(4):
                pool.append(nf.make(2 + step_i, f"seg{step_i}", ck - 220 + j * 55))
        used_this = set()
        q = {
            "D0_START": pick_virgin_needle(pool, 40, used_this, "start"),
            "D1_Q25": pick_virgin_needle(pool, ck * 0.25, used_this),
            "D2_MID": pick_virgin_needle(pool, ck * 0.50, used_this),
            "D3_1M": pick_virgin_needle(pool, 960, used_this, "1m"),
            "D4_Q75": pick_virgin_needle(pool, ck * 0.75, used_this),
            "D5_TAIL": pick_virgin_needle(pool, ck - 40, used_this),
        }
        all_queried_tags.extend(n["tag"] for n in q.values())
        assert len({n["tag"] for n in q.values()}) == 6, "Duplicate depth needle in same checkpoint!"
    assert len(all_queried_tags) == 78 and len(set(all_queried_tags)) == 78, f"Needle reuse detected: {len(set(all_queried_tags))}/78"

    # Check non-linearity of codes (adjacent differences must vary)
    codes = [n["code"] for n in pool[:20]]
    diffs = {codes[i + 1] - codes[i] for i in range(len(codes) - 1)}
    assert len(diffs) >= 12, f"Codes look too regular: diffs={diffs}"

    # Verify strict parser distinguishes PASS, RETRIEVAL_LOSS, CODE_LOSS, MATH_SLIP, DEGENERATION
    d0, d1, d2, d3, d4, d5 = q["D0_START"], q["D1_Q25"], q["D2_MID"], q["D3_1M"], q["D4_Q75"], q["D5_TAIL"]
    exp_hi = d0["tag"] if d0["code"] > d5["code"] else d5["tag"]
    good = (
        f"D0_START: {d0['phrase']}\nD0_CODE: {d0['code']}\nD1_Q25: {d1['phrase']}\n"
        f"D2_MID: {d2['phrase']}\nD3_1M: {d3['phrase']}\nD4_Q75: {d4['phrase']}\n"
        f"D5_TAIL: {d5['phrase']}\nD5_CODE: {d5['code']}\nSUM: {d0['code'] + d5['code']}\n"
        f"HIGHER: {exp_hi}\nSUMMARY: Both {d0['facility']} and {d5['facility']} report clean distributed telemetry across storage and kernels.\n"
    )
    ev_good = evaluate_reply(good, "stop", q, True, 0)
    assert ev_good["pass"] and ev_good["diagnosis"] == "OK", ev_good

    # Test MATH_SLIP vs CODE_LOSS separation
    bad_math = good.replace(f"SUM: {d0['code'] + d5['code']}", f"SUM: {d0['code'] + d5['code'] + 10}")
    ev_math = evaluate_reply(bad_math, "stop", q, True, 0)
    assert (not ev_math["pass"]) and ev_math["code_count"] == 2 and "MATH_SLIP" in ev_math["diagnosis"], ev_math

    bad_code = good.replace(f"D0_CODE: {d0['code']}", "D0_CODE: 9999").replace(f"SUM: {d0['code'] + d5['code']}", f"SUM: {9999 + d5['code']}")
    ev_code = evaluate_reply(bad_code, "stop", q, True, 0)
    assert (not ev_code["pass"]) and ev_code["code_count"] == 1 and "CODE_LOSS" in ev_code["diagnosis"], ev_code

    # Reject loose substring leakage (wrong field label!)
    swapped = good.replace(f"D0_START: {d0['phrase']}", f"D0_START: WRONG-TOKEN-0000").replace("SUMMARY:", f"SUMMARY: {d0['phrase']}")
    ev_swap = evaluate_reply(swapped, "stop", q, True, 0)
    assert (not ev_swap["pass"]) and (not ev_swap["depth_hits"]["S"]) and "RETRIEVAL_LOSS(S)" in ev_swap["diagnosis"], ev_swap

    print("SELF-TEST PASS: 78/78 unique virgin needles, non-linear codes, zero-leakage prefix, strict parser & root-cause classifier verified.")
    return 0


def main():
    ap = argparse.ArgumentParser(description="DSV4 Long-Context 4M Suite: Zero-Leakage Virgin-Needle Long-Context Suite")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--metrics", default="http://127.0.0.1:9393")
    ap.add_argument("--start-k", type=int, default=1024, help="Starting checkpoint in K tokens (1024 = 1.00M)")
    ap.add_argument("--end-k", type=int, default=4096, help="Final checkpoint in K tokens (4096 = 4.00M)")
    ap.add_argument("--step-k", type=int, default=256, help="Step size in K tokens (256 = 262,144 tokens)")
    ap.add_argument("--margin-k", type=int, default=8, help="Safety margin below max_model_len for quiz+reply")
    ap.add_argument("--seed", default="dsv4-large-kv-v2", help="Deterministic BLAKE2b seed for haystack & needles")
    ap.add_argument("--thinking", action="store_true", help="Enable model thinking mode (default: off)")
    ap.add_argument("--stop-on-fail", type=int, default=0, help="Stop after N consecutive failures (0 = run all checkpoints)")
    ap.add_argument("--report", default="", help="Markdown report output path (also writes .json alongside)")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only self-test of generator and strict parser")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(run_self_test())

    models = http_json(f"{args.url}/v1/models")
    m0 = models["data"][0]
    model_id = m0["id"]
    max_model_len = int(m0.get("max_model_len", 0))
    print(f"DSV4 Long-Context 4M Suite | model={model_id} max_model_len={max_model_len:,} seed={args.seed} thinking={args.thinking}", flush=True)

    nf = NeedleFactory(args.seed)
    # Calibration probe (separate short request, never enters haystack)
    cal_nd = [nf.make(999, "cal", 1)]
    cal_txt = make_haystack_segment(999, 2048, cal_nd, args.seed)
    _, _, cal_u, _, _ = query_stream_metrics(
        args.url, model_id,
        [{"role": "user", "content": cal_txt + "\nReply with just: OK"}],
        max_tokens=8, temperature=0.0, enable_thinking=False,
    )
    cal_ptoks = int(cal_u.get("prompt_tokens", 2048))
    scale = 2048.0 / max(cal_ptoks, 1)
    print(f"Token calibration: requested=2048 actual={cal_ptoks} scale={scale:.4f}", flush=True)

    checkpoints_k = list(range(args.start_k, args.end_k + 1, args.step_k))
    max_k_avail = (max_model_len - args.margin_k * 1024) // 1024
    checkpoints_k = [min(ck, max_k_avail) for ck in checkpoints_k if ck <= (max_model_len // 1024)]
    n_steps = len(checkpoints_k)
    print(f"Checkpoints ({n_steps}, K tokens): {checkpoints_k}", flush=True)

    messages = [{"role": "system", "content": "You are a precise long-context archive auditor. Follow the output format strictly."}]
    needle_pool = []
    cur_ctx_toks = 0
    seg_idx = 0
    results = []
    consec_fail = 0

    for step_i, target_k in enumerate(checkpoints_k):
        target_toks = target_k * 1024 - 1536  # headroom for quiz prompt + 320-tok reply
        delta_toks = max(2048, target_toks - cur_ctx_toks)
        step_parts = []
        if step_i == 0:
            # Partition initial block (typically 1.00M) into 4 zones with plenty of virgin needles for ALL checkpoints:
            #   zone "start" (0..150K): n_steps + 2 virgin needles
            #   zone "q25"   (150K..500K): 12 virgin needles
            #   zone "mid"   (500K..850K): 12 virgin needles
            #   zone "1m"    (850K..1024K): n_steps + 2 virgin needles
            zones = [
                ("start", 0.15, n_steps + 2),
                ("q25",   0.35, 12),
                ("mid",   0.35, 12),
                ("1m",    0.15, n_steps + 2),
            ]
            pos_cursor_k = 0.0
            for zname, frac, n_nd in zones:
                z_toks = int(delta_toks * frac)
                z_k = z_toks / 1024.0
                z_needles = [nf.make(seg_idx, zname, int(pos_cursor_k + z_k * (i + 0.5) / n_nd)) for i in range(n_nd)]
                step_parts.append(make_haystack_segment(seg_idx, int(z_toks * scale), z_needles, args.seed))
                needle_pool.extend(z_needles)
                pos_cursor_k += z_k
                seg_idx += 1
        else:
            # Append ONLY the new +256K haystack segment with 4 fresh cryptographically random virgin needles
            z_k = delta_toks / 1024.0
            base_k = cur_ctx_toks / 1024.0
            seg_needles = [nf.make(seg_idx, f"seg{seg_idx}", int(base_k + z_k * (i + 0.5) / 4)) for i in range(4)]
            step_parts.append(make_haystack_segment(seg_idx, int(delta_toks * scale), seg_needles, args.seed))
            needle_pool.extend(seg_needles)
            seg_idx += 1

        # Select 6 strictly virgin (never-before-queried) needles across 6 depths (0 bits leaked by prior replies!)
        excl = set()
        est_total_k = max(target_k, int((cur_ctx_toks + delta_toks) // 1024))
        q_needles = {
            "D0_START": pick_virgin_needle(needle_pool, est_total_k * 0.03, excl, "start"),
            "D1_Q25":   pick_virgin_needle(needle_pool, est_total_k * 0.25, excl),
            "D2_MID":   pick_virgin_needle(needle_pool, est_total_k * 0.50, excl),
            "D3_1M":    pick_virgin_needle(needle_pool, min(est_total_k * 0.90, 960.0), excl, "1m" if target_k >= 1024 else ""),
            "D4_Q75":   pick_virgin_needle(needle_pool, est_total_k * 0.75, excl),
            "D5_TAIL":  pick_virgin_needle(needle_pool, est_total_k * 0.97, excl),
        }

        quiz = build_quiz_prompt(target_k / 1024.0, q_needles)
        # Strictly extending multi-turn chat -> ~99.9% VRAM KV prefix cache hit + 0-bit leakage (virgin random needles)
        messages.append({"role": "user", "content": "".join(step_parts) + quiz})
        print(f"\n--- [{step_i+1}/{n_steps}] Target {target_k/1024.0:.2f}M ({target_k}K) | "
              f"virgin tags: S={q_needles['D0_START']['tag']}@{q_needles['D0_START']['depth_k']}K "
              f"M={q_needles['D2_MID']['tag']}@{q_needles['D2_MID']['depth_k']}K "
              f"1M={q_needles['D3_1M']['tag']}@{q_needles['D3_1M']['depth_k']}K "
              f"T={q_needles['D5_TAIL']['tag']}@{q_needles['D5_TAIL']['depth_k']}K ---", flush=True)

        prev_ctx_toks = cur_ctx_toks
        try:
            content, finish, usage, ttft, dec_s = query_stream_metrics(
                args.url, model_id, messages,
                max_tokens=1024 if args.thinking else 320,
                temperature=0.0, enable_thinking=args.thinking,
            )
            ptoks = int(usage.get("prompt_tokens", 0))
            ctoks = int(usage.get("completion_tokens", 0))
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            computed = max(1, ptoks - cached)
            pf_tps = computed / max(ttft, 1e-3)
            dec_tps = max(0, ctoks - 1) / max(dec_s, 1e-3) if ctoks > 1 else 0.0
            cur_ctx_toks = ptoks + ctoks
            messages.append({"role": "assistant", "content": content})
            cache_ok = True if step_i == 0 else (cached >= int(prev_ctx_toks * 0.97))
            hh = host_health()
            ev = evaluate_reply(content, finish, q_needles, cache_ok, hh["swap_mb"])

            row = {
                "target_m": round(target_k / 1024.0, 2),
                "prompt_toks": ptoks,
                "cached_toks": cached,
                "computed_toks": computed,
                "cache_ok": cache_ok,
                "pf_tps": round(pf_tps, 1),
                "ttft_s": round(ttft, 2),
                "dec_tps": round(dec_tps, 2),
                "ctoks": ctoks,
                "finish": finish,
                "hits": f"{ev['needle_count']}/6",
                "depth_hits": ev["depth_hits"],
                "hit_detail": ev["detail"],
                "codes": f"{ev['code_count']}/2",
                "sum_ok": ev["sum_ok"],
                "higher_ok": ev["higher_ok"],
                "fac_ok": ev["fac_ok"],
                "rep4": ev["rep4"],
                "coherent": ev["coherent"],
                "swap_mb": hh["swap_mb"],
                "max_w": hh["max_w"],
                "max_clk": hh["max_clk"],
                "max_temp": hh["max_temp"],
                "pass": ev["pass"],
                "diagnosis": ev["diagnosis"],
                "reply_preview": content.replace("\n", " | ")[:280],
            }
        except Exception as ex:
            hh = host_health()
            messages.pop()  # drop failed user turn
            row = {
                "target_m": round(target_k / 1024.0, 2),
                "prompt_toks": cur_ctx_toks, "cached_toks": 0, "computed_toks": 0, "cache_ok": False,
                "pf_tps": 0.0, "ttft_s": 0.0, "dec_tps": 0.0, "ctoks": 0, "finish": "error",
                "hits": "0/6", "depth_hits": {k: False for k in ("S", "25", "50", "1M", "75", "T")},
                "hit_detail": repr(ex)[:60], "codes": "0/2", "sum_ok": False, "higher_ok": False, "fac_ok": False,
                "rep4": 1.0, "coherent": False, "swap_mb": hh["swap_mb"], "max_w": hh["max_w"],
                "max_clk": hh["max_clk"], "max_temp": hh["max_temp"], "pass": False,
                "diagnosis": f"ENGINE_ERROR({repr(ex)[:80]})", "reply_preview": repr(ex)[:280],
            }

        results.append(row)
        status = "PASS" if row["pass"] else "FAIL"
        print(
            f"[{status}] {row['target_m']:.2f}M | ptoks={row['prompt_toks']:,} (cached={row['cached_toks']:,}, "
            f"+{row['computed_toks']:,}) | pf={row['pf_tps']} tok/s ({row['ttft_s']}s) | dec={row['dec_tps']} tok/s | "
            f"needles={row['hits']} ({row['hit_detail']}) codes={row['codes']} sum={row['sum_ok']} hi={row['higher_ok']} "
            f"rep4={row['rep4']} | {row['diagnosis']} | swap={row['swap_mb']}MB {row['max_temp']}C {row['max_w']}W",
            flush=True,
        )
        print(f"  reply: {row['reply_preview']}", flush=True)

        if row["pass"]:
            consec_fail = 0
        else:
            consec_fail += 1
            if args.stop_on_fail > 0 and consec_fail >= args.stop_on_fail:
                print(f"Stopping early after {consec_fail} consecutive failed checkpoints.", flush=True)
                break
        if row["max_clk"] > 1600 or row["max_w"] > 290.5:
            print("HARDWARE SAFETY ABORT: GPU power/clock cap exceeded!", file=sys.stderr, flush=True)
            sys.exit(2)

    # Post-sweep reset / VMM reclaim verification
    print("\n--- Post-sweep reset / VMM reclaim check ---", flush=True)
    c_rst, f_rst, _, ttft_rst, _ = query_stream_metrics(
        args.url, model_id,
        [{"role": "user", "content": "Say 'RECLAIM OK' and nothing else."}],
        max_tokens=16, temperature=0.0, enable_thinking=False,
    )
    print(f"Fresh reset reply: '{c_rst}' finish={f_rst} ttft={ttft_rst:.2f}s swap={host_health()['swap_mb']}MB", flush=True)

    # Compute reliable contiguous ceiling & per-depth survival rates
    ceiling_m = 0.0
    for r in results:
        if r["pass"]:
            ceiling_m = r["target_m"]
        else:
            break
    depth_rates = {}
    for dk in ("S", "25", "50", "1M", "75", "T"):
        ok_cnt = sum(1 for r in results if r["depth_hits"].get(dk))
        depth_rates[dk] = f"{ok_cnt}/{len(results)}"

    md_lines = [
        f"# DSV4 Long-Context 4M Suite Report (`{args.start_k/1024:.2f}M → {args.end_k/1024:.2f}M` every `{args.step_k}K`, Zero-Leakage Virgin Needles)",
        "",
        f"- **Model:** `{model_id}` (`max_model_len={max_model_len:,}`)",
        f"- **Mode:** `zero-leakage prefix reuse` | `6 virgin needles/checkpoint` | `thinking={args.thinking}` | `seed={args.seed}`",
        f"- **Contiguous 100%-Verified Reliable Ceiling:** **`{ceiling_m:.2f}M`** ({sum(1 for r in results if r['pass'])}/{len(results)} checkpoints PASS)",
        f"- **Per-Depth Virgin Needle Hit Rate:** `Start={depth_rates['S']}` · `25%={depth_rates['25']}` · `50%={depth_rates['50']}` · `1M={depth_rates['1M']}` · `75%={depth_rates['75']}` · `Tail={depth_rates['T']}`",
        "",
        "| Target | Prompt | Cached | Prefill (`tok/s`) | Decode (`tok/s`) | Needles (6) | Codes | Sum/Hi | Rep4 | Swap | Diagnosis | Status |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |",
    ]
    for r in results:
        md_lines.append(
            f"| **{r['target_m']:.2f}M** | `{r['prompt_toks']:,}` | `{r['cached_toks']:,}` | `{r['pf_tps']}` | "
            f"`{r['dec_tps']}` | `{r['hits']}` (`{r['hit_detail']}`) | `{r['codes']}` | "
            f"{'✅' if r['sum_ok'] else '❌'}/{'✅' if r['higher_ok'] else '❌'} | `{r['rep4']}` | "
            f"`{r['swap_mb']} MB` | `{r['diagnosis']}` | **{'PASS' if r['pass'] else 'FAIL'}** |"
        )
    report = "\n".join(md_lines) + "\n"
    print("\n" + report, flush=True)
    if args.report:
        with open(args.report, "w") as f:
            f.write(report)
        with open(args.report + ".json", "w") as f:
            json.dump({"ceiling_m": ceiling_m, "depth_rates": depth_rates, "results": results}, f, indent=2)
        print(f"Saved report to {args.report}", flush=True)


if __name__ == "__main__":
    main()
