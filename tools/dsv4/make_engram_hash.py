#!/usr/bin/env python3
"""Generate DeepSeek-V4.1-Flash engram_hash.bin directly from a native HF checkpoint directory.

Matches deepseek-ai/DeepSeek-V4.1-Flash-1214/inference/engram.py bit-for-bit without requiring
PyTorch or SymPy (only `tokenizers` and `numpy`).

Binary layout (identical to QEngine dsv4 load_hash / gm_prepare):
  int32[V]       tmap    (V = vocab_size, 129280)
  int64          pad     (tmap[engram_pad_token_id])
  int64[2][3][8] primes  (disjoint prime bucket sizes per layer, n-gram order 2..4, head 0..7)
  int64[2][4]    mult    (odd RNG multipliers per layer, lookback 0..3)
  int64[2][24]   offs    (cumulative offsets of the 24 prime buckets per layer)
"""
import argparse
import json
import os
import struct
import sys
import tempfile

import numpy as np


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n == p:
            return True
        if n % p == 0:
            return False
    # Deterministic Miller-Rabin for all 64-bit integers
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen: set[int]) -> int:
    cand = start + 1
    while cand in seen or not _is_prime(cand):
        cand += 1
    return cand


def build_compressed_token_map(tokenizer_json_path: str, vocab_size: int) -> tuple[list[int], int]:
    from tokenizers import Regex, Tokenizer, normalizers

    tok = Tokenizer.from_file(tokenizer_json_path)
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    tok_len = tok.get_vocab_size(with_added_tokens=True)
    # Use the tokenizer's actual length for building keys, then pad/verify against vocab_size
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    n = min(tok_len, vocab_size)
    for token_id in range(n):
        text = tok.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    # Any padding vocab slots beyond tokenizer length map to a unique key matching HF len(tokenizer) if needed
    return lookup, len(key_to_new)


def generate_engram_hash_bytes(ckpt_dir: str) -> bytes:
    cfg_path = os.path.join(ckpt_dir, "config.json")
    tok_path = os.path.join(ckpt_dir, "tokenizer.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)

    vocab_size = int(tc["vocab_size"])
    layer_ids = [int(x) for x in tc["engram_layer_ids"]]
    max_ngram_size = int(tc["engram_max_ngram_size"])
    engram_vocab_size = int(tc["engram_vocab_size"])
    n_heads = int(tc["engram_n_heads"])
    pad_token_id = int(tc["engram_pad_token_id"])
    expected_compressed = int(tc["engram_compressed_vocab_size"])

    if len(layer_ids) != 2 or max_ngram_size != 4 or n_heads != 8:
        raise ValueError(
            f"Unsupported Engram layout: layers={layer_ids}, max_ngram={max_ngram_size}, n_heads={n_heads}"
        )

    tmap, compressed_vocab = build_compressed_token_map(tok_path, vocab_size)
    if compressed_vocab != expected_compressed:
        raise ValueError(
            f"Compressed vocab mismatch: got {compressed_vocab}, config expects {expected_compressed}"
        )

    pad_id = int(tmap[pad_token_id])

    # Primes [2][3][8] and cumulative offsets [2][24]
    primes: list[list[list[int]]] = []
    seen: set[int] = set()
    for _ in layer_ids:
        per_ngram: list[list[int]] = []
        for _ in range(max_ngram_size - 1):
            sizes: list[int] = []
            cur = engram_vocab_size - 1
            for _ in range(n_heads):
                cur = find_next_prime(cur, seen)
                seen.add(cur)
                sizes.append(cur)
            per_ngram.append(sizes)
        primes.append(per_ngram)

    offs: list[list[int]] = []
    for layer_p in primes:
        flat = [p for per_ngram in layer_p for p in per_ngram]
        cur_off = 0
        layer_o = []
        for sz in flat:
            layer_o.append(cur_off)
            cur_off += sz
        offs.append(layer_o)

    # Multipliers [2][4] matching inference/engram.py compute_hash_multipliers() bit-for-bit
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // compressed_vocab) // 2)
    mult: list[list[int]] = []
    for lid in layer_ids:
        rng = np.random.default_rng(10007 * lid)
        vals = rng.integers(low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        mult.append([int(x * 2 + 1) for x in vals])

    # Pack binary payload: int32[V] | int64 pad | int64[48] primes | int64[8] mult | int64[48] offs
    out = bytearray()
    out += struct.pack(f"<{vocab_size}i", *tmap)
    out += struct.pack("<q", pad_id)
    for layer_p in primes:
        for per_ngram in layer_p:
            out += struct.pack(f"<{n_heads}q", *per_ngram)
    for row in mult:
        out += struct.pack(f"<{max_ngram_size}q", *row)
    for row in offs:
        out += struct.pack("<24q", *row)

    expected_len = vocab_size * 4 + 8 + (48 + 8 + 48) * 8
    assert len(out) == expected_len, f"Bad length {len(out)} != {expected_len}"
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate QEngine engram_hash.bin from native DeepSeek-V4.1 checkpoint")
    ap.add_argument("ckpt_pos", nargs="?", help="Path to DeepSeek-V4.1-Flash checkpoint directory")
    ap.add_argument("out_pos", nargs="?", help="Destination path for engram_hash.bin")
    ap.add_argument("--ckpt", dest="ckpt_opt", help="Path to DeepSeek-V4.1-Flash checkpoint directory")
    ap.add_argument("--out", dest="out_opt", help="Destination path for engram_hash.bin")
    args = ap.parse_args()
    ckpt_dir = args.ckpt_opt or args.ckpt_pos
    out_path = args.out_opt or args.out_pos
    if not ckpt_dir or not out_path:
        ap.error("require checkpoint dir and output path (positional or --ckpt/--out)")

    data = generate_engram_hash_bytes(ckpt_dir)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".engram_hash.", dir=out_dir)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    print(f"wrote {out_path} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
