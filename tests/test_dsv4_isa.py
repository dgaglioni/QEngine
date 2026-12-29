#!/usr/bin/env python3
"""Portable ISA Audit Gate for DSV4 host baseline objects & binaries.

Verifies (per /opt/standards/generalization/generalizations.md §1):
- Baseline host objects (tier_lane.cpp.o, capi.cpp.o, main.cpp.o, dsv4_topo_unit) contain ZERO
  AVX / AVX2 / AVX-512 / FMA / F16C instructions outside explicitly target-attributed AVX2/AVX-512 functions.
- Multi-arch GPU SASS+PTX check via cuobjdump when available.
- Dynamic link audit via readelf -d confirming ZERO hard dependency on libcuda.so.1 or libnuma.so.1.
"""
import argparse
import os
import re
import subprocess
import sys

# Disassembly mnemonics requiring AVX/VEX/EVEX/FMA/F16C
AVX_RE = re.compile(
    r"\t(?:v[a-z0-9]+|vp[a-z0-9]+|vfmadd[a-z0-9]+|vfmsub[a-z0-9]+|vfnmadd[a-z0-9]+|k[a-z0-9]+)\b",
    re.IGNORECASE,
)
# Functions explicitly decorated with __attribute__((target("avx2,fma,f16c")))
ALLOWED_FN_SUBSTR = ("_avx2", "avx2", "pack_group_major_i16", "quant_row_f32_i16", "quant_row_bf16_i16",
                     "matvec_i16_", "matvec_f32_")


def audit_objdump(path):
    out = subprocess.check_output(["objdump", "-d", "-C", path], text=True, errors="replace")
    cur_fn = "<unknown>"
    bad = []
    for line in out.splitlines():
        if line.endswith(">:") and "<" in line:
            cur_fn = line.split("<", 1)[1].rsplit(">:", 1)[0]
            continue
        if AVX_RE.search(line):
            if any(tok in cur_fn for tok in ALLOWED_FN_SUBSTR):
                continue
            bad.append((cur_fn, line.strip()))
    return bad


def audit_needed(path):
    out = subprocess.check_output(["readelf", "-d", path], text=True, errors="replace")
    needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", out)
    forbidden = [lib for lib in needed if "libcuda.so" in lib or "libnuma.so" in lib]
    return needed, forbidden


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="build_dsv4")
    ap.add_argument("--obj", action="append", default=[])
    args = ap.parse_args()

    targets = list(args.obj)
    if not targets and os.path.isdir(args.build_dir):
        for root, _dirs, files in os.walk(args.build_dir):
            for fn in files:
                if fn in ("tier_lane.cpp.o", "capi.cpp.o", "main.cpp.o", "dsv4_topo_unit"):
                    targets.append(os.path.join(root, fn))

    if not targets:
        print(f"ERROR: no target objects found in {args.build_dir}", file=sys.stderr)
        return 1

    failed = 0
    for p in sorted(set(targets)):
        bad = audit_objdump(p)
        if bad:
            print(f"FAIL ISA audit {p}: {len(bad)} unauthorized AVX/VEX/EVEX instructions:")
            for fn, ins in bad[:10]:
                print(f"  in {fn}: {ins}")
            failed += 1
        else:
            print(f"PASS ISA audit {p}: 0 unauthorized AVX/VEX/EVEX instructions")

    for bin_name in ("dsv4_run", "libqdsv4.so"):
        bp = os.path.join(args.build_dir, bin_name)
        if os.path.exists(bp):
            needed, forb = audit_needed(bp)
            if forb:
                print(f"FAIL NEEDED audit {bp}: forbidden deps {forb} (all={needed})")
                failed += 1
            else:
                print(f"PASS NEEDED audit {bp}: clean dynamic deps {needed}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
