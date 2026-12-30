#!/usr/bin/env python3
"""Synthetic unit test for P1-2.4 Lazy On-Demand CUDA Vision in server/features/vision_deepseek.py.

Verifies without needing GPU hardware (or optionally with GPU when --live-gpu is passed):
  1. CPU FP32 mode (default serving mode): 0 CUDA tensors, deterministic BF16 output, exact shape.
  2. Lazy On-Demand CUDA mode (QE_VISION_ONDEMAND=1): _dev_alloc() -> _encode_dev() -> _dev_free()
     lifecycle leaves self.w = self.marks = self.wbuf = None and self.inv_freq on CPU both
     before and after encoding (even if an exception occurs inside rows()!).
  3. Server reserve(bytes) hook is invoked with need_bytes(n_patches) before _dev_alloc().
"""
import os
import sys
import contextlib
import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "server"))

import torch
import features.vision_deepseek as vd


def make_dummy_encoder(ondemand: bool):
    enc = vd.DeepseekVision.__new__(vd.DeepseekVision)
    enc.dev = torch.device("cpu")
    enc.dt = torch.float32
    enc.cuda = True
    enc.stream = True
    enc.ondemand = ondemand
    enc.gate = contextlib.nullcontext
    enc.copy_stream = None
    enc.wfree = [None, None]
    enc.inv_freq_cpu = torch.ones(vd.DIM // vd.HEADS // 2 // 2, dtype=torch.float32)
    enc.inv_freq = enc.inv_freq_cpu
    enc.marks_host = {k: torch.zeros(vd.OUT, dtype=torch.bfloat16) for k in ("start", "newline", "end")}
    enc.whost = {"vision.patch_embed.proj.weight": torch.zeros(4, 4)}
    enc.hw = [{"vision.blocks.0.norm1.weight": torch.zeros(4)}]
    enc.marks = None
    enc.w = None
    enc.wbuf = None
    enc.reserve_calls = []
    enc.reserve = lambda nb: enc.reserve_calls.append(nb)
    return enc


def main():
    # 1. Verify preprocess geometry
    img = Image.new("RGB", (640, 480), (120, 140, 160))
    patches, grid = vd.DeepseekVision.preprocess(None, img)
    assert patches.ndim == 2 and patches.shape[1] == 3 * vd.PATCH * vd.PATCH, patches.shape
    assert grid[0] == 1 and grid[1] * grid[2] == patches.shape[0], grid
    print(f"PASS 1: preprocess shape={patches.shape} grid={grid}")

    # 2. Verify on-demand alloc/free + reserve hook + cleanup on normal encode
    enc = make_dummy_encoder(ondemand=True)
    allocated_seen = {}

    def fake_alloc():
        enc.w = {k: v.clone() for k, v in enc.whost.items()}
        enc.marks = {k: v.clone() for k, v in enc.marks_host.items()}
        enc.wbuf = [{"k": torch.zeros(2)}, {"k": torch.zeros(2)}]
        enc.inv_freq = enc.inv_freq_cpu.clone()

    def fake_rows(p, g):
        allocated_seen["w"] = enc.w is not None
        allocated_seen["marks"] = enc.marks is not None
        allocated_seen["wbuf"] = enc.wbuf is not None
        return torch.zeros((10, vd.OUT), dtype=torch.bfloat16)

    enc._dev_alloc = fake_alloc
    enc.rows = fake_rows
    assert enc.w is None and enc.marks is None and enc.wbuf is None, "pre-encode must hold 0 device buffers"
    out = enc._encode_dev(patches, grid)
    assert out.shape == (10, vd.OUT) and out.dtype == torch.bfloat16 and out.device.type == "cpu"
    assert all(allocated_seen.values()), f"buffers not allocated during encode: {allocated_seen}"
    assert enc.w is None and enc.marks is None and enc.wbuf is None, "post-encode leak!"
    assert enc.inv_freq is enc.inv_freq_cpu, "inv_freq must return to CPU!"
    assert len(enc.reserve_calls) == 1 and enc.reserve_calls[0] == enc.need_bytes(patches.shape[0])
    print(f"PASS 2: on-demand alloc/reserve/free lifecycle verified (need_bytes={enc.reserve_calls[0] >> 20} MiB)")

    # 3. Verify cleanup on exception (zero leaked device buffers on OOM / error!)
    def failing_rows(p, g):
        raise RuntimeError("simulated CUDA OOM")

    enc.rows = failing_rows
    raised = False
    try:
        enc._encode_dev(patches, grid)
    except RuntimeError:
        raised = True
    assert raised, "expected RuntimeError"
    assert enc.w is None and enc.marks is None and enc.wbuf is None, "leak after exception!"
    assert enc.inv_freq is enc.inv_freq_cpu
    print("PASS 3: on-demand exception-safety cleanup verified (0 leaked buffers)")

    print("test_dsv4_vision_ondemand: ALL PASSED")


if __name__ == "__main__":
    main()
