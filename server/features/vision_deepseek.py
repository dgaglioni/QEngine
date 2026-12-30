"""[dsv4-images] Images of DeepSeek-V4.1-Flash: file -> patches -> ViT (32 blocks, 2D RoPE, RMSNorm, SwiGLU) -> 3 x 3 patches to one row of the text
model. Written after the vendor's inference/vision.py and image_processor.py; tests/dsv4_vision_ref.py compares both number by number.

An image takes start + rows x (columns + newline) + end positions of the prompt, at most 1,024. All of them are rows from here (the three
delimiters are learned vectors), so to the engine an image is one run of rows with ids made of its content.

Weights: one file, vision.safetensors (0.97 GB): in $DSV4_VISION_DIR, else beside the GGUF set in ../vision or vision/ (tools/dsv4/get_vision.py fetches
it). The blocks stay in pinned host memory, a card holds two of them at a time: about 0.7 GB of one card with everything."""
import contextlib
import gc
import hashlib
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open

from features.image_files import as_seen, on_white, read
from features.vision import VisionEncoder
from features.vision_input import content_ids
from qe_env import env_int, env_str

PATCH, DOWN, DIM, HEADS, DEPTH, OUT = 14, 3, 1024, 16, 32, 5120
CELL = PATCH * DOWN
MAX_ROWS = 1024          # of the prompt, delimiters included
MIN_PIXELS = 544 * 544   # smaller images are enlarged to this
IMAGE_TOKEN = 129264     # <|deepseek_image|>
CHUNK = 4096             # patches at once in a product (memory only)


def files(model_dir):
    """vision.safetensors or native safetensors index holding vision.* weights, None: there is none"""
    d = os.path.realpath(model_dir)
    for p in (env_str("DSV4_VISION_DIR"), os.path.join(d, "vision"), os.path.join(os.path.dirname(d), "vision"), d):
        if p and os.path.exists(os.path.join(p, "vision.safetensors")):
            return os.path.join(p, "vision.safetensors")
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx):
        try:
            with open(idx, encoding="utf-8") as f:
                wm = json.load(f).get("weight_map") or {}
            if "vision.patch_embed.proj.weight" in wm:
                return idx
        except (OSError, ValueError):
            pass
    return None


def rows_of(h, w):
    """prompt positions of an image of h x w pixels (multiples of PATCH)"""
    return math.ceil(h / CELL) * (math.ceil(w / CELL) + 1) + 2


def size_of(w, h):
    """(height, width) in pixels, multiples of PATCH, at which an image of w x h pixels is read"""
    if w * h < MIN_PIXELS:
        k = (MIN_PIXELS / (w * h)) ** .5
        w, h = int(w * k), int(h * k)
    H, W = math.ceil(h / PATCH) * PATCH, math.ceil(w / PATCH) * PATCH
    if rows_of(H, W) <= MAX_ROWS:
        return H, W
    # the largest grid with this shape: c columns and r = c x h / w rows with r (c + 1) = MAX_ROWS - 2
    r = h / w
    cols = math.sqrt((MAX_ROWS - 2) / r + .25) - .5
    if cols < 1:
        return (MAX_ROWS - 2) // 2 * CELL, CELL
    if cols * r < 1:
        return CELL, (MAX_ROWS - 3) * CELL
    k = min(math.floor(cols) * CELL / w, math.floor(cols * r) * CELL / h)
    return math.floor(h * k / PATCH) * PATCH, math.floor(w * k / PATCH) * PATCH


class DeepseekVision(VisionEncoder):
    """The encoder of features/vision.py (its cache, its recovery after a device error) with this model's tower"""

    def __init__(self, model_dir, device="cuda:0", max_pixels=0):
        self.path = files(model_dir)
        if self.path is None:
            raise FileNotFoundError("no vision.safetensors for this checkpoint: python3 tools/dsv4/get_vision.py <dir> fetches it (0.97 GB); put it into "
                                    f"{os.path.join(os.path.dirname(os.path.realpath(model_dir)), 'vision')} or name its directory with DSV4_VISION_DIR")
        self.dev, self.q35, self.dim, self.image_token = torch.device(device), False, DIM, IMAGE_TOKEN
        # fp16 on CUDA (2-10x nearer fp32 than bf16); fp32 by default on CPU (avoids slow/unsupported CPU fp16 ops & 0 VRAM tax!)
        def_dt = "fp32" if self.dev.type == "cpu" else "fp16"
        self.dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}.get(
            env_str("QE_VISION_DTYPE", def_dt).strip().lower(), torch.float32 if self.dev.type == "cpu" else torch.float16)
        self.cuda = self.stream = self.dev.type == "cuda"
        # P1-2.4 Lazy On-Demand CUDA Vision (QE_VISION_ONDEMAND=1 default on CUDA): 0 MiB VRAM resident at startup
        # during text-only serving; allocates device buffers & inv_freq only during _encode_dev() and releases via empty_cache().
        self.ondemand = self.cuda and bool(env_int("QE_VISION_ONDEMAND", 1))
        self.reserve, self.wfree = None, [None, None]
        self.retry_s = float(env_int("QE_VISION_RETRY_S", 60))
        self.gate = contextlib.nullcontext
        self.cache, self.cache_bytes, self.cache_limit = {}, 0, env_int("QE_VISION_CACHE_MB", 512) << 20
        w = {}
        if self.path.endswith(".json"):
            base_dir = os.path.dirname(self.path)
            with open(self.path, encoding="utf-8") as f:
                wm = json.load(f).get("weight_map") or {}
            by_shard = {}
            for k, fn in wm.items():
                if k.startswith(("vision.", "aligner.", "image_")):
                    by_shard.setdefault(fn, []).append(k)
            for fn, keys in sorted(by_shard.items()):
                with safe_open(os.path.join(base_dir, fn), "pt") as st:
                    for k in keys:
                        w[k] = st.get_tensor(k)
        else:
            with safe_open(self.path, "pt") as st:
                w = {k: st.get_tensor(k) for k in st.keys() if k.startswith(("vision.", "aligner.", "image_"))}
        w = {k: (t if "norm" in k or k.startswith("image_") else t.to(self.dt)) for k, t in w.items()}
        pin = (lambda t: t.pin_memory()) if self.cuda else (lambda t: t)
        self.hw = [{k: pin(w.pop(k)) for k in [k for k in w if k.startswith(f"vision.blocks.{i}.")]} for i in range(DEPTH)]
        marks_cpu = {k: w.pop("image_" + k).to(torch.bfloat16) for k in ("start", "newline", "end")}
        self.inv_freq_cpu = 1. / 10000. ** (torch.arange(0, DIM // HEADS // 2, 2, dtype=torch.float32) / (DIM // HEADS // 2))
        self.inv_freq = self.inv_freq_cpu
        if self.cuda and self.ondemand:
            self.marks_host = {k: pin(t) for k, t in marks_cpu.items()}
            self.whost = {k: pin(t) for k, t in w.items()}
            self.marks = None
            self.w = None
            self.wbuf = None
            self.copy_stream = None
        else:
            self.marks_host = None
            self.whost = None
            self.marks = {k: t.to(self.dev) for k, t in marks_cpu.items()}
            self.w = {k: t.to(self.dev) for k, t in w.items()}
            if self.cuda:   # non-ondemand resident CUDA mode
                self.copy_stream = torch.cuda.Stream(self.dev)
                self.wbuf = [{k: torch.empty_like(t, device=self.dev) for k, t in self.hw[0].items()} for _ in range(2)]
                for size in ((2950, 1180), (1290, 1290), (1180, 2950), (600, 600)):
                    torch.isfinite(self.rows(*self.preprocess(Image.new("RGB", size)))).all()
                torch.cuda.synchronize(self.dev)

    def _dev_alloc(self):
        """Allocate transient CUDA buffers for one image encode (QE_VISION_ONDEMAND=1)."""
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(self.dev)
        self.wfree = [None, None]
        self.marks = {k: t.to(self.dev, non_blocking=True) for k, t in self.marks_host.items()}
        self.w = {k: t.to(self.dev, non_blocking=True) for k, t in self.whost.items()}
        self.wbuf = [{k: torch.empty_like(t, device=self.dev) for k, t in self.hw[0].items()} for _ in range(2)]
        self.inv_freq = self.inv_freq_cpu.to(self.dev)

    def _dev_free(self):
        """Release all transient CUDA buffers back to driver after an on-demand encode (0 MiB retained)."""
        with contextlib.suppress(Exception):
            torch.cuda.current_stream(self.dev).synchronize()
        if self.copy_stream is not None:
            with contextlib.suppress(Exception):
                self.copy_stream.synchronize()
        self.w = None
        self.marks = None
        self.wbuf = None
        self.wfree = [None, None]
        self.copy_stream = None
        self.inv_freq = self.inv_freq_cpu
        gc.collect()
        with contextlib.suppress(Exception):
            torch.cuda.synchronize(self.dev)
        with contextlib.suppress(Exception):
            if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
                torch._C._cuda_clearCublasWorkspaces()
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()

    # ---- device memory: resident mode keeps buffers upfront; ondemand mode (default on CUDA) borrows via reserve() and frees after encode
    def need_bytes(self, n):
        """of an image of n patches, for the room after a device error (what torch took: 274 / 444 / 534 / 588 MiB at 1.5K / 3.8K / 8.4K / 8.6K patches)"""
        return (300 << 20) + n * (40 << 10)

    def _release(self):
        """after a device error: this encoder's own streams only (the engine's kernels may wait for each other on this card)"""
        with self.gate():
            if self.ondemand:
                self._dev_free()
                return
            for s in (lambda: torch.cuda.current_stream(self.dev), lambda: self.copy_stream):
                with contextlib.suppress(Exception):
                    if s() is not None:
                        s().synchronize()
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()

    def _encode_dev(self, patches, grid):
        if self.ondemand:
            if self.reserve is not None:
                self.reserve(self.need_bytes(patches.shape[0]))
            self._dev_alloc()
        try:
            with self.gate():
                e = self.rows(patches, grid)
                fin = torch.isfinite(e).all() if self.dt == torch.float16 else None
            if fin is not None and not bool(fin):
                print("vision: a value beyond fp16 in the encoder, the image once more in bf16", flush=True)
                del e
                kept = self.dt, self.hw, self.w, self.wbuf
                to = lambda d: {k: t.to(torch.bfloat16) if t.dtype == torch.float16 else t for k, t in d.items()}   # noqa: E731
                try:
                    with self.gate():
                        self.dt, self.hw, self.w, self.wbuf = torch.bfloat16, [to(d) for d in kept[1]], to(kept[2]), [to(d) for d in kept[3]]
                        e = self.rows(patches, grid)
                    out = e.cpu()
                    del e
                finally:
                    self.dt, self.hw, self.w, self.wbuf = kept
                return out
            out = e.cpu()
            del e
            return out
        finally:
            if self.ondemand:
                self._dev_free()

    # ---- pixels
    def preprocess(self, img):
        """a picture -> (patches [N, 588] fp32, (1, patch rows, patch columns))"""
        img = on_white(as_seen(img)).convert("RGB")
        H, W = size_of(*img.size)
        x = np.asarray(ImageOps.pad(img, (W, H), color=(127, 127, 127)), np.float32) / 255
        x = ((x - .5) / .5).reshape(H // PATCH, PATCH, W // PATCH, PATCH, 3).transpose(0, 2, 4, 1, 3)
        return np.ascontiguousarray(x.reshape(-1, 3 * PATCH * PATCH)), (1, H // PATCH, W // PATCH)

    # ---- the tower
    def _block_weights(self):
        """the blocks one after the other, on a card the next one is copied while this one is used"""
        if not self.stream:
            yield from self.hw
            return
        cur = torch.cuda.current_stream(self.dev)

        def fetch(i):
            buf = self.wbuf[i % 2]
            with torch.cuda.stream(self.copy_stream):
                if self.wfree[i % 2] is not None:
                    self.copy_stream.wait_event(self.wfree[i % 2])
                for (_, t), d in zip(sorted(self.hw[i].items()), (buf[k] for k in sorted(buf))):
                    d.copy_(t, non_blocking=True)
                return buf, self.copy_stream.record_event()
        nxt = fetch(0)
        for i in range(DEPTH):
            buf, there = nxt
            cur.wait_event(there)
            if i + 1 < DEPTH:
                nxt = fetch(i + 1)
            yield {k.replace("blocks.0.", f"blocks.{i}."): t for k, t in buf.items()}
            self.wfree[i % 2] = cur.record_event()

    @torch.no_grad()
    def _encode(self, patches, grid):
        _, gh, gw = grid
        w, dt, n, hd = self.w, self.dt, gh * gw, DIM // HEADS

        def norm(x, weight):   # fp32, as the vendor's; its result is what the products read
            return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight.float()).to(dt)
        # (nothing here is computed by torch on the processor: beside this engine, whose threads hold the cores, joining 4 MB took 0.3 s)
        x = torch.from_numpy(patches).to(self.dev).to(torch.bfloat16).to(dt)   # (the vendor rounds the pixels to bf16)
        x = F.linear(x, w["vision.patch_embed.proj.weight"], w["vision.patch_embed.proj.bias"]).float()   # the residual stays fp32
        f = self.inv_freq.to(self.dev)
        fr = torch.cat([torch.arange(gh, device=self.dev).float()[:, None, None] * f.expand(1, gw, -1),
                        (torch.arange(gw, device=self.dev).float()[:, None] * f).expand(gh, gw, -1)], -1).reshape(n, 1, hd // 2)
        cos, sin = fr.cos(), fr.sin()

        def turn(t):
            a, b = t.float().chunk(2, -1)
            return torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(dt).transpose(0, 1)[None]
        for i, b in enumerate(self._block_weights()):
            p = f"vision.blocks.{i}."
            q, k, v = (t.view(n, HEADS, hd) for t in F.linear(norm(x, b[p + "norm1.weight"]), b[p + "attn.wqkv.weight"], b[p + "attn.wqkv.bias"]).chunk(3, -1))
            o = F.scaled_dot_product_attention(turn(q), turn(k), v.transpose(0, 1)[None])[0].transpose(0, 1).reshape(n, DIM)
            del q, k, v
            x += F.linear(o, b[p + "attn.wo.weight"], b[p + "attn.wo.bias"])
            del o
            for s in range(0, n, CHUNK):
                g, u = F.linear(norm(x[s:s + CHUNK], b[p + "norm2.weight"]), b[p + "mlp.w1.weight"]).chunk(2, -1)
                x[s:s + CHUNK] += F.linear(F.silu(g) * u, b[p + "mlp.w2.weight"])
        x = norm(x, w["vision.norm.weight"]).view(gh, gw, DIM).permute(2, 0, 1)
        x = F.pad(x, (0, -gw % DOWN, 0, -gh % DOWN))
        rh, rw = x.shape[1] // DOWN, x.shape[2] // DOWN   # one row of 9 x 1,024 values for 3 x 3 patches: value by value the nine patches side by side
        x = x.reshape(DIM, rh, DOWN, rw, DOWN).permute(1, 3, 0, 2, 4).reshape(rh * rw, DIM * DOWN * DOWN)
        x = F.linear(F.gelu(F.linear(x, w["aligner.w1.weight"], w["aligner.w1.bias"])), w["aligner.w2.weight"], w["aligner.w2.bias"])
        return x.to(torch.bfloat16)

    def rows(self, patches, grid):
        """what the prompt gets: start, every line of the picture with its newline, end"""
        e = self._encode(patches, grid)
        rh = -(-grid[1] // DOWN)
        lines = torch.cat([e.view(rh, -1, OUT), self.marks["newline"].expand(rh, 1, OUT)], 1).view(-1, OUT)
        return torch.cat([self.marks["start"][None], lines, self.marks["end"][None]])

    def embed(self, data):
        dg = hashlib.sha256(data).digest()
        if dg in self.cache:
            self.cache[dg] = self.cache.pop(dg)   # the least recently used one goes first
            return dg, self.cache[dg]
        patches, grid = self.preprocess(read(data))
        e = self.encode_safe(patches, grid)
        self.cache[dg] = e
        self.cache_bytes += e.numel() * 2
        while self.cache_bytes > self.cache_limit and len(self.cache) > 1:
            self.cache_bytes -= self.cache.pop(next(iter(self.cache))).numel() * 2
        return dg, e

    def expand(self, ids, images):
        """every <|deepseek_image|> of ids -> the ids of its image's rows; (ids, rows [n, 5120] bf16, None, 0)"""
        if ids.count(IMAGE_TOKEN) != len(images):
            raise ValueError(f"{len(images)} images but {ids.count(IMAGE_TOKEN)} image placeholders")
        out, rows, images = [], [], iter(images)
        for t in ids:
            if t == IMAGE_TOKEN:
                dg, e = self.embed(next(images))
                out += content_ids(dg, len(e))
                rows.append(e)
            else:
                out.append(t)
        if len(rows) > 1:
            rows = [torch.from_numpy(np.concatenate([r.view(torch.int16).numpy() for r in rows])).view(torch.bfloat16)]
        return out, rows[0] if rows else None, None, 0
