#!/usr/bin/env python3
"""Reference of the NemoChonk vision path in plain NumPy: the oracle the engine's encoder is compared with.

Written from Mistral's own code, not from the engine: mistral_common tokens/tokenizers/image.py (grid, resize, normalize) and
mistral-inference vision_encoder.py / vLLM pixtral.py (encoder, patch merger, adapter), with the checkpoint's params.json
(projector_gelu_tanh_approximate, add_pre_mm_projector_layer_norm).  Needs numpy + Pillow; `check-resize` also needs OpenCV.

  vision_reference.py golden OUT_DIR                a tiny random model in the official file format + pictures + expected results
  vision_reference.py encode WEIGHTS_DIR IMG OUT    the real encoder on one picture -> OUT.f32 (tokens x dim) and OUT.txt
  vision_reference.py compare A.f32 B.bf16 DIM      how far an engine result (raw BF16 rows) is from a reference
  vision_reference.py check-resize                  this file's resize against cv2.resize(INTER_AREA)
"""
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


# ---- picture -> normalized CHW (mistral_common image.py) ------------------------------------------------------------------

def to_rgb(im: Image.Image) -> np.ndarray:
    """_convert_to_rgb: anything that is not RGB goes through RGBA over a white background."""
    if im.mode != "RGB":
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, "WHITE")
        bg.paste(im, (0, 0), im)
        im = bg.convert("RGB")
    return np.asarray(im, dtype=np.uint8)


def grid(w: int, h: int, patch: int, merge: int, max_size: int) -> tuple[int, int]:
    """(rows, cols) of image tokens; Python's round() is half-to-even."""
    ratio = max(h / max_size, w / max_size)
    if ratio > 1:
        w, h = max(round(w / ratio), 1), max(round(h / ratio), 1)
    unit = patch * merge
    return (h - 1) // unit + 1, (w - 1) // unit + 1


def _axis_area(n: int, d: int) -> np.ndarray:
    """OpenCV computeResizeAreaTab as a [d, n] matrix (used when neither axis grows)."""
    scale = 1.0 / (d / n)
    m = np.zeros((d, n), np.float64)
    for dx in range(d):
        f1 = dx * scale
        f2 = f1 + scale
        cell = min(scale, n - f1)
        s1, s2 = math.ceil(f1), math.floor(f2)
        s2 = min(s2, n - 1)
        s1 = min(s1, s2)
        if s1 - f1 > 1e-3:
            m[dx, s1 - 1] += (s1 - f1) / cell
        for s in range(s1, s2):
            m[dx, s] += 1.0 / cell
        if f2 - s2 > 1e-3:
            m[dx, s2] += min(min(f2 - s2, 1.0), cell) / cell
    return m


def _axis_linear(n: int, d: int) -> np.ndarray:
    """OpenCV's INTER_AREA when an axis grows: two-tap weights, the position taken from the area rule."""
    inv = d / n
    scale = 1.0 / inv
    m = np.zeros((d, n), np.float64)
    for dx in range(d):
        s = math.floor(dx * scale)
        f = float(np.float32((dx + 1) - (s + 1) * inv))
        f = 0.0 if f <= 0 else f - math.floor(f)
        if s < 0:
            s, f = 0, 0.0
        if s >= n - 1:
            s, f = n - 1, 0.0
        m[dx, s] += 1.0 - f
        if f:
            m[dx, s + 1] += f
    return m


def resize_area(img: np.ndarray, dw: int, dh: int) -> np.ndarray:
    h, w = img.shape[:2]
    if (w, h) == (dw, dh):
        return img.astype(np.float64)
    axis = _axis_area if w >= dw and h >= dh else _axis_linear      # one growing axis switches BOTH to the two-tap rule
    return np.einsum("yh,hwc,xw->yxc", axis(h, dh), img.astype(np.float64), axis(w, dw), optimize=True)


def preprocess(im: Image.Image, patch: int, merge: int, max_size: int) -> tuple[np.ndarray, int, int]:
    rows, cols = grid(im.size[0], im.size[1], patch, merge, max_size)
    unit = patch * merge
    x = resize_area(to_rgb(im), cols * unit, rows * unit) / 255.0
    x = (x - np.array(MEAN)) / np.array(STD)
    return x.transpose(2, 0, 1), rows, cols


# ---- encoder (vision_encoder.py) ------------------------------------------------------------------------------------------

class Weights:
    """The BF16 tensors of an official checkpoint folder, read one at a time."""

    def __init__(self, folder):
        self.where = {}
        for f in sorted(Path(folder).glob("*.safetensors")):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                for k, v in json.loads(fh.read(n)).items():
                    if k.startswith(("vision_", "patch_merger", "pre_mm")):
                        self.where[k] = (f, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["shape"], v["dtype"])

    def __call__(self, name, dtype=np.float32):
        f, at, n, shape, dt = self.where[name]
        assert dt == "BF16", (name, dt)
        with open(f, "rb") as fh:
            fh.seek(at)
            raw = np.frombuffer(fh.read(n), dtype="<u2")
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(shape).astype(dtype)


def rms(x, w, eps=1e-5):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rope_angles(nh, nw, head_dim, theta):
    """precompute_freqs_cis_2d: [N, head_dim / 2] angles, the row half first with the even frequencies, then the column half with the odd."""
    freqs = 1.0 / theta ** (np.arange(0, head_dim, 2) / head_dim)
    r, c = np.meshgrid(np.arange(nh), np.arange(nw), indexing="ij")
    return np.concatenate([r.reshape(-1, 1) * freqs[0::2], c.reshape(-1, 1) * freqs[1::2]], axis=1)


def rotate(x, ang):
    """Consecutive pairs (x[2j], x[2j+1]) as complex numbers times exp(i * angle_j).  x: [heads, N, head_dim]."""
    a, b, c, s = x[..., 0::2], x[..., 1::2], np.cos(ang).astype(x.dtype), np.sin(ang).astype(x.dtype)
    out = np.empty_like(x)
    out[..., 0::2] = a * c - b * s
    out[..., 1::2] = a * s + b * c
    return out


def encode(chw, W, cfg, dtype=np.float32, log=None):
    p, H, heads = cfg["patch_size"], cfg["hidden_size"], cfg["num_attention_heads"]
    m, hd = cfg["spatial_merge_size"], H // heads
    nh, nw = chw.shape[1] // p, chw.shape[2] // p
    N = nh * nw
    patches = chw.reshape(3, nh, p, nw, p).transpose(1, 3, 0, 2, 4).reshape(N, 3 * p * p).astype(dtype)
    x = patches @ W("vision_encoder.patch_conv.weight", dtype).reshape(H, -1).T
    x = rms(x, W("vision_encoder.ln_pre.weight", dtype))
    ang = rope_angles(nh, nw, hd, cfg["rope_theta"])
    for i in range(cfg["num_hidden_layers"]):
        L = f"vision_encoder.transformer.layers.{i}."
        n = rms(x, W(L + "attention_norm.weight", dtype))
        q, k, v = ((n @ W(L + f"attention.w{c}.weight", dtype).T).reshape(N, heads, hd).transpose(1, 0, 2) for c in "qkv")
        q, k = rotate(q, ang), rotate(k, ang)
        o = np.empty_like(q)
        for h in range(heads):
            s = q[h] @ k[h].T / dtype(math.sqrt(hd))
            s = np.exp(s - s.max(-1, keepdims=True))
            o[h] = (s / s.sum(-1, keepdims=True)) @ v[h]
        x = x + o.transpose(1, 0, 2).reshape(N, H) @ W(L + "attention.wo.weight", dtype).T
        n = rms(x, W(L + "ffn_norm.weight", dtype))
        g = n @ W(L + "feed_forward.w1.weight", dtype).T
        x = x + (g / (1 + np.exp(-g)) * (n @ W(L + "feed_forward.w3.weight", dtype).T)) @ W(L + "feed_forward.w2.weight", dtype).T
        if log:
            log(f"layer {i}")
    x = rms(x, W("pre_mm_projector_norm.weight", dtype))
    # torch.nn.functional.unfold: channel first, then the place inside the m x m cell
    cells = x.reshape(nh // m, m, nw // m, m, H).transpose(0, 2, 4, 1, 3).reshape(N // (m * m), H * m * m)
    x = cells @ W("patch_merger.merging_layer.weight", dtype).T
    x = x @ W("vision_language_adapter.w_in.weight", dtype).T
    x = 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))       # projector_gelu_tanh_approximate
    return x @ W("vision_language_adapter.w_out.weight", dtype).T


def vision_config(folder):
    c = json.loads((Path(folder) / "params.json").read_text(encoding="utf-8"))["vision_encoder"]
    assert c["projector_gelu_tanh_approximate"] and c["add_pre_mm_projector_layer_norm"] and not c["adapter_bias"], c
    return c


# ---- commands -------------------------------------------------------------------------------------------------------------

def golden(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(image_token_id=10, image_break_token_id=12, image_end_token_id=13, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
               mm_projector_id="patch_merge", spatial_merge_size=2, hidden_size=32, num_channels=3, image_size=140, max_image_size=140, patch_size=14,
               rope_theta=10000.0, add_pre_mm_projector_layer_norm=True, adapter_bias=False, projector_gelu_tanh_approximate=True)
    (out / "params.json").write_text(json.dumps({"dim": 24, "vision_encoder": cfg}), encoding="utf-8")
    H, F, D = 32, 48, 24
    shapes = {"vision_encoder.patch_conv.weight": (H, 3, 14, 14), "vision_encoder.ln_pre.weight": (H,), "pre_mm_projector_norm.weight": (H,),
              "patch_merger.merging_layer.weight": (H, 4 * H), "vision_language_adapter.w_in.weight": (D, H), "vision_language_adapter.w_out.weight": (D, D)}
    for i in range(2):
        L = f"vision_encoder.transformer.layers.{i}."
        shapes |= {L + f"attention.w{c}.weight": (H, H) for c in "qkvo"} | {L + "attention_norm.weight": (H,), L + "ffn_norm.weight": (H,)}
        shapes |= {L + "feed_forward.w1.weight": (F, H), L + "feed_forward.w3.weight": (F, H), L + "feed_forward.w2.weight": (H, F)}
    rng = np.random.default_rng(20261226)
    header, blob = {}, b""
    for name, shape in shapes.items():
        a = 1 + 0.3 * rng.standard_normal(shape) if len(shape) == 1 else rng.standard_normal(shape) * (1.5 / math.sqrt(math.prod(shape[1:])))
        if name.endswith(("wq.weight", "wk.weight")):
            a = a * 2.5                                     # sharp attention: a wrong rotary angle must show
        raw = (a.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
        header[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    h = json.dumps(header).encode()
    (out / "consolidated.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + blob)

    def noise(w, h, c):
        y, x = np.mgrid[0:h, 0:w]
        base = 127 + 90 * np.sin(x[..., None] / 9.0 + np.arange(c)) * np.cos(y[..., None] / 7.0 - np.arange(c))
        return np.clip(base + rng.integers(-30, 31, (h, w, c)), 0, 255).astype(np.uint8)
    rgba = noise(60, 60, 4)
    rgba[:20, :, 3] = 0
    pal = Image.fromarray(noise(70, 40, 3)).quantize(16)
    pal.info["transparency"] = 3
    pics = {"one_token": Image.fromarray(noise(28, 28, 3)), "both_grow": Image.fromarray(noise(50, 90, 3)), "both_shrink": Image.fromarray(noise(301, 173, 3)),
            "exact_half": Image.fromarray(noise(280, 224, 3)), "mixed": Image.fromarray(noise(300, 20, 3)), "half_even": Image.fromarray(noise(280, 57, 3)),
            "same_size": Image.fromarray(noise(56, 84, 3)), "rgba": Image.fromarray(rgba, "RGBA"), "gray": Image.fromarray(noise(77, 33, 1)[..., 0], "L"),
            "palette": pal, "one_pixel": Image.fromarray(noise(1, 1, 3))}
    W, lines = Weights(out), []
    for name, im in pics.items():
        im.save(out / f"{name}.png", **({"transparency": 3} if name == "palette" else {}))
        chw, rows, cols = preprocess(Image.open(out / f"{name}.png"), 14, 2, 140)
        emb = encode(chw, W, cfg, np.float64)
        chw.astype("<f4").tofile(out / f"{name}.chw.f32")
        emb.astype("<f4").tofile(out / f"{name}.emb.f32")
        lines.append(f"{name} {rows} {cols} {D}")
    (out / "cases.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    print("\n".join(lines))


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "golden":
        golden(Path(argv[2]))
    elif cmd == "encode":
        cfg = vision_config(argv[2])
        chw, rows, cols = preprocess(Image.open(argv[3]), cfg["patch_size"], cfg["spatial_merge_size"], cfg["max_image_size"])
        print(f"{rows} x {cols} = {rows * cols} tokens", flush=True)
        emb = encode(chw, Weights(argv[2]), cfg, np.float32, log=lambda s: print(s, end=" ", flush=True))
        emb.astype("<f4").tofile(argv[4] + ".f32")
        Path(argv[4] + ".txt").write_text(f"{rows} {cols} {emb.shape[1]}\n")
        print(f"\nrms {np.sqrt((emb ** 2).mean()):.5f}")
    elif cmd == "compare":
        a = np.fromfile(argv[2], "<f4").reshape(-1, int(argv[4]))
        b = (np.fromfile(argv[3], "<u2").astype(np.uint32) << 16).view(np.float32).reshape(-1, int(argv[4]))
        assert a.shape == b.shape, (a.shape, b.shape)
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        print(f"{len(a)} tokens: relative error {np.linalg.norm(a - b) / np.linalg.norm(a):.2e}, worst token cosine {cos.min():.6f}")
    elif cmd == "check-resize":
        import cv2
        rng, worst = np.random.default_rng(1), 0.0
        for w, h, dw, dh in [(301, 173, 140, 84), (280, 224, 140, 112), (50, 90, 56, 112), (300, 20, 140, 28), (280, 57, 140, 28), (1920, 1080, 1540, 868),
                             (28, 28, 28, 28), (56, 50, 56, 56), (1, 1, 28, 28), (1541, 900, 1540, 924), (4000, 3000, 1540, 1176)]:
            a = rng.integers(0, 256, (h, w, 3)).astype(np.float32)
            worst = max(worst, d := float(np.abs(cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA) - resize_area(a, dw, dh)).max()))
            print(f"{w}x{h} -> {dw}x{dh}: max difference {d:.2e} of 255")
        assert worst < 0.01, worst
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
