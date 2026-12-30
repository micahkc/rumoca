#!/usr/bin/env python3
"""Crops around a moving body: world assumed static, the temporal resolve, the reference.

Usage: compare_motion.py SCENE FRAME X Y [SIZE]   ->  out/compare_SCENE_FRAME.png  (4x nearest-neighbor)
"""
import sys, os, importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location("m", os.path.join(os.path.dirname(os.path.abspath(__file__)), "motion.py"))
m = {"__file__": spec.origin}
exec(compile(open(spec.origin).read().replace("\nmain()\n", "\n"), spec.origin, "exec"), m)
scene, last, x, y = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
size = int(sys.argv[5]) if len(sys.argv) > 5 else 96
W, H, SS = m["W"], m["H"], m["SS"]
tuned = dict(sigma=0.47, clampWidth=1.25, blend=0.1, blendMoving=0.5)
point = dict(jitterScale=0, blend=1, blendMoving=1, sigma=0.05)
(big,), _ = m["render"](scene, 2, start=last - 1, size=(W * SS, H * SS), **point)
panels = [big.reshape(H, SS, W, SS, 4)[..., :3].mean(axis=(1, 3))]
for name in (scene + "_50_assumed_static", scene + "_50", scene):
    (image,), _ = m["render"](name, 49, start=last - 48, **tuned)
    panels.insert(len(panels) - 1, image.reshape(H, W, 4)[..., :3])
crops = [np.repeat(np.repeat(m["shown"](p[y:y + size, x:x + size]), 4, axis=0), 4, axis=1) for p in panels]
gap = np.ones((size * 4, 8, 3))
strip = np.concatenate([part for crop in crops for part in (crop, gap)][:-1], axis=1)
import struct, zlib
def png(path, rgb):
    data = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    raw = b"".join(b"\x00" + row.tobytes() for row in data)
    chunk = lambda kind, body: struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", data.shape[1], data.shape[0], 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
out = os.path.join(m["ROOT"], f"out/compare_{scene}_{last}.png")
png(out, strip)
print(out, "panels: 50% world assumed static | 50% temporal | native temporal | reference")
