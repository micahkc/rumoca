#!/usr/bin/env python3
"""Score the temporal resolve on a world whose bodies move, against a supersampled reference.

Usage: motion.py SCENE [--frames 90,357] [--rate R] [--set name=value ...] [--tag T]
Reports PSNR over the whole image and over the pixels near moving bodies, which is where
history can be wrong. Everything is compared through the fixed display curve of temporal.py.
"""
import argparse, json, subprocess, sys, os
import numpy as np
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target/release/rumoca-render")
W, H, SS = 1280, 720, 4

def render(scene, frames, start=0, size=None, show="resolved", **scene_values):
    raw = os.path.join(ROOT, "out/motion.f32")
    cmd = [BIN, "--frame", os.path.join(ROOT, f"scenes/{scene}.frame.toml"), "--kernels", os.path.join(ROOT, "out/kernels"),
           "--frames", str(frames), "--start-index", str(start), "--show", show, "--raw", raw]
    if size:
        cmd += ["--size", f"{size[0]}x{size[1]}"]
    for name, value in scene_values.items():
        cmd += ["--set", f"{name}={value}"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0 or "frame_ms" not in out.stdout:
        sys.exit(out.stderr[-2000:])
    stats = json.loads(out.stdout.strip().splitlines()[-1])
    names = show.split(",")
    images = []
    for name in names:
        file = raw if len(names) == 1 else f"{raw}.{name}"
        images.append(np.fromfile(file, dtype=np.float32))
    return images, stats

def shown(x):
    x = np.maximum(x, 0)
    return (x / (1 + x)) ** (1 / 2.2)

def psnr(a, b, mask=None):
    error = (shown(a) - shown(b)) ** 2
    if mask is not None:
        error = error[mask]
    return float(-10 * np.log10(np.mean(error) + 1e-20))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--frames", default="90,357", help="frame indices to score, at 60 frames per second of trace time")
    ap.add_argument("--rate", type=float, default=0.0, help="orbit azimuth per frame")
    ap.add_argument("--history", type=int, default=48, help="frames rendered before the scored one")
    ap.add_argument("--set", action="append", default=[], help="scene value for the tuned cases, name=value")
    ap.add_argument("--tag", default="")
    ap.add_argument("--quick", action="store_true", help="only the native and 50% temporal cases")
    a = ap.parse_args()
    extra = dict(item.split("=", 1) for item in a.set)
    tuned = dict(sigma=0.47, clampWidth=1.25, blend=0.1, blendMoving=0.5, orbitRate=a.rate, **extra)
    point = dict(jitterScale=0, blend=1, blendMoving=1, sigma=0.05, orbitRate=a.rate)
    rows = []
    for last in (int(f) for f in a.frames.split(",")):
        (big, moved), stats = render(a.scene, 2, start=last - 1, size=(W * SS, H * SS), show="resolved,gMoved", **point)
        reference = big.reshape(H, SS, W, SS, 4)[..., :3].mean(axis=(1, 3))
        moving = np.abs(moved.reshape(H, SS, W, SS, 4)[..., :3]).max(axis=(1, 3, 4)) > 1e-7
        del big, moved
        # Where a body is, and where it was a moment ago.
        near = ndimage.binary_dilation(moving, iterations=12)
        cases = [("native, one sample per pixel", a.scene, point),
                 ("native, world assumed static", a.scene + "_assumed_static", tuned),
                 ("native + temporal resolve", a.scene, tuned),
                 ("50%, world assumed static", a.scene + "_50_assumed_static", tuned),
                 ("50% + temporal resolve", a.scene + "_50", tuned)]
        if a.quick:
            cases = [cases[2], cases[4]]
        first = max(0, last - a.history)
        for name, scene, values in cases:
            (image,), stats = render(scene, last - first + 1, start=first, **values)
            image = image.reshape(H, W, 4)[..., :3]
            rows.append(dict(frame=last, case=name, psnr_db=round(psnr(image, reference), 2),
                             psnr_moving_db=round(psnr(image, reference, near), 2), moving_share=round(float(near.mean()), 4),
                             frame_ms=stats["frame_ms"]))
            r = rows[-1]
            print(f"frame {last:4d} {name:30s} all {r['psnr_db']:6.2f} dB  near moving bodies {r['psnr_moving_db']:6.2f} dB "
                  f"({100 * r['moving_share']:.1f}% of pixels)  {r['frame_ms']:.3f} ms", flush=True)
    json.dump(rows, open(os.path.join(ROOT, f"out/motion_{a.scene}{a.tag}.json"), "w"), indent=1)

main()
