#!/usr/bin/env python3
"""Score the temporal resolve against a 16-sample-per-pixel supersampled reference.

Usage: temporal.py SCENE [--sigma S] [--clamp C] [--blend B] [--frames N] [--rate R]
Everything is compared in scene-linear radiance mapped through one fixed display curve.
"""
import argparse, json, subprocess, sys, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target/release/rumoca-render")
W, H, SS = 1280, 720, 4

def render(scene, frames, start=0, size=None, **scene_values):
    raw = os.path.join(ROOT, "out/temporal.f32")
    cmd = [BIN, "--frame", os.path.join(ROOT, f"scenes/{scene}.frame.toml"), "--kernels", os.path.join(ROOT, "out/kernels"),
           "--frames", str(frames), "--start-index", str(start), "--show", "resolved", "--raw", raw]
    if size:
        cmd += ["--size", f"{size[0]}x{size[1]}"]
    for name, value in scene_values.items():
        cmd += ["--set", f"{name}={value}"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0 or "frame_ms" not in out.stdout:
        sys.exit(out.stderr[-2000:])
    stats = json.loads(out.stdout.strip().splitlines()[-1])
    image = np.fromfile(raw, dtype=np.float32).reshape(stats["height"], stats["width"], 4)[..., :3]
    return image, stats["frame_ms"]

def shown(x):
    x = np.maximum(x, 0)
    return (x / (1 + x)) ** (1 / 2.2)

def psnr(a, b):
    return float(-10 * np.log10(np.mean((shown(a) - shown(b)) ** 2) + 1e-20))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--sigma", type=float, default=0.47)
    ap.add_argument("--clamp", type=float, default=1.25)
    ap.add_argument("--blend", type=float, default=0.1)
    ap.add_argument("--blend-moving", type=float, default=0.5)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--rate", type=float, default=0.002, help="orbit azimuth per frame in the motion test")
    ap.add_argument("--save", help="write comparison crops to this .npz")
    a = ap.parse_args()
    tuned = dict(sigma=a.sigma, clampWidth=a.clamp, blend=a.blend, blendMoving=a.blend_moving)
    point = dict(jitterScale=0, blend=1, blendMoving=1, sigma=0.05)
    rows = []
    for label, rate in (("still", 0.0), ("moving", a.rate)):
        last = a.frames - 1
        big, _ = render(a.scene, 1, start=last, size=(W * SS, H * SS), orbitRate=rate, **point)
        reference = big.reshape(H, SS, W, SS, 3).mean(axis=(1, 3))
        cases = [
            ("native, one sample per pixel", a.scene, point),
            ("native + temporal resolve", a.scene, tuned),
            ("67% spatial only", a.scene + "_67", dict(jitterScale=0, blend=1, blendMoving=1, sigma=0.47)),
            ("67% + temporal resolve", a.scene + "_67", tuned),
            ("50% spatial only", a.scene + "_50", dict(jitterScale=0, blend=1, blendMoving=1, sigma=0.47)),
            ("50% + temporal resolve", a.scene + "_50", tuned),
        ]
        for name, scene, values in cases:
            image, ms = render(scene, a.frames, orbitRate=rate, **values)
            rows.append((label, name, psnr(image, reference), ms))
            print(f"{label:7s} {name:30s} {rows[-1][2]:6.2f} dB  {ms:7.3f} ms", flush=True)
    json.dump([dict(motion=m, case=c, psnr_db=round(p, 2), frame_ms=ms) for m, c, p, ms in rows],
              open(os.path.join(ROOT, f"out/temporal_{a.scene}.json"), "w"), indent=1)

main()
