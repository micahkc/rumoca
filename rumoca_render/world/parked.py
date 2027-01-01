#!/usr/bin/env python3
"""What is parked on a patch: the aircraft its photograph shows, as places to stand models on.

    world/parked.py scenes/purdue_apron.world.toml [--look overlay.jpg]

A parked aircraft is white paint in the shape of a cross on pavement. Each one found gives a
place, a heading, and a span; the model of the nearest size (world/aircraft_mesh.py) is set
there, and the photograph under it is marked to be painted over with the pavement around it, so
that the model does not stand on a picture of itself. Writes to out/world/<name>/:

  parked_<kind>.places   a row per aircraft for a renderer's scatter (position, attitude, scale, tint)
  parked.json            what was found
  parked.npz             for each, a window of the photograph and the texels in it to paint over
"""
import argparse
import json
import os
import sys
import tomllib

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

parser = argparse.ArgumentParser()
parser.add_argument("world")
parser.add_argument("--look", default="", help="write a picture of what was found over the photograph")
parser.add_argument("--models", default="", help="folder of world/aircraft_mesh.py's output")
args = parser.parse_args()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config = tomllib.load(open(args.world, "rb"))
folder = os.path.join(ROOT, "out", "world", config["name"])
x0, y0, x1, y1 = config["patch"]["bounds"]
kinds = json.load(open(os.path.join(args.models or os.path.join(ROOT, "out", "world", "aircraft"), "aircraft.json")))
photo = np.load(os.path.join(folder, "photo.npy"), mmap_mode="r")            # north row first
texel = (x1 - x0) / photo.shape[1]
bare = np.load(os.path.join(folder, "bare.npy"))                             # south row first
stand = json.load(open(os.path.join(folder, "stand.json")))
disc = lambda metres, step: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(metres / step)) + 1,) * 2)


def white_of(image, around):
    """Texels of white paint: bright, without color, and brighter than the ground about them."""
    low, high = image.min(2).astype(np.int16), image.max(2).astype(np.int16)
    grey = image.mean(2)
    return ((low > 205) & (high - low < 34) & (grey > around + 22)).astype(np.uint8)


# --- candidates, at 20 cm ----------------------------------------------------------------------------
COARSE = 2
small = np.ascontiguousarray(photo[::COARSE, ::COARSE])
step = texel * COARSE
grey = small.mean(2).astype(np.float32)
white = white_of(small, cv2.blur(grey, (151, 151)))
roofs = np.zeros(white.shape, np.uint8)
for b in stand["buildings"]:
    for x in b["boxes"]:
        along, across = np.array([np.cos(x["turn"]), np.sin(x["turn"])]), np.array([-np.sin(x["turn"]), np.cos(x["turn"])])
        corners = [np.array([x["east"], x["north"]]) + sa * (x["half"][0] + 2.5) * along + sb * (x["half"][1] + 2.5) * across for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        cv2.fillPoly(roofs, [np.array([[(c[0] - x0) / step, (y1 - c[1]) / step] for c in corners]).astype(np.int32)], 1)
white = cv2.morphologyEx(white & (1 - roofs), cv2.MORPH_CLOSE, disc(0.6, step))
count, labels, stats, centers = cv2.connectedComponentsWithStats(white, connectivity=8)
candidates = [(x0 + centers[i][0] * step, y1 - centers[i][1] * step) for i in range(1, count)
              if 7 < stats[i, 4] * step * step < 140 and 5 < max(stats[i, 2], stats[i, 3]) * step < 34]

# --- each one, at the photograph's own 10 cm ----------------------------------------------------------
HALF = 17.0                                    # of the window looked at, m
found, windows = [], []
for east, north in candidates:
    c, r = int((east - x0) / texel), int((y1 - north) / texel)
    n = int(HALF / texel)
    r0, r1, c0, c1 = max(0, r - n), min(photo.shape[0], r + n), max(0, c - n), min(photo.shape[1], c + n)
    window = np.array(photo[r0:r1, c0:c1])
    level = window.mean(2).astype(np.float32)
    ground = float(np.median(level))
    mask = cv2.morphologyEx(white_of(window, ground), cv2.MORPH_CLOSE, disc(0.5, texel))
    k, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    own = lab[min(r - r0, lab.shape[0] - 1), min(c - c0, lab.shape[1] - 1)]
    if own == 0:
        # The middle may fall on a dark canopy: take the largest piece close to it.
        near = [(st[i, 4], i) for i in range(1, k) if abs(st[i, 0] + st[i, 2] / 2 - (c - c0)) < 3 / texel and abs(st[i, 1] + st[i, 3] / 2 - (r - r0)) < 3 / texel]
        if not near:
            continue
        own = max(near)[1]
    rows, cols = np.nonzero(lab == own)
    # East and north of each white texel, from the window's middle.
    p = np.stack([(cols + c0 + 0.5) * texel + x0, y1 - (rows + r0 + 0.5) * texel], -1)
    middle = p.mean(0)
    q = p - middle
    # An aircraft is the same on both sides of its body: the body lies along the line that the
    # paint, mirrored across it, falls back on itself best. (The wing's line comes second: nose
    # and tail are not alike.)
    size = 0.4

    def mirrored(angle):
        body = np.array([np.cos(angle), np.sin(angle)])
        wing = np.array([-body[1], body[0]])
        cells = set(zip(np.round((q @ wing) / size).astype(int), np.round((q @ body) / size).astype(int)))
        return len(cells & {(-a, b) for a, b in cells}) / max(1, len(cells))
    coarse = max(np.radians(np.arange(0, 180, 4)), key=mirrored)
    angle = max(coarse + np.radians(np.arange(-3, 4)), key=mirrored)
    mirror = mirrored(angle)
    body = np.array([np.cos(angle), np.sin(angle)])
    wing = np.array([-body[1], body[0]])
    u, v = q @ wing, q @ body
    span = float(np.percentile(u, 99.5) - np.percentile(u, 0.5))
    # Along the body, how wide the paint is: widest at the wing.
    bins = np.round(v / 0.2).astype(int)
    order = np.unique(bins)
    wide = np.array([np.ptp(u[bins == b]) for b in order])
    at_wing = order[wide > 0.62 * wide.max()] * 0.2
    wing_v = float(0.5 * (at_wing.min() + at_wing.max()))
    chord = float(at_wing.max() - at_wing.min())
    ahead, behind = float(v.max() - wing_v), float(wing_v - v.min())
    # The tail reaches farther from the wing than the nose does.
    if ahead > behind:
        body, ahead, behind = -body, behind, ahead
        wing_v = -wing_v
    length = ahead + behind
    area = len(p) * texel * texel
    ok = mirror > 0.6 and 6.8 < span < 24 and 5.0 < length < 1.05 * span and 0.10 < area / (span * length) < 0.62 and 0.6 < chord < 5.5 and behind > 1.3 * chord and span > 2.5 * chord
    if os.environ.get("PARKED_DEBUG"):
        print(f"({middle[0]:7.1f}, {middle[1]:7.1f}) span {span:5.1f} length {length:5.1f} chord {chord:4.1f} mirror {mirror:.2f} fill {area / (span * length):.2f} {'kept' if ok else 'dropped'}")
    if not ok:
        continue
    center = middle + wing_v * body
    if any(np.hypot(center[0] - f["east"], center[1] - f["north"]) < 4 for f in found):
        continue
    # Ground height under it.
    gx, gy = (center[0] - x0) / (x1 - x0) * (bare.shape[1] - 1), (center[1] - y0) / (y1 - y0) * (bare.shape[0] - 1)
    up = float(bare[int(np.clip(round(gy), 0, bare.shape[0] - 1)), int(np.clip(round(gx), 0, bare.shape[1] - 1))])
    found.append({"east": float(center[0]), "north": float(center[1]), "up": up, "heading": float(np.arctan2(body[1], body[0])), "span": span, "length": length})
    # What to paint over: the paint, the dark parts among it (glazing, cowl, propeller), and the shadow beside it.
    paint = cv2.dilate((lab == own).astype(np.uint8), disc(0.5, texel))
    reach = cv2.dilate(paint, disc(2.6 if span < 13.5 else 4.5, texel))
    dark = ((level < 0.80 * ground) & (reach > 0)).astype(np.uint8)
    cover = cv2.dilate(cv2.morphologyEx(paint | dark, cv2.MORPH_CLOSE, disc(0.4, texel)), disc(0.35, texel))
    windows.append((r0, c0, cover))

# --- places -------------------------------------------------------------------------------------------
rng = np.random.default_rng(7)
places = {kind: [] for kind in kinds}
singles = [k for k in kinds if k.startswith("trainer_")]
for index, f in enumerate(found):
    if f["span"] >= 13.5:
        kind = "twin"
    elif rng.random() < 0.10:
        kind = "highwing"
    else:
        # Most of a flying school's line wears one livery.
        kind = singles[0] if rng.random() < 0.6 else singles[int(rng.integers(1, len(singles)))]
    # A wing painted dark at its tips shows less than its span: such a one is taken to be of the usual size.
    scale = float(np.clip(f["span"] / kinds[kind]["span"], 0.84, 1.18)) if f["span"] > 9.3 else 1.0
    f["kind"], f["scale"] = kind, scale
    q = (np.cos(f["heading"] / 2), 0.0, 0.0, np.sin(f["heading"] / 2))
    places[kind].append([f["east"], f["north"], f["up"], *q, scale, scale, scale, 1.0, 1.0, 1.0, 1.0])
for kind, rows_of in places.items():
    np.array(rows_of, np.float32).reshape(-1, 14).tofile(os.path.join(folder, f"parked_{kind}.places"))
json.dump({"aircraft": found}, open(os.path.join(folder, "parked.json"), "w"), indent=1)
np.savez_compressed(os.path.join(folder, "parked.npz"), corners=np.array([(r, c) for r, c, _ in windows], np.int64).reshape(-1, 2),
                    **{f"cover{i}": cover for i, (_, _, cover) in enumerate(windows)})
spans = np.array([f["span"] for f in found])
print(f"parked aircraft: {len(found)} of {len(candidates)} white shapes; " + ", ".join(f"{k} {len(v)}" for k, v in places.items() if v)
      + (f"; spans {spans.min():.1f} to {spans.max():.1f} m" if len(found) else ""))

if args.look:
    k = 4
    picture = np.ascontiguousarray(photo[::k, ::k, ::-1]).copy()
    at = lambda e, n: (int((e - x0) / texel / k), int((y1 - n) / texel / k))
    for f in found:
        nose = np.array([np.cos(f["heading"]), np.sin(f["heading"])])
        left = np.array([-nose[1], nose[0]])
        c = np.array([f["east"], f["north"]])
        cv2.line(picture, at(*(c - 0.5 * f["span"] * left)), at(*(c + 0.5 * f["span"] * left)), (0, 0, 255), 2)
        cv2.arrowedLine(picture, at(*(c - 4.0 * nose)), at(*(c + 3.0 * nose)), (0, 200, 255), 2, tipLength=0.3)
    cv2.imwrite(args.look, picture, [cv2.IMWRITE_JPEG_QUALITY, 85])
