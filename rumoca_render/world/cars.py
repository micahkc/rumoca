#!/usr/bin/env python3
"""Cars standing on the pavement of a photographed place: where they are, which way they point and
what color they are, for models to be set there.

    world/cars.py scenes/purdue_apron.world.toml [--look overlay.jpg]

A car on pavement is something that is not pavement and has a shadow. Pavement is what is without
color; its tone is taken from around each place. What is brighter than that, or colored, is a
car's paint; what is much darker is shadow or a dark car. Joined, the two make a shape that is the
car and its shadow, and the shadow's part is known: it lies the way shadows fell that day, as far
as a car is high. Taken off, what is left is a car, or a rank of them parked side by side: a rank
is as deep as a car is long, and is filled a car's width at a time. A car the pavement's own color
shows only its shadow, and is taken for a car where it stands among cars that were seen.

It finds about two cars in three, and takes a few things for cars that are not (a tank in a yard,
a dark patch by a railway): each found is painted out of the photograph and a model set there, so
what it misses stays a picture of a car, as it was.

Writes, beside the photograph:

  cars_<kind>.places   a row per car for a renderer's scatter (position, attitude, scale, tint)
  cars.json            what was found
  cars.npz             windows of the photograph and the texels in them to paint over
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
parser.add_argument("--models", default="", help="folder of world/car_mesh.py's output")
args = parser.parse_args()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config = tomllib.load(open(args.world, "rb"))
folder = os.path.join(ROOT, "out", "world", config["name"])
x0, y0, x1, y1 = config["patch"]["bounds"]
kinds = json.load(open(os.path.join(args.models or os.path.join(ROOT, "out", "world", "cars"), "cars.json")))
photo = np.load(os.path.join(folder, "photo.npy"), mmap_mode="r")            # north row first
bare = np.load(os.path.join(folder, "bare.npy"))                             # south row first
stand = json.load(open(os.path.join(folder, "stand.json")))
sun = np.array(json.load(open(os.path.join(folder, "sun.json")))["toward_sun"])

COARSE = 2
APART = 0.14                                   # how far from the pavement's tone something that is not pavement is, at least
step = (x1 - x0) / photo.shape[1] * COARSE                                   # 20 cm
small = np.ascontiguousarray(photo[::COARSE, ::COARSE])
rows, columns = small.shape[:2]
disc = lambda metres: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(metres / step)) + 1,) * 2)
box = lambda field, metres: cv2.blur(field, (int(metres / step) | 1,) * 2)
to_cell = lambda east, north: ((east - x0) / step, (y1 - north) / step)

# --- pavement, and what stands out from it -------------------------------------------------------------
grey = small.mean(2).astype(np.float32)
low, high = small.min(2).astype(np.float32), small.max(2).astype(np.float32)
color = (high - low) / np.maximum(high, 1)
neutral = color < 0.10
paved = box(neutral.astype(np.float32), 6.0) > 0.5
# The pavement's tone: the mean of what is neutral, then of what is neutral and near that mean.
weight = neutral.astype(np.float32)
for _ in range(3):
    tone = box(grey * weight, 12.0) / np.maximum(box(weight, 12.0), 1e-3)
    weight = (neutral & (np.abs(grey - tone) < 0.16 * tone)).astype(np.float32)
relative = grey / np.maximum(tone, 1)
bright = (paved & (relative > 1.0 + APART)).astype(np.uint8)
tinted = (paved & (color > 0.22) & (high - low > 28)).astype(np.uint8)
dark = (paved & (relative < 0.72)).astype(np.uint8)
# Curbs, walks and islands of concrete are brighter than asphalt too, and longer than any car, or
# than a car on each side of an island: whatever a straight line 15 m long fits inside.
half = cv2.resize(bright, (columns // 2, rows // 2), interpolation=cv2.INTER_AREA)
straight = np.zeros_like(half)
length = int(15.0 / (2 * step)) | 1
for angle in np.arange(0, 180, 6):
    line = np.zeros((length, length), np.uint8)
    c, d = length // 2, 0.5 * length * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    cv2.line(line, (int(round(c - d[0])), int(round(c - d[1]))), (int(round(c + d[0])), int(round(c + d[1]))), 1, 1)
    straight |= cv2.morphologyEx(half, cv2.MORPH_OPEN, line)
long = cv2.dilate(cv2.resize(straight, (columns, rows), interpolation=cv2.INTER_NEAREST), disc(0.6)) & cv2.dilate(bright, disc(0.2))
paint = cv2.morphologyEx((bright & (1 - long)) | tinted, cv2.MORPH_OPEN, disc(0.4))
# Whatever is not the pavement's tone, painted lines left out: they are thin.
apart = (paved & (np.abs(relative - 1) > APART)).astype(np.uint8) | tinted
apart = cv2.morphologyEx(apart & (1 - long), cv2.MORPH_OPEN, disc(0.4))

# Not looked at: roofs, the shade of buildings, parked aircraft.
closed = np.zeros((rows, columns), np.uint8)
for b in stand["buildings"]:
    for x in b["boxes"]:
        along, across = np.array([np.cos(x["turn"]), np.sin(x["turn"])]), np.array([-np.sin(x["turn"]), np.cos(x["turn"])])
        corners = [np.array([x["east"], x["north"]]) + sa * (x["half"][0] + 0.8) * along + sb * (x["half"][1] + 0.8) * across for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        cv2.fillPoly(closed, [np.array([to_cell(*c) for c in corners]).astype(np.int32)], 1)
shade = cv2.imread(os.path.join(folder, "shade.png"), cv2.IMREAD_GRAYSCALE)
if shade is not None:
    closed |= (cv2.dilate(cv2.resize(shade, (columns, rows), interpolation=cv2.INTER_AREA), disc(0.6)) > 60).astype(np.uint8)
parked = os.path.join(folder, "parked.npz")
if os.path.exists(parked):
    marked = np.load(parked)
    for index, (r0, c0) in enumerate(marked["corners"]):
        cover = marked[f"cover{index}"][::COARSE, ::COARSE]
        r, c = r0 // COARSE, c0 // COARSE
        part = closed[r:r + cover.shape[0], c:c + cover.shape[1]]
        part |= cv2.dilate(cover, disc(2.0))[:part.shape[0], :part.shape[1]]
paint &= 1 - closed
dark &= 1 - closed
apart &= 1 - closed

# --- a car and its shadow, and the car alone ---------------------------------------------------------
# Shadows fell away from the sun, as long as a car is high times this.
away = -sun[:2] / np.hypot(*sun[:2])
SHADOW = 1.45 * np.hypot(*sun[:2]) / sun[2] * 0.9                 # m: a little short of a car's shadow, to keep all of the car
n = int(np.ceil(SHADOW / step))
segment = np.zeros((2 * n + 1, 2 * n + 1), np.uint8)
cv2.line(segment, (n, n), (int(round(n + away[0] * SHADOW / step)), int(round(n - away[1] * SHADOW / step))), 1, 1)
cast = cv2.flip(segment, -1)                                      # dilating by this sweeps a shape along its shadow

rng = np.random.default_rng(11)
found, covers, outlines = [], [], []


def overlap(a, b):
    """Whether two rectangles (4, 2) overlap by more than a hand's width: no line along a side of either parts them."""
    if np.hypot(*(a.mean(0) - b.mean(0))) > 8.0:
        return False
    for shape in (a, b):
        for k in range(2):
            along = shape[k + 1] - shape[k]
            along = along / max(np.hypot(*along), 1e-9)
            pa, pb = a @ along, b @ along
            if pa.max() - 0.12 < pb.min() or pb.max() - 0.12 < pa.min():
                return False
    return True


def typical_run(mask):
    """How far, in metres, a row of the mask usually runs unbroken: the median over its cells."""
    change = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    lengths = np.nonzero(change == -1)[1] - np.nonzero(change == 1)[1]
    return float(np.median(np.repeat(lengths, lengths))) * step if len(lengths) else 0.0


CAR_CELLS, PITCH_CELLS = int(round(1.6 / step)), int(round(3.0 / step))    # a car's width, and from one car to the next in a rank
rough = np.sqrt(np.maximum(box(grey * grey, 1.0) - box(grey, 1.0) ** 2, 0))
skipped = {"size": 0, "shape": 0, "no shadow": 0, "smooth": 0}
taken = np.zeros((rows, columns), np.uint8)
# Which way a car park is laid out: the direction its lines and its cars' edges agree on, the same
# every quarter turn.
gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
strength, angle = (gx * gx + gy * gy) * paved, np.arctan2(gy, gx)
agree = (box(strength * np.sin(4 * angle), 24.0), box(strength * np.cos(4 * angle), 24.0))
lay = np.arctan2(*agree) / 4
laid = np.hypot(*agree) / np.maximum(box(strength, 24.0), 1e-6)       # 1 where every edge agrees, 0 where none do
del agree
del gx, gy, strength, angle
LENGTH, WIDTH = 4.6, 1.85                       # a car, m
PAINT = 0.62 / 0.90                             # the photograph's gain (the frame's photoGain) over the models' white
# The shadow's reach, in cells (x east, y south).
reach_cells = np.array([away[0], -away[1]]) * SHADOW / step
passed = []
for stage in ("seen", "by shadow"):
  # First the cars that are seen themselves; then those seen only by their shadows, which count where
  # they stand among the first: a dark patch alone on gravel is not a car.
  anchors = np.array([[f["east"], f["north"]] for f in found]).reshape(-1, 2)
  # A car and its shadow together, which is what stands apart from the pavement: a pale car's paint may
  # not, but its shadow and the dark round its edges do.
  whole = cv2.morphologyEx(apart & (1 - taken), cv2.MORPH_CLOSE, disc(0.5))
  count, labels, stats, centers = cv2.connectedComponentsWithStats(whole, connectivity=8)
  for i in range(1, count):
      area = stats[i, cv2.CC_STAT_AREA] * step * step
      if not 1.6 < area < 900.0:
          continue
      c0, r0, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
      mine = (labels[r0:r0 + h, c0:c0 + w] == i).astype(np.uint8)
      # A car casts a shadow, and paint on the pavement does not. The shadow is the far edge of what was
      # found, or lies beyond it, or is all that was found: a car the pavement's own color, seen by its shadow.
      beyond = cv2.warpAffine(mine, np.array([[1.0, 0, -reach_cells[0] * 0.5], [0, 1.0, -reach_cells[1] * 0.5]]), (w, h), flags=cv2.INTER_NEAREST)
      edge = dark[r0:r0 + h, c0:c0 + w][(mine > 0) & (beyond == 0)]
      shadowed = len(edge) > 0 and edge.mean() >= 0.45
      inside = float(dark[r0:r0 + h, c0:c0 + w][mine > 0].mean())
      slots, seen_by_shadow = None, False
      if area < 7.5 and inside >= 0.7:
          if stage == "seen":
              continue
          toward = -reach_cells / np.hypot(*reach_cells)
          points = cv2.findNonZero(mine).reshape(-1, 2) + [c0, r0]
          depth = (np.ptp(points @ toward) + 1) * step
          width = (np.ptp(points @ np.array([-toward[1], toward[0]])) + 1) * step
          if depth > 3.2 or not (1.3 <= width <= 6.0):
              continue
          lengthwise = width <= 3.0
          axis = toward if lengthwise else np.array([-toward[1], toward[0]])
          row, column = int(centers[i][1]), int(centers[i][0])
          if laid[row, column] >= 0.30:
              # Square with the car park, if that is near.
              for quarter in range(4):
                  way = np.array([np.cos(lay[row, column] + quarter * np.pi / 2), np.sin(lay[row, column] + quarter * np.pi / 2)])
                  if way @ axis > np.cos(np.radians(28)):
                      axis = way
          middle = np.array(centers[i]) + toward * (depth / 2 + (LENGTH if lengthwise else WIDTH) / 2 + 0.1) / step
          if len(anchors) == 0 or np.hypot(x0 + middle[0] * step - anchors[:, 0], y1 - middle[1] * step - anchors[:, 1]).min() > 9.0:
              continue
          slots, seen_by_shadow = [(middle, axis, LENGTH, WIDTH)], True
      elif area < 5.0 or stage != "seen":
          continue
      elif not shadowed:
          a0, b0 = max(0, r0 - n), max(0, c0 - n)
          a1, b1 = min(rows, r0 + h + n), min(columns, c0 + w + n)
          near = (labels[a0:a1, b0:b1] == i).astype(np.uint8)
          past = cv2.dilate(near, cast, anchor=(n, n)) & (1 - near)
          there = dark[a0:a1, b0:b1][past > 0]
          if (len(there) == 0 or there.mean() < 0.35) and inside < 0.2:
              skipped["no shadow"] += 1; passed.append(("no shadow", c0, r0, w, h))
              continue
      if slots is None:
          # Which way it lies: where a car park's lines agree, that way; a car alone shows it itself.
          row, column = int(centers[i][1]), int(centers[i][0])
          turn = float(lay[row, column])
          if laid[row, column] < 0.30 and area < 30.0:
              points = (cv2.findNonZero(mine).reshape(-1, 2) + [c0, r0]).astype(np.float32)
              (_, (wide, high), tilt) = cv2.minAreaRect(points)
              turn = np.radians(tilt if wide >= high else tilt + 90.0)
          a_axis, b_axis = np.array([np.cos(turn), np.sin(turn)]), np.array([-np.sin(turn), np.cos(turn)])
          # The same, turned to lie square: columns along the first direction, rows along the second.
          size = int(np.hypot(w, h)) + 6
          origin = np.array([centers[i][0] - c0, centers[i][1] - r0]) - size / 2 * (a_axis + b_axis)
          square = cv2.warpAffine(mine, np.array([[a_axis[0], b_axis[0], origin[0]], [a_axis[1], b_axis[1], origin[1]]]), (size, size),
                                  flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
          if 2 * cv2.distanceTransform(square, cv2.DIST_L2, 3).max() * step > 14.5:
              skipped["size"] += 1; passed.append(("size", c0, r0, w, h))                      # as deep as three cars: a roof, a yard, a pond
              continue
          # Without the shadow: where it fills its box, the box less the shadow's reach on the far sides; where
          # it does not (a rank with a gap, two ranks meeting), each part of it less the shadow.
          shift = np.array([reach_cells @ a_axis, reach_cells @ b_axis])
          columns_in, rows_in = np.flatnonzero(square.any(0)), np.flatnonzero(square.any(1))
          u0, u1, v0, v1 = columns_in[0], columns_in[-1] + 1, rows_in[0], rows_in[-1] + 1
          if not shadowed:
              pass
          elif square.sum() >= 0.60 * (u1 - u0) * (v1 - v0):
              u0, u1 = (u0, u1 - shift[0]) if shift[0] > 0 else (u0 - shift[0], u1)
              v0, v1 = (v0, v1 - shift[1]) if shift[1] > 0 else (v0 - shift[1], v1)
              square[:] = 0
              square[int(round(v0)):int(round(v1)), int(round(u0)):int(round(u1))] = 1
          else:
              m = int(np.ceil(np.abs(shift).max())) + 1
              line = np.zeros((2 * m + 1, 2 * m + 1), np.uint8)
              cv2.line(line, (m, m), (int(round(m + shift[0])), int(round(m + shift[1]))), 1, 1)
              square = cv2.morphologyEx(cv2.erode(square, line, anchor=(m, m)), cv2.MORPH_OPEN, disc(0.5))
          if not square.any():
              skipped["shape"] += 1; passed.append(("shape", c0, r0, w, h))
              continue
          through = [typical_run(square), typical_run(square.T)]
          # Cars side by side make a rank a car's length deep, and stand across it; something a car's width deep is
          # a car, or cars nose to tail, lying along it.
          thin = min(through) < 3.2
          along_first = (through[0] >= through[1]) if thin else (through[0] < through[1])
          work = square.T if along_first else square             # rows: along the cars; columns: along the rank
          used = np.zeros_like(work)
          slots = []
          for x in range(work.shape[1] - CAR_CELLS + 1):
              share = (work[:, x:x + CAR_CELLS] & (1 - used[:, x:x + CAR_CELLS])).mean(1)
              edges = np.flatnonzero(np.diff(np.concatenate([[0], (share >= 0.75).astype(np.int8), [0]])))
              for start, end in zip(edges[::2], edges[1::2]):
                  room = (end - start) * step
                  if room < 3.2 or (room > 12.5 and not thin) or room > 17.0:       # a kerb's or a fence's long shadow is not a line of cars
                      continue
                  deep = max(1, int(round(room / (5.6 if thin else 5.0))))
                  for k in range(deep):
                      y = start + (k + 0.5) * (end - start) / deep
                      u, v = (y, x + CAR_CELLS / 2) if along_first else (x + CAR_CELLS / 2, y)
                      middle = np.array(centers[i]) + (u - size / 2) * a_axis + (v - size / 2) * b_axis
                      slots.append((middle, a_axis if along_first else b_axis, float(np.clip(room / deep - (0.7 if deep > 1 else 0.0), 3.9, 5.6)), WIDTH))
                  used[start:end, x:x + PITCH_CELLS] = 1
          if not slots:
              skipped["shape"] += 1; passed.append(("shape", c0, r0, w, h))
              continue
      accepted = []
      for center, axis, long_m, wide_m in slots:
          side = np.array([-axis[1], axis[0]])
          corners = np.array([center + (sa * long_m / 2 * axis + sb * wide_m / 2 * side) / step for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
          lo, hi = np.floor(corners.min(0)).astype(int), np.ceil(corners.max(0)).astype(int) + 1
          lo, hi = np.maximum(lo, 0), np.minimum(hi, [columns, rows])
          if (hi <= lo).any():
              continue
          slot = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
          cv2.fillPoly(slot, [np.round(corners - lo).astype(np.int32)], 1)
          view = (slice(lo[1], hi[1]), slice(lo[0], hi[0]))
          painted = (paint[view] > 0) & (slot > 0)
          if painted.sum() > 0.18 * slot.sum():
              # Its color: the paint's brighter half, which leaves out glass and the shaded side.
              values = small[view][painted].astype(np.float32)
              keep = values.mean(1) >= np.median(values.mean(1))
              tint = PAINT * (np.median(values[keep], 0) / 255.0) ** 2.2
          else:
              # A car glints and has edges; a patch of new asphalt, a shadow or bare pavement does not.
              if np.percentile(rough[view][slot > 0], 80) < (9.0 if seen_by_shadow else 7.0):
                  skipped["smooth"] += 1
                  continue
              values = small[view][slot > 0].astype(np.float32)
              keep = values.mean(1) >= np.median(values.mean(1))
              if np.median(relative[view][slot > 0]) > 0.80:
                  tint = PAINT * (np.median(values[keep], 0) / 255.0) ** 2.2        # a silver or grey one, near the pavement's own tone
              else:
                  tint = np.array([0.030, 0.031, 0.034]) * rng.uniform(0.7, 1.6)
          # Two cars do not stand in one place.
          outline = np.array([center * step + sa * long_m / 2 * axis + sb * 1.05 * side for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])    # as wide as a car is
          if any(overlap(outline, other) for other in outlines):
              continue
          outlines.append(outline)
          accepted.append((center, axis, long_m, wide_m, tint, corners))
      if not accepted:
          continue
      for center, axis, long_m, wide_m, tint, _ in accepted:
          east, north = x0 + center[0] * step, y1 - center[1] * step
          heading = float(np.arctan2(-axis[1], axis[0]) + (np.pi if rng.random() < 0.5 else 0.0))
          gx, gy = (east - x0) / (x1 - x0) * (bare.shape[1] - 1), (north - y0) / (y1 - y0) * (bare.shape[0] - 1)
          up = float(bare[int(np.clip(round(gy), 0, bare.shape[0] - 1)), int(np.clip(round(gx), 0, bare.shape[1] - 1))])
          found.append({"east": float(east), "north": float(north), "up": up, "heading": heading, "length": float(long_m), "width": float(wide_m),
                        "tint": [float(v) for v in tint], "rank": len(accepted)})
      # What to paint over: the cars and their shadows, at the photograph's own size.
      m = int(7.0 / step)
      a0, a1, b0, b1 = max(0, r0 - m), min(rows, r0 + h + m), max(0, c0 - m), min(columns, c0 + w + m)
      grown = (labels[a0:a1, b0:b1] == i).astype(np.uint8)
      for *_, corners in accepted:
          cv2.fillPoly(grown, [np.round(corners - [b0, a0]).astype(np.int32)], 1)
      region = cv2.dilate(grown, disc(0.8))
      taken[a0:a1, b0:b1] |= region
      covers.append((a0 * COARSE, b0 * COARSE, cv2.resize(region, ((b1 - b0) * COARSE, (a1 - a0) * COARSE), interpolation=cv2.INTER_NEAREST)))

# --- places -------------------------------------------------------------------------------------------
# What stands in a car park, by how long the gap it stands in is.
places = {kind: [] for kind in kinds}
for f in found:
    room = f["length"]
    if room < 4.15:
        kind = "hatch"
    elif f["rank"] > 1:
        # Side by side there is room for a car's width and no more.
        kind = rng.choice(["sedan", "suv", "hatch"], p=[0.42, 0.40, 0.18])
    elif room > 5.5:
        kind = "pickup" if rng.random() < 0.7 else "van"
    else:
        kind = rng.choice(["sedan", "suv", "hatch", "pickup", "van"], p=[0.36, 0.38, 0.10, 0.12, 0.04])
    if kind not in kinds:
        kind = "sedan"
    scale = float(np.clip(min(room / kinds[kind]["length"], 1.06), 0.90, 1.06)) if f["rank"] == 1 else float(rng.uniform(0.93, 0.99)) * min(1.0, (room + 0.3) / kinds[kind]["length"])
    f["kind"], f["scale"] = kind, scale
    q = (np.cos(f["heading"] / 2), 0.0, 0.0, np.sin(f["heading"] / 2))
    places[kind].append([f["east"], f["north"], f["up"], *q, scale, scale, scale, *f["tint"], 1.0])
for kind, rows_of in places.items():
    np.array(rows_of, np.float32).reshape(-1, 14).tofile(os.path.join(folder, f"cars_{kind}.places"))
json.dump({"cars": found}, open(os.path.join(folder, "cars.json"), "w"), indent=1)
np.savez_compressed(os.path.join(folder, "cars.npz"), corners=np.array([(r, c) for r, c, _ in covers], np.int64).reshape(-1, 2),
                    **{f"cover{i}": cover for i, (_, _, cover) in enumerate(covers)})
print(f"cars: {len(found)}; " + ", ".join(f"{k} {len(v)}" for k, v in places.items() if v) + f"; passed over: {skipped}")

if args.look:
    picture = np.ascontiguousarray(small[:, :, ::-1])
    for f in found:
        center = np.array(to_cell(f["east"], f["north"]))
        axis = np.array([np.cos(f["heading"]), -np.sin(f["heading"])])
        side = np.array([-axis[1], axis[0]])
        corners = np.array([center + (sa * f["length"] / 2 * axis + sb * f["width"] / 2 * side) / step for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        cv2.polylines(picture, [np.round(corners).astype(np.int32)], True, (0, 255, 255) if f["rank"] == 1 else (0, 160, 255), 1)
    for why, c0, r0, w, h in passed:
        cv2.rectangle(picture, (int(c0), int(r0)), (int(c0 + w), int(r0 + h)), {"size": (255, 255, 255), "shape": (255, 0, 255), "no shadow": (0, 0, 255)}[why], 1)
    cv2.imwrite(args.look, picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
