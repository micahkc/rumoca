#!/usr/bin/env python3
"""What stands on a surveyed patch of ground, read from its surface model so that drawn things can
take the place of the survey's lumps: the bare earth, the trees, and the buildings.

    world/stand.py scenes/purdue_apron.world.toml [--look overlay.jpg]

A surface model is the height of the top of whatever is there. It says where a tree is, how tall
and how wide, and where a building's walls and roof planes are; it does not look like either. This
finds them and writes, in out/world/<name>/:

  bare.npy              the ground without them, on the surface model's grid
  trees_<kind>.places   a row per tree on the patch or close by, for a renderer's scatter (position,
                        attitude, scale, tint); far_<kind>.places the same for the scenery's other trees,
                        for each kind of world/tree_mesh.py
  stand.json            the trees and the buildings, for the other world/ scripts
  shade.png             where the photograph shows ground in a building's shadow, 0.25 m a texel, north row first

The bare earth is found by opening the surface with windows of growing size (Zhang et al., 2003):
whatever rises above the opened surface by more than terrain of some slope could over the
window's width is standing on the ground, not part of it."""
import argparse
import json
import os
import sys
import tomllib

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb
import scenery as around

parser = argparse.ArgumentParser()
parser.add_argument("world")
parser.add_argument("--look", default="", help="write a picture of what was found over the photograph")
parser.add_argument("--trees", default="", help="folder of world/tree_mesh.py's output")
args = parser.parse_args()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUMOCA_SRC = os.environ.get("RUMOCA_SRC", os.path.join(os.path.dirname(ROOT), "rumoca"))
config = tomllib.load(open(args.world, "rb"))
name = config["name"]
folder = os.path.join(ROOT, "out", "world", name)
x0, y0, x1, y1 = config["patch"]["bounds"]
kinds = json.load(open(os.path.join(args.trees or os.path.join(ROOT, "out", "world", "trees"), "trees.json")))
sun = np.array(json.load(open(os.path.join(folder, "sun.json")))["toward_sun"])    # world/terrain.py read it from the photograph's shadows

surface = np.load(os.path.join(folder, "surface.npy"))                       # south row first
photo = np.load(os.path.join(folder, "photo.npy"), mmap_mode="r")            # north row first
ny, nx = surface.shape
cell = (x1 - x0) / (nx - 1)
box = lambda n: np.ones((n, n), np.uint8)


def east_north(row, col):
    return x0 + col * cell, y0 + row * cell


# --- the bare earth --------------------------------------------------------------------------------
def bare_earth(S):
    """The ground under what stands on it, and where something stands."""
    S = cv2.medianBlur(S, 5)
    standing = np.zeros(S.shape, bool)
    last, window, slope = S, 3, 0.06
    while window * cell < 110.0:
        opened = cv2.morphologyEx(last, cv2.MORPH_OPEN, box(window))
        allowed = min(2.5, 0.25 + slope * window * cell)
        standing |= (S - opened) > allowed
        last, window = opened, 2 * window + 1
    # The survey rounds a wall into a ramp a metre or two wide: that is not ground either.
    standing = cv2.dilate(standing.astype(np.uint8), box(9)) > 0
    # Fill what stands from the ground around it: average outward over a pyramid, then back down.
    levels = [(np.where(standing, 0, S).astype(np.float32), (~standing).astype(np.float32))]
    while min(levels[-1][0].shape) > 4:
        value, weight = levels[-1]
        size = (value.shape[1] // 2 + value.shape[1] % 2, value.shape[0] // 2 + value.shape[0] % 2)
        levels.append((cv2.resize(value, size, interpolation=cv2.INTER_AREA), cv2.resize(weight, size, interpolation=cv2.INTER_AREA)))
    value, weight = levels[-1]
    filled = value / np.maximum(weight, 1e-6)
    for value, weight in levels[-2::-1]:
        up = cv2.resize(filled, (value.shape[1], value.shape[0]), interpolation=cv2.INTER_LINEAR)
        known = np.clip(weight * 4, 0, 1)
        filled = known * (value / np.maximum(weight, 1e-6)) + (1 - known) * up
    ground = np.where(standing, cv2.GaussianBlur(filled, (0, 0), 3.0), S)
    # The seam between kept and filled ground, and the survey's noise.
    return cv2.bilateralFilter(ground.astype(np.float32), 5, 0.20, 1.5), standing


ground, standing = bare_earth(surface)
above = cv2.medianBlur(surface, 3) - ground
np.save(os.path.join(folder, "bare.npy"), ground)
print(f"bare earth: {standing.mean() * 100:.1f}% of the patch has something standing on it; the ground spans {ground.min():.1f} .. {ground.max():.1f} m")

# --- what is a building and what is a tree -----------------------------------------------------------
# Both are raised. The surface model was surveyed in leaf, and so was the scenery's photograph: in
# it a crown is dark and green, and a roof is neither.
scenery = glb.read(os.path.join(RUMOCA_SRC, "modelica", "packs", config["scenery"]["mesh"]))
summer, _ = around.photographs(scenery, (x0, y0, x1, y1), 0.6)
green = (2 * summer[..., 1] - summer[..., 0] - summer[..., 2]) / np.maximum(summer.sum(2), 1)
to_grid = lambda field: cv2.resize(field, (nx, ny), interpolation=cv2.INTER_LINEAR)[::-1]
leafy = cv2.blur(((to_grid(green) > 0.025) & (to_grid(summer @ around.LUMA) < 158)).astype(np.float32), (5, 5)) > 0.5
grey = cv2.resize(np.asarray(photo[::3, ::3]).mean(2, dtype=np.float32), (nx, ny), interpolation=cv2.INTER_AREA)[::-1]
raised = above > 2.0
building = cv2.morphologyEx((raised & ~leafy).astype(np.uint8), cv2.MORPH_OPEN, box(13))
# A building is its roofs and the raised cells that touch them: eaves, edges, plant on the roof.
building = ((building > 0) | ((cv2.dilate(building, box(9)) > 0) & (above > 1.5) & ~leafy)).astype(np.uint8)
building = cv2.morphologyEx(building, cv2.MORPH_CLOSE, box(9))
# How far the surface is from a plane fitted to the 5 m around each cell: little on a roof or a
# field of crops, much in a crown.
k = int(5.0 / cell) | 1
ramp, flat = (np.arange(k) - k // 2).astype(np.float32), np.ones(k, np.float32) / k
mean = cv2.sepFilter2D(surface, -1, flat, flat)
bumpy = np.sqrt(np.maximum(cv2.sepFilter2D(surface * surface, -1, flat, flat) - mean * mean
                           - (cv2.sepFilter2D(surface, -1, ramp / k, flat) ** 2 + cv2.sepFilter2D(surface, -1, flat, ramp / k) ** 2) / float((ramp * ramp).mean()), 0))
count, labels, stats, centers = cv2.connectedComponentsWithStats(building, connectivity=8)
for i in range(1, count):
    mine = labels == i
    area, tall, rough = stats[i, cv2.CC_STAT_AREA] * cell * cell, float(np.median(above[mine])), float(np.median(bumpy[mine]))
    # Crops stand as high as a low shed and are as even as a roof, but not higher; a gap in a wood is small and bumpy.
    keep = area >= 30.0 and tall >= 3.0 and (area >= 150.0 or rough < 0.30)
    if os.environ.get("STAND_DEBUG"):
        e, n = east_north(centers[i][1], centers[i][0])
        print(f"  raised and not leafy at east {e:.0f} north {n:.0f}: {area:.0f} m2, {tall:.1f} m high, {rough:.2f} m from a plane -> {'building' if keep else 'dropped'}")
    if not keep:
        building[mine] = 0
beside = cv2.dilate(building, box(5)) > 0
crown = ((above > 2.2) & leafy & (grey < 160) & ~beside & (cv2.blur(bumpy, (9, 9)) > 0.25)).astype(np.uint8)
# Not every tree is green in the photograph: what is raised, bumpy and beside a crown is crown too.
crown |= ((above > 2.2) & ~leafy & (bumpy > 0.5) & ~beside & (grey < 160) & (cv2.dilate(crown, box(15)) > 0)).astype(np.uint8)
crown = cv2.morphologyEx(crown, cv2.MORPH_OPEN, box(5))
crown = cv2.morphologyEx(crown, cv2.MORPH_CLOSE, box(5))
print(f"buildings {building.mean() * 100:.2f}%, crowns {crown.mean() * 100:.2f}% of the patch")

# --- the trees ---------------------------------------------------------------------------------------
def find_trees():
    """A tree is a top of the crown surface. Taller tops claim first; a top inside a taller tree's crown is a limb of it."""
    top = cv2.GaussianBlur(np.where(crown > 0, above, 0).astype(np.float32), (0, 0), 3.0)
    peak = (top == cv2.dilate(top, box(9))) & (crown > 0) & (top > 2.0)
    rows, cols = np.nonzero(peak)
    order = np.argsort(-top[rows, cols])
    rows, cols = rows[order], cols[order]
    height = above[np.clip(rows[:, None] + np.arange(-3, 4)[None, :], 0, ny - 1), cols[:, None]].max(1)
    height = np.maximum(height, top[rows, cols])
    # How wide a tree of a height is, at least: tops nearer than this to a taller one are not trees.
    spacing = np.clip(0.16 * height + 0.9, 1.4, 4.5) / cell
    taken = np.zeros((ny // 8 + 2, nx // 8 + 2), object)
    kept = []
    for i in range(len(rows)):
        r, c = rows[i], cols[i]
        br, bc = r // 8, c // 8
        clear = True
        for other in (o for dr in (-2, -1, 0, 1, 2) for dc in (-2, -1, 0, 1, 2) if 0 <= br + dr < taken.shape[0] and 0 <= bc + dc < taken.shape[1] and taken[br + dr, bc + dc] for o in taken[br + dr, bc + dc]):
            if (rows[other] - r) ** 2 + (cols[other] - c) ** 2 < max(spacing[other], spacing[i]) ** 2:
                clear = False
                break
        if clear:
            kept.append(i)
            if not taken[br, bc]:
                taken[br, bc] = []
            taken[br, bc].append(i)
    kept = np.array(kept)
    rows, cols, height = rows[kept], cols[kept], height[kept]
    # Each crown cell belongs to the nearest top; a tree's width is that of the cells it owns.
    seeds = np.zeros((ny, nx), np.int32)
    seeds[rows, cols] = np.arange(len(rows)) + 1
    seeds[crown == 0] = -1
    relief = cv2.cvtColor(np.clip(255 - 12 * top, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    owner = seeds.copy()
    owner[owner < 0] = 0
    markers = owner.copy()
    markers[crown == 0] = len(rows) + 1
    cv2.watershed(relief, markers)
    area = np.bincount(markers[(markers > 0) & (markers <= len(rows))], minlength=len(rows) + 1)[1:] * cell * cell
    radius = np.clip(np.sqrt(area / np.pi) * 1.12, 1.2, 0.62 * height + 1.0)
    # Canopy that no tree's disc reaches gets trees of its own, the widest gap first.
    covered = np.zeros((ny, nx), np.uint8)
    for r, c, w in zip(rows, cols, radius):
        cv2.circle(covered, (int(c), int(r)), int(w / cell), 1, -1)
    rows, cols, height, radius = list(rows), list(cols), list(height), list(radius)
    for _ in range(4000):
        gap = cv2.distanceTransform(((crown > 0) & (covered == 0)).astype(np.uint8), cv2.DIST_L2, 3)
        _, widest, _, (c, r) = cv2.minMaxLoc(gap)
        if widest * cell < 1.3:
            break
        tall = float(above[max(0, r - 3):r + 4, max(0, c - 3):c + 4].max())
        w = float(np.clip(1.25 * widest * cell, 1.3, 0.62 * tall + 1.0))
        rows.append(r), cols.append(c), height.append(max(tall, 2.5)), radius.append(w)
        cv2.circle(covered, (c, r), int(w / cell), 1, -1)
    return np.array(rows), np.array(cols), np.array(height), np.array(radius)


rows, cols, height, radius = find_trees()
east, north = east_north(rows, cols)
foot = ground[rows, cols]
rng = np.random.default_rng(5)
names = [k for k in kinds if k != "shrub"]
trees, places = [], {k: [] for k in kinds}


def scenery_trees():
    """The scenery's own trees outside the patch: east, north, foot, height, radius of each. The
    scenery draws a tree as a few faceted blobs, and near the airport a trunk; each trunk is a
    tree with the blobs around it, and blobs with no trunk near are trees by themselves or in
    groups a crown's width across."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    def pieces(prefix):
        """Each separate piece of the nodes whose name starts so: its middle, lowest and highest point, and half-width."""
        found = []
        for node in scenery.nodes:
            if not prefix or not node.name.startswith(prefix):
                continue
            for part in node.parts:
                p = glb.from_gltf(part.positions).astype(np.float64)
                _, weld = np.unique(np.round(p * 100).astype(np.int64), axis=0, return_inverse=True)
                t = weld.reshape(-1)[part.triangles]
                count = int(weld.max()) + 1
                links = coo_matrix((np.ones(2 * len(t)), (np.concatenate([t[:, 0], t[:, 1]]), np.concatenate([t[:, 1], t[:, 2]]))), shape=(count, count))
                n, label = connected_components(links, directed=False)
                label = label[weld.reshape(-1)]
                low, high = np.full((n, 3), 1e9), np.full((n, 3), -1e9)
                np.minimum.at(low, label, p), np.maximum.at(high, label, p)
                found.append(np.concatenate([0.5 * (low[:, :2] + high[:, :2]), low[:, 2:], high[:, 2:], 0.5 * (high[:, :2] - low[:, :2]).max(1, keepdims=True)], 1))
        return np.concatenate(found) if found else np.zeros((0, 5))

    blobs, trunks = pieces(config["scenery"].get("canopy", "")), pieces(config["scenery"].get("trunks", ""))
    out = []
    owner = np.full(len(blobs), -1)
    if len(trunks) and len(blobs):
        distance, nearest = cKDTree(trunks[:, :2]).query(blobs[:, :2])
        owner = np.where(distance < 9.0, nearest, -1)
        for k in np.unique(owner[owner >= 0]):
            mine = blobs[owner == k]
            reach = (np.linalg.norm(mine[:, :2] - trunks[k, :2], axis=1) + mine[:, 4]).max()
            out.append([trunks[k, 0], trunks[k, 1], trunks[k, 2], mine[:, 3].max() - trunks[k, 2], reach])
    loose = blobs[owner < 0]
    if len(loose):
        # Blobs within a crown's width of each other are one tree.
        pairs = cKDTree(loose[:, :2]).query_pairs(4.5, output_type="ndarray")
        n, label = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(loose), len(loose))), directed=False)
        for k in range(n):
            mine = loose[label == k]
            middle = mine[:, :2].mean(0)
            top, crown_low = mine[:, 3].max(), mine[:, 2].min()
            # A crown is the upper two thirds of its tree.
            tall = (top - crown_low) / 0.66
            out.append([middle[0], middle[1], top - tall, tall, (np.linalg.norm(mine[:, :2] - middle, axis=1) + mine[:, 4]).max()])
    out = np.array(out).reshape(-1, 5)
    outside = (out[:, 0] < x0) | (out[:, 0] > x1) | (out[:, 1] < y0) | (out[:, 1] > y1)
    print(f"scenery: {len(blobs)} crown pieces and {len(trunks)} trunks are {len(out)} trees, {int(outside.sum())} of them outside the patch")
    return out[outside]


beyond = scenery_trees()
east, north, foot = np.concatenate([east, beyond[:, 0]]), np.concatenate([north, beyond[:, 1]]), np.concatenate([foot, beyond[:, 2]])
height, radius = np.concatenate([height, np.clip(beyond[:, 3], 3.0, 32.0)]), np.concatenate([radius, np.clip(beyond[:, 4], 1.5, 11.0)])
surveyed = len(rows)
for i in range(len(east)):
    h, r = float(height[i]), float(radius[i])
    if h < 3.6:
        kind = "shrub"
        r = max(r, 0.5 * h)
        scale = (r / kinds[kind]["radius"], r / kinds[kind]["radius"], max(h, 1.6) / (0.55 * kinds[kind]["height"]))
    else:
        # The kind whose proportions are nearest, most of the time.
        want = r / h
        odds = np.array([np.exp(-((kinds[k]["radius"] / kinds[k]["height"] - want) / 0.07) ** 2) + 0.05 for k in names])
        kind = names[rng.choice(len(names), p=odds / odds.sum())]
        wide = np.clip(r / kinds[kind]["radius"], 0.72 * h / kinds[kind]["height"], 1.5 * h / kinds[kind]["height"])
        scale = (wide, wide, h / kinds[kind]["height"])
    turn = rng.uniform(0, 2 * np.pi)
    light = rng.uniform(0.80, 1.12)
    tint = (light * rng.uniform(0.90, 1.14), light, light * rng.uniform(0.85, 1.10), 1.0)
    if i < surveyed:
        trees.append({"east": float(east[i]), "north": float(north[i]), "up": float(foot[i]), "height": h, "radius": r, "kind": kind})
    places[kind].append([east[i], north[i], foot[i] - 0.05, np.cos(turn / 2), 0, 0, np.sin(turn / 2), *scale, *tint])
# Trees on the patch and close around it, whose shadows matter, apart from the rest.
MARGIN = 80.0
for kind, rows_of in places.items():
    rows_of = np.array(rows_of, np.float32).reshape(-1, 14)
    close = (rows_of[:, 0] > x0 - MARGIN) & (rows_of[:, 0] < x1 + MARGIN) & (rows_of[:, 1] > y0 - MARGIN) & (rows_of[:, 1] < y1 + MARGIN)
    rows_of[close].tofile(os.path.join(folder, f"trees_{kind}.places"))
    rows_of[~close].tofile(os.path.join(folder, f"far_{kind}.places"))
heights = np.array([t["height"] for t in trees])
print(f"trees: {len(trees)} surveyed and {len(beyond)} of the scenery's: " + ", ".join(f"{k} {len(v)}" for k, v in places.items()) + f"; heights {np.percentile(heights, [5, 50, 95]).round(1)} m (5th, 50th, 95th percentile)")

# --- the buildings -----------------------------------------------------------------------------------
def largest_rectangle(mask):
    """The largest rectangle of set cells: (area, row0, row1, col0, col1), ends exclusive."""
    best = (0, 0, 0, 0, 0)
    run = np.zeros(mask.shape[1], np.int32)
    for r in range(mask.shape[0]):
        run = np.where(mask[r], run + 1, 0)
        stack = []                                   # (start column, height)
        for c in range(mask.shape[1] + 1):
            h = int(run[c]) if c < mask.shape[1] else 0
            start = c
            while stack and stack[-1][1] >= h:
                start, tall = stack.pop()
                if tall * (c - start) > best[0]:
                    best = (tall * (c - start), r - tall + 1, r + 1, start, c)
            stack.append((start, h))
    return best


def outline(points, tolerance):
    """Fewer points along a profile that stay within a tolerance of it (Douglas and Peucker)."""
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    t = (points[:, 0] - a[0]) / max(b[0] - a[0], 1e-9)
    off = np.abs(points[:, 1] - (a[1] + t * (b[1] - a[1])))
    worst = int(np.argmax(off))
    if off[worst] < tolerance:
        return np.array([a, b])
    return np.concatenate([outline(points[:worst + 1], tolerance)[:-1], outline(points[worst:], tolerance)])


def find_buildings():
    """Each building as boxes with a roof: a rectangle on the ground, and the roof's height across it."""
    found = []
    top = cv2.medianBlur(surface, 5)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(building, connectivity=8)
    for i in range(1, count):
        mine = (labels == i).astype(np.uint8)
        # Which way its walls run: the direction its outline's normals agree on, the same every quarter turn.
        gx, gy = cv2.Sobel(cv2.GaussianBlur(mine.astype(np.float32), (0, 0), 2.0), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(mine.astype(np.float32), (0, 0), 2.0), cv2.CV_32F, 0, 1)
        weight, angle = gx * gx + gy * gy, np.arctan2(gy, gx)
        turn = float(np.arctan2((weight * np.sin(4 * angle)).sum(), (weight * np.cos(4 * angle)).sum()) / 4)
        # The building in its own axes: a along `turn`, b a quarter turn on.
        size = int(np.hypot(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])) + 12
        cx, cy = centers[i]
        a, b = np.meshgrid(np.arange(size) - size / 2, np.arange(size) - size / 2)
        col = (cx + a * np.cos(turn) - b * np.sin(turn)).astype(np.float32)
        row = (cy + a * np.sin(turn) + b * np.cos(turn)).astype(np.float32)
        mask = cv2.remap(mine, col, row, cv2.INTER_NEAREST) > 0
        z = cv2.remap(top, col, row, cv2.INTER_LINEAR)
        low = cv2.remap(ground, col, row, cv2.INTER_LINEAR)
        tint = cv2.remap(summer[::-1], col * cell / 0.6, row * cell / 0.6, cv2.INTER_LINEAR)
        # A step in the roof parts one box from the next.
        step = (cv2.dilate(z, box(3)) - cv2.erode(z, box(3)) > 1.6) & (cv2.erode(mask.astype(np.uint8), box(7)) > 0)
        left = mask & ~step
        whole, boxes = int(mask.sum()), []
        while len(boxes) < 8:
            area, r0, r1, c0, c1 = largest_rectangle(left)
            if area * cell * cell < 28.0 or min(r1 - r0, c1 - c0) * cell < 3.0:
                break
            left[r0:r1, c0:c1] = False
            # Out to the walls: a rectangle of whole cells stops at the first ragged one.
            grown = [r0, r1, c0, c1]
            for side in range(4):
                for _ in range(6):
                    r0g, r1g, c0g, c1g = grown
                    strip = (mask[r0g - 1:r0g, c0g:c1g], mask[r1g:r1g + 1, c0g:c1g], mask[r0g:r1g, c0g - 1:c0g], mask[r0g:r1g, c1g:c1g + 1])[side]
                    taken = (left[r0g - 1:r0g, c0g:c1g], left[r1g:r1g + 1, c0g:c1g], left[r0g:r1g, c0g - 1:c0g], left[r0g:r1g, c1g:c1g + 1])[side]
                    if strip.size == 0 or strip.mean() < 0.6 or taken.mean() < 0.5:
                        break
                    grown[side] += (-1, 1, -1, 1)[side]
                    left[grown[0]:grown[1], grown[2]:grown[3]] = False
            r0, r1, c0, c1 = grown
            inner = z[r0:r1, c0:c1]
            # The roof's shape: its height across the box, taken along whichever way it varies more.
            across_rows, across_cols = np.median(inner, axis=1), np.median(inner, axis=0)
            # A ridge's height is the same along it but for the ramps at its ends; across it, it is not.
            trim = lambda p: np.percentile(p[5:-5], [12, 88]) if len(p) > 20 else np.array([p.min(), p.max()])
            if np.ptp(trim(across_rows)) >= np.ptp(trim(across_cols)):
                profile, runs_along, width = across_rows, "a", r1 - r0
            else:
                profile, runs_along, width = across_cols, "b", c1 - c0
            # The survey rounds a roof's edge into a ramp: carry the roof's line out to the wall.
            if len(profile) > 12:
                k = 4
                profile = profile.copy()
                profile[:k] = profile[k] + (profile[k] - profile[k + 3]) / 3 * (k - np.arange(k))
                profile[-k:] = profile[-k - 1] + (profile[-k - 1] - profile[-k - 4]) / 3 * (np.arange(k) + 1)
            points = np.stack([(np.arange(len(profile)) + 0.5) / len(profile), profile], -1)
            points = outline(points, 0.22) if np.ptp(profile[4:-4] if len(profile) > 12 else profile) > 0.45 else np.array([[0, np.median(inner)], [1, np.median(inner)]])
            points[0, 0], points[-1, 0] = 0.0, 1.0
            ring = np.concatenate([low[r0 - 2:r0, c0:c1].ravel(), low[r1:r1 + 2, c0:c1].ravel(), low[r0:r1, c0 - 2:c0].ravel(), low[r0:r1, c1:c1 + 2].ravel()])
            base = float(np.median(ring)) if ring.size else float(np.median(low[r0:r1, c0:c1]))
            if points[:, 1].max() - base < 2.2:
                continue
            ma, mb = 0.5 * (c0 + c1) - size / 2, 0.5 * (r0 + r1) - size / 2
            e, n = east_north(cy + ma * np.sin(turn) + mb * np.cos(turn), cx + ma * np.cos(turn) - mb * np.sin(turn))
            color = np.median(tint[r0:r1, c0:c1].reshape(-1, 3), 0)
            boxes.append({"east": float(e), "north": float(n), "turn": turn, "half": [0.5 * (c1 - c0) * cell, 0.5 * (r1 - r0) * cell], "base": base,
                          "roof_runs_along": runs_along, "roof": [[float(t), float(h)] for t, h in points], "color": [float(v) for v in color]})
            if left.sum() < 0.05 * whole:
                break
        if boxes:
            found.append({"boxes": boxes})
    return found


buildings = find_buildings()
print(f"buildings: {len(buildings)} of {sum(len(b['boxes']) for b in buildings)} boxes; roofs flat on {sum(len(x['roof']) == 2 and x['roof'][0][1] == x['roof'][1][1] for b in buildings for x in b['boxes'])}")

# --- towers --------------------------------------------------------------------------------------------
# A control tower is too slight and too tall for the boxes above: what stands well over everything
# within a few metres of it, is no wider than a room, and is not a tree.
towers = []
grown = np.array([[t["east"], t["north"]] for t in trees]).reshape(-1, 2)
count, labels, stats, centers = cv2.connectedComponentsWithStats((above > 12.0).astype(np.uint8), connectivity=8)
for i in range(1, count):
    area = stats[i, cv2.CC_STAT_AREA] * cell * cell
    if not 12.0 < area < 110.0:
        continue
    c0, r0 = max(0, stats[i, cv2.CC_STAT_LEFT] - 30), max(0, stats[i, cv2.CC_STAT_TOP] - 30)
    c1, r1 = stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] + 30, stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] + 30
    mine = (labels[r0:r1, c0:c1] == i).astype(np.uint8)
    ring = (cv2.dilate(mine, box(int(6.0 / cell) * 2 + 1)) > 0) & ~(cv2.dilate(mine, box(int(2.0 / cell) * 2 + 1)) > 0)
    top = float(np.percentile(above[r0:r1, c0:c1][mine > 0], 90))
    e, n = east_north(centers[i][1], centers[i][0])
    if np.median(above[r0:r1, c0:c1][ring]) > 0.4 * top or (len(grown) and np.hypot(grown[:, 0] - e, grown[:, 1] - n).min() < 8.0):
        continue
    towers.append({"east": float(e), "north": float(n), "base": float(np.median(ground[r0:r1, c0:c1][mine > 0])), "top": top, "radius": float(np.sqrt(area / np.pi))})
print(f"towers: {len(towers)}" + "".join(f"; at east {t['east']:.0f} north {t['north']:.0f}, {t['top']:.1f} m high" for t in towers))

# --- the photograph's shadows -------------------------------------------------------------------------
# The photograph holds the shadows of the day it was taken. A renderer that casts its own needs the
# ground without them: here is where the buildings shaded the ground that day, as the photograph
# itself confirms, and how much darker shade was than sunlit ground, so that it can be undone.
TEXEL = 0.25
sw, sh = int(round((x1 - x0) / TEXEL)), int(round((y1 - y0) / TEXEL))
tall = np.zeros((sh, sw), np.float32)           # the roofs' height above the ground they stand on
cell_e, cell_n = x0 + (np.arange(sw) + 0.5) * TEXEL, y1 - (np.arange(sh) + 0.5) * TEXEL
for b in buildings:
    for x in b["boxes"]:
        a_axis, b_axis = np.array([np.cos(x["turn"]), np.sin(x["turn"])]), np.array([-np.sin(x["turn"]), np.cos(x["turn"])])
        if x["roof_runs_along"] == "a":
            ex, ey, length, width = a_axis, b_axis, 2 * x["half"][0], 2 * x["half"][1]
        else:
            ex, ey, length, width = b_axis, a_axis, 2 * x["half"][1], 2 * x["half"][0]
        reach = np.hypot(*x["half"]) + 1.0
        c0, c1 = max(0, int((x["east"] - reach - x0) / TEXEL)), min(sw, int((x["east"] + reach - x0) / TEXEL) + 1)
        r0, r1 = max(0, int((y1 - x["north"] - reach) / TEXEL)), min(sh, int((y1 - x["north"] + reach) / TEXEL) + 1)
        de, dn = np.meshgrid(cell_e[c0:c1] - x["east"], cell_n[r0:r1] - x["north"])
        along, across = de * ex[0] + dn * ex[1], de * ey[0] + dn * ey[1]
        profile = np.array(x["roof"], np.float64)
        high = np.interp(across, (profile[:, 0] - 0.5) * width, profile[:, 1] - x["base"])
        inside = (np.abs(along) <= length / 2 + 0.35) & (np.abs(across) <= width / 2 + 0.35)
        tall[r0:r1, c0:c1] = np.maximum(tall[r0:r1, c0:c1], np.where(inside, high, 0).astype(np.float32))
for t in towers:
    de, dn = np.meshgrid(cell_e - t["east"], cell_n - t["north"])
    tall = np.maximum(tall, np.where(np.hypot(de, dn) < t["radius"], t["top"], 0).astype(np.float32))
toward = sun[:2] / np.hypot(*sun[:2])
rise = sun[2] / np.hypot(*sun[:2])              # what a ray toward the sun climbs in a metre along the ground
cast = np.zeros((sh, sw), bool)
for k in range(1, int(tall.max() / rise / TEXEL) + 2):
    far = k * TEXEL
    there = cv2.warpAffine(tall, np.float32([[1, 0, -far * toward[0] / TEXEL], [0, 1, far * toward[1] / TEXEL]]), (sw, sh), flags=cv2.INTER_LINEAR)
    cast |= there > far * rise + 0.3
roofs = cv2.dilate((tall > 0.5).astype(np.uint8), box(int(1.0 / TEXEL) * 2 + 1)) > 0
cast &= ~roofs
small = cv2.resize(np.ascontiguousarray(photo), (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
linear = (small / 255) ** 2.2
# Sunlit ground near each place: what is neither roof nor anywhere near a predicted shadow.
sunlit = (~(cv2.dilate(cast.astype(np.uint8), box(int(2.0 / TEXEL) * 2 + 1)) > 0) & ~roofs).astype(np.float32)
spread = lambda field: cv2.GaussianBlur(field, (0, 0), 8.0 / TEXEL)
share = np.maximum(spread(sunlit), 1e-3)
reference = np.stack([spread(linear[..., c] * sunlit) / share for c in range(3)], -1)
relative = linear / np.maximum(reference, 1e-4)
grey = relative @ around.LUMA
core = cv2.erode(cast.astype(np.uint8), box(int(1.0 / TEXEL) * 2 + 1)) > 0
dark = core & (grey < 0.8) & (share > 0.05)
ratio = [float(np.median(relative[..., c][dark])) for c in range(3)] if dark.sum() > 1000 else [0.4, 0.42, 0.48]
# Shade is wherever the buildings should have cast it, give or take their outlines' error, and the photograph is as dark as shade.
band = (cv2.dilate(cast.astype(np.uint8), box(int(1.5 / TEXEL) * 2 + 1)) > 0) & ~roofs
shade = (band & (grey < np.sqrt(float(np.dot(ratio, around.LUMA))))).astype(np.uint8)
shade = cv2.morphologyEx(cv2.morphologyEx(shade, cv2.MORPH_CLOSE, box(5)), cv2.MORPH_OPEN, box(3))
# At a shadow's edge the photograph is part shaded, and the outline found above is a texel or two
# out: there, how much shade a point holds is read from how dark it is beside the sunlit ground
# closest to it.
near = lambda field: cv2.GaussianBlur(field, (0, 0), 2.5 / TEXEL)
close = np.maximum(near(sunlit), 1e-3)
beside = np.where(close > 0.02, near((linear @ around.LUMA) * sunlit) / close, reference @ around.LUMA)
held = np.clip((1 - (linear @ around.LUMA) / np.maximum(beside, 1e-4)) / (1 - float(np.dot(ratio, around.LUMA))), 0, 1)
core = cv2.erode(shade, box(5)) > 0
edge = np.clip(2.5 * cv2.GaussianBlur(shade.astype(np.float32), (0, 0), 1.0 / TEXEL), 0, 1) * ~roofs
# Under the eaves the photograph shows wall or roof; the shade runs on to the wall.
under = roofs & (cv2.dilate(shade, box(int(1.5 / TEXEL) * 2 + 1)) > 0)
shade = np.where(core | under, 1.0, held * edge).astype(np.float32)
shade = cv2.GaussianBlur(shade, (0, 0), 0.6)
cv2.imwrite(os.path.join(folder, "shade.png"), (255 * shade).astype(np.uint8))
print(f"photographed shadows: {shade.mean() * 100:.2f}% of the patch ({cast.mean() * 100:.2f}% expected of the buildings); shade is {np.round(ratio, 3)} of sunlit ground, linear red, green, blue")

json.dump({"trees": trees, "buildings": buildings, "towers": towers, "shade_texel_m": TEXEL, "shade_of_sunlit": ratio}, open(os.path.join(folder, "stand.json"), "w"))

if args.look:
    k = 5
    picture = np.ascontiguousarray(photo[::k, ::k, ::-1]).copy()
    h, w = picture.shape[:2]
    scale = lambda mask: cv2.resize(mask.astype(np.uint8)[::-1], (w, h), interpolation=cv2.INTER_NEAREST) > 0
    for mask, color in ((building, (0, 0, 255)), (crown, (0, 160, 0))):
        m = scale(mask)
        picture[m] = (0.6 * picture[m] + 0.4 * np.array(color)).astype(np.uint8)
    for t in trees:
        cv2.circle(picture, (int((t["east"] - x0) / (x1 - x0) * w), int((y1 - t["north"]) / (y1 - y0) * h)), max(2, int(t["radius"] / (x1 - x0) * w)), (255, 255, 0), 1)
    spot = lambda e, n: (int((e - x0) / (x1 - x0) * w), int((y1 - n) / (y1 - y0) * h))
    for b in buildings:
        for x in b["boxes"]:
            along, across = np.array([np.cos(x["turn"]), np.sin(x["turn"])]), np.array([-np.sin(x["turn"]), np.cos(x["turn"])])
            corners = [np.array([x["east"], x["north"]]) + sa * x["half"][0] * along + sb * x["half"][1] * across for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            cv2.polylines(picture, [np.array([spot(*c) for c in corners])], True, (255, 0, 255) if x["roof_runs_along"] == "a" else (255, 128, 0), 2)
    cv2.imwrite(args.look, picture, [cv2.IMWRITE_JPEG_QUALITY, 85])
