#!/usr/bin/env python3
"""The surveyed ground as meshes a rasterizer draws: world/fetch.py's photograph over the bare earth
world/stand.py found under what stands on it become `ground.glb`, and the world's own scenery, with
the surveyed patch cut out of it, `far.glb`.

    world/ground_mesh.py scenes/purdue_apron.world.toml [--triangles 3.0e6]

The bare earth has a height every 0.3 m: 17.7 million cells. Most of them lie on ground that is
flat at the scale anyone sees it from, so the patch is cut into blocks of 16 cells and each block
is drawn at the coarsest spacing (16, 8, 4, 2 or 1 cells) that stays within a tolerance of the
heights; the tolerance is the smallest that fits the triangle budget. Where two blocks of
different spacing meet, the finer one's border heights are taken from the coarser one's edge, so
the surface has no holes. The photograph is cut into tiles of at most 8192 texels, each with the
blocks under it as one part.

Both files mark photographed surfaces as unlit (KHR_materials_unlit): the photograph already holds
the light of the day it was taken. Buildings and trees are not in this mesh: they are drawn as
themselves (world/building_mesh.py, world/tree_mesh.py), and the photograph of each lies flat
under it. The shadows the buildings cast on the day of the photograph are taken out of it. The scenery's photographs were
taken in summer and the patch's with the grass dormant; unless --season photo is given, the
patch's growth is shown in the scenery's colors (see in_season)."""
import argparse
import json
import os
import sys
import tomllib

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb
import scenery as surroundings
from scenery import LUMA, pushed

parser = argparse.ArgumentParser()
parser.add_argument("world")
parser.add_argument("--triangles", type=float, default=3.0e6, help="budget for the surveyed patch")
parser.add_argument("--tile", type=int, default=8192, help="largest texture edge")
parser.add_argument("--only", default="", help="write only `ground` or `far`")
parser.add_argument("--season", default="scenery", choices=["scenery", "photo"], help="show the patch's growth in the scenery's season, or as photographed")
args = parser.parse_args()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUMOCA_SRC = os.environ.get("RUMOCA_SRC", os.path.join(os.path.dirname(ROOT), "rumoca"))
config = tomllib.load(open(args.world, "rb"))
name = config["name"]
folder = os.path.join(ROOT, "out", "world", name)
x0, y0, x1, y1 = config["patch"]["bounds"]
B = 16                       # cells per block edge
STEPS = (16, 8, 4, 2, 1)
MARGIN = 30.0                # m over which the patch's heights meet the scenery's at its border
LIFT = 0.12                  # m the patch stands above the scenery where they meet
SKIRT = 6.0                  # m the patch's border hangs down


# --- the scenery -----------------------------------------------------------------------------------
scenery = glb.read(os.path.join(RUMOCA_SRC, "modelica", "packs", config["scenery"]["mesh"]))
photographed = {i for i, m in enumerate(scenery.materials) if m.image is not None}


def far_heights(spacing=2.0):
    """The scenery's ground height on a grid over the patch: the highest photographed surface."""
    nx, ny = int(round((x1 - x0) / spacing)) + 1, int(round((y1 - y0) / spacing)) + 1
    grid = np.full((ny, nx), -1e9, np.float32)
    for node in scenery.nodes:
        for part in node.parts:
            if part.material not in photographed:
                continue
            p = glb.from_gltf(part.positions)[part.triangles]          # (T, 3, 3)
            low, high = p[:, :, :2].min(1), p[:, :, :2].max(1)
            for t in np.nonzero((high[:, 0] >= x0) & (low[:, 0] <= x1) & (high[:, 1] >= y0) & (low[:, 1] <= y1))[0]:
                a, b, c = p[t].astype(np.float64)
                i0, i1 = max(0, int(np.floor((low[t, 0] - x0) / spacing))), min(nx - 1, int(np.ceil((high[t, 0] - x0) / spacing)))
                j0, j1 = max(0, int(np.floor((low[t, 1] - y0) / spacing))), min(ny - 1, int(np.ceil((high[t, 1] - y0) / spacing)))
                if i1 < i0 or j1 < j0:
                    continue
                gx, gy = np.meshgrid(x0 + spacing * np.arange(i0, i1 + 1), y0 + spacing * np.arange(j0, j1 + 1))
                det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
                if abs(det) < 1e-9:
                    continue
                u = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / det
                v = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / det
                w = 1 - u - v
                inside = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
                z = (u * a[2] + v * b[2] + w * c[2]).astype(np.float32)
                view = grid[j0:j1 + 1, i0:i1 + 1]
                view[inside] = np.maximum(view[inside], z[inside])
    return grid, spacing


def cut(polygon, axis, keep_below, value):
    """Sutherland-Hodgman: the part of a convex polygon (rows of attributes; columns 0 and 1 are east and north) on one side of a line."""
    out = []
    for i in range(len(polygon)):
        a, b = polygon[i], polygon[(i + 1) % len(polygon)]
        inside_a = a[axis] <= value if keep_below else a[axis] >= value
        inside_b = b[axis] <= value if keep_below else b[axis] >= value
        if inside_a:
            out.append(a)
        if inside_a != inside_b:
            t = (value - a[axis]) / (b[axis] - a[axis])
            out.append(a + t * (b - a))
    return out


def without_patch(part, hole):
    """A part with the rectangle `hole` removed. Large triangles are cut along it; small ones go whole if their middle is inside."""
    hx0, hy0, hx1, hy1 = hole
    p = glb.from_gltf(part.positions).astype(np.float64)
    columns = [p]
    if part.normals is not None:
        columns.append(glb.from_gltf(part.normals).astype(np.float64))
    if part.uvs is not None:
        columns.append(part.uvs.astype(np.float64))
    rows = np.concatenate(columns, 1)
    corners = p[part.triangles]
    low, high = corners[:, :, :2].min(1), corners[:, :, :2].max(1)
    touches = (high[:, 0] > hx0) & (low[:, 0] < hx1) & (high[:, 1] > hy0) & (low[:, 1] < hy1)
    within = (low[:, 0] >= hx0) & (high[:, 0] <= hx1) & (low[:, 1] >= hy0) & (high[:, 1] <= hy1)
    edge = np.median(np.linalg.norm(corners[:, 0] - corners[:, 1], axis=1))
    if edge < 60.0:
        middle = corners[:, :, :2].mean(1)
        gone = (middle[:, 0] > hx0) & (middle[:, 0] < hx1) & (middle[:, 1] > hy0) & (middle[:, 1] < hy1)
        return rows, part.triangles[~gone], int(gone.sum()), 0
    kept = [part.triangles[~touches]]
    extra, count = [rows], len(rows)
    pieces = 0
    for t in np.nonzero(touches & ~within)[0]:
        triangle = [rows[i] for i in part.triangles[t]]
        for region in ([(0, True, hx0)], [(0, False, hx1)], [(0, False, hx0), (0, True, hx1), (1, True, hy0)], [(0, False, hx0), (0, True, hx1), (1, False, hy1)]):
            polygon = triangle
            for axis, below, value in region:
                polygon = cut(polygon, axis, below, value)
                if len(polygon) < 3:
                    break
            if len(polygon) < 3:
                continue
            extra.append(np.array(polygon))
            kept.append(np.array([[count, count + k, count + k + 1] for k in range(1, len(polygon) - 1)], np.uint32))
            count += len(polygon)
            pieces += len(polygon) - 2
    return np.concatenate(extra), np.concatenate(kept), int(touches.sum()), pieces


def in_season(photo):
    """The patch's photograph in the scenery's season. The survey photographed the ground with the
    leaves off and the grass dormant; the scenery around it, and the surface the patch's shape
    comes from, are of summer. Where the photograph is the tan of dormant growth it takes the
    scenery's color at that place and keeps its own fine detail: its brightness relative to the
    growth around it. Pavement, roofs, paint and vehicles are not tan and stay as photographed."""
    spacing = 1.0
    theirs, known = surroundings.photographs(scenery, (x0, y0, x1, y1), spacing)
    theirs = pushed(theirs)
    ny, nx = known.shape
    mine = cv2.resize(np.ascontiguousarray(photo), (nx, ny), interpolation=cv2.INTER_AREA).astype(np.float32)

    def tan(rgb):
        grey = np.maximum(rgb @ LUMA, 1.0)
        warm, yellow = (rgb[..., 0] - rgb[..., 1]) / grey, (rgb[..., 1] - rgb[..., 2]) / grey
        inside = lambda value, low, high, soft: np.clip((value - low) / soft, 0, 1) * np.clip((high - value) / soft, 0, 1)
        return inside(warm, 0.012, 0.17, 0.02) * inside(yellow, 0.028, 0.30, 0.025) * np.clip((grey - 25) / 30, 0, 1)
    weight = tan(mine) * known
    # Around each place, what dormant growth looks like in the photograph and what the scenery shows there.
    spread = lambda field: cv2.GaussianBlur(field, (0, 0), 3.0)
    share = np.maximum(spread(weight), 1e-3)
    around = spread((mine @ LUMA) * weight) / share
    target = spread(theirs * weight[..., None]) / share[..., None]
    out = np.empty(photo.shape, np.uint8)
    rows, columns = photo.shape[:2]
    cx = ((np.arange(columns, dtype=np.float32) + 0.5) * nx / columns - 0.5)[None, :]
    changed = 0.0
    for start in range(0, rows, 1024):
        stop = min(rows, start + 1024)
        strip = np.asarray(photo[start:stop], np.float32)
        map_x = np.repeat(cx, stop - start, 0)
        map_y = np.repeat(((np.arange(start, stop, dtype=np.float32) + 0.5) * ny / rows - 0.5)[:, None], columns, 1)
        at = lambda field: cv2.remap(field, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w = tan(strip) * np.clip(at(share) * 4, 0, 1) * at(known.astype(np.float32))
        detail = np.clip((strip @ LUMA) / np.maximum(at(around), 1.0), 0.35, 1.9)
        strip += w[..., None] * (detail[..., None] * at(target) - strip)
        out[start:stop] = np.clip(strip, 0, 255)
        changed += float(w.sum())
    print(f"photograph put in the scenery's season: {100 * changed / (rows * columns):.0f}% of it was dormant growth")
    return out


def cleared(photo):
    """Paint the pavement over each parked aircraft and each car and its shadow, in place
    (world/parked.py's parked.npz, world/cars.py's cars.npz): a model stands there now, and would
    otherwise stand on a picture of itself."""
    grain = np.random.default_rng(3)
    covers = []
    for name in ("parked.npz", "cars.npz"):
        if os.path.exists(os.path.join(folder, name)):
            marked = np.load(os.path.join(folder, name))
            covers += [(r0, c0, marked[f"cover{index}"]) for index, (r0, c0) in enumerate(marked["corners"])]
    # A tower's cab too: the photograph shows it from above, lying where the tower's foot is.
    texel = (x1 - x0) / photo.shape[1]
    for tower in json.load(open(os.path.join(folder, "stand.json"))).get("towers", []):
        reach = int((1.2 * tower["radius"] + 3.0) / texel)
        r0, c0 = int((y1 - tower["north"]) / texel) - reach, int((tower["east"] - x0) / texel) - reach
        if r0 < 0 or c0 < 0 or r0 + 2 * reach + 1 > photo.shape[0] or c0 + 2 * reach + 1 > photo.shape[1]:
            continue
        rr, cc = np.mgrid[-reach:reach + 1, -reach:reach + 1]
        covers.append((r0, c0, (np.hypot(rr, cc) <= reach).astype(np.uint8)))
    for r0, c0, cover in covers:
        rows, columns = np.nonzero(cover)
        if len(rows) == 0:
            continue
        a, b = max(0, rows.min() - 16), min(cover.shape[0], rows.max() + 17)
        c, d = max(0, columns.min() - 16), min(cover.shape[1], columns.max() + 17)
        window = photo[r0 + a:r0 + b, c0 + c:c0 + d]
        mask = np.ascontiguousarray(cover[a:b, c:d])
        filled = cv2.inpaint(np.ascontiguousarray(window), mask, 5, cv2.INPAINT_TELEA).astype(np.float32)
        # Pavement is not smooth: give what was painted in the grain of what is around it.
        rough = np.asarray(window, np.float32) - cv2.GaussianBlur(np.asarray(window, np.float32), (0, 0), 2.0)
        spread = float(np.std(rough[mask == 0])) if (mask == 0).any() else 2.0
        noise = cv2.GaussianBlur(grain.normal(0, 1, mask.shape).astype(np.float32), (0, 0), 0.8) * 2.2 * min(spread, 6.0)
        filled += noise[..., None]
        soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)[..., None]
        window[:] = np.clip(window * (1 - soft) + filled * soft, 0, 255).astype(np.uint8)


def unshaded(photo):
    """Take the buildings' shadows out of the photograph, in place: where world/stand.py found ground
    in shade (shade.png), make it as bright as the sunlit ground beside it. Whoever draws the
    patch casts the shadows again, from wherever its sun stands."""
    path = os.path.join(folder, "shade.png")
    if not os.path.exists(path):
        return
    shade = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    ratio = np.array(json.load(open(os.path.join(folder, "stand.json"))).get("shade_of_sunlit", [0.4, 0.42, 0.48]), np.float32)
    rows, columns = photo.shape[:2]
    for start in range(0, rows, 1024):
        stop = min(rows, start + 1024)
        a, b = int(start * shade.shape[0] / rows), min(shade.shape[0], int(np.ceil(stop * shade.shape[0] / rows)) + 1)
        part = cv2.resize(shade[a:b], (columns, int(round((b - a) * rows / shade.shape[0]))), interpolation=cv2.INTER_LINEAR)[:stop - start].astype(np.float32) / 255
        # A point that holds a share of shade shows that much less of the sun's part of its light.
        photo[start:stop] = np.clip(photo[start:stop] * (1 - part[..., None] * (1 - ratio)) ** (-1 / 2.2), 0, 255)


def write_far():
    hole = (x0 + 0.5, y0 + 0.5, x1 - 0.5, y1 - 0.5)
    out = glb.File()
    out.images = []
    for mime, data in scenery.images:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
        ok, encoded = cv2.imencode(".jpg", np.clip(pushed(image[..., ::-1])[..., ::-1], 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        out.images.append(("image/jpeg", encoded.tobytes()))
    out.materials = scenery.materials
    for i in photographed:
        out.materials[i].unlit = True
    removed = 0
    redrawn = tuple(n for n in (config["scenery"].get("canopy"), config["scenery"].get("trunks")) if n)
    for node in scenery.nodes:
        if redrawn and node.name.startswith(redrawn):
            continue                                   # trees: drawn as tree models where these stand (world/stand.py)
        parts = []
        for part in node.parts:
            rows, triangles, gone, pieces = without_patch(part, hole)
            removed += gone - pieces
            if len(triangles) == 0:
                continue
            used, inverse = np.unique(triangles.reshape(-1), return_inverse=True)
            rows = rows[used]
            column = 3
            normals = uvs = None
            if part.normals is not None:
                normals = glb.to_gltf(rows[:, column:column + 3])
                column += 3
            if part.uvs is not None:
                uvs = rows[:, column:column + 2]
            parts.append(glb.Part(glb.to_gltf(rows[:, :3]), inverse.reshape(-1, 3), part.material, normals, uvs))
        if parts:
            out.nodes.append(glb.Node(node.name, parts))
    path = os.path.join(folder, "far.glb")
    glb.write(path, out)
    print(f"far.glb: {out.triangles():,} triangles in {len(out.nodes)} nodes ({scenery.triangles():,} before the patch was cut out), {os.path.getsize(path) / 1e6:.0f} MB")


# --- the surveyed patch ------------------------------------------------------------------------------
def write_ground():
    surface = np.load(os.path.join(folder, "bare.npy"))                         # south row first, m above the datum
    photo = np.load(os.path.join(folder, "photo.npy"), mmap_mode="r")           # north row first
    texel = (x1 - x0) / photo.shape[1]
    nbx, nby = (surface.shape[1] - 1) // B, (surface.shape[0] - 1) // B
    nx, ny = nbx * B + 1, nby * B + 1
    # Resample so that the patch is a whole number of blocks, corner to corner.
    mx, my = np.meshgrid(np.linspace(0, surface.shape[1] - 1, nx, dtype=np.float32), np.linspace(0, surface.shape[0] - 1, ny, dtype=np.float32))
    H = cv2.remap(surface, mx, my, cv2.INTER_LINEAR)
    del mx, my
    dx, dy = (x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1)

    # Meet the scenery at the border.
    far, spacing = far_heights()
    gx, gy = np.meshgrid(np.linspace(0, far.shape[1] - 1, nx, dtype=np.float32), np.linspace(0, far.shape[0] - 1, ny, dtype=np.float32))
    far = cv2.remap(far, gx, gy, cv2.INTER_LINEAR)
    del gx, gy
    known = far > -1e8
    inward = np.minimum.outer(np.minimum(np.arange(ny), np.arange(ny)[::-1]) * dy, np.minimum(np.arange(nx), np.arange(nx)[::-1]) * dx)
    weight = np.clip(1 - inward / MARGIN, 0, 1).astype(np.float32)
    weight = weight * weight * (3 - 2 * weight) * known
    border = np.concatenate([H[0], H[-1], H[:, 0], H[:, -1]]), np.concatenate([far[0], far[-1], far[:, 0], far[:, -1]])
    print(f"at the border the survey stands {np.median(border[0] - border[1]):+.2f} m (median) from the scenery, {np.abs(border[0] - border[1]).max():.1f} m at most; "
          f"scenery known under {known.mean() * 100:.0f}% of the patch")
    H = (H + weight * (far + LIFT - H)).astype(np.float32)
    del far, known, inward, weight

    blocks = np.lib.stride_tricks.as_strided(H, (nby, nbx, B + 1, B + 1), (B * H.strides[0], B * H.strides[1], H.strides[0], H.strides[1]))
    errors = {}
    for s in STEPS[:-1]:
        m = B // s + 1
        W = np.zeros((B + 1, m), np.float32)
        for i in range(B + 1):
            k, f = divmod(i, s)
            W[i, k] += 1 - f / s
            if f:
                W[i, k + 1] += f / s
        worst = np.zeros((nby, nbx), np.float32)
        for row in range(0, nby, 32):
            chunk = blocks[row:row + 32]
            worst[row:row + 32] = np.abs(np.einsum("ai,yxij,bj->yxab", W, chunk[:, :, ::s, ::s], W) - chunk).max((2, 3))
        errors[s] = worst

    def steps_for(tolerance):
        step = np.ones((nby, nbx), np.int32)
        for s in STEPS[-2::-1]:                      # 2, 4, 8, 16: each needs the finer ones to hold too
            step = np.where((errors[s] < tolerance) & (step == s // 2), s, step)
        return step

    for tolerance in (0.05, 0.07, 0.10, 0.13, 0.16, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.0):
        step = steps_for(tolerance)
        count = int((2 * (B // step) ** 2).sum())
        if count <= args.triangles:
            break
    shares = {s: float((step == s).mean()) for s in STEPS}
    print(f"tolerance {tolerance} m: {count:,} triangles; blocks by spacing " + ", ".join(f"{s}: {shares[s] * 100:.0f}%" for s in STEPS))

    # Tiles: whole blocks each, and a window of the photograph with a margin around them.
    tiles_x = int(np.ceil(photo.shape[1] / (args.tile - 8)))
    tiles_y = int(np.ceil(photo.shape[0] / (args.tile - 8)))
    per_x, per_y = int(np.ceil(nbx / tiles_x)), int(np.ceil(nby / tiles_y))
    out = glb.File()
    parts = []
    neighbor = np.pad(step, 1, mode="edge")
    photo = np.array(photo)
    cleared(photo)
    unshaded(photo)
    if args.season == "scenery":
        photo = in_season(photo)
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            bx0, bx1, by0, by1 = tx * per_x, min(nbx, (tx + 1) * per_x), ty * per_y, min(nby, (ty + 1) * per_y)
            # Photograph window, in texels from its north-west corner.
            wx0 = max(0, int(np.floor(bx0 * B * dx / texel)) - 4)
            wx1 = min(photo.shape[1], int(np.ceil(bx1 * B * dx / texel)) + 4)
            wy0 = max(0, int(np.floor((y1 - y0 - by1 * B * dy) / texel)) - 4)
            wy1 = min(photo.shape[0], int(np.ceil((y1 - y0 - by0 * B * dy) / texel)) + 4)
            ok, jpeg = cv2.imencode(".jpg", np.ascontiguousarray(photo[wy0:wy1, wx0:wx1, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 93])
            assert ok
            out.images.append(("image/jpeg", jpeg.tobytes()))
            out.materials.append(glb.Material(f"photograph {tx},{ty}", roughness=0.9, image=len(out.images) - 1, unlit=True))
            positions, normals, uvs, colors, triangles, base = [], [], [], [], [], 0
            local = step[by0:by1, bx0:bx1]
            for s in STEPS:
                by, bx = np.nonzero(local == s)
                if len(by) == 0:
                    continue
                by, bx = by + by0, bx + bx0
                m = B // s + 1
                jj, ii = np.meshgrid(np.arange(m) * s, np.arange(m) * s)           # ii: row offset, jj: column offset
                rows = (by[:, None, None] * B + ii).astype(np.int64)               # (K, m, m)
                cols = (bx[:, None, None] * B + jj).astype(np.int64)
                z = H[rows, cols]
                # Borders shared with a coarser block follow that block's edge.
                along = np.arange(m)
                for side, (oy, ox) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):   # west, east, south, north
                    other = neighbor[by + 1 + oy, bx + 1 + ox]
                    for n in STEPS:
                        chosen = np.nonzero(other == n)[0]
                        if n <= s or len(chosen) == 0:
                            continue
                        ratio = n // s
                        line = (z[chosen, :, 0], z[chosen, :, -1], z[chosen, 0, :], z[chosen, -1, :])[side]
                        k, f = along // ratio, (along % ratio) / ratio
                        coarse = line[:, ::ratio]
                        fixed = coarse[:, k] * (1 - f) + coarse[:, np.minimum(k + 1, coarse.shape[1] - 1)] * f
                        if side == 0:
                            z[chosen, :, 0] = fixed
                        elif side == 1:
                            z[chosen, :, -1] = fixed
                        elif side == 2:
                            z[chosen, 0, :] = fixed
                        else:
                            z[chosen, -1, :] = fixed
                px, py = x0 + cols * dx, y0 + rows * dy
                slope_x = (H[rows, np.minimum(cols + 1, nx - 1)] - H[rows, np.maximum(cols - 1, 0)]) / (2 * dx)
                slope_y = (H[np.minimum(rows + 1, ny - 1), cols] - H[np.maximum(rows - 1, 0), cols]) / (2 * dy)
                normal = np.stack([-slope_x, -slope_y, np.ones_like(slope_x)], -1)
                normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
                u = ((px - x0) / texel - wx0) / (wx1 - wx0)
                v = ((y1 - py) / texel - wy0) / (wy1 - wy0)
                grid = (np.arange(m - 1)[:, None] * m + np.arange(m - 1)[None, :]).reshape(-1)
                quad = np.concatenate([np.stack([grid, grid + 1, grid + m + 1], 1), np.stack([grid, grid + m + 1, grid + m], 1)])
                index = base + (np.arange(len(by)) * m * m)[:, None, None] + quad[None]
                block_positions = np.stack([px, py, z], -1).reshape(-1, 3)
                block_normals = normal.reshape(-1, 3)
                block_uvs = np.stack([u, v], -1).reshape(-1, 2)
                block_colors = np.ones((rows.size, 3), np.float32)
                positions.append(block_positions)
                normals.append(block_normals)
                uvs.append(block_uvs)
                colors.append(block_colors)
                triangles.append(index.reshape(-1, 3))
                base += len(block_positions)
                # A skirt under the patch's own border.
                for edge, mask in (((slice(None), 0), bx == 0), ((slice(None), m - 1), bx == nbx - 1), ((0, slice(None)), by == 0), ((m - 1, slice(None)), by == nby - 1)):
                    chosen = np.nonzero(mask)[0]
                    if len(chosen) == 0:
                        continue
                    pick = lambda a: a[(chosen,) + edge]                                   # (K', m)
                    top = np.stack([pick(px), pick(py), pick(z)], -1)
                    bottom = top - np.array([0, 0, SKIRT], np.float32)
                    count = len(chosen) * m
                    positions.append(np.concatenate([top.reshape(-1, 3), bottom.reshape(-1, 3)]))
                    normals.append(np.tile(pick(normal).reshape(-1, 3), (2, 1)))
                    uvs.append(np.tile(np.stack([pick(u), pick(v)], -1).reshape(-1, 2), (2, 1)))
                    colors.append(np.ones((2 * count, 3), np.float32))
                    a = (np.arange(len(chosen)) * m)[:, None] + np.arange(m - 1)[None, :]
                    a = base + a.reshape(-1)
                    triangles.append(np.concatenate([np.stack([a, a + 1, a + count + 1], 1), np.stack([a, a + count + 1, a + count], 1)]))
                    base += 2 * count
            parts.append(glb.Part(glb.to_gltf(np.concatenate(positions)), np.concatenate(triangles), len(out.materials) - 1,
                                  glb.to_gltf(np.concatenate(normals)), np.concatenate(uvs), np.concatenate(colors)))
            print(f"  tile {tx},{ty}: {wx1 - wx0}x{wy1 - wy0} texels, {len(parts[-1].triangles):,} triangles, {len(parts[-1].positions):,} vertices")
    out.nodes.append(glb.Node(f"{name} surveyed ground", parts))
    path = os.path.join(folder, "ground.glb")
    glb.write(path, out)
    print(f"ground.glb: {out.triangles():,} triangles, {len(out.images)} photograph tiles, {os.path.getsize(path) / 1e6:.0f} MB")
    json.dump({"tolerance_m": tolerance, "triangles": out.triangles(), "block_cells": B, "spacing_m": [dx, dy],
               "blocks_by_spacing": shares, "tiles": len(out.images)}, open(os.path.join(folder, "ground.json"), "w"), indent=1)


if args.only in ("", "far"):
    write_far()
if args.only in ("", "ground"):
    write_ground()
