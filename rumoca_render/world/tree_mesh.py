#!/usr/bin/env python3
"""Broadleaf trees to plant: each a trunk, limbs and a crown of leaf cards, at three levels of detail.

    world/tree_mesh.py [out/world/trees]

A crown is a few dozen lobes, the rounded masses of foliage at the ends of the limbs, set on and
inside an uneven egg-shaped envelope. Each lobe is a cloud of flat cards. A card is not drawn
whole: its material's alpha is below one (glTF's cut-out), and the renderer's surface kernel
paints leaves on it and discards what lies between them. What a card's vertices carry is for that
kernel and the vertex kernel before it:

  normal   from the lobe's middle outward, so a lobe is lit as a rounded mass; its length is how
           far out in the lobe the card sits (1 at the lobe's surface)
  color    the card's place in the crown, 0.5 + 0.5 * (east, north, up from the crown's middle,
           each over the crown's half-extent): how deep in the crown it sits decides how much sun
           and sky reach it, and it tells one card's leaves from another's
  uv       (0,0) to (1,1) across the card

Bark carries a grey vertex color that darkens it inside the crown. Every tree is 10 m tall with
its base at the origin, up along +z; a place's scale makes it the tree that stands there
(world/stand.py). The coarser levels keep the same lobes with fewer, larger cards, so a tree
keeps its outline as it changes level. trees.json lists the kinds and their crown sizes."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
named = [a for a in sys.argv[1:] if not a.startswith("--")]
folder = named[0] if named else os.path.join(ROOT, "out", "world", "trees")
HEIGHT = 10.0

# kind -> crown radius, height of the crown's base, lobes, leaf color, and how upright the limbs are
KINDS = {
    "oak": dict(radius=4.6, base=1.9, lobes=54, leaf=(0.070, 0.118, 0.030), upright=0.25, seed=11),
    "maple": dict(radius=3.9, base=1.7, lobes=48, leaf=(0.062, 0.128, 0.034), upright=0.45, seed=23),
    "ash": dict(radius=3.0, base=2.3, lobes=40, leaf=(0.078, 0.122, 0.040), upright=0.70, seed=37),
    "elm": dict(radius=4.2, base=2.7, lobes=46, leaf=(0.056, 0.104, 0.030), upright=0.55, seed=51),
    "shrub": dict(radius=5.2, base=0.6, lobes=26, leaf=(0.066, 0.112, 0.036), upright=0.30, seed=67),
}
# level -> cards per lobe, card edge in m, share of the lobes kept, sides of a limb
LEVELS = [dict(cards=26, edge=1.05, lobes=1.0, sides=6, twigs=True),
          dict(cards=6, edge=2.1, lobes=1.0, sides=4, twigs=False),
          dict(cards=3, edge=4.4, lobes=0.34, sides=3, twigs=False)]
BARK = (0.105, 0.082, 0.060)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def sphere(rng, n):
    return unit(rng.normal(size=(n, 3)))


def spread(n, rng):
    """n directions evenly over a sphere, turned at random."""
    k = np.arange(n) + 0.5
    polar, turn = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k + rng.uniform(0, 6.28)
    return np.stack([np.sin(polar) * np.cos(turn), np.sin(polar) * np.sin(turn), np.cos(polar)], -1)


def tube(path, radii, sides):
    """A tube along a path (K, 3) with a radius at each point: positions, normals, triangles."""
    path, radii = np.asarray(path, np.float64), np.asarray(radii, np.float64)
    along = unit(np.gradient(path, axis=0))
    side = unit(np.cross(along, np.where(np.abs(along[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])))
    other = np.cross(along, side)
    angle = 2 * np.pi * np.arange(sides) / sides
    ring = np.cos(angle)[None, :, None] * side[:, None] + np.sin(angle)[None, :, None] * other[:, None]
    positions = path[:, None] + radii[:, None, None] * ring
    i, j = np.meshgrid(np.arange(len(path) - 1), np.arange(sides), indexing="ij")
    a, b = i * sides + j, i * sides + (j + 1) % sides
    triangles = np.concatenate([np.stack([a, b, b + sides], -1).reshape(-1, 3), np.stack([a, b + sides, a + sides], -1).reshape(-1, 3)])
    return positions.reshape(-1, 3), ring.reshape(-1, 3), triangles


def bent(a, b, lift, points, rng):
    """A limb's path from a to b: a curve that leaves a more upright than the straight line."""
    t = np.linspace(0, 1, points)[:, None]
    middle = 0.5 * (a + b) + np.array([0, 0, lift]) * np.linalg.norm(b - a) + rng.normal(0, 0.03, 3) * np.linalg.norm(b - a)
    return (1 - t) ** 2 * a + 2 * t * (1 - t) * middle + t ** 2 * b


def groups(points, k, rng):
    """k-means: which of k groups each point falls in."""
    centers = points[rng.choice(len(points), k, replace=False)]
    for _ in range(12):
        label = np.argmin(((points[:, None] - centers[None]) ** 2).sum(-1), 1)
        for g in range(k):
            if (label == g).any():
                centers[g] = points[label == g].mean(0)
    return label


def tree(kind):
    spec = KINDS[kind]
    rng = np.random.default_rng(spec["seed"])
    radius, base = spec["radius"], spec["base"]
    half = np.array([radius, radius, 0.5 * (HEIGHT - base)])
    middle = np.array([0, 0, base + half[2]])
    # The envelope: an egg, wider below its middle, pushed in and out by a few broad bumps.
    bumps = sphere(rng, 6), rng.uniform(-0.22, 0.30, 6)

    def reach(d):
        swell = 1 + sum(w * np.clip(d @ b, 0, 1) ** 2 for b, w in zip(*bumps))
        return swell * (1 - 0.20 * d[:, 2])

    outer = spread(int(spec["lobes"] * 1.25), rng)
    outer = unit(outer + rng.normal(0, 0.10, outer.shape))
    outer = outer[outer[:, 2] > -0.62][:spec["lobes"]]
    inner = sphere(rng, max(4, spec["lobes"] // 7))
    inner[:, 2] = np.abs(inner[:, 2]) * 0.6
    direction = np.concatenate([outer, unit(inner)])
    depth = np.concatenate([rng.uniform(0.66, 0.90, len(outer)), rng.uniform(0.20, 0.48, len(inner))])
    lobe_center = middle + (depth * reach(direction))[:, None] * direction * half
    lobe_radius = rng.uniform(0.27, 0.36, len(direction)) * radius * (0.75 + 0.25 * depth)
    order = rng.permutation(len(direction))

    def inside(p):
        """A point's place in the crown: its offset from the middle over the half-extent."""
        return np.clip((p - middle) / (half * 1.08), -1, 1)

    # The limbs: the trunk, a main limb toward each group of lobes, and a twig to every lobe.
    label = groups(lobe_center, min(6, max(3, len(direction) // 9)), rng)
    top = np.array([rng.normal(0, 0.15), rng.normal(0, 0.15), base + 0.42 * (HEIGHT - base) * (0.6 + 0.4 * spec["upright"])])
    girth = 0.017 * HEIGHT * (0.85 + 0.3 * radius / 4.0)
    trunk = bent(np.zeros(3), top, 0.0, 7, rng)
    trunk[:, :2] += np.linspace(0, 1, 7)[:, None] ** 2 * rng.normal(0, 0.10, 2)
    limbs = [(trunk, np.linspace(1.0, 0.55, 7) * girth * np.array([1.45, 1.12, 1, 1, 1, 1, 1]), "trunk")]
    for g in np.unique(label):
        mine = np.nonzero(label == g)[0]
        target = lobe_center[mine].mean(0)
        start = trunk[int(rng.integers(3, 7))]
        fork = start + (0.52 + 0.1 * rng.random()) * (target - start)
        limbs.append((bent(start, fork, 0.10 + 0.25 * spec["upright"], 5, rng), np.linspace(0.50, 0.30, 5) * girth, "limb"))
        for lobe in mine:
            limbs.append((bent(fork, lobe_center[lobe], 0.12, 4, rng), np.linspace(0.20, 0.05, 4) * girth, "twig"))

    files = []
    for level, cut in enumerate(LEVELS):
        kept = order[:max(4, int(round(cut["lobes"] * len(order))))]
        # With fewer lobes, each stands for more of the crown.
        grow = (len(order) / len(kept)) ** 0.42
        positions, normals, uvs, colors = [], [], [], []
        for lobe in kept:
            n, c, r = cut["cards"], lobe_center[lobe], lobe_radius[lobe] * grow
            away = unit(c - middle)
            # Cards lie on the lobe's outer side more than its inner, and face mostly outward.
            out = unit(sphere(rng, n) + 0.75 * away)
            far = rng.uniform(0.30, 1.0, n) ** 0.5
            at = c + (far * r)[:, None] * out * [1, 1, 0.82]
            facing = unit(0.55 * out + 0.45 * sphere(rng, n) + [0, 0, 0.22])
            first = unit(np.cross(facing, sphere(rng, n)))
            second = np.cross(facing, first)
            edge = cut["edge"] * rng.uniform(0.82, 1.22, n) * min(1.0, 0.55 + 0.45 * grow)
            place = inside(at)
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                corner = at + 0.5 * edge[:, None] * (sx * first + sy * second)
                # A little cupping, so that no card is seen as a flat sheet.
                corner += 0.08 * edge[:, None] * facing * (sx * sy)
                positions.append(corner)
                normals.append(unit(0.75 * unit(corner - c) + 0.25 * out) * np.clip(far, 0.3, 1.0)[:, None])
                uvs.append(np.tile([0.5 + 0.5 * sx, 0.5 + 0.5 * sy], (n, 1)))
                colors.append(0.5 + 0.5 * place)
        count = len(positions) // 4 * cut["cards"]
        # Four corner arrays per lobe, each of `cards` rows: gather them card by card.
        stack = lambda rows: np.stack([np.concatenate(rows[k::4]) for k in range(4)], 1).reshape(-1, rows[0].shape[1])
        positions, normals, uvs, colors = stack(positions), stack(normals), stack(uvs), stack(colors)
        quad = 4 * np.arange(len(positions) // 4)[:, None]
        triangles = np.concatenate([quad + [0, 1, 2], quad + [0, 2, 3]])
        out_file = glb.File()
        out_file.materials = [glb.Material(f"{kind} leaves", spec["leaf"] + (0.5,), 0.0, 0.5), glb.Material("bark", BARK + (1.0,), 0.0, 0.9)]
        parts = [glb.Part(glb.to_gltf(positions), triangles, 0, glb.to_gltf(normals), uvs, colors)]
        bp, bn, bc, bt, offset = [], [], [], [], 0
        for path, radii, what in limbs:
            if what == "twig" and not cut["twigs"]:
                continue
            if level == 2 and what != "trunk":
                continue
            p, n, t = tube(path, radii, cut["sides"])
            deep = np.linalg.norm(inside(p), axis=1)
            below = np.clip((base + 0.4 - p[:, 2]) / 1.2, 0, 1)        # the bare trunk under the crown
            shade = np.maximum(below, 0.22 + 0.5 * np.clip(deep - 0.55, 0, 0.45) / 0.45)
            bp.append(p), bn.append(n), bc.append(np.repeat(shade[:, None], 3, 1)), bt.append(t + offset)
            offset += len(p)
        parts.append(glb.Part(glb.to_gltf(np.concatenate(bp)), np.concatenate(bt), 1, glb.to_gltf(np.concatenate(bn)), None, np.concatenate(bc)))
        out_file.nodes.append(glb.Node(f"{kind} {level}", parts))
        path = os.path.join(folder, f"{kind}_{level}.glb")
        glb.write(path, out_file)
        files.append(os.path.basename(path))
        print(f"{os.path.basename(path)}: {count} cards, {out_file.triangles():,} triangles")
    return {"radius": radius, "base": base, "height": HEIGHT, "levels": files}


os.makedirs(folder, exist_ok=True)
json.dump({kind: tree(kind) for kind in KINDS}, open(os.path.join(folder, "trees.json"), "w"), indent=1)
