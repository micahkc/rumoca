#!/usr/bin/env python3
"""Cars to stand in a car park: models of the kinds a photograph of one shows.

    world/car_mesh.py [out/world/cars]

Writes, for each kind, <kind>_0.glb and a lighter <kind>_1.glb for far away, and cars.json with
each kind's length, width and height:

    sedan, hatch, suv, pickup, van

Axes are forward, left, up, in metres; the origin is on the ground under the middle. The paint is
white, so that the tint of the place a car is set at is its color; the other materials are named
"(as is)" and keep their own. These are no particular cars: each is a side view (how high the
bodywork stands along its length), a plan that narrows to the ends, and a section that leans in
above the waist, which is what a car is from the height a small drone flies at.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb

from shapes import finish, loft, pchip, revolve, split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "world", "cars")

ORDER = ["paint", "glass", "tire", "metal", "dark", "lamp", "tail"]
MATERIALS = [glb.Material("paint", (0.90, 0.90, 0.90, 1), 0.0, 0.14), glb.Material("glazing (as is)", (0.020, 0.028, 0.034, 1), 0.0, 0.05),
             glb.Material("tire (as is)", (0.020, 0.020, 0.020, 1), 0.0, 0.92), glb.Material("wheel (as is)", (0.36, 0.37, 0.39, 1), 0.5, 0.38),
             glb.Material("trim (as is)", (0.028, 0.028, 0.030, 1), 0.0, 0.55), glb.Material("lamp (as is)", (0.74, 0.74, 0.70, 1), 0.0, 0.12),
             glb.Material("tail lamp (as is)", (0.20, 0.008, 0.007, 1), 0.0, 0.20)]

# Along each, from the tail (0) to the nose (1): how high the bodywork's top stands, m. Then where
# glass is: the rear window, the windscreen, the side windows; the posts between side windows; a
# pickup's bed; the axles; and the sizes.
KINDS = {
    "sedan": dict(size=(4.70, 1.82), clear=0.19, waist=0.93, wheel=0.33, axles=(0.185, 0.80),
                  top=[(0, 0.86), (0.015, 0.98), (0.15, 1.03), (0.30, 1.43), (0.53, 1.45), (0.69, 1.03), (0.97, 0.84), (1, 0.66)],
                  rear=(0.15, 0.30), screen=(0.53, 0.69), side=(0.27, 0.57), posts=(0.42,)),
    "hatch": dict(size=(4.10, 1.76), clear=0.18, waist=0.95, wheel=0.32, axles=(0.17, 0.80),
                  top=[(0, 0.95), (0.02, 1.08), (0.14, 1.44), (0.50, 1.47), (0.67, 1.05), (0.97, 0.86), (1, 0.68)],
                  rear=(0.02, 0.14), screen=(0.50, 0.67), side=(0.11, 0.55), posts=(0.36,)),
    "suv": dict(size=(4.75, 1.90), clear=0.24, waist=1.08, wheel=0.38, axles=(0.18, 0.80),
                top=[(0, 1.05), (0.015, 1.20), (0.09, 1.68), (0.52, 1.72), (0.68, 1.20), (0.97, 1.02), (1, 0.80)],
                rear=(0.015, 0.09), screen=(0.52, 0.68), side=(0.07, 0.56), posts=(0.26, 0.41)),
    "pickup": dict(size=(5.70, 1.98), clear=0.28, waist=1.15, wheel=0.40, axles=(0.17, 0.80),
                   top=[(0, 1.12), (0.01, 1.17), (0.355, 1.17), (0.375, 1.80), (0.40, 1.84), (0.56, 1.84), (0.68, 1.24), (0.97, 1.12), (1, 0.85)],
                   rear=(0.355, 0.375), screen=(0.56, 0.68), side=(0.385, 0.59), posts=(0.49,), bed=(0.03, 0.345)),
    "van": dict(size=(5.30, 1.98), clear=0.24, waist=1.10, wheel=0.36, axles=(0.18, 0.83),
                top=[(0, 1.05), (0.01, 1.90), (0.03, 1.98), (0.78, 2.00), (0.88, 1.12), (0.98, 0.98), (1, 0.75)],
                rear=(0.0, 0.0), screen=(0.78, 0.88), side=(0.66, 0.80), posts=()),
}


class Car:
    def __init__(self, kind):
        self.kind = KINDS[kind]
        self.length, self.width = self.kind["size"]
        self.pieces = {name: [] for name in ORDER}
        marks = np.array(self.kind["top"])
        # The side view runs smoothly through its marks, a little rounder than straight lines between them.
        self.top = lambda t: 0.5 * np.interp(t, marks[:, 0], marks[:, 1]) + 0.5 * pchip(np.atleast_1d(np.asarray(t, np.float64)), marks[:, 0], marks[:, 1]).reshape(np.shape(t))

    def add(self, material, positions, triangles):
        self.pieces[material].append((np.asarray(positions, np.float64), np.asarray(triangles, np.int64)))

    def half_width(self, t):
        """Half the width in plan: fullest amidships, drawn in toward the ends and rounded at the corners."""
        d = np.minimum(t, 1 - t) / 0.05
        corner = np.sqrt(np.clip(1 - (1 - np.minimum(d, 1)) ** 2, 0, 1))
        return self.width / 2 * (1 - 0.07 * np.abs(2 * t - 1) ** 3) * (0.74 + 0.26 * corner)

    def waist(self, t):
        return np.minimum(self.kind["waist"] - 0.05 * np.abs(2 * t - 1) ** 2, self.top(t) - 0.10)

    def roof_half_width(self, t):
        cabin = np.clip((self.top(t) - self.waist(t) - 0.10) / 0.35, 0, 1)
        return self.half_width(t) * (0.96 - 0.14 * cabin)

    def ring(self, t):
        w, wr, low, shoulder, high = self.half_width(t), self.roof_half_width(t), self.kind["clear"], self.waist(t), self.top(t)
        middle = max(low + 0.26, 0.5 * (low + shoulder))
        half = [(0.0, low), (0.80 * w, low), (0.955 * w, low + 0.06), (0.99 * w, low + 0.18), (w, middle), (0.99 * w, shoulder - 0.07), (0.965 * w, shoulder),
                (0.5 * (0.965 * w + wr) + 0.01, 0.5 * (shoulder + high) - 0.02), (wr, high - 0.075), (0.93 * wr, high - 0.022), (0.70 * wr, high + 0.004), (0.0, high + 0.022)]
        around = half + [(-y, z) for y, z in half[-2:0:-1]]
        x = (t - 0.5) * self.length
        return [(x, y, z) for y, z in around]

    def body(self, along):
        kind = self.kind
        fixed = {0.0, 1.0, *[t for t, _ in kind["top"]], *kind["rear"], *kind["screen"], *kind["side"], *kind.get("bed", ())}
        for post in kind["posts"]:
            fixed |= {post - 0.05 / self.length, post + 0.05 / self.length}
        stations = np.unique(np.round(np.concatenate([np.linspace(0, 1, along), sorted(fixed)]), 5))
        positions, triangles = loft([self.ring(t) for t in stations])
        within = lambda t, span: span[0] < t < span[1]

        def what(middle):
            t = middle[0] / self.length + 0.5
            y, z = abs(middle[1]), middle[2]
            if z < kind["clear"] + 0.09:
                return "dark"
            if z > self.top(t) - 0.07 and y < self.roof_half_width(t) * 0.99:
                if within(t, kind["rear"]) or within(t, kind["screen"]):
                    return "glass"
                if "bed" in kind and within(t, kind["bed"]) and y < self.half_width(t) - 0.14:
                    return "dark"
                return "paint"
            if self.waist(t) + 0.012 < z < self.top(t) - 0.085 and within(t, kind["side"]) and not any(abs(t - post) < 0.05 / self.length for post in kind["posts"]):
                return "glass"
            return "paint"

        for label, (p, tri) in split(positions, triangles, what).items():
            self.add(label, p, tri)

    def panel(self, material, x, y, z0, z1, wide):
        """A flat piece set just proud of an end of the car, facing along it."""
        corners = np.array([(x, y - wide / 2, z0), (x, y + wide / 2, z0), (x, y + wide / 2, z1), (x, y - wide / 2, z1)])
        self.add(material, corners, np.array([(0, 1, 2), (0, 2, 3)]))

    def ends(self):
        kind = self.kind
        nose, tail = kind["top"][-1][1], kind["top"][0][1]
        w = self.width / 2 * 0.74
        front, back = self.length / 2 + 0.012, -self.length / 2 - 0.012
        for side in (-1, 1):
            self.panel("lamp", front, side * 0.66 * w, nose - 0.17, nose - 0.05, 0.42 * w)
            self.panel("tail", back, side * 0.68 * w, tail - 0.22, tail - 0.07, 0.36 * w)
        self.panel("dark", front, 0.0, kind["clear"] + 0.12, nose - 0.21, 1.15 * w)

    def wheels(self, sides):
        r, wide = self.kind["wheel"], 0.24
        for t in self.kind["axles"]:
            x = (t - 0.5) * self.length
            out = float(self.half_width(t))
            for side in (-1, 1):
                center = np.array([x, side * (out - wide / 2 + 0.014), r])
                tire = [(-wide / 2, r * 0.60), (-wide / 2, r * 0.92), (-wide / 4, r), (wide / 4, r), (wide / 2, r * 0.92), (wide / 2, r * 0.60)]
                self.add("tire", *revolve(tire, center, [0.0, 1, 0], sides=sides))
                self.add("metal", *revolve([(-wide / 2 - 0.004, 1e-4), (-wide / 2 - 0.004, r * 0.58), (wide / 2 + 0.004, r * 0.58), (wide / 2 + 0.004, 1e-4)], center, [0.0, 1, 0], sides=max(8, sides - 4)))
                # The arch the wheel stands in: dark, on the body's side.
                angle = np.linspace(0, 2 * np.pi, sides + 1)[:-1]
                rim = np.stack([x + (r + 0.075) * np.cos(angle), np.full(sides, side * (out + 0.004)), np.maximum(r + (r + 0.075) * np.sin(angle), 0.03)], -1)
                fan = np.concatenate([rim, [[x, side * (out + 0.004), r]]])
                self.add("dark", fan, np.array([(k, (k + 1) % sides, sides) for k in range(sides)]))

    def write(self, path):
        file = glb.File()
        file.materials = MATERIALS
        parts, total = [], 0
        for index, name in enumerate(ORDER):
            if not self.pieces[name]:
                continue
            positions, triangles, base = [], [], 0
            for p, t in self.pieces[name]:
                used, inverse = np.unique(t.reshape(-1), return_inverse=True)
                positions.append(p[used])
                triangles.append(inverse.reshape(-1, 3) + base)
                base += len(used)
            p, n, t = finish(np.concatenate(positions), np.concatenate(triangles), crease=34.0)
            total += len(t)
            parts.append(glb.Part(glb.to_gltf(p), t, index, glb.to_gltf(n)))
        file.nodes.append(glb.Node("car", parts))
        glb.write(path, file)
        return total


os.makedirs(folder, exist_ok=True)
sizes = {}
for kind in KINDS:
    counts = []
    for level, (along, sides) in enumerate(((44, 16), (18, 8))):
        car = Car(kind)
        car.body(along)
        car.ends()
        car.wheels(sides)
        counts.append(car.write(os.path.join(folder, f"{kind}_{level}.glb")))
    sizes[kind] = {"length": KINDS[kind]["size"][0], "width": KINDS[kind]["size"][1], "height": max(z for _, z in KINDS[kind]["top"]), "triangles": counts}
json.dump(sizes, open(os.path.join(folder, "cars.json"), "w"), indent=1)
print("cars: " + ", ".join(f"{k} {v['triangles'][0]:,} and {v['triangles'][1]:,} triangles" for k, v in sizes.items()))
