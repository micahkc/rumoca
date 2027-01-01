#!/usr/bin/env python3
"""Light aircraft to stand on an apron: models of the kinds a photograph of an airfield shows parked.

    world/aircraft_mesh.py [out/world/aircraft]

Writes one glTF binary per kind and livery, and aircraft.json with each kind's span and length:

    trainer_{gold,blue,red}   a low-wing, four-seat piston single on a fixed tricycle gear
    highwing                  the same cabin under a strutted wing
    twin                      a cabin twin turboprop with a T-tail

Axes are forward, left, up, in metres; the origin is on the ground under the middle of the wing, so
that a model can be set down on the wing a photograph shows. These are no particular aircraft:
they are what such aircraft look like from the height a small drone flies at.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb

from shapes import CLARK_LOW, CLARK_UP, CLARK_X, finish, loft, pchip, revolve, tube

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "world", "aircraft")

WHITE = (0.86, 0.86, 0.84, 1)
LIVERIES = {"gold": (0.62, 0.40, 0.035, 1), "blue": (0.035, 0.11, 0.36, 1), "red": (0.45, 0.03, 0.03, 1)}
ORDER = ["paint", "accent", "glass", "tire", "metal", "dark"]


def materials(accent):
    return [glb.Material("white paint", WHITE, 0.0, 0.24), glb.Material("accent paint", accent, 0.0, 0.26),
            glb.Material("glazing", (0.022, 0.030, 0.038, 1), 0.0, 0.06), glb.Material("tire", (0.022, 0.022, 0.022, 1), 0.0, 0.92),
            glb.Material("bare metal", (0.62, 0.63, 0.65, 1), 1.0, 0.36), glb.Material("dark paint", (0.03, 0.03, 0.033, 1), 0.0, 0.45)]


class Model:
    def __init__(self):
        self.pieces = {name: [] for name in ORDER}

    def add(self, material, positions, triangles):
        self.pieces[material].append((np.asarray(positions, np.float64), np.asarray(triangles, np.int64)))

    def mirrored(self, material, positions, triangles):
        """A piece and its image in the plane of symmetry."""
        self.add(material, positions, triangles)
        flipped = np.asarray(positions, np.float64) * [1, -1, 1]
        self.add(material, flipped, np.asarray(triangles)[:, ::-1])

    def write(self, path, accent):
        file = glb.File()
        file.materials = materials(accent)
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
            p, n, t = finish(np.concatenate(positions), np.concatenate(triangles), crease=38.0)
            total += len(t)
            parts.append(glb.Part(glb.to_gltf(p), t, index, glb.to_gltf(n)))
        file.nodes.append(glb.Node("aircraft", parts))
        glb.write(path, file)
        return total


def body(model, stations, samples, label, around=48):
    """A fuselage through stations of (x, half-width, underside, top, squareness), painted patch by
    patch as `label(x, y, z, rise)` says of each patch's middle. `rise` counts the patches up a side
    from its widest line to the top, 0 to 1, and down to the underside, 0 to -1: paint that follows
    it follows the skin's own lines, so a stripe or a window's edge runs clean."""
    stations = np.asarray(stations, np.float64)[::-1]
    x = np.asarray(samples, np.float64)
    half, low, high, square = (pchip(x, stations[:, 0], stations[:, k]) for k in (1, 2, 3, 4))
    angle = np.linspace(0, 2 * np.pi, around, endpoint=False)
    c, s = np.cos(angle), np.sin(angle)
    rings = []
    for k in range(len(x)):
        e = 2 / square[k]
        y = half[k] * np.sign(c) * np.abs(c) ** e
        z = 0.5 * (low[k] + high[k]) + 0.5 * (high[k] - low[k]) * np.sign(s) * np.abs(s) ** e
        rings.append(np.stack([np.full_like(y, x[k]), y, z], -1))
    rings = np.array(rings)
    positions, triangles = loft(rings)
    count = (len(x) - 1) * around
    station, point = np.divmod(np.arange(count), around)
    middle = 0.25 * (rings[station, point] + rings[station, (point + 1) % around] + rings[station + 1, point] + rings[station + 1, (point + 1) % around])
    turn = (point + 0.5) / around                 # 0 at the left side's widest line, a quarter at the top
    rise = np.where(turn < 0.5, 1 - np.abs(turn - 0.25) / 0.25, -(1 - np.abs(turn - 0.75) / 0.25))
    names = np.array([label(*m, r) for m, r in zip(middle, rise)], dtype=object)
    skin = np.concatenate([names, names])
    for name in set(names):
        chosen = np.concatenate([skin == name, np.full(len(triangles) - 2 * count, name == "paint")])
        model.add(name, positions, triangles[chosen])


def section(symmetric, thickness, count=14):
    """A closed ring around a wing section: over the top from the back, then under it from the front.
    Rows are (chord fraction, height over chord)."""
    s = 0.5 * (1 - np.cos(np.linspace(0, np.pi, count)))
    if symmetric:
        half = thickness / 0.2 * (0.2969 * np.sqrt(s) - 0.126 * s - 0.3516 * s ** 2 + 0.2843 * s ** 3 - 0.1036 * s ** 4)
        upper, lower = half, -half
    else:
        camber = 0.5 * (np.interp(s, CLARK_X, CLARK_UP) + np.interp(s, CLARK_X, CLARK_LOW))
        thick = (np.interp(s, CLARK_X, CLARK_UP) - np.interp(s, CLARK_X, CLARK_LOW)) * thickness / 0.117
        upper, lower = camber + 0.5 * thick, camber - 0.5 * thick
    return np.concatenate([np.stack([s, upper], -1)[::-1], np.stack([s, lower], -1)[1:]])


def surface(root, tip, root_chord, tip_chord, normal, symmetric=False, thickness=0.13, stations=9, rounded=True):
    """A wing, tailplane or fin between two leading-edge points; `normal` is the way its upper side faces."""
    root, tip, normal = np.asarray(root, np.float64), np.asarray(tip, np.float64), np.asarray(normal, np.float64)
    ring = section(symmetric, thickness)
    rings = []
    ts = np.concatenate([np.linspace(0, 0.9, stations - 4), [0.94, 0.97, 0.99, 1.0]]) if rounded else np.linspace(0, 1, stations)
    for t in ts:
        chord = root_chord + (tip_chord - root_chord) * t
        # A rounded tip: the section closes about its middle over the last tenth.
        scale = np.sqrt(max(1e-3, 1 - min(max(0.0, (t - 0.9) / 0.1), 0.995) ** 2)) if rounded else 1.0
        lead = root + (tip - root) * t
        fraction = 0.5 + (ring[:, 0] - 0.5) * scale
        rings.append(lead[None, :] - chord * fraction[:, None] * np.array([1.0, 0, 0]) + chord * scale * ring[:, 1][:, None] * normal[None, :])
    positions, triangles = loft(rings)
    # Wound so that the outside faces out whichever way the surface runs.
    if np.dot(np.cross(tip - root, [-1.0, 0, 0]), normal) < 0:
        triangles = triangles[:, ::-1]
    return positions, triangles


def pod(center, length, width, height, sides=14, rings=11, blunt=0.35):
    """A streamlined body: a wheel fairing, a nacelle, a spinner lying along the fuselage."""
    t = np.linspace(0, 1, rings)
    # Fattest a third of the way back.
    radius = np.sin(np.pi * t ** (0.5 + blunt)) ** 0.75
    angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    out = [np.stack([np.full(sides, center[0] + length * (0.5 - k)), center[1] + 0.5 * width * max(r, 1e-3) * np.cos(angle), center[2] + 0.5 * height * max(r, 1e-3) * np.sin(angle)], -1)
           for k, r in zip(t, radius)]
    positions, triangles = loft(out)
    return positions, triangles[:, ::-1]


def wheel(model, center, radius, width):
    profile = [(-width / 2, radius * 0.55), (-width / 2, radius * 0.9), (-width / 4, radius), (width / 4, radius), (width / 2, radius * 0.9), (width / 2, radius * 0.55)]
    model.add("tire", *revolve(profile, center, [0.0, 1, 0], sides=16))
    model.add("metal", *revolve([(-width / 2.2, 1e-4), (-width / 2.2, radius * 0.56), (width / 2.2, radius * 0.56), (width / 2.2, 1e-4)], center, [0.0, 1, 0], sides=12))


def propeller(model, hub, radius, blades, turn, spinner=(0.30, 0.16), accent="metal"):
    """Blades standing still, and the spinner in front of them."""
    hub = np.asarray(hub, np.float64)
    ring = section(True, 0.10, count=7)
    for k in range(blades):
        angle = turn + 2 * np.pi * k / blades
        out, across = np.array([0.0, np.cos(angle), np.sin(angle)]), np.array([0.0, -np.sin(angle), np.cos(angle)])
        rings = []
        for r in np.linspace(0.12, 1.0, 8) * radius:
            chord = 0.20 * radius * (0.45 + 2.2 * (r / radius) * (1 - r / radius) ** 0.7) * (1 - 0.3 * (r / radius) ** 6)
            pitch = np.arctan2(0.9 * radius, 2 * np.pi * r * 0.25 + 1e-6) * 0.55
            along = np.cos(pitch) * across + np.sin(pitch) * np.array([1.0, 0, 0])
            thick = np.cross(out, along)
            rings.append(hub + r * out + chord * (ring[:, 0][:, None] - 0.5) * along + chord * ring[:, 1][:, None] * thick)
        model.add("dark", *loft(rings))
    length, wide = spinner
    profile = [(-0.08, wide), (0.0, wide)] + [(length * t, wide * np.sqrt(max(0.0, 1 - t ** 1.7))) for t in np.linspace(0.12, 1.0, 9)]
    model.add(accent, *revolve(profile, hub, [1.0, 0, 0], sides=18))


def single(high_wing):
    """A four-seat piston single: low wing on a tricycle gear, or the same cabin hung under a strutted wing."""
    m = Model()
    top = 1.93 if not high_wing else 1.90
    stations = [
        (2.42, 0.30, 0.80, 1.22, 2.6), (2.25, 0.45, 0.70, 1.31, 3.0), (1.40, 0.55, 0.60, 1.39, 3.2), (1.15, 0.57, 0.58, 1.43, 3.2),
        (0.48, 0.57, 0.56, top - 0.04, 2.9), (-0.20, 0.57, 0.56, top, 2.9), (-1.00, 0.53, 0.60, top - 0.07, 2.8),
        (-1.60, 0.43, 0.70, 1.64, 2.6), (-3.00, 0.22, 0.90, 1.40, 2.4), (-4.55, 0.05, 1.10, 1.30, 2.2)]
    samples = np.concatenate([np.linspace(-4.55, -1.1, 30, endpoint=False), np.linspace(-1.1, 1.2, 62, endpoint=False), np.linspace(1.2, 2.42, 20)])

    def label(x, y, z, rise):
        if -0.98 < x < 0.44 and 0.17 < rise < 0.60 and not -0.31 < x < -0.22:
            return "glass"
        if 0.50 < x < 1.10 and rise > 0.36:
            return "glass"                       # the windshield
        if high_wing and -1.5 < x < -1.05 and rise > 0.5:
            return "glass"                       # and a rear window under the wing's trailing edge
        if x < 2.0 and -0.17 < rise < 0.0:
            return "accent"                      # a stripe down each side
        if x > 2.36:
            return "dark"                        # the cowl's inlets
        return "paint"
    body(m, stations, samples, label)

    if high_wing:
        root_z, dihedral, chord, tip_chord, half = top - 0.03, np.radians(1.7), 1.62, 1.12, 5.5
    else:
        root_z, dihedral, chord, tip_chord, half = 0.70, np.radians(6.5), 1.60, 1.22, 5.4
    lead = chord / 2
    inner = 0.45 * half
    kink = (lead, inner, root_z + inner * np.tan(dihedral))
    tip = (lead - 0.25 * (chord - tip_chord), half, root_z + half * np.tan(dihedral))
    up = np.array([0.0, -np.sin(dihedral), np.cos(dihedral)])
    m.mirrored("paint", *surface((lead, 0, root_z), kink, chord, chord, up, thickness=0.15, stations=4, rounded=False))
    m.mirrored("paint", *surface(kink, tip, chord, tip_chord, up, thickness=0.14, stations=10))
    # A dark band at each tip.
    outer = 0.90
    band = lambda p: tuple(np.asarray(kink) + (np.asarray(tip) - np.asarray(kink)) * p)
    m.mirrored("dark", *surface(band(outer - 0.14), band(outer), chord + (tip_chord - chord) * (outer - 0.14) + 0.012, chord + (tip_chord - chord) * outer + 0.012, up, thickness=0.148, stations=3, rounded=False))

    # Tailplane and fin.
    m.mirrored("paint", *surface((-3.62, 0, 1.24), (-3.72, 1.95, 1.24), 0.92, 0.78, (0, 0, 1), symmetric=True, thickness=0.09, stations=8))
    m.add("paint", *surface((-3.05, 0, 1.36), (-4.02, 0, 2.42), 1.42, 0.66, (0, 1, 0), symmetric=True, thickness=0.09, stations=8))
    m.add("accent", *surface((-3.80, 0, 2.18), (-4.02, 0, 2.42), 0.84, 0.66, (0, 1, 0), symmetric=True, thickness=0.098, stations=6))

    # Undercarriage.
    wheel(m, (1.62, 0, 0.17), 0.17, 0.12)
    m.add("metal", *tube((1.50, 0, 0.66), (1.62, 0, 0.19), 0.035, 0.03, sides=8))
    m.add("paint", *pod((1.60, 0, 0.25), 0.72, 0.19, 0.32))
    if high_wing:
        for side in (-1, 1):
            wheel(m, (-0.42, side * 1.27, 0.19), 0.19, 0.14)
            m.add("paint", *tube((-0.35, side * 0.45, 0.66), (-0.42, side * 1.22, 0.21), 0.05, 0.04, sides=8, flat=0.35))
            m.add("paint", *pod((-0.44, side * 1.27, 0.27), 0.80, 0.21, 0.36))
            # The wing's strut.
            at = 0.47 * half
            m.add("paint", *tube((0.25, side * 0.52, 0.70), (0.18, side * at, root_z + at * np.tan(dihedral) + 0.02), 0.05, 0.045, sides=8, flat=0.3))
    else:
        for side in (-1, 1):
            y = 1.52
            under = root_z + y * np.tan(dihedral)
            wheel(m, (-0.28, side * y, 0.19), 0.19, 0.14)
            m.add("metal", *tube((-0.26, side * y, under), (-0.28, side * y, 0.20), 0.04, 0.035, sides=8))
            m.add("paint", *pod((-0.30, side * y, 0.27), 0.82, 0.21, 0.36))
    propeller(m, (2.44, 0, 1.01), 0.94, 2, 0.6, accent="accent")
    # A blade antenna and a beacon.
    m.add("paint", *surface((-0.55, 0, top - 0.02), (-0.75, 0, top + 0.28), 0.22, 0.10, (0, 1, 0), symmetric=True, thickness=0.06, stations=4, rounded=False))
    return m, 2 * half, 7.3


def twin():
    """A cabin twin turboprop: low wing, an engine on each side, a T-tail, retractable gear standing down."""
    m = Model()
    stations = [
        (5.30, 0.10, 1.25, 1.55, 2.2), (4.70, 0.40, 1.02, 1.85, 2.4), (3.70, 0.68, 0.88, 2.10, 2.6), (2.90, 0.74, 0.84, 2.52, 2.7),
        (1.50, 0.75, 0.82, 2.60, 2.7), (-1.80, 0.75, 0.84, 2.58, 2.7), (-3.60, 0.60, 1.10, 2.40, 2.6), (-6.00, 0.30, 1.60, 2.25, 2.4), (-8.00, 0.07, 1.95, 2.15, 2.2)]
    samples = np.concatenate([np.linspace(-8.0, -2.0, 34, endpoint=False), np.linspace(-2.0, 3.0, 84, endpoint=False), np.linspace(3.0, 5.30, 30)])

    def label(x, y, z, rise):
        if 3.02 < x < 3.66 and rise > 0.36:
            return "glass"                       # the windshield
        if 2.55 < x < 3.0 and 0.20 < rise < 0.48:
            return "glass"
        if -1.9 < x < 2.2 and 0.20 < rise < 0.42 and (x + 1.9) % 0.68 < 0.40:
            return "glass"                       # the cabin's windows, as a row
        if x < 4.6 and -0.15 < rise < 0.0:
            return "accent"
        if x > 4.9:
            return "dark"                        # the radome
        return "paint"
    body(m, stations, samples, label, around=56)

    root_z, dihedral, half = 0.98, np.radians(6.0), 8.3
    chord, tip_chord = 2.25, 1.05
    lead = chord / 2
    tip = (lead - 0.30 * (chord - tip_chord), half, root_z + half * np.tan(dihedral))
    up = np.array([0.0, -np.sin(dihedral), np.cos(dihedral)])
    m.mirrored("paint", *surface((lead, 0, root_z), tip, chord, tip_chord, up, thickness=0.15, stations=12))
    # Tail: a swept fin and the tailplane on top of it.
    m.add("paint", *surface((-5.60, 0, 2.20), (-7.60, 0, 4.35), 2.30, 1.35, (0, 1, 0), symmetric=True, thickness=0.10, stations=8, rounded=False))
    m.mirrored("paint", *surface((-7.45, 0, 4.36), (-7.95, 2.65, 4.36), 1.45, 0.80, (0, 0, 1), symmetric=True, thickness=0.09, stations=8))
    m.add("accent", *surface((-7.20, 0, 3.92), (-7.60, 0, 4.35), 1.54, 1.35, (0, 1, 0), symmetric=True, thickness=0.108, stations=4, rounded=False))
    for side in (-1, 1):
        y = 2.62
        z = root_z + y * np.tan(dihedral) + 0.22
        m.add("paint", *pod((0.95, side * y, z), 4.3, 0.78, 0.92, sides=18, rings=15, blunt=0.15))
        m.add("dark", *pod((2.60, side * y, z - 0.30), 0.9, 0.36, 0.22, sides=10, rings=7))      # the air intake
        propeller(m, (3.12, side * y, z + 0.02), 1.18, 4, 0.3 + side * 0.4, spinner=(0.42, 0.19), accent="metal")
        for dy in (-0.16, 0.16):
            wheel(m, (-0.10, side * y + dy, 0.28), 0.28, 0.14)
        m.add("metal", *tube((0.05, side * y, z - 0.2), (-0.10, side * y, 0.28), 0.06, 0.05, sides=8))
    wheel(m, (3.95, 0, 0.24), 0.24, 0.14)
    m.add("metal", *tube((3.80, 0, 0.95), (3.95, 0, 0.24), 0.05, 0.045, sides=8))
    return m, 2 * half, 13.3


os.makedirs(folder, exist_ok=True)
kinds = {}
for name, accent in LIVERIES.items():
    model, span, length = single(False)
    count = model.write(os.path.join(folder, f"trainer_{name}.glb"), accent)
    kinds[f"trainer_{name}"] = {"span": span, "length": length, "triangles": count}
model, span, length = single(True)
kinds["highwing"] = {"span": span, "length": length, "triangles": model.write(os.path.join(folder, "highwing.glb"), LIVERIES["blue"])}
model, span, length = twin()
kinds["twin"] = {"span": span, "length": length, "triangles": model.write(os.path.join(folder, "twin.glb"), LIVERIES["blue"])}
json.dump(kinds, open(os.path.join(folder, "aircraft.json"), "w"), indent=1)
print(f"{folder}: " + ", ".join(f"{k} {v['triangles']:,} triangles" for k, v in kinds.items()))
