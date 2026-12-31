#!/usr/bin/env python3
"""A Sport Cub to draw: the 0.62 m high-wing model the flight's physics describe, as a glTF mesh.

    world/cub_mesh.py [out/world/cub/cub.glb] [--blades]

No drawn asset of this aircraft exists, so this builds one from its proportions: a lofted fuselage
with glazing, a Clark Y wing with dihedral and rounded tips, tail surfaces, struts, undercarriage,
exposed cylinders, a two-blade propeller and spinner. The propeller, both ailerons, the elevator
and the rudder are separate nodes whose geometry is in the part's own frame, origin on its hinge,
so that a model's Render system can pose them (RumocaAirfield.Airframe). The hinge positions are
written beside the mesh in cub.json; the model's parameters must equal them.

Body axes are forward, left, up, metres, origin at the centre of gravity."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
named = [a for a in sys.argv[1:] if not a.startswith("--")]
out_path = named[0] if named else os.path.join(ROOT, "out", "world", "cub", "cub.glb")

SPAN, CHORD = 0.617, 0.090
WING_LE, WING_Z = 0.030, 0.034              # leading edge and underside at the root
DIHEDRAL = np.radians(3.0)
AILERON = (0.130, 0.280, 0.020)             # inner and outer ends along the span, and chord
TAIL_HINGE = -0.262
STAB_Z, FIN_Z = 0.008, 0.011
HUB = np.array([0.127, 0.0, -0.001])

MATERIALS = {
    "paint": glb.Material("yellow paint", (0.82, 0.46, 0.02, 1), 0.0, 0.34),
    "trim": glb.Material("black trim", (0.016, 0.016, 0.018, 1), 0.0, 0.42),
    "glass": glb.Material("glazing", (0.020, 0.028, 0.035, 1), 0.0, 0.07),
    "tire": glb.Material("tire", (0.022, 0.022, 0.022, 1), 0.0, 0.92),
    "metal": glb.Material("bare metal", (0.62, 0.63, 0.65, 1), 1.0, 0.38),
    "engine": glb.Material("engine", (0.07, 0.07, 0.075, 1), 0.6, 0.55),
    "blade": glb.Material("propeller", (0.035, 0.028, 0.022, 1), 0.0, 0.45),
}
ORDER = list(MATERIALS)

# node name -> material name -> list of (positions, triangles)
pieces = {}


def add(node, material, positions, triangles):
    pieces.setdefault(node, {}).setdefault(material, []).append((np.asarray(positions, np.float64), np.asarray(triangles, np.int64)))


def loft(rings, cap_start=True, cap_end=True):
    """Triangles over a stack of closed rings (S, N, 3)."""
    rings = np.asarray(rings, np.float64)
    S, N, _ = rings.shape
    positions = rings.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(S - 1), np.arange(N), indexing="ij")
    a, b = i * N + j, i * N + (j + 1) % N
    c, d = a + N, b + N
    triangles = [np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]
    extra = []
    for ring, wanted, flip in ((0, cap_start, True), (S - 1, cap_end, False)):
        if not wanted:
            continue
        center = len(positions) + len(extra)
        extra.append(rings[ring].mean(0))
        k = np.arange(N)
        fan = np.stack([np.full(N, center), ring * N + k, ring * N + (k + 1) % N], -1)
        triangles.append(fan[:, ::-1] if flip else fan)
    if extra:
        positions = np.concatenate([positions, np.array(extra)])
    return positions, np.concatenate(triangles)


def split(positions, triangles, chooser):
    """Triangles by a label chosen from each one's middle."""
    middles = positions[triangles].mean(1)
    labels = np.array([chooser(m) for m in middles])
    return {label: (positions, triangles[labels == label]) for label in set(labels)}


def tube(p0, p1, r0, r1, sides=10, flat=1.0):
    """A tapered tube between two points; `flat` below 1 makes its section an ellipse, thin across the airflow."""
    p0, p1 = np.asarray(p0, np.float64), np.asarray(p1, np.float64)
    axis = (p1 - p0) / np.linalg.norm(p1 - p0)
    side = np.cross(axis, [1.0, 0, 0])
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([0.0, 1, 0])
    fore = np.cross(side, axis)
    angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = lambda p, r: p + r * (np.cos(angle)[:, None] * fore + flat * np.sin(angle)[:, None] * side)
    return loft([ring(p0, r0), ring(p1, r1)])


def revolve(profile, origin, axis, sides=24):
    """A surface of revolution: profile rows are (distance along the axis, radius)."""
    axis = np.asarray(axis, np.float64)
    a = np.cross(axis, [0.0, 0, 1])
    a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([1.0, 0, 0])
    b = np.cross(axis, a)
    angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rings = [np.asarray(origin) + s * axis + max(r, 1e-5) * (np.cos(angle)[:, None] * a + np.sin(angle)[:, None] * b) for s, r in profile]
    return loft(rings)


def pchip(x, xs, ys):
    """Monotone cubic interpolation through (xs, ys), xs increasing."""
    xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    h, delta = np.diff(xs), np.diff(ys) / np.diff(xs)
    slope = np.zeros_like(ys)
    for k in range(1, len(xs) - 1):
        if delta[k - 1] * delta[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            slope[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
    slope[0], slope[-1] = delta[0], delta[-1]
    k = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    t = (x - xs[k]) / h[k]
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * ys[k] + (t ** 3 - 2 * t ** 2 + t) * h[k] * slope[k]
            + (-2 * t ** 3 + 3 * t ** 2) * ys[k + 1] + (t ** 3 - t ** 2) * h[k] * slope[k + 1])


# --- fuselage ----------------------------------------------------------------------------------------
# station: x, half-width, underside, top, squareness of the section
STATIONS = np.array([
    (0.127, 0.0105, -0.012, 0.010, 2.2),
    (0.120, 0.0165, -0.023, 0.015, 2.4),
    (0.098, 0.0190, -0.030, 0.019, 2.8),
    (0.062, 0.0210, -0.036, 0.022, 3.4),
    (0.036, 0.0220, -0.040, 0.034, 4.0),
    (-0.020, 0.0220, -0.040, 0.034, 4.0),
    (-0.060, 0.0210, -0.038, 0.034, 4.0),
    (-0.092, 0.0190, -0.033, 0.026, 3.6),
    (-0.150, 0.0140, -0.022, 0.018, 3.0),
    (-0.220, 0.0080, -0.010, 0.013, 2.6),
    (-0.287, 0.0028, 0.001, 0.011, 2.2),
])


def fuselage():
    xs = STATIONS[::-1, 0]
    x = np.concatenate([np.linspace(-0.287, -0.092, 44, endpoint=False), np.linspace(-0.092, 0.062, 60, endpoint=False), np.linspace(0.062, 0.127, 30)])
    half, low, high, square = (pchip(x, xs, STATIONS[::-1, k]) for k in (1, 2, 3, 4))
    around = 96
    angle = np.linspace(0, 2 * np.pi, around, endpoint=False)       # 0 is the left side, a quarter turn is the top
    c, s = np.cos(angle), np.sin(angle)
    rings = []
    for k in range(len(x)):
        e = 2 / square[k]
        y = half[k] * np.sign(c) * np.abs(c) ** e
        z = 0.5 * (low[k] + high[k]) + 0.5 * (high[k] - low[k]) * np.sign(s) * np.abs(s) ** e
        rings.append(np.stack([np.full_like(y, x[k]), y, z], -1))
    positions, triangles = loft(rings)
    # The first triangles are the skin, two per patch between neighbouring stations and neighbouring
    # points around; what a patch is painted as follows those lines, so that edges are clean.
    count = (len(x) - 1) * around
    station, point = np.divmod(np.arange(count), around)
    middle = 0.5 * (x[station] + x[station + 1])
    up_left = point                                                       # patches 0..23 climb the left side to the top
    up_right = around // 2 - 1 - point                                    # and 47..24 climb the right side
    climb = np.where(point < around // 4, up_left, np.where(point < around // 2, up_right, -1))
    label = np.full(count, "paint", dtype=object)
    window = (climb >= 0) & (climb < 12) & (middle > -0.086) & (middle < 0.050) & ~((middle > -0.0225) & (middle < -0.0165))
    windshield = (point >= 14) & (point < 34) & (middle > 0.0365) & (middle < 0.0615)
    below = np.where(point >= around // 2, np.minimum(around - 1 - point, point - around // 2), -1)   # patches just under each side's middle
    stripe = (below == 0) & (middle > -0.255) & (middle < 0.1215)
    label[stripe] = "trim"
    label[window | windshield] = "glass"
    label[middle > 0.1215] = "trim"                                       # nose bowl
    skin = np.concatenate([label, label])                                 # loft lists one triangle of every patch, then the other
    for name in ("paint", "trim", "glass"):
        chosen = np.concatenate([skin == name, np.full(len(triangles) - 2 * count, name == "paint")])
        add("cub", name, positions, triangles[chosen])


# --- wing --------------------------------------------------------------------------------------------
CLARK_X = np.array([0, 0.0125, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])
CLARK_UP = np.array([0.035, 0.0545, 0.065, 0.079, 0.0885, 0.096, 0.1068, 0.1136, 0.117, 0.114, 0.1052, 0.0915, 0.0735, 0.0522, 0.028, 0.0149, 0.0012])
CLARK_LOW = np.array([0.035, 0.0193, 0.0147, 0.0093, 0.0063, 0.0042, 0.0015, 0.0003, 0, 0, 0, 0, 0, 0, 0, 0, 0])


def clark(start, end, count=22):
    """A closed ring around the Clark Y section between two chord fractions: over the top from the back, then under it from the front. Rows are (chord fraction, height over chord)."""
    s = start + (end - start) * 0.5 * (1 - np.cos(np.linspace(0, np.pi, count)))
    upper = np.stack([s, np.interp(s, CLARK_X, CLARK_UP)], -1)[::-1]
    lower = np.stack([s, np.interp(s, CLARK_X, CLARK_LOW)], -1)
    # A whole section's two surfaces meet at the leading edge; a cut one keeps its open end as a flat face.
    return np.concatenate([upper, lower[1:] if start == 0 else lower])


def wing():
    half = SPAN / 2
    cut = 1 - AILERON[2] / CHORD
    hinge_height = 0.5 * (np.interp(cut, CLARK_X, CLARK_UP) + np.interp(cut, CLARK_X, CLARK_LOW)) * CHORD

    def panel(y0, y1, start, end, stations):
        ring = clark(start, end)
        rings = []
        for y in np.linspace(y0, y1, stations):
            # Rounded tips: the chord closes about its middle over the last tenth of the span.
            over = max(0.0, (abs(y) - 0.9 * half) / (0.1 * half))
            scale = np.sqrt(max(1e-4, 1 - min(over, 0.995) ** 2))
            fraction = 0.5 + (ring[:, 0] - 0.5) * scale
            x = WING_LE - CHORD * fraction
            z = WING_Z + abs(y) * np.tan(DIHEDRAL) + CHORD * ((ring[:, 1] - 0.035) * scale + 0.035)
            rings.append(np.stack([x, np.full_like(x, y), z], -1))
        return loft(rings)
    gap = 0.0008
    for side in (-1, 1):
        add("cub", "paint", *panel(side * (AILERON[1] + gap), side * half, 0, 1, 22))
        add("cub", "paint", *panel(side * AILERON[0], side * AILERON[1], 0, cut - 0.012, 8))
    add("cub", "paint", *panel(-AILERON[0] + gap, AILERON[0] - gap, 0, 1, 14))
    # The ailerons, each in its own frame: origin at the middle of the hinge line, y along it.
    ring = clark(cut, 1.0, 10)
    width = AILERON[1] - AILERON[0] - 2 * gap
    rings = [np.stack([-CHORD * (ring[:, 0] - cut), np.full(len(ring), y), CHORD * ring[:, 1] - hinge_height], -1) for y in np.linspace(-width / 2, width / 2, 6)]
    middle = 0.5 * (AILERON[0] + AILERON[1])
    for name in ("aileron_left", "aileron_right"):
        add(name, "paint", *loft(rings))
    return np.array([WING_LE - CHORD * cut, middle, WING_Z + middle * np.tan(DIHEDRAL) + hinge_height])


# --- tail --------------------------------------------------------------------------------------------
def lens(front, back, thickness, round_front, count=9):
    """A thin section between two chordwise stations, as (x, height) rows of a closed ring. A rounded front is a leading edge; otherwise both ends are as thick as stated and the section tapers to the back."""
    s = np.linspace(0, 1, count)
    if round_front:
        half = 0.5 * thickness * np.sqrt(np.clip(1 - (1 - s) ** 2, 0, 1))
    else:
        half = 0.5 * thickness * (1 - 0.8 * s)
    x = front + (back - front) * s
    return np.concatenate([np.stack([x, half], -1)[::-1], np.stack([x, -half], -1)[1:] if round_front else np.stack([x, -half], -1)])


def tail():
    # Horizontal: stabilizer ahead of the hinge, elevator behind it.
    half = 0.110
    for part, node in (("front", "cub"), ("back", "elevator")):
        rings = []
        for eta in np.linspace(-0.985, 0.985, 31):
            e = abs(eta)
            lead = TAIL_HINGE + 0.042 * (1 - e ** 2.4) ** (1 / 2.4)
            trail = TAIL_HINGE - 0.031 * (1 - e ** 3.0) ** (1 / 3.0)
            ring = lens(lead, TAIL_HINGE + 0.0006, 0.0036, True) if part == "front" else lens(TAIL_HINGE - 0.0006, trail, 0.0036, False)
            origin = np.zeros(3) if part == "front" else np.array([TAIL_HINGE, 0, STAB_Z])
            rings.append(np.stack([ring[:, 0], np.full(len(ring), eta * half), STAB_Z + ring[:, 1]], -1) - origin)
        add(node, "paint", *loft(rings))
    # Vertical: fin ahead of the hinge, rudder behind it.
    height = 0.088
    for part, node in (("front", "cub"), ("back", "rudder")):
        rings = []
        for zeta in np.linspace(0.0, 0.985, 20):
            lead = TAIL_HINGE + 0.050 * (1 - zeta ** 1.9) ** (1 / 1.9)
            trail = TAIL_HINGE - 0.036 * (1 - zeta ** 3.0) ** (1 / 3.0)
            ring = lens(lead, TAIL_HINGE + 0.0006, 0.0036, True) if part == "front" else lens(TAIL_HINGE - 0.0006, trail, 0.0036, False)
            origin = np.zeros(3) if part == "front" else np.array([TAIL_HINGE, 0, FIN_Z])
            base = FIN_Z if part == "front" else FIN_Z - 0.012 * (1 - zeta)       # the rudder reaches below the fin to the sternpost
            rings.append(np.stack([ring[:, 0], ring[:, 1], np.full(len(ring), base + zeta * height)], -1) - origin)
        add(node, "paint", *loft(rings))


# --- the rest ----------------------------------------------------------------------------------------
def undercarriage():
    for side in (-1, 1):
        axle = np.array([0.046, side * 0.066, -0.090])
        add("cub", "paint", *tube([0.050, side * 0.020, -0.037], axle + [0, -side * 0.006, 0.004], 0.0030, 0.0022, flat=0.45))
        add("cub", "paint", *tube([0.012, side * 0.020, -0.038], axle + [0, -side * 0.006, 0.004], 0.0026, 0.0020, flat=0.45))
        add("cub", "metal", *tube(axle + [0, -side * 0.008, 0], axle + [0, side * 0.002, 0], 0.0016, 0.0016, 8))
        # A tire: a rounded section turned about the axle; then a hub.
        turn = np.linspace(-np.pi / 2, np.pi / 2, 9)
        tire = [(0.0045 * np.sin(a), 0.0145 + 0.0050 * np.cos(a)) for a in turn]
        add("cub", "tire", *revolve([(-0.0046, 0.0085)] + tire + [(0.0046, 0.0085)], axle, [0, side, 0], 28))
        add("cub", "paint", *revolve([(-0.0050, 0.0010), (-0.0048, 0.0088), (0.0048, 0.0088), (0.0050, 0.0010)], axle, [0, side, 0], 20))
        # Wing struts: a V from the lower longeron to the wing's underside.
        top = lambda x: np.array([x, side * 0.150, WING_Z + 0.150 * np.tan(DIHEDRAL) + 0.0012])
        add("cub", "paint", *tube([0.030, side * 0.021, -0.036], top(0.006), 0.0019, 0.0017, flat=0.5))
        add("cub", "paint", *tube([-0.028, side * 0.021, -0.036], top(-0.030), 0.0019, 0.0017, flat=0.5))
        # Exposed cylinders either side of the nose, each with cooling fins.
        for x in (0.104, 0.090):
            fins = []
            for k in range(7):
                s = 0.0012 + k * 0.0016
                fins += [(s, 0.0048), (s + 0.0002, 0.0062), (s + 0.0009, 0.0062), (s + 0.0011, 0.0048)]
            add("cub", "engine", *revolve([(0.0, 0.0048)] + fins + [(0.0128, 0.0048), (0.0134, 0.0030)], [x, side * 0.0165, -0.007], [0, side, 0], 14))
    # Tail wheel on its spring.
    wheel = np.array([-0.272, 0.0, -0.016])
    add("cub", "metal", *tube([-0.250, 0, -0.004], wheel + [0.002, 0, 0.004], 0.0014, 0.0011, 8))
    turn = np.linspace(-np.pi / 2, np.pi / 2, 7)
    add("cub", "tire", *revolve([(-0.0022, 0.0020)] + [(0.0022 * np.sin(a), 0.0042 + 0.0020 * np.cos(a)) for a in turn] + [(0.0022, 0.0020)], wheel - [0, 0.0, 0], [0, 1, 0], 16))


BLADES = "--blades" in sys.argv


def propeller():
    """In its own frame: origin on the hub, turning about x. The blades are left out unless asked
    for: a propeller turning a hundred times a second is a disc to the eye, and RumocaOutdoor.Shade
    draws that disc from the same radius and chord."""
    radius = 0.066
    for blade in ((0.0, np.pi) if BLADES else ()):
        rings = []
        for r in np.linspace(0.008, radius, 16):
            f = r / radius
            chord = 0.0155 * (0.35 + 2.6 * f * (1 - f) ** 0.7) * (1 - 0.35 * f ** 6)
            pitch = np.arctan2(0.060, 2 * np.pi * r) + np.radians(4)          # a 60 mm pitch propeller
            s = np.linspace(0, 2 * np.pi, 14, endpoint=False)
            across, thick = 0.5 * chord * np.cos(s), 0.5 * 0.13 * chord * np.sin(s) * (1.3 - 0.5 * np.cos(s))
            x = across * np.sin(pitch) + thick * np.cos(pitch)
            t = across * np.cos(pitch) - thick * np.sin(pitch)                 # along the direction of turning
            y, z = r * np.cos(blade) - t * np.sin(blade), r * np.sin(blade) + t * np.cos(blade)
            rings.append(np.stack([x, y, z], -1))
        positions, triangles = loft(rings)
        for label, (p, t) in split(positions, triangles, lambda m: "paint" if np.hypot(m[1], m[2]) > 0.86 * radius else "blade").items():
            add("propeller", label, p, t)
    # Spinner: an ogive over the hub.
    s = np.linspace(0, 1, 12)
    add("propeller", "paint", *revolve([(-0.006, 0.0095)] + [(-0.004 + 0.022 * a, 0.0105 * np.sqrt(max(0.0, 1 - a ** 2.2))) for a in s], [0, 0, 0], [1, 0, 0], 24))


def finish(positions, triangles, crease=40.0):
    """Unshared vertices with normals smoothed across edges gentler than the crease angle."""
    corners = positions[triangles]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(face, axis=1)
    keep = area > 1e-14
    triangles, corners, face, area = triangles[keep], corners[keep], face[keep], area[keep]
    unit = face / area[:, None]
    # Weld by position, so that seams between lofts and their caps can smooth or crease by angle alone.
    _, weld = np.unique(np.round(positions / 2e-6).astype(np.int64), axis=0, return_inverse=True)
    welded = weld.reshape(-1)[triangles]
    order = np.argsort(welded.reshape(-1), kind="stable")
    owners = welded.reshape(-1)[order]
    faces_of = order // 3
    starts = np.concatenate([[0], np.nonzero(np.diff(owners))[0] + 1, [len(owners)]])
    normals = np.zeros_like(corners)
    limit = np.cos(np.radians(crease))
    for a, b in zip(starts[:-1], starts[1:]):
        around = faces_of[a:b]
        agree = unit[around] @ unit[around].T > limit
        summed = agree @ face[around]
        for local, (f, corner) in enumerate(zip(around, order[a:b] % 3)):
            normals[f, corner] = summed[local]
    normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-20)
    count = len(triangles) * 3
    return corners.reshape(-1, 3), normals.reshape(-1, 3), np.arange(count).reshape(-1, 3)


fuselage()
aileron_hinge = wing()
tail()
undercarriage()
propeller()

file = glb.File()
file.materials = [MATERIALS[name] for name in ORDER]
total = 0
for node in ("cub", "propeller", "aileron_left", "aileron_right", "elevator", "rudder"):
    parts = []
    for material in ORDER:
        if material not in pieces.get(node, {}):
            continue
        positions, triangles, base = [], [], 0
        for p, t in pieces[node][material]:
            used, inverse = np.unique(t.reshape(-1), return_inverse=True)
            positions.append(p[used])
            triangles.append(inverse.reshape(-1, 3) + base)
            base += len(used)
        p, n, t = finish(np.concatenate(positions), np.concatenate(triangles))
        total += len(t)
        parts.append(glb.Part(glb.to_gltf(p), t, ORDER.index(material), glb.to_gltf(n)))
    file.nodes.append(glb.Node(node, parts, None if node == "cub" else "cub"))
os.makedirs(os.path.dirname(out_path), exist_ok=True)
glb.write(out_path, file)
hinges = {"propeller": HUB.tolist(), "aileron": aileron_hinge.tolist(), "dihedral": float(DIHEDRAL),
          "elevator": [TAIL_HINGE, 0.0, STAB_Z], "rudder": [TAIL_HINGE, 0.0, FIN_Z]}
json.dump(hinges, open(os.path.splitext(out_path)[0] + ".json", "w"), indent=1)
print(f"{out_path}: {total:,} triangles, {os.path.getsize(out_path) / 1e6:.1f} MB")
print("hinges (body axes, m):", json.dumps({k: [round(x, 4) for x in v] if isinstance(v, list) else round(v, 4) for k, v in hinges.items()}))
