#!/usr/bin/env python3
"""Buildings to stand where the survey found them: walls, roofs and doors with clean edges.

    world/building_mesh.py scenes/purdue_apron.world.toml

world/stand.py says where each building is: boxes on the ground, each with the height of its roof
across it. This draws each box as a building of the kind its size suggests. Where they stand, how
big they are and the shape and color of their roofs are the survey's; what their walls look like
is not known from above, and is made up to look like what such buildings are:

  hangar     wide and tall: ribbed metal walls, a standing-seam roof, and a sliding door on the
             side that faces the most pavement
  row        long, low and narrow (T-hangars): a door every bay along both long sides
  building   anything else: panel walls with a row of windows to each storey

The textures are drawn here and tile; a vertex's color tints them, which is how one material
serves every building, and darkens walls toward the ground and under the eaves. Writes
out/world/<name>/buildings.glb, in the world's east, north, up."""
import json
import os
import sys
import tomllib

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb
from scenery import pushed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config = tomllib.load(open(sys.argv[1], "rb"))
folder = os.path.join(ROOT, "out", "world", config["name"])
x0, y0, x1, y1 = config["patch"]["bounds"]
stand = json.load(open(os.path.join(folder, "stand.json")))
photo = np.load(os.path.join(folder, "photo.npy"), mmap_mode="r")
texel = (x1 - x0) / photo.shape[1]
rng = np.random.default_rng(9)

SIDING, SEAM, DOOR, WINDOWS, PLAIN, MEMBRANE, GLASS = range(7)
TILE = {SIDING: 2.4, SEAM: 1.8, WINDOWS: 3.2, MEMBRANE: 9.0}          # metres a texture covers
PHOTO_GAIN = 0.62                           # what a photograph's linear value is of the surface's reflectance: the frame's photoGain
OVERHANG, FASCIA = 0.35, 0.28


# --- textures ----------------------------------------------------------------------------------------
def around(image, sigma):
    """A blur that wraps at the image's edges, so that the result tiles."""
    h, w = image.shape[:2]
    return cv2.GaussianBlur(np.tile(image, (3, 3)), (0, 0), sigma)[h:2 * h, w:2 * w]


def grain(size, scale, seed):
    """Noise in [0,1] that tiles, with features `scale` texels across."""
    noise = np.random.default_rng(seed).random((size, size)).astype(np.float32)
    noise = around(noise, scale)
    return (noise - noise.min()) / (noise.max() - noise.min())


def encoded(image):
    ok, data = cv2.imencode(".jpg", np.clip(image * 255, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    return ("image/jpeg", data.tobytes())


def siding(size=512):
    """Ribbed metal panels: a rib every 0.3 m, lit on one flank and dark on the other; rain streaks."""
    x = (np.arange(size) + 0.5) / size * 8          # in ribs
    f = x - np.floor(x)
    rib = 0.93 + 0.07 * np.clip(1 - np.abs(f - 0.10) / 0.05, 0, 1) - 0.22 * np.clip(1 - np.abs(f - 0.21) / 0.045, 0, 1) - 0.05 * (f > 0.21) * (f < 0.9)
    image = np.tile(rib[None, :], (size, 1)).astype(np.float32)
    streak = np.tile(grain(size, 2.0, 1)[:1], (size, 1))
    image *= 0.93 + 0.07 * streak
    image *= 0.97 + 0.03 * grain(size, 24.0, 2)
    # A lap joint where one sheet's end covers the next.
    image[int(0.02 * size):int(0.02 * size) + 2] *= 0.86
    return np.repeat(image[..., None], 3, 2)


def seam(size=512):
    """A standing-seam roof: a raised seam every 0.45 m running down the slope (texture v), each pan a little different, weathered."""
    x = (np.arange(size) + 0.5) / size * 4
    f = x - np.floor(x)
    pan = np.array([0.97, 1.0, 0.955, 0.985])[np.floor(x).astype(int) % 4]
    line = pan + 0.10 * np.clip(1 - np.abs(f - 0.045) / 0.03, 0, 1) - 0.30 * np.clip(1 - np.abs(f - 0.10) / 0.035, 0, 1)
    image = np.tile(line[None, :], (size, 1)).astype(np.float32)
    drip = np.tile(grain(size, 3.0, 3)[:1], (size, 1))
    image *= 0.90 + 0.10 * (0.5 * drip + 0.5 * grain(size, 30.0, 4))
    return np.repeat(image[..., None], 3, 2)


def door(width=1024, height=512):
    """A hangar's sliding door: six leaves, their frames, a row of small windows, a dark sill."""
    image = np.full((height, width, 3), 0.95, np.float32)
    ribs = 0.97 + 0.03 * np.sign(np.sin(np.arange(height) / height * 2 * np.pi * 22))[:, None]
    image *= ribs[..., None]
    for leaf in range(6):
        a, b = int(leaf * width / 6), int((leaf + 1) * width / 6)
        image[:, a:a + 5] *= 0.45
        image[:, b - 4:b] *= 0.70
        image[:, a + 5:a + 9] *= 1.05
        # Windows a third of the way up each leaf.
        wy0, wy1 = int(0.50 * height), int(0.62 * height)
        for pane in range(3):
            wx0 = a + int((0.14 + 0.26 * pane) * (b - a))
            wx1 = wx0 + int(0.19 * (b - a))
            image[wy0 - 4:wy1 + 4, wx0 - 4:wx1 + 4] = 0.62
            shade = np.linspace(0.30, 0.16, wy1 - wy0)[:, None, None]
            image[wy0:wy1, wx0:wx1] = shade * np.array([0.55, 0.75, 0.95], np.float32)[::-1]
    image[:6] *= 0.55
    image[-14:] *= 0.42
    image *= (0.94 + 0.06 * cv2.resize(grain(256, 20.0, 5), (width, height)))[..., None]
    return image


def windows(size=512):
    """A bay of a panelled wall, 3.2 m square: panel joints and one window with its frame and the sky in the glass."""
    image = np.full((size, size, 3), 0.94, np.float32)
    image *= (0.955 + 0.045 * grain(size, 18.0, 6))[..., None]
    image[:, :3] *= 0.80
    image[:3] *= 0.80
    a, b, c, d = int(0.20 * size), int(0.80 * size), int(0.28 * size), int(0.66 * size)       # left, right, top, bottom
    image[c - 8:d + 8, a - 8:b + 8] = 0.50
    glass = np.linspace(0.30, 0.13, d - c)[:, None, None] * np.array([0.95, 0.78, 0.58], np.float32)
    image[c:d, a:b] = glass
    image[c:d, (a + b) // 2 - 3:(a + b) // 2 + 3] = 0.45
    image[d + 8:d + 14, a - 12:b + 12] *= 0.78
    return image


def membrane(size=512):
    """A flat roof's membrane, 9 m square: sheets lapped every 3 m, dirt where water stands and along the laps."""
    image = np.full((size, size), 0.93, np.float32)
    pond = grain(size, 34.0, 7)
    image *= 0.86 + 0.14 * np.clip(1.6 * pond, 0, 1)
    image *= 0.95 + 0.05 * grain(size, 5.0, 8)
    for k in range(3):
        at = int(k * size / 3)
        image[:, at:at + 2] *= 0.88
        image[:, at + 2:at + 9] *= 0.96
    return np.repeat(image[..., None], 3, 2)


# --- geometry -----------------------------------------------------------------------------------------
quads = {m: [] for m in range(7)}          # material -> (corners (4,3), uvs (4,2), colors (4,3))


def quad(material, corners, uvs, colors):
    quads[material].append((np.asarray(corners, np.float64), np.asarray(uvs, np.float64), np.broadcast_to(np.asarray(colors, np.float64), (4, 3)).copy()))


def linear(rgb):
    """A photograph's color (0..255) as the surface's linear color."""
    return PHOTO_GAIN * (np.clip(pushed(np.asarray(rgb, np.float32)), 0, 255) / 255.0) ** 2.2


def pavement(east, north):
    """How much like pavement the photograph is around a point: bright and grey."""
    r, c = int((y1 - north) / texel), int((east - x0) / texel)
    if not (30 <= r < photo.shape[0] - 30 and 30 <= c < photo.shape[1] - 30):
        return 0.0
    area = np.asarray(photo[r - 30:r + 30:6, c - 30:c + 30:6], np.float32).reshape(-1, 3)
    grey, spread = area.mean(1), area.max(1) - area.min(1)
    return float(((grey > 150) & (spread < 22)).mean())


WALLS = [(0.66, 0.64, 0.60), (0.72, 0.72, 0.70), (0.58, 0.60, 0.62), (0.68, 0.62, 0.52), (0.74, 0.71, 0.64)]
kinds = {"hangar": 0, "row": 0, "building": 0}
for number, building in enumerate(stand["buildings"]):
    wall_tone = np.array(WALLS[int(rng.integers(len(WALLS)))]) ** 2.2
    door_tone = np.array([(0.80, 0.80, 0.78), (0.50, 0.56, 0.62), (0.78, 0.74, 0.66)][int(rng.integers(3))]) ** 2.2
    trim_tone = np.array([0.16, 0.17, 0.18]) if rng.random() < 0.6 else 0.6 * wall_tone
    band_tone = np.array([(0.20, 0.27, 0.36), (0.36, 0.13, 0.10), (0.30, 0.31, 0.32), (0.16, 0.26, 0.19)][int(rng.integers(4))]) ** 2.2 * 2.2 if rng.random() < 0.7 else wall_tone * 0.8
    for part in building["boxes"]:
        turn = part["turn"]
        a_axis, b_axis = np.array([np.cos(turn), np.sin(turn), 0]), np.array([-np.sin(turn), np.cos(turn), 0])
        # x runs along the ridge, y across it.
        if part["roof_runs_along"] == "a":
            ex, ey, length, width = a_axis, b_axis, 2 * part["half"][0], 2 * part["half"][1]
        else:
            ex, ey, length, width = b_axis, a_axis, 2 * part["half"][1], 2 * part["half"][0]
        base = part["base"] - 0.15
        origin = np.array([part["east"], part["north"], base])
        at = lambda x, y, z: origin + x * ex + y * ey + np.array([0, 0, z])
        profile = np.array(part["roof"], np.float64)
        ys, hs = (profile[:, 0] - 0.5) * width, profile[:, 1] - base
        flat = np.ptp(hs) < 0.05
        eave = float(min(hs[0], hs[-1]))
        tall = float(hs.max())
        roof_tone = linear(part["color"])
        if min(length, width) >= 14 and eave >= 4.5:
            kind = "hangar"
        elif max(length, width) / min(length, width) >= 2.6 and eave <= 6.0 and min(length, width) >= 8:
            kind = "row"
        else:
            kind = "building"
        kinds[kind] += 1
        wall, tile = (WINDOWS, TILE[WINDOWS]) if kind == "building" else (SIDING, TILE[SIDING])
        parapet = 0.4 if flat else 0.0

        def face(p0, p1, h0, h1, along):
            """A wall from p0 to p1 (x, y on the ground), as high as h0 and h1 at its ends. Darker at its foot and under the eave."""
            p0, p1 = np.array(p0, float), np.array(p1, float)
            run = np.linalg.norm(p1 - p0)
            u0, u1 = along / tile, (along + run) / tile
            if wall == WINDOWS:
                # Whole bays and whole storeys.
                u0, u1 = 0.0, max(1, round(run / tile))
            # From the ground up: dirt at the foot; on a metal building a band of another color to
            # waist height; the wall; and the shade of the eave at its top.
            band = min(1.1, 0.3 * min(h0, h1))
            lower = band_tone if wall == SIDING else wall_tone
            rows = [(0.0, 0.0, lower * 0.62), (band, band, lower)] + ([(band, band, wall_tone)] if wall == SIDING else []) \
                + [(max(band, h0 - 0.5), max(band, h1 - 0.5), wall_tone), (h0, h1, wall_tone * 0.80)]
            storeys = max(1, round(max(h0, h1) / tile)) if wall == WINDOWS else None
            v = (lambda z: 1 - z / max(h0, h1) * storeys) if wall == WINDOWS else (lambda z: -z / tile)
            for (za0, za1, ta), (zb0, zb1, tb) in zip(rows[:-1], rows[1:]):
                if zb0 - za0 < 1e-6 and zb1 - za1 < 1e-6:
                    continue
                quad(wall, [at(*p0, za0), at(*p1, za1), at(*p1, zb1), at(*p0, zb0)], [(u0, v(za0)), (u1, v(za1)), (u1, v(zb1)), (u0, v(zb0))], [ta, ta, tb, tb])

        # The two walls under the eaves, and the two under the roof's ends.
        face((-length / 2, ys[0]), (length / 2, ys[0]), hs[0] + parapet, hs[0] + parapet, 0.0)
        face((length / 2, ys[-1]), (-length / 2, ys[-1]), hs[-1] + parapet, hs[-1] + parapet, 0.0)
        for x in (-length / 2, length / 2):
            for k in range(len(ys) - 1):
                face((x, ys[k]), (x, ys[k + 1]), hs[k] + parapet, hs[k + 1] + parapet, ys[k] + width / 2)

        # The roof: each stretch of its profile, carried past the walls.
        over = 0.0 if flat else OVERHANG
        py, ph = ys.copy(), hs.copy()
        if not flat:
            for end, inner in ((0, 1), (-1, -2)):
                slope = (ph[inner] - ph[end]) / (py[inner] - py[end])
                step = -over if end == 0 else over
                py[end], ph[end] = py[end] + step, ph[end] + slope * step
        down = 0.0
        material = SEAM if not flat else MEMBRANE
        scale = TILE[material]
        # A roof weathers unevenly: its tone drifts over a few metres, differently on every roof.
        phase = rng.uniform(0, 6.28, 3)
        worn = lambda x, y: roof_tone * (0.93 + 0.055 * np.sin(0.23 * x + phase[0]) * np.sin(0.31 * y + phase[1]) + 0.035 * np.sin(0.71 * x + 0.53 * y + phase[2]))
        for k in range(len(py) - 1):
            run = np.hypot(py[k + 1] - py[k], ph[k + 1] - ph[k])
            xa, xb = -length / 2 - over, length / 2 + over
            cuts = np.linspace(xa, xb, max(2, int(np.ceil((xb - xa) / 5.0)) + 1))
            for xc, xd in zip(cuts[:-1], cuts[1:]):
                quad(material, [at(xc, py[k], ph[k]), at(xd, py[k], ph[k]), at(xd, py[k + 1], ph[k + 1]), at(xc, py[k + 1], ph[k + 1])],
                     [(xc / scale, down / scale), (xd / scale, down / scale), (xd / scale, (down + run) / scale), (xc / scale, (down + run) / scale)],
                     [worn(xc, py[k]), worn(xd, py[k]), worn(xd, py[k + 1]), worn(xc, py[k + 1])])
            down += run
            # The roof's edge at each end, a board deep.
            for x in (xa, xb):
                quad(PLAIN, [at(x, py[k], ph[k]), at(x, py[k + 1], ph[k + 1]), at(x, py[k + 1], ph[k + 1] - FASCIA), at(x, py[k], ph[k] - FASCIA)], np.zeros((4, 2)), trim_tone)
        if not flat:
            for y, h in ((py[0], ph[0]), (py[-1], ph[-1])):
                quad(PLAIN, [at(-length / 2 - over, y, h), at(length / 2 + over, y, h), at(length / 2 + over, y, h - FASCIA), at(-length / 2 - over, y, h - FASCIA)], np.zeros((4, 2)), trim_tone)
        else:
            # A parapet's cap.
            for (xa, ya), (xb, yb) in (((-length / 2, ys[0]), (length / 2, ys[0])), ((length / 2, ys[-1]), (-length / 2, ys[-1])), ((-length / 2, ys[0]), (-length / 2, ys[-1])), ((length / 2, ys[0]), (length / 2, ys[-1]))):
                inward = -0.3 * np.sign(ya + yb) if ya == yb else 0.0
                inward_x = -0.3 * np.sign(xa + xb) if xa == xb else 0.0
                top = hs[0] + parapet
                quad(PLAIN, [at(xa, ya, top), at(xb, yb, top), at(xb + inward_x, yb + inward, top), at(xa + inward_x, ya + inward, top)], np.zeros((4, 2)), trim_tone * 2.2)
                quad(PLAIN, [at(xa + inward_x, ya + inward, top), at(xb + inward_x, yb + inward, top), at(xb + inward_x, yb + inward, hs[0]), at(xa + inward_x, ya + inward, hs[0])], np.zeros((4, 2)), wall_tone * 0.8)

        # Plant on a flat roof: a few boxes, square to the building.
        if flat and length * width > 250 and min(length, width) > 9:
            for _ in range(int(min(6, length * width / 350)) + 1):
                sx, sy, sz = rng.uniform(1.6, 3.2), rng.uniform(1.2, 2.2), rng.uniform(0.9, 1.6)
                cx, cy = rng.uniform(-length / 2 + 3, length / 2 - 3), rng.uniform(-width / 2 + 3, width / 2 - 3)
                metal = np.array([0.42, 0.43, 0.44]) * rng.uniform(0.8, 1.15)
                z0, z1 = hs[0], hs[0] + sz
                ring = [(cx - sx / 2, cy - sy / 2), (cx + sx / 2, cy - sy / 2), (cx + sx / 2, cy + sy / 2), (cx - sx / 2, cy + sy / 2)]
                for (xa, ya), (xb, yb) in zip(ring, ring[1:] + ring[:1]):
                    quad(PLAIN, [at(xa, ya, z0), at(xb, yb, z0), at(xb, yb, z1), at(xa, ya, z1)], np.zeros((4, 2)), [metal * 0.7, metal * 0.7, metal, metal])
                quad(PLAIN, [at(*ring[0], z1), at(*ring[1], z1), at(*ring[2], z1), at(*ring[3], z1)], np.zeros((4, 2)), metal * 1.1)

        # Doors, a hand's width proud of the wall.
        proud = 0.06
        if kind == "hangar":
            # The four sides: (middle, outward, half-width along the wall, height available).
            sides = [((0, ys[0]), (0, -1), length / 2, hs[0]), ((0, ys[-1]), (0, 1), length / 2, hs[-1]), ((-length / 2, 0), (-1, 0), width / 2, eave), ((length / 2, 0), (1, 0), width / 2, eave)]
            scores = [pavement(*(at(m[0] + 14 * o[0], m[1] + 14 * o[1], 0)[:2])) + 0.3 * pavement(*(at(m[0] + 26 * o[0], m[1] + 26 * o[1], 0)[:2])) + 0.02 * half for m, o, half, _ in sides]
            m, o, half, room = sides[int(np.argmax(scores))]
            if max(scores) > 0.25:
                span, rise = min(0.86 * 2 * half, 30.0), min(0.80 * room, 8.5)
                along = np.array([-o[1], o[0]])
                p0, p1 = np.array(m) + proud * np.array(o) - 0.5 * span * along, np.array(m) + proud * np.array(o) + 0.5 * span * along
                quad(DOOR, [at(*p0, 0.02), at(*p1, 0.02), at(*p1, rise), at(*p0, rise)], [(0, 1), (1, 1), (1, 0), (0, 0)], door_tone)
        elif kind == "row":
            bays = max(1, round(length / 12.5))
            rise = min(eave - 0.5, 4.2)
            for y, o in ((ys[0], -1), (ys[-1], 1)):
                a, b = -length / 2 + 0.5, length / 2 - 0.5
                quad(DOOR, [at(a, y + o * proud, 0.02), at(b, y + o * proud, 0.02), at(b, y + o * proud, rise), at(a, y + o * proud, rise)], [(0, 1), (bays / 2, 1), (bays / 2, 0), (0, 0)], door_tone)

# --- write --------------------------------------------------------------------------------------------
# --- towers --------------------------------------------------------------------------------------------
# A shaft, a gallery round its head, a cab of glass leaning out under a roof, and masts on that.
for tower in stand.get("towers", []):
    middle, H, R = np.array([tower["east"], tower["north"], tower["base"] - 0.15]), tower["top"] + 0.15, tower["radius"]
    SIDES = 6
    corner = lambda k, r, z, phase=0.0: middle + np.array([r * np.cos(2 * np.pi * (k + phase) / SIDES), r * np.sin(2 * np.pi * (k + phase) / SIDES), z])
    blank = np.zeros((4, 2))

    def band(material, r_low, z_low, r_high, z_high, low, high=None):
        for k in range(SIDES):
            quad(material, [corner(k, r_low, z_low), corner(k + 1, r_low, z_low), corner(k + 1, r_high, z_high), corner(k, r_high, z_high)], blank, [low, low, low if high is None else high, low if high is None else high])

    def disc(r, z, tone, inner=0.0):
        for k in range(SIDES):
            quad(PLAIN, [corner(k, r, z), corner(k + 1, r, z), corner(k + 1, inner, z), corner(k, inner, z)], blank, tone)

    concrete, dark, pale = np.array([0.60, 0.59, 0.56]) ** 2.2, np.array([0.13, 0.14, 0.15]), np.array([0.78, 0.78, 0.76]) ** 2.2
    glass = np.array([0.035, 0.060, 0.070])
    shaft, neck, floor, sill, head = 0.50 * R, H - 4.4, H - 3.3, H - 2.35, H - 0.60
    # The shaft, cast in lifts: each a little different, with a joint between.
    lifts = max(2, int(round(neck / 3.2)))
    for k in range(lifts):
        z0, z1 = neck * k / lifts, neck * (k + 1) / lifts
        tone = concrete * (0.90 + 0.10 * k / lifts) * rng.uniform(0.96, 1.03)
        band(PLAIN, shaft, z0, shaft, z1 - 0.06, tone)
        band(PLAIN, shaft - 0.03, z1 - 0.06, shaft - 0.03, z1, concrete * 0.55)
    # A door at its foot and a slit window in every other lift, on one face.
    face = lambda u, z, out=0.03: (1 - u) * corner(4, shaft + out, z) + u * corner(5, shaft + out, z)
    quad(PLAIN, [face(0.36, 0.0), face(0.64, 0.0), face(0.64, 2.1), face(0.36, 2.1)], blank, dark * 1.6)
    for k in range(1, lifts, 2):
        z0 = neck * (k + 0.3) / lifts
        quad(GLASS, [face(0.44, z0), face(0.56, z0), face(0.56, z0 + 1.3), face(0.44, z0 + 1.3)], blank, glass)
    # The head: out from the shaft to the gallery's floor, the floor, and its rail.
    band(PLAIN, shaft, neck, 1.10 * R, floor - 0.25, concrete * 0.80, concrete * 0.92)
    band(PLAIN, 1.10 * R, floor - 0.25, 1.10 * R, floor, concrete * 0.70)
    disc(1.10 * R, floor, concrete * 0.75, 0.70 * R)
    for z in (floor + 0.55, floor + 1.05):
        band(PLAIN, 1.08 * R, z - 0.025, 1.08 * R, z + 0.025, dark * 2.0)
    for k in range(SIDES):
        for u in (0.0, 1 / 3, 2 / 3):
            a, b = corner(k, 1.08 * R, 0.0), corner(k + 1, 1.08 * R, 0.0)
            foot, along = (1 - u) * a + u * b, (b - a) / np.linalg.norm(b - a)
            quad(PLAIN, [foot - 0.025 * along + [0, 0, floor], foot + 0.025 * along + [0, 0, floor], foot + 0.025 * along + [0, 0, floor + 1.05], foot - 0.025 * along + [0, 0, floor + 1.05]], blank, dark * 2.0)
    # The cab: a sill, then glass leaning out to the roof, with a post at each corner and two between.
    lean = lambda z: R * (0.74 + 0.16 * (z - floor) / (head - floor))
    band(PLAIN, lean(floor), floor, lean(sill), sill, pale * 0.80, pale * 0.90)
    band(GLASS, lean(sill), sill, lean(head), head, glass)
    for k in range(SIDES):
        for u in (0.0, 1 / 3, 2 / 3, 1.0):
            wide = 0.07 if u in (0.0, 1.0) else 0.045
            low_a, low_b, high_a, high_b = corner(k, lean(sill) + 0.02, sill), corner(k + 1, lean(sill) + 0.02, sill), corner(k, lean(head) + 0.02, head), corner(k + 1, lean(head) + 0.02, head)
            along = (low_b - low_a) / np.linalg.norm(low_b - low_a)
            low, high = (1 - u) * low_a + u * low_b, (1 - u) * high_a + u * high_b
            shift = wide * (1 if u == 0.0 else -1 if u == 1.0 else 0)
            quad(PLAIN, [low + (shift - wide) * along, low + (shift + wide) * along, high + (shift + wide) * along, high + (shift - wide) * along], blank, dark * 1.5)
    # What is inside shows dimly through the glass: a floor and a console's worth of dark.
    disc(lean(sill) - 0.05, sill + 0.02, dark)
    # The roof, with its edge, and the masts and the beacon it carries.
    disc(1.02 * R, head, pale * 0.55)
    band(PLAIN, 1.02 * R, head, 1.04 * R, H - 0.18, pale * 0.85)
    band(PLAIN, 1.04 * R, H - 0.18, 0.2 * R, H, pale, pale * 1.04)
    disc(0.2 * R, H, pale * 1.04)
    for east, north, rise, thick in ((0.45 * R, 0.30 * R, 3.6, 0.045), (-0.50 * R, 0.10 * R, 2.2, 0.03), (0.05 * R, -0.55 * R, 1.4, 0.03)):
        foot = middle + [east, north, H - 0.1]
        for dx, dy in ((1, 0), (0, 1)):
            side = np.array([dx, dy, 0.0]) * thick
            quad(PLAIN, [foot - side, foot + side, foot + side + [0, 0, rise], foot - side + [0, 0, rise]], blank, pale * 0.9)
    lamp = middle + [0.0, 0.0, H]
    for k in range(4):
        a, b = 0.28 * np.array([np.cos(np.pi / 2 * k + 0.6), np.sin(np.pi / 2 * k + 0.6), 0]), 0.28 * np.array([np.cos(np.pi / 2 * (k + 1) + 0.6), np.sin(np.pi / 2 * (k + 1) + 0.6), 0])
        quad(PLAIN, [lamp + a, lamp + b, lamp + b + [0, 0, 0.55], lamp + a + [0, 0, 0.55]], blank, np.array([0.55, 0.08, 0.06]) if k % 2 else pale)
    quad(PLAIN, [lamp + [0.2, 0.2, 0.55], lamp + [-0.2, 0.2, 0.55], lamp + [-0.2, -0.2, 0.55], lamp + [0.2, -0.2, 0.55]], blank, dark * 2)

out = glb.File()
out.repeat = True
out.images = [encoded(siding()), encoded(seam()), encoded(door()), encoded(windows()), encoded(membrane())]
out.materials = [glb.Material("ribbed metal siding", (1, 1, 1, 1), 0.0, 0.55, image=0), glb.Material("standing-seam roof", (1, 1, 1, 1), 0.0, 0.42, image=1),
                 glb.Material("hangar door", (1, 1, 1, 1), 0.0, 0.5, image=2), glb.Material("panel wall with windows", (1, 1, 1, 1), 0.0, 0.6, image=3),
                 glb.Material("trim and roof plant", (1, 1, 1, 1), 0.0, 0.7), glb.Material("roof membrane", (1, 1, 1, 1), 0.0, 0.8, image=4),
                 glb.Material("glass", (1, 1, 1, 1), 0.0, 0.06)]
parts = []
for material, items in quads.items():
    if not items:
        continue
    corners = np.stack([q[0] for q in items])                         # (Q, 4, 3)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    index = 4 * np.arange(len(items))[:, None]
    parts.append(glb.Part(glb.to_gltf(corners.reshape(-1, 3)), np.concatenate([index + [0, 1, 2], index + [0, 2, 3]]), material,
                          glb.to_gltf(np.repeat(normal, 4, 0)), np.stack([q[1] for q in items]).reshape(-1, 2), np.stack([q[2] for q in items]).reshape(-1, 3)))
out.nodes.append(glb.Node("buildings", parts))
path = os.path.join(folder, "buildings.glb")
glb.write(path, out)
print(f"buildings.glb: {len(stand['buildings'])} buildings as {sum(kinds.values())} boxes ({', '.join(f'{v} {k}' for k, v in kinds.items())}), {len(stand.get('towers', []))} towers, {out.triangles():,} triangles, {os.path.getsize(path) / 1e3:.0f} kB")
