#!/usr/bin/env python3
"""Fetch a patch of surveyed ground: an aerial photograph and a surface elevation grid.

    world/fetch.py scenes/purdue_apron.world.toml

Both come from public image services that answer ArcGIS `exportImage` requests, resampled
onto a grid that is square in local east-north metres about the world's reference point.
The results are kept in out/world/NAME/ (photo.npy as uint8 [rows, cols, 3] with row 0 at
the north edge; surface.npy as float32 [rows, cols] metres up, row 0 at the south edge).
"""
import io, json, os, sys, time, tomllib, urllib.parse, urllib.request
from math import cos, radians, sin, sqrt
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def scales(latitude):
    """Metres per degree east and north on the WGS 84 ellipsoid at a latitude."""
    radius, e2, phi = 6378137.0, 0.00669437999014, radians(latitude)
    return (radians(1) * radius / sqrt(1 - e2 * sin(phi) ** 2) * cos(phi),
            radians(1) * radius * (1 - e2) / (1 - e2 * sin(phi) ** 2) ** 1.5)

def export(service, frame, bounds, size, raster, **extra):
    """One image of `bounds` (west, south, east, north metres) at `size` (columns, rows).

    Pixels are square in metres, not in degrees: the service must not widen the bounds to square them (`adjustAspectRatio`)."""
    east, north = scales(frame["latitude"])
    w, s, e, n = bounds
    box = (frame["longitude"] + w / east, frame["latitude"] + s / north, frame["longitude"] + e / east, frame["latitude"] + n / north)
    query = dict(bbox=",".join(f"{v:.10f}" for v in box), bboxSR=4326, imageSR=4326, size=f"{size[0]},{size[1]}", format=raster, f="image",
                 interpolation="RSP_BilinearInterpolation", adjustAspectRatio="false", **extra)
    request = urllib.request.Request(service + "/exportImage?" + urllib.parse.urlencode(query), headers={"User-Agent": "python-urllib"})
    for attempt in range(6):
        try:
            return urllib.request.urlopen(request, timeout=300).read()
        except OSError as error:
            if attempt == 5:
                raise
            print(f"  retry after {error}", flush=True)
            time.sleep(5 * (attempt + 1))

def tiled(service, frame, bounds, step, raster, decode, limit=(4000, 3500), **extra):
    """The whole of `bounds` sampled every `step` metres, fetched in pieces the service accepts. Row 0 is north."""
    w, s, e, n = bounds
    cols, rows = round((e - w) / step), round((n - s) / step)
    parts = []
    for top in range(0, rows, limit[1]):
        strip = []
        for left in range(0, cols, limit[0]):
            wide, tall = min(limit[0], cols - left), min(limit[1], rows - top)
            piece = (w + left * step, n - (top + tall) * step, w + (left + wide) * step, n - top * step)
            strip.append(decode(export(service, frame, piece, (wide, tall), raster, **extra)))
            assert strip[-1].shape[:2] == (tall, wide), strip[-1].shape
            print(f"  {left + wide}/{cols} x {top + tall}/{rows}", flush=True)
        parts.append(np.concatenate(strip, axis=1))
    return np.concatenate(parts, axis=0)

def fetch(config):
    world = tomllib.load(open(config, "rb"))
    folder = os.path.join(ROOT, "out/world", world["name"])
    os.makedirs(folder, exist_ok=True)
    frame, bounds = world["frame"], world["patch"]["bounds"]
    photo, surface = os.path.join(folder, "photo.npy"), os.path.join(folder, "surface.npy")
    if not os.path.exists(photo):
        print("photo", flush=True)
        image = tiled(world["photo"]["service"], frame, bounds, world["photo"]["texel"], "png",
                      lambda data: np.asarray(Image.open(io.BytesIO(data)).convert("RGB")))
        np.save(photo, image)
    if not os.path.exists(surface):
        print("surface", flush=True)
        # Samples sit on cell corners: one more than the cells along each side, so the outer samples are on the patch edge.
        step = world["surface"]["spacing"]
        w, s, e, n = bounds
        cols, rows = round((e - w) / step) + 1, round((n - s) / step) + 1
        grown = (w - step / 2, s - step / 2, w + (cols - 0.5) * step, s + (rows - 0.5) * step)
        heights = tiled(world["surface"]["service"], frame, grown, step, "tiff", lambda data: np.asarray(Image.open(io.BytesIO(data)), dtype=np.float32),
                        limit=(1500, 1500), pixelType="F32")       # the elevation service refuses larger pieces at times
        up = heights[::-1] * world["surface"]["unit"] - frame["datum"]
        assert np.isfinite(up).all() and up.min() > -200 and up.max() < 2000, (up.min(), up.max())
        np.save(surface, up.astype(np.float32))
    json.dump(world, open(os.path.join(folder, "world.json"), "w"), indent=1)
    return folder, world

if __name__ == "__main__":
    folder, world = fetch(sys.argv[1])
    photo, surface = np.load(os.path.join(folder, "photo.npy"), mmap_mode="r"), np.load(os.path.join(folder, "surface.npy"))
    print(f"{folder}: photo {photo.shape[1]} x {photo.shape[0]}, surface {surface.shape[1]} x {surface.shape[0]}, "
          f"up {surface.min():.1f} to {surface.max():.1f} m")
