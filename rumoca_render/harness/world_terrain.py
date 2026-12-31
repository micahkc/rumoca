#!/usr/bin/env python3
"""The surveyed-ground kernels: a camera over an elevation grid and its photograph, inside a triangle scene.

1. Agreement with the CPU: `RumocaTerrain.worldSensorArea` on CUDA against `rumoca sim` of the same
   function, on a small made-up world (a bumpy grid, a random photograph, a floor around it).
2. The walk over the real patch against a march that knows nothing of the pyramid: for every pixel of
   random views, the first point along the ray that lies under the surface, found in small steps in numpy.
3. The photograph against the fetched image: straight down from low height, where a pixel is smaller than
   a texel, and from far up, where a pixel covers many.
4. Throughput.

    harness/world_terrain.py [scenes/purdue_apron.world.toml]
"""
import csv, json, os, re, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ("cuda", "diff", "world"):
    sys.path.insert(0, os.path.join(ROOT, folder))
from device import Device
from pixels import PixelKernel, capped, RUMOCA, RUMOCA_SRC, MSL
from sensor import literal
import triangles, terrain

TERRAIN, RAYS, RENDER, SENSORS = (os.path.join(ROOT, "modelica", name) for name in ("RumocaTerrain.mo", "RumocaRays.mo", "RumocaRender.mo", "RumocaSensors.mo"))
DIMENSIONS = dict(nodes="nNodes", triangles="nTriangles", attributes="nTriangles", materials="nMaterials", texels="nTexels",
                  heights="nHeights", summits="nSummits", photo="nPhoto")
SUN = dict(sunDirection=[0.36, -0.48, 0.80], sunRadiance=[3.2, 3.0, 2.7], farthest=1e9, well=1e9, exposure=0.25)
CONFIG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "scenes/purdue_apron.world.toml")
device = Device()
report = {}

def kernel_for(model, scene, ground, single):
    return PixelKernel(device, TERRAIN, f"RumocaTerrain.{model}", roots=[RAYS, RENDER, SENSORS], single=single,
                       tables=dict(scene.tables(), **ground.tables()), dimensions=DIMENSIONS)

def look(position, yaw, pitch):
    """A pose at `position` looking along `yaw` (from east, toward north) and `pitch` below the horizon."""
    cy, sy, cp, sp = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    return np.concatenate([position, [cy * cp, -sy * sp, cy * sp, sy * cp]])

def rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

def rays(pose, width, height, fov):
    """Unit directions in the world of the rays through every pixel centre, and their components along the optical axis."""
    t = np.tan(fov / 2)
    row, col = np.meshgrid(np.arange(1, height + 1), np.arange(1, width + 1), indexing="ij")
    body = np.stack([np.ones(row.shape), -(2 * (col - 0.5) / width - 1) * t * width / height, (1 - 2 * (row - 0.5) / height) * t], axis=-1)
    body /= np.linalg.norm(body, axis=-1, keepdims=True)
    return body @ rotation(np.asarray(pose[3:])).T, body[..., 0]

# --- 1. the CPU reference ----------------------------------------------------------------------
rng = np.random.default_rng(7)
small = triangles.small()
cells = (12, 9)
x, y = np.meshgrid(np.arange(cells[0] + 1), np.arange(cells[1] + 1))
bumps = 0.15 + 0.12 * np.sin(0.9 * x) * np.cos(0.7 * y) + np.where((x > 6) & (x < 10) & (y > 2) & (y < 6), 0.55, 0.0)      # a block with sheer sides
toy_world = dict(patch=dict(bounds=[-2.0, -1.5, -2.0 + 0.3 * cells[0], -1.5 + 0.3 * cells[1]]), surface=dict(spacing=0.3), photo=dict(texel=0.15))
toy = terrain.Ground(toy_world, rng.integers(0, 256, size=(18, 24, 3), dtype=np.uint8), bumps, radiance=1.3, photo_top=2)
W, H = 24, 18
view = dict(pose=[-3.4, -2.6, 1.7, 0.9484, 0.0733, 0.1716, 0.2562], fovY=1.0, range=100.0, **SUN, terrain=toy.terrain, haze=[0.02, 0.7, 0.8, 0.9],
            distortion=[-0.2, 0.05, 0.001, -0.001, 0.0], poseEnd=[-3.3, -2.7, 1.75, 0.9455, 0.0750, 0.1800, 0.2600], readout=0.6, shutter=0.3)
work = os.path.join(ROOT, "out/world_check")
os.makedirs(work, exist_ok=True)
t = dict(small.tables(), **toy.tables())
open(os.path.join(work, "WorldReference.mo"), "w").write(
    "model WorldReference\n" + "".join(f"  parameter Real {name}[{rows.shape[0]},{rows.shape[1]}]={literal(rows)};\n" for name, rows in t.items())
    + f"  output Real image[{H},{W},11];\nprotected\n  Real at[{H},{W},2];\nequation\n  for r in 1:{H} loop\n    for c in 1:{W} loop\n"
    f"      at[r,c,:]=RumocaSensors.idealPixel(r,c,{W},{H},{view['fovY']},{literal(view['distortion'])});\n"
    f"      image[r,c,:]=RumocaTerrain.worldSensorArea(at[r,c,1],at[r,c,2],{W},{H},{literal(view['pose'])},{literal(view['poseEnd'])},"
    f"{view['readout']}*(r-0.5)/{H},{view['shutter']},{view['fovY']},nodes,triangles,attributes,materials,texels,zeros(1,12),heights,summits,photo,"
    f"{literal(toy.terrain)},{literal(SUN['sunDirection'])},{literal(SUN['sunRadiance'])},{view['range']},{literal(view['haze'])});\n"
    "    end for;\n  end for;\nend WorldReference;\n")
started = time.time()
run = capped([RUMOCA, "sim", os.path.join(work, "WorldReference.mo"), "--model", "WorldReference", "--source-root", TERRAIN, "--source-root", RAYS,
              "--source-root", RENDER, "--source-root", SENSORS, "--source-root", MSL, "--t-end", "0.1", "--dt", "0.1", "-o", os.path.join(work, "reference.csv")])
if run.returncode != 0:
    sys.exit(re.sub(r"\x1b\[[0-9;]*m", "", run.stdout + run.stderr)[-3000:])
rows = list(csv.reader(open(os.path.join(work, "reference.csv"), newline="")))
value = dict(zip(rows[0], map(float, rows[-1])))
reference = np.zeros((H, W, 11))
for key, v in value.items():
    if (m := re.fullmatch(r"image\[(\d+),(\d+),(\d+)\]", key)):
        reference[int(m[1]) - 1, int(m[2]) - 1, int(m[3]) - 1] = v
seen = reference[..., 1]
print(f"CPU reference of {W}x{H} pixels: {time.time() - started:.1f} s; pixels on the ground {int((seen < 0).sum())}, on triangles {int((seen > 0).sum())}, "
      f"on the sky {int((seen == 0).sum())}", flush=True)
report["cpu"] = dict(size=[W, H], on_ground=int((seen < 0).sum()), on_triangles=int((seen > 0).sum()), on_sky=int((seen == 0).sum()), agreement={})
for label, single in (("CUDA binary64", False), ("CUDA binary32", True)):
    kernel = kernel_for("WorldSensorArea", small, toy, single)
    o = kernel.outputs
    image = kernel.read(kernel.render(kernel.bind(view), W, H), 1, W, H)[0].astype(np.float64)
    same = np.abs(image[..., o["id"]] - reference[..., 1]) < 0.5
    result = dict(pixels_with_another_surface=int((~same).sum()), max_depth_error_m=float(np.abs(image[..., o["depth"]] - reference[..., 0])[same].max()),
                  max_color_error=float(np.abs(image[..., o["rgb"]:o["rgb"] + 3] - reference[..., 2:5])[same].max()))
    report["cpu"]["agreement"][label] = result
    print(label, result, flush=True)

# --- 2. the walk against a march ---------------------------------------------------------------
started = time.time()
ground, world = terrain.load(CONFIG)
scene = triangles.load(f"{RUMOCA_SRC}/modelica/packs/" + world["scenery"]["mesh"])
west, south, east, north = ground.bounds
report["world"] = dict(name=world["name"], cells=[int(ground.terrain[3]), int(ground.terrain[4])], cell_m=ground.cell, photo_texels=[int((east - west) / ground.texel), int((north - south) / ground.texel)],
                       texel_m=ground.texel, table_entries=ground.sizes(), scenery_triangles=len(scene.triangles) - triangles.LEAF, prepare_seconds=round(time.time() - started, 1))
print("world:", report["world"], flush=True)

def march(pose, width, height, fov, limit, step=0.02):
    """Distance along each pixel's ray to the first point under the surface, to within `step`; `limit` where there is none."""
    direction, _ = rays(pose, width, height, fov)
    direction = direction.reshape(-1, 3)
    origin = np.asarray(pose[:3])
    found = np.full(len(direction), limit)
    alive = np.ones(len(direction), dtype=bool)
    for start in np.arange(0.0, limit, 200 * step):
        index = np.nonzero(alive)[0]
        if not len(index):
            break
        along = start + step * np.arange(200)
        points = origin + along[None, :, None] * direction[index][:, None, :]
        inside = (points[..., 0] >= west) & (points[..., 0] <= east) & (points[..., 1] >= south) & (points[..., 1] <= north)
        under = inside & (points[..., 2] < ground.elevation(points[..., 0], points[..., 1]))
        first = np.argmax(under, axis=1)
        hit = under[np.arange(len(index)), first]
        found[index[hit]] = along[first[hit]]
        alive[index[hit]] = False
    return found.reshape(height, width)

MW, MH, FOV = 64, 48, 1.0
checks = {}
for label, single in (("CUDA binary64", False), ("CUDA binary32", True)):
    kernel = kernel_for("WorldSensorTrace", scene, ground, single)
    o = kernel.outputs
    worst, off, grounded, missed, extra = 0.0, [], 0, 0, 0
    views = np.random.default_rng(3)
    for n in range(12):
        position = [views.uniform(west + 60, east - 60), views.uniform(south + 60, north - 60), views.uniform(15, 90)]
        pose = look(position, views.uniform(0, 2 * np.pi), views.uniform(0.2, 1.5))
        image = kernel.read(kernel.render(kernel.bind(dict(pose=pose, poseEnd=pose, fovY=FOV, range=3000.0, terrain=ground.terrain, **SUN)), MW, MH), 1, MW, MH)[0].astype(np.float64)
        _, forward = rays(pose, MW, MH, FOV)
        on_ground = image[..., o["id"]] < -0.5
        distance = np.where(image[..., o["depth"]] > 0, image[..., o["depth"]] / forward, 3000.0)
        marched = march(pose, MW, MH, FOV, 700.0)
        near = on_ground & (distance < 690)
        # A step of the march lowers the ray by at most the step: the two distances may differ by a step, more where the ray grazes.
        gap = np.abs(distance - marched)[near]
        off.append(gap)
        grounded += int(near.sum())
        missed += int((near & (marched >= 699)).sum())                                  # the kernel met ground the march never went under
        extra += int((~on_ground & (marched < np.minimum(distance, 690) - 0.5)).sum())  # the march met ground before what the kernel saw
    off = np.concatenate(off)
    checks[label] = dict(pixels_on_ground=grounded, median_gap_m=float(np.median(off)), p99_gap_m=float(np.percentile(off, 99)), share_within_5cm=float((off < 0.05).mean()),
                         share_within_50cm=float((off < 0.5).mean()), ground_the_march_never_met=missed, ground_only_the_march_met=extra)
    print("walk against march,", label, checks[label], flush=True)
    kernel.close()                       # the photograph alone is a quarter of this device's memory in binary64
report["walk"] = checks

# --- 3. the photograph ---------------------------------------------------------------------------
photo = np.load(os.path.join(ROOT, "out/world", world["name"], "photo.npy"), mmap_mode="r")
kernel = kernel_for("WorldSensorPixel", scene, ground, True)
o = kernel.outputs
PW = PH = 256
centre = np.array([(west + east) / 2 + 37.3, (south + north) / 2 - 21.7])
report["photo"] = {}
for name, height_above in (("near", 12.0), ("far", 900.0)):
    z = float(ground.elevation(centre[0], centre[1])) + height_above
    pose = look([centre[0], centre[1], z], np.pi / 2, np.pi / 2 - 1e-6)           # straight down, the image's top toward north
    fov = 0.5
    image = kernel.read(kernel.render(kernel.bind(dict(pose=pose, poseEnd=pose, fovY=fov, range=5000.0, terrain=ground.terrain, **SUN)), PW, PH), 1, PW, PH)[0].astype(np.float64)
    direction, forward = rays(pose, PW, PH, fov)
    points = pose[:3] + (image[..., o["depth"]] / forward)[..., None] * direction
    px, py = (points[..., 0] - west) / ground.texel, (north - points[..., 1]) / ground.texel
    footprint = image[..., o["depth"]] * 2 * np.tan(fov / 2) / PH
    if name == "near":
        # Smaller than a texel: the four texels around the point, weighted by distance, as stored.
        x0, y0 = np.floor(px - 0.5).astype(int), np.floor(py - 0.5).astype(int)
        fx, fy = (px - 0.5 - x0)[..., None], (py - 0.5 - y0)[..., None]
        p = lambda yy, xx: np.asarray(photo)[np.clip(yy, 0, photo.shape[0] - 1), np.clip(xx, 0, photo.shape[1] - 1)].astype(np.float64)
        expected = ((1 - fy) * ((1 - fx) * p(y0, x0) + fx * p(y0, x0 + 1)) + fy * ((1 - fx) * p(y0 + 1, x0) + fx * p(y0 + 1, x0 + 1))) / 255.0
    else:
        # Many texels wide: the mean in linear light of the texels under the pixel's square of ground, then encoded.
        half = np.median(footprint) / ground.texel / 2
        full = (np.asarray(photo).astype(np.float64) / 255.0) ** 2.2
        total = np.pad(full.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0), (0, 0)))
        box = lambda a, b, c, d: total[b, d] - total[a, d] - total[b, c] + total[a, c]
        ya, yb = np.clip(np.rint(py - half).astype(int), 0, photo.shape[0]), np.clip(np.rint(py + half).astype(int), 0, photo.shape[0])
        xa, xb = np.clip(np.rint(px - half).astype(int), 0, photo.shape[1]), np.clip(np.rint(px + half).astype(int), 0, photo.shape[1])
        expected = (box(ya, yb, xa, xb) / np.maximum(1, (yb - ya) * (xb - xa))[..., None]) ** (1 / 2.2)
    got = np.clip(image[..., o["rgb"]:o["rgb"] + 3], 0, None) ** (1 / 2.2)
    inside = (image[..., o["id"]] < -0.5) & (px > 2 * footprint.max() / ground.texel + 2) & (py > 2 * footprint.max() / ground.texel + 2) \
        & (px < photo.shape[1] - 2 * footprint.max() / ground.texel - 2) & (py < photo.shape[0] - 2 * footprint.max() / ground.texel - 2)
    error = np.abs(got - expected)[inside] * 255
    report["photo"][name] = dict(height_above_m=height_above, texels_per_pixel=float(np.median(footprint) / ground.texel), pixels=int(inside.sum()),
                                 mean_difference_of_255=float(error.mean()), p99_difference_of_255=float(np.percentile(error, 99)), image_spread_of_255=float(expected[inside].std() * 255))
    print("photograph,", name, report["photo"][name], flush=True)

# --- 4. throughput ---------------------------------------------------------------------------------
kernel.close()
report["throughput"] = {}
for model in ("WorldSensorPixel", "WorldSensorArea"):
    kernel = kernel_for(model, scene, ground, True)
    views = np.random.default_rng(5)
    for cameras, width, height in ((1, 640, 480), (16, 640, 480), (256, 160, 120)):
        table = np.stack([kernel.bind(dict(pose=look([views.uniform(west + 100, east - 100), views.uniform(south + 100, north - 100), views.uniform(25, 70)],
                                                     views.uniform(0, 2 * np.pi), views.uniform(0.2, 1.2)), fovY=1.0, range=20000.0, terrain=ground.terrain,
                                           haze=[4e-5, 0.75, 0.82, 0.92], **SUN)) for _ in range(cameras)])
        table[:, kernel.inputs["poseEnd"]:kernel.inputs["poseEnd"] + 7] = table[:, kernel.inputs["pose"]:kernel.inputs["pose"] + 7]
        times = []
        for _ in range(3):
            started = time.perf_counter()
            buffer = kernel.render(table, width, height)
            device.wait()
            times.append(time.perf_counter() - started)
            device.free(buffer)
        ms = 1e3 * min(times)
        report["throughput"][f"{model} {cameras}x{width}x{height}"] = dict(ms=round(ms, 2), images_per_second=round(cameras / ms * 1e3, 1), megapixels_per_second=round(cameras * width * height / ms / 1e3, 1))
        print(f"{model:17s} {cameras:4d} x {width}x{height}: {ms:8.2f} ms", flush=True)
    kernel.close()

json.dump(report, open(os.path.join(ROOT, "out/world_terrain.json"), "w"), indent=1)
ok = (all(a["pixels_with_another_surface"] == 0 for a in report["cpu"]["agreement"].values()) and report["cpu"]["agreement"]["CUDA binary64"]["max_depth_error_m"] < 1e-9
      and report["cpu"]["agreement"]["CUDA binary64"]["max_color_error"] < 1e-9
      and all(c["share_within_50cm"] > 0.99 and c["ground_the_march_never_met"] == 0 for c in checks.values())
      and report["photo"]["near"]["mean_difference_of_255"] < 0.6 and report["photo"]["far"]["mean_difference_of_255"] < 4)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
