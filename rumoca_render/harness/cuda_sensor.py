#!/usr/bin/env python3
"""A batched sensor camera on CUDA: depth, segmentation id and color for many worlds at once.

1. Agreement: the SensorPixel kernel on CUDA and on WebGPU against the CPU reference (`rumoca sim`).
2. A batch: one camera per world, the worlds taken from the rows of a Render-system pose trace,
   every image written into one buffer that stays in device memory.
"""
import csv, json, os, re, subprocess, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cuda"))
from device import Device
from pixels import PixelKernel, capped, RUMOCA, RUMOCA_SRC, MSL

source = os.path.join(ROOT, "modelica/RumocaRender.mo")
device = Device()

# --- 1. agreement -------------------------------------------------------------------------
reference_csv = os.path.join(ROOT, "out/sensor_reference.csv")
run = capped([RUMOCA, "sim", source, "--model", "RumocaRender.SensorReference", "--source-root", f"{RUMOCA_SRC}/modelica/Rumoca",
              "--source-root", MSL, "--t-end", "0.1", "--dt", "0.1", "-o", reference_csv])
rows = list(csv.reader(open(reference_csv, newline="")))
value = dict(zip(rows[0], map(float, rows[-1])))
def array(name):
    cells = {tuple(int(i) for i in m[1].split(",")): v for k, v in value.items() if (m := re.fullmatch(re.escape(name) + r"\[([0-9, ]+)\]", k))}
    shape = tuple(max(i[d] for i in cells) for d in range(len(next(iter(cells)))))
    a = np.zeros(shape)
    for index, v in cells.items():
        a[tuple(i - 1 for i in index)] = v
    return a
reference = array("image")
height, width, _ = reference.shape
scene = dict(pose=array("scenePose"), fovY=1.0, spheres=array("sceneSpheres"), boxes=array("sceneBoxes"), planeHeight=0.0, range=50.0)

def channels(kernel, image):
    """Kernel outputs in the order depth, id, rgb."""
    order = [kernel.outputs["depth"], kernel.outputs["id"]] + [kernel.outputs["rgb"] + i for i in range(3)]
    return image[..., order]

def compare(a, b):
    error = np.abs(a - b)
    return dict(max_depth_error_m=float(error[..., 0].max()), pixels_with_another_id=int((error[..., 1] > 0.5).sum()),
                max_color_error=float(error[..., 2:].max()))

report = dict(size=[width, height], agreement={})
kernels = {}
for label, single in (("CUDA binary64", False), ("CUDA binary32", True)):
    started = time.time()
    kernels[label] = kernel = PixelKernel(device, source, "RumocaRender.SensorPixel", single=single)
    image = channels(kernel, kernel.read(kernel.render(kernel.bind(scene), width, height), 1, width, height)[0].astype(np.float64))
    report["agreement"][label] = compare(image, reference)
    print(f"{label}: {report['agreement'][label]}  (build {time.time() - started:.1f} s)", flush=True)
# WebGPU publishes this kernel's color; depth and id go through the frame graph in a real pass.
subprocess.run([os.path.join(ROOT, "harness/kernels.sh"), "RumocaRender.SensorPixel"], capture_output=True)
scene_file, raw = os.path.join(ROOT, "out/sensor_scene.json"), os.path.join(ROOT, "out/sensor_webgpu.f32")
json.dump({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in scene.items()}, open(scene_file, "w"))
run = subprocess.run([os.path.join(ROOT, "target/release/rumoca-render"), "--kernel", os.path.join(ROOT, "out/kernels/RumocaRender_SensorPixel.wgsl"),
                      "--scene", scene_file, "--size", f"{width}x{height}", "--raw", raw], capture_output=True, text=True)
if run.returncode == 0:
    webgpu = np.fromfile(raw, dtype=np.float32).reshape(height, width, 4)[..., :3].astype(np.float64)
    report["agreement"]["WebGPU binary32, color only"] = dict(max_color_error=float(np.abs(webgpu - reference[..., 2:]).max()))
    print("WebGPU binary32, color only:", report["agreement"]["WebGPU binary32, color only"], flush=True)
else:
    print("WebGPU run failed:", run.stderr[-500:])

# --- 2. a batch of worlds -----------------------------------------------------------------
trace = os.path.join(ROOT, "out/traces/G1March.csv")
rows = csv.reader(open(trace, newline=""))
header = next(rows)
column = {name: i for i, name in enumerate(header)}
links = [[column[f"render.linkPose[1,{k},{j}]"] for j in (1, 2, 3)] for k in range(1, 31)]
samples = [row for row in rows]
kernel = kernels["CUDA binary32"]
radius = np.full(30, 0.07)
radius[[0, 15]] = 0.11     # pelvis and torso

def worlds(count):
    """One world per trace row, evenly spaced: the robot's link spheres, a crate, a panel, and a camera 3 m away."""
    table = np.zeros((count, kernel.p_count), dtype=np.float32)
    for world in range(count):
        row = samples[(world * len(samples)) // count]
        centers = np.array([[float(row[c]) for c in link] for link in links])
        root = centers[0]
        angle = 2 * np.pi * world / count
        eye = root + np.array([3.0 * np.cos(angle), 3.0 * np.sin(angle), 0.6])
        yaw = angle + np.pi                      # look back at the robot
        pitch = 0.18                             # and slightly down
        q = np.array([np.cos(yaw / 2) * np.cos(pitch / 2), -np.sin(yaw / 2) * np.sin(pitch / 2),
                      np.cos(yaw / 2) * np.sin(pitch / 2), np.sin(yaw / 2) * np.cos(pitch / 2)])
        ground = root[2] - 0.80
        crate = [root[0] + 0.9, root[1] + 0.4, ground + 0.25, 1, 0, 0, 0, 0.25, 0.2, 0.25]
        panel = [root[0] - 0.6, root[1] - 1.2, ground + 0.6, 0.9239, 0, 0, 0.3827, 0.5, 0.04, 0.6]
        table[world] = kernel.bind(dict(pose=np.concatenate([eye, q]), fovY=1.0, spheres=np.column_stack([centers, radius]),
                                        boxes=np.array([crate, panel]), planeHeight=ground, range=50.0))
    return table

timing = []
for count, w, h in ((1024, 64, 64), (4096, 64, 64), (4096, 84, 84), (1024, 160, 120), (16, 640, 480)):
    table = worlds(min(count, 512))
    table = np.tile(table, (count // len(table) + 1, 1))[:count]
    image = kernel.render(table, w, h)
    device.wait()
    started = time.perf_counter()
    repeats = 10
    for _ in range(repeats):
        kernel.render(table, w, h, image=image)
    device.wait()
    seconds = (time.perf_counter() - started) / repeats
    timing.append(dict(worlds=count, width=w, height=h, ms=round(seconds * 1e3, 3), images_per_s=round(count / seconds),
                       mpix_per_s=round(count * w * h / seconds / 1e6, 1)))
    print(f"{count:5d} worlds x {w}x{h}: {seconds * 1e3:8.3f} ms  {timing[-1]['images_per_s']:8d} images/s  {timing[-1]['mpix_per_s']:7.1f} Mpix/s", flush=True)
    if (count, w) == (16, 640):
        pictures = channels(kernel, kernel.read(image, count, w, h))
    device.free(image)
report["batch"] = timing
json.dump(report, open(os.path.join(ROOT, "out/cuda_sensor.json"), "w"), indent=1)

# Depth and color of four worlds, side by side, for a look.
import struct, zlib
def png(path, rgb):
    data = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    raw = b"".join(b"\x00" + row.tobytes() for row in data)
    chunk = lambda kind, body: struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", data.shape[1], data.shape[0], 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
picks = pictures[[0, 4, 8, 12]]
color = np.concatenate([np.clip(p[..., 2:], 0, 1) ** (1 / 2.2) for p in picks], axis=1)
depth = np.concatenate([np.repeat(np.where(p[..., :1] > 0, 1 - np.clip(p[..., :1] / 8, 0, 1), 0), 3, axis=2) for p in picks], axis=1)
png(os.path.join(ROOT, "out/cuda_sensor.png"), np.concatenate([color, depth], axis=0)[::2, ::2])
print("wrote out/cuda_sensor.png: color above, depth below, four of the worlds")
