#!/usr/bin/env python3
"""The triangle ray kernels on CUDA: a sensor camera over a glTF world.

1. Agreement with the CPU: MeshSensorPixel on CUDA against `rumoca sim` of the same function, on a small scene.
2. Agreement with the rasterizer: depth of the harbor from the ray kernel on CUDA against the world positions
   the display path's G-buffer holds for the same camera. Two visibility methods, one set of triangles.
3. Throughput for batches of cameras, and an image.
"""
import csv, json, os, re, subprocess, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cuda"))
sys.path.insert(0, os.path.join(ROOT, "diff"))
from device import Device
from pixels import PixelKernel, capped, RUMOCA, RUMOCA_SRC, MSL
from sensor import literal
import triangles

RAYS, RENDER, SENSORS = (os.path.join(ROOT, "modelica", name) for name in ("RumocaRays.mo", "RumocaRender.mo", "RumocaSensors.mo"))
DIMENSIONS = dict(nodes="nNodes", triangles="nTriangles", attributes="nTriangles", materials="nMaterials", texels="nTexels")
SUN = dict(sunDirection=[0.36, -0.48, 0.80], sunRadiance=[3.2, 3.0, 2.7], farthest=1e9, well=1e9, exposure=0.25)
device = Device()
report = {}

def kernel_for(scene, single):
    return PixelKernel(device, RAYS, "RumocaRays.MeshSensorPixel", roots=[RENDER, SENSORS], single=single, tables=scene.tables(), dimensions=DIMENSIONS)

def channels(kernel, image):
    order = [kernel.outputs["depth"], kernel.outputs["id"]] + [kernel.outputs["rgb"] + i for i in range(3)] + [kernel.outputs["visited"]]
    return image[..., order].astype(np.float64)

def png(path, rgb):
    import struct, zlib
    data = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    raw = b"".join(b"\x00" + row.tobytes() for row in data)
    chunk = lambda kind, body: struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", data.shape[1], data.shape[0], 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))

shown = lambda rgb: (np.maximum(rgb, 0) / (1 + np.maximum(rgb, 0))) ** (1 / 2.2)

# --- 1. the CPU reference ----------------------------------------------------------------------
small = triangles.small()
W, H = 32, 24
# The reference view has a distorting lens and a rolling shutter, so the CPU comparison covers them.
view = dict(pose=[-3.2, -1.6, 1.6, 0.9484, 0.0733, 0.1716, 0.2562], fovY=1.0, range=100.0, **SUN,
            distortion=[-0.2, 0.05, 0.001, -0.001, 0.0], poseEnd=[-3.1, -1.7, 1.65, 0.9455, 0.0750, 0.1800, 0.2600], readout=1.0)
work = os.path.join(ROOT, "out/rays")
os.makedirs(work, exist_ok=True)
t = small.tables()
open(os.path.join(work, "MeshReference.mo"), "w").write(
    "model MeshReference\n" + "".join(f"  parameter Real {name}[{rows.shape[0]},{rows.shape[1]}]={literal(rows)};\n" for name, rows in t.items())
    + f"  output Real image[{H},{W},10];\nprotected\n  Real at[{H},{W},2];\n  Real from[{H},7];\nequation\n  for r in 1:{H} loop\n"
    f"    from[r,:]=RumocaSensors.shutterPose({literal(view['pose'])},{literal(view['poseEnd'])},{view['readout']}*(r-0.5)/{H});\n    for c in 1:{W} loop\n"
    f"      at[r,c,:]=RumocaSensors.idealPixel(r,c,{W},{H},{view['fovY']},{literal(view['distortion'])});\n"
    f"      image[r,c,:]=RumocaRays.meshSensorPixel(at[r,c,1],at[r,c,2],{W},{H},from[r,:],{view['fovY']},nodes,triangles,attributes,materials,texels,"
    f"{literal(SUN['sunDirection'])},{literal(SUN['sunRadiance'])},{view['range']});\n    end for;\n  end for;\nend MeshReference;\n")
started = time.time()
run = capped([RUMOCA, "sim", os.path.join(work, "MeshReference.mo"), "--model", "MeshReference", "--source-root", RAYS, "--source-root", RENDER, "--source-root", SENSORS,
              "--source-root", MSL, "--t-end", "0.1", "--dt", "0.1", "-o", os.path.join(work, "reference.csv")])
if run.returncode != 0:
    sys.exit(re.sub(r"\x1b\[[0-9;]*m", "", run.stdout + run.stderr)[-3000:])
rows = list(csv.reader(open(os.path.join(work, "reference.csv"), newline="")))
value = dict(zip(rows[0], map(float, rows[-1])))
reference = np.zeros((H, W, 10))
for key, v in value.items():
    if (m := re.fullmatch(r"image\[(\d+),(\d+),(\d+)\]", key)):
        reference[int(m[1]) - 1, int(m[2]) - 1, int(m[3]) - 1] = v
print(f"CPU reference of {W}x{H} pixels over {len(small.triangles) - triangles.LEAF} triangles: {time.time() - started:.1f} s", flush=True)
report["cpu"] = dict(size=[W, H], triangles=len(small.triangles) - triangles.LEAF, agreement={})
for label, single in (("CUDA binary64", False), ("CUDA binary32", True)):
    kernel = kernel_for(small, single)
    image = channels(kernel, kernel.read(kernel.render(kernel.bind(view), W, H), 1, W, H)[0])
    error = np.abs(image - reference[..., :6])
    same = error[..., 1] < 0.5
    report["cpu"]["agreement"][label] = dict(pixels_with_another_surface=int((~same).sum()), max_depth_error_m=float(error[..., 0][same].max()),
                                             max_color_error=float(error[..., 2:5][same].max()),
                                             pixels_with_another_visit_count=int((error[..., 5] > 0.5).sum()))
    print(label, report["cpu"]["agreement"][label], flush=True)

# --- 2. the rasterizer ---------------------------------------------------------------------------
manifest = open(os.path.join(ROOT, "scenes/harbor.frame.toml")).read()
number = lambda name: [float(x) for x in re.search(rf"^{name} = \[?([-0-9., e]+)\]?", manifest, re.M)[1].split(",")]
target, orbit, fov = np.array(number("target")), number("orbit"), number("fovY")[0]
glb = re.search(r'^mesh = "(.*harbor\.glb)"', manifest, re.M)[1]
started = time.time()
harbor = triangles.load(glb)
report["harbor"] = dict(triangles=len(harbor.triangles) - triangles.LEAF, nodes=len(harbor.nodes), texels=len(harbor.texels),
                        prepare_seconds=round(time.time() - started, 2))
started = time.time()
kernel = kernel_for(harbor, True)
report["harbor"]["kernel_build_seconds"] = round(time.time() - started, 1)
print(f"harbor: {report['harbor']}", flush=True)

def orbit_pose(azimuth, elevation, distance, target=target):
    """The pose of the display path's orbit camera (RumocaRender.orbitEye, looking at the target), for the sensor kernel."""
    eye = target + distance * np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    f = (target - eye) / np.linalg.norm(target - eye)
    s = np.cross(f, [0, 0, 1.0]); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.column_stack([f, -s, u])                # body x looks, y is left, z is up
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    q = np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])
    return np.concatenate([eye, q]), f

RW, RH = 1280, 720
raw = os.path.join(ROOT, "out/rays/harbor_position.f32")
run = subprocess.run([os.path.join(ROOT, "target/release/rumoca-render"), "--frame", os.path.join(ROOT, "scenes/harbor.frame.toml"),
                      "--kernels", os.path.join(ROOT, "out/kernels"), "--size", f"{RW}x{RH}", "--set", "jitterScale=0", "--show", "gPosition",
                      "--raw", raw], capture_output=True, text=True)
if run.returncode != 0:
    sys.exit(run.stderr[-2000:])
position = np.fromfile(raw, dtype=np.float32).reshape(RH, RW, 4).astype(np.float64)
pose, forward = orbit_pose(*orbit)
inputs = kernel.bind(dict(pose=pose, fovY=fov, range=5000.0, **SUN))
image = channels(kernel, kernel.read(kernel.render(inputs, RW, RH), 1, RW, RH)[0])
covered = position[..., 3] > 0.5
raster_depth = (position[..., :3] - pose[:3]) @ forward
ray_depth = image[..., 0]
both = covered & (ray_depth > 0)
relative = np.abs(ray_depth - raster_depth)[both] / raster_depth[both]
report["raster"] = dict(size=[RW, RH], covered_by_raster=int(covered.sum()), returned_by_rays=int((ray_depth > 0).sum()),
                        only_raster=int((covered & ~(ray_depth > 0)).sum()), only_rays=int((~covered & (ray_depth > 0)).sum()),
                        within_1e_3=float((relative < 1e-3).mean()), within_1e_2=float((relative < 1e-2).mean()),
                        median_relative_error=float(np.median(relative)), mean_nodes_visited=float(image[..., 5].mean()),
                        most_nodes_visited=float(image[..., 5].max()))
print("rasterizer against rays:", report["raster"], flush=True)
png(os.path.join(ROOT, "out/rays_harbor.png"), shown(image[..., 2:5]))
difference = np.zeros((RH, RW, 3))
difference[both] = np.clip(relative / 1e-2, 0, 1)[:, None] * np.array([1.0, 0.2, 0.1])
difference[covered ^ (ray_depth > 0)] = [0.2, 0.4, 1.0]
png(os.path.join(ROOT, "out/rays_harbor_difference.png"), difference)

# --- 3. batches of cameras ----------------------------------------------------------------------
timing = []
for cameras, w, h in ((1, 1280, 720), (256, 64, 64), (1024, 64, 64), (256, 160, 120), (16, 640, 480)):
    table = np.stack([kernel.bind(dict(pose=orbit_pose(orbit[0] + 2 * np.pi * i / cameras, orbit[1], orbit[2])[0], fovY=fov, range=5000.0, **SUN))
                      for i in range(cameras)])
    buffer = kernel.render(table, w, h)
    device.wait()
    started = time.perf_counter()
    repeats = 5
    for _ in range(repeats):
        kernel.render(table, w, h, image=buffer)
    device.wait()
    seconds = (time.perf_counter() - started) / repeats
    timing.append(dict(cameras=cameras, width=w, height=h, ms=round(seconds * 1e3, 2), images_per_s=round(cameras / seconds),
                       mpix_per_s=round(cameras * w * h / seconds / 1e6, 1)))
    print(f"{cameras:5d} cameras x {w}x{h}: {seconds * 1e3:9.2f} ms  {timing[-1]['images_per_s']:8d} images/s  {timing[-1]['mpix_per_s']:7.1f} Mpix/s", flush=True)
    device.free(buffer)
report["batch"] = timing
json.dump(report, open(os.path.join(ROOT, "out/cuda_mesh.json"), "w"), indent=1)
