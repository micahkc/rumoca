#!/usr/bin/env python3
"""Moving bodies as triangle meshes in the ray kernel.

A world is a static scene plus bodies; each body's triangles stay in its own frame under its own hierarchy,
and a row per body gives its pose. The Unitree G1's thirty link meshes are the bodies, posed from rows of
the model's own pose trace (`out/traces/G1March.csv`, the Render system's `linkPose`).

1. CUDA against `rumoca sim` on the CPU: a small world with two link meshes.
2. The kernel's placement against the host's: the same triangles moved to their poses in numpy and rendered
   as one static scene must give the same image.
3. Throughput: one robot pose per world.
"""
import csv, json, os, re, subprocess, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cuda"))
sys.path.insert(0, os.path.join(ROOT, "diff"))
from device import Device
from pixels import PixelKernel
from sensor import literal, RUMOCA, MSL
import triangles

MODELICA = [os.path.join(ROOT, "modelica", name) for name in ("RumocaRays.mo", "RumocaRender.mo", "RumocaSensors.mo")]
DIMENSIONS = dict(nodes="nNodes", triangles="nTriangles", attributes="nTriangles", materials="nMaterials", texels="nTexels")
G1 = os.path.join(os.path.dirname(ROOT), "rumoca/modelica/packs/RumPakStd/Entities/UnitreeG1/Resources/Visualization/UnitreeG1.glb")
SUN = dict(sunDirection=[0.36, -0.48, 0.80], sunRadiance=[3.2, 3.0, 2.7], farthest=1e9, well=1e9, exposure=0.25)
device = Device()
report = {}

def look(eye, target):
    """A camera pose (x looks, y left, z up) at `eye` facing `target`."""
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1.0], forward); left /= np.linalg.norm(left)
    m = np.column_stack([forward, left, np.cross(forward, left)])
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    return np.array([*eye, w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])

def kernel(world, single, bodies):
    return PixelKernel(device, MODELICA[0], "RumocaRays.MeshSensorPixel", roots=MODELICA[1:], single=single, tables=world.tables(),
                       dimensions=DIMENSIONS, parameters=dict(nBodies=bodies))

def image(k, width, height, **values):
    buffer = k.render(k.bind(dict(SUN, **values)), width, height)
    out = k.read(buffer, 1, width, height)[0].astype(np.float64)
    device.free(buffer)
    return out

def shown(k, picture):
    o = k.outputs
    return picture[..., [o["depth"], o["id"], o["rgb"], o["rgb"] + 1, o["rgb"] + 2, o["body"]]]

# The robot: link names in link-row order come from the scene manifest; poses from the model's trace.
manifest = open(os.path.join(ROOT, "scenes/g1_march.frame.toml")).read()
links = json.loads(re.search(r"^links = (\[.*\])$", manifest, re.M)[1])
parts = triangles.load_links(G1, links)
rows = list(csv.reader(open(os.path.join(ROOT, "out/traces/G1March.csv"), newline="")))
column = {name: i for i, name in enumerate(rows[0])}
def traced(row):
    return np.array([[float(rows[row][column[f"render.linkPose[1,{link},{axis}]"]]) for axis in range(1, 8)] for link in range(1, len(links) + 1)])
# The trace walks on another world's ground. Where the robot stands at the first row: under its pelvis, at its lowest vertex.
first = traced(1)
lowest = min(float((part.source[0].reshape(-1, 3) @ triangles.rotation(pose[3:]).T + pose[:3])[:, 2].min()) for part, pose in zip(parts, first) if part is not None)
STANDS = np.array([first[0, 0], first[0, 1], lowest])
def robot(row, shift):
    """Link poses of a trace row, with the robot's first footprint moved to `shift`."""
    poses = traced(row)
    poses[:, :3] += shift - STANDS
    return poses
static = triangles.small()
SHIFT = np.array([1.6, 1.2, 0.03])
report["robot"] = dict(links=len(links), triangles=int(sum(len(p.triangles) - triangles.LEAF for p in parts if p is not None)))

# --- 1. the CPU reference ----------------------------------------------------------------------
W, H = 32, 24
# The two hands, about 160 triangles each. The reference's memory grows with triangles times pixels:
# with the two thighs (520 triangles each) `rumoca sim` took 8.4 GB and ten minutes for this image.
few = [21, 28]
tiny = triangles.World(static, [parts[i] for i in few])
eye = np.array([-3.2, -1.6, 1.6, 0.9484, 0.0733, 0.1716, 0.2562])
ahead, left, up = triangles.rotation(eye[3:]).T
tiny_poses = robot(400, SHIFT)[few]
# Close to the camera, so each covers tens of pixels of the small image.
tiny_poses[:, :3] = [eye[:3] + 0.35 * ahead + 0.10 * left + 0.03 * up, eye[:3] + 0.45 * ahead - 0.12 * left - 0.06 * up]
view = dict(pose=eye, fovY=1.0, range=100.0, bodies=tiny.bodies(tiny_poses))
work = os.path.join(ROOT, "out/bodies")
os.makedirs(work, exist_ok=True)
t = tiny.tables()
open(os.path.join(work, "BodiesReference.mo"), "w").write(
    "model BodiesReference\n" + "".join(f"  parameter Real {name}[{r.shape[0]},{r.shape[1]}]={literal(r)};\n" for name, r in t.items())
    + f"  parameter Real bodies[{len(few)},12]={literal(view['bodies'])};\n  output Real image[{H},{W},11];\nprotected\n  Real at[{H},{W},2];\n  Real from[7];\n"
    f"equation\n  from=RumocaSensors.shutterPose({literal(view['pose'])},{literal(view['pose'])},0);\n  for r in 1:{H} loop\n    for c in 1:{W} loop\n"
    f"      at[r,c,:]=RumocaSensors.idealPixel(r,c,{W},{H},{view['fovY']},{{0,0,0,0,0}});\n"
    f"      image[r,c,:]=RumocaRays.sceneSensorPixel(at[r,c,1],at[r,c,2],{W},{H},from,{view['fovY']},nodes,triangles,attributes,materials,texels,bodies,"
    f"{literal(SUN['sunDirection'])},{literal(SUN['sunRadiance'])},{view['range']});\n    end for;\n  end for;\nend BodiesReference;\n")
started = time.time()
run = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", RUMOCA, "sim", os.path.join(work, "BodiesReference.mo"),
                      "--model", "BodiesReference", *[flag for source in MODELICA for flag in ("--source-root", source)], "--source-root", MSL,
                      "--t-end", "0.1", "--dt", "0.1", "-o", os.path.join(work, "reference.csv")], capture_output=True, text=True, cwd=work)
if run.returncode != 0:
    sys.exit(re.sub(r"\x1b\[[0-9;]*m", "", run.stdout + run.stderr)[-3000:])
table = list(csv.reader(open(os.path.join(work, "reference.csv"), newline="")))
reference = np.zeros((H, W, 11))
for key, v in zip(table[0], map(float, table[-1])):
    if (m := re.fullmatch(r"image\[(\d+),(\d+),(\d+)\]", key)):
        reference[int(m[1]) - 1, int(m[2]) - 1, int(m[3]) - 1] = v
reference = reference[..., [0, 1, 2, 3, 4, 10]]
print(f"CPU reference of {W}x{H}: {time.time() - started:.1f} s; pixels on a body: {int((reference[..., 5] > 0).sum())}", flush=True)
report["cpu"] = dict(size=[W, H], pixels_on_a_body=int((reference[..., 5] > 0).sum()), agreement={})
for label, single in (("CUDA binary64", False), ("CUDA binary32", True)):
    k = kernel(tiny, single, len(few))
    error = np.abs(shown(k, image(k, W, H, **view)) - reference)
    same = (error[..., 1] < 0.5) & (error[..., 5] < 0.5)
    report["cpu"]["agreement"][label] = dict(pixels_with_another_surface=int((~same).sum()), max_depth_error_m=float(error[..., 0][same].max()),
                                             max_color_error=float(error[..., 2:5][same].max()))
    print(label, report["cpu"]["agreement"][label], flush=True)

# --- 2. the kernel's placement against the host's ----------------------------------------------
world = triangles.World(static, parts)
poses = robot(400, SHIFT)
pelvis = poses[0, :3]
camera = look(pelvis + [-1.9, -1.3, 0.5], pelvis)
RW, RH = 640, 480
placed = kernel(world, False, len(parts))
moving = shown(placed, image(placed, RW, RH, pose=camera, fovY=0.9, range=100.0, bodies=world.bodies(poses)))
flat_scene = world.flattened(poses)
flat = PixelKernel(device, MODELICA[0], "RumocaRays.MeshSensorPixel", roots=MODELICA[1:], single=False, tables=flat_scene.tables(), dimensions=DIMENSIONS)
still = shown(flat, image(flat, RW, RH, pose=camera, fovY=0.9, range=100.0))
on_robot = moving[..., 5] > 0
difference = np.abs(moving[..., 0] - still[..., 0])
color = np.abs(moving[..., 2:5] - still[..., 2:5]).max(axis=-1)
report["placement"] = dict(size=[RW, RH], pixels_on_the_robot=int(on_robot.sum()), links_seen=int(len(np.unique(moving[..., 5][on_robot]))),
                           pixels_differing_in_depth_by_over_1e_6_m=int((difference > 1e-6).sum()), median_depth_difference_m=float(np.median(difference[on_robot])),
                           largest_depth_difference_among_the_rest_m=float(difference[difference <= 1e-6].max()),
                           pixels_differing_in_color_by_over_1e_6=int((color > 1e-6).sum()))
print("placement:", json.dumps(report["placement"]), flush=True)
import cv2
tone = lambda rgb: (np.clip(rgb * 0.6, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1]
depth = moving[..., 0]
grey = np.repeat((255 * (1 - np.clip(depth / 8, 0, 1)) * (depth > 0))[..., None], 3, axis=2).astype(np.uint8)
parts_picture = cv2.applyColorMap((moving[..., 5] * 8 % 256).astype(np.uint8), cv2.COLORMAP_TURBO) * (moving[..., 5:6] > 0)
cv2.imwrite(os.path.join(ROOT, "out/bodies_g1.png"), np.concatenate([tone(moving[..., 2:5]), grey, parts_picture.astype(np.uint8)], axis=1))

# --- 3. throughput -----------------------------------------------------------------------------
fast = kernel(world, True, len(parts))
count = 1024
def one(i):
    """World i: a row of the trace, seen from a camera that keeps the robot in view."""
    at = robot(1 + (i * 37) % (len(rows) - 1), SHIFT)
    return fast.bind(dict(SUN, pose=look(at[0, :3] + [-1.9 + 0.4 * np.sin(i), -1.3 + 0.3 * np.cos(1.7 * i), 0.5], at[0, :3]), fovY=0.9, range=100.0,
                          bodies=world.bodies(at)))
table = np.stack([one(i) for i in range(count)])
report["throughput"] = []
for cameras, width, height in ((1024, 64, 64), (1024, 84, 84), (256, 160, 120), (16, 640, 480)):
    buffer = fast.render(table[:cameras], width, height); device.wait()
    started = time.perf_counter()
    for _ in range(5):
        fast.render(table[:cameras], width, height, image=buffer)
    device.wait()
    ms = (time.perf_counter() - started) / 5 * 1e3
    device.free(buffer)
    report["throughput"].append(dict(worlds=cameras, width=width, height=height, ms=round(ms, 2), images_per_s=round(cameras / ms * 1e3)))
    print(f"{cameras:5d} worlds x {width}x{height}: {ms:8.2f} ms  {cameras / ms * 1e3:9.0f} images/s", flush=True)
json.dump(report, open(os.path.join(ROOT, "out/cuda_bodies.json"), "w"), indent=1)
