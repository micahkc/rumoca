#!/usr/bin/env python3
"""Lens distortion and rolling shutter in the triangle camera, checked against independent references.

1. Distortion: an image rendered through a distorted lens, resampled by OpenCV's `undistort` with the same
   coefficients, should be the pinhole image. OpenCV is the reference for what the coefficients mean.
2. Rolling shutter: row r of a rolling image should be row r of a global-shutter image rendered at the pose
   the camera had when that row was read.
3. Cost of both in a training batch.
"""
import csv, json, os, sys, time
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELICA = os.environ.get("RUMOCA_RENDER_MODELICA", os.path.join(ROOT, "modelica"))
sys.path.insert(0, os.path.join(ROOT, "cuda"))
from device import Device
from pixels import PixelKernel
import triangles

HARBOR = os.path.join(os.path.dirname(ROOT), "rumoca/modelica/packs/RumPakStd/Worlds/Ocean/Resources/Visualization/harbor.glb")
W, H, FOV = 640, 480, 0.733
SUN = dict(sunDirection=[0.36, -0.48, 0.80], sunRadiance=[3.2, 3.0, 2.7], farthest=1e9, well=1e9, exposure=0.25, range=2000.0, fovY=FOV)
device = Device()
scene = triangles.load(HARBOR)
def kernel(model, single=True):
    return PixelKernel(device, os.path.join(MODELICA, "RumocaRays.mo"), f"RumocaRays.{model}", roots=[os.path.join(MODELICA, n) for n in ("RumocaRender.mo", "RumocaSensors.mo")],
                       single=single, tables=scene.tables(), dimensions=dict(nodes="nNodes", triangles="nTriangles", attributes="nTriangles", materials="nMaterials", texels="nTexels"))
camera = kernel("MeshSensorPixel", single=False)
o = camera.outputs
rows = list(csv.reader(open(os.path.join(ROOT, "out/slam/survey.csv"), newline="")))
column = {name: i for i, name in enumerate(rows[0])}
poses = np.array([[float(r[column[f"pose[{i}]"]]) for i in range(1, 8)] for r in rows[1:]])

def image(k=camera, **values):
    buffer = k.render(k.bind(dict(SUN, **values)), W, H)
    out = k.read(buffer, 1, W, H)[0].astype(np.float64)
    device.free(buffer)
    return out

result = {}
# --- 1. distortion ---------------------------------------------------------------------------
focal = (H / 2) / np.tan(FOV / 2)
K = np.array([[focal, 0, W / 2 - 0.5], [0, focal, H / 2 - 0.5], [0, 0, 1]])
distortion = np.array([-0.28, 0.07, 0.0012, -0.0008, 0.0])
pinhole = image(pose=poses[40])
lens = image(pose=poses[40], distortion=distortion)
rgb = slice(o["rgb"], o["rgb"] + 3)
restored = cv2.undistort(lens[..., rgb].astype(np.float32), K, distortion)
# Compare where the lens image covers the pinhole image and both are away from silhouettes, where resampling blurs.
inside = cv2.undistort(np.ones((H, W), np.float32), K, distortion) > 0.999
depth = pinhole[..., o["depth"]].astype(np.float32)
smooth = (cv2.dilate(depth, np.ones((5, 5), np.uint8)) - cv2.erode(depth, np.ones((5, 5), np.uint8))) < 0.02 * np.maximum(depth, 1e-6)
shift = np.abs(lens[..., rgb] - pinhole[..., rgb]).mean()
keep = inside & smooth & (depth > 0)
error = np.abs(restored - pinhole[..., rgb])[keep]
depth_restored = cv2.undistort(lens[..., o["depth"]].astype(np.float32), K, distortion)
depth_error = (np.abs(depth_restored - depth) / np.maximum(depth, 1e-6))[keep]
# The edge of the image moves by this many pixels: the size of the effect being checked.
corner = cv2.undistortPoints(np.array([[[0.0, 0.0]]]), K, distortion, P=K)[0, 0]
result["distortion"] = dict(coefficients=distortion.tolist(), corner_moves_px=float(np.linalg.norm(corner)), pixels_compared=int(keep.sum()),
                            mean_color_difference_lens_against_pinhole=float(shift), mean_color_difference_after_opencv_undistort=float(error.mean()),
                            median_relative_depth_difference_after_opencv_undistort=float(np.median(depth_error)),
                            p99_relative_depth_difference=float(np.quantile(depth_error, 0.99)))
print("distortion:", json.dumps(result["distortion"]))
cv2.imwrite(os.path.join(ROOT, "out/sensor_lens.png"), np.clip(np.concatenate([pinhole[..., rgb], lens[..., rgb], restored], 1)[..., ::-1] * 0.6, 0, 1) ** (1 / 2.2) * 255)

# --- 2. rolling shutter ----------------------------------------------------------------------
first, last = poses[40], poses[44]              # 0.27 s of motion in one readout: far more than a real sensor, to make it visible
rolling = image(pose=first, poseEnd=last, readout=1.0)
worst, moved = 0.0, 0.0
for r in (0, 119, 240, 360, 479):
    f = (r + 0.5) / H
    q = (1 - f) * first[3:] + f * (last[3:] if first[3:] @ last[3:] >= 0 else -last[3:])
    at = np.concatenate([(1 - f) * first[:3] + f * last[:3], q / np.linalg.norm(q)])
    still = image(pose=at)
    worst = max(worst, float(np.abs(still[r] - rolling[r])[:, [o["depth"], *range(o["rgb"], o["rgb"] + 3)]].max()))
    moved = max(moved, float(np.abs(image(pose=first)[r] - rolling[r])[:, o["depth"]].max()))
result["rolling_shutter"] = dict(rows_checked=5, largest_difference_from_a_still_image_at_the_row_pose=worst, largest_depth_difference_from_the_first_pose_m=moved)
print("rolling shutter:", json.dumps(result["rolling_shutter"]))
cv2.imwrite(os.path.join(ROOT, "out/sensor_rolling.png"), np.clip(np.concatenate([image(pose=first)[..., rgb], rolling[..., rgb]], 1)[..., ::-1] * 0.6, 0, 1) ** (1 / 2.2) * 255)

# --- 3. cost ---------------------------------------------------------------------------------
fast = kernel("MeshSensorPixel")
table = np.stack([fast.bind(dict(SUN, pose=poses[i % len(poses)])) for i in range(1024)])
both = np.stack([fast.bind(dict(SUN, pose=poses[i % len(poses)], distortion=distortion, poseEnd=poses[(i + 1) % len(poses)], readout=0.5)) for i in range(1024)])
times = {}
for name, inputs in (("pinhole_global", table), ("lens_rolling", both)):
    buffer = fast.render(inputs, 64, 64); device.wait()
    started = time.perf_counter()
    for _ in range(5):
        fast.render(inputs, 64, 64, image=buffer)
    device.wait()
    times[name] = round((time.perf_counter() - started) / 5 * 1e3, 2)
    device.free(buffer)
result["ms_for_1024_cameras_64x64"] = times
print("cost:", json.dumps(times))
json.dump(result, open(os.path.join(ROOT, "out/sensor_models.json"), "w"), indent=1)
