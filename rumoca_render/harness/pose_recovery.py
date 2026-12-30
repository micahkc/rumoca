#!/usr/bin/env python3
"""Recover a camera pose, and a box's pose, from one depth image by gradient descent.

The image comes from the SensorPixel kernel on CUDA. The gradient of the image error comes
from rumoca's reverse mode through the same Modelica (diff/sensor.py). This script picks
pixels, hands value and gradient to L-BFGS, and measures: it also compares the gradient with central differences,
over all pixels and over pixels that keep seeing the same surface.
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import minimize
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cuda"))
sys.path.insert(0, os.path.join(ROOT, "diff"))
from device import Device
from pixels import PixelKernel
from sensor import Problem, reference_scene, SOURCE

W, H, ROW_STEP, COL_STEP = 64, 48, 2, 4
TAG = os.environ.get("TAG", "")
device = Device()
kernel = PixelKernel(device, SOURCE, "RumocaRender.SensorPixel", single=False)
ORDER = [kernel.outputs["depth"], kernel.outputs["id"]] + [kernel.outputs["rgb"] + i for i in range(3)]

def product(a, b):
    return np.array([a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3], a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
                     a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1], a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]])

def moved(pose, delta):
    """RumocaRender.movedPose, restated to hand the kernel a pose; checked below against the Modelica."""
    angle = np.sqrt(delta[3:] @ delta[3:] + 1e-24)
    q = product(np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) / angle * delta[3:]]), pose[3:])
    return np.concatenate([pose[:3] + delta[:3], q / np.linalg.norm(q)])

def image(scene, camera=np.zeros(6), box=np.zeros(6)):
    """Depth, id, rgb per pixel at a displaced camera and first box."""
    boxes = scene["boxes"].copy()
    boxes[0, :7] = moved(boxes[0, :7], box)
    values = dict(scene, pose=moved(scene["pose"], camera), boxes=boxes)
    buffer = kernel.render(kernel.bind(values), W, H)
    out = kernel.read(buffer, 1, W, H)[0][..., ORDER].astype(np.float64)
    device.free(buffer)
    return out

def pixels(target):
    rows, cols = np.meshgrid(np.arange(0, H, ROW_STEP), np.arange(0, W, COL_STEP), indexing="ij")
    rows, cols = rows.ravel(), (cols + rows % COL_STEP).ravel() % W     # staggered, so every column is sampled
    return np.column_stack([rows + 1, cols + 1, target[rows, cols, 0], target[rows, cols, 2:]])

OUTLIER, COLOR = 0.3, float(os.environ.get("COLOR", "4"))
def loss(scene, data, camera, box, keep=None, weight=COLOR):
    """The loss of RumocaRender.sensorLoss from kernel images; only for reporting and for central differences."""
    seen = image(scene, camera, box)[data[:, 0].astype(int) - 1, data[:, 1].astype(int) - 1]
    both = (seen[:, 1] > 0.5) & (data[:, 2] > 0)
    if keep is not None:
        both &= keep
    e2 = (seen[:, 0] - data[:, 2]) ** 2
    error = e2 / (1 + e2 / OUTLIER ** 2) + weight * ((seen[:, 2:] - data[:, 3:]) ** 2).sum(1)
    return float(error[both].sum() / len(data)), seen[:, 1]

def pose_error(scene_pose, truth, delta):
    got = moved(scene_pose, delta)
    angle = 2 * np.arccos(min(1.0, abs(got[3:] @ truth[3:]) / np.linalg.norm(truth[3:])))    # the stated pose need not be exactly unit
    return float(np.linalg.norm(got[:3] - truth[:3])), float(np.degrees(angle))

def descend(problem, which, scene, start_error, truth_pose, base_pose, label, limit):
    """L-BFGS on one displacement: the value from kernel images, the gradient from rumoca's reverse mode."""
    trace = []
    def value_and_gradient(x):
        camera, box = (x, np.zeros(6)) if which == 0 else (np.zeros(6), x)
        value, _ = loss(scene, data, camera, box)
        return value, problem.gradient(camera, box, tag=label)[which]
    def record(x):
        camera, box = (x, np.zeros(6)) if which == 0 else (np.zeros(6), x)
        value, _ = loss(scene, data, camera, box)
        metres, degrees = pose_error(base_pose, truth_pose, x)
        trace.append(dict(iteration=len(trace) + 1, loss=value, gradients=problem.calls, position_error_m=metres, rotation_error_deg=degrees,
                          displacement=[float(v) for v in x]))
        print(f"{label} iteration {len(trace):3d} ({problem.calls:3d} gradients): loss {value:.3e}   position error {metres:.2e} m   "
              f"rotation error {degrees:.2e} deg", flush=True)
    print(f"{label} start: position error {start_error[0]:.4f} m, rotation error {start_error[1]:.3f} deg", flush=True)
    found = minimize(value_and_gradient, np.zeros(6), jac=True, method="L-BFGS-B", callback=record,
                     options=dict(maxiter=limit, maxfun=2 * limit, ftol=1e-15, gtol=1e-12))
    return dict(start_position_error_m=start_error[0], start_rotation_error_deg=start_error[1], trace=trace,
                gradients=problem.calls, seconds_per_gradient=round(problem.seconds / max(problem.calls, 1), 2), stopped=str(found.message))

truth = dict(reference_scene(), range=10.0)      # a depth camera's reach; farther ground returns nothing
target = image(truth)
data = pixels(target)
result = dict(image=[W, H], pixels=len(data), with_return=int((data[:, 2] > 0).sum()), color_weight=COLOR, outlier_m=OUTLIER)
print(f"{W}x{H} image, {len(data)} recorded pixels, {result['with_return']} with a return", flush=True)

# --- 1. the gradient against central differences ---------------------------------------------
offset = np.array([0.06, -0.05, 0.04, 0.02, -0.015, 0.025])
problem = Problem(truth, W, H, data, outlier=OUTLIER, color_weight=COLOR)
started = time.time()
g_camera, g_box = problem.gradient(offset, offset)
result["gradient_seconds"] = round(time.time() - started, 2)
print(f"one gradient: {result['gradient_seconds']} s", flush=True)
h, wide = 1e-5, 2e-2
rows = []
for which, g in (("camera", g_camera), ("box", g_box)):
    for i in range(6):
        e = np.zeros(6); e[i] = h
        args = lambda d: (offset + d, offset) if which == "camera" else (offset, offset + d)
        up, id_up = loss(truth, data, *args(e))
        down, id_down = loss(truth, data, *args(-e))
        steady = id_up == id_down
        # A step wide enough that some pixels change the surface they see: the slope a pose search actually meets.
        e_wide = np.zeros(6); e_wide[i] = wide
        up_w, id_up_w = loss(truth, data, *args(e_wide))
        down_w, id_down_w = loss(truth, data, *args(-e_wide))
        rows.append(dict(of=which, component=i + 1, rumoca=float(g[i]), central=(up - down) / (2 * h),
                         pixels_changing_surface=int((~steady).sum()), secant_wide=(up_w - down_w) / (2 * wide),
                         pixels_changing_surface_wide=int((id_up_w != id_down_w).sum())))
        r = rows[-1]
        print(f"d loss / d {which}[{i + 1}]: rumoca {r['rumoca']:+.8e}   central {r['central']:+.8e} ({r['pixels_changing_surface']} pixels change surface)"
              f"   secant over +-{wide} {r['secant_wide']:+.4e} ({r['pixels_changing_surface_wide']} change)", flush=True)
result["gradient_check"] = rows

# --- 2. localization: the camera is not where it was assumed to be -----------------------------
limit = int(os.environ.get("STEPS", "60"))
wrong = dict(truth, pose=moved(truth["pose"], np.array([0.12, -0.10, 0.08, 0.04, -0.03, 0.05])))
result["camera"] = descend(Problem(wrong, W, H, data, outlier=OUTLIER, color_weight=COLOR), 0, wrong, pose_error(wrong["pose"], truth["pose"], np.zeros(6)),
                           truth["pose"], wrong["pose"], "Camera", limit)
json.dump(result, open(os.path.join(ROOT, f"out/pose_recovery{TAG}.json"), "w"), indent=1)

# --- 3. mapping: the first box is not where the map says ------------------------------------
shift = np.array([0.12, -0.10, 0.06, 0.05, -0.04, 0.12])
wrong = dict(truth, boxes=truth["boxes"].copy())
wrong["boxes"][0, :7] = moved(truth["boxes"][0, :7], shift)
result["box"] = descend(Problem(wrong, W, H, data, outlier=OUTLIER, color_weight=COLOR), 1, wrong,
                        pose_error(wrong["boxes"][0, :7], truth["boxes"][0, :7], np.zeros(6)),
                        truth["boxes"][0, :7], wrong["boxes"][0, :7], "Box", limit)
json.dump(result, open(os.path.join(ROOT, f"out/pose_recovery{TAG}.json"), "w"), indent=1)
