#!/usr/bin/env python3
"""A camera's pose on a triangle scene, recovered by gradient descent on the image error.

The scene is the harbor (663,654 triangles, textured, sunlit with shadows). An image is recorded
at a pose on the survey path; the descent starts from a displaced pose. Values come from CUDA
images of the whole scene; the gradient is rumoca's adjoint of the same Modelica function on each
pixel's own triangles (`diff/mesh.py`).

1. The gradient against central differences, on the small scene and on the harbor.
2. The error along each axis through the true pose: how far it is from smooth.
3. The descent.
"""
import csv, json, os, sys, time
import numpy as np
from scipy.optimize import minimize
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cuda"))
sys.path.insert(0, os.path.join(ROOT, "diff"))
from device import Device
import triangles, mesh

HARBOR = os.path.join(os.path.dirname(ROOT), "rumoca/modelica/packs/RumPakStd/Worlds/Ocean/Resources/Visualization/harbor.glb")
SUN, RADIANCE = [0.36, -0.48, 0.80], [3.2, 3.0, 2.7]
STEPS, COLOR = int(os.environ.get("STEPS", "15")), float(os.environ.get("COLOR", "0"))
# Depth is compared as disparity, the pixels a stereo pair of this baseline would measure: a metre of depth error
# at 200 m then counts for as little as it tells. The error of a pixel is bounded, so a pixel that sees another
# surface than the recorded one adds at most the bound squared. The descent runs once per bound, each tighter.
BASELINE, FARTHEST = float(os.environ.get("BASELINE", "0.12")), float(os.environ.get("FARTHEST", "60"))
BOUNDS = [float(v) for v in os.environ.get("OUTLIER", "0.05,0.01,0.002").split(",")]
OUTLIER = BOUNDS[0]
EDGES = os.environ.get("EDGES", "0") == "1"       # 1: sample silhouette pixels too
TAG = os.environ.get("TAG", "")
device = Device()
result = dict(color_weight=COLOR, depth_error="disparity, pixels", baseline_m=BASELINE, farthest_depth_m=FARTHEST, outlier_bounds_px=BOUNDS,
              silhouette_pixels_sampled=EDGES)

def save():
    json.dump(result, open(os.path.join(ROOT, f"out/mesh_pose{TAG}.json"), "w"), indent=1)

def check(camera, data, at, h):
    """rumoca's gradient at `at` against central differences of the CUDA image error."""
    started = time.time()
    value, gradient = camera.gradient(at, data, tag=TAG)
    seconds = time.time() - started
    central, changed = [], 0
    for i in range(6):
        e = np.zeros(6); e[i] = h
        up, seen_up = camera.loss(at + e, data)
        down, seen_down = camera.loss(at - e, data)
        central.append((up - down) / (2 * h))
        changed += int((seen_up[:, 5] != seen_down[:, 5]).sum())
    central = np.array(central)
    return dict(pixels=len(data), loss=value, gradient_seconds=round(seconds, 1), step=h, rumoca=gradient.tolist(), central_differences=central.tolist(),
                pixels_changing_triangle_within_the_step=changed,
                largest_difference_relative_to_largest_component=float(np.abs(gradient - central).max() / np.abs(central).max()))

def sample(truth, rows_step, cols_step, edges, returns_only=False):
    """Recorded pixels on a staggered grid: row, col, depth, rgb. Without `edges`, only pixels whose 3 x 3
    neighbourhood is one surface, so the camera must move by about a pixel before one of them sees another surface."""
    H, W = truth.shape[:2]
    rows, cols = np.meshgrid(np.arange(1, H - 1, rows_step), np.arange(1, W - 1, cols_step), indexing="ij")
    cols = (cols + rows % cols_step) % (W - 2) + 1
    rows, cols = rows.ravel(), cols.ravel()
    if not edges:
        depth = truth[..., 0]
        near = np.stack([depth[rows + i, cols + j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
        one = ((near.max(0) - near.min(0)) < 0.03 * np.maximum(near.min(0), 1e-9)) | (near.max(0) == 0)
        one &= ((near > 0).all(0) | (near == 0).all(0))
        rows, cols = rows[one], cols[one]
    if returns_only:              # with no color term a pixel of sky says nothing; past the sensor's range there is no reading
        has = (truth[rows, cols, 0] > 0) & (truth[rows, cols, 0] < FARTHEST)
        rows, cols = rows[has], cols[has]
    return np.column_stack([rows + 1, cols + 1, truth[rows, cols, 0], truth[rows, cols, 2:5]])

# --- 1. the gradient -------------------------------------------------------------------------
small = mesh.Camera(device, triangles.small(), [-3.2, -1.6, 1.6, 0.9484, 0.0733, 0.1716, 0.2562], 32, 24, 1.0, SUN, RADIANCE, 100.0, COLOR, OUTLIER, baseline=BASELINE)
result["gradient_small_scene"] = check(small, sample(small.image(), 3, 3, True), np.array([0.02, -0.01, 0.015, 0.01, -0.005, 0.008]), 1e-6)
print("small scene:", json.dumps(result["gradient_small_scene"]), flush=True)

scene = triangles.load(HARBOR)
rows = list(csv.reader(open(os.path.join(ROOT, "out/slam/survey.csv"), newline="")))
column = {name: i for i, name in enumerate(rows[0])}
pose = np.array([float(rows[41][column[f"pose[{i}]"]]) for i in range(1, 8)])
W, H = 160, 120
harbor = mesh.Camera(device, scene, pose, W, H, 0.733, SUN, RADIANCE, 2000.0, COLOR, OUTLIER, baseline=BASELINE)
truth = harbor.image()
data = sample(truth, 4, 8, EDGES, COLOR == 0) if COLOR == 0 else sample(truth, 5, 10, EDGES)
result["harbor"] = dict(triangles=len(scene.triangles) - triangles.LEAF, image=[W, H], pixels=len(data), with_return=int((data[:, 2] > 0).sum()),
                        median_depth_m=float(np.median(data[data[:, 2] > 0, 2])), pose=pose.tolist())
print("harbor:", json.dumps(result["harbor"]), flush=True)
start = np.array([float(v) for v in os.environ.get("START", "0.10,-0.08,0.06,0.004,-0.003,0.005").split(",")])
# The step is small because the texture is bilinear: its derivative changes at every texel boundary, and a
# step of 1e-6 rad at 24 m already carries one of these pixels across one.
result["gradient_harbor"] = check(harbor, data, start, 1e-7)
print("harbor gradient:", json.dumps(result["gradient_harbor"]), flush=True)
save()

# --- 2. the error along each axis ------------------------------------------------------------
slices = {}
for axis, reach in enumerate([0.2, 0.2, 0.2, 0.01, 0.01, 0.01]):
    values = []
    for s in np.linspace(-1, 1, 41):
        d = np.zeros(6); d[axis] = s * reach
        values.append(harbor.loss(d, data)[0])
    slices[f"axis_{axis + 1}"] = dict(reach=reach, loss=values)
result["loss_along_axes"] = slices
save()

# --- 3. the descent --------------------------------------------------------------------------
def error(delta):
    """Distance and angle between the displaced pose and the true one."""
    now = mesh.moved(pose, delta)
    return float(np.linalg.norm(now[:3] - pose[:3])), float(np.degrees(2 * np.arccos(min(1.0, abs(now[3:] @ pose[3:]) / np.linalg.norm(pose[3:])))))

# The search runs in units where a rotation counts by how far it moves a surface at the scene's median depth,
# so a step of one unit means about a metre of image motion whichever component it is in.
SCALE = np.array([1, 1, 1] + [1 / result["harbor"]["median_depth_m"]] * 3)
trace, best = [], dict(loss=np.inf)
def value_and_gradient(y):
    x = SCALE * y
    value, gradient = harbor.gradient(x, data, tag=TAG)
    if value < best["loss"]:
        best.update(loss=value, x=x.copy())
    return value, SCALE * gradient

def record(y):
    x = SCALE * y
    value = harbor.loss(x, data)[0]
    position, rotation = error(x)
    trace.append(dict(iteration=len(trace) + 1, gradients=harbor.calls, bound_px=harbor.outlier, loss=value, position_error_m=position, rotation_error_deg=rotation, displacement=x.tolist()))
    print(f"iteration {len(trace):3d} ({harbor.calls:3d} gradients): loss {value:.3e}   position error {position:.2e} m   rotation error {rotation:.2e} deg", flush=True)
    result["descent"] = dict(start_position_error_m=error(start)[0], start_rotation_error_deg=error(start)[1], start_loss=harbor.loss(start, data)[0], trace=trace,
                             seconds_per_gradient=round(harbor.seconds / max(harbor.calls, 1), 2))
    save()

print(f"start: position error {error(start)[0]:.3f} m, rotation error {error(start)[1]:.3f} deg, loss {harbor.loss(start, data)[0]:.3e}", flush=True)
harbor.calls, harbor.seconds = 0, 0.0
at, stages = start.copy(), []
for bound in BOUNDS:
    harbor.outlier = bound
    best.update(loss=np.inf)
    found = minimize(value_and_gradient, at / SCALE, jac=True, method="L-BFGS-B", callback=record, options=dict(maxiter=STEPS, maxfun=3 * STEPS, ftol=1e-15, gtol=1e-12, maxls=12))
    at = best["x"].copy()
    stages.append(dict(bound_px=bound, stopped=str(found.message), gradients_so_far=harbor.calls, loss=best["loss"],
                       position_error_m=error(at)[0], rotation_error_deg=error(at)[1]))
    print(f"bound {bound} px: {found.message}; loss {best['loss']:.3e}, position error {error(at)[0]:.2e} m, rotation error {error(at)[1]:.2e} deg", flush=True)
    result["descent"]["stages"] = stages
    save()
position, rotation = error(best["x"])
result["descent"].update(gradients=harbor.calls, best_position_error_m=position, best_rotation_error_deg=rotation)
save()
print(f"stopped: {found.message}; best loss {best['loss']:.3e}, position error {position:.2e} m, rotation error {rotation:.2e} deg")
