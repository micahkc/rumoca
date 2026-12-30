#!/usr/bin/env python3
"""A camera sequence with ground truth for testing localization and mapping, and one such test.

1. `RumocaScenes.Survey` (rumoca sim) gives the camera pose over time.
2. `RumocaRays.MeshSensorPixel` on CUDA renders every frame of the harbor: color and depth,
   ideal and as a stereo depth camera with image noise reports them.
3. The frames are written in the layout of the TUM RGB-D benchmark, so any RGB-D SLAM can read them.
4. A geometric check: depth of one frame, moved by the true poses, must land on the depth of a later frame.
5. A stand-in for the algorithm under test: frame-to-frame visual odometry from OpenCV (ORB features,
   depth for scale, PnP with RANSAC), scored against the true path. Nothing of rumoca is in it.
"""
import csv, json, os, re, subprocess, sys, time
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cuda"))
from device import Device
from pixels import PixelKernel, capped, RUMOCA, RUMOCA_SRC, MSL
import triangles

W, H, FOV, RATE, SECONDS = 640, 480, 0.733, 15, 8
FOCAL = (H / 2) / np.tan(FOV / 2)
K = np.array([[FOCAL, 0, W / 2 - 0.5], [0, FOCAL, H / 2 - 0.5], [0, 0, 1]])
DEPTH_SCALE = 1000.0            # depth PNG units per metre (the TUM files use 5000, which ends at 13 m)
SUN = dict(sunDirection=[0.36, -0.48, 0.80], sunRadiance=[3.2, 3.0, 2.7])
IDEAL = dict(disparityNoise=0.0, disparityStep=0.0, nearest=0.0, farthest=1e9, well=1e9, read=0.0)
SENSORS = {
    # One ray through each pixel's center, no noise: what a renderer gives when nobody models the sensor.
    "point": dict(IDEAL),
    # The pixel's area integrated on a 3 x 3 grid, no noise.
    "ideal": dict(IDEAL),
    # The same, as a 12 cm stereo pair with 0.1 pixel matching error and 1/16 pixel disparity steps reports depth,
    # and a sensor with a 10,000 electron well and 6 electrons of read noise reports color.
    "stereo": dict(disparityNoise=0.10, disparityStep=1 / 16, nearest=0.5, farthest=60.0, well=1e4, read=6.0),
    # The ideal sensor behind a wide lens. The coefficients are in camera.json, as a calibration would give them.
    "lens": dict(IDEAL, distortion=[-0.28, 0.07, 0.0012, -0.0008, 0.0]),
    # The ideal sensor reading its rows in turn over half the frame interval (33 ms), which nothing downstream is told.
    "rolling": dict(IDEAL, readout=0.5),
}
BASELINE = 0.12
OPTICAL_IN_BODY = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])      # columns: optical x (right), y (down), z (forward) in body axes

def rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

def quaternion(m):
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    if w > 1e-6:
        return np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(m))); j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(max(0.0, 1 + m[i, i] - m[j, j] - m[k, k])) * 2
    q = np.zeros(4); q[1 + i] = s / 4; q[1 + j] = (m[j, i] + m[i, j]) / s; q[1 + k] = (m[k, i] + m[i, k]) / s; q[0] = (m[k, j] - m[j, k]) / s
    return q

def camera_in_world(pose):
    """4x4 transform of the optical frame (x right, y down, z forward) from a body pose (x looks, y left, z up)."""
    t = np.eye(4)
    t[:3, :3] = rotation(pose[3:]) @ OPTICAL_IN_BODY
    t[:3, 3] = pose[:3]
    return t

# --- 1. the path -------------------------------------------------------------------------------
out = os.path.join(ROOT, "out/slam")
os.makedirs(out, exist_ok=True)
run = capped([RUMOCA, "sim", os.path.join(ROOT, "modelica/RumocaScenes.mo"), "--model", "RumocaScenes.Survey", "--source-root", f"{RUMOCA_SRC}/modelica",
              "--source-root", f"{RUMOCA_SRC}/modelica/packs", "--source-root", os.path.dirname(MSL), "--t-end", str(SECONDS), "--dt", str(1 / RATE),
              "-o", os.path.join(out, "survey.csv")])
if run.returncode != 0:
    sys.exit(re.sub(r"\x1b\[[0-9;]*m", "", run.stdout + run.stderr)[-3000:])
rows = list(csv.reader(open(os.path.join(out, "survey.csv"), newline="")))
column = {name: i for i, name in enumerate(rows[0])}
stamps = np.array([float(r[column["time"]]) for r in rows[1:]])
poses = np.array([[float(r[column[f"pose[{i}]"]]) for i in range(1, 8)] for r in rows[1:]])
truth = np.array([camera_in_world(p) for p in poses])
frames = len(poses)
step = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
print(f"{frames} frames at {RATE} Hz; path length {step.sum():.1f} m, {step.mean():.3f} m between frames", flush=True)

# --- 2. render ---------------------------------------------------------------------------------
device = Device()
manifest = open(os.path.join(ROOT, "scenes/harbor.frame.toml")).read()
scene = triangles.load(re.search(r'^mesh = "(.*harbor\.glb)"', manifest, re.M)[1])
kernels = {model: PixelKernel(device, os.path.join(ROOT, "modelica/RumocaRays.mo"), f"RumocaRays.{model}",
                              roots=[os.path.join(ROOT, "modelica/RumocaRender.mo"), os.path.join(ROOT, "modelica/RumocaSensors.mo")], tables=scene.tables(),
                              dimensions=dict(nodes="nNodes", triangles="nTriangles", attributes="nTriangles", materials="nMaterials", texels="nTexels"))
           for model in ("MeshSensorPixel", "MeshSensorArea")}
CAMERA = dict(point="MeshSensorPixel")          # every other sensor integrates each pixel's area

def render(sensor):
    """Every frame for one sensor: true depth, measured depth, sensed color. Rendered in batches that stay on the device."""
    kernel = kernels[CAMERA.get(sensor, "MeshSensorArea")]
    o = kernel.outputs
    table = np.stack([kernel.bind(dict(pose=poses[i], poseEnd=poses[min(i + 1, frames - 1)], fovY=FOV, range=2000.0, frame=i,
                                       focalBaseline=FOCAL * BASELINE, exposure=0.25, **SUN, **SENSORS[sensor])) for i in range(frames)])
    depth, measured, sensed = np.zeros((frames, H, W), np.float32), np.zeros((frames, H, W), np.float32), np.zeros((frames, H, W, 3), np.float32)
    started, batch = time.perf_counter(), 8
    for first in range(0, frames, batch):
        part = table[first:first + batch]
        buffer = kernel.render(part, W, H)
        image = kernel.read(buffer, len(part), W, H)
        device.free(buffer)
        depth[first:first + len(part)], measured[first:first + len(part)] = image[..., o["depth"]], image[..., o["measured"]]
        sensed[first:first + len(part)] = image[..., o["sensed"]:o["sensed"] + 3]
    return depth, measured, sensed, (time.perf_counter() - started) / frames

def write(name, measured, sensed):
    """The TUM RGB-D layout: rgb/ and depth/ PNGs named by time, their lists, and the true path as tx ty tz qx qy qz qw."""
    folder = os.path.join(out, name)
    for sub in ("rgb", "depth"):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    with open(os.path.join(folder, "rgb.txt"), "w") as rgb_list, open(os.path.join(folder, "depth.txt"), "w") as depth_list, \
         open(os.path.join(folder, "groundtruth.txt"), "w") as path:
        path.write("# timestamp tx ty tz qx qy qz qw: the optical frame (x right, y down, z forward) in the world (east, north, up)\n")
        for i in range(frames):
            stamp = f"{stamps[i]:.6f}"
            encoded = (np.clip(sensed[i], 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
            cv2.imwrite(os.path.join(folder, "rgb", stamp + ".png"), encoded[..., ::-1])
            units = measured[i] * DEPTH_SCALE + 0.5
            units[units >= 65535] = 0          # past what the file can hold: no reading, not a wrong one
            cv2.imwrite(os.path.join(folder, "depth", stamp + ".png"), units.astype(np.uint16))
            rgb_list.write(f"{stamp} rgb/{stamp}.png\n")
            depth_list.write(f"{stamp} depth/{stamp}.png\n")
            q = quaternion(truth[i, :3, :3])
            path.write(f"{stamp} {truth[i, 0, 3]:.6f} {truth[i, 1, 3]:.6f} {truth[i, 2, 3]:.6f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f} {q[0]:.8f}\n")
    json.dump(dict(width=W, height=H, fx=FOCAL, fy=FOCAL, cx=K[0, 2], cy=K[1, 2], depth_units_per_metre=DEPTH_SCALE, rate_hz=RATE,
                   baseline_m=BASELINE, distortion=SENSORS[name].get("distortion", [0.0] * 5), sensor=SENSORS[name],
                   note="pixel centers are at integer coordinates; depth is along the optical axis; distortion is k1 k2 p1 p2 k3; "
                        "the true pose is the camera's when the first row is read"),
              open(os.path.join(folder, "camera.json"), "w"), indent=1)
    return folder

# --- 4. do depth and poses agree? ------------------------------------------------------------
def consistency(depth, gap=4, stride=7):
    """Move sampled pixels of frame k to frame k+gap with the true poses; compare with the depth rendered there."""
    v, u = np.meshgrid(np.arange(0, H, stride), np.arange(0, W, stride), indexing="ij")
    rays = np.stack([(u - K[0, 2]) / FOCAL, (v - K[1, 2]) / FOCAL, np.ones_like(u, dtype=np.float64)], axis=-1).reshape(-1, 3)
    errors, landed = [], 0
    for k in range(0, frames - gap, gap):
        z = depth[k][v, u].reshape(-1).astype(np.float64)
        points = rays[z > 0] * z[z > 0, None]
        there = (np.linalg.inv(truth[k + gap]) @ truth[k] @ np.concatenate([points, np.ones((len(points), 1))], axis=1).T).T[:, :3]
        px = there[:, 0] / there[:, 2] * FOCAL + K[0, 2]
        py = there[:, 1] / there[:, 2] * FOCAL + K[1, 2]
        inside = (there[:, 2] > 0) & (px >= 0) & (px <= W - 1) & (py >= 0) & (py <= H - 1)
        seen = depth[k + gap][np.rint(py[inside]).astype(int), np.rint(px[inside]).astype(int)].astype(np.float64)
        ok = seen > 0
        errors.append(np.abs(seen[ok] - there[inside][ok, 2]) / there[inside][ok, 2])
        landed += int(ok.sum())
    errors = np.concatenate(errors)
    return dict(points=landed, median_relative_depth_error=float(np.median(errors)), within_1_percent=float((errors < 0.01).mean()),
                within_5_percent=float((errors < 0.05).mean()))

# --- 5. an algorithm under test ---------------------------------------------------------------
def odometry(folder, steady_depth=True):
    """Frame-to-frame RGB-D visual odometry with OpenCV, read back from the written files."""
    camera = json.load(open(os.path.join(folder, "camera.json")))
    k = np.array([[camera["fx"], 0, camera["cx"]], [0, camera["fy"], camera["cy"]], [0, 0, 1]])
    names = [line.split()[1] for line in open(os.path.join(folder, "rgb.txt"))]
    depths = [line.split()[1] for line in open(os.path.join(folder, "depth.txt"))]
    lens = np.array(camera.get("distortion", [0.0] * 5))
    cv2.setRNGSeed(1)                       # RANSAC draws: the same every run
    orb = cv2.ORB_create(nfeatures=2000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    estimate, lost, inliers_seen = [truth[0].copy()], 0, []
    previous = None
    for i, (name, depth_name) in enumerate(zip(names, depths)):
        gray = cv2.imread(os.path.join(folder, name), cv2.IMREAD_GRAYSCALE)
        z = cv2.imread(os.path.join(folder, depth_name), cv2.IMREAD_UNCHANGED).astype(np.float64) / camera["depth_units_per_metre"]
        points, descriptors = orb.detectAndCompute(gray, None)
        if previous is not None:
            before_points, before_descriptors, before_z, before_spread = previous
            motion = np.eye(4)                       # previous optical frame from the current one
            good = False
            if descriptors is not None and before_descriptors is not None:
                matches = matcher.match(before_descriptors, descriptors)
                a = np.array([before_points[m.queryIdx].pt for m in matches]).reshape(-1, 2)
                b = np.array([points[m.trainIdx].pt for m in matches]).reshape(-1, 2)
                rows_a, cols_a = np.rint(a[:, 1]).astype(int), np.rint(a[:, 0]).astype(int)
                if lens.any() and len(a):
                    # Depth is read where the feature was found; geometry uses where a pinhole camera would have found it.
                    a = cv2.undistortPoints(a.reshape(-1, 1, 2), k, lens, P=k).reshape(-1, 2)
                    b = cv2.undistortPoints(b.reshape(-1, 1, 2), k, lens, P=k).reshape(-1, 2)
                za = before_z[rows_a, cols_a] if len(a) else np.zeros(0)
                keep = za > 0
                if steady_depth:
                    # A feature on a silhouette has the depth of whichever side its pixel fell on. Keep those on one surface.
                    # "One surface" allows 2% of the depth plus what the sensor's stated disparity noise explains.
                    noise = za ** 2 * camera["sensor"]["disparityNoise"] / (camera["fx"] * camera["baseline_m"])
                    keep &= (before_spread[rows_a, cols_a] < 0.02 * za + 6 * noise)
                if keep.sum() >= 12:
                    space = np.column_stack([(a[keep, 0] - k[0, 2]) / k[0, 0] * za[keep], (a[keep, 1] - k[1, 2]) / k[1, 1] * za[keep], za[keep]])
                    found, rvec, tvec, inliers = cv2.solvePnPRansac(space, b[keep], k, None, reprojectionError=2.0, iterationsCount=300, confidence=0.999)
                    if found and inliers is not None and len(inliers) >= 12:
                        found, rvec, tvec = cv2.solvePnP(space[inliers[:, 0]], b[keep][inliers[:, 0]], k, None, rvec, tvec, useExtrinsicGuess=True)
                        current_from_previous = np.eye(4)
                        current_from_previous[:3, :3], current_from_previous[:3, 3] = cv2.Rodrigues(rvec)[0], tvec[:, 0]
                        motion, good = np.linalg.inv(current_from_previous), True
                        inliers_seen.append(len(inliers))
            lost += not good
            estimate.append(estimate[-1] @ motion)
        window = np.ones((5, 5), np.uint8)
        spread = cv2.dilate(z, window) - cv2.erode(np.where(z > 0, z, 1e9), window)
        previous = (points, descriptors, z, spread)
    estimate = np.array(estimate)
    position_error = np.linalg.norm(estimate[:, :3, 3] - truth[:, :3, 3], axis=1)
    relative_t, relative_r = [], []
    for i in range(1, frames):
        true_step = np.linalg.inv(truth[i - 1]) @ truth[i]
        got_step = np.linalg.inv(estimate[i - 1]) @ estimate[i]
        difference = np.linalg.inv(true_step) @ got_step
        relative_t.append(np.linalg.norm(difference[:3, 3]))
        relative_r.append(np.degrees(np.arccos(np.clip((np.trace(difference[:3, :3]) - 1) / 2, -1, 1))))
    final_rotation = np.linalg.inv(truth[-1][:3, :3]) @ estimate[-1][:3, :3]
    return dict(frames=frames, frames_without_a_pose=int(lost), median_inliers=float(np.median(inliers_seen)) if inliers_seen else 0.0,
                step_translation_error_m=dict(mean=float(np.mean(relative_t)), worst=float(np.max(relative_t))),
                step_rotation_error_deg=dict(mean=float(np.mean(relative_r)), worst=float(np.max(relative_r))),
                path_error_rms_m=float(np.sqrt((position_error ** 2).mean())), final_position_error_m=float(position_error[-1]),
                final_rotation_error_deg=float(np.degrees(np.arccos(np.clip((np.trace(final_rotation) - 1) / 2, -1, 1)))),
                drift_percent_of_path=float(100 * position_error[-1] / step.sum())), estimate

report = dict(frames=frames, rate_hz=RATE, size=[W, H], path_length_m=float(step.sum()), sensors={})
for name in SENSORS:
    depth, measured, sensed, seconds = render(name)
    folder = write(name, measured, sensed)
    entry = dict(render_ms_per_frame=round(seconds * 1e3, 2), folder=os.path.relpath(folder, ROOT),
                 pixels_with_depth=float((measured > 0).mean()))
    valid = (measured > 0) & (depth > 0)
    entry["depth_error_m"] = dict(median=float(np.median(np.abs(measured - depth)[valid])), p95=float(np.percentile(np.abs(measured - depth)[valid], 95)))
    if name == "ideal":
        report["true_depth_against_true_poses"] = consistency(depth)
        print("geometric check:", report["true_depth_against_true_poses"], flush=True)
    entry["odometry"], estimate = odometry(folder)
    entry["odometry_using_depth_at_silhouettes"], _ = odometry(folder, steady_depth=False)
    np.save(os.path.join(folder, "odometry_estimate.npy"), estimate)
    report["sensors"][name] = entry
    print(name, json.dumps(entry), flush=True)
json.dump(report, open(os.path.join(ROOT, "out/slam_sequence.json"), "w"), indent=1)
# A strip of frames to look at: color above, depth below, for the stereo sensor.
picks = [0, frames // 3, 2 * frames // 3, frames - 1]
folder = os.path.join(out, "stereo")
names = [line.split()[1] for line in open(os.path.join(folder, "rgb.txt"))]
depths = [line.split()[1] for line in open(os.path.join(folder, "depth.txt"))]
top = np.concatenate([cv2.imread(os.path.join(folder, names[i]))[::2, ::2] for i in picks], axis=1)
low = np.concatenate([cv2.applyColorMap((255 - np.clip(cv2.imread(os.path.join(folder, depths[i]), cv2.IMREAD_UNCHANGED)[::2, ::2] / DEPTH_SCALE / 60 * 255, 0, 255)).astype(np.uint8),
                                        cv2.COLORMAP_BONE) for i in picks], axis=1)
cv2.imwrite(os.path.join(ROOT, "out/slam_sequence.png"), np.concatenate([top, low], axis=0))
