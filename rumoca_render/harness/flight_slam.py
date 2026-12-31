#!/usr/bin/env python3
"""Run localization and mapping algorithms on a recorded flight and score them against the true path.

    harness/flight_slam.py out/flight/cub_apron/real [--modes mono,inertial,rgbd,odometry] [--orbslam DIR] [--runs N]

The algorithms are not part of this project; the recording is what is under test here as much as they are.
  mono       ORB-SLAM3, one camera. Its map has no scale: the path is scored after the best similarity fit.
  inertial   ORB-SLAM3, one camera and the inertial unit. Metric: scored after the best rigid fit.
  rgbd       ORB-SLAM3, color and the recording's depth. No depth camera reaches this far; it says what
             the images allow when depth is known. ORB-SLAM3 applies a lens's distortion only in its
             monocular modes (Settings.cc), so for a distorting lens this mode is given images and depth
             resampled to a pinhole camera.
  odometry   Frame-to-frame visual odometry from OpenCV alone (ORB features, depth, PnP with RANSAC).
ORB-SLAM3 is found in --orbslam (default out/tools/ORB_SLAM3), built without its viewer; modes that need
it are skipped when it is not there. Each mode's files are kept in RECORDING/slam/MODE/.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "world"))
import dataset

parser = argparse.ArgumentParser()
parser.add_argument("recording")
parser.add_argument("--modes", default="mono,inertial,rgbd,odometry")
parser.add_argument("--orbslam", default=os.path.join(ROOT, "out/tools/ORB_SLAM3"))
parser.add_argument("--runs", type=int, default=1, help="ORB-SLAM3 is not repeatable from run to run: how many runs of each mode")
parser.add_argument("--frames", type=int, default=0, help="use only the first N frames")
args = parser.parse_args()
folder = os.path.abspath(args.recording)
camera = json.load(open(os.path.join(folder, "camera.json")))
K = np.array([[camera["fx"], 0, camera["cx"]], [0, camera["fy"], camera["cy"]], [0, 0, 1]])

# --- the truth ---------------------------------------------------------------------------------
rows = np.array([[float(x) for x in line.split()] for line in open(os.path.join(folder, "groundtruth.txt")) if not line.startswith("#")])
if args.frames:
    rows = rows[:args.frames]
stamps = rows[:, 0]
optical = np.array([dataset.transform(np.concatenate([r[1:4], [r[7], r[4], r[5], r[6]]])) for r in rows])      # optical frame in the world, per image
state = np.loadtxt(os.path.join(folder, "mav0/state_groundtruth_estimate0/data.csv"), delimiter=",", skiprows=1)
body_times, body_positions = state[:, 0] / 1e9, state[:, 1:4]
path_length = float(np.linalg.norm(np.diff(optical[:, :3, 3], axis=0), axis=1).sum())

def fit(estimate, truth, with_scale):
    """The similarity (or rigid) transform that best maps `estimate[n,3]` onto `truth[n,3]`: scale, rotation, translation."""
    a, b = estimate - estimate.mean(axis=0), truth - truth.mean(axis=0)
    u, s, vt = np.linalg.svd(b.T @ a / len(a))
    d = np.diag([1, 1, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    r = u @ d @ vt
    scale = float(np.trace(np.diag(s) @ d) / (a ** 2).sum() * len(a)) if with_scale else 1.0
    return scale, r, truth.mean(axis=0) - scale * r @ estimate.mean(axis=0)

def score(times, positions, truth_times, truth_positions, with_scale, frames):
    """Path error after the best fit, for the poses an algorithm gave."""
    if len(times) < 10:
        return dict(poses=len(times), share_of_frames_with_a_pose=len(times) / frames)
    truth = np.column_stack([np.interp(times, truth_times, truth_positions[:, i]) for i in range(3)])
    scale, r, t = fit(positions, truth, with_scale)
    error = np.linalg.norm((scale * positions @ r.T + t) - truth, axis=1)
    covered = float(np.linalg.norm(np.diff(truth, axis=0), axis=1).sum())
    result = dict(poses=len(times), share_of_frames_with_a_pose=len(times) / frames, first_pose_s=float(times[0] - stamps[0]), path_covered_m=covered,
                  path_error_rms_m=float(np.sqrt((error ** 2).mean())), path_error_worst_m=float(error.max()),
                  error_percent_of_path=float(100 * np.sqrt((error ** 2).mean()) / max(covered, 1e-9)))
    if with_scale:
        result["scale_of_the_fit"] = scale
    else:
        result["scale_a_similarity_fit_would_apply"] = fit(positions, truth, True)[0]
    return result, scale * positions @ r.T + t

# --- ORB-SLAM3 -----------------------------------------------------------------------------------
def settings(path, inertial, pinhole=False):
    d = [0.0] * 5 if pinhole else camera["distortion"]
    unit = camera.get("inertial", {})
    text = ("%YAML:1.0\nFile.version: \"1.0\"\nCamera.type: \"PinHole\"\n"
            f"Camera1.fx: {camera['fx']:.6f}\nCamera1.fy: {camera['fy']:.6f}\nCamera1.cx: {camera['cx']:.6f}\nCamera1.cy: {camera['cy']:.6f}\n"
            f"Camera1.k1: {d[0]}\nCamera1.k2: {d[1]}\nCamera1.p1: {d[2]}\nCamera1.p2: {d[3]}\nCamera1.k3: {d[4]}\n"
            f"Camera.width: {camera['width']}\nCamera.height: {camera['height']}\nCamera.fps: {camera['rate_hz']:.0f}\nCamera.RGB: 1\n"
            # Depth counts as close up to Stereo.b * Stereo.ThDepth metres: the whole scene here.
            f"Stereo.ThDepth: 300.0\nStereo.b: 1.0\nRGBD.DepthMapFactor: {camera['depth_units_per_metre']}\n")
    if inertial:
        text += ("IMU.T_b_c1: !!opencv-matrix\n  rows: 4\n  cols: 4\n  dt: f\n  data: " + dataset.matrix_yaml(np.array(camera["body_from_optical"]), "    ") + "\n"
                 f"IMU.NoiseGyro: {unit['gyroNoise']:.3e}\nIMU.NoiseAcc: {unit['accelNoise']:.3e}\nIMU.GyroWalk: {unit['gyroWalk']:.3e}\nIMU.AccWalk: {unit['accelWalk']:.3e}\n"
                 f"IMU.Frequency: {unit['rate']:.1f}\n")
    text += ("ORBextractor.nFeatures: 1500\nORBextractor.scaleFactor: 1.2\nORBextractor.nLevels: 8\nORBextractor.iniThFAST: 20\nORBextractor.minThFAST: 7\n"
             "Viewer.KeyFrameSize: 0.05\nViewer.KeyFrameLineWidth: 1.0\nViewer.GraphLineWidth: 0.9\nViewer.PointSize: 2.0\nViewer.CameraSize: 0.08\n"
             "Viewer.CameraLineWidth: 3.0\nViewer.ViewpointX: 0.0\nViewer.ViewpointY: -0.7\nViewer.ViewpointZ: -1.8\nViewer.ViewpointF: 500.0\n")
    open(path, "w").write(text)

def pinhole_copy(color, depth):
    """The recording's images and depth as a pinhole camera of the same focal length would have taken them. Returns the folder."""
    copy = os.path.join(folder, "slam", "pinhole")
    if os.path.exists(os.path.join(copy, "done")) and int(open(os.path.join(copy, "done")).read()) >= len(color):
        return copy
    for name in (color[0], depth[0]):
        os.makedirs(os.path.dirname(os.path.join(copy, name)), exist_ok=True)
    map_x, map_y = cv2.initUndistortRectifyMap(K, np.array(camera["distortion"]), None, K, (camera["width"], camera["height"]), cv2.CV_32FC1)
    for c, d in zip(color, depth):
        cv2.imwrite(os.path.join(copy, c), cv2.remap(cv2.imread(os.path.join(folder, c)), map_x, map_y, cv2.INTER_LINEAR))
        # Depth is not averaged across a silhouette: the nearest reading is taken.
        cv2.imwrite(os.path.join(copy, d), cv2.remap(cv2.imread(os.path.join(folder, d), cv2.IMREAD_UNCHANGED), map_x, map_y, cv2.INTER_NEAREST))
    open(os.path.join(copy, "done"), "w").write(str(len(color)))
    return copy

def launch(mode, run):
    """Start one ORB-SLAM3 run; it plays the recording at its own rate. Returns the process and where its path will be."""
    work = os.path.join(folder, "slam", mode if run == 0 else f"{mode}_{run + 1}")
    os.makedirs(work, exist_ok=True)
    for stale in ("f_flight.txt", "kf_flight.txt", "CameraTrajectory.txt", "KeyFrameTrajectory.txt"):
        if os.path.exists(os.path.join(work, stale)):
            os.remove(os.path.join(work, stale))
    settings(os.path.join(work, "settings.yaml"), mode == "inertial", pinhole=mode == "rgbd")
    vocabulary = os.path.join(args.orbslam, "Vocabulary/ORBvoc.txt")
    names = [line.strip().split(",") for line in open(os.path.join(folder, "mav0/cam0/data.csv")) if not line.startswith("#")][:len(stamps)]
    if mode == "rgbd":
        depth = [line.split()[1] for line in open(os.path.join(folder, "depth.txt"))][:len(stamps)]
        color = [line.split()[1] for line in open(os.path.join(folder, "rgb.txt"))][:len(stamps)]
        source = folder
        if np.any(camera["distortion"]):
            source = pinhole_copy(color, depth)
        with open(os.path.join(work, "associations.txt"), "w") as f:
            for s, c, d in zip(stamps, color, depth):
                f.write(f"{s:.6f} {c} {s:.6f} {d}\n")
        command = [os.path.join(args.orbslam, "Examples/RGB-D/rgbd_tum"), vocabulary, "settings.yaml", source, "associations.txt"]
        result = "CameraTrajectory.txt"
    else:
        open(os.path.join(work, "times.txt"), "w").write("".join(f"{n[0]}\n" for n in names))
        program = "Examples/Monocular-Inertial/mono_inertial_euroc" if mode == "inertial" else "Examples/Monocular/mono_euroc"
        command = [os.path.join(args.orbslam, program), vocabulary, "settings.yaml", folder, "times.txt", "flight"]
        result = "f_flight.txt"
    environment = dict(os.environ, LD_LIBRARY_PATH=":".join([os.path.join(args.orbslam, "lib"), os.path.join(args.orbslam, "Thirdparty/DBoW2/lib"),
                                                               os.path.join(args.orbslam, "Thirdparty/g2o/lib"), os.path.join(os.path.dirname(args.orbslam), "prefix/lib"),
                                                               os.environ.get("LD_LIBRARY_PATH", "")]))
    log = open(os.path.join(work, "log.txt"), "w")
    process = subprocess.Popen(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0", *command], cwd=work, env=environment,
                               stdout=log, stderr=subprocess.STDOUT)
    return process, os.path.join(work, result), work

def collect(mode, result, work):
    """Score the path one ORB-SLAM3 run wrote."""
    if not os.path.exists(result):
        return dict(failed="no path was written; see " + os.path.relpath(os.path.join(work, "log.txt"), ROOT)), None
    rows = np.array([[float(x) for x in line.split()] for line in open(result) if line.strip()])
    if len(rows) == 0:
        return dict(poses=0, share_of_frames_with_a_pose=0.0), None
    times = rows[:, 0] / (1.0 if mode == "rgbd" else 1e9)
    log = open(os.path.join(work, "log.txt"), errors="replace").read()
    extra = dict(maps_started=log.count("New Map created") + log.count("Creation of new map"), times_tracking_was_lost=log.count("Fail to track local map!") + log.count("LOST"))
    if mode == "inertial":
        # The path is the body's.
        scored = score(times, rows[:, 1:4], body_times, body_positions, False, len(stamps))
    else:
        scored = score(times, rows[:, 1:4], stamps, optical[:, :3, 3], mode == "mono", len(stamps))
    if isinstance(scored, dict):
        return dict(scored, **extra), None
    if mode == "mono":
        extra["inertial_alignment"] = alignment(times, rows[:, 1:4], rows[:, 4:8], scored[0]["scale_of_the_fit"])
    return dict(scored[0], **extra), (times, scored[1])

# --- do the inertial samples agree with a path found from the images alone? -----------------
def alignment(times, positions, quaternions, fitted_scale, spacing=1.0):
    """Metric scale and gravity from the inertial file and a monocular path, by linear least squares.

    A monocular path has no scale and no known vertical. Between poses a second apart, the inertial
    samples (as written, with their noise and bias) give the change of position and velocity in the
    first pose's body axes, up to gravity. Position j = position i + velocity i * dt + gravity * dt^2 / 2
    + R_i * dp, and velocity likewise, with body position = scale * camera position + R_camera * (body's
    origin in the camera): linear in the scale, gravity and each pose's velocity. If the files'
    conventions (axes, camera mount, clock, units) are right, the scale found equals the scale that
    fits the path to the truth and gravity comes out as 9.81 m/s2.
    """
    unit = np.loadtxt(os.path.join(folder, "mav0/imu0/data.csv"), delimiter=",", skiprows=1)
    unit_times, dt = unit[:, 0] / 1e9, float(np.median(np.diff(unit[:, 0]))) / 1e9
    camera_in_body = np.array(camera["body_from_optical"])
    body_in_camera = np.linalg.inv(camera_in_body)
    picks = [0]
    for i in range(1, len(times)):
        if times[i] - times[picks[-1]] >= spacing - 1e-6:
            picks.append(i)
    picks = [i for i in picks if unit_times[0] <= times[i] <= unit_times[-1]]
    if len(picks) < 20:
        return dict(skipped="too few poses")
    turn = [dataset.rotation(np.array([q[3], q[0], q[1], q[2]])) for q in quaternions[picks]]          # camera axes in the path's world
    body = [r @ body_in_camera[:3, :3] for r in turn]
    n = len(picks)
    rows_a, rows_b = np.zeros((6 * (n - 1), 3 * n + 4)), np.zeros(6 * (n - 1))
    for k in range(n - 1):
        i, j = picks[k], picks[k + 1]
        a, b = np.searchsorted(unit_times, times[i] - 1e-9), np.searchsorted(unit_times, times[j] - 1e-9)
        span = times[j] - times[i]
        r, dv, dp = np.eye(3), np.zeros(3), np.zeros(3)
        for m in range(a, b):                               # samples a..b-1 cover [t_i, t_j)
            w, f = (unit[m, 1:4] + unit[m + 1, 1:4]) / 2, (unit[m, 4:7] + unit[m + 1, 4:7]) / 2
            angle = np.linalg.norm(w * dt)
            kx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) * dt
            half = np.eye(3) + kx / 2
            step = np.eye(3) + (np.sin(angle) / angle * kx + (1 - np.cos(angle)) / angle ** 2 * (kx @ kx) if angle > 1e-12 else kx)
            acc = r @ half @ f
            dp, dv, r = dp + dv * dt + acc * dt * dt / 2, dv + acc * dt, r @ step
        # scale * (c_j - c_i) - v_i * span - g * span^2 / 2 = R_i dp - (Rc_j - Rc_i) * (body origin in camera)
        e = 6 * k
        lever = (turn[k + 1] - turn[k]) @ body_in_camera[:3, 3]
        rows_a[e:e + 3, 3 * n] = positions[j] - positions[i]
        rows_a[e:e + 3, 3 * k:3 * k + 3] = -span * np.eye(3)
        rows_a[e:e + 3, 3 * n + 1:] = -span ** 2 / 2 * np.eye(3)
        rows_b[e:e + 3] = body[k] @ dp - lever
        # v_j - v_i - g * span = R_i dv
        rows_a[e + 3:e + 6, 3 * k + 3:3 * k + 6] = np.eye(3)
        rows_a[e + 3:e + 6, 3 * k:3 * k + 3] = -np.eye(3)
        rows_a[e + 3:e + 6, 3 * n + 1:] = -span * np.eye(3)
        rows_b[e + 3:e + 6] = body[k] @ dv
    solution = np.linalg.lstsq(rows_a, rows_b, rcond=None)[0]
    scale, gravity = float(solution[3 * n]), solution[3 * n + 1:]
    # The path's world against the true one: the rotation of the fit to the truth.
    truth = np.column_stack([np.interp(times, stamps, optical[:, i, 3]) for i in range(3)])
    rotation = fit(positions, truth, True)[1]
    down = rotation @ gravity
    return dict(poses_used=n, seconds_between_poses=spacing, scale_from_inertial=scale, scale_from_the_truth=fitted_scale,
                scale_error_percent=float(100 * (scale / fitted_scale - 1)), gravity_m_s2=float(np.linalg.norm(gravity)),
                gravity_off_vertical_deg=float(np.degrees(np.arccos(np.clip(-down[2] / np.linalg.norm(down), -1, 1)))))

# --- OpenCV alone ----------------------------------------------------------------------------------
def odometry():
    """Frame-to-frame RGB-D visual odometry, read back from the written files."""
    names = [line.split()[1] for line in open(os.path.join(folder, "rgb.txt"))][:len(stamps)]
    depths = [line.split()[1] for line in open(os.path.join(folder, "depth.txt"))][:len(stamps)]
    lens = np.array(camera["distortion"])
    cv2.setRNGSeed(1)
    orb = cv2.ORB_create(nfeatures=2000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    estimate, lost, previous = [optical[0].copy()], 0, None
    for name, depth_name in zip(names, depths):
        gray = cv2.imread(os.path.join(folder, name), cv2.IMREAD_GRAYSCALE)
        z = cv2.imread(os.path.join(folder, depth_name), cv2.IMREAD_UNCHANGED).astype(np.float64) / camera["depth_units_per_metre"]
        points, descriptors = orb.detectAndCompute(gray, None)
        if previous is not None:
            before_points, before_descriptors, before_z, before_spread = previous
            motion, good = np.eye(4), False
            if descriptors is not None and before_descriptors is not None:
                matches = matcher.match(before_descriptors, descriptors)
                a = np.array([before_points[m.queryIdx].pt for m in matches]).reshape(-1, 2)
                b = np.array([points[m.trainIdx].pt for m in matches]).reshape(-1, 2)
                rows_a, cols_a = np.rint(a[:, 1]).astype(int), np.rint(a[:, 0]).astype(int)
                if lens.any() and len(a):
                    a = cv2.undistortPoints(a.reshape(-1, 1, 2), K, lens, P=K).reshape(-1, 2)
                    b = cv2.undistortPoints(b.reshape(-1, 1, 2), K, lens, P=K).reshape(-1, 2)
                za = before_z[rows_a, cols_a] if len(a) else np.zeros(0)
                # A feature on a silhouette has the depth of whichever side its pixel fell on: keep those on one surface.
                keep = (za > 0) & (before_spread[rows_a, cols_a] < 0.02 * za)
                if keep.sum() >= 12:
                    space = np.column_stack([(a[keep, 0] - K[0, 2]) / K[0, 0] * za[keep], (a[keep, 1] - K[1, 2]) / K[1, 1] * za[keep], za[keep]])
                    found, rvec, tvec, inliers = cv2.solvePnPRansac(space, b[keep], K, None, reprojectionError=2.0, iterationsCount=300, confidence=0.999)
                    if found and inliers is not None and len(inliers) >= 12:
                        found, rvec, tvec = cv2.solvePnP(space[inliers[:, 0]], b[keep][inliers[:, 0]], K, None, rvec, tvec, useExtrinsicGuess=True)
                        step = np.eye(4)
                        step[:3, :3], step[:3, 3] = cv2.Rodrigues(rvec)[0], tvec[:, 0]
                        motion, good = np.linalg.inv(step), True
            lost += not good
            estimate.append(estimate[-1] @ motion)
        window = np.ones((5, 5), np.uint8)
        previous = (points, descriptors, z, cv2.dilate(z, window) - cv2.erode(np.where(z > 0, z, 1e9), window))
    estimate = np.array(estimate)
    result, fitted = score(stamps, estimate[:, :3, 3], stamps, optical[:, :3, 3], False, len(stamps))
    end = np.linalg.norm(estimate[-1, :3, 3] - optical[-1, :3, 3])
    return dict(result, frames_without_a_step=int(lost), end_error_without_any_fit_m=float(end), drift_percent_of_path=float(100 * end / path_length)), (stamps, fitted)

# --- run ---------------------------------------------------------------------------------------------
modes = [m for m in args.modes.split(",") if m]
have = os.path.exists(os.path.join(args.orbslam, "lib/libORB_SLAM3.so"))
report = dict(recording=os.path.relpath(folder, ROOT), frames=len(stamps), seconds=float(stamps[-1] - stamps[0]), path_m=path_length, results={})
kept = os.path.join(folder, "slam.json")
if os.path.exists(kept) and json.load(open(kept)).get("frames") == len(stamps):
    report["results"] = json.load(open(kept))["results"]          # modes run earlier stay in the report
running = []

def keep(mode, fitted):
    os.makedirs(os.path.join(folder, "slam", mode), exist_ok=True)
    np.savez(os.path.join(folder, "slam", mode, "fitted.npz"), times=fitted[0], positions=fitted[1])
for mode in modes:
    if mode == "odometry":
        continue
    if not have:
        report["results"][mode] = dict(skipped="ORB-SLAM3 is not built in " + args.orbslam)
        continue
    for run in range(args.runs):
        running.append((mode, run, *launch(mode, run)))
print(f"{len(stamps)} frames, {report['seconds']:.0f} s, {path_length:.0f} m; started {len(running)} ORB-SLAM3 runs", flush=True)
# The recording itself: its inertial file against its own true camera path. Scale 1 and gravity 9.81 if the conventions hold;
# what is left is the unit's noise and bias.
report["inertial_file_against_true_camera_path"] = alignment(stamps, rows[:, 1:4], rows[:, 4:8], 1.0)
print("inertial file against the true camera path:", json.dumps(report["inertial_file_against_true_camera_path"]), flush=True)
if "odometry" in modes:
    started = time.time()
    report["results"]["odometry"], fitted = odometry()
    keep("odometry", fitted)
    print(f"odometry ({time.time() - started:.0f} s):", json.dumps(report["results"]["odometry"]), flush=True)
for mode, run, process, result, work in running:
    try:
        process.wait(timeout=report["seconds"] * 3 + 600)
    except subprocess.TimeoutExpired:
        process.kill()
    scored, fitted = collect(mode, result, work)
    key = mode if run == 0 else f"{mode} (run {run + 1})"
    report["results"][key] = scored
    if fitted is not None and run == 0:
        keep(mode, fitted)
    print(f"{key}:", json.dumps(scored), flush=True)
json.dump(report, open(kept, "w"), indent=1)
paths = {}
for mode in ("mono", "inertial", "rgbd", "odometry"):
    if os.path.exists(os.path.join(folder, "slam", mode, "fitted.npz")):
        fitted = np.load(os.path.join(folder, "slam", mode, "fitted.npz"))
        paths[mode] = (fitted["times"], fitted["positions"])

# A plan view of the paths, fitted to the truth, to look at.
size, margin = 900, 40
low, high = optical[:, :2, 3].min(axis=0) - 30, optical[:, :2, 3].max(axis=0) + 30
scale = (size - 2 * margin) / (high - low).max()
pixel = lambda p: np.rint(np.column_stack([margin + (p[:, 0] - low[0]) * scale, size - margin - (p[:, 1] - low[1]) * scale])).astype(np.int32)
canvas = np.full((size, size, 3), 255, np.uint8)
cv2.polylines(canvas, [pixel(optical[:, :3, 3])], False, (0, 0, 0), 2, cv2.LINE_AA)
colors = dict(mono=(200, 120, 0), inertial=(0, 150, 0), rgbd=(180, 0, 160), odometry=(0, 90, 230))
for i, (mode, (times, fitted)) in enumerate(paths.items()):
    cv2.polylines(canvas, [pixel(fitted)], False, colors[mode], 1, cv2.LINE_AA)
    cv2.putText(canvas, mode, (margin, margin + 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[mode], 2, cv2.LINE_AA)
cv2.putText(canvas, "true path", (margin, margin), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
cv2.imwrite(os.path.join(folder, "slam.png"), canvas)
