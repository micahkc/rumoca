#!/usr/bin/env python3
"""A flight recorded for testing localization and mapping: physics, sensors, images, ground truth.

    harness/flight_sequence.py scenes/cub_apron.flight.toml [--frames N] [--only SENSOR]

1. `rumoca sim` flies the scenario's model: the aircraft with its autopilot in gusty air, an inertial
   unit, and a camera on a mount. The run's poses, rates and forces are kept in out/flight/NAME/flight.npz.
2. Two checks of the run: the path rebuilt from the true rates and specific forces alone must match
   the simulated path (so an estimator's conventions can be read off the files), and the gusts must
   have the spread the turbulence model states.
3. `RumocaTerrain.WorldSensorArea` on CUDA renders every frame over the surveyed ground, once per
   sensor: color, and depth along the optical axis.
4. Checks of the images against the path: depth of one frame, moved by the true poses, must land on
   the depth of a later frame; and the same read back from the written files, through the lens model.
   `--check` repeats the file check on recordings already written.
5. Each recording is written in the EuRoC MAV layout (images, inertial samples, true states) with TUM
   lists beside it, so estimators that read either can be run on it as they are.
"""
import argparse, csv, json, os, re, sys, time, tomllib
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ("cuda", "world"):
    sys.path.insert(0, os.path.join(ROOT, folder))
from device import Device
from pixels import PixelKernel, capped, RUMOCA, RUMOCA_SRC, MSL
import triangles, terrain, dataset

parser = argparse.ArgumentParser()
parser.add_argument("scenario")
parser.add_argument("--frames", type=int, default=0, help="render only the first N frames")
parser.add_argument("--only", default="", help="render only this sensor")
parser.add_argument("--check", action="store_true", help="render nothing: check the recordings already written")
parser.add_argument("--fly", action="store_true", help="fly and check the flight only: render nothing")
args = parser.parse_args()
args.scenario = os.path.abspath(args.scenario)
scenario = tomllib.load(open(args.scenario, "rb"))
out = os.path.join(ROOT, "out/flight", scenario["name"])
os.makedirs(out, exist_ok=True)
MODELICA = os.path.join(ROOT, "modelica")
report = dict(scenario=scenario["name"])
GRAVITY = 9.81                   # the plant's

# --- 1. the flight -------------------------------------------------------------------------------
flight, camera = scenario["flight"], scenario["camera"]
kept = os.path.join(out, "flight.npz")
sources = [os.path.join(ROOT, flight["file"]), os.path.join(MODELICA, "RumocaSensors.mo"), args.scenario]
VECTORS = dict(bodyPose=7, bodyVelocity=3, bodyRate=3, bodyForce=3, gyro=3, accel=3, gyroBias=3, accelBias=3, wind=3)
SCALARS = ("airspeed", "aboveGround")
if not os.path.exists(kept) or os.path.getmtime(kept) < max(map(os.path.getmtime, sources)):
    trace = os.path.join(out, "flight.csv")
    started = time.time()
    # Run where no other Modelica file lies: the compiler reads every file of the folder it runs in.
    empty = os.path.join(out, "run")
    os.makedirs(empty, exist_ok=True)
    os.chdir(empty)
    run = capped([RUMOCA, "sim", os.path.join(ROOT, flight["file"]), "--model", flight["model"], "--source-root", f"{RUMOCA_SRC}/modelica",
                  "--source-root", f"{RUMOCA_SRC}/modelica/packs", "--source-root", os.path.dirname(MSL), "--source-root", os.path.join(MODELICA, "RumocaSensors.mo"),
                  "--solver", "rk-like", "--t-end", str(flight["seconds"]), "--dt", str(flight["step"]), "-o", trace])
    if run.returncode != 0 or not os.path.exists(trace):
        sys.exit(re.sub(r"\x1b\[[0-9;]*m", "", run.stdout + run.stderr)[-3000:])
    with open(trace, newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        column = {name: i for i, name in enumerate(header)}
        names = ["time"] + [f"{v}[{i}]" for v, n in VECTORS.items() for i in range(1, n + 1)] + [f"cameraPose[{camera['index']},{i}]" for i in range(1, 8)] + list(SCALARS)
        take = [column[n] for n in names]
        data = np.array([[float(r[i]) for i in take] for r in rows])
    os.remove(trace)
    # The simulator writes a row before and after each event of the sampled autopilot: keep the last row of each instant.
    tick = np.rint(data[:, 0] / flight["step"]).astype(np.int64)
    last = np.concatenate([tick[1:] != tick[:-1], [True]])
    data = data[last]
    assert np.allclose(np.diff(data[:, 0]), flight["step"], atol=1e-9), "the trace does not advance by the step"
    arrays, at = dict(time=data[:, 0]), 1
    for v, n in VECTORS.items():
        arrays[v] = data[:, at:at + n]; at += n
    arrays["cameraPose"] = data[:, at:at + 7]; at += 7
    for s in SCALARS:
        arrays[s] = data[:, at]; at += 1
    np.savez(kept, **arrays)
    print(f"flew {flight['seconds']} s in {time.time() - started:.0f} s of computing", flush=True)
run = dict(np.load(kept))
t = run["time"]
first = int(round(flight["start"] / flight["step"]))
speed = np.linalg.norm(run["bodyVelocity"][first:], axis=1)
path = np.linalg.norm(np.diff(run["bodyPose"][first:, :3], axis=0), axis=1).sum()
tilt = np.degrees(np.arccos(np.clip([dataset.rotation(q)[2, 2] for q in run["bodyPose"][first::10, 3:]], -1, 1)))
report["flight"] = dict(recorded_seconds=float(t[-1] - t[first]), path_m=float(path), ground_speed_m_s=[float(speed.min()), float(speed.mean()), float(speed.max())],
                        airspeed_m_s=[float(run["airspeed"][first:].min()), float(run["airspeed"][first:].mean()), float(run["airspeed"][first:].max())],
                        above_ground_m=[float(run["aboveGround"][first:].min()), float(run["aboveGround"][first:].mean()), float(run["aboveGround"][first:].max())],
                        tilt_from_level_deg=[float(np.median(tilt)), float(tilt.max())],
                        body_rate_deg_s_rms=[float(v) for v in np.degrees(np.sqrt((run["bodyRate"][first:] ** 2).mean(axis=0)))],
                        wind_mean_m_s=[float(v) for v in run["wind"][first:].mean(axis=0)], wind_spread_m_s=[float(v) for v in run["wind"][first:].std(axis=0)])
print("flight:", json.dumps(report["flight"]), flush=True)

# --- 2. is the path the one the rates and forces give? -----------------------------------------
def exponential(w):
    """Rotation matrix of a rotation vector."""
    angle = np.linalg.norm(w)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if angle < 1e-12:
        return np.eye(3) + k
    return np.eye(3) + np.sin(angle) / angle * k + (1 - np.cos(angle)) / angle ** 2 * (k @ k)

def dead_reckoning(start, seconds):
    """Integrate the true body rates and specific forces from the true state at `start`; return the errors at the end."""
    n = int(round(seconds / flight["step"]))
    R, p, v = dataset.rotation(run["bodyPose"][start, 3:]), run["bodyPose"][start, :3].copy(), run["bodyVelocity"][start].copy()
    g, dt = np.array([0, 0, -GRAVITY]), flight["step"]
    for k in range(start, start + n):
        w = (run["bodyRate"][k] + run["bodyRate"][k + 1]) / 2
        mid = R @ exponential(w * dt / 2)
        a = mid @ ((run["bodyForce"][k] + run["bodyForce"][k + 1]) / 2) + g
        p = p + v * dt + a * dt * dt / 2
        v = v + a * dt
        R = R @ exponential(w * dt)
    end = start + n
    turn = R.T @ dataset.rotation(run["bodyPose"][end, 3:])
    return (float(np.linalg.norm(p - run["bodyPose"][end, :3])), float(np.linalg.norm(v - run["bodyVelocity"][end])),
            float(np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))))
windows = [dead_reckoning(s, 10.0) for s in range(first, len(t) - int(10.5 / flight["step"]), int(20 / flight["step"]))]
report["inertial_consistency"] = dict(window_seconds=10.0, windows=len(windows), worst_position_m=max(w[0] for w in windows),
                                      worst_velocity_m_s=max(w[1] for w in windows), worst_orientation_deg=max(w[2] for w in windows),
                                      path_per_window_m=float(speed.mean() * 10))
print("path from true rates and forces, 10 s windows:", json.dumps(report["inertial_consistency"]), flush=True)
noise = dict(gyroNoise=1.7e-4, gyroWalk=1.9e-5, accelNoise=2.0e-3, accelWalk=3.0e-3, rate=1 / flight["step"])      # the model's defaults
gyro_error = run["gyro"] - run["bodyRate"] - run["gyroBias"]
accel_error = run["accel"] - run["bodyForce"] - run["accelBias"]
report["inertial_noise"] = dict(gyro_spread=[float(v) for v in gyro_error.std(axis=0)], gyro_expected=noise["gyroNoise"] * np.sqrt(noise["rate"]),
                                accel_spread=[float(v) for v in accel_error.std(axis=0)], accel_expected=noise["accelNoise"] * np.sqrt(noise["rate"]),
                                gyro_bias_at_end=[float(v) for v in run["gyroBias"][-1]], gyro_bias_expected_spread=noise["gyroWalk"] * np.sqrt(t[-1]),
                                accel_bias_at_end=[float(v) for v in run["accelBias"][-1]], accel_bias_expected_spread=noise["accelWalk"] * np.sqrt(t[-1]))
print("inertial unit:", json.dumps(report["inertial_noise"]), flush=True)

if args.fly:
    sys.exit(0)

# --- 3. render -----------------------------------------------------------------------------------
W, H, FOV, RATE = camera["width"], camera["height"], np.radians(camera["fov_deg"]), camera["rate"]
light = scenario["light"]
stamps = np.arange(flight["start"], t[-1] - 0.1, 1.0 / RATE)
if args.frames:
    stamps = stamps[:args.frames]
frames = len(stamps)
K = dataset.intrinsics(W, H, FOV)
def files_against_poses(folder, gap=10, every=200, stride=16):
    """Read a written recording back: depth of one image, moved by the true poses and the lens model, against the depth image
    `gap` frames later. Rows read at different times are all given the pose of the first row."""
    calibration = json.load(open(os.path.join(folder, "camera.json")))
    lens = np.array(calibration["distortion"])
    rows = np.array([[float(x) for x in line.split()] for line in open(os.path.join(folder, "groundtruth.txt")) if not line.startswith("#")])
    names = [line.split()[1] for line in open(os.path.join(folder, "depth.txt"))]
    pose = lambda r: dataset.transform(np.concatenate([r[1:4], [r[7], r[4], r[5], r[6]]]))
    read = lambda name: cv2.imread(os.path.join(folder, name), cv2.IMREAD_UNCHANGED).astype(np.float64) / calibration["depth_units_per_metre"]
    v, u = np.meshgrid(np.arange(stride // 2, H, stride), np.arange(stride // 2, W, stride), indexing="ij")
    pixels = np.column_stack([u.ravel(), v.ravel()]).astype(np.float64)
    rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, lens).reshape(-1, 2)
    errors = []
    for k in range(0, len(names) - gap, every):
        depth, later = read(names[k]), read(names[k + gap])
        d = depth[v.ravel(), u.ravel()]
        here, there = pose(rows[k]), pose(rows[k + gap])
        points = (np.column_stack([rays * d[:, None], d])[d > 0] @ here[:3, :3].T + here[:3, 3] - there[:3, 3]) @ there[:3, :3]
        points = points[points[:, 2] > 0.1]
        image = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, lens)[0].reshape(-1, 2)
        ok = (image[:, 0] >= 0) & (image[:, 0] <= W - 1) & (image[:, 1] >= 0) & (image[:, 1] <= H - 1)
        got = later[np.rint(image[ok, 1]).astype(int), np.rint(image[ok, 0]).astype(int)]
        errors.append(np.abs(got - points[ok, 2])[got > 0] / points[ok, 2][got > 0])
    errors = np.concatenate(errors)
    return dict(points=len(errors), frames_apart=gap, median_relative_depth_error=float(np.median(errors)), p95_relative_depth_error=float(np.percentile(errors, 95)),
                share_within_1_percent=float((errors < 0.01).mean()))

if args.check:
    kept_report = json.load(open(os.path.join(out, "report.json")))
    for name in scenario["sensor"]:
        if os.path.exists(os.path.join(out, name, "camera.json")):
            kept_report["sensors"][name]["files_against_poses"] = files_against_poses(os.path.join(out, name))
            print(f"{name}: depth files against true poses:", json.dumps(kept_report["sensors"][name]["files_against_poses"]), flush=True)
    for key in ("flight", "inertial_consistency", "inertial_noise"):
        kept_report[key] = report[key]
    json.dump(kept_report, open(os.path.join(out, "report.json"), "w"), indent=1)
    sys.exit(0)

ground, world = terrain.load(os.path.join(os.path.dirname(os.path.abspath(args.scenario)), scenario["world"]), radiance=light["white"])
scene = triangles.load(f"{RUMOCA_SRC}/modelica/packs/" + world["scenery"]["mesh"])
device = Device()
started = time.time()
kernel = PixelKernel(device, os.path.join(MODELICA, "RumocaTerrain.mo"), "RumocaTerrain.WorldSensorArea",
                     roots=[os.path.join(MODELICA, name) for name in ("RumocaRays.mo", "RumocaRender.mo", "RumocaSensors.mo")],
                     tables=dict(scene.tables(), **ground.tables()),
                     dimensions=dict(nodes="nNodes", triangles="nTriangles", attributes="nTriangles", materials="nMaterials", texels="nTexels",
                                     heights="nHeights", summits="nSummits", photo="nPhoto"))
print(f"world and kernel ready in {time.time() - started:.0f} s; {frames} frames of {W}x{H} at {RATE} Hz", flush=True)
# The camera on the body, from the trace itself.
body0, camera0 = dataset.transform(run["bodyPose"][first]), dataset.transform(run["cameraPose"][first])
body_from_camera = np.linalg.inv(body0) @ camera0

GAP = 10                         # the depth of every tenth frame is kept in memory, for the check below and the statistics

def render(sensor, name):
    """Every frame for one sensor, written as it is rendered. Returns the true depth of every tenth frame and the time per frame."""
    span = (sensor.get("readout_ms", 0.0) + sensor.get("exposure_ms", 0.0)) / 1e3
    start_pose = dataset.between(t, run["cameraPose"], stamps)
    end_pose = dataset.between(t, run["cameraPose"], stamps + span) if span > 0 else start_pose
    table = np.stack([kernel.bind(dict(pose=start_pose[i], poseEnd=end_pose[i], fovY=FOV, range=30000.0, frame=i, terrain=ground.terrain, haze=light["haze"],
                                       sunDirection=np.array(light["sun"]) / np.linalg.norm(light["sun"]), sunRadiance=light["sun_radiance"], exposure=light["exposure"],
                                       readout=sensor.get("readout_ms", 0.0) / 1e3 / span if span > 0 else 0.0, shutter=sensor.get("exposure_ms", 0.0) / 1e3 / span if span > 0 else 0.0,
                                       distortion=sensor.get("distortion", [0.0] * 5), well=sensor.get("well", 1e9), read=sensor.get("read", 0.0),
                                       focalBaseline=1.0, nearest=0.0, farthest=1e9)) for i in range(frames)])
    recording = dataset.Sequence(os.path.join(out, name), W, H, FOV, RATE, sensor.get("distortion", [0.0] * 5), body_from_camera)
    o = kernel.outputs
    depths = np.zeros((len(range(0, frames, GAP)), H, W), np.float32)
    video = cv2.VideoWriter(os.path.join(out, f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), RATE, (W, H))
    began, batch = time.perf_counter(), 8
    for at in range(0, frames, batch):
        part = table[at:at + batch]
        buffer = kernel.render(part, W, H)
        image = kernel.read(buffer, len(part), W, H)
        device.free(buffer)
        for k in range(len(part)):
            depth = image[k, ..., o["depth"]]
            if (at + k) % GAP == 0:
                depths[(at + k) // GAP] = depth
            color = image[k, ..., o["sensed"]:o["sensed"] + 3]
            recording.frame(stamps[at + k], color, depth, start_pose[at + k])
            video.write(dataset.encode(color)[..., ::-1])
        if at % 400 == 0:
            print(f"  {name}: {at + len(part)}/{frames}", flush=True)
    video.release()
    inside = (t >= stamps[0] - 1e-9) & (t <= stamps[-1] + 1.0 + 1e-9)
    recording.inertial(t[inside], run["gyro"][inside], run["accel"][inside], run["bodyPose"][inside], run["bodyVelocity"][inside],
                       run["gyroBias"][inside], run["accelBias"][inside], noise)
    recording.close(dict(sensor=sensor, inertial=noise, scenario=scenario["name"], gravity_m_s2=GRAVITY,
                         note="pixel centers are at integer coordinates; depth is along the optical axis; distortion is k1 k2 p1 p2 k3; "
                              "an image's time and true pose are those at which its first row begins to collect light; "
                              "inertial samples and images share one clock"))
    return depths, start_pose, (time.perf_counter() - began) / frames

# --- 4. do depth and poses agree? ------------------------------------------------------------
def consistency(depth, poses, gap=1, stride=9):
    """Move sampled pixels of one kept frame to the next with the true poses; compare with the depth rendered there."""
    v, u = np.meshgrid(np.arange(0, H, stride), np.arange(0, W, stride), indexing="ij")
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=np.float64)], axis=-1).reshape(-1, 3)
    truth = np.array([dataset.transform(p, dataset.OPTICAL_IN_CAMERA) for p in poses])
    errors, landed = [], 0
    for k in range(0, len(depth) - gap, gap):
        d = depth[k][v, u].reshape(-1)
        seen = d > 0
        points = (rays[seen] * d[seen, None]) @ truth[k, :3, :3].T + truth[k, :3, 3]
        there = (points - truth[k + gap, :3, 3]) @ truth[k + gap, :3, :3]
        front = there[:, 2] > 0.1
        px, py = K[0, 0] * there[front, 0] / there[front, 2] + K[0, 2], K[1, 1] * there[front, 1] / there[front, 2] + K[1, 2]
        ok = (px >= 0) & (px <= W - 1) & (py >= 0) & (py <= H - 1)
        got = depth[k + gap][np.rint(py[ok]).astype(int), np.rint(px[ok]).astype(int)]
        valid = got > 0
        errors.append(np.abs(got[valid] - there[front, 2][ok][valid]) / there[front, 2][ok][valid])
        landed += int(valid.sum())
    errors = np.concatenate(errors)
    return dict(points=landed, median_relative_depth_error=float(np.median(errors)), share_within_1_percent=float((errors < 0.01).mean()),
                share_within_5_percent=float((errors < 0.05).mean()))

report["sensors"] = {}
for name, sensor in scenario["sensor"].items():
    if args.only and name != args.only:
        continue
    depths, poses, seconds = render(sensor, name)
    entry = dict(frames=frames, render_ms_per_frame=round(1e3 * seconds, 1), folder=os.path.relpath(os.path.join(out, name), ROOT),
                 depth_m=[float(np.percentile(depths[depths > 0], q)) for q in (1, 50, 99)], share_of_pixels_with_depth=float((depths > 0).mean()))
    if not sensor:
        # Only a pinhole camera that reads its rows at once can be moved pixel for pixel like this.
        entry["depth_against_poses"] = dict(consistency(depths, poses[::GAP]), frames_apart=GAP)
    entry["files_against_poses"] = files_against_poses(os.path.join(out, name))
    report["sensors"][name] = entry
    print(f"{name}:", json.dumps(entry), flush=True)
    # A sheet of frames across the recording, to look at.
    picks = np.linspace(0, frames - 1, 12).astype(int)
    tiles = [cv2.imread(os.path.join(out, name, f"mav0/cam0/data/{int(round(stamps[i] * 1e9))}.png")) for i in picks]
    sheet = np.concatenate([np.concatenate(tiles[r * 4:r * 4 + 4], axis=1) for r in range(3)], axis=0)
    cv2.imwrite(os.path.join(out, f"{name}_frames.jpg"), cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA))

json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
ok = (report["inertial_consistency"]["worst_position_m"] < 0.05 and report["inertial_consistency"]["worst_orientation_deg"] < 0.05
      and all(e.get("depth_against_poses", dict(share_within_5_percent=1))["share_within_5_percent"] > 0.9 for e in report["sensors"].values())
      and all(e["files_against_poses"]["share_within_1_percent"] > 0.9 for e in report["sensors"].values()))
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
