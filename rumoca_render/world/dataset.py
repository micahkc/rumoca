"""Poses, and the two layouts estimators read: the EuRoC MAV (ASL) folders and the TUM RGB-D lists.

Conventions used throughout:
  world    east, north, up, metres; gravity is along -up.
  body     forward, left, up; the inertial unit sits at its origin with the same axes.
  camera   as the sensor kernels take it: x looks, y is left in the image, z is up in it.
  optical  as estimators take it: x right in the image, y down, z looks.
A pose is a position and a scalar-first quaternion turning the frame's axes into the world's.
"""
import os
import numpy as np
import cv2

OPTICAL_IN_CAMERA = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])      # columns: optical x, y, z in camera axes

def rotation(q):
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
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

def transform(pose, axes=np.eye(3)):
    """4x4 of a frame in the world from its pose; `axes` re-labels the frame's axes (its columns in the pose's frame)."""
    t = np.eye(4)
    t[:3, :3] = rotation(pose[3:7]) @ axes
    t[:3, 3] = pose[:3]
    return t

def between(times, poses, at):
    """Poses at the times `at`, between the rows of a trace: positions on straight lines, orientations on the shorter arc."""
    at = np.asarray(at, dtype=np.float64)
    k = np.clip(np.searchsorted(times, at, side="right") - 1, 0, len(times) - 2)
    f = ((at - times[k]) / (times[k + 1] - times[k]))[:, None]
    a, b = poses[k], poses[k + 1]
    side = np.where(np.sum(a[:, 3:] * b[:, 3:], axis=1, keepdims=True) < 0, -1.0, 1.0)
    q = (1 - f) * a[:, 3:] + f * side * b[:, 3:]
    return np.concatenate([(1 - f) * a[:, :3] + f * b[:, :3], q / np.linalg.norm(q, axis=1, keepdims=True)], axis=1)

def intrinsics(width, height, fov):
    """Pinhole matrix for pixel centres at integer coordinates."""
    focal = (height / 2) / np.tan(fov / 2)
    return np.array([[focal, 0, width / 2 - 0.5], [0, focal, height / 2 - 0.5], [0, 0, 1]])

def encode(linear):
    """Linear values of 0 to 1 as 8-bit display values."""
    return (np.clip(linear, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)

def matrix_yaml(m, indent="  "):
    return "[" + (",\n" + indent + " ").join(", ".join(f"{v:.9f}" for v in row) for row in m) + "]"

class Sequence:
    """One recording being written: `<folder>/mav0/...` in the EuRoC layout, and TUM lists beside it that point into it."""
    DEPTH_UNITS = 100.0          # depth PNG units per metre: 16 bits reach 655 m

    def __init__(self, folder, width, height, fov, rate, distortion, body_from_camera):
        """`body_from_camera`: 4x4 of the camera (kernel axes) in the body."""
        self.folder, self.width, self.height, self.rate = folder, width, height, rate
        self.K, self.distortion = intrinsics(width, height, fov), list(distortion)
        self.body_from_optical = body_from_camera.copy()
        self.body_from_optical[:3, :3] = body_from_camera[:3, :3] @ OPTICAL_IN_CAMERA
        for sub in ("mav0/cam0/data", "mav0/depth0/data", "mav0/imu0", "mav0/state_groundtruth_estimate0"):
            os.makedirs(os.path.join(folder, sub), exist_ok=True)
        self.cam = open(os.path.join(folder, "mav0/cam0/data.csv"), "w")
        self.cam.write("#timestamp [ns],filename\n")
        self.depth = open(os.path.join(folder, "mav0/depth0/data.csv"), "w")
        self.depth.write("#timestamp [ns],filename\n")
        self.rgb_list, self.depth_list = open(os.path.join(folder, "rgb.txt"), "w"), open(os.path.join(folder, "depth.txt"), "w")
        self.truth = open(os.path.join(folder, "groundtruth.txt"), "w")
        self.truth.write("# timestamp tx ty tz qx qy qz qw: the camera's optical frame (x right, y down, z forward) in the world (east, north, up)\n")
        self.times = []

    def frame(self, time, color, depth, camera_pose):
        """One exposure: `color` linear [h, w, 3] of 0 to 1, `depth` metres along the optical axis (0: none), the camera's pose when its first row is read."""
        stamp = int(round(time * 1e9))
        cv2.imwrite(os.path.join(self.folder, f"mav0/cam0/data/{stamp}.png"), encode(color)[..., ::-1])
        units = depth * self.DEPTH_UNITS + 0.5
        units[units >= 65535] = 0            # past what the file can hold: no reading, not a wrong one
        cv2.imwrite(os.path.join(self.folder, f"mav0/depth0/data/{stamp}.png"), units.astype(np.uint16))
        self.cam.write(f"{stamp},{stamp}.png\n")
        self.depth.write(f"{stamp},{stamp}.png\n")
        self.rgb_list.write(f"{time:.6f} mav0/cam0/data/{stamp}.png\n")
        self.depth_list.write(f"{time:.6f} mav0/depth0/data/{stamp}.png\n")
        t = transform(camera_pose, OPTICAL_IN_CAMERA)
        q = quaternion(t[:3, :3])
        self.truth.write(f"{time:.6f} {t[0, 3]:.6f} {t[1, 3]:.6f} {t[2, 3]:.6f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} {q[0]:.9f}\n")
        self.times.append(time)

    def inertial(self, times, gyro, accel, body_pose, velocity, gyro_bias, accel_bias, noise):
        """The inertial unit's samples and the body's true state at the same times. `noise`: the unit's four densities."""
        stamps = np.rint(times * 1e9).astype(np.int64)
        with open(os.path.join(self.folder, "mav0/imu0/data.csv"), "w") as f:
            f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
            for i in range(len(times)):
                f.write(f"{stamps[i]}," + ",".join(f"{v:.9f}" for v in (*gyro[i], *accel[i])) + "\n")
        with open(os.path.join(self.folder, "mav0/state_groundtruth_estimate0/data.csv"), "w") as f:
            f.write("#timestamp, p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z [], v_RS_R_x [m s^-1], v_RS_R_y [m s^-1], v_RS_R_z [m s^-1], "
                    "b_w_RS_S_x [rad s^-1], b_w_RS_S_y [rad s^-1], b_w_RS_S_z [rad s^-1], b_a_RS_S_x [m s^-2], b_a_RS_S_y [m s^-2], b_a_RS_S_z [m s^-2]\n")
            for i in range(len(times)):
                f.write(f"{stamps[i]}," + ",".join(f"{v:.9f}" for v in (*body_pose[i], *velocity[i], *gyro_bias[i], *accel_bias[i])) + "\n")
        rate = 1.0 / np.median(np.diff(times))
        open(os.path.join(self.folder, "mav0/imu0/sensor.yaml"), "w").write(
            "# The inertial unit: at the body's origin, axes forward, left, up.\nsensor_type: imu\ncomment: simulated strapdown unit\n"
            f"T_BS:\n  cols: 4\n  rows: 4\n  data: {matrix_yaml(np.eye(4))}\nrate_hz: {rate:.0f}\n"
            f"gyroscope_noise_density: {noise['gyroNoise']:.3e}     # rad/s per root Hz\ngyroscope_random_walk: {noise['gyroWalk']:.3e}       # rad/s2 per root Hz\n"
            f"accelerometer_noise_density: {noise['accelNoise']:.3e} # m/s2 per root Hz\naccelerometer_random_walk: {noise['accelWalk']:.3e}   # m/s3 per root Hz\n")

    def close(self, notes):
        """Calibration files. `notes` go into camera.json."""
        import json
        for f in (self.cam, self.depth, self.rgb_list, self.depth_list, self.truth):
            f.close()
        K, d = self.K, self.distortion
        open(os.path.join(self.folder, "mav0/cam0/sensor.yaml"), "w").write(
            "# The camera's optical frame (x right, y down, z forward) in the body.\nsensor_type: camera\ncomment: simulated camera\n"
            f"T_BS:\n  cols: 4\n  rows: 4\n  data: {matrix_yaml(self.body_from_optical)}\nrate_hz: {self.rate:.0f}\nresolution: [{self.width}, {self.height}]\n"
            f"camera_model: pinhole\nintrinsics: [{K[0, 0]:.6f}, {K[1, 1]:.6f}, {K[0, 2]:.6f}, {K[1, 2]:.6f}] #fu, fv, cu, cv\n"
            f"distortion_model: radial-tangential\ndistortion_coefficients: [{d[0]}, {d[1]}, {d[2]}, {d[3]}]\n")
        json.dump(dict(width=self.width, height=self.height, fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], distortion=d, rate_hz=self.rate,
                       depth_units_per_metre=self.DEPTH_UNITS, body_from_optical=self.body_from_optical.tolist(), frames=len(self.times), **notes),
                  open(os.path.join(self.folder, "camera.json"), "w"), indent=1)
