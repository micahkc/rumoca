#!/usr/bin/env python3
"""Watch a flight: the aircraft from outside and its own camera's view, rendered live.

    harness/flight_view.py scenes/cub_apron.flight.toml [--size 640x480] [--speed 1] [--from SECONDS]

The flight is the one `harness/flight_sequence.py` simulated (it is flown first if it has not been;
400 s of flight take about a minute to compute, so the physics is ahead of the clock). This script
plays it at the wall clock's pace and renders two views per frame on CUDA with
`RumocaTerrain.WorldSensorPixel`, one ray per pixel: a camera that follows the aircraft, and the
aircraft's own camera as an ideal pinhole. The aircraft is drawn as a moving body of the same kernel.

Keys: space pauses, [ and ] slow down and speed up, v changes the outside view (chase, orbit, wide),
r starts over, s saves the frame, q or Esc quits.
`--record FILE.mp4 --seconds N` writes a video without opening a window.
"""
import argparse, os, subprocess, sys, time, tomllib
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ("cuda", "world"):
    sys.path.insert(0, os.path.join(ROOT, folder))
from device import Device
from pixels import PixelKernel, RUMOCA_SRC
import triangles, terrain, dataset

parser = argparse.ArgumentParser()
parser.add_argument("scenario")
parser.add_argument("--size", default="640x480", help="of each of the two views")
parser.add_argument("--speed", type=float, default=1.0, help="simulated seconds per second")
parser.add_argument("--from", dest="start", type=float, default=None, help="simulated time to begin at")
parser.add_argument("--record", default="", help="write a video here and open no window")
parser.add_argument("--seconds", type=float, default=30.0, help="length of the recorded video, in simulated time")
parser.add_argument("--frames", type=int, default=0, help="stop after this many frames")
args = parser.parse_args()
args.scenario = os.path.abspath(args.scenario)
scenario = tomllib.load(open(args.scenario, "rb"))
flight, camera, light = scenario["flight"], scenario["camera"], scenario["light"]
W, H = (int(v) for v in args.size.split("x"))
out = os.path.join(ROOT, "out/flight", scenario["name"])
if not os.path.exists(os.path.join(out, "flight.npz")):
    print("flying the scenario first", flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "harness/flight_sequence.py"), args.scenario, "--fly"], check=True)
run = dict(np.load(os.path.join(out, "flight.npz")))
t = run["time"]
begin = flight["start"] if args.start is None else args.start

# --- the aircraft, to look at: a high-wing monoplane of the Cub's size, in body axes (forward, left, up) ----
def box(low, high, color):
    (x0, y0, z0), (x1, y1, z1) = low, high
    p = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)]          # outward
    corners = np.array([[p[a], p[b], p[c]] for f in faces for a, b, c in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))])
    return corners, np.tile(color, (12, 1))

YELLOW, DARK, GLASS = (0.85, 0.55, 0.02), (0.03, 0.03, 0.03), (0.10, 0.16, 0.22)
parts = [box((-0.26, -0.022, -0.025), (0.10, 0.022, 0.030), YELLOW),        # fuselage
         box((0.10, -0.020, -0.022), (0.15, 0.020, 0.022), DARK),           # cowl
         box((0.15, -0.075, -0.004), (0.155, 0.075, 0.004), DARK),          # propeller, stopped
         box((-0.03, -0.024, 0.030), (0.07, 0.024, 0.048), GLASS),          # cabin
         box((-0.03, -0.31, 0.048), (0.075, 0.31, 0.058), YELLOW),          # wing
         box((-0.27, -0.11, 0.005), (-0.21, 0.11, 0.011), YELLOW),          # tailplane
         box((-0.27, -0.004, 0.011), (-0.21, 0.004, 0.090), YELLOW),        # fin
         box((0.03, -0.060, -0.070), (0.05, -0.050, -0.025), DARK),         # wheels on their legs
         box((0.03, 0.050, -0.070), (0.05, 0.060, -0.025), DARK)]
corners = np.concatenate([c for c, _ in parts])
colors = np.concatenate([c for _, c in parts])
normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
normal /= np.linalg.norm(normal, axis=1, keepdims=True)
aircraft = triangles.Scene(corners, np.repeat(normal[:, None], 3, axis=1), np.zeros((len(corners), 3, 2)), np.zeros(len(corners), dtype=np.int64),
                           colors, [[1, 1, 1, -1, 1, 1, 0.0, 0.7]], [None])

# --- the world and the kernel ---------------------------------------------------------------------------
started = time.time()
ground, world = terrain.load(os.path.join(os.path.dirname(args.scenario), scenario["world"]), radiance=light["white"])
scenery = triangles.load(f"{RUMOCA_SRC}/modelica/packs/" + world["scenery"]["mesh"])
both = triangles.World(scenery, [aircraft])
MODELICA = os.path.join(ROOT, "modelica")
device = Device()
kernel = PixelKernel(device, os.path.join(MODELICA, "RumocaTerrain.mo"), "RumocaTerrain.WorldSensorPixel",
                     roots=[os.path.join(MODELICA, name) for name in ("RumocaRays.mo", "RumocaRender.mo", "RumocaSensors.mo")],
                     tables=dict(both.tables(), **ground.tables()), parameters=dict(nBodies=1),
                     dimensions=dict(nodes="nNodes", triangles="nTriangles", attributes="nTriangles", materials="nMaterials", texels="nTexels",
                                     heights="nHeights", summits="nSummits", photo="nPhoto"))
print(f"world and kernel ready in {time.time() - started:.0f} s", flush=True)
sun = np.array(light["sun"]) / np.linalg.norm(light["sun"])
shared = dict(range=30000.0, terrain=ground.terrain, haze=light["haze"], sunDirection=sun, sunRadiance=light["sun_radiance"])
# Only the color is shown, and bringing every output back from the device costs more than rendering them. The kernel's
# packed result leads its outputs (depth, surface, color): the first five are asked for. Checked below against the named output.
LEAD = 5
image = device.alloc(2 * W * H * LEAD * 4)
TONE = (np.linspace(0, 1, 4096) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)          # display encoding, by table

def looking(eye, target):
    """A camera pose at `eye` whose view is centered on `target`, upright."""
    x = (target - eye) / np.linalg.norm(target - eye)
    y = np.cross([0.0, 0.0, 1.0], x); y /= np.linalg.norm(y)
    return np.concatenate([eye, dataset.quaternion(np.column_stack([x, y, np.cross(x, y)]))])

VIEWS = ("chase", "orbit", "wide")
def outside(view, body, velocity, clock):
    p = body[:3]
    along = np.array([velocity[0], velocity[1], 0.0]) / max(np.hypot(velocity[0], velocity[1]), 1e-6)       # the ground track: steadier than the nose
    if view == "chase":
        return looking(p - 1.7 * along + [0, 0, 0.45], p + 0.6 * along), 1.0
    if view == "orbit":
        a = 0.35 * clock
        return looking(p + 1.9 * np.array([np.cos(a), np.sin(a), 0.22]), p), 1.0
    return looking(p - 9.0 * along + [0, 0, 5.0], p + 6.0 * along), 0.9

def frame(at, view, clock):
    """Both views at simulated time `at`: the outside one, then the aircraft's camera. 8-bit, and the state shown."""
    body = dataset.between(t, run["bodyPose"], np.array([at]))[0]
    onboard = dataset.between(t, run["cameraPose"], np.array([at]))[0]
    k = min(int(np.searchsorted(t, at)), len(t) - 1)
    eye, fov = outside(view, body, run["bodyVelocity"][k], clock)
    shown = both.bodies(body[None])
    hidden = shown.copy(); hidden[:, 7] = 0                    # the aircraft's own camera does not see the stand-in model around it
    rows = np.stack([kernel.bind(dict(shared, pose=eye, fovY=fov, bodies=shown)),
                     kernel.bind(dict(shared, pose=onboard, fovY=np.radians(camera["fov_deg"]), bodies=hidden))])
    kernel.render(rows, W, H, image=image, channels=LEAD)
    pixels = kernel.read(image, 2, W, H, channels=LEAD)[..., 4:1:-1]            # blue, green, red: the window's order
    device.free(kernel._table)
    return TONE[np.clip(pixels * (4095 * light["exposure"]), 0, 4095).astype(np.uint16)], body, k, rows

def lead_is_color(rows):
    whole = kernel.render(rows, W, H)
    full = kernel.read(whole, 2, W, H)
    device.free(whole); device.free(kernel._table)
    o = kernel.outputs
    return np.array_equal(full[..., o["rgb"]:o["rgb"] + 3], full[..., 2:5])

# A plan of the route for the corner of the picture.
route = run["bodyPose"][::200, :2]
low, span = route.min(axis=0) - 20, (route.max(axis=0) - route.min(axis=0)).max() + 40
MAP = 132
plan = lambda p: np.rint(np.column_stack([(p[:, 0] - low[0]) / span * MAP, MAP - (p[:, 1] - low[1]) / span * MAP])).astype(np.int32)

def picture(at, view, clock, rate, speed):
    views, body, k, _ = frame(at, view, clock)
    canvas = np.ascontiguousarray(np.concatenate([views[0], views[1]], axis=1))
    turn = dataset.rotation(body[3:7])
    pitch, roll = np.degrees(np.arcsin(np.clip(turn[2, 0], -1, 1))), np.degrees(np.arctan2(turn[2, 1], turn[2, 2]))
    wind = run["wind"][k]
    lines = [f"t {at:6.1f} s   x{speed:g}", f"airspeed {run['airspeed'][k]:4.1f} m/s   over ground {np.linalg.norm(run['bodyVelocity'][k]):4.1f} m/s",
             f"above ground {run['aboveGround'][k]:5.1f} m", f"bank {roll:+5.1f}  pitch {pitch:+5.1f} deg",
             f"wind {np.hypot(wind[0], wind[1]):3.1f} m/s  up {wind[2]:+4.2f}"] + ([f"{rate:4.0f} frames/s"] if rate else [])
    for i, text in enumerate(lines):
        for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(canvas, text, (10, 22 + 19 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thick, cv2.LINE_AA)
    for text, x in ((view, 10), ("the aircraft's camera", W + 10)):
        for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(canvas, text, (x, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thick, cv2.LINE_AA)
    corner = canvas[8:8 + MAP, W - MAP - 8:W - 8]
    corner[:] = (0.55 * corner).astype(np.uint8)
    cv2.polylines(corner, [plan(route)], False, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.circle(corner, tuple(int(v) for v in plan(body[None, :2])[0]), 4, (40, 200, 255), -1, cv2.LINE_AA)
    return canvas

assert lead_is_color(frame(begin, "chase", 0.0)[3]), "the kernel's outputs no longer begin with depth, surface, color"

if args.record:
    video = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 30, (2 * W, H))
    count = args.frames or int(args.seconds * 30)
    began = time.perf_counter()
    for i in range(count):
        at = begin + i / 30
        video.write(picture(at, VIEWS[(i // 300) % len(VIEWS)], i / 30, 0.0, 1.0))
    seconds = (time.perf_counter() - began) / count
    video.release()
    print(f"{count} frames of {2 * W}x{H} in {1e3 * seconds:.1f} ms each ({1 / seconds:.0f} frames/s) -> {args.record}")
    sys.exit(0)

title = f"rumoca flight: {scenario['name']}"
cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow(title, 2 * W, H)
at, speed, paused, view, rate, shown, clock = begin, args.speed, False, 0, 0.0, 0, 0.0
last = opened = time.perf_counter()
while True:
    now = time.perf_counter()
    step, last = now - last, now
    if shown == 1:
        rate = 1 / max(step, 1e-6)              # the first whole frame; before it there is nothing to time
    elif shown > 1:
        rate = 0.9 * rate + 0.1 / max(step, 1e-6)
    if not paused:
        at += speed * step
        clock += step
    if at > t[-1] - 0.05:
        at = flight["start"]
    canvas = picture(at, VIEWS[view], clock, rate, 0.0 if paused else speed)
    cv2.imshow(title, canvas)
    key = cv2.waitKey(1) & 0xFF
    shown += 1
    if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1 or (args.frames and shown >= args.frames):
        break
    if key == ord(" "):
        paused = not paused
    elif key == ord("["):
        speed = max(speed / 2, 0.125)
    elif key == ord("]"):
        speed = min(speed * 2, 16.0)
    elif key == ord("v"):
        view = (view + 1) % len(VIEWS)
    elif key == ord("r"):
        at = flight["start"]
    elif key == ord("s"):
        name = os.path.join(out, f"view_{at:07.2f}.png")
        cv2.imwrite(name, canvas)
        print("saved", name, flush=True)
cv2.destroyAllWindows()
print(f"{shown} frames shown at {shown / (time.perf_counter() - opened):.0f} frames/s")
