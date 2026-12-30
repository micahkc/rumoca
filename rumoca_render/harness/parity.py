#!/usr/bin/env python3
"""Compare the GPU pixel kernel against the CPU reference frame from `rumoca sim`.

Both come from the same Modelica source (Rumoca.Rendering.Software.pixel). The CPU
reference is binary64; the GPU kernel is binary32. Reports PSNR and worst error.
"""
import csv, json, re, subprocess, sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent.parent
out = root / "out"
reference_csv, kernel = out / "reference.csv", out / "kernel/RumocaRender_FramePixel.wgsl"
host = root / "target/release/rumoca-render"

with open(reference_csv, newline="") as f:
    rows = list(csv.reader(f))
header, last = rows[0], rows[-1]
value = dict(zip(header, map(float, last)))

def array(name):
    cells = {}
    for key, v in value.items():
        m = re.fullmatch(re.escape(name) + r"\[([0-9, ]+)\]", key)
        if m:
            cells[tuple(int(i) for i in m.group(1).split(","))] = v
    if not cells:
        sys.exit(f"reference has no variable {name}")
    shape = tuple(max(i[d] for i in cells) for d in range(len(next(iter(cells)))))
    a = np.full(shape, np.nan)
    for index, v in cells.items():
        a[tuple(i - 1 for i in index)] = v
    assert not np.isnan(a).any(), name
    return a

reference = array("rgb")
height, width, _ = reference.shape
scene = {"linkPose": array("sceneLinkPose").tolist(), "radius": array("sceneRadius").tolist(),
         "planeHeight": value["scenePlaneHeight"]}
(out / "scene.json").write_text(json.dumps(scene))

raw = out / "parity.f32"
run = subprocess.run([host, "--kernel", kernel, "--scene", out / "scene.json", "--size", f"{width}x{height}",
                      "--raw", raw, "--out", out / "parity.png"], capture_output=True, text=True)
if run.returncode:
    sys.exit(run.stderr)
gpu = np.fromfile(raw, dtype=np.float32).reshape(height, width, 4).astype(np.float64)
faulted = int((gpu[..., 3] == 0).sum())
error = np.abs(gpu[..., :3] - reference)
mse = float((error ** 2).mean())
psnr = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
worst = np.unravel_index(error.argmax(), error.shape)
report = {
    "time": value["time"], "size": [width, height], "faulted_pixels": faulted,
    "psnr_db": round(psnr, 2), "max_abs_error": float(error.max()),
    "worst_pixel_row_col_channel": [int(i) + 1 for i in worst],
    "pixels_over_1e-3": int((error.max(axis=2) > 1e-3).sum()),
    "pixels_over_1e-5": int((error.max(axis=2) > 1e-5).sum()),
}
(out / "parity.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
