#!/usr/bin/env python3
"""The same Modelica pixel kernel on CUDA, WebGPU and the CPU: do they agree, and how fast is each?

Run harness/run.sh first: it writes the CPU reference frame, the scene and the WebGPU image.
"""
import csv, json, os, re, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cuda"))
from device import Device
from pixels import PixelKernel

device = Device()
print(f"device {device.name}, compute capability {device.capability}")
rows = list(csv.reader(open(os.path.join(ROOT, "out/reference.csv"), newline="")))
value = dict(zip(rows[0], map(float, rows[-1])))
cells = {tuple(int(i) for i in m[1].split(",")): v for k, v in value.items() if (m := re.fullmatch(r"rgb\[([0-9, ]+)\]", k))}
height, width = max(i[0] for i in cells), max(i[1] for i in cells)
reference = np.zeros((height, width, 3))
for (r, c, k), v in cells.items():
    reference[r - 1, c - 1, k - 1] = v
scene = json.load(open(os.path.join(ROOT, "out/scene.json")))
webgpu = np.fromfile(os.path.join(ROOT, "out/parity.f32"), dtype=np.float32).reshape(height, width, 4)[..., :3].astype(np.float64)
def compare(a, b):
    error = np.abs(a - b)
    mse = float((error ** 2).mean())
    return dict(psnr_db=round(float("inf") if mse == 0 else 10 * np.log10(1 / mse), 2), max_abs_error=float(error.max()))
report = dict(size=[width, height], webgpu_vs_cpu=compare(webgpu, reference), builds=[])
builds = (("as generated: binary64, workspace per lane, calls out of line", False, False, False),
          ("binary64, workspace on the thread's stack", False, True, False),
          ("binary32, workspace on the thread's stack", True, True, False),
          ("binary32, workspace on the thread's stack, inlining allowed", True, True, True),
          ("binary64, workspace on the thread's stack, inlining allowed", False, True, True))
for label, single, stack, inline in builds:
    started = time.time()
    kernel = PixelKernel(device, os.path.join(ROOT, "modelica/RumocaRender.mo"), "RumocaRender.FramePixel", single=single, stack=stack, inline=inline)
    inputs = kernel.bind(scene)
    image = kernel.read(kernel.render(inputs, width, height), 1, width, height)[0].astype(np.float64)
    entry = dict(build=label, compile_s=round(time.time() - started, 1), ptx_bytes=kernel.module.ptx_bytes,
                 cuda_vs_cpu=compare(image, reference), cuda_vs_webgpu=compare(image, webgpu), throughput=[])
    # Throughput: many small cameras in one buffer that stays on the device.
    for cameras, w, h in ((1, 1920, 1080), (1024, 64, 64), (4096, 64, 64), (1024, 160, 120)):
        table = np.tile(inputs, (cameras, 1))
        picture = kernel.render(table, w, h)
        device.wait()
        started = time.perf_counter()
        repeats = 5
        for _ in range(repeats):
            kernel.render(table, w, h, image=picture)
        device.wait()
        seconds = (time.perf_counter() - started) / repeats
        entry["throughput"].append(dict(cameras=cameras, width=w, height=h, ms=round(seconds * 1e3, 3),
                                        cameras_per_s=round(cameras / seconds), mpix_per_s=round(cameras * w * h / seconds / 1e6, 1)))
        device.free(picture)
    report["builds"].append(entry)
    print(f"{label}\n  agreement with the CPU: {entry['cuda_vs_cpu']}\n  " +
          "\n  ".join(f"{t['cameras']:5d} x {t['width']}x{t['height']}: {t['ms']:9.3f} ms  {t['mpix_per_s']:8.1f} Mpix/s  {t['cameras_per_s']:8d} cameras/s"
                      for t in entry["throughput"]), flush=True)
json.dump(report, open(os.path.join(ROOT, "out/cuda_parity.json"), "w"), indent=1)
print("WebGPU against the CPU:", report["webgpu_vs_cpu"])
