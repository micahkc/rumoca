#!/usr/bin/env python3
"""rumoca's reverse-mode gradient through the triangle ray kernel, against central differences.

The loss is a depth and color error of a few pixels of the small triangle scene as a function of
the camera's displacement. The gradient goes through the bounding-hierarchy walk, the triangle
test, texture lookup, shading and the shadow ray. Central differences come from `rumoca sim`
of the same model, so nothing here restates the kernel.
"""
import csv, json, os, subprocess, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cuda"))
sys.path.insert(0, os.path.join(ROOT, "diff"))
import triangles
from sensor import literal, RUMOCA, MSL

tables = triangles.small().tables()
POSE = [-3.2, -1.6, 1.6, 0.9484, 0.0733, 0.1716, 0.2562]
PIXELS = [(12, 16), (14, 10), (18, 20), (9, 14)]          # the ball, the floor, the floor in shadow, the block
WORK = os.path.join(ROOT, "diff/work")
os.makedirs(WORK, exist_ok=True)

def model(name, delta):
    lines = [f"model {name}"]
    lines += [f"  parameter Real {n}[{r.shape[0]},{r.shape[1]}]={literal(r)};" for n, r in tables.items()]
    lines += [f"  parameter Real cameraDelta[6]={literal(delta)};", f"  Real term[{len(PIXELS)}];", "  Real loss;", "protected",
              f"  Real seen[{len(PIXELS)},10];", "equation"]
    for k, (row, col) in enumerate(PIXELS, 1):
        lines += [f"  seen[{k},:]=RumocaRays.meshSensorPixel({row},{col},32,24,RumocaRender.movedPose({literal(POSE)},cameraDelta),1.0,"
                  "nodes,triangles,attributes,materials,texels,{0.36,-0.48,0.80},{3.2,3.0,2.7},100.0);",
                  f"  term[{k}]=(seen[{k},1]-3.0)^2+seen[{k},3:5]*seen[{k},3:5];"]
    lines += [f"  loss=sum(term)/{len(PIXELS)};", f"end {name};"]
    return "\n".join(lines) + "\n"

def run(name, delta, extra):
    path = os.path.join(WORK, f"{name}.mo")
    open(path, "w").write(model(name, delta))
    roots = [flag for file in ("RumocaRays.mo", "RumocaRender.mo", "RumocaSensors.mo") for flag in ("--source-root", os.path.join(ROOT, "modelica", file))]
    return subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=4G", "-p", "MemorySwapMax=0", RUMOCA, "sim", path,
                           "--model", name, "--source-root", MSL, *roots, *extra], capture_output=True, text=True)

def value(delta, tag):
    out = os.path.join(WORK, f"mesh_value_{tag}.csv")
    done = run(f"MeshValue{tag}", delta, ["--t-end", "0.1", "--dt", "0.1", "-o", out])
    rows = list(csv.reader(open(out, newline="")))
    return float(rows[-1][rows[0].index("loss")])

at = np.array([0.02, -0.01, 0.015, 0.01, -0.005, 0.008])
started = time.time()
done = run("MeshGradient", at, ["--inspect", "objective-gradient", "--objective", "loss", "--grad-mode", "adjoint", "--wrt", "cameraDelta", "--format", "json"])
seconds = time.time() - started
report = json.loads(done.stdout)
if report.get("error"):
    sys.exit(report["error"])
named = {p["name"]: p["gradient"] for p in report["parameters"]}
gradient = np.array([named[f"cameraDelta[{i}]"] for i in range(1, 7)])
h = 1e-6
central = []
for i in range(6):
    e = np.zeros(6); e[i] = h
    central.append((value(at + e, "Up") - value(at - e, "Down")) / (2 * h))
central = np.array(central)
result = dict(pixels=len(PIXELS), triangles=len(tables["triangles"]) - triangles.LEAF, nodes=len(tables["nodes"]), gradient_seconds=round(seconds, 1),
              rumoca=gradient.tolist(), central_differences=central.tolist(),
              largest_difference_relative_to_largest_component=float(np.abs(gradient - central).max() / np.abs(central).max()))
json.dump(result, open(os.path.join(ROOT, "out/mesh_gradient.json"), "w"), indent=1)
print(json.dumps(result, indent=1))
