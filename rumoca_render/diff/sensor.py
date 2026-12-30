"""The sensor camera's image error and its gradient, both from rumoca.

`Problem` holds a scene, an assumed camera pose and recorded pixels. `gradient` writes
models whose equations are `term[k] = RumocaRender.sensorLoss(...)` and asks
`rumoca sim --inspect objective-gradient --grad-mode adjoint` for the loss and its derivative
with respect to the camera's and the first box's displacement. Nothing here computes a pixel.
"""
import csv, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
def rumoca_checkout(root):
    """The rumoca checkout: $RUMOCA_SRC, else the folder holding this one, else `rumoca` beside it."""
    above = os.path.dirname(root)
    if os.environ.get("RUMOCA_SRC"):
        return os.environ["RUMOCA_SRC"]
    return above if os.path.isdir(os.path.join(above, "modelica", "packs")) else os.path.join(above, "rumoca")

RUMOCA_SRC = rumoca_checkout(ROOT)
RUMOCA = os.path.join(RUMOCA_SRC, "target/release/rumoca")
MSL = os.path.join(RUMOCA_SRC, "target/msl/ModelicaStandardLibrary-4.1.0/Modelica 4.1.0")
SOURCE = os.path.join(ROOT, "modelica/RumocaRender.mo")

def literal(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 0:
        return f"{float(a):.17g}"
    return "{" + ",".join(literal(r) for r in a) + "}"

def reference_scene():
    """The scene and camera of RumocaRender.SensorReference, from its simulation result."""
    path = os.path.join(ROOT, "out/sensor_reference.csv")
    rows = list(csv.reader(open(path, newline="")))
    value = dict(zip(rows[0], map(float, rows[-1])))
    def array(name):
        cells = {tuple(int(i) for i in m[1].split(",")): v for k, v in value.items()
                 if (m := re.fullmatch(re.escape(name) + r"\[([0-9, ]+)\]", k))}
        a = np.zeros(tuple(max(i[d] for i in cells) for d in range(len(next(iter(cells))))))
        for index, v in cells.items():
            a[tuple(i - 1 for i in index)] = v
        return a
    return dict(pose=array("scenePose"), fovY=1.0, spheres=array("sceneSpheres"), boxes=array("sceneBoxes"),
                planeHeight=0.0, range=50.0)

class Problem:
    """Recorded pixels of one image of a scene, and the camera pose the scene description assumes."""
    def __init__(self, scene, width, height, data, color_weight=0.0, outlier=0.3, chunk=24, workers=16):
        self.scene, self.width, self.height, self.data = scene, width, height, np.asarray(data, dtype=np.float64)
        self.outlier = outlier
        self.color_weight, self.chunk, self.workers, self.calls, self.seconds = color_weight, chunk, workers, 0, 0.0

    def model(self, name, camera, box, data):
        # One equation per pixel: the gradient's cost grows with the square of the pixel count
        # when one function call loops over all of them, and linearly this way.
        s = self.scene
        return (f"model {name}\n  parameter Real cameraDelta[6]={literal(camera)};\n  parameter Real boxDelta[6]={literal(box)};\n"
                f"  parameter Real data[{len(data)},6]={literal(data)};\n  Real term[{len(data)}];\n  Real loss;\nequation\n"
                f"  for k in 1:{len(data)} loop\n"
                f"    term[k]=RumocaRender.sensorLoss(cameraDelta,boxDelta,{literal(s['pose'])},data[k:k,:],{self.width},{self.height},{literal(s['fovY'])},"
                f"{literal(s['spheres'])},{literal(s['boxes'])},{literal(s['planeHeight'])},{literal(s['range'])},{literal(self.color_weight)},{literal(self.outlier)});\n"
                f"  end for;\n  loss=sum(term)/{len(data)};\nend {name};\n")

    def part(self, job):
        index, camera, box, data, tag = job
        name = f"SensorStep{tag}_{index}"
        path = os.path.join(HERE, "work", f"{name}.mo")
        open(path, "w").write(self.model(name, camera, box, data))
        out = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=1G", "-p", "MemorySwapMax=0",
                              RUMOCA, "sim", path, "--model", name, "--source-root", MSL, "--source-root", SOURCE,
                              "--inspect", "objective-gradient", "--objective", "loss", "--grad-mode", "adjoint",
                              "--wrt", "cameraDelta,boxDelta", "--format", "json"], capture_output=True, text=True)
        try:
            report = json.loads(out.stdout)
        except json.JSONDecodeError:
            raise RuntimeError("rumoca gradient failed:\n" + (out.stderr or out.stdout)[-3000:])
        if report.get("error"):
            raise RuntimeError(f"rumoca gradient error: {report['error']}")
        g = {p["name"]: p["gradient"] for p in report["parameters"]}
        return len(data) * np.array([g[f"{which}[{i}]"] for which in ("cameraDelta", "boxDelta") for i in range(1, 7)])

    def gradient(self, camera=np.zeros(6), box=np.zeros(6), tag="", data=None):
        """d loss / d cameraDelta and d loss / d boxDelta: rumoca's adjoint, pixels split over processes."""
        data = self.data if data is None else data
        jobs = [(i, camera, box, data[a:a + self.chunk], tag) for i, a in enumerate(range(0, len(data), self.chunk))]
        started = time.time()
        with ThreadPoolExecutor(self.workers) as pool:
            total = sum(pool.map(self.part, jobs)) / len(data)
        self.calls += 1
        self.seconds += time.time() - started
        return total[:6], total[6:]
