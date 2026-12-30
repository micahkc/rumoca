"""The triangle camera's image error and its gradient with respect to the camera's pose.

The value comes from images of the whole scene, rendered by the `MeshSensorTrace` kernel on
CUDA. The gradient comes from rumoca's adjoint of the same Modelica function,
`RumocaRays.meshSensorPixel`, called once per pixel on a scene of two triangles: the one the
pixel saw and, where the surface is in shadow, one that hides the sun. The kernel reports
both rows. Where a small change of pose does not change which triangle a pixel sees, that
derivative is the whole scene's derivative, and its cost does not depend on the scene's size.
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "cuda"))
from pixels import PixelKernel
from sensor import literal, RUMOCA, MSL

SOURCES = [os.path.join(ROOT, "modelica", name) for name in ("RumocaRays.mo", "RumocaRender.mo", "RumocaSensors.mo")]
DIMENSIONS = dict(nodes="nNodes", triangles="nTriangles", attributes="nTriangles", materials="nMaterials", texels="nTexels")

def product(a, b):
    return np.array([a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3], a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
                     a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1], a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]])

def moved(pose, delta):
    """RumocaRender.movedPose, restated only to hand the kernel a pose. The gradient check would show a mismatch."""
    pose, delta = np.asarray(pose, dtype=np.float64), np.asarray(delta, dtype=np.float64)
    angle = np.sqrt(delta[3:] @ delta[3:] + 1e-24)
    q = product(np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) / angle * delta[3:]]), pose[3:])
    return np.concatenate([pose[:3] + delta[:3], q / np.linalg.norm(q)])

class Camera:
    """One camera over a triangle scene: images from CUDA in binary64, gradients from rumoca."""
    def __init__(self, device, scene, pose, width, height, fovY, sun, sun_radiance, reach, color_weight=1.0, outlier=0.3, chunk=4, workers=16,
                 baseline=None):
        self.device, self.tables, self.pose = device, scene.tables(), np.asarray(pose, dtype=np.float64)
        self.width, self.height, self.fovY, self.sun, self.sun_radiance, self.reach = width, height, fovY, sun, sun_radiance, reach
        self.color_weight, self.outlier, self.chunk, self.workers = color_weight, outlier, chunk, workers
        # With a baseline the depth error is in disparity, the pixels a stereo pair of that baseline would measure:
        # focal * baseline * (1/depth - 1/recorded). Without one it is in metres.
        self.disparity = None if baseline is None else (height / 2) / np.tan(fovY / 2) * baseline
        self.kernel = PixelKernel(device, SOURCES[0], "RumocaRays.MeshSensorTrace", roots=SOURCES[1:], single=False,
                                  tables=self.tables, dimensions=DIMENSIONS)
        o = self.kernel.outputs
        self.order = [o["depth"], o["id"], o["rgb"], o["rgb"] + 1, o["rgb"] + 2, o["triangle"], o["occluder"], o["coordinate"], o["coordinate"] + 1]
        self.calls, self.seconds = 0, 0.0

    def image(self, delta=np.zeros(6)):
        """Per pixel: depth, material row, rgb, triangle row, occluder row, texture coordinate."""
        row = self.kernel.bind(dict(pose=moved(self.pose, delta), fovY=self.fovY, range=self.reach, sunDirection=self.sun,
                                    sunRadiance=self.sun_radiance, farthest=1e9, well=1e9, exposure=1.0))
        buffer = self.kernel.render(row, self.width, self.height)
        out = self.kernel.read(buffer, 1, self.width, self.height)[0][..., self.order].astype(np.float64)
        self.device.free(buffer)
        return out

    def terms(self, seen, data):
        """Each recorded pixel's error: bounded squared depth error where both have a return, plus the color error."""
        both = (seen[:, 0] > 0) & (data[:, 2] > 0)
        if self.disparity is None:
            e2 = (seen[:, 0] - data[:, 2]) ** 2
        else:
            e2 = (self.disparity * (1 / np.where(both, seen[:, 0], 1.0) - 1 / np.where(both, data[:, 2], 1.0))) ** 2
        return both * e2 / (1 + e2 / self.outlier ** 2) + self.color_weight * ((seen[:, 2:5] - data[:, 3:6]) ** 2).sum(1), both

    def loss(self, delta, data):
        """`data` rows: row, col (one-based), depth, rgb."""
        seen = self.image(delta)[data[:, 0].astype(int) - 1, data[:, 1].astype(int) - 1]
        return float(self.terms(seen, data)[0].mean()), seen

    def local(self, seen):
        """The scene one pixel's gradient needs: its triangle, the triangle shading it, and the four texels around its texture coordinate."""
        t = self.tables
        nodes = np.zeros((1, 20))
        nodes[0, :3], nodes[0, 3:6], nodes[0, 6] = -1e12, 1e12, 1          # one leaf that every ray enters
        triangles, attributes = np.zeros((4, 9)), np.zeros((4, 19))
        material, texels = np.array([[1, 1, 1, -1, 1, 1, 1, 0.0]]), np.ones((4, 3))
        rows = [int(r) for r in (seen[5], seen[6]) if r > 0.5]
        nodes[0, 7] = len(rows)
        for place, r in enumerate(rows):
            triangles[place], attributes[place] = t["triangles"][r - 1], t["attributes"][r - 1]
            attributes[place, 15] = 1
        if seen[5] > 0.5:
            material = t["materials"][int(t["attributes"][int(seen[5]) - 1, 15]) - 1][None].copy()
            if material[0, 3] >= 0:
                base, wide, high = int(material[0, 3]), int(material[0, 4]), int(material[0, 5])
                # sampleTexture reads the texels at floor(x), floor(x)+1 with x = (u - floor(u)) * width - 0.5, wrapped.
                # The same four, as a 2 x 2 image, with the coordinate mapped so the weights are unchanged.
                for axis, size in ((0, wide), (1, high)):
                    whole = np.floor(seen[7 + axis])
                    cell = np.floor((seen[7 + axis] - whole) * size - 0.5)
                    attributes[0, [9 + axis, 11 + axis, 13 + axis]] = (attributes[0, [9 + axis, 11 + axis, 13 + axis]] * size - (whole * size + cell)) / 2
                    if axis == 0:
                        columns = [int(cell) % size, int(cell + 1) % size]
                    else:
                        lines = [int(cell) % size, int(cell + 1) % size]
                texels = np.array([t["texels"][base + y * wide + x] for y in lines for x in columns])
                material[0, 3:6] = (0, 2, 2)
        return nodes, triangles, attributes, material, texels

    def model(self, name, delta, data, seen, both):
        # A few pixels per model: rumoca's time for the gradient grows faster than the number of
        # these equations (4 pixels 1.2 s, 12 pixels 14 s), so many small models cost less than one large.
        lines = [f"model {name}", f"  parameter Real cameraDelta[6]={literal(delta)};", f"  Real term[{len(data)}];", "  Real loss;",
                 "protected", f"  Real seen[{len(data)},10];", "equation"]
        for k in range(len(data)):
            scene = ",".join(literal(table) for table in self.local(seen[k]))
            if not both[k]:
                e = "0"
            elif self.disparity is None:
                e = f"(seen[{k + 1},1]-({literal(data[k, 2])}))"
            else:
                e = f"({literal(self.disparity)}*(1/seen[{k + 1},1]-{literal(1 / data[k, 2])}))"
            color = "+".join(f"(seen[{k + 1},{3 + c}]-({literal(data[k, 3 + c])}))^2" for c in range(3))
            lines += [f"  seen[{k + 1},:]=RumocaRays.meshSensorPixel({literal(data[k, 0])},{literal(data[k, 1])},{self.width},{self.height},"
                      f"RumocaRender.movedPose({literal(self.pose)},cameraDelta),{literal(self.fovY)},{scene},"
                      f"{literal(self.sun)},{literal(self.sun_radiance)},{literal(self.reach)});",
                      f"  term[{k + 1}]={e}^2/(1+{e}^2/{literal(self.outlier)}^2)+{literal(self.color_weight)}*({color});"]
        lines += [f"  loss=sum(term)/{len(data)};", f"end {name};"]
        return "\n".join(lines) + "\n"

    def part(self, job):
        index, delta, data, seen, both, tag = job
        name = f"MeshStep{tag}_{index}"
        path = os.path.join(HERE, "work", f"{name}.mo")
        open(path, "w").write(self.model(name, delta, data, seen, both))
        roots = [flag for source in SOURCES for flag in ("--source-root", source)]
        out = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=1G", "-p", "MemorySwapMax=0",
                              RUMOCA, "sim", path, "--model", name, "--source-root", MSL, *roots,
                              "--inspect", "objective-gradient", "--objective", "loss", "--grad-mode", "adjoint",
                              "--wrt", "cameraDelta", "--format", "json"], capture_output=True, text=True)
        try:
            report = json.loads(out.stdout)
        except json.JSONDecodeError:
            raise RuntimeError("rumoca gradient failed:\n" + (out.stderr or out.stdout)[-3000:])
        if report.get("error"):
            raise RuntimeError(f"rumoca gradient error: {report['error']}")
        g = {p["name"]: p["gradient"] for p in report["parameters"]}
        return len(data) * np.array([g[f"cameraDelta[{i}]"] for i in range(1, 7)])

    def gradient(self, delta, data, tag=""):
        """The loss and d loss / d cameraDelta at `delta`. One CUDA image tells each pixel's triangles; rumoca differentiates."""
        started = time.time()
        value, seen = self.loss(delta, data)
        both = self.terms(seen, data)[1]
        os.makedirs(os.path.join(HERE, "work"), exist_ok=True)
        jobs = [(i, delta, data[a:a + self.chunk], seen[a:a + self.chunk], both[a:a + self.chunk], tag)
                for i, a in enumerate(range(0, len(data), self.chunk))]
        with ThreadPoolExecutor(self.workers) as pool:
            total = sum(pool.map(self.part, jobs)) / len(data)
        self.calls += 1
        self.seconds += time.time() - started
        return value, total
