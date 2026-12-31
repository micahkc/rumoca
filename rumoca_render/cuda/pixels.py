"""A Modelica pixel kernel, compiled by the `cuda-pixel` target, run once per pixel on CUDA.

The target (`targets/cuda-pixel`, upstream's `cuda-ode` with pixel choices) generates a source
that evaluates one model instance per thread and an entry point that gives each thread its
pixel and its camera's inputs and writes the outputs into an image that stays in device
memory. This module compiles that source with NVRTC, narrows it to binary32 on request, and
keeps large input tables resident on the device.
"""
import ctypes, os, re, subprocess
import numpy as np
from device import Device, launch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def rumoca_checkout(root):
    """The rumoca checkout: $RUMOCA_SRC, else the folder holding this one, else `rumoca` beside it."""
    above = os.path.dirname(root)
    if os.environ.get("RUMOCA_SRC"):
        return os.environ["RUMOCA_SRC"]
    return above if os.path.isdir(os.path.join(above, "modelica", "packs")) else os.path.join(above, "rumoca")

RUMOCA_SRC = rumoca_checkout(ROOT)
RUMOCA = f"{RUMOCA_SRC}/target/release/rumoca"
MSL = f"{RUMOCA_SRC}/target/msl/ModelicaStandardLibrary-4.1.0/Modelica 4.1.0"
PER_PIXEL = ("row", "col", "width", "height")

def single_precision(source):
    """The generated double-precision source with every real a float.

    A text edit of the printed C: floating literals get an `f` suffix and `double` becomes
    `float`. Workspace offsets were laid out for doubles and stay valid, with slack.
    """
    literal = re.compile(r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")
    lines = []
    for line in source.split("\n"):
        if not line.lstrip().startswith("#") and '"' not in line:
            line = literal.sub(r"\1f", line)
        lines.append(line)
    text = "\n".join(lines)
    # Constants printed as 64-bit patterns are decoded as the doubles they are, then narrowed.
    decode = "{ double value; memcpy(&value, &bits, sizeof(value)); return value; }"
    assert text.count("rumoca_real64(uint64_t bits) " + decode) == 1, "the generated constant decoder changed"
    text = text.replace("rumoca_real64(uint64_t bits) " + decode,
                        "rumoca_real64(uint64_t bits) { rmc_binary64 value; memcpy(&value, &bits, sizeof(value)); return (float)value; }")
    return "typedef double rmc_binary64;\n#define double float\n" + text

PLACEHOLDERS = (4099, 4111, 4127, 4129, 4133, 4139, 4153, 4157)

def resident_tables(source, flat, head, tables, placeholder):
    """Read the named array inputs from device buffers shared by every lane, at their real sizes.

    The model was compiled with a placeholder row count per table. Three text edits follow:
    the refresh takes each table from a global pointer instead of from the lane's input row,
    and the placeholder counts (in bounds checks) become the real ones.
    `tables` is name -> (rows, columns) in declaration order; they are the last inputs.
    """
    offset = head
    assert not [k for k in re.findall(r"batch_p\[(\d+)\]", source) if int(k) >= head], "a table element is read as a scalar input"
    for name, (rows, columns) in tables.items():
        assert re.search(rf"= batch_p \+ {offset};", source), f"table {name} is not passed from input {offset}"
        source = re.sub(rf"= batch_p \+ {offset};", f"= rmc_table_{name};", source)
        offset += placeholder[name] * columns
    assert not [k for k in re.findall(r"= batch_p \+ (\d+);", source) if int(k) >= head], "an input past the head is not a table"
    for count, rows in {placeholder[name]: rows for name, (rows, columns) in tables.items()}.items():
        assert re.search(rf"\b{count}\b", source), f"no bound of {count} rows to resize"
        source = re.sub(rf"\b{count}\b", str(rows), source)
    return "".join(f"__device__ const double *rmc_table_{name};\n" for name in tables) + source

def sanitize(name):
    return re.sub(r"[^0-9A-Za-z_]", "_", name.replace("]", ""))

def capped(command):
    return subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p", "MemorySwapMax=0", *command],
                          capture_output=True, text=True)

class PixelKernel:
    """`model` of `source`, compiled for CUDA by the cuda-pixel target, with the slot table of its inputs and outputs.

    `tables` (name -> array of rows) are array inputs every lane reads from one device buffer;
    `dimensions` (table name -> parameter name) says which model parameter holds each table's row count.
    `stack=False` and `inline=False` restore the cuda-ode choices (a workspace per lane in device memory,
    functions kept out of line), to measure what they cost.
    """

    def __init__(self, device, source, model, work=None, roots=(), single=True, stack=True, inline=True, tables=None, dimensions=None,
                 parameters=None):
        self.device, self.model, self.single, self.stack = device, model, single, stack
        self.real = np.float32 if single else np.float64
        tables, dimensions, parameters = tables or {}, dimensions or {}, parameters or {}
        flat = model.replace(".", "_") + "".join(f"_{k}{v}" for k, v in parameters.items())
        work = work or os.path.join(ROOT, "out/cuda", flat)
        os.makedirs(work, exist_ok=True)
        roots = [f"{RUMOCA_SRC}/modelica/Rumoca", MSL, *roots]
        root_flags = [flag for root in roots for flag in ("--source-root", root)]
        assert set(dimensions) == set(tables), "every table needs the parameter that sizes it"
        counts = dict(zip(dict.fromkeys(dimensions.values()), PLACEHOLDERS))           # parameter -> placeholder row count
        for name, rows in tables.items():
            assert all(len(tables[other]) == len(rows) for other in tables if dimensions[other] == dimensions[name]), f"{name}: row count"
        if counts or parameters:
            # Tables are compiled at a placeholder size: the compiler's memory grows with an input's element count.
            # `parameters` are the model's other structural parameters (how many bodies, say), compiled as given.
            flat = f"{flat}_Resident" if counts else flat
            wrapper = os.path.join(work, f"{flat}.mo")
            open(wrapper, "w").write(f"model {flat} = {model}({','.join(f'{k}={v}' for k, v in {**counts, **parameters}.items())});\n")
            command = [RUMOCA, "compile", wrapper, "--model", flat, "--source-root", source, *root_flags]
        else:
            command = [RUMOCA, "compile", source, "--model", model, *root_flags]
        run = capped([*command, "--target", os.path.join(ROOT, "targets/cuda-pixel"), "-o", os.path.join(work, "cuda")])
        if run.returncode != 0:
            raise RuntimeError(re.sub(r"\x1b\[[0-9;]*m", "", run.stdout + run.stderr)[-3000:])
        generated = open(os.path.join(work, "cuda", f"{flat}_pixel.cu")).read()
        slots = [line.split() for line in open(os.path.join(work, "cuda", f"{flat}.slots")).read().splitlines() if line.strip()]
        self.inputs = {line[1]: int(line[2]) for line in slots if line[0] == "p"}
        self.outputs = {line[1]: int(line[2]) for line in slots if line[0] == "y"}
        self.p_count = next(int(line[1]) for line in slots if line[0] == "p_count")
        self.y_count = next(int(line[1]) for line in slots if line[0] == "y_count")
        self.workspace_bytes = int(re.search(r"_TYPED_WORKSPACE_BYTES \(\(size_t\)(\d+)\)", generated)[1])
        options = ["-DRUMOCA_OMIT_INITIALIZATION"] + ([] if stack else ["-DRMC_PIXEL_LANE_WORKSPACE"]) + ([] if inline else ["-DRMC_PIXEL_OUT_OF_LINE"])
        if tables:
            ordered = sorted(tables, key=lambda name: self.inputs[name])
            self.p_count = self.inputs[ordered[0]]         # the head: every input before the first table
            assert not [n for n, slot in self.inputs.items() if slot > self.p_count and n not in tables], "tables must be the last inputs"
            generated = resident_tables(generated, flat, self.p_count, {name: tables[name].shape for name in ordered},
                                        {name: counts[dimensions[name]] for name in tables})
            self.inputs = {name: slot for name, slot in self.inputs.items() if name not in tables}
            options.append(f"-DRMC_PIXEL_HEAD={self.p_count}")
        if single:
            generated = single_precision(generated)
        self.module = device.compile(generated, f"{flat}.cu", options)
        self.entry = self.module.function("rumoca_pixels")
        self.attach = self.module.function(f"{flat}_typed_workspace_attach")
        self.workspace = None
        self.lanes = 0
        self.resident = {}
        for name, rows in tables.items():
            self.resident[name] = device.upload(np.ascontiguousarray(rows, dtype=self.real))
            device.write(self.module.variable(f"rmc_table_{name}"), np.array([self.resident[name].value], dtype=np.uint64))

    def close(self):
        """Give back the device memory the tables hold. The kernel cannot render afterwards."""
        for pointer in self.resident.values():
            self.device.free(pointer)
        self.resident = {}

    def extent(self, slot, table, count):
        later = [other for other in table.values() if other > slot]
        return (min(later) if later else count) - slot

    def bind(self, values):
        """One row of inputs from named values; per-pixel inputs are filled on the device."""
        row = np.zeros(self.p_count)
        for name, value in values.items():
            slot = self.inputs[sanitize(name)]
            flat = np.asarray(value, dtype=np.float64).reshape(-1)
            assert flat.size == self.extent(slot, self.inputs, self.p_count), f"{name}: wrong size"
            row[slot:slot + flat.size] = flat
        return row

    def render(self, inputs, width, height, image=None, chunk=1 << 19, channels=None):
        """Evaluate every pixel of every camera row in `inputs`. Returns the device image pointer."""
        device = self.device
        inputs = np.ascontiguousarray(np.atleast_2d(inputs), dtype=self.real)
        cameras = inputs.shape[0]
        channels = channels or self.y_count
        total = cameras * width * height
        # A workspace per lane bounds how many lanes one launch may have; a stack workspace does not.
        lanes = total if self.stack else min(chunk, total)
        if self.lanes < lanes and not self.stack:
            # Typed functions keep their arrays in a per-lane workspace the host attaches once.
            self.workspace = device.alloc(lanes * self.workspace_bytes)
            self.lanes = lanes
            launch(self.attach, 1, [self.workspace], block=1)
        if image is None:
            image = device.alloc(total * channels * np.dtype(self.real).itemsize)
        table = device.upload(inputs)
        slot = lambda name: ctypes.c_int(self.inputs.get(name, -1))
        for first in range(0, total, lanes):
            count = min(lanes, total - first)
            launch(self.entry, count, [image, table, ctypes.c_uint64(0), ctypes.c_int(width), ctypes.c_int(height),
                                       ctypes.c_int(first), ctypes.c_int(count), ctypes.c_int(channels),
                                       slot("row"), slot("col"), slot("width"), slot("height")])
        self._table = table
        return image

    def read(self, image, cameras, width, height, channels=None):
        channels = channels or self.y_count
        self.device.wait()
        return self.device.download(image, np.empty((cameras, height, width, channels), dtype=self.real))
