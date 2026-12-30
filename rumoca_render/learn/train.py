#!/usr/bin/env python3
"""Train the learned temporal resolve with rumoca's own reverse-mode gradient.

record:  render scenes with the current weights, publish the resolve's per-pixel parts,
         and pair them with a 16-sample-per-pixel reference.
step:    write a Modelica model whose only equation is
             loss = RumocaRender.resolveLoss(w, data, clampWidth)
         and ask `rumoca sim --inspect objective-gradient --grad-mode adjoint` for d loss / d w.
         The network, the resolve and the loss are the same Modelica the GPU kernel is compiled from.
This script only moves numbers: it picks pixels, applies Adam, and writes weights.

Usage: train.py record|train|score ...   (see the bottom of the file)
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.path.join(ROOT, "target/release/rumoca-render")
def rumoca_checkout(root):
    """The rumoca checkout: $RUMOCA_SRC, else the folder holding this one, else `rumoca` beside it."""
    above = os.path.dirname(root)
    if os.environ.get("RUMOCA_SRC"):
        return os.environ["RUMOCA_SRC"]
    return above if os.path.isdir(os.path.join(above, "modelica", "packs")) else os.path.join(above, "rumoca")

RUMOCA_SRC = rumoca_checkout(ROOT)
RUMOCA = os.path.join(RUMOCA_SRC, "target/release/rumoca")
MSL = os.path.join(RUMOCA_SRC, "target/msl/ModelicaStandardLibrary-4.1.0/Modelica 4.1.0")
W, H, SS, P = 1280, 720, 4, 134
PARTS = ["pEstimate", "pHistory", "pMean", "pDeviation", "pFeaturesA", "pFeaturesB"]
CLAMP = 1.25

def weights_arg(w):
    return "weights=" + ",".join(f"{x:.7g}" for x in w)

def render(scene, frames, show, start=0, size=None, sets=()):
    raw = os.path.join(ROOT, f"out/learn_{os.getpid()}.f32")
    cmd = [BIN, "--frame", os.path.join(ROOT, f"scenes/{scene}.frame.toml"), "--kernels", os.path.join(ROOT, "out/kernels"),
           "--frames", str(frames), "--start-index", str(start), "--show", ",".join(show), "--raw", raw]
    if size:
        cmd += ["--size", f"{size[0]}x{size[1]}"]
    for s in sets:
        cmd += ["--set", s]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0 or "frame_ms" not in out.stdout:
        sys.exit(out.stderr[-2000:])
    stats = json.loads(out.stdout.strip().splitlines()[-1])
    images = {}
    for name in show:
        path = raw if len(show) == 1 else f"{raw}.{name}"
        images[name] = np.fromfile(path, dtype=np.float32).reshape(stats["height"], stats["width"], 4)
        os.remove(path)
    return images, stats["frame_ms"]

def shown(x):
    x = np.maximum(x, 0)
    return (x / (1 + x)) ** (1 / 2.2)

def psnr(a, b):
    return float(-10 * np.log10(np.mean((shown(a) - shown(b)) ** 2) + 1e-20))

_refs = {}
def reference(scene, rate, index):
    key = (scene, rate, index)
    if key not in _refs:
        path = os.path.join(ROOT, f"out/ref_{scene}_{rate}_{index}.npy")
        if not os.path.exists(path):
            big, _ = render(scene, 1, ["resolved"], start=index, size=(W * SS, H * SS),
                            sets=[f"orbitRate={rate}", "jitterScale=0", "blend=1", "blendMoving=1", "sigma=0.05"])
            np.save(path, big["resolved"][..., :3].reshape(H, SS, W, SS, 3).mean(axis=(1, 3)))
        _refs[key] = np.load(path)
    return _refs[key]

def record(cases, w, per_case, rng):
    """Rows of parts[21] + reference[3] for pixels of each (scene, suffix, rate, index)."""
    rows = []
    for scene, suffix, rate, index in cases:
        ref = reference(scene, rate, index)
        images, _ = render(f"{scene}{suffix}_learned", index + 1, ["resolved"] + PARTS,
                           sets=[f"orbitRate={rate}", weights_arg(w)])
        parts = np.concatenate([images["pEstimate"][..., :3], images["pHistory"][..., :3], images["pMean"][..., :3],
                                images["pDeviation"][..., :3], images["pFeaturesA"], images["pFeaturesB"],
                                images["pEstimate"][..., 3:4]], axis=-1).reshape(-1, 21)
        error = ((shown(images["resolved"][..., :3]) - shown(ref)) ** 2).mean(-1).reshape(-1)
        # Half the pixels anywhere, half where the current resolve is most wrong.
        uniform = rng.choice(W * H, per_case // 2, replace=False)
        hard = rng.choice(W * H, per_case - per_case // 2, replace=False, p=(error + 1e-9) / (error + 1e-9).sum())
        pick = np.concatenate([uniform, hard])
        rows.append(np.concatenate([parts[pick], ref.reshape(-1, 3)[pick]], axis=1))
    return np.concatenate(rows).astype(np.float64)

def literal(a):
    if a.ndim == 1:
        return "{" + ",".join(f"{x:.7g}" for x in a) + "}"
    return "{" + ",".join(literal(r) for r in a) + "}"

def gradient(w, batch, tag):
    """d loss / d w from rumoca's adjoint, for one batch of recorded pixels."""
    name = f"Step{tag}"
    path = os.path.join(HERE, "work", f"{name}.mo")
    with open(path, "w") as f:
        f.write(f"model {name}\n  parameter Real w[{P}]={literal(w)};\n  parameter Real data[{len(batch)},24]={literal(batch)};\n"
                f"  Real loss;\nequation\n  loss=RumocaRender.resolveLoss(w,data,{CLAMP});\nend {name};\n")
    out = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", RUMOCA, "sim", path, "--model", name,
                          "--source-root", MSL, "--source-root", os.path.join(ROOT, "modelica/RumocaRender.mo"),
                          "--inspect", "objective-gradient", "--objective", "loss", "--grad-mode", "adjoint", "--wrt", "w",
                          "--format", "json"], capture_output=True, text=True)
    try:
        report = json.loads(out.stdout)
    except json.JSONDecodeError:
        sys.exit("rumoca gradient failed:\n" + (out.stderr or out.stdout)[-2000:])
    if report.get("error"):
        sys.exit(f"rumoca gradient error: {report['error']}")
    g = np.array([p["gradient"] for p in report["parameters"] if p["name"].startswith("w[")])
    assert len(g) == P
    return g

def loss_numpy(w, data):
    """The loss, restated only to print progress; training never uses it."""
    x = data[:, 12:20]
    hidden = np.tanh(x @ w[:96].reshape(12, 8).T + w[96:108])
    o = hidden @ w[108:132].reshape(2, 12).T + w[132:134]
    rule = np.clip(data[:, 20], 0.001, 0.999)
    weight = 1 / (1 + (1 - rule) / rule * np.exp(-o[:, 0]))
    spread = CLAMP * np.exp(o[:, 1])[:, None] * data[:, 9:12] + 1e-4
    u = (data[:, 3:6] - data[:, 6:9]) / spread
    r = weight[:, None] * data[:, 0:3] + (1 - weight[:, None]) * (data[:, 6:9] + spread * u / (1 + u ** 8) ** 0.125)
    f = lambda v: (np.maximum(v, 0) / (1 + np.maximum(v, 0)) + 0.002) ** 0.45
    return float(np.mean((f(r) - f(data[:, 21:24])) ** 2))

def train(w, data, steps, rng, batch=384, workers=4, rate=float(os.environ.get("LEARN_RATE", "0.02")), log=None):
    m, v = np.zeros(P), np.zeros(P)
    for step in range(1, steps + 1):
        started = time.time()
        batches = [data[rng.choice(len(data), batch, replace=False)] for _ in range(workers)]
        with ThreadPoolExecutor(workers) as pool:
            grads = list(pool.map(lambda job: gradient(w, job[1], job[0]), enumerate(batches)))
        g = np.mean(grads, axis=0)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w = w - rate * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        if step % 5 == 0 or step == 1:
            line = f"step {step:4d}  loss {loss_numpy(w, data):.6f}  |g| {np.abs(g).max():.2e}  {time.time() - started:.1f} s/step"
            print(line, flush=True)
            if log:
                log.write(line + "\n"); log.flush()
    return w

def initial(rng):
    w = np.zeros(P)
    w[:96] = rng.normal(size=96) * 0.5      # first layer; the second starts at zero, so the net starts as the rule
    return w

TRAIN = [("harbor", s, r, i) for s in ("", "_67", "_50") for r, i in ((0.0, 40), (0.002, 63), (0.004, 47))]
TEST = [(scene, s, r, i) for scene in ("airfield", "harbor") for s in ("", "_67", "_50") for r, i in ((0.0, 63), (0.003, 55))]

def score(w, cases=TEST, label="learned"):
    rows = []
    for scene, suffix, rate, index in cases:
        ref = reference(scene, rate, index)
        rule, ms_rule = render(f"{scene}{suffix}", index + 1, ["resolved"], sets=[f"orbitRate={rate}"])
        ours, ms = render(f"{scene}{suffix}_learned", index + 1, ["resolved"], sets=[f"orbitRate={rate}", weights_arg(w)])
        rows.append(dict(scene=scene, scale=suffix or "_100", rate=rate, rule_db=round(psnr(rule["resolved"][..., :3], ref), 2),
                         learned_db=round(psnr(ours["resolved"][..., :3], ref), 2), rule_ms=ms_rule, learned_ms=ms))
        r = rows[-1]
        print(f"{scene:9s}{r['scale']:5s} rate {rate:<6} rule {r['rule_db']:6.2f} dB   {label} {r['learned_db']:6.2f} dB   "
              f"{r['learned_db'] - r['rule_db']:+.2f}", flush=True)
    return rows

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "work"), exist_ok=True)
    rng = np.random.default_rng(1)
    rounds, steps = int(sys.argv[1]), int(sys.argv[2])
    wpath = os.path.join(HERE, "weights.txt")
    w = np.loadtxt(wpath) if os.path.exists(wpath) and "--resume" in sys.argv else initial(rng)
    log = open(os.path.join(HERE, "train.log"), "a")
    pool = None
    for r in range(rounds):
        # Each round records pixels under the current weights, so the network sees its own history.
        fresh = record(TRAIN, w, 6000, rng)
        pool = fresh if pool is None else np.concatenate([pool[rng.choice(len(pool), len(pool) // 2, replace=False)], fresh])
        print(f"round {r + 1}: {len(pool)} pixels, loss {loss_numpy(w, pool):.6f}", flush=True)
        log.write(f"round {r + 1}: {len(pool)} pixels\n")
        w = train(w, pool, steps, rng, log=log)
        np.savetxt(wpath, w)
        json.dump(score(w), open(os.path.join(HERE, f"score_round{r + 1}.json"), "w"), indent=1)
