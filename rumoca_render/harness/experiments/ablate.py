#!/usr/bin/env python3
"""Time the generated kernel with parts removed or rewritten, to see where a frame goes."""
import json, re, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parents[2]
s = (root / "out/kernel/RumocaRender_FramePixel.wgsl").read_text()

def drop(t, fn):
    pat = re.compile(r"\{ (?:var t\d+_v[^;]*; let t\d+ = &t\d+_v; )*let status = " + re.escape(fn) + r"\(.*?\); if \(status != 0\) \{ return status; \} \}")
    n = len(pat.findall(t))
    if n != 1: sys.exit(f"{fn}: {n} call sites")
    return pat.sub("{ }", t)

variants = {
    "full": s,
    "no call from refresh": s.replace("if (ok) {", "if (ok && u.time < -1.0) {"),
    "no main loop": drop(s, "rmc_pure_0_region_41_fold"),
    "no shadow loop": drop(s, "rmc_pure_0_region_36_fold"),
    "no loops": drop(drop(s, "rmc_pure_0_region_41_fold"), "rmc_pure_0_region_36_fold"),
    "no status plumbing": re.sub(r"let status = (rmc_pure_[A-Za-z0-9_]+\(.*?\)); if \(status != 0\) \{ return status; \}", r"_ = \1;", s),
    "no one-iteration loops": s.replace("for (var k = 0u; k < 1u; k++) {", "{ let k = 0u;"),
    "no early-exit flag": s.replace(" && !done;", ";"),
}
for extra in sys.argv[1:]:
    variants[Path(extra).stem] = Path(extra).read_text()
for name, text in variants.items():
    path = root / "out/ablate.wgsl"; path.write_text(text)
    run = subprocess.run([root / "target/release/rumoca-render", "--kernel", path, "--scene", root / "out/scene.json",
                          "--size", "1920x1080", "--frames", "100"], capture_output=True, text=True)
    if run.returncode: print(f"{name:26s} FAILED {run.stderr.strip()[:300]}"); continue
    print(f"{name:26s} {json.loads(run.stdout)['frame_ms']:7.2f} ms")
