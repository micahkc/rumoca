import sys, os, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location("t", os.path.join(os.path.dirname(os.path.abspath(__file__)), "temporal.py"))
src = open(spec.origin).read().replace("\nmain()\n", "\n")
t = {"__file__": spec.origin}; exec(compile(src, spec.origin, "exec"), t)
scene = sys.argv[1]; rate = float(sys.argv[2])
big, _ = t["render"](scene, 1, start=63, size=(1280*4, 720*4), orbitRate=rate, jitterScale=0, blend=1, sigma=0.05)
ref = big.reshape(720, 4, 1280, 4, 3).mean(axis=(1, 3))
np.save(os.path.join(t["ROOT"], "out/ref.npy"), ref)
for spec_ in sys.argv[3:]:
    suffix, *kv = spec_.split(",")
    values = dict(x.split("=") for x in kv if x)
    img, ms = t["render"](scene + suffix, 64, orbitRate=rate, **values)
    print(f"{spec_:60s} {t['psnr'](img, ref):6.2f} dB {ms:.3f} ms", flush=True)
