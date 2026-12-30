#!/usr/bin/env bash
# Write the scene manifests from the templates in scenes/ (mesh paths point into the rumoca checkout):
# scenes/NAME.frame.toml renders at full size, scenes/NAME_SCALE.frame.toml at a fraction;
# a _learned suffix selects the learned resolve.
cd "$(dirname "$0")/.." && . harness/env.sh
P="$RUMOCA_SRC/modelica/packs/RumPakStd" python3 - <<'PY'
import os
P = os.environ["P"]
templates = {"": open("scenes/deferred.template.toml").read(), "_learned": open("scenes/learned.template.toml").read()}
# The learned resolve without the six targets that publish its parts for training.
lean = templates["_learned"]
for part in ("pEstimate", "pHistory", "pMean", "pDeviation", "pFeaturesA", "pFeaturesB"):
    lean = lean.replace(f'[target.{part}]\nformat = "rgba32float"\n', "")
    lean = "\n".join(line for line in lean.split("\n") if not line.startswith(f"{part} = "))
templates["_lean"] = lean
f16 = f'{P}/Entities/F16/Resources/Visualization/F16.glb'
farm = f'{P}/Worlds/Farm/Resources/Visualization/Farm.glb'
def draw(mesh, pose=None):
    return f'[[draw]]\nmesh = "{mesh}"\n' + (f'pose = {pose}\n' if pose else '')
scenes = {
    "f16_deferred": ("[0.0, 0.0, 0.5]", "[0.9, 0.35, 22.0]", 0.1, 5000.0, draw(f16)),
    "harbor": ("[0.0, 0.0, 2.0]", "[0.9, 0.28, 150.0]", 0.5, 5000.0,
               draw(f'{P}/Worlds/Ocean/Resources/Visualization/harbor.glb')),
    "farm": ("[-150.0, 150.0, 5.0]", "[2.2, 0.22, 260.0]", 0.5, 8000.0, draw(farm)),
    # Farm world with six aircraft over it: 1.0 M triangles.
    "airfield": ("[-150.0, 150.0, 8.0]", "[2.2, 0.20, 120.0]", 0.5, 8000.0, draw(farm) + "".join(
        draw(f16, [-190.0 + 18 * i, 120.0 + 30 * (i % 2), 12.0 + 6 * i, 0.9659, 0.0, 0.0, 0.2588]) for i in range(6))),
}
# Worlds whose entities come from a model's Render system: a pose trace, and an asset per mesh id.
import json, struct
def link_nodes(path, count):
    """Names of the first `count` nodes below the root that carry no mesh: the body frames, in body order."""
    data = open(path, "rb").read()
    nodes = json.loads(data[20:20 + struct.unpack("<I", data[12:16])[0]])["nodes"]
    return [node["name"] for node in nodes[1:] if "mesh" not in node][:count]
g1 = f'{P}/Entities/UnitreeG1/Resources/Visualization/UnitreeG1.glb'
def world(trace, repeat):
    return (f'[world]\ntrace = "../out/traces/{trace}.csv"\nrender = "render"\nrepeat = {str(repeat).lower()}\n'
            f'[world.mesh.1]\nfile = "{g1}"\naxes = "z-up"\nlinks = {json.dumps(link_nodes(g1, 30))}\n'
            f'[world.mesh.2]\nfile = "{f16}"\n')
# The robot circles a point on the flat field; harness/trace.sh writes the traces.
scenes["g1_march"] = ("[-140.0, 150.0, -0.6]", "[0.6, 0.16, 7.5]", 0.1, 8000.0, draw(farm) + world("G1March", True))
scenes["g1_fall"] = ("[-139.4, 150.0, -0.8]", "[1.3, 0.2, 4.5]", 0.1, 8000.0, draw(farm) + world("G1Exercise", False))
# The first scene: one forward pass over the aircraft.
open("scenes/f16.frame.toml", "w").write(open("scenes/f16.template.toml").read().replace("@F16@", f16))
for name, (target, orbit, near, far, draws) in scenes.items():
    for scale, x, kind, suffix, template in ((s, x, kind, x + kind, t) for s, x in ((1.0, ""), (0.6667, "_67"), (0.5, "_50")) for kind, t in templates.items()):
        text = (template.replace("@TARGET@", target).replace("@ORBIT@", orbit).replace("@NEAR@", str(near))
                .replace("@FAR@", str(far)).replace("@SCALE@", str(scale)).replace("@DRAWS@", draws))
        open(f"scenes/{name}{suffix}.frame.toml", "w").write(text)
        if name.startswith("g1_") and kind == "":
            # The same frame as a renderer that takes the world for static would draw it: for comparison only.
            assumed = text.replace('moved = "texel.gMoved.rgb"', "moved = 0.0").replace("sameSurface = 0.05", "sameSurface = 1e9")
            open(f"scenes/{name}{x}_assumed_static.frame.toml", "w").write(assumed)
PY
