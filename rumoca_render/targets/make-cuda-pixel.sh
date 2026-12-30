#!/usr/bin/env bash
# Assemble the cuda-pixel target from upstream's cuda-ode templates.
#
# The typed-function printer and the refresh are upstream's, so this target follows the
# compiler it is used with. What differs suits a kernel that runs once per pixel:
#   - functions may be inlined (cuda-ode keeps them out of line to bound a large model's code),
#   - a thread keeps its typed workspace on its own stack (cuda-ode keeps one per lane in device memory),
#   - an entry point `rumoca_pixels` runs the refresh for every pixel of every camera,
#   - `<model>.slots` names the input and output slots.
# -DRMC_PIXEL_OUT_OF_LINE and -DRMC_PIXEL_LANE_WORKSPACE restore upstream's two choices, for comparison.
set -euo pipefail
cd "$(dirname "$0")/.." && . harness/env.sh
src="$RUMOCA_SRC/crates/rumoca-phase-codegen/src/templates/cuda-ode"
dst=targets/cuda-pixel
rm -rf "$dst" && mkdir -p "$dst"
cp -r "$src"/*.jinja "$src"/batch "$dst"/
python3 - "$src" "$dst" <<'PY'
import re, sys
src, dst = sys.argv[1], sys.argv[2]
path = f"{dst}/model_ode.cu.jinja"
text = open(path).read()
def once(old, new):
    global text
    assert text.count(old) == 1, f"upstream cuda-ode template changed shape near: {old[:60]}"
    text = text.replace(old, new)
once("#define RMC_NOINLINE __noinline__", "#ifdef RMC_PIXEL_OUT_OF_LINE\n#define RMC_NOINLINE __noinline__\n#else\n#define RMC_NOINLINE\n#endif")
once("#define RMC_TYPED_LANE_FRAME(index) const RmcTypedLane __typed_lane = rmc_typed_lane(index); (void)__typed_lane;",
     "#ifdef RMC_PIXEL_LANE_WORKSPACE\n"
     "#define RMC_TYPED_LANE_FRAME(index) const RmcTypedLane __typed_lane = rmc_typed_lane(index); (void)__typed_lane;\n"
     "#else\n"
     "#define RMC_TYPED_LANE_FRAME(index) unsigned char __stack_workspace[{{ lane_name | upper }}_TYPED_WORKSPACE_BYTES]; "
     "const RmcTypedLane __typed_lane = { __stack_workspace }; (void)__typed_lane;\n"
     "#endif")
assert "__device__ __noinline__" in text
text = text.replace("__device__ __noinline__", "__device__ RMC_PIXEL_CALL")
text = ("#ifdef RMC_PIXEL_OUT_OF_LINE\n#define RMC_PIXEL_CALL __noinline__\n#else\n#define RMC_PIXEL_CALL\n#endif\n"
        + text + open("targets/cuda-entry.jinja").read())
open(f"{dst}/pixel.cu.jinja", "w").write(text)
import os
os.remove(path)        # the name model_ode.cu.jinja belongs to upstream's built-in copy
# The partials stay byte-identical to upstream: rumoca resolves their names to its built-in copies.
toml = open(f"{src}/target.toml").read()
def swap(pattern, new):
    global toml
    toml, n = re.subn(pattern, new, toml, count=1, flags=re.S)
    assert n == 1, f"upstream cuda-ode target.toml changed shape near: {pattern}"
swap(r'name = "cuda-ode"', 'name = "cuda-pixel"')
swap(r'description = "[^"]*"', 'description = "A stateless Modelica kernel as CUDA C, run once per pixel of every camera"')
swap(r'completion_message = """.*?"""\n', "")
swap(r'path = "\{\{ model_name \}\}_ode.cu"\ntemplate = "model_ode.cu.jinja"\nshared_as = "cuda-model-ode.cu.jinja"\n',
     'path = "{{ model_name }}_pixel.cu"\ntemplate = "pixel.cu.jinja"\n')
toml += '\n[[files]]\npath = "{{ model_name }}.slots"\ntemplate = "slots.jinja"\n'
open(f"{dst}/target.toml", "w").write(toml)
PY
cp targets/cuda-slots.jinja "$dst/slots.jinja"
echo "assembled $dst from $(git -C "$RUMOCA_SRC" rev-parse --short HEAD)"
