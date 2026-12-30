# Paths shared by the harness scripts.
# The rumoca checkout: $RUMOCA_SRC, else the folder holding this one, else `rumoca` beside it.
render_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${RUMOCA_SRC:-}" ]; then
  if [ -d "$render_root/../modelica/packs" ]; then RUMOCA_SRC="$(cd "$render_root/.." && pwd)"
  else RUMOCA_SRC="$(cd "$render_root/../rumoca" && pwd)"; fi
fi
export RUMOCA_SRC
export RUMOCA="$RUMOCA_SRC/target/release/rumoca"
export MSL="$RUMOCA_SRC/target/msl/ModelicaStandardLibrary-4.1.0/Modelica 4.1.0"
export WGSL_PIXEL="$render_root/targets/wgsl-pixel"
# Heavy compiler runs are memory-capped; an uncapped run has taken this machine down before.
capped() { systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 "$@"; }
