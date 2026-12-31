#!/usr/bin/env bash
# Look at the airfield from anywhere, with no flight running: a still picture of a place.
#   harness/look.sh EAST NORTH UP AZIMUTH ELEVATION DISTANCE out.png [--size WxH] [--set NAME=VALUE ...]
# The eye stands DISTANCE metres from the point (EAST, NORTH, UP), AZIMUTH radians round from east
# and ELEVATION radians above it, looking at the point. Uses what harness/fly.sh last built.
cd "$(dirname "$0")/.." && . harness/env.sh
[ $# -ge 7 ] || { sed -n 2,5p "$0"; exit 1; }
[ -f out/world/purdue_apron/ground.glb ] || { echo "run harness/fly.sh once first: it builds the scene"; exit 1; }
east=$1 north=$2 up=$3 azimuth=$4 elevation=$5 distance=$6 out=$7; shift 7
# The flight's frame without its world: nothing flies, and the camera circles a fixed point.
python3 - <<PY || exit 1
s = open("scenes/cub_airfield.frame.toml").read()
a, b = s.index("[world]\n"), s.index("[[draw]]")
open("scenes/.look.frame.toml", "w").write(s[:a] + s[b:])
PY
export RUMOCA RUMOCA_SRC MSL
capped ./target/release/rumoca-render --frame scenes/.look.frame.toml --frames 40 --set view=1 \
  --set aircraft=$east,$north,$up,1,0,0,0 --set orbit=$azimuth,$elevation,$distance --out "$out" "$@"
