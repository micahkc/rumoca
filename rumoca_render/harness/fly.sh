#!/usr/bin/env bash
# Watch the Sport Cub fly over Purdue University Airport, its physics simulated as it is drawn.
#   harness/fly.sh                            a window; the keys are in the README
#   harness/fly.sh --size 2560x1440           a window of another size
#   harness/fly.sh --at 60 --frames 30 --out shot.png        no window: the frame 0.5 s after t = 60 s
#   harness/fly.sh --at 60 --frames 600 --out 'out/f_{}.png' no window: every frame, for a video
# Any --set NAME=VALUE changes a value of the scene (scenes/cub_airfield.frame.toml), e.g. --set view=4.
# Builds what is missing or out of date first: the trees, buildings, ground and aircraft, the kernels, the host.
cd "$(dirname "$0")/.." && . harness/env.sh
world=out/world/purdue_apron trees=out/world/trees aircraft=out/world/aircraft toml=scenes/purdue_apron.world.toml
newer() { local target=$1; shift; [ ! -f "$target" ] && return 0; for source in "$@"; do [ "$source" -nt "$target" ] && return 0; done; return 1; }
if [ ! -f $world/photo.npy ]; then python3 world/fetch.py $toml || exit 1; fi
# The tree and aircraft models; what stands on the patch (bare earth, trees, buildings) and what is parked
# on it; the buildings; the ground under them all.
if newer $trees/trees.json world/tree_mesh.py world/glb.py; then python3 world/tree_mesh.py || exit 1; fi
if newer $world/stand.json world/stand.py world/scenery.py $trees/trees.json $toml; then capped python3 world/stand.py $toml || exit 1; fi
if newer $aircraft/aircraft.json world/aircraft_mesh.py world/shapes.py world/glb.py; then python3 world/aircraft_mesh.py || exit 1; fi
if newer $world/parked.json world/parked.py $aircraft/aircraft.json $world/stand.json; then capped python3 world/parked.py $toml || exit 1; fi
if newer out/world/cars/cars.json world/car_mesh.py world/shapes.py world/glb.py; then python3 world/car_mesh.py || exit 1; fi
if newer $world/cars.json world/cars.py out/world/cars/cars.json $world/stand.json $world/parked.json; then capped python3 world/cars.py $toml || exit 1; fi
if newer $world/buildings.glb world/building_mesh.py world/glb.py $world/stand.json; then capped python3 world/building_mesh.py $toml || exit 1; fi
if newer $world/ground.glb world/ground_mesh.py world/glb.py world/scenery.py $world/stand.json $world/parked.json $world/cars.json; then capped python3 world/ground_mesh.py $toml || exit 1; fi
if newer out/world/cub/cub.glb world/cub_mesh.py world/shapes.py; then python3 world/cub_mesh.py || exit 1; fi
harness/kernels.sh RumocaOutdoor.FlightCamera RumocaOutdoor.SunView RumocaOutdoor.Daylight RumocaOutdoor.ShadowDepth \
  RumocaOutdoor.ShadowCover RumocaOutdoor.ShadowCoarser RumocaOutdoor.SunAt RumocaOutdoor.Exposure RumocaOutdoor.SunNear RumocaOutdoor.SunFar RumocaOutdoor.CasterVertex RumocaOutdoor.CasterDepth RumocaOutdoor.SceneVertex RumocaOutdoor.Surface RumocaOutdoor.Occlusion RumocaOutdoor.Shade RumocaOutdoor.Gather RumocaOutdoor.Spread RumocaOutdoor.Present \
  RumocaRender.MeshVertex RumocaRender.Reproject RumocaRender.TemporalResolve || exit 1
cargo build --release -q || exit 1
export RUMOCA RUMOCA_SRC MSL
case " $* " in *" --out "*|*" --raw "*) window=() ;; *) window=(--window) ;; esac
exec systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 ./target/release/rumoca-render --frame scenes/cub_airfield.frame.toml "${window[@]}" "$@"
