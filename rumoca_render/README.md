# rumoca-render

A thin GPU host for rendering kernels written in Modelica and compiled by rumoca.
No game engine. The host opens a device, binds named inputs, dispatches the compiled
kernel once per pixel, and presents or reads back the image. It contains no shading.

Phases 0 to 3 of `PLAN.md`, the first step of Phase 5, and from
its section 13 stage A (worlds a model publishes, moving bodies) and the first half of stage B
(the same kernels as batched sensor cameras on CUDA). Built against rumoca main `ac883e750`
(v0.12.0 and three commits), moved there from `ce473b156` on 2027-01-01; the section "On upstream main"
says what that took.
Also: sensor cameras over triangle scenes with gradients, and a fixed-wing flight over surveyed
ground recorded for SLAM testing (the last two sections before the findings).

## Run

    harness/run.sh                       # build, compile kernel, parity check, throughput, probes
    target/release/rumoca-render --kernel out/kernel/RumocaRender_FramePixel.wgsl \
        --scene out/scene.json --size 1280x720 --window

The scripts need a rumoca checkout with a release build (`target/release/rumoca`) and the MSL it
downloads (`target/msl`). They take it from `RUMOCA_SRC`, else from the folder holding this one,
else from `rumoca` beside it (`harness/env.sh`). Compiler runs are memory-capped there. Images,
traces, compiled kernels and the scene manifests that `harness/scenes.sh` writes are not kept in git.

Whole frames (meshes, several passes) are described by a manifest:

    harness/kernels.sh RumocaRender.TemporalCamera RumocaRender.MeshVertex RumocaRender.GBufferSurface \
        RumocaRender.DeferredShade RumocaRender.Reproject RumocaRender.TemporalResolve \
        RumocaRender.LearnedResolve RumocaRender.Display     # Modelica -> out/kernels/*.wgsl
    harness/scenes.sh                                        # writes scenes/*.frame.toml
    target/release/rumoca-render --frame scenes/airfield_50.frame.toml --window   # drag to orbit, wheel to zoom
    target/release/rumoca-render --frame scenes/harbor.frame.toml --frames 300 --out out/harbor.png
    harness/temporal.py harbor                               # quality against a supersampled reference
    learn/train.py 3 80                                      # train the learned resolve (rumoca adjoint)

A world whose bodies move comes from a model that has a `Rumoca.Simulation.Systems.Render`:

    harness/trace.sh RumocaScenes.G1March 10                 # rumoca sim -> out/traces/G1March.csv
    target/release/rumoca-render --frame scenes/g1_march.frame.toml --window
    harness/motion.py g1_march                               # quality near moving bodies
    harness/compare_motion.py g1_march 90 690 400 112        # crops: assumed static, resolved, reference

Sensor cameras on CUDA need only the NVIDIA driver and the `nvidia-cuda-nvrtc-cu12` Python package:

    targets/make-cuda-pixel.sh                               # assemble the cuda-pixel target from upstream's cuda-ode
    harness/cuda_parity.py                                   # one kernel on CUDA, WebGPU and the CPU
    harness/cuda_sensor.py                                   # depth, id and color for thousands of worlds
    harness/cuda_mesh.py                                     # rays over triangle scenes: CPU parity, rasterizer parity, batches
    harness/cuda_bodies.py                                   # moving bodies as meshes: the G1's links from its pose trace
    harness/sensor_models.py                                 # lens distortion against OpenCV, rolling shutter against still images

Differentiable cameras and sequences for SLAM (the gradient runs start 16 `rumoca sim` processes):

    harness/pose_recovery.py                                 # analytic scene: gradient check, camera and box recovered by descent
    harness/mesh_gradient.py                                 # gradient through the hierarchy walk, whole small scene
    harness/mesh_pose.py                                     # harbor: gradient check, error landscape, camera recovered by descent
    harness/slam_sequence.py                                 # TUM-layout RGB-D sequences with ground truth, scored with OpenCV odometry

A fixed-wing flight over surveyed ground, recorded for SLAM (the first run downloads 540 MB of public
imagery and elevation; the two recordings take 9 GB, and 13 GB once `flight_slam.py` has made its pinhole copy):

    harness/world_terrain.py                                 # the ground kernels: CPU parity, ray march, photograph, speed
    harness/flight_sequence.py scenes/cub_apron.flight.toml  # fly, check, render, write EuRoC and TUM layouts
    harness/flight_view.py scenes/cub_apron.flight.toml      # watch it: the aircraft from outside and its camera, live
    harness/orbslam3.sh                                      # fetch and build ORB-SLAM3 into out/tools (optional)
    harness/flight_slam.py out/flight/cub_apron/real         # run ORB-SLAM3 and an OpenCV odometry, score against the truth

## Layout

| Path | What it is |
| --- | --- |
| `modelica/RumocaRender.mo` | Every kernel: `FramePixel` and its CPU reference, the cameras, `MeshVertex`, `GBufferSurface`, `DeferredShade`, `Reproject`, `TemporalResolve`, `LearnedResolve` with its loss, `Display`. |
| `modelica/Probes.mo` | 27 one-feature kernels that show which Modelica constructs reach the GPU. |
| `targets/wgsl-pixel/` | A rumoca codegen target. Assembled by `targets/make-wgsl-pixel.sh` from upstream's `wgsl-ode` templates plus `targets/body.jinja`, with `targets/patch_locals.py` changing the storage model. |
| `src/` | The host: `gpu.rs` (device, pixel pass, readback), `kernel.rs` (slot table, entry point), `window.rs` (presentation). |
| `src/frame.rs`, `src/mesh.rs` | The frame graph: reads a manifest, generates one entry point per pass that fills kernel inputs from named sources and routes kernel outputs to render targets. glTF loading. No shading, filtering or camera math. |
| `scenes/` | `deferred.template.toml` and `learned.template.toml`, and the manifests `harness/scenes.sh` writes from them for the repo's glTF worlds. |
| `src/world.rs` | Reads the Render system's outputs (`id`, `meshId`, `pose`, `nLinks`, `linkPose`) from a simulation result and gives every entity's poses at a time. |
| `modelica/RumocaScenes.mo` | Scene models that publish through the Render system: the G1 as an entity with thirty link rows, on the training plant (`G1Exercise`) or a scripted gait (`G1March`), and a circling aircraft. |
| `targets/cuda-pixel/` | A rumoca codegen target for pixel kernels on CUDA. Assembled by `targets/make-cuda-pixel.sh` from upstream's `cuda-ode` templates: inlining allowed, workspace on the thread's stack, an entry point that runs the kernel once per pixel per camera, and a table of slot names. |
| `cuda/` | `device.py`: the CUDA driver and NVRTC through `ctypes`. `pixels.py`: compiles a kernel model with `cuda-pixel`, narrows it to binary32 on request, and keeps large tables resident on the device. `triangles.py`: bounding hierarchy and tables for a triangle scene. |
| `modelica/RumocaRays.mo` | Rays over triangles: the hierarchy walk, moving bodies with their own hierarchies, texture lookup, the triangle camera (`MeshSensorPixel`, one ray per pixel; `MeshSensorArea`, each pixel's area; `MeshSensorTrace`, which also reports the triangles seen). |
| `modelica/RumocaSensors.mo` | What a sensor adds to an ideal image: repeatable noise, stereo depth error and quantization, shot and read noise. |
| `diff/` | `sensor.py`, `mesh.py`: an image error and its gradient with respect to poses. Values from CUDA images, gradients from `rumoca sim --inspect objective-gradient`. |
| `modelica/RumocaTerrain.mo` | Rays over a surveyed height field and its photograph, and the world camera that combines them with triangle scenery and bodies (`WorldSensorPixel`, `WorldSensorArea`, `WorldSensorTrace`). |
| `modelica/RumocaFlight.mo` | What a flight adds to a vehicle model: gusts, an inertial unit, sensor mounts, the outputs a recording needs; `CubOverApron`. |
| `world/` | `fetch.py`: a place's photograph and surface from public image services, on the world's grid. `terrain.py`: the kernel's tables from them. `dataset.py`: EuRoC and TUM writers. |
| `scenes/*.world.toml`, `scenes/*.flight.toml` | A place; a flight over it with its camera, light and sensors. |
| `modelica/RumocaOutdoor.mo`, `modelica/RumocaAirfield.mo` | The outdoor kernels (flight camera, sun's view, daylight, shadow, `SceneVertex`, `Surface` with its leaves, `Shade`, `Present`) and the Sport Cub as a live, hand-flyable model with posed control surfaces. |
| `world/stand.py`, `world/tree_mesh.py`, `world/building_mesh.py`, `world/ground_mesh.py`, `world/cub_mesh.py`, `world/scenery.py`, `world/glb.py` | The drawn airfield from the survey: what stands on the patch (bare earth, trees, buildings), tree models, building models, the photographed ground and the scenery around it, the aircraft; glTF in and out. |
| `scenes/cub_airfield.frame.toml`, `harness/fly.sh`, `harness/look.sh` | The live airfield's frame; fly it in a window; a still of any place in it. |
| `learn/train.py` | Records pixels, asks rumoca for the loss gradient, applies Adam. |
| `harness/` | `run.sh`, `parity.py`, `probe.sh`, and a hand-written WGSL baseline used only for benchmarking. `experiments/ablate.py` times the kernel with parts removed. |

## Results (RTX 2000 Ada laptop GPU, 2026-12-28)

**Correctness.** GPU image against the CPU reference `rumoca sim` produces from the same
Modelica function, 40x30: worst absolute error 7.9e-5, PSNR 108 dB, no faulted invocations.
The difference is binary32 against binary64.

**Throughput.** One compute dispatch per frame, frame time in ms, 200 frames:

| Size | wgpu checks | Generated kernel | Hand-written baseline |
| --- | --- | --- | --- |
| 1920x1080 | none (default) | 0.41 | 0.40 |
| 1920x1080 | bounds | 1.33 | 0.25 |
| 1920x1080 | all | 8.51 | 2.03 |
| 3840x2160 | none (default) | 1.49 | 1.31 |
| 3840x2160 | all | 33.9 | 8.23 |
| 7680x4320 | none (default) | 6.84 | 6.72 |

With the default setting the generated kernel is within 2% of the hand-written one at 8K,
about 4,900 Mpixel/s. Sub-millisecond rows are near the measurement floor. Phase 0 measured
40.1 ms at 1080p for the same kernel; see "How the 19x gap closed" below.

`RUMOCA_RENDER_CHECKS` selects what wgpu injects into the shader: `none` trusts the
compiler, `bounds` keeps index clamping, `all` also keeps a termination guard in every loop.

**Language coverage.** 24 of 27 probes compile with `wgsl-pixel`. Two refusals are an
`if` and an `integer()` that generate events; kernels must use `noEvent`. The third is an
equation with two results on its left side, `(r, gb) = f(a)`. Upstream's `wgsl-function`
target compiled 4 of the first 24: it accepts only scalar equations.

## Frames, meshes and the temporal core (2026-12-29)

Frame times in this section predate moving-body support; the current ones are in
"Moving worlds and sensor cameras".

`out/harbor.png` and `out/airfield.png` are full frames: 0.66 M and 1.05 M triangles from the
repo's glTF worlds, through six passes whose math is all Modelica.

| Scene | 720p | 720p from 50% | 4K | 4K from 50% |
| --- | --- | --- | --- | --- |
| harbor, 0.66 M triangles | 1.33 ms | 0.89 ms | 9.08 ms | 5.51 ms |
| airfield, 1.05 M triangles | 1.47 ms | 1.11 ms | 8.71 ms | 6.32 ms |

Quality is PSNR against a 16-sample-per-pixel reference after 64 frames (`harness/temporal.py`).
"Moving" orbits the camera 0.002 rad per frame.

| | harbor still | harbor moving | airfield still | airfield moving |
| --- | --- | --- | --- | --- |
| native, one sample per pixel | 30.48 | 30.28 | 38.11 | 38.35 |
| native + temporal resolve | 39.05 | 36.02 | 45.90 | 43.83 |
| 67% spatial only | 31.54 | 33.71 | 39.49 | 40.54 |
| 67% + temporal resolve | 37.50 | 34.51 | 43.92 | 42.10 |
| 50% spatial only | 29.05 | 32.62 | 37.54 | 39.18 |
| 50% + temporal resolve | 35.20 | 33.27 | 42.24 | 40.58 |

### The manifest

    [kernel.shade]
    model = "RumocaRender.DeferredShade"
    [kernel.shade.inputs]
    albedo = "texel.gAlbedo.rgb"          # a render target at this pixel
    eye = "buffer.camera.eye"             # output of a once-per-frame kernel
    previous = "prev.buffer.camera.clean" # the same, last frame
    row = "pixel.row"
    sunDirection = "scene.sunDirection"   # a value from [scene], settable with --set

    [[pass]]
    kind = "pixel"
    kernel = "shade"
    [pass.outputs]
    radiance = ["radiance"]               # target <- kernel outputs, laid into its channels

The full source grammar is at the top of `src/frame.rs`. `--show TARGET[,TARGET]` reads back
any target, `--set NAME=V,..` overrides a scene value, `--size WxH` overrides the frame size,
`--start-index I --frames N` renders frame indices I to I+N-1.

### Learned resolve

`LearnedResolve` is the same resolve with a per-pixel network (8 features, 12 hidden, 2
outputs, 134 weights) that corrects the rule's blend weight and history clamp width. With a
zero output layer it is the rule. The network, the resolve and the loss are Modelica
functions; the GPU kernel and the training loss are compiled from the same source.

Training uses rumoca's own reverse mode. `learn/train.py` writes a model whose one equation is
`loss = RumocaRender.resolveLoss(w, data, clampWidth)` and runs
`rumoca sim --inspect objective-gradient --grad-mode adjoint`. The gradient agrees with
central differences to 9e-11 and costs 3.6 s for 384 recorded pixels (four batches run in
parallel per step). The script itself only picks pixels and applies Adam. Each round records
pixels from frames rendered with the current weights, so the network is trained on history
it produced itself; without that, round 1 lowered the loss and scored up to 3.3 dB worse than
the rule in the running pipeline. Six rounds of 80 steps took about 40 minutes.

Trained on harbor only (three scales, still and two speeds). PSNR in dB against the
reference, on camera positions and speeds not used in training; airfield is a scene the
network never saw:

| Scene | Scale | Camera | Rule | Learned | Change |
| --- | --- | --- | --- | --- | --- |
| airfield | 100% | still | 45.90 | 46.46 | +0.56 |
| airfield | 100% | moving 0.003 | 43.72 | 43.70 | -0.02 |
| airfield | 67% | still | 43.92 | 45.79 | +1.87 |
| airfield | 67% | moving 0.003 | 41.81 | 42.09 | +0.28 |
| airfield | 50% | still | 42.24 | 45.15 | +2.91 |
| airfield | 50% | moving 0.003 | 40.30 | 40.64 | +0.34 |
| harbor | 100% | still | 39.05 | 39.31 | +0.26 |
| harbor | 100% | moving 0.003 | 35.66 | 36.11 | +0.45 |
| harbor | 67% | still | 37.50 | 39.06 | +1.56 |
| harbor | 67% | moving 0.003 | 34.37 | 34.84 | +0.47 |
| harbor | 50% | still | 35.20 | 38.00 | +2.80 |
| harbor | 50% | moving 0.003 | 33.07 | 33.60 | +0.53 |

Mean +1.00 dB, better in 11 of 12 and equal in the other. On two more scenes, at twice the
fastest training speed:

| Scene | Scale | Camera | Rule | Learned | Change |
| --- | --- | --- | --- | --- | --- |
| farm | 100% | still | 50.12 | 50.66 | +0.54 |
| farm | 100% | moving 0.006 | 49.29 | 49.31 | +0.02 |
| farm | 50% | still | 46.88 | 49.30 | +2.42 |
| farm | 50% | moving 0.006 | 46.18 | 46.59 | +0.41 |
| f16 | 100% | still | 51.66 | 51.63 | -0.03 |
| f16 | 100% | moving 0.006 | 48.08 | 48.23 | +0.15 |
| f16 | 50% | still | 47.24 | 50.35 | +3.11 |
| f16 | 50% | moving 0.006 | 42.70 | 40.68 | -2.02 |

Mean +0.58 dB, with one clear regression: the aircraft close-up at 50% under fast motion
loses 2 dB. Results swung between rounds (round 4 was 0.9 to 1.6 dB worse than the rule on every
moving case), so the weights kept are the last round's, chosen by this score.

Cost at 4K on airfield: native with the rule 8.71 ms; 50% with the rule 6.32 ms; 50% with the
learned resolve 7.17 ms (`*_lean` scenes, which drop the six targets that publish parts for
training; with them it is 10.27 ms). At 50% the learned resolve is within 0.75 dB of native
with the rule on the still airfield frame (45.15 against 45.90) and 3.1 dB below it when
moving (40.64 against 43.72). `out/compare_harbor_50.png` shows 50% spatial, rule, learned and
the reference side by side.

### What the frame work found

- **Half-precision targets are too coarse for coordinates.** A uv in an `rgba16float` target
  has 1/2048 resolution: 0.6 pixel at 1280. History smeared until that target became 32-bit.
- **A jittered projection must keep the presented aspect ratio.** Building it from the
  rendered size (853x480 for 67% of 1280x720) gave 0.17 pixel of false motion.
- **Model equations with tuple left-hand sides are rejected** (`(a,b)=f(x)`), so a kernel
  with several outputs returns one packed vector that the model unpacks with slices.
- **`rumoca sim --inspect objective-gradient --wrt w`** returned the gradient for every
  parameter, including the 12,000 data values, not only `w`; and its JSON does not include
  the objective's value.
- **`City.glb` does not load:** WebP textures. `Farm.glb` and `harbor.glb` need
  `KHR_texture_transform` accepted (the transform itself is not applied).
- **Window frame rate could not be re-measured in this session:** every window, including the
  Phase 0 one that presented 60 frames/s, presented 1 to 3 while the desktop was idle at night.
  Headless timings are unaffected.

## Moving worlds and sensor cameras (2026-12-29)

### A world from the model

The host now takes its moving bodies from the contract upstream's Bevy and Three.js hosts
use: the outputs of `Rumoca.Simulation.Systems.Render`. A manifest names a simulation result
and, per `meshId`, an asset:

    [world]
    trace = "../out/traces/G1March.csv"      # rumoca sim output of a model with a Render system
    render = "render"                        # that system's instance name
    [world.mesh.1]
    file = ".../UnitreeG1.glb"
    axes = "z-up"                            # link node frames are body frames
    links = ["pelvis", "left_hip_pitch_link", ...]   # node names in link-row order
    [world.mesh.2]
    file = ".../F16.glb"

Geometry under a named link node follows that link's pose row; everything else follows the
entity's root pose. Entities that name the same mesh share its vertices. Poses are
interpolated between result rows. `out/g1_close.png` is the Unitree G1 drawn from thirty
link rows; `out/g1_fall.png` is the same robot on upstream's training plant, which has no
balance controller and falls within 1.5 s.

Not done: the host reads a recorded result, not a running simulation, and it reads this
manifest's mesh table rather than upstream's `manifest.json`.

### Bodies that move

Each drawn primitive carries its pose one frame ago. `MeshVertex` publishes how far each
surface point moved, the G-buffer keeps it, and `DeferredShade` reprojects the point from
where it was. `Reproject` then drops history that shows another surface: it keeps history
only if one of the four texels around the history position was at the expected distance
from the eye (within 5%), or moved across the image as this pixel did (within one rendered
pixel). The second condition is what keeps edges of a scene at rest: without it the test
cost 0.8 to 1.3 dB on still images.

`harness/motion.py g1_march`, 720p, PSNR in dB against a 16-sample reference. "Near moving
bodies" is the 1.2 to 1.6% of pixels within 12 pixels of one.

| | frame 90, all | near bodies | frame 357, all | near bodies |
| --- | --- | --- | --- | --- |
| native, one sample per pixel | 40.58 | 27.89 | 41.08 | 28.57 |
| native, world assumed static (before) | 41.61 | 24.06 | 43.72 | 25.21 |
| native + temporal resolve | 47.81 | 31.28 | 48.55 | 31.37 |
| 50%, world assumed static (before) | 38.86 | 21.37 | 41.10 | 22.73 |
| 50% + temporal resolve | 43.61 | 26.89 | 43.98 | 26.27 |

Static worlds score as before to within 0.07 dB (harbor 39.05 still, 36.08 moving camera;
airfield 45.90, 43.76). Frame times rose 10 to 16% for the extra G-buffer target and the
history test, and replace the earlier table:

| Scene | 720p | 720p from 50% | 4K | 4K from 50% |
| --- | --- | --- | --- | --- |
| harbor | 1.50 ms | 0.96 ms | 10.52 ms | 6.06 ms |
| airfield | 1.67 ms | 1.21 ms | 10.20 ms | 6.18 ms |
| G1 and aircraft over the farm | 1.46 ms | 1.01 ms | 10.23 ms | 5.92 ms |

The learned resolve was trained on a static world and is worse than the rule here: near
moving bodies it loses 0.2 to 2.9 dB. It needs retraining with moving bodies before it is
used on them.

### The same kernels on CUDA

`targets/cuda-pixel` compiles the pixel kernels unchanged. It is upstream's `cuda-ode` with
three choices made for pixels (functions may inline, typed arrays live on the thread's stack,
and an entry point gives each thread its pixel and its camera's inputs); images stay in
device memory. `FramePixel` against the CPU reference from `rumoca sim`
(`harness/cuda_parity.py`):

| Build | Largest error | 1080p | 4,096 cameras at 64x64 |
| --- | --- | --- | --- |
| as `cuda-ode` generates: binary64, workspace per lane, calls out of line | 7.6e-14 | 99.8 ms | 811 ms |
| workspace on the thread's stack | 7.6e-14 | 22.9 ms | 219 ms |
| also binary32 | 7.2e-5 | 6.2 ms | 78.4 ms |
| also inlining allowed (the default) | 7.1e-5 | 0.95 ms | 13.0 ms |
| binary64 with stack and inlining (used for gradient checks) | 7.6e-14 | 18.2 ms | 164 ms |
| WebGPU (`wgsl-pixel`) | 5.2e-5 | 0.41 ms | |

Binary32 is still a text edit of the generated source in `cuda/pixels.py`, because the target
prints constants as 64-bit patterns. Large inputs (a scene's tables) are uploaded once and
read through device globals; the kernel is compiled with placeholder sizes and the real
sizes are patched in, since compile memory grows with the number of input elements (3 million
elements: 18 s, 5.9 GB).

`SensorPixel` is a depth, segmentation-id and color camera over spheres, boxes and the
ground. `harness/cuda_sensor.py` checks it against its CPU reference and runs one camera per
world, the worlds taken from rows of the G1 pose trace (thirty link spheres, a crate, a
panel):

| | depth error | pixels with another id | color error |
| --- | --- | --- | --- |
| CUDA binary64 | 6.6e-14 m | 0 | 2.0e-14 |
| CUDA binary32 | 8.2e-5 m | 0 | 1.4e-4 |
| WebGPU binary32 | | | 1.4e-4 |

| Batch | Time | Images per second |
| --- | --- | --- |
| 1,024 worlds at 64x64 | 8.2 ms | 125,000 |
| 4,096 worlds at 64x64 | 28.8 ms | 142,000 |
| 4,096 worlds at 84x84 | 48.0 ms | 85,300 |
| 1,024 worlds at 160x120 | 32.2 ms | 31,800 |
| 16 worlds at 640x480 | 8.2 ms | 1,940 |

`out/cuda_sensor.png` shows color and depth for four of the worlds. Not done: the poses come
from a recorded trace, not from physics state already on the device; no policy has been
trained from these images; and there is no comparison with MuJoCo Warp's or Isaac's batched
renderers.

### What this work found

- `revoluteTreePose` called with a slice (`state[8:36]`) as its angle argument is rejected
  ("subscript count exceeds expression rank"); a named vector works.
- `for k in {6,7,10,11} loop` in a function is rejected by the kernel targets; nested range
  loops work.
- All entities of one Render system need the same `maxLinks`, so an entity without links
  still declares the capacity.
- `cuda-ode` prints constants as 64-bit patterns, keeps typed arrays in a device buffer per
  lane, and asks for its functions out of line. Each is right for large models and costly for
  a pixel kernel. `targets/cuda-pixel` now makes the last two choices; binary32 still needs
  the printer.
- The kernels were not moved to current upstream main at the time; they were on 2027-01-01
  ("On upstream main" below).

## Triangle scenes, sensor models and gradients (2026-12-29)

The third use of the renderer: images for SLAM, from accurate scenes, with ground truth and
with derivatives. Everything a pixel computes is still Modelica; Python builds tables, calls
rumoca and compares.

### Rays over triangles

`modelica/RumocaRays.mo` walks a bounding hierarchy without a stack (the kernel language has
no element assignment at a runtime index): each node carries, for each of the six directions
a ray can mostly head in, where to go after a hit and after a miss, nearer child first.
`cuda/triangles.py` builds the hierarchy with a surface-area sweep and at most four
triangles per leaf. The camera interpolates normals and texture coordinates, samples the
texture bilinearly, and sends a second ray toward the sun that stops at the first triangle
found. `harness/cuda_mesh.py`:

| Check | Result |
| --- | --- |
| CUDA binary64 against `rumoca sim` on the CPU, 94 triangles, 32x24, distorting lens and rolling shutter on | depth within 4.4e-15 m, color within 7.9e-15, no pixel on another surface |
| CUDA binary32 against the CPU | depth within 4.3e-6 m, color within 5.5e-6, no pixel on another surface |
| Harbor (663,654 triangles, 443,347 nodes, 4.8 million texels) against the rasterizer's depth, 1280x720 | 609,492 of 609,494 covered pixels returned; 99.98% within 0.1% of depth; median difference 1.5e-6 |
| Nodes visited per pixel, harbor | mean 70, most 625 (bound 16,384) |

| Batch on the harbor, sunlight and shadows, binary32 | Time | Images per second |
| --- | --- | --- |
| 1 camera at 1280x720 | 23 ms | 43 |
| 1,024 cameras at 64x64 | 84 ms | 12,100 |
| 256 cameras at 160x120 | 96 ms | 2,700 |
| 16 cameras at 640x480 | 73 ms | 220 |

The harbor's tables stay on the device (0.3 s to load from the cache; the hierarchy takes
37 s to build once). The first hierarchy, split at the middle of a space-filling order,
visited 550 to 1,070 nodes per pixel from ground level; the surface-area build with
near-first links is 5 to 6 times faster.

### Bodies that move, as meshes

A world is a static scene plus bodies. Each body's triangles stay in the body's own frame
under its own hierarchy, all in the same tables; one row per body gives its pose, the first
node of its hierarchy and a bounding sphere. A ray is taken into the frame of each body
whose sphere it meets (`sceneRay`). The tables stay on the device and only the rows change
per world and per step. `rumoca-render --triangles MESH.glb --links A,B,...` exports a glTF
file with each named link's geometry in that link's frame, as the display host places it.

`harness/cuda_bodies.py` uses the Unitree G1 (30 links, 36,567 triangles) posed from rows of
the model's pose trace, on a small static scene:

| Check | Result |
| --- | --- |
| CUDA binary64 against `rumoca sim`, two link meshes, 32x24 | depth within 1.3e-15 m, no pixel on another surface or body |
| CUDA binary32 against the CPU | depth within 3.8e-6 m |
| The kernel's placement against the host's: the same triangles moved to their poses in numpy and rendered as one static scene, 640x480, 12,243 pixels on the robot, 29 links in view | no pixel differs in depth by more than 1e-6 m (median 4e-16); 2 pixels differ in color |

| One robot pose and camera per world, shadows on | Time | Images per second |
| --- | --- | --- |
| 1,024 worlds at 64x64 | 103 ms | 10,000 |
| 1,024 worlds at 84x84 | 164 ms | 6,300 |
| 256 worlds at 160x120 | 89 ms | 2,900 |
| 16 worlds at 640x480 | 61 ms | 260 |

`out/bodies_g1.png` shows color, depth and the link seen per pixel. The robot of thirty
spheres in `SensorPixel` takes 8.2 ms for the first row: every ray tests all thirty bounding
spheres, twice with the shadow ray, and there is no hierarchy over the bodies yet. The CPU
reference is costly: `rumoca sim` of a 32x24 image over 1,134 triangles took 8.4 GB and ten
minutes, so the comparison uses two small links. Gradients (`diff/mesh.py`) do not cover
bodies yet.

### What a sensor adds

`modelica/RumocaSensors.mo` and the camera models in `RumocaRays.mo`:

- **Pixel area.** `MeshSensorArea` averages nine rays over each pixel's area;
  `MeshSensorPixel` sends one through the center. One ray makes fine detail flicker between
  frames.
- **Noise that repeats.** A draw for a pixel, frame and channel comes from integer
  arithmetic modulo 2^31-1, so every device gives the same value. Over a 640x480 frame: mean
  -0.0015, standard deviation 1.0008, correlation between neighbours -0.001. A linear
  congruential sequence alone gave -0.076 between neighbours.
- **Stereo depth.** Noise and steps in disparity, limits in range. At 4 m with a 12 cm
  baseline and 0.1 pixel matching error the measured spread is 0.0675 m; the formula gives
  0.067 m.
- **Shot and read noise** on the linear image.
- **Lens distortion**, OpenCV's five coefficients. The kernel finds where a pinhole camera
  would see each pixel by eight fixed-point rounds. An image through a lens that moves the
  corner by 60 pixels, resampled by OpenCV's `undistort` with the same coefficients, matches
  the pinhole image's depth to a median of 1.4e-5 (`harness/sensor_models.py`,
  `out/sensor_lens.png`).
- **Rolling shutter.** Each row is rendered from the pose the camera had when that row was
  read. Rows of a rolling image match still images rendered at those poses to 1e-11.

Lens and shutter together add under 1% to a batch of 1,024 cameras.

### Gradients

`rumoca sim --inspect objective-gradient --grad-mode adjoint` differentiates an image error
with respect to poses. Values come from CUDA images in binary64; gradients from rumoca on
the CPU, pixels split over 16 processes.

Analytic scene (spheres, boxes, ground; `harness/pose_recovery.py`, 384 pixels of a 64x48
image):

| | Result |
| --- | --- |
| Gradient against central differences, 12 components (camera and box, translation and rotation) | largest relative difference 8.4e-7 |
| Wide secant (0.02) against the gradient | differs, with the sign reversed in two components: 4 to 27 pixels change surface over that distance |
| Camera recovered from 0.176 m and 4.05 degrees off | 6e-8 m, rotation below what the arithmetic resolves; 47 iterations of L-BFGS, 104 gradients at 11 s |
| A box in the scene recovered from 0.167 m and 7.8 degrees off | 4e-8 m, 1e-5 degrees; 34 iterations, 41 gradients |
| Same camera start, depth error only, untextured surfaces | stalls at 0.157 m and 2.55 degrees |
| Same box start, pattern fixed to the world instead of to the box | does not recover (0.265 m) |

Depth alone does not say where along a flat surface the camera is, and a pattern that does
not move with a body says nothing about the body. With a pattern on each surface and a
color term both recover to rounding.

Triangle scenes. rumoca's gradient through the hierarchy walk, with the whole scene as model
parameters, agrees with central differences to 2e-9 (`harness/mesh_gradient.py`), but four
pixels over 94 triangles take about three minutes, and a scene of 664 thousand triangles cannot be written
as model parameters. `diff/mesh.py` instead asks the kernel which triangle each pixel saw,
which triangle (if any) hides the sun from it, and its texture coordinate, and has rumoca
differentiate the same Modelica function over those two triangles and four texels. Where a
small change of pose does not change the triangle seen, that is the derivative of the whole
scene, and its cost does not depend on the scene's size (`harness/mesh_pose.py`):

| | Result |
| --- | --- |
| Small scene, 80 pixels, against central differences | 8.4e-10 of the largest component, 6 s |
| Harbor, 183 pixels of a 160x120 image, depth compared as disparity | 2.2e-9 of the largest component, 20 s |
| Harbor with a color term, 221 pixels | 2.3e-6 with a step of 1e-7; with 1e-6 one component differs by 5%, because one pixel crosses a texel boundary inside the step, where a bilinear texture's derivative changes |
| Harbor camera recovered from 0.141 m and 0.41 degrees off | 2.3e-5 m and 9e-5 degrees; 45 iterations of L-BFGS, 102 gradients at 21 s, still falling when the iteration limit stopped it |

rumoca's time for a gradient grows faster than the number of pixel equations in a model (4
pixels 1.2 s, 12 pixels 14 s), so each process gets four pixels.

The harbor recovery took three changes to the error being minimized; the derivative was
right from the first try.

1. **Depth as disparity.** With depth compared in metres the descent stalled (0.141 m to
   0.10 m in 8 iterations and 19 gradients). The error left the gradient's prediction after
   0.1 mm of motion with no pixel changing surface or shadow. Ground seen at a grazing
   angle changes depth by thousands of metres per radian of camera rotation, and I take
   those few distant pixels to be the cause; I did not isolate it. Compared as disparity
   (focal length times baseline times the difference of inverse depths, what a stereo
   sensor measures) and only within a sensor's 60 m range, both changed at once, the error
   follows the gradient's prediction over four orders of magnitude of step.
2. **Pixels away from silhouettes, and a bound that tightens.** A pixel that sees another
   surface than the recorded one adds a jump the derivative has no term for. The sampled
   pixels are those whose 3x3 neighbourhood in the recorded image is one surface, and each
   pixel's error is bounded (0.05, then 0.01, then 0.002 pixels of disparity, one descent
   each), so a jump stays smaller than the slope that is left. The three stages ended at
   46 mm, 3.0 mm and 0.023 mm.
3. **No color term.** One ray per pixel on unfiltered textures gives a color error that
   stays high until the camera is within about a millimetre of the truth (from the start
   to 90% of the way it falls by 4 times, the depth part by 17 times), so it adds roughness
   and little direction. A camera that integrates each pixel's area would make color usable.

Sideways motion and rotation move the image alike and differ only by parallax, which leaves
a long valley; most of the 102 gradients were spent walking along it.

### Sequences for SLAM

`harness/slam_sequence.py` simulates a camera path (`RumocaScenes.Survey`, 8 s at 15 Hz
around the harbor's lighthouse, 33.1 m), renders it with the triangle camera at 640x480 and
writes one folder per sensor in the TUM RGB-D layout: `rgb/`, `depth/` (16-bit, 1000 units
per metre, 0 where there is no reading), `rgb.txt`, `depth.txt`, `groundtruth.txt` (optical
frame in the world, east north up) and `camera.json` (intrinsics, distortion, baseline, the
sensor's parameters).

Two checks that the files say what they claim. Depth of one frame, moved by the true poses,
lands on the depth of a later frame: median difference 0.05%, 88.7% of points within 1%
(the rest are hidden in the later frame). And a perspective-n-point solve on exact
correspondences returns the true motion to 1.5e-8 m.

As an algorithm under test, frame-to-frame RGB-D odometry from OpenCV (ORB features, PnP
with RANSAC), read back from the files and scored against the true path:

| Sensor | Step error | Path error, RMS | Drift at the end |
| --- | --- | --- | --- |
| one ray per pixel, no noise | 0.042 m, 0.09 deg | 0.86 m | 4.2% |
| pixel area, no noise | 0.026 m, 0.06 deg | 0.78 m | 3.6% |
| pixel area, stereo depth noise and image noise | 0.030 m, 0.07 deg | 1.46 m | 6.5% |
| pixel area, distorting lens, coefficients given | 0.031 m, 0.07 deg | 0.88 m | 3.9% |
| pixel area, rolling shutter over half a frame, not modelled by the odometry | 0.027 m, 0.06 deg | 0.86 m | 3.9% |

Drift is from one path of 121 frames and moves by a few tenths of a percent when the images
change in the last bit (3.6% to 4.0% for the noiseless area sensor in three runs; the
rolling-shutter row was 5.0% in an earlier build), so only the larger differences mean something. Integrating the pixel's area cuts the error per step
by a third. Features whose depth is read at a silhouette roughly double the drift (6% to 9%
with them, 3.6% to 6.5% without); the scored odometry drops them. The odometry has no
keyframes, map or loop closure.

Upstream has SLAM in Modelica (`Rumoca.SLAM`, `Rumoca.Vision`); its tests use scenes of
landmarks, not rendered images. Compiling its `RGBDFastSLAMInitialize` for an 80x60 image
through `cuda-ode` was stopped by the 10 GB memory cap after 124 s, so it has not been run
on these sequences.

### Not done

- Gradients are computed on the CPU, about 0.1 s per pixel with a depth return. There is no
  derivative kernel on the device.
- No estimator for visibility edges: the derivative has no term for a pixel changing
  surface. No gradient through `MeshSensorArea`, soft shadows or texture filtering, which a
  color error on detailed scenes needs.
- Camera and link poses from physics state already on the device, and a policy trained
  from these images. A hierarchy over the bodies, and gradients with respect to a body's
  pose in a triangle scene.
- Tracking a whole path by descent, and mapping (gradients with respect to the scene).

## A flight to test SLAM on (2026-12-30)

A fixed-wing aircraft with a camera and an inertial unit, flying its autopilot over real
ground, recorded in the layouts SLAM systems already read. Three parts, each replaceable:
the place (`scenes/*.world.toml`), the flight (a Modelica model that extends
`RumocaFlight.Flight`), and the recording (`scenes/*.flight.toml`).

### The place: surveyed ground

The upstream airport world (Purdue University Airport, 337,413 triangles of real terrain
with aerial imagery) is right from far away and too coarse from 50 m up: about 1 m per
texel or more. `world/fetch.py` replaces 1.5 km by 1.1 km around the hangars with public survey
data (Indiana's open imagery and elevation services), resampled on the world's own grid:
an aerial photograph at 10 cm per texel and a surface model at 30 cm per sample that
includes buildings, parked aircraft and cars. Resampling the photograph's 7.6 cm source to
10 cm costs 0.7 of 255 rms; 20 cm would cost 1.6.

`RumocaTerrain.mo` renders it. `terrainRay` walks a ray over the height field through a
pyramid of maxima (integer cell indices, no stack), meeting two triangles per cell.
`photoRadiance` reads the photograph trilinearly from a pyramid of averages chosen by the
ray's footprint, so distant ground does not shimmer. `worldSensorPixel` combines the
ground, the scenery's triangles outside it, moving bodies, and haze. `WorldSensorArea`
integrates each pixel's area and exposure time as `MeshSensorArea` does, and takes the
same lens, shutter and noise. `harness/world_terrain.py` checks it:

| Check | Result |
| --- | --- |
| CUDA against rumoca's CPU evaluation of the same function (24x18, toy world) | same surface in every pixel; depth 5e-15 m in binary64, 4.6e-6 m in binary32 |
| The walk against an independent 2 cm ray march in numpy (32,023 ground pixels, 12 views) | median 1.0 cm, 99.99% within 5 cm, no ground missed by either |
| The image against the photograph, seen straight down from 12 m | 0.0004 of 255 |
| The same from 900 m (18 texels per pixel), against a box average | mean 2.0, 99th percentile 15.8 of 255 |
| Time, 640x480, one ray per pixel / pixel area with shadows | 7.7 ms / 69 ms |

The tables hold 17.8 M heights, 31.5 M pyramid entries and 249 M photograph texels (1.0 GB
on the device in binary32).

The photograph is shown as taken: its shadows and the lean of tall buildings are baked
in, and it is not relit. The surface is a height field, so walls are stretched photograph
and nothing has an underside.

### The flight: physics

`RumocaFlight.CubOverApron` extends upstream's `Cubs2.ClosedLoopVehicle`: a 65 g Sport Cub
as a six-degree-of-freedom body with stability-derivative aerodynamics and stall, and its
outer-loop autopilot, here flying a six-leg circuit at 45 m. `RumocaFlight` adds what a flight needs around a vehicle:

- `Gusts`: a steady wind plus turbulence with the low-altitude Dryden spectra of
  MIL-F-8785C, as 32 sinusoids per axis with seeded phases, so a run is repeatable and
  needs no events.
- `InertialUnit`: a 200 Hz strapdown unit with white noise and wandering bias, at the
  densities of the EuRoC dataset's ADIS16448.
- `Mount`: a sensor's pose from the body's. The camera looks 60 degrees below the nose.
- `Flight`: the outputs a recording needs (poses, rates, specific force, sensor readings).

`rumoca sim` flies 400 s in about a minute. The recorded 355 s: 1,788 m, ground speed 3.3
to 7.8 m/s, 46 to 55 m above the ground, bank up to 23 degrees, wind 1.5 m/s with gusts of
0.14 to 0.19 m/s rms.

### The recording

`harness/flight_sequence.py scenes/cub_apron.flight.toml` flies the model, renders every
frame with `WorldSensorArea` (640x480, 20 Hz, 7,098 frames) and writes one folder per sensor
in the EuRoC MAV layout (`mav0/cam0`, `mav0/imu0`, `mav0/state_groundtruth_estimate0`, each
with its `sensor.yaml`), with `mav0/depth0` (16-bit, 100 units per metre) and TUM lists
(`rgb.txt`, `depth.txt`, `groundtruth.txt`) beside it, plus `camera.json` and a video.

- `ideal`: a pinhole camera that reads all rows at one instant, no noise.
- `real`: a distorting lens (k1 -0.28), rows read over 20 ms, 3 ms exposure, shot and read noise.

The path closes: the aircraft passes within 4 m of where the recording began and re-flies the first legs for 78 s. Checks, all read back from the trace
or the files:

| Check | Result |
| --- | --- |
| Path rebuilt from the true body rates and specific forces alone, 18 windows of 10 s (50 m each) | worst 3.0 cm, 0.0015 degrees |
| Inertial readings minus truth and bias | gyro 0.00240 rad/s, accelerometer 0.0283 m/s2 per sample: the stated densities |
| `ideal`: depth of one frame, moved by the true poses, against the depth half a second later (2.46 M points) | median 0.03%, 99.96% within 1% |
| `real`: the same through OpenCV's lens model (rows are read at different times) | median 0.04%, 95% within 0.23% |
| Scale and gravity solved from the inertial file and the true camera path | scale 1.004, gravity 9.781 m/s2, 0.07 degrees from vertical |

The last one tests every convention an estimator depends on at once (axes, the camera's
mount, the clock, units). The 0.03 m/s2 missing from gravity is the unit's accelerometer
bias: with the true bias removed it is 9.8103.

### Watching it

`harness/flight_view.py scenes/cub_apron.flight.toml` opens a window with two views rendered
live by `WorldSensorPixel`: a camera following the aircraft (drawn as a moving body of the
kernel, a stand-in model of the Cub's size) and the aircraft's own camera. Both at 640x480
take 33 ms together on this GPU, 30 frames a second: 18 ms of rays, the rest bringing the
image back and drawing it. Space pauses, `[` and `]` change the pace, `v` the outside view.

What is live is the rendering. The flight is played back from the trace `rumoca sim` wrote,
which it computes six times faster than the clock; nothing steps the model in time with the
window yet, so the aircraft cannot be steered from it. The recordings are not made at this
pace either: nine rays per pixel with shadows and files written is about 8 frames a second.

### Algorithms under test

`harness/flight_slam.py RECORDING` runs ORB-SLAM3 (built by `harness/orbslam3.sh`; a
separate program, not part of this project) and a frame-to-frame odometry from OpenCV,
and scores each path against the truth after the best fit: a similarity for one camera,
rigid otherwise. Path error, rms, over 1,788 m; ORB-SLAM3 differs from run to run, so each
run is listed:

| Algorithm | `ideal` | `real` |
| --- | --- | --- |
| ORB-SLAM3, one camera | 0.39, 0.24, 0.22 m | 0.55, 0.72 m |
| ORB-SLAM3, camera and inertial unit | 9.3 m (73% of frames), 1.4 m (94%), 0.9 m (95%) | 2.0 m (93%), 8.7 m (74%) |
| ORB-SLAM3, color and true depth | 0.8, 2.7, 3.1 m | 2.7, 1.8 m |
| OpenCV odometry with true depth, no map | 74 m; 399 frames without a step | 40 m; 42 frames without a step |

What the recordings showed about the algorithms:

- One camera is enough here: the loop is detected and closed in every run.
- With the inertial unit, ORB-SLAM3 takes 19 to 94 s to initialize and restarts its map 6
  to 25 times; steady flight gives its initialization little acceleration to find scale
  from. The inertial file is not the cause (last check above).
- ORB-SLAM3 reads a lens's distortion in its RGB-D mode and then ignores it
  (`Settings.cc` enables it for monocular sensors only). On `real` as recorded it drifted
  to 70 m with an 8% scale error and never reported a failure. The script hands that mode
  images and depth resampled to a pinhole camera; the table's numbers are with that.
- The odometry has no map and loses frames over bare concrete and grass.

The runs shared the machine with each other and with other work, and ORB-SLAM3's threads
make its result depend on timing, so differences within a row mean little.

### Not done

- The ground is one place and one season. Other places need their own imagery and
  elevation services in a `world.toml`; the fetcher speaks the ArcGIS image-service
  protocol only.
- No gradient through the terrain camera yet. The kernel reports the cell and triangle
  each pixel saw, which is what the per-pixel method of `diff/mesh.py` needs.
- The sky is one color; no vignetting or automatic exposure. Terrain casts no shadow on
  the scenery or on bodies.
- The aircraft: no motor vibration, no gust gradient across the span, one airframe. The
  inertial unit has no scale-factor or axis-misalignment error and no clock offset from
  the camera.
- No other aircraft or vehicles move in the scene, though the kernel takes moving bodies.

## A live airfield to watch (2026-12-30; models, cast shadows, a sun that moves, cars and an exposure that follows the light 2026-12-31)

    harness/fly.sh                    # a window, 1920x1080; --size WxH for another
    harness/look.sh 430 330 8 -1.2 0.35 260 shot.png    # a still of a place, no flight

The Sport Cub of the SLAM flight flying its circuit over Purdue University Airport while
you watch: the model is stepped in time with the window, every pixel is shaded by Modelica
compiled by rumoca, and the host is the same wgpu frame graph as the other scenes. No
engine, no hand-written shading. `out/flight/airfield/flight.mp4` is 24 s of it.

The scene is meant to look real rather than to be a faithful copy. The survey says where
things are and how big; what is drawn there is a model of such a thing: 554 trees, 34
buildings, 36 parked aircraft, 622 cars and the control tower on the patch, 10,723 trees
around it. The light is one sun: it lights the air, the clouds and the ground, and
everything that stands casts a shadow from it. `out/flight/airfield/` has stills
(`apron.png`, `tower.png`, `carpark.png`, `dusk.png` with the sun 5 degrees up, and the
four views of the flight).

| key | does |
| --- | --- |
| `v` | next view: chase, orbit (drag the mouse, wheel for distance), fly-by, the aircraft's camera, over the nose |
| `m` | hand flying on and off; off, the autopilot flies the circuit |
| arrows | stick: Left/Right roll, Down pulls the nose up, Up pushes it down |
| `w` `s` | throttle up and down |
| Space, `=` `-` | pause; twice and half the pace |
| `c` | cloud cover |
| `o` `p` | the sun lower and higher, 2 degrees a press |
| `[` `]` | the sun round the sky, 5 degrees a press |
| Escape | quit |

The title bar shows frames a second, simulated time, airspeed, height, bank and throttle.

### How it is put together

- **Physics, live.** `modelica/RumocaAirfield.mo` extends the flight's `CubOverApron` with
  two inputs (`manual`, `stick[4]`, wired to the upstream stabilizer's stick override), an
  `Airframe` entity whose five link rows are the propeller and the control surfaces, posed
  from the plant's deflections, and upstream's `Render` system. The host starts
  `rumoca sim --serve-stdio` on it (`[world.live]` in the manifest), and each frame writes
  the inputs that changed, asks it to advance to the window's clock and reads the poses
  back: 1 ms a frame. A second of flight takes 76 ms to simulate.
- **What stands on the ground.** `world/stand.py` reads the 30 cm surface model. It finds
  the bare earth under everything (the surface opened with windows of growing size; what
  rises above by more than terrain could is standing on it). What is raised is a tree
  where the scenery's summer photograph is dark and green, and a building where it is not
  and the raised part is large, at least 3 m high and even. Tops of the crown surface are
  trees, each as tall as the surface there and as wide as the crown cells nearest it.
  A building is cut into boxes along its own axes, parted where the roof steps; each box
  keeps the roof's height across it (a flat roof, a ridge, an arch or a saw-tooth, as
  surveyed) and the roof's color from the summer photograph. The scenery's own trees
  outside the patch, which it draws as faceted blobs, are read as trees the same way.
- **Trees.** `world/tree_mesh.py` builds five kinds, 10 m tall, at three levels of
  detail (5,600, 950 and 160 triangles for the oak): trunk, limbs and a crown of about
  fifty lobes, each lobe a cloud of flat cards. A place gives a tree its height, width,
  turn and tint. The cards are not drawn whole: `Surface` paints pointed leaves on each
  (eight across a card, each with its own tone and tilt) and the pass discards what lies
  between them. `SceneVertex` works out, for each card, how much foliage lies between it
  and the sun on the way out of its lobe and out of its crown, and how much sky it sees;
  `Shade` lights a leaf by its lobe's shape, by that share of the sun, and by the light
  that comes through it when it is seen against the sun. Trees sway; leaves flutter.
- **Buildings.** `world/building_mesh.py` draws each box as what its size suggests: a
  hangar (ribbed metal walls with a band of color at the foot, a standing-seam roof, a
  six-leaf sliding door on the side that faces the most pavement), a row of T-hangars
  (a door to every bay), or a building with panel walls and a window to every bay and
  storey; flat roofs get a parapet, a membrane and plant. Where a building stands and the
  shape and color of its roof are the survey's. Its walls are made up.
- **Ground.** `world/ground_mesh.py` drapes the 10 cm photograph over the bare earth, 2.8 M
  triangles in blocks whose spacing follows the relief, and cuts the patch's rectangle out
  of the upstream scenery, which is drawn around it to 24 km. Two things it does to the
  photograph. Taken with the grass dormant, it is put in the scenery's season: its tan
  growth takes the summer photograph's color at that place and keeps its own 10 cm detail
  (`--season photo` leaves it as photographed). And the shadows of the day it was taken
  are taken out, since the renderer casts its own: `world/stand.py` casts the buildings'
  shadows for the photograph's sun, keeps them where the photograph is in fact dark, and
  measures shade against sunlit ground beside it (0.20, 0.25, 0.32 of it in linear red,
  green and blue); the ground is brightened back by that. Parked aircraft, cars and the
  tower's cab are painted over with the pavement around them. Close up, where a 10 cm texel
  shows, `Shade` adds grain finer than the photograph, gone by 100 m. The scenery's
  photographs are pale and blue in their shade; they are shown with more color, darker
  middle tones and no blue in the dark (`world/scenery.py`).
- **Parked aircraft.** `world/parked.py` finds them in the photograph: white shapes with
  a body, a wing across it and a tail, the body's line being the one the shape mirrors
  best about. 36 of 136 white shapes pass; each gets a model at its place and heading,
  scaled to its span: a low-wing trainer in three liveries, a high-wing single or a twin
  (`world/aircraft_mesh.py`, 17 k to 25 k triangles, lofted like the Cub from
  `world/shapes.py`).
- **Cars.** `world/cars.py` finds them in the photograph. Pavement is what has no color,
  and its tone is taken from around each place; what stands apart from it and has a
  shadow on the side shadows fell that day is a car with its shadow, and the shadow's
  reach is known and taken off. A rank of cars side by side is as deep as a car is long
  and is filled a car's width at a time, along the way the car park's own lines run. A car
  the color of the pavement shows only its shadow and counts where it stands among cars
  that were seen. 622 are found, about two in three, each with the color it had. They are
  drawn as five kinds (`world/car_mesh.py`: saloon, hatchback, SUV, pickup, van; 3,500
  triangles, 1,900 beyond 110 m), each a side view, a plan and a section rather than any
  maker's car. The paint is white and takes the place's tint; glass, tires, wheels and
  lamps keep their own color.
- **The tower.** What stands 12 m or more over everything within 6 m of it, is no wider
  than a room and is not a tree is a tower: one on this patch, 21 m. It is drawn as a
  shaft cast in lifts, a gallery with a rail, a cab of glass leaning out, a roof and masts.
- **Aircraft.** `world/cub_mesh.py` builds the 0.62 m Sport Cub: lofted fuselage with
  glazing, Clark Y wing with dihedral, tail, struts, undercarriage, cylinders, spinner;
  43 k triangles, hinged parts as nodes. The propeller turning 100 times a second is not
  drawn as blades: `Shade` draws the disc, as opaque at each radius as the blades fill it.
- **Light** (`modelica/RumocaOutdoor.mo`, nineteen kernels). One function gives sunlight
  scattered along a path through the air (Rayleigh and haze, ten steps) and it is used for
  the sky, for the air between the eye and the ground, and for the sky a glossy surface
  mirrors. The sun starts where the photograph's shadows say it was (bearing 183,
  elevation 35 degrees, found by casting the surface's shadows and matching them) and can
  be moved: `sunAngles` in the scene, turned into a direction by a kernel, so the sky's
  color, the sunlight's color after its path through the air, and every shadow follow.
  A layer of cloud shades the ground under it. Painted surfaces are metallic-roughness
  with sky and ground light; photographed ones are lit as level ground, so that they look
  as photographed, and still take shadows. White balance, tone curve, vignette; jittered
  and resolved over time with the kernels of the earlier scenes.
- **Exposure.** A camera takes more light as the day dims. `Exposure` sets the light on
  level ground now against what a sun 35 degrees up gives, and the picture's gain makes
  up 60% of the difference, in stops: with the sun 5 degrees up the scene is a little
  dimmer than at noon, not several times dimmer. The white balance goes half way to the
  low sun's color, so evening light stays warm (`exposureFollows` and `warmth` in the
  scene).
- **Shadows.** Everything that stands is drawn twice more, from the sun, into two maps
  that hold how far along the sun's direction the nearest thing is. One covers 150 m
  round the aircraft at 10 cm a texel and is drawn every frame (leaves move); it moves in
  whole texels, so that a shadow's edge does not crawl. The other covers the whole patch
  at 40 cm and is drawn again only when the sun moves. `Surface` writes where each pixel's
  point falls in both; `Shade` reads sixteen texels of each and takes the lit share, the
  near map where it reaches and the far one beyond. Leaves cast as leaves, thinned: a card
  lets through the light its gaps would. A crown keeps its own worked-out shading and
  takes the cast shadow on top, never to black. The Cub has its own closer map, softened
  by how far the caster is from what its shadow falls on.
- **Sky hidden close by.** `Occlusion` looks at sixteen other pixels on a spiral for
  things standing within 1.6 m above a point's surface, and the sky's and the ground's
  light on it are cut by what they hide: under a wing, at the foot of a wall, in a corner.
- **Glare.** No lens puts all of a point's light on one point. The resolved picture is
  halved six times, each time through a bell of sixteen texels, and mixed back up; 7% of
  the light is spread that way, most of it close by. The sun gets its glow from this and
  so does a white wing in sunlight, with no threshold: it is the same rule everywhere.

### Measured

| | |
| --- | --- |
| frame over the hangars, 6.7 M triangles, 1920x1080 | 14.7 ms (68 a second) |
| 2560x1440 / 3840x2160 | 20.5 ms (49 a second) / 37.2 ms (27 a second) |
| the aircraft's own camera, 1280x720 | 9.6 ms |
| standing on the apron among the parked aircraft, 1920x1080 | 19 ms |
| over a car park, 45 m off, 1920x1080 | 24 ms |
| model step and pose read, per frame | 1.0 ms median, 3.2 ms at most |
| start: meshes and kernels loaded, model compiled | 5.1 s |
| building the scene from the survey, once | a minute or two (not timed again) |

Measured without a window (`harness/fly.sh --at 206 --frames 120 --out shot.png`), on the
laptop GPU of the other results. In the window the loop costs the same, and frames wait
for the display: 60 a second presented at 1920x1080. What the day's work cost: with
trees and buildings as models and no cast shadows the 1080p frame took 8.7 ms and 4K
23.5 ms. The two sun views added about 2.5 ms (they started at 18 ms: drawing the far
view only when the sun moves, a vertex kernel that works out nothing but position, and a
one-hash leaf pattern for casters brought that down), occlusion 0.8 ms, the parked
aircraft and glare the rest, and the cars 1.7 ms (the three sizes took 13.0, 18.7 and
35.1 ms before the cars). 4K is no longer near 60 a second.

### The host's part

Two things were added to the host for this, neither of them shading. A `[[scatter]]`
entry draws one mesh at many places (a file of position, attitude, scale and tint), at
the level of detail each place's distance from a scene point calls for; `instance.scale`
is a new input source. And a raster pass may name a fragment output as `cut`: primitives
whose material alpha is below one are drawn by a second pipeline that discards the
fragments the kernel says to, which is how a card shows only its leaves.

Cast shadows added four more, again none of them shading. A target may be `r32float`.
A `[[draw]]` or `[[scatter]]` may say `casts = false`, and a raster pass `draws =
"casters"` draws the rest. A raster pass may name scene values under `refresh`: it is
drawn on the first frame and then only when one of them changes. And a frame may have 16
once-a-frame kernels and 40 targets (it was 8 and 20).

The cars added one: a material whose name ends in `(as is)` keeps its own color where a
scatter's place has a tint, so that the tint colors a car's paint and not its glass.

### Not done

- **Watched by a person.** With the session unlocked the window reports 60 frames a
  second presented at 1920x1080 (the display's rate; the loop takes 13 ms). Nobody has
  yet watched it for what motion shows. Four consecutive frames of a clip were compared
  and the shadows held still, which is not the same as watching. The key bindings were
  checked against the model (stick signs, throttle), not by hand; the sun's keys were
  checked by setting the same scene value from the command line.
- **Shade is darker and bluer than the photograph's.** The photograph has shade at 0.20,
  0.25, 0.32 of sunlit ground; this rendered 0.07, 0.12, 0.21 with the haze at 2e-5 and
  0.10, 0.15, 0.23 at 5e-5 (it is now 6e-5, not measured again). Shade here gets the
  sky's light and nothing bounced off sunlit ground and walls. How much of the difference
  that is, is not known: a clear sky gives shade about what is rendered, and an aerial
  photograph is usually processed to lift its shadows.
- **Occlusion is of what the picture shows**, within 1.6 m: nothing behind the camera or
  hidden by something else counts, and a large overhang does not darken what is under it.
- **The exposure follows the sun, not the picture.** It is worked out from the light on
  open level ground, so a view that is mostly shade, or mostly sky toward a low sun, is
  not corrected for: toward a sun 12 degrees up the sky is white. There is no night:
  below the horizon there is no light at all. Trees more than 80 m outside the patch cast
  no shadow (the far view is the patch), and the ground itself casts none: a hill does
  not shade a valley.
- **Walls are invented.** Doors, windows, cladding and colors are what such buildings
  usually have, not what these have. Six buildings the summer survey has and the March
  photograph does not stand on what the photograph shows as bare ground. One hangar's
  roof is modelled too low on its north side, and a grey band of its photographed
  shadow is left on the ground beyond the shadow it casts.
- **Not every aircraft is a model.** 36 are; a jet of about 27 m span by the terminal and
  a few the detector missed are still paint on the ground.
  The models are three types in five liveries, not the types that were parked there.
- **Cars are found roughly.** About one in three is missed and stays a picture on the
  pavement beside the models, mostly pale cars on pale concrete. A few things are taken
  for cars that are not: tanks in a yard, dark patches by the railway. Which kind stands
  where is chosen by the room it has and by chance, and which way it faces by chance;
  dark cars are over-counted, since a car too dark to read a color from is drawn dark.
  The models are plain: no mirrors, no door lines, wheels without spokes. Free car models
  were looked for online first; those found were toys in style, so these were built.
- **Trees change level of detail** at 150 m and 500 m from the aircraft without a blend.
  A view from inside the tree line takes 22 ms at 1600x900.
- **Take-off, landing and ground contact** were not tried; the flight starts in the air.
- The scenery's photograph beyond the patch is 0.6 to 6 m a texel and looks it from low.
- Nothing here is differentiable or on CUDA; the SLAM cameras above are separate kernels.

## On upstream main (2027-01-01)

The branch was rebased from `ce473b156` onto main `ac883e750` (53 commits later, rumoca 0.12.0) and
run against a build of that main. Three things had to change:

- **The Sport Cub's plant was rewritten upstream** (new contact model, other names). The flight
  models read `plant.position`, `plant.quat`, `plant.velocity` and `plant.gyro` where they read
  `plant.p`, `plant.q`, `plant.v_w` and `plant.omega`. The flight is the same one: over the first
  60 s the new path stays within 0.43 m of the old.
- **A public variable must be an input, an output or a connector** (rumoca's ER051). The
  airframe's propeller angle moved to its protected section.
- **A table argument is copied when the same call has an expression among its arguments.** In
  `WorldSensorPixel` and `WorldSensorTrace` the pixel's angle was written inside the call; with
  0.12 the CUDA target then writes out every table element by element and fails on a table of
  over ten thousand elements. The angle is now a variable of its own. This looks like a loss
  upstream rather than a rule, and is worth reporting there.

`targets/cuda-pixel` was assembled again from main's `cuda-ode` (two of its partials changed);
`targets/wgsl-pixel` came out the same.

Checked on main:

| Check | Result |
| --- | --- |
| `harness/run.sh` | kernel against the CPU reference 111.14 dB, 24 of 27 probes compile, as before |
| All 30 display kernels | compile; 25 come out a little smaller |
| f16_deferred, farm, harbor, airfield, g1_march, harbor_learned at 1280x720, 60 frames | every pixel equal to the picture from the old compiler's kernels |
| `harness/trace.sh RumocaScenes.G1March 10` | equal to the old trace to 3e-14 |
| `harness/fly.sh --at 206 --frames 30 --out` | the airfield renders; the aircraft is a little elsewhere, as the path says |
| `cuda_parity.py`, `cuda_sensor.py`, `cuda_mesh.py`, `cuda_bodies.py`, `sensor_models.py` | pass |
| `world_terrain.py` | PASS (it needs 20 GB for its own arrays, not 12) |
| `pose_recovery.py` | gradient against central differences to 1e-7 relative; camera recovered to 9e-11 m, box to 4e-8 m |
| `mesh_gradient.py` | gradient against central differences to 2.4e-9 |

Not run again on main: the learned resolve's training (`learn/train.py`), `mesh_pose.py`, the flight
recordings and the SLAM scoring (`flight_sequence.py`, `flight_slam.py`, `slam_sequence.py`), and
the live window. The frame times in this file are from before the move; on the day of the move
the machine's NVIDIA driver was waiting for a restart and the display ran on the integrated GPU,
so no frame time was measured.

## Findings for Phase 1

1. **Upstream's rendering target cannot express a renderer.** `wgsl-function` rejects every
   array-valued equation, `for` equation, and function containing a loop, including
   upstream's own documented proof `Rumoca.Rendering.Examples.Pixel`. The compiler can lower
   all of these; `wgsl-ode` prints them through its typed owners. `wgsl-pixel` reuses that.
2. **Generated code was about 19x slower than direct WGSL. Closed; see below.**
3. **Model-level array construction is not handled in the lane refresh.** `{a,b,c}` in an
   equation fails with `scalar op TensorConcatenate`. The same expression inside a function
   works, so `FramePixel` builds its camera ray in a function.
4. **Per-lane storage does not scale to pixels.** `wgsl-ode` gives each lane its own slice of
   global buffers, which at 1080p would be about 2 GB of workspace. `wgsl-pixel` uses
   invocation-private storage instead.
5. **The slot table is scraped from generated text.** The host reads `const rumoca_p_*`
   lines and infers array extents from the next slot. The compiler should emit a checked
   description with shapes.
6. **Per-pixel inputs are a host convention.** `row`, `col`, `width`, `height` are recognized
   by name. The target should declare which inputs vary per invocation.

## How the 19x gap closed (Phase 1, first step)

Each cause was isolated by measurement before it was changed. 1080p frame time:

| Step | ms | What changed |
| --- | --- | --- |
| Phase 0 | 40.1 | Arrays in one shared workspace, addressed by frame-relative cell |
| Local arrays, passed by value | 37.5 | No gain: every region call copied its captured arrays, twice per loop iteration |
| Local arrays, passed by pointer | 10.4 | Calls copy nothing; a loop carry that is read and written goes through one temporary |
| No wgpu loop guards | 1.25 | wgpu adds a termination guard to every loop; this kernel has about 250 |
| No wgpu bounds clamping | 0.41 | Equal to the hand-written kernel |

- The storage change is `targets/patch_locals.py`: exact, counted replacements on upstream's
  printer, which funnels array access through three macros. It fails loudly if upstream moves.
- Dropping wgpu's checks is sound for this kernel because the compiler fixes every trip count
  at translation and either proves or checks every runtime subscript. It is a host setting, so
  a browser, which always enforces its own checks, will be nearer the `all` row. The printer
  now also emits no loop for a scalar result, which cut the `all` row from 10.4 to 8.5 ms.
- A hand-written experiment showed the shared workspace alone costs 8x
  (`harness/experiments/baseline_workspace.wgsl`), so the storage change matters even though
  wgpu's loop guards hid it here.

Open after this step: the scene is now too small to separate the two kernels, so the next
benchmark needs real geometry; and the `all` row is the number to improve for the browser.
