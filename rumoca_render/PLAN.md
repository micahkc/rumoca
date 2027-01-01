# Rumoca-native rendering: plan to beat Unreal

Date: 2026-12-28. Based on origin/main `ce473b156`; the code moved to main `ac883e750` on 2027-01-01 (README, "On upstream main").
Status: Phase 0 and the first step of Phase 1 (codegen overhead) done on 2026-12-28 in `rumoca_render/` (outside the checkout); see section 8.
Nothing is agreed upstream. Later phases are not started.

## 1. Goal

Rumoca renders its own worlds with no game engine underneath. Image formation is written in
Modelica, compiled by rumoca, and executed by a thin rumoca-owned host. Bevy and Three.js are
removed from the rendering path.

"Beat Unreal" has to be a measurement, so the plan fixes three scoreboards:

| Scoreboard | Metric | Why rumoca can win |
| --- | --- | --- |
| A. Sensor simulation | Error against a path-traced reference at a fixed frame budget; timestamp correctness of camera samples; bit-reproducible replays | Renderer and physics share one model and one clock. Unreal's renderer is decoupled from its physics tick and is not deterministic. |
| B. Learning throughput | Rendered environment-frames per second across N batched environments on one GPU; availability of image gradients | Kernels are stateless and batchable by construction; the compiler can differentiate them. Unreal has no gradients and poor batching. |
| C. Visual quality | Perceptual error (FLIP) against reference at 60 Hz on a fixed scene set, same GPU, versus Unreal 5 on the same assets | This is Unreal's home ground. Parity comes late (phase 6); the learned upscaler and denoiser are how a small team closes the gap. |

A and B are winnable early and are where Unreal is weak. C is the long road. The phases are
ordered so that each one improves at least one scoreboard on its own.

## 2. What "native" means

Three layers, with a hard rule about what may live in each.

| Layer | Contents | Language |
| --- | --- | --- |
| Models | Cameras, lenses, materials, lights, visibility, atmosphere, temporal accumulation, denoising, the upscaler network, post-processing, and the frame graph that connects them | Modelica, in `modelica/Rumoca/Rendering` |
| Compiler | Lowering those models to GPU stages and compute passes; differentiation; resource layouts; the checked frame-graph description | Rust, existing `rumoca-phase-*` crates plus new targets |
| Host | Open a window, create a GPU device, allocate the buffers the description names, upload assets, run the passes in the stated order, present | Rust, one new crate, no rendering decisions |

The host is the only non-Modelica piece, and it contains no shading, lighting, culling policy,
or image math. If a pixel's value depends on it, it belongs in a model.

The host needs a GPU API. Recommended: `wgpu` directly (it already arrives through
`rumoca-view`'s `gpu` feature, and `naga` is already a compiler dependency), with `winit` for
windows. That gives Vulkan, Metal, DX12 and WebGPU from one code path, so the browser and
desktop share the same compiled passes. This is a dependency on a GPU abstraction, not on an
engine. See decision D2.

## 3. Where things stand

Already in the tree:

- `modelica/Rumoca/Rendering` (about 1,300 lines): ray–triangle, a diffuse sphere path tracer,
  ocean and sky, texture sampling, edge-coverage models for differentiable visibility.
- `wgsl-function` target: one binding-free WGSL function per Modelica kernel. `wgsl-ode` and
  `cuda-ode` targets for simulation on the GPU.
- `modelica/Rumoca/NeuralNetworks`: `conv2DSame`, `depthwiseConv2DSame`, `maxPool2D`, `dense`,
  activations. Inference only.
- `crates/rumoca-view`: a winit + egui window that already runs without Bevy, plus glTF and
  image loading behind `chart-tools`.
- `Rumoca.Simulation.Core` and `Systems.Render`: the entity table (`id`, `meshId`, `pose[n,7]`)
  the renderer consumes. `Rumoca.GUI`, `rumoca-input-*` for controls.
- `docs/dev-guide/src/runtime/rendering.md`: the upstream design, which already calls for
  Modelica kernels, explicit pass and buffer interfaces, and a checked deployment description.

What Bevy does today that must be replaced:

| Bevy role | Replacement |
| --- | --- |
| Windowing, swapchain, frame loop | New host crate on `wgpu` + `winit` |
| Mesh and texture assets, glTF | Loader from `rumoca-view`, uploaded to resident buffers by the host |
| PBR, lights, shadows, tonemapping | Modelica models (phase 2) |
| ECS scheduling of render systems | The compiled frame graph; simulation ECS is already Modelica |
| UI, picking, text | `Rumoca.GUI` + egui in `rumoca-view` |
| Multiplayer, audio, launcher | Not rendering. Move to the host shell in phase 7; out of scope until then |

Gaps:

- No graphics-stage or compute-pass targets; only a callable function.
- No frame graph, no GPU-resident sensor buffers.
- Nothing temporal: no jitter, motion vectors, history, reprojection.
- No acceleration structure, so ray tracing is limited to a handful of primitives.
- No training path for networks inside rumoca. Not verified: whether reverse-mode
  differentiation is available for kernels (SPEC_0051 covers forward-mode Jacobians).
- Not verified: whether data-dependent array indexing in kernels lowers to indexed loads on
  the GPU targets. Earlier it expanded to select chains, which would make BVH traversal and
  texture fetches unusable. `linear_op/load_index_classes` suggests this was addressed.

## 4. Phases

Each phase ends with something runnable and a number on a scoreboard.

### Phase 0 — Measurement and the host skeleton

- Fix the benchmark set: three scenes already in the repo (articulated figure, Ocean World,
  Indianapolis) and one asset-heavy scene exported to both rumoca and Unreal 5.
- Build the reference: extend `PathTracing.mo` enough to render the benchmark set offline on
  the CPU. Slow is fine. Every later phase is scored against it.
- Build the harness: frame time, FLIP and PSNR against reference, replay determinism check.
- New crate `rumoca-render`: window, device, one fullscreen compute dispatch of an existing
  Modelica pixel kernel, present. No Bevy in its dependency tree.
- Answer the two "not verified" questions above with small repros.

Exit: the `Rendering.Examples.Pixel` proof runs in a native window through `rumoca-render`,
and the harness produces a report for it.

### Phase 1 — Compiler targets for real passes

- `wgsl-stage` target: vertex and fragment entry points with declared bindings, generated from
  Modelica kernels plus target settings.
- `wgsl-compute` target: image and buffer dispatch with storage textures and workgroup sizes.
- Frame-graph description: a checked artifact listing passes, buffers, formats, shapes,
  clocks, and ordering. The host executes it and nothing else. This is the "deployment
  description" `rendering.md` already asks for.
- Single-precision arithmetic for these targets (ties to SPEC_0057).
- Texture sampling and buffer loads as first-class operations in lowering.

Exit: a two-pass frame (geometry, then shading) described entirely in Modelica compiles and
runs. Needs a spec, see D1.

### Phase 2 — Rasterized worlds without Bevy

- Visibility buffer (triangle ID + depth), then deferred shading in a compute pass. This keeps
  shading in stateless per-pixel kernels, which is what the compiler is good at.
- Materials as Modelica models: a standard metallic-roughness BRDF, image-based lighting,
  directional and local lights, cascaded shadow maps.
- Reuse `OceanSky`, `OceanEnvironment` and the atmosphere models for sky and ambient light.
- Sensor outputs as declared channels: linear radiance, metric depth, normals, object IDs.
  Exposure and tonemapping stay in a separate presentation pass.
- Batched cameras: N views of N environments from one set of resident buffers.

Exit: Ocean World and Indianapolis run in `rumoca-render` at the quality of today's Bevy mode.
First scoreboard B number. Bevy's render path can now be switched off by default.

### Phase 3 — Temporal core

- Sub-pixel camera jitter as part of the camera model.
- Motion vectors computed from consecutive pose snapshots. The simulator knows the poses
  exactly, so these are analytic and correct at disocclusions and for articulated bodies.
- History buffers and reprojection in the frame graph (first use of state across frames).
- A conventional temporal anti-aliasing and upscaling pass, written in Modelica. This is the
  baseline the learned upscaler must beat.

Exit: stable 2x temporal upscale on the benchmark set, scored against reference.

### Phase 4 — Ray tracing

- BVH build over resident geometry; refit for moving bodies from the pose table.
- Wavefront path tracer in compute passes (ray queues, not one large kernel), per
  `rendering.md`.
- Hardware ray queries where the device offers them, behind the same Modelica interface.
- Ray-traced shadows, reflections and ambient occlusion feeding the raster frame first; full
  path tracing as a mode second.
- Reservoir resampling for direct light once the many-lights scene needs it.

Exit: the GPU path tracer matches the CPU reference within noise on the benchmark set, and
the hybrid mode beats phase 2 on scoreboard C.

### Phase 5 — Learned reconstruction

This is the upscaler asked for (read here as DLSS-style temporal super-resolution), plus
denoising for phase 4, as one network family.

- Dataset: low-resolution jittered frames with depth, normals, motion vectors, paired with
  high-sample-count reference frames. All produced by rumoca from simulated trajectories, so
  the supply is unlimited and the labels are exact.
- Network: a small kernel-predicting convolutional model built from `Rumoca.NeuralNetworks`,
  with the temporal accumulation from phase 3 kept explicit and the network predicting blend
  weights and filter kernels. This is more stable and far cheaper than predicting pixels.
- Training inside rumoca: reverse-mode differentiation of the network and loss, executed on
  the GPU through the compute target. Needs the gradient support flagged in section 3. An
  export to an external framework may be used to cross-check gradients, not to ship weights.
- Inference: the same Modelica model lowered to compute passes, half-precision where it
  holds up.
- Train per-content as well as generally. Unreal ships one general upscaler; rumoca can fit
  one to a specific world because it owns the generator.

Exit: learned upscale beats the phase 3 baseline at equal cost, and the learned denoiser makes
one-sample-per-pixel path tracing usable at 60 Hz on the benchmark set.

### Phase 6 — Scale

The part of Unreal that is hard to match. Larger than phases 0–5 combined.

- GPU-driven culling and draw submission; clustered geometry with continuous level of detail.
- Streaming of geometry and textures; virtual texturing.
- Dynamic global illumination at scale (a radiance cache or probe field fed by phase 4).
- Skinned meshes, particles, volumetrics, decals, transparency ordering.
- Asset pipeline: import, baking, compression, a content cache.

Exit: the asset-heavy scene runs at 60 Hz with scoreboard C at or above Unreal 5 on the same
GPU.

### Phase 7 — Retire the engines

- Move launcher, HUD, multiplayer and audio from `rumoca-bevy` to the native host shell.
- Port the browser viewer from Three.js to the same compiled passes on WebGPU.
- Delete `crates/rumoca-bevy` and `packages/sim/viewer/threejs_renderer`.

This can start any time after phase 2 and runs in parallel with 3–6.

## 5. Order and dependencies

```
0 ─ 1 ─ 2 ─┬─ 3 ─┬─ 5
           │     │
           ├─ 4 ─┘
           ├─ 6
           └─ 7
```

Phases 0–2 are strictly sequential and are the critical path. After phase 2, temporal (3),
ray tracing (4), scale (6) and engine retirement (7) can proceed independently. Phase 5 needs
3 for its inputs and benefits from 4 for the denoising half.

## 6. Risks

- **Compiler expressiveness.** Kernels need bounded loops with data-dependent exits, indexed
  loads, and integer and bit operations. If lowering expands these instead of emitting them,
  shaders will not compile at useful sizes. Phase 0 tests this before anything else is built.
- **Training in-compiler.** Reverse-mode through convolution stacks on the GPU is new work in
  the compiler. If it slips, phase 5 slips; phases 3 and 4 still deliver.
- **Phase 6 is open-ended.** Scoreboard C at Unreal parity on arbitrary content is a very
  large amount of engineering. Scoreboards A and B do not depend on it.
- **Modelica as a shading language.** It has no native notion of textures, samplers or
  per-stage interpolation. The target settings must carry that without leaking host concepts
  into models. Getting this boundary wrong makes the models unportable.
- **Upstream direction.** Main currently invests in the Bevy host (`bevy-native-host.md`,
  SPEC_0058 names it). This plan reverses that for rendering.

## 7. Decisions needed

- **D1. Upstream agreement.** AGENTS.md requires a spec before work without one. Phase 1
  needs a new spec for render targets and the frame-graph description, and the Bevy removal
  needs maintainer agreement. Either propose it upstream first, or prototype phases 0–1 in the
  fork and bring results.
- **D2. GPU API.** `wgpu` (recommended: portable, browser included, already in the tree) or
  raw Vulkan (full hardware ray tracing and mesh shaders sooner, desktop only, much more host
  code).
- **D3. First scoreboard.** Which of A, B or C the first public result should target. This
  sets which benchmark scenes get built in phase 0.

## 8. Phase 0 results (2026-12-28)

Code and harness: `rumoca_render/` beside this file. `harness/run.sh` reproduces everything.
Defaults taken for the open decisions: prototype outside the checkout (D1), `wgpu` (D2),
scoreboards A and B first (D3).

Exit criterion met, with one change: the kernel is `Rumoca.Rendering.Software.pixel`, the
function behind upstream's CPU reference frame, because `Examples.Pixel` does not compile.

| Check | Result |
| --- | --- |
| Native window, no Bevy in the dependency tree | Presents at display rate (57-60 frames/s at 1280x720) |
| GPU against CPU reference from the same Modelica | Worst error 7.9e-5, PSNR 108 dB, 0 faulted pixels |
| Throughput, generated kernel | About 52 Mpixel/s; 1080p in 40 ms |
| Throughput, hand-written WGSL baseline | About 1,000 Mpixel/s; 1080p in 2 ms |
| Language probes reaching the GPU | 22 of 24 with the new `wgsl-pixel` target; 4 of 24 with upstream `wgsl-function` |

The two "not verified" questions from section 3:

- **Indexed loads:** answered yes. Loops, early exits, slices and array reads indexed by a loop
  variable lower to real loops and indexed loads. A subscript computed from a Real input
  (`integer(k)`) is refused as an event; an Integer-typed index path is still untested.
- **Reverse-mode differentiation of kernels:** not answered. Both WGSL targets declare
  `reverse_ad = false`. This remains the main risk for phase 5.

Not done from the phase 0 list: the benchmark scene set beyond the articulated figure, the
Unreal comparison scene, the extended CPU path-traced reference, and FLIP scoring.

Changes to phase 1 that follow from this:

1. Start from `wgsl-pixel`, not `wgsl-function`. The typed-owner path already carries arrays,
   loops and calls.
2. Add a codegen step before new pass types: emit typed-function values as locals. The
   measured gap to close is 19x.
3. Handle array construction at model level in the lane refresh.
4. Have the compiler emit the slot description with shapes and per-invocation inputs.

## 9. Phase 1, step 1: codegen overhead (2026-12-28)

Done in `rumoca_render/targets/` without changing the rumoca checkout. The generated kernel
went from 40.1 ms to 0.41 ms at 1080p and is within 2% of hand-written WGSL at 8K (about
4,900 Mpixel/s). The image still matches the CPU reference (worst error 5.2e-5).

Three causes, each measured separately (table in `rumoca_render/README.md`):

1. Arrays lived in one shared workspace. Now each array value is a function-local array and
   calls pass pointers.
2. wgpu injects a termination guard into every loop. The host now compiles compiler output
   as trusted, which is sound because trip counts are fixed at translation.
3. wgpu clamps every dynamic index. Also off by default, on the compiler's subscript proofs
   and checks.

Consequences for the rest of Phase 1:

- The browser path cannot turn off items 2 and 3. With all checks on the kernel takes 8.5 ms
  against 2.0 ms hand-written. Fewer emitted loops (unrolling short fixed loops in the
  printer) is the lever there.
- The storage change is a patch over upstream's printer. It should become a printer option
  upstream; until then `patch_locals.py` stops the build if the upstream template moves.
- The single-figure scene no longer separates generated from hand-written code. The mesh and
  BVH work in phases 2 and 4 needs a heavier benchmark scene first.

Remaining Phase 1 items, not started: vertex and fragment stage targets, multi-pass frame
graph description, compiler-emitted slot description, model-level array construction in the
lane refresh.

## 10. Phases 1 to 3: frames, meshes, temporal core (2026-12-29)

All of this lives in `rumoca_render/`; nothing in the rumoca checkout changed.

**Frame graph.** A TOML manifest names kernels (Modelica models), render targets and passes
(`once`, `raster`, `pixel`) and says where each kernel input comes from: a scene value, the
output of a once-per-frame kernel, a vertex attribute, an interpolated vertex output, a texel
of a target (this frame's or last frame's), or unfiltered texel taps. The host generates one
WGSL entry point per pass that copies those values into the kernel's inputs, calls it, and
writes its outputs to clip position, varyings or targets. Cameras, jitter sequence,
transforms, shading, sky, reprojection, reconstruction filters and tone mapping are Modelica.
The host's own arithmetic is limited to fetching: index math for texel reads, a bilinear
fetch, and mip generation for loaded textures.

**Meshes.** glTF worlds from `modelica/packs/RumPakStd` render through the GPU rasterizer with
base color textures, vertex colors and per-primitive materials. `City.glb` does not load:
its textures are WebP.

**Deferred pipeline** (`scenes/deferred.template.toml`): camera (once) → G-buffer (raster) →
shade with sky and motion (pixel) → reproject (pixel) → temporal resolve (pixel) → display
(pixel). The first three can run at a fraction of the presented size.

Frame time, RTX 2000 Ada laptop GPU, headless, all six passes:

| Scene | Triangles | 720p | 720p from 50% | 4K | 4K from 50% |
| --- | --- | --- | --- | --- | --- |
| harbor | 0.66 M | 1.33 ms | 0.89 ms | 9.08 ms | 5.51 ms |
| airfield (farm + 6 aircraft) | 1.05 M | 1.47 ms | 1.11 ms | 8.71 ms | 6.32 ms |

**Temporal quality.** PSNR against a 16-sample-per-pixel reference (4x supersampled, box
filtered), after 64 frames, through one fixed display curve. "Moving" orbits the camera
0.002 rad per frame, one to three pixels of image motion per frame.

| | harbor still | harbor moving | airfield still | airfield moving |
| --- | --- | --- | --- | --- |
| native, one sample per pixel | 30.48 | 30.28 | 38.11 | 38.35 |
| native + temporal resolve | 39.05 | 36.02 | 45.90 | 43.83 |
| 67% spatial only | 31.54 | 33.71 | 39.49 | 40.54 |
| 67% + temporal resolve | 37.50 | 34.51 | 43.92 | 42.10 |
| 50% spatial only | 29.05 | 32.62 | 37.54 | 39.18 |
| 50% + temporal resolve | 35.20 | 33.27 | 42.24 | 40.58 |

Rendering a quarter of the pixels and resolving temporally scores 3 to 5 dB above native
rendering without it, still and moving, on both scenes.

**Bugs the scoreboard caught.** Each of these produced a plausible image and a bad number:
history coordinates stored at half precision (0.6 pixel of error, smeared history; fixed by a
32-bit target); the jittered projection built with the rendered size's aspect ratio instead
of the presented one (0.17 pixel of false motion at non-integer scales); a one-sample
baseline that was silently blending history. Reprojection itself was checked directly: world
positions fetched through the history coordinates agree with this frame's to 0.5 mm median.

**Not done in these phases:** shadows, transparency and alpha-tested foliage, normal and
roughness maps, skinned or moving objects (motion vectors assume a static world and a moving
camera), disocclusion handling beyond the history clamp, GPU-driven culling, ray tracing
(Phase 4). Scoreboards A (sensor simulation) and B (learning throughput) have no new numbers.

## 11. Phase 5, first step: a learned resolve trained with rumoca's adjoint (2026-12-29)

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

**What this is not yet.** It is a learned correction to a hand-written resolve, not a
convolutional reconstruction network: it sees one pixel's features, not an image. It was
trained on one scene for half an hour. It has no handling of moving objects. Training steps
recompile a model with the batch as literals; a native training loop would need the
gradient as a compiled function (both WGSL targets declare `reverse_ad = false`).

## 12. Next

1. Motion vectors for moving bodies (pose now and last frame per instance), then
   disocclusion detection from depth, so the resolve is correct for simulation scenes.
2. Shadows and alpha-tested foliage in the G-buffer; normal and roughness maps.
3. Train the resolve on more scenes and speeds with the pool kept across runs; add the
   close-up case that regressed. Then a small convolutional network over the rendered
   neighborhood, using `Rumoca.NeuralNetworks`.
4. Reverse-mode output from the compiler for kernels, so training runs on the GPU.
5. Scoreboard A: camera and depth sensor output per second for N cameras, against the
   Bevy host and against Unreal.
6. Upstream: the tuple-equation rejection, `--wrt` not filtering in steady mode, the
   objective value missing from the gradient JSON, WebP textures.

## 13. One plan for visuals and for training (2026-12-29)

This section replaces section 12 as the ordering. It ties three bodies of work together:
upstream's CUDA robot training, upstream's `Rumoca.Rendering`, and `rumoca_render/`.

### 13.1 What exists (checked on origin/main at #1152)

| Piece | Where | Runs on | State |
| --- | --- | --- | --- |
| Robot training (G1, AgiBot, MicroDuck) | `rumoca-exec-cuda`, `cuda-ode` target, `examples/benchmarks` | CUDA | Working; policies read 32 to 76 numbers per robot, no images |
| Image math library | `modelica/Rumoca/Rendering` (ray–triangle, sphere path tracer, ocean, sky, planet, visibility edges) | WGSL via `wgsl-function`; CPU reference | Working; drawn by the Three.js viewer and the Bevy host |
| Scene contract | `Rumoca.Simulation.Systems.Render`: `id[n]`, `meshId[n]`, `pose[n,7]` | any host | Working in Bevy and Three.js |
| Standalone host, frame graph, meshes, temporal and learned resolve | `rumoca_render/` | WebGPU via `wgpu` | Working; static worlds only; reads its own TOML, not the scene contract |
| Placement of one model across devices | `docs/dev-guide/src/runtime/rendering.md` | — | Described as design; I found no implementation |

Two facts drive the plan:
- The trainer and the renderer use different GPU interfaces (CUDA and Vulkan/WebGPU) and
  share no buffers.
- `cuda-ode` already launches a compiler-issued "pointwise Map": one stateless kernel per
  world. A camera is the same shape of work: one stateless kernel per pixel.

### 13.2 The design: one set of kernels, one scene, two placements

- **Kernels** are Modelica functions, written once: camera, visibility, shading, sensor
  model, resolve, networks.
- **Scene** is the upstream entity table plus shared geometry and materials by ID. Both
  placements read it; neither reads a model's name.
- **Display placement** (the Unreal goal): kernels compile to WGSL, hardware rasterization,
  full resolution, temporal and learned upscaling, one or a few cameras.
- **Sensor placement** (the training goal): the same kernels compile to CUDA Maps, one
  invocation per pixel per camera per world, small images (for example 64x64 to 160x120),
  thousands of cameras, output left in device memory for the learner.
- **Reference**: the path tracer, extended to triangles, is the offline truth both
  placements are scored against.
- **Gradients**: the compiler's reverse mode serves both the learned resolve and image
  losses in training.

What the two placements share is everything except visibility. Display uses the hardware
rasterizer. Sensors on CUDA cannot, so they need ray casting against the scene (a BVH for
meshes, analytic shapes for robot collision geometry). Shading, sensor and camera kernels
are identical.

### 13.3 Order

Stage A. Join the scene (prerequisite for everything else)
1. Rebase `rumoca_render/` kernels onto current main and move them to
   `Rumoca.Rendering` naming, so there is one library, not two.
2. Make the frame graph read the upstream entity table (ids, mesh ids, poses per frame)
   instead of a TOML instance list. Exit: the G1 or AgiBot replay draws in `rumoca_render/`.
3. Per-instance previous pose, motion vectors for moving bodies, disocclusion from depth.
   Exit: a walking robot shows no ghosting; temporal scoreboard rerun with motion.

Stage B. Sensor cameras for training (smallest path to a training result)
4. Compile one pixel kernel (camera ray + analytic shapes + depth/ID/color) through
   `cuda-ode` as a Map. Exit: bit-level agreement with the WGSL and CPU versions.
5. Batched launch: W worlds x C cameras x H x W pixels, poses read from the resident
   physics state, images written to a device buffer. Exit: scoreboard A, images per second
   against MuJoCo Warp's and Isaac's batched renderers at 64x64 and 160x120.
6. A depth-image observation in one existing task (G1 box carry is the candidate, since
   the box is what a camera would see). Exit: a policy trained from depth, and its cost per
   update next to the state-only one.
7. Triangle meshes on CUDA through a BVH built once per geometry, refit per frame.

Stage C. Visual quality (the Unreal goal)
8. Shadows, alpha-tested foliage, normal and roughness maps, WebP textures.
9. Path tracer over triangles as the offline reference; replace the 16-sample raster
   reference with it.
10. Convolutional resolve trained across scenes and speeds, with reverse-mode output
    from the compiler so training runs on the GPU.
11. Ray-traced effects in the display placement (shadows, reflections, ambient
    occlusion), reusing the BVH from step 7.
12. Scoreboard B against Unreal: equal-scene frame time and quality at 4K.

Stage D. Placement
13. The deployment description from the upstream design: a camera partition assigned to
    a device, with checked buffer hand-offs. Until then, the two placements are wired by
    hand in their hosts.

A, then B and C in parallel; C8 does not depend on B. D follows whichever of B5 or C11
first needs two devices in one model.

### 13.4 Decisions and risks

- **Where this lives.** Everything so far is outside the checkout and unreviewed. Stage A
  step 1 is the point to agree a home with the maintainers, because upstream owns
  `Rumoca.Rendering`, the scene contract and the CUDA runtime.
- **Hosts stay swappable (decided 2026-12-29).** The rumoca-native engine is one more
  host of the same contract, next to Bevy and Three.js, and later Unreal, Unity or Gazebo
  adapters (upstream SPEC_0058 already names those). It does not replace them. What must
  hold for that to be true:
  - A host only consumes the contract: the entity table, the mesh manifest, model-owned
    views and command intents. No host-specific data in a model.
  - Sensor images used for control or training always come from the rumoca kernels, never
    from the host's own renderer, so a result does not change when the host does.
  - Display-only features (upscaling, ray-traced effects) may differ per host. Generated
    WGSL can be reused by WebGPU hosts; an Unreal host would draw with its own renderer
    unless an HLSL target is added.
  - One fixture scenario runs on every host as the interoperability test.
- **Unverified.** Whether `cuda-ode` Maps accept a kernel with no states and per-pixel
  inputs as they stand (step 4 tests this first); how fast a software ray caster is next
  to hardware-rasterized batched renderers; interactive frame rate of the frame graph.
- **The upscaler does not help training.** Small sensor images are rendered at their
  final size. The learned resolve belongs to the display placement only.

## 14. Stage A and the first half of stage B: results (2026-12-29)

Details and tables are in `rumoca_render/README.md`, "Moving worlds and sensor cameras".

| Step of 13.3 | State | Evidence |
| --- | --- | --- |
| A1 rebase onto main, one library | Rebased 2027-01-01; one library not done | Runs on main `ac883e750` (README, "On upstream main"). Kernels are still in `RumocaRender.mo` and its neighbours, not in upstream's `Rumoca.Rendering`. |
| A2 read the entity table | Done for recorded results | `src/world.rs` reads `render.id/meshId/pose/nLinks/linkPose` from a `rumoca sim` result. The G1 draws from thirty link rows. Live stepping and upstream's `manifest.json` are not read. |
| A3 moving bodies, disocclusion | Done | Near moving bodies +5.5 to +7.2 dB over the static-world assumption; static scenes within 0.07 dB of before; frame time +10 to 16%. |
| B4 one pixel kernel through `cuda-ode` | Done | CUDA, WebGPU and CPU agree: 3e-8 in binary64, 7e-5 in binary32. Agreement is to rounding, not bit for bit. |
| B5 batched launch, images on the device | Partly | 4,096 worlds at 64x64 in 27 ms (149,000 images/s) for a depth, id and color camera. Poses come from a trace, not resident physics state. No comparison with MuJoCo Warp or Isaac yet. |
| B6 a policy trained from depth | Not started | |
| B7 meshes on CUDA through a BVH | Not started | |

What changed in the plan's assumptions:
- The risk "do `cuda-ode` Maps accept a stateless per-pixel kernel" is settled: the ordinary
  batch refresh does, without change to the compiler.
- A new cost appeared: as generated, that path is 250 times slower per pixel than WebGPU.
  Three text edits of the generated source (thread-stack workspace, binary32, inlining) bring
  it to within 2.3 times. They belong in a `cuda-pixel` target, the CUDA twin of `wgsl-pixel`.
- The learned resolve does not transfer to moving bodies (0.2 to 2.9 dB worse than the rule
  near them). Stage C10 has to train with moving bodies from the start.

Next, in order:
1. B5 remainder: read poses from the physics state the trainer already holds on the device
   (`rumoca-exec-cuda` buffers), and time it beside a physics step.
2. `cuda-pixel` as a directory target, so the three edits are printer choices.
3. B6: depth observations in G1 box carry.
4. A1 once main builds; then agree a home for the kernels and the host upstream.
5. Scoreboard A against MuJoCo Warp's batched renderer at 64x64 and 160x120.

## 15. The third use: SLAM on accurate scenes, differentiable (stated 2026-12-29)

The user's eventual goal: test SLAM algorithms on accurate scenes, with gradients through
the whole observation. This is a different customer from the display (looks, 4K, one camera)
and from policy training (thousands of tiny cameras): a few cameras, sensor-accurate, with
ground truth and derivatives. It answers the open question of section 13: sensor cameras
must see meshes, textures and lighting, not only simple shapes.

What already exists for it:
- Upstream `Rumoca.SLAM` (visual-inertial localization, mapping, loop closure, pose graph,
  and `SLAM.Simulation` with fixed scenes and synthetic RGB-D) and `Rumoca.Vision`
  (features, matching, registration, AprilTags, a D435 image profile). Sensor entities for
  RealSense D415/D435/D457 and Livox Mid-360 are in `RumPakStd`. I have read their names and
  package descriptions only.
- Upstream `Rumoca.Rendering` visibility-derivative models (`VisibilityEdge`,
  `SilhouetteSample`, `MeshEdgeSample`).
- Here: per-pixel depth, segment id and image motion (ground truth for depth, segmentation
  and optical flow), poses from the model, and a reverse-mode gradient of a kernel-level
  loss that agrees with central differences to 9e-11 (the upscaler training loss, 384 pixels, 3.6 s).

What "complete differentiability" can and cannot mean:
- Through shading, camera model, sensor model and pose where visibility does not change:
  ordinary reverse mode. Available per kernel on the CPU today.
- Through visibility (which surface a pixel sees): the plain derivative is zero or wrong at
  silhouettes. It needs an estimator (edge sampling or filtered coverage) with a stated
  contract. Research-grade; upstream has reference models, not a renderer.
- Through a whole frame on the GPU: not available. `cuda-ode` and `wgsl-ode` both declare
  `reverse_ad = false`. Gradients come from `rumoca sim --inspect objective-gradient`.
- Through the SLAM algorithm's discrete choices (which features match, whether a loop
  closes): not differentiable by nature; gradients hold between those decisions.

Changes to the order of section 13:
1. Move up: ray casting over triangle meshes with textures (C9, B7), because accuracy and
   derivatives both want one visibility method on every device.
2. Move up: sensor models as kernels (lens distortion, exposure, noise, rolling shutter,
   depth-sensor error), each with a CPU reference.
3. Move up: reverse-mode output from the compiler for kernels (C10's prerequisite).
4. Move down: the learned upscaler. It is a display feature and must never sit in a sensor path.
5. First milestone: render an RGB-D frame of a known scene, perturb the camera pose, and
   recover it by gradient descent on the image error using rumoca's own gradient. Then feed
   rendered frames with ground-truth poses to `Rumoca.SLAM` and report its trajectory error.

## 16. Triangle scenes, sensor models, gradients: results (2026-12-29)

Section 15's first milestone is met on the analytic scene and on the harbor, and rendered
sequences with ground truth now exist. Details, commands and tables are in
`rumoca_render/README.md`, "Triangle scenes, sensor models and gradients".

| Item (section 13/15 name) | Result |
| --- | --- |
| Rays over triangle meshes with textures and sun shadows (C9, B7) | `RumocaRays.mo`. CUDA binary64 equals `rumoca sim` to 4e-15 m; on the harbor (663,654 triangles) 99.98% of pixels within 0.1% of the rasterizer's depth. 1,024 cameras at 64x64: 84 ms. |
| A CUDA target for pixel kernels | `targets/cuda-pixel`, assembled from upstream's `cuda-ode`. `FramePixel` at 1080p: 0.95 ms (99.8 ms as `cuda-ode` generates it). Binary32 and resident tables are still text edits of the generated source. |
| Moving bodies as meshes in the ray kernel | Each body keeps its own hierarchy and frame; a pose row per body. The G1's 30 link meshes (36,567 triangles) from its pose trace: identical to host-placed triangles on every pixel of a 640x480 image; 1,024 worlds at 64x64 in 103 ms. |
| Sensor models as kernels | Pixel area, repeatable noise, stereo depth error, shot and read noise, lens distortion (checked against OpenCV), rolling shutter (checked against still images). Exposure response and motion blur are not modelled. |
| Pose recovery by descent with rumoca's gradient, analytic scene | Camera from 0.176 m, 4.05 deg to 6e-8 m; a box from 0.167 m, 7.8 deg to 4e-8 m. |
| The same on the harbor | Camera from 0.141 m, 0.41 deg to 2.3e-5 m, 9e-5 deg; 102 gradients at 21 s. |
| RGB-D sequences with ground truth, TUM layout | Five sensors over a 33 m path; self-consistent to 1.5e-8 m; OpenCV frame-to-frame odometry drifts 3.5% to 5.7% on them. |
| Rendered frames into upstream `Rumoca.SLAM` | Not done. `RGBDFastSLAMInitialize` at 80x60 through `cuda-ode` hit the 10 GB cap after 124 s. |

What changed in the assumptions:

- **A gradient's cost need not grow with the scene.** The kernel reports which triangle each
  pixel saw, which one hides the sun, and the texture coordinate; rumoca differentiates the
  same function over those alone. This is exact wherever a small pose change keeps the same
  triangle, which is the same condition the whole-scene derivative needs.
- **The error being minimized matters more than the derivative.** The derivative was right
  at once (2e-9 against central differences). Descent on the harbor needed depth compared
  as disparity, pixels away from silhouettes, and a bound on each pixel's error that
  tightens in stages. A color error from one ray per pixel on unfiltered textures is too
  rough to use.
- **rumoca's adjoint time grows faster than the number of equations** (4 pixels 1.2 s, 12
  pixels 14 s). Gradients run as many small processes, about 0.1 s per pixel. Whole-image
  gradients at 640x480 need a derivative kernel on the device (section 15, item 3).
- **The kernel language has no element assignment at a runtime index**, so the hierarchy
  walk is stackless. Computed-index reads and `while` loops compile on CUDA and WGSL.
- **One ray per pixel is the wrong image for a tracker**: integrating the pixel's area cuts
  odometry's error per step by a third.

Next, in order:

1. Done the same night: moving bodies as triangles in the ray kernel (table above). What is
   left of it: a hierarchy over the bodies (every ray now tests all thirty bounding
   spheres, 103 ms against 8.2 ms for the sphere robot), a SLAM sequence with a moving
   object in it, and gradients with respect to a body's pose.
2. A derivative kernel on the device: forward mode over the six pose components per pixel
   fits a pixel kernel. Find whether the compiler can emit it for a function with loops;
   otherwise central differences of the binary64 kernel (13 images) is the fallback, which
   the checks above show agrees to 1e-7 where no pixel changes surface.
3. Gradients through the area camera, a sun with width, filtered textures; then a color
   term; then an estimator for pixels that change surface (upstream's
   `Rumoca.Rendering` edge models are the reference).
4. Track the whole survey path by descent from frame to frame, then gradients with respect
   to the scene (mapping).
5. Run upstream's `Rumoca.SLAM` step on these sequences, once it compiles within memory or
   through its own `slam_web` path.
6. Humanoid training with a camera: poses from physics state on the device and a depth
   observation in G1 box carry. This needs upstream's CUDA training shell
   (`nix develop .#ci-template-cuda`, `nvcc`), which this work has not used; the cameras
   here run through NVRTC from Python.
7. Display: shadows, alpha-tested foliage, normal maps, the triangle path-traced reference,
   the learned resolve retrained with moving bodies, the Unreal scoreboard.

## 17. A fixed-wing flight to test SLAM on: results (stated and built 2026-12-30)

The goal as stated: an accurate environment that looks real and whose physics are real, a
fixed-wing drone flying with a camera, to test SLAM algorithms on, built so it generalizes.
Details, commands and tables are in `rumoca_render/README.md`, "A flight to test SLAM on".

| Part | Result |
| --- | --- |
| A real place at the resolution a low flight needs | `scenes/purdue_apron.world.toml`, `world/fetch.py`: 1.5 x 1.1 km of public aerial photograph (10 cm) and surface model (30 cm) set into the upstream airport scenery, on its grid. |
| A kernel for it | `RumocaTerrain.mo`: a stackless height-field walk, a filtered photograph, one camera over ground, triangle scenery and bodies. CUDA equals `rumoca sim` to 5e-15 m; the walk agrees with a ray march to 1 cm; 640x480 in 7.7 ms (one ray) or 69 ms (pixel area). |
| The flight | `RumocaFlight.mo`: upstream's Sport Cub and autopilot in Dryden gusts with a 200 Hz inertial unit and a mounted camera. The path rebuilt from rates and forces matches to 3 cm per 50 m. |
| Recordings | `harness/flight_sequence.py`: 355 s, 1,788 m, 7,098 frames, a closed loop, ideal and realistic sensors, EuRoC and TUM layouts with true states and depth. Depth, poses and the inertial file agree with each other when read back. |
| A SLAM system run on them | `harness/flight_slam.py` with ORB-SLAM3: one camera 0.2 to 0.7 m rms; with the inertial unit 0.9 to 9 m; with true depth 0.8 to 3 m. |

What it found:

- **The recordings already separate estimators' behavior from their inputs.** Because the
  files check out against each other first, ORB-SLAM3's slow inertial initialization in
  steady flight and its ignoring of lens distortion in RGB-D mode can be attributed to it.
- **A height field is the wrong shape for buildings.** It gives correct roofs and
  parallax, which is what feature tracking uses from 50 m, and stretched walls.
- **Integers must count the cells.** Indices into 249 M texels are past what binary32
  holds exactly, so the walk and the lookups use Integer arithmetic. `sampleTexture` in
  `RumocaRays.mo` still uses reals and is imprecise past 16.7 M texels.
- **Names of builtins are not free**: `when`, `size`, `edge`, `sample` and `stream`
  cannot be variables in a kernel.

Next for this goal, in order:

1. Gradients through the terrain camera (pose first), with the per-pixel local scene of
   `diff/mesh.py`: the cell's two triangles and the photograph's texels. Then track this
   flight by descent, which joins it to section 15.
2. Buildings as meshes where the surface model shows them, textured from oblique imagery
   or left plain; a sky; vignetting and exposure control.
3. A second estimator family (a filter-based visual-inertial one), a second place, and a
   faster airframe, to find what is specific to this recording.
4. Other aircraft and vehicles moving in the scene, through the bodies table.
5. Upstream `Rumoca.SLAM` on these recordings (section 16, item 5).

## 18. A live airfield, drawn to be watched: results (stated and built 2026-12-30)

Asked for: set SLAM aside for now; an environment that is entirely rumoca native, looks
real enough to stand beside Unreal, and flies in real time on screen. Built in
`modelica/RumocaAirfield.mo`, `modelica/RumocaOutdoor.mo`, `world/ground_mesh.py`,
`world/cub_mesh.py`, `world/glb.py`, `scenes/cub_airfield.frame.toml`, `harness/fly.sh` and
the host (`src/world.rs` `Live`, `src/frame.rs`, `src/window.rs`). README "A live airfield
to watch" has how to run it, how it is put together and what was measured.

What holds:

- **The division of work held.** The host gained no shading: a live model session, keys
  bound to scene values, a second sampler, reversed depth, a choice of what a pass draws.
  Sky, air, clouds, shadows, materials, the propeller disc and the camera are Modelica.
- **Stepping a model in time with a window is cheap**: 1 ms a frame through
  `--serve-stdio` for an 879-variable aircraft with its autopilot.
- **160 frames a second at 1080p with 4 M triangles**, 57 at 4K, on a laptop GPU.

What it found:

- **Surveyed ground carries the look.** A real photograph at 10 cm under a computed sky
  reads as a place at once; the cost is that it holds its own light and its own season.
  Lighting it as level ground under the day's sun, and moving its dormant growth to the
  scenery's summer colors while keeping its detail, made the three sources agree.
- **A surface model is the wrong shape for what stands on the ground** (as section 17
  found for the ray camera): walls and crowns had to be found by shape and treated.
- **The kernel language lacks**: `elseif` in functions, assignment to an array element,
  and real branches (both sides of every `if` are evaluated for every pixel, which is why
  the sky is marched for ground pixels too).
- **A locked display takes a frame a second**, so what the eye sees at speed is unchecked.

Next for this goal, in order:

1. Watch it on the display; fix what motion shows (resolve ghosting, shadow crawl, pace).
2. Buildings from footprints (the survey gives height; walls and roofs plain or from
   oblique imagery) and trees as instanced models where crowns were found.
3. Ground contact: wheels on the surface, take-off and landing, a shadow that meets them.
4. Ambient occlusion and bloom as kernels; exposure that adapts; cloud layer with depth.
5. Detail below 10 cm near the ground (grass and pavement texture synthesized in a kernel).
6. Join it to the sensor side: the same world for the CUDA cameras, so that what is
   watched and what an estimator sees are one scene (sections 15 to 17).

## 19. Look real, not accurate: models where the survey found things (stated and built 2026-12-31)

Asked for: the scene does not have to be accurate so much as look real. Take the airport's
data as the baseline, then put visually realistic things in: where the survey shows a tree,
plant a tree model instead of drawing the scan. Built in `world/stand.py`,
`world/tree_mesh.py`, `world/building_mesh.py`, `world/scenery.py`, `world/ground_mesh.py`,
`modelica/RumocaOutdoor.mo` (`SceneVertex`, `leaves`, the foliage branch of `Shade`), the
host (`[[scatter]]`, `cut`) and `harness/look.sh`. This did item 2 of section 18's list.

What holds:

- **The survey is a good map and a bad model.** Read for position, size, roof shape and
  color, it places 554 trees and 34 buildings on the patch correctly; drawn as itself it
  gave lumps. The same reading turns the upstream scenery's 14,594 faceted blobs into
  10,723 trees of the same models, so near and far agree.
- **A summer photograph tells a crown from a roof** where the surface's roughness does not
  (the surface model is too smooth): raised and dark green is a tree.
- **Leaves need no texture.** A card's leaves are a function of its uv in the surface
  kernel, cut out by discard; the frame's jitter and temporal resolve soften the edges.
  Lighting a card by its place in its lobe and crown, worked out per vertex, gives the
  crown its volume without a shadow map.
- **The cost**: 8.7 ms a frame at 1080p over the hangars (was 6.2 over open ground), 23.5 ms
  at 4K (was 17.6). Splitting the pass so only cut-out primitives can discard, and
  cheapening the leaf pattern, each bought under half a millisecond: the cost is the
  larger surface and vertex kernels run for everything, since a kernel cannot branch.

What it found:

- **Brightness between sources matters more than detail.** The ground photograph shown at
  full value was a stop brighter than the trees standing on it and everything looked
  washed out; `photoGain` 0.62 and a tone curve on the scenery's photographs fixed more of
  the look than any model did.
- **The survey's dates disagree**: six buildings are in the summer surface model and not
  in the March photograph.

Next for this goal, in order:

1. Watch it on the display; fix what motion shows (level-of-detail pops, leaf shimmer).
2. Vehicles and parked aircraft as models where the photograph shows them; the control
   tower and other small structures; fences and light poles.
3. Shadows that are cast, not painted: a sun shadow map over the scenery, so that trees
   and buildings shade each other and the aircraft, and the sun can move.
4. Real branches in kernels (a codegen change in the wgsl-pixel target), so that leaf and
   sky work is done only where it is needed: the route back to 60 a second at 4K.
5. The remaining items of section 18: ground contact, ambient occlusion and bloom,
   detail below 10 cm, and the join to the CUDA sensor side.

## 20. One sun that lights and shadows everything: results (stated and built 2026-12-31)

Asked for: planes at the airport as models, and everything more real, to the standard of
an offline renderer: light scattering from a sun that emits, shadows. Built in
`modelica/RumocaOutdoor.mo` (`SunAt`, `SunNear`, `SunFar`, `CasterVertex`, `CasterDepth`,
`Occlusion`, `Gather`, `Spread`, and the shadow, occlusion and grain terms of `Surface`,
`Shade` and `Present`), `world/parked.py`, `world/aircraft_mesh.py`, `world/shapes.py`,
the tower and photograph-shadow parts of `world/stand.py`, `world/building_mesh.py` and
`world/ground_mesh.py`, and the host (`casts`, `refresh`, `r32float`). This did items 2
(aircraft, tower) and 3 of section 19's list and the occlusion and bloom of item 5.

What holds:

- **Two sun views are enough for an airfield.** A 3072 map of 150 m round the aircraft,
  drawn every frame and moved in whole texels, and a 4096 map of the patch drawn only when
  the sun moves, cost 2.5 ms together at 1080p. Read with sixteen texels each, they give
  shadows of leaves, struts and hangars in one picture.
- **A photograph must lose its own shadows before a renderer casts any.** Predicting them
  from the buildings and the photograph's sun, then confirming each with the photograph's
  darkness, removes them without touching dark ground that was never in shade. The same
  step measures what shade is worth on the day: 0.20, 0.25, 0.32 of sunlit ground.
- **A thing in a photograph can be found by what it is shaped like.** An aircraft from
  above is the shape that mirrors about a line, with a wing across it: that finds 36 of
  them with their headings, where brightness and size alone found hangar clutter.
- **Glare needs no threshold.** Spreading a fixed 7% of all light through a pyramid of
  blurs gives the sun its glow and leaves the rest of the picture alone, because only the
  sun is thousands of times brighter than what is beside it.
- **The sun as two angles in the scene** makes the time of day a key press: sky, sunlight
  color and both shadow views follow with nothing else told.

What it found:

- **A kernel that cannot branch pays for its worst case everywhere.** The casters' first
  version ran the leaf pattern of the color pass for every texel of the sun views: 18 ms.
  A separate, lean vertex kernel and a one-hash leaf pattern were the fix, not a setting.
- **Shade without bounced light is too dark and too blue** against the photograph's own
  measure. More haze helps and is the wrong tool.
- **The frame is now 13 ms at 1080p and 35 ms at 4K**: 60 a second at 1080p and 1440p on
  this laptop, not at 4K.

Later the same day, after "keep improving it; look online for meshes if you want them":

- **Cars** (item 3 below): 622 found in the photograph by their shadows and set as models
  in their own colors (`world/cars.py`, `world/car_mesh.py`). Free models were looked for
  first: the CC0 car kits are toys in style and the CC0 libraries with realistic scans
  have no vehicles, so the cars are built here like the aircraft. What a library does have
  that this needs is ground and wall materials; that is item 6 and wants image targets
  with mip levels in the host.
- **Exposure** (item 2 below): a kernel sets the picture's gain and white from the light
  on level ground, so a low sun is an evening. The hours of a day as a clip is not made:
  a still takes a start of the host each, and a clip wants the sun's angles as an input
  that changes over a run.
- **Shade against the photograph** (item 1 below) is less sure a fault than it was written
  up as: a clear sky gives about the shade that is rendered, and the photograph's lighter
  shade may be its processing. Bounce is still missing, and is no longer first.
- The frame is 14.7 ms at 1080p with the cars.

Next for this goal, in order:

1. Light that bounces: one bounce of sunlight off the ground and walls into shade, so that
   shade matches the photograph's measure and haze can go back to what the air has.
2. Exposure that follows the light, so that a low sun is a sunset and not a dark picture;
   then the hours of a day as a clip.
3. Vehicles as models, the remaining aircraft, fences and light poles.
4. Watch it on the display; fix what motion shows.
5. Real branches in kernels, the route back to 60 a second at 4K (section 19, item 4).
6. Ground contact, detail below 10 cm from real materials, and the join to the CUDA sensor
   side.
