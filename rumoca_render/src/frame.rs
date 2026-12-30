//! A frame as a list of passes over compiled Modelica kernels.
//!
//! The manifest names kernels, render targets and passes, and says where each
//! kernel input comes from. This module turns that into GPU resources and one
//! entry point per pass that fills the kernel's inputs, calls it, and routes
//! its outputs. No value that reaches a pixel is computed here.
//!
//! Input sources:
//!   `1.5`                         a constant
//!   `frame.width|height|time|index`   the presented frame
//!   `pass.width|height`           the size this pass renders at
//!   `target.NAME.width|height`    the size of a render target
//!   `pixel.row|col`               one-based pixel position (pixel and fragment stages)
//!   `pixel.uv`                    the pixel center in [0,1]^2 of this pass
//!   `scene.NAME`                  a value from the manifest's `[scene]` table
//!   `buffer.KERNEL.OUTPUT`        an output of a once-per-frame kernel
//!   `attribute.position|normal|uv|color`  vertex data (uv and color also in fragments)
//!   `instance.pose|previousPose|color|metallic|roughness`  per-drawn-primitive data;
//!                                 `previousPose` is the pose one frame ago
//!   `texture.baseColor`           the primitive's base color texture at the vertex uv
//!   `varying.OUTPUT`              an interpolated output of the pass's vertex kernel
//!   `texel.TARGET[.rgba][@dx,dy]` a render target at this pixel, optionally offset
//!   `sample.TARGET[.rgba]@SOURCE` a render target, bilinear, at the uv SOURCE yields
//!   `taps.TARGET[.rgba]@SOURCE`  the 4x4 texels around the uv SOURCE yields, row by row,
//!                                 unfiltered: the kernel applies its own filter
//!   `quad.TARGET[.rgba]@SOURCE`  the 2x2 texels around that uv, unfiltered
//! A uv SOURCE may be a sum, `A+B`, of two sources.
//! `prev.` before `buffer`, `texel` or `sample` reads last frame's contents.

use crate::{
    gpu::Gpu,
    kernel::Kernel,
    mesh::{LinkAxes, Mesh},
    world::{Snapshot, Trace, REST},
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use wgpu::util::DeviceExt;

#[derive(Deserialize)]
pub struct Manifest {
    pub frame: FrameCfg,
    #[serde(default)]
    pub scene: BTreeMap<String, toml::Value>,
    pub kernel: BTreeMap<String, KernelCfg>,
    #[serde(default)]
    pub target: BTreeMap<String, TargetCfg>,
    pub pass: Vec<PassCfg>,
    #[serde(default)]
    pub draw: Vec<DrawCfg>,
    pub world: Option<WorldCfg>,
}

/// Entities a model publishes through `Rumoca.Simulation.Systems.Render`.
#[derive(Deserialize)]
pub struct WorldCfg {
    /// A simulation result holding the Render system's outputs.
    pub trace: String,
    /// The Render system's instance name in the model. Default `render`.
    pub render: Option<String>,
    /// Start over at the end of the trace instead of holding its last row.
    #[serde(default)]
    pub repeat: bool,
    /// Mesh id, as the model's `meshId` gives it, to its asset.
    #[serde(default)]
    pub mesh: BTreeMap<String, MeshCfg>,
}

#[derive(Deserialize)]
pub struct MeshCfg {
    pub file: String,
    /// Node names in link-row order; geometry under a node moves with that link's pose.
    #[serde(default)]
    pub links: Vec<String>,
    /// `y-up` (default): a link node has glTF axes. `z-up`: its frame is the body frame.
    pub axes: Option<String>,
    pub scale: Option<f32>,
}

#[derive(Deserialize)]
pub struct FrameCfg {
    pub size: [u32; 2],
    pub present: String,
    /// Scene value holding azimuth, elevation, distance, driven by the window.
    pub orbit: Option<String>,
}

#[derive(Deserialize)]
pub struct KernelCfg {
    pub model: String,
    #[serde(default)]
    pub inputs: BTreeMap<String, toml::Value>,
}

#[derive(Deserialize, Default)]
pub struct TargetCfg {
    /// `rgba16float` (default), `rgba32float` or `depth`.
    pub format: Option<String>,
    /// Size relative to the frame. Default 1.
    pub scale: Option<f32>,
    /// Keep last frame's contents readable through `prev.`.
    #[serde(default)]
    pub history: bool,
}

#[derive(Deserialize)]
pub struct PassCfg {
    /// `once`, `raster` or `pixel`.
    pub kind: String,
    pub kernel: Option<String>,
    pub vertex: Option<String>,
    pub fragment: Option<String>,
    /// Target name to the kernel outputs written to its channels, in order.
    #[serde(default)]
    pub outputs: BTreeMap<String, Vec<String>>,
    pub depth: Option<String>,
    pub clear: Option<[f64; 4]>,
}

#[derive(Deserialize)]
pub struct DrawCfg {
    pub mesh: String,
    /// Body pose in ENU: position, then a scalar-first unit quaternion.
    pub pose: Option<[f32; 7]>,
    pub scale: Option<f32>,
}

const FRAME: u32 = 0;
const SCENE: u32 = 1;
const ONCE: u32 = 2;
const ONCE_PREV: u32 = 10;
const TARGET: u32 = 20;
const TARGET_PREV: u32 = 40;
const STORE: u32 = 60;
/// Scalars per drawn primitive: pose, color, metallic, roughness, previous pose.
const INSTANCE_SCALARS: usize = 20;

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Once,
    Vertex,
    Fragment,
    Pixel,
}

struct TargetInfo {
    index: u32,
    format: wgpu::TextureFormat,
    history: bool,
    size: (u32, u32),
}

/// What the generated entry points may refer to.
struct World<'a> {
    kernels: &'a BTreeMap<String, Kernel>,
    scene: &'a BTreeMap<String, (usize, usize)>,
    once: &'a BTreeMap<String, u32>,
    targets: &'a BTreeMap<String, TargetInfo>,
}

/// One entry point under construction.
struct Module<'a> {
    world: &'a World<'a>,
    stage: Stage,
    used: BTreeSet<u32>,
    body: String,
    temporaries: usize,
    /// Vertex kernel outputs the fragment stage reads, with their widths.
    varyings: BTreeMap<String, usize>,
    /// Per-primitive values the fragment stage reads.
    flats: BTreeSet<&'static str>,
    wants_uv: bool,
    wants_color: bool,
    wants_texture: bool,
}

fn swizzle(text: &str) -> Result<Vec<usize>, String> {
    text.chars()
        .map(|c| "rgba".find(c).or_else(|| "xyzw".find(c)).ok_or(format!("bad channel `{c}` in `{text}`")))
        .collect()
}

const CHANNELS: [&str; 4] = ["x", "y", "z", "w"];

impl<'a> Module<'a> {
    fn new(world: &'a World<'a>, stage: Stage) -> Self {
        Self {
            world,
            stage,
            used: BTreeSet::from([FRAME]),
            body: String::new(),
            temporaries: 0,
            varyings: BTreeMap::new(),
            flats: BTreeSet::new(),
            wants_uv: false,
            wants_color: false,
            wants_texture: false,
        }
    }

    fn temporary(&mut self, expression: &str) -> String {
        let name = format!("t{}", self.temporaries);
        self.temporaries += 1;
        self.body += &format!("    let {name} = {expression};\n");
        name
    }

    fn pixel(&self) -> Result<&'static str, String> {
        match self.stage {
            Stage::Pixel => Ok("px"),
            Stage::Fragment => Ok("vec2<i32>(in.frag.xy)"),
            _ => Err("a pixel position exists only in pixel and fragment stages".into()),
        }
    }

    /// `n` scalar expressions for `source`.
    fn scalars(&mut self, source: &str, n: usize) -> Result<Vec<String>, String> {
        if let Ok(constant) = source.parse::<f32>() {
            return Ok(vec![format!("f32({constant:?})"); n]);
        }
        let (previous, rest) = match source.strip_prefix("prev.") {
            Some(rest) => (true, rest),
            None => (false, source),
        };
        let (kind, name) = rest.split_once('.').ok_or(format!("unknown source `{source}`"))?;
        let one = |n: usize, expression: String| {
            if n == 1 { Ok(vec![expression]) } else { Err(format!("`{source}` is one scalar; the input has {n}")) }
        };
        let vector = |n: usize, have: usize, base: &str| -> Result<Vec<String>, String> {
            if n > have {
                return Err(format!("`{source}` has {have} scalars; the input has {n}"));
            }
            Ok((0..n).map(|i| format!("{base}.{}", CHANNELS[i])).collect())
        };
        match (kind, name) {
            ("frame", "width") => one(n, "f32(frame.width)".into()),
            ("frame", "height") => one(n, "f32(frame.height)".into()),
            ("frame", "time") => one(n, "frame.time".into()),
            ("frame", "index") => one(n, "f32(frame.index)".into()),
            ("pass", "width") => one(n, "f32(pass_size.x)".into()),
            ("pass", "height") => one(n, "f32(pass_size.y)".into()),
            ("target", path) => {
                let (target, axis) = path.rsplit_once('.').ok_or(format!("`{source}`: expected target.NAME.width|height"))?;
                let info = self.world.targets.get(target).ok_or(format!("`{source}`: no target `{target}`"))?;
                match axis {
                    "width" => one(n, format!("f32({})", info.size.0)),
                    "height" => one(n, format!("f32({})", info.size.1)),
                    _ => Err(format!("`{source}`: expected width or height")),
                }
            }
            ("pixel", "row") => one(n, format!("f32({}.y) + 1.0", self.pixel()?)),
            ("pixel", "col") => one(n, format!("f32({}.x) + 1.0", self.pixel()?)),
            ("pixel", "uv") => {
                let pixel = self.pixel()?;
                let uv = self.temporary(&format!("(vec2<f32>({pixel}) + 0.5) / vec2<f32>(pass_size)"));
                vector(n, 2, &uv)
            }
            ("scene", name) => {
                let &(offset, extent) =
                    self.world.scene.get(name).ok_or(format!("`{source}`: no such scene value"))?;
                if extent != n {
                    return Err(format!("`{source}` has {extent} scalars; the input has {n}"));
                }
                self.used.insert(SCENE);
                Ok((0..n).map(|i| format!("scene[{}]", offset + i)).collect())
            }
            ("buffer", path) => {
                let (kernel, output) = path.split_once('.').ok_or(format!("`{source}`: expected buffer.KERNEL.OUTPUT"))?;
                let &index = self.world.once.get(kernel).ok_or(format!("`{source}`: `{kernel}` is not a once kernel"))?;
                let (slot, extent) = self.world.kernels[kernel]
                    .output_span(output)
                    .ok_or(format!("`{source}`: kernel `{kernel}` has no output `{output}`"))?;
                if extent != n {
                    return Err(format!("`{source}` has {extent} scalars; the input has {n}"));
                }
                self.used.insert(if previous { ONCE_PREV } else { ONCE } + index);
                let buffer = if previous { format!("prev_buf_{kernel}") } else { format!("buf_{kernel}") };
                Ok((0..n).map(|i| format!("{buffer}[{}]", slot + i)).collect())
            }
            ("attribute", name) if self.stage == Stage::Vertex => match name {
                "position" => vector(n, 3, "in.position"),
                "normal" => vector(n, 3, "in.normal"),
                "uv" => vector(n, 2, "in.uv"),
                "color" => vector(n, 3, "in.vcolor"),
                _ => Err(format!("unknown vertex attribute in `{source}`")),
            },
            ("attribute", "uv") if self.stage == Stage::Fragment => {
                self.wants_uv = true;
                vector(n, 2, "in.a_uv")
            }
            ("attribute", "color") if self.stage == Stage::Fragment => {
                self.wants_color = true;
                vector(n, 3, "in.a_color")
            }
            ("instance", name) if matches!(self.stage, Stage::Vertex | Stage::Fragment) => {
                let fragment = self.stage == Stage::Fragment;
                let flat = |module: &mut Self, field: &'static str| {
                    if fragment {
                        module.flats.insert(field);
                    }
                };
                match name {
                    "pose" | "previousPose" => {
                        if n != 7 {
                            return Err(format!("`{source}` has 7 scalars; the input has {n}"));
                        }
                        let (r, q) = match (name, fragment) {
                            ("pose", false) => ("in.pose_r", "in.pose_q"),
                            ("pose", true) => ("in.i_pose_r", "in.i_pose_q"),
                            (_, false) => ("in.prev_r", "in.prev_q"),
                            (_, true) => ("in.i_prev_r", "in.i_prev_q"),
                        };
                        if name == "pose" {
                            flat(self, "pose_r");
                            flat(self, "pose_q");
                        } else {
                            flat(self, "prev_r");
                            flat(self, "prev_q");
                        }
                        Ok(vec![
                            format!("{r}.x"), format!("{r}.y"), format!("{r}.z"),
                            format!("{q}.x"), format!("{q}.y"), format!("{q}.z"), format!("{q}.w"),
                        ])
                    }
                    "color" => {
                        flat(self, "color");
                        vector(n, 4, if fragment { "in.i_color" } else { "in.color" })
                    }
                    "metallic" | "roughness" => {
                        flat(self, "material");
                        let base = if fragment { "in.i_material" } else { "in.material" };
                        one(n, format!("{base}.{}", if name == "metallic" { "x" } else { "y" }))
                    }
                    _ => Err(format!("unknown instance value in `{source}`")),
                }
            }
            ("texture", "baseColor") if self.stage == Stage::Fragment => {
                self.wants_uv = true;
                self.wants_texture = true;
                let texel = self.temporary("textureSample(base_texture, base_sampler, in.a_uv)");
                vector(n, 4, &texel)
            }
            ("varying", output) if self.stage == Stage::Fragment => {
                if n > 4 {
                    return Err(format!("`{source}`: a varying carries at most 4 scalars"));
                }
                let width = self.varyings.entry(output.to_string()).or_insert(n);
                *width = (*width).max(n);
                Ok((0..n).map(|i| format!("in.v_{output}.{}", CHANNELS[i])).collect())
            }
            ("texel", spec) | ("sample", spec) | ("taps", spec) | ("quad", spec) => {
                let (spec, argument) = match spec.split_once('@') {
                    Some((spec, argument)) => (spec, Some(argument)),
                    None => (spec, None),
                };
                let (target, channels) = match spec.split_once('.') {
                    Some((target, channels)) => (target, Some(swizzle(channels)?)),
                    None => (spec, None),
                };
                let info = self.world.targets.get(target).ok_or(format!("`{source}`: no target `{target}`"))?;
                if previous && !info.history {
                    return Err(format!("`{source}`: target `{target}` does not keep history"));
                }
                self.used.insert(if previous { TARGET_PREV } else { TARGET } + info.index);
                let texture = if previous { format!("prev_tex_{target}") } else { format!("tex_{target}") };
                let depth = info.format == wgpu::TextureFormat::Depth32Float;
                let value = if kind == "texel" {
                    let pixel = self.pixel()?;
                    let offset = match argument {
                        Some(offset) => {
                            let (dx, dy) = offset.split_once(',').ok_or(format!("`{source}`: expected @dx,dy"))?;
                            let (dx, dy): (i32, i32) = (
                                dx.trim().parse().map_err(|_| format!("`{source}`: bad offset"))?,
                                dy.trim().parse().map_err(|_| format!("`{source}`: bad offset"))?,
                            );
                            format!(" + vec2<i32>({dx}, {dy})")
                        }
                        None => String::new(),
                    };
                    // A target of another size is read at the texel under this pixel's center.
                    self.temporary(&format!(
                        "textureLoad({texture}, clamp(((2 * {pixel} + 1) * vec2<i32>(textureDimensions({texture}))) / (2 * pass_size){offset}, \
                         vec2<i32>(0), vec2<i32>(textureDimensions({texture})) - 1), 0)"
                    ))
                } else if kind == "taps" || kind == "quad" {
                    let uv_source = argument.ok_or(format!("`{source}`: expected {kind}.TARGET@SOURCE"))?;
                    let uv = self.position(uv_source)?;
                    let (texels, span) = if kind == "taps" { (16, -1..3) } else { (4, 0..2) };
                    let channels = channels.clone().unwrap_or_else(|| (0..n / texels).collect());
                    if depth || channels.len() * texels != n {
                        return Err(format!("`{source}` gives {texels} texels of {} channels; the input has {n} scalars", channels.len()));
                    }
                    let base = self.temporary(&format!(
                        "vec2<i32>(floor(vec2<f32>({}, {}) * vec2<f32>(textureDimensions({texture})) - 0.5))", uv[0], uv[1]
                    ));
                    let limit = self.temporary(&format!("vec2<i32>(textureDimensions({texture})) - 1"));
                    let mut all = Vec::new();
                    for dy in span.clone() {
                        for dx in span.clone() {
                            let texel = self.temporary(&format!(
                                "textureLoad({texture}, clamp({base} + vec2<i32>({dx}, {dy}), vec2<i32>(0), {limit}), 0)"
                            ));
                            all.extend(channels.iter().map(|&c| format!("{texel}.{}", CHANNELS[c])));
                        }
                    }
                    return Ok(all);
                } else {
                    let uv_source = argument.ok_or(format!("`{source}`: expected sample.TARGET@SOURCE"))?;
                    let uv = self.position(uv_source)?;
                    if depth {
                        return Err(format!("`{source}`: a depth target cannot be sampled bilinearly"));
                    }
                    // Bilinear by hand: exact, deterministic, and needs no sampler.
                    let at = self.temporary(&format!(
                        "vec2<f32>({}, {}) * vec2<f32>(textureDimensions({texture})) - 0.5", uv[0], uv[1]
                    ));
                    let base = self.temporary(&format!("vec2<i32>(floor({at}))"));
                    let weight = self.temporary(&format!("fract({at})"));
                    let limit = self.temporary(&format!("vec2<i32>(textureDimensions({texture})) - 1"));
                    let load = |dx: i32, dy: i32| {
                        format!("textureLoad({texture}, clamp({base} + vec2<i32>({dx}, {dy}), vec2<i32>(0), {limit}), 0)")
                    };
                    self.temporary(&format!(
                        "mix(mix({}, {}, {weight}.x), mix({}, {}, {weight}.x), {weight}.y)",
                        load(0, 0), load(1, 0), load(0, 1), load(1, 1)
                    ))
                };
                if depth {
                    return one(n, value);
                }
                let channels = channels.unwrap_or_else(|| (0..n).collect());
                if channels.len() != n {
                    return Err(format!("`{source}` selects {} channels; the input has {n}", channels.len()));
                }
                Ok(channels.iter().map(|&c| format!("{value}.{}", CHANNELS[c])).collect())
            }
            _ => Err(format!("source `{source}` is not available in this stage")),
        }
    }

    /// The two scalars of a uv source, which may be a sum of sources.
    fn position(&mut self, source: &str) -> Result<Vec<String>, String> {
        let mut total: Option<Vec<String>> = None;
        for term in source.split('+') {
            let term = self.scalars(term.trim(), 2)?;
            total = Some(match total {
                Some(sum) => sum.iter().zip(&term).map(|(a, b)| format!("({a} + {b})")).collect(),
                None => term,
            });
        }
        total.ok_or(format!("`{source}`: expected a uv source"))
    }

    /// Statements that fill every input of `kernel` from its configured sources.
    fn fill(&mut self, name: &str, config: &KernelCfg) -> Result<(), String> {
        let kernel = &self.world.kernels[name];
        let inputs: Vec<String> = kernel.input_names().map(str::to_string).collect();
        for key in config.inputs.keys() {
            if kernel.input(key).is_none() {
                return Err(format!("kernel `{name}` has no input `{key}`"));
            }
        }
        for input in inputs {
            let (slot, extent) = kernel.input(&input).expect("listed input");
            let source = config
                .inputs
                .get(&input)
                .ok_or(format!("kernel `{name}`: input `{input}` has no source"))?;
            let mut resolve = || -> Result<Vec<String>, String> {
                Ok(match source {
                toml::Value::String(source) => self.scalars(source, extent)?,
                toml::Value::Array(parts) => {
                    // Several sources laid end to end.
                    let mut all = Vec::new();
                    for part in parts {
                        let part = part.as_str().ok_or(format!("kernel `{name}`: input `{input}`: expected strings"))?;
                        let width = match part.rsplit_once(':') {
                            Some((_, width)) => width.parse::<usize>().map_err(|_| format!("bad width in `{part}`"))?,
                            None => 1,
                        };
                        let part = part.rsplit_once(':').map_or(part, |(source, _)| source);
                        all.extend(self.scalars(part, width)?);
                    }
                    if all.len() != extent {
                        return Err(format!("kernel `{name}`: input `{input}` has {extent} scalars; its sources give {}", all.len()));
                    }
                    all
                }
                toml::Value::Float(value) => vec![format!("f32({:?})", *value as f32); extent],
                toml::Value::Integer(value) => vec![format!("f32({:?})", *value as f32); extent],
                _ => return Err(format!("kernel `{name}`: input `{input}`: unsupported source")),
                })
            };
            let expressions =
                resolve().map_err(|message| format!("kernel `{name}`: input `{input}`: {message}"))?;
            for (i, expression) in expressions.iter().enumerate() {
                self.body += &format!("    p[{}] = {expression};\n", slot + i);
            }
        }
        self.body += "    let faults = rumoca_evaluate(frame.time);\n";
        Ok(())
    }

    /// A vec4 of the named kernel outputs laid end to end, padded with 0, 0, 0, 1.
    fn packed(&self, kernel: &str, outputs: &[String]) -> Result<String, String> {
        let mut scalars = Vec::new();
        for output in outputs {
            let (slot, extent) = self.world.kernels[kernel]
                .output_span(output)
                .ok_or(format!("kernel `{kernel}` has no output `{output}`"))?;
            scalars.extend((0..extent).map(|i| format!("solved_y[{}]", slot + i)));
        }
        if scalars.len() > 4 {
            return Err(format!("outputs {outputs:?} of `{kernel}` give {} channels; a target has 4", scalars.len()));
        }
        for pad in scalars.len()..4 {
            scalars.push(if pad == 3 { "1.0".into() } else { "0.0".into() });
        }
        Ok(format!("vec4<f32>({})", scalars.join(", ")))
    }

    /// Declarations for every binding this entry point touched.
    fn declarations(&self, writes: &[(String, wgpu::TextureFormat)], written_buffer: Option<&str>) -> String {
        let mut text = String::from(
            "struct RumocaFrame { width: u32, height: u32, time: f32, index: u32 }\n\
             @group(0) @binding(0) var<uniform> frame: RumocaFrame;\n",
        );
        if self.used.contains(&SCENE) {
            text += &format!("@group(0) @binding({SCENE}) var<storage, read> scene: array<f32>;\n");
        }
        for (name, &index) in self.world.once {
            if written_buffer == Some(name.as_str()) {
                text += &format!("@group(0) @binding({}) var<storage, read_write> buf_{name}: array<f32>;\n", ONCE + index);
            } else if self.used.contains(&(ONCE + index)) {
                text += &format!("@group(0) @binding({}) var<storage, read> buf_{name}: array<f32>;\n", ONCE + index);
            }
            if self.used.contains(&(ONCE_PREV + index)) {
                text += &format!("@group(0) @binding({}) var<storage, read> prev_buf_{name}: array<f32>;\n", ONCE_PREV + index);
            }
        }
        for (name, info) in self.world.targets {
            let kind = if info.format == wgpu::TextureFormat::Depth32Float { "texture_depth_2d" } else { "texture_2d<f32>" };
            if self.used.contains(&(TARGET + info.index)) {
                text += &format!("@group(0) @binding({}) var tex_{name}: {kind};\n", TARGET + info.index);
            }
            if self.used.contains(&(TARGET_PREV + info.index)) {
                text += &format!("@group(0) @binding({}) var prev_tex_{name}: {kind};\n", TARGET_PREV + info.index);
            }
        }
        for (name, format) in writes {
            let index = self.world.targets[name].index;
            let format = if *format == wgpu::TextureFormat::Rgba32Float { "rgba32float" } else { "rgba16float" };
            text += &format!("@group(0) @binding({}) var out_{name}: texture_storage_2d<{format}, write>;\n", STORE + index);
        }
        if self.wants_texture {
            text += "@group(1) @binding(0) var base_texture: texture_2d<f32>;\n@group(1) @binding(1) var base_sampler: sampler;\n";
        }
        text
    }
}

struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    previous: Option<(wgpu::Texture, wgpu::TextureView)>,
    size: (u32, u32),
}

enum Pass {
    Compute { pipeline: wgpu::ComputePipeline, bind: wgpu::BindGroup, groups: (u32, u32) },
    Raster {
        pipeline: wgpu::RenderPipeline,
        bind: wgpu::BindGroup,
        colors: Vec<String>,
        depth: Option<String>,
        clear: [f64; 4],
        textured: bool,
    },
}

struct Draw {
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    instance: u32,
    material: usize,
    /// The entity slot, and link row if any, whose pose places this primitive.
    slot: Option<(usize, Option<usize>)>,
    visible: bool,
}

/// One primitive of a loaded asset, positioned in the shared buffers.
#[derive(Clone)]
struct Part {
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    color: [f32; 4],
    metallic: f32,
    roughness: f32,
    material: usize,
    link: Option<usize>,
}

struct Geometry {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    instances: wgpu::Buffer,
    instance_data: Vec<f32>,
    draws: Vec<Draw>,
    /// One per distinct base color texture; index 0 is plain white.
    textures: Vec<wgpu::TextureView>,
    sampler: wgpu::Sampler,
    materials: Vec<Option<wgpu::BindGroup>>,
}

pub struct FrameGraph {
    pub width: u32,
    pub height: u32,
    frame: wgpu::Buffer,
    scene: wgpu::Buffer,
    scene_values: Vec<f32>,
    scene_slots: BTreeMap<String, (usize, usize)>,
    once: Vec<(wgpu::Buffer, wgpu::Buffer)>,
    targets: BTreeMap<String, Target>,
    passes: Vec<Pass>,
    geometry: Option<Geometry>,
    present: String,
    pub orbit: Option<String>,
    pub index: u32,
    pub triangles: usize,
    trace: Option<Trace>,
    /// Entity poses of the frame before, for motion.
    last: Option<Snapshot>,
}

fn flatten(name: &str, value: &toml::Value, out: &mut Vec<f32>) -> Result<(), String> {
    match value {
        toml::Value::Float(v) => out.push(*v as f32),
        toml::Value::Integer(v) => out.push(*v as f32),
        toml::Value::Array(items) => items.iter().try_for_each(|item| flatten(name, item, out))?,
        _ => return Err(format!("scene value `{name}` must be a number or nested array")),
    }
    Ok(())
}

fn target_format(config: &TargetCfg) -> Result<wgpu::TextureFormat, String> {
    match config.format.as_deref().unwrap_or("rgba16float") {
        "rgba16float" => Ok(wgpu::TextureFormat::Rgba16Float),
        "rgba32float" => Ok(wgpu::TextureFormat::Rgba32Float),
        "depth" => Ok(wgpu::TextureFormat::Depth32Float),
        other => Err(format!("unknown target format `{other}`")),
    }
}

/// Box-filtered mip chain, averaged in linear light.
fn mip_chain(image: &crate::mesh::Image) -> Vec<(u32, u32, Vec<u8>)> {
    let decode = |c: u8| {
        let c = f32::from(c) / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let encode = |c: f32| {
        let c = if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    };
    let mut levels = vec![(image.width, image.height, image.rgba.clone())];
    loop {
        let (width, height, pixels) = levels.last().expect("level 0");
        if *width == 1 && *height == 1 {
            break;
        }
        let (next_width, next_height) = ((*width / 2).max(1), (*height / 2).max(1));
        let mut next = Vec::with_capacity((next_width * next_height * 4) as usize);
        for y in 0..next_height {
            for x in 0..next_width {
                let mut sum = [0.0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (sx, sy) = ((x * 2 + dx).min(width - 1), (y * 2 + dy).min(height - 1));
                    let at = ((sy * width + sx) * 4) as usize;
                    for channel in 0..3 {
                        sum[channel] += decode(pixels[at + channel]);
                    }
                    sum[3] += f32::from(pixels[at + 3]) / 255.0;
                }
                next.extend([encode(sum[0] / 4.0), encode(sum[1] / 4.0), encode(sum[2] / 4.0), (sum[3] / 4.0 * 255.0 + 0.5) as u8]);
            }
        }
        levels.push((next_width, next_height, next));
    }
    levels
}

impl FrameGraph {
    pub fn load(gpu: &Gpu, path: &Path, kernel_dir: &Path, overrides: &[(String, Vec<f32>)], size: Option<(u32, u32)>) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let manifest: Manifest = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        let device = &gpu.device;
        let [width, height] = size.map_or(manifest.frame.size, |(w, h)| [w, h]);

        // Kernels.
        let mut kernels = BTreeMap::new();
        for (name, config) in &manifest.kernel {
            let file = kernel_dir.join(format!("{}.wgsl", config.model.replace('.', "_")));
            let source = std::fs::read_to_string(&file)
                .map_err(|e| format!("{}: {e} (compile {} with harness/kernels.sh)", file.display(), config.model))?;
            kernels.insert(name.clone(), Kernel::parse(&source)?);
        }

        // Scene values.
        let mut scene_values = Vec::new();
        let mut scene_slots = BTreeMap::new();
        for (name, value) in &manifest.scene {
            let start = scene_values.len();
            flatten(name, value, &mut scene_values)?;
            scene_slots.insert(name.clone(), (start, scene_values.len() - start));
        }
        for (name, values) in overrides {
            let &(start, extent) = scene_slots.get(name).ok_or(format!("--set {name}: no such scene value"))?;
            if values.len() != extent {
                return Err(format!("--set {name}: expected {extent} numbers"));
            }
            scene_values[start..start + extent].copy_from_slice(values);
        }
        if scene_values.is_empty() {
            scene_values.push(0.0);
        }
        let scene = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene"),
            contents: bytemuck::cast_slice(&scene_values),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Once-per-frame kernels publish their outputs in a buffer.
        let mut once_index = BTreeMap::new();
        let mut once = Vec::new();
        for pass in manifest.pass.iter().filter(|pass| pass.kind == "once") {
            let name = pass.kernel.clone().ok_or("a once pass needs `kernel`")?;
            let kernel = kernels.get(&name).ok_or(format!("pass names unknown kernel `{name}`"))?;
            let make = |label| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: (kernel.y_count.max(1) * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            once_index.insert(name, once.len() as u32);
            once.push((make("once"), make("once, previous frame")));
        }
        if once.len() > (ONCE_PREV - ONCE) as usize {
            return Err("too many once kernels".into());
        }

        // Targets.
        let mut target_info = BTreeMap::new();
        let mut targets = BTreeMap::new();
        for (index, (name, config)) in manifest.target.iter().enumerate() {
            let format = target_format(config)?;
            let scale = config.scale.unwrap_or(1.0);
            let size = (((width as f32 * scale).round() as u32).max(1), ((height as f32 * scale).round() as u32).max(1));
            let depth = format == wgpu::TextureFormat::Depth32Float;
            let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST;
            if !depth {
                usage |= wgpu::TextureUsages::STORAGE_BINDING;
            }
            let make = || {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(name),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                });
                let view = texture.create_view(&Default::default());
                (texture, view)
            };
            let (texture, view) = make();
            let previous = config.history.then(make);
            target_info.insert(name.clone(), TargetInfo { index: index as u32, format, history: config.history, size });
            targets.insert(name.clone(), Target { texture, view, previous, size });
        }
        if targets.len() > (TARGET_PREV - TARGET) as usize {
            return Err("too many targets".into());
        }
        if !targets.contains_key(&manifest.frame.present) {
            return Err(format!("frame.present names unknown target `{}`", manifest.frame.present));
        }

        // Geometry.
        let trace = match &manifest.world {
            Some(world) => {
                let file = base.join(&world.trace);
                let trace = Trace::load(&file, world.render.as_deref().unwrap_or("render"), world.repeat)?;
                eprintln!(
                    "world {}: {} entities, {} link rows each, {:.2} s",
                    file.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
                    trace.entities.len(),
                    trace.max_links,
                    trace.duration()
                );
                Some(trace)
            }
            None => None,
        };
        let geometry = if manifest.draw.is_empty() && trace.is_none() {
            None
        } else {
            Some(Self::geometry(gpu, base, &manifest.draw, manifest.world.as_ref().zip(trace.as_ref()))?)
        };
        let triangles = geometry.as_ref().map_or(0, |g: &Geometry| g.draws.iter().map(|d| d.index_count as usize / 3).sum());

        let world = World { kernels: &kernels, scene: &scene_slots, once: &once_index, targets: &target_info };
        let mut graph = Self {
            width,
            height,
            frame,
            scene,
            scene_values,
            scene_slots: scene_slots.clone(),
            once,
            targets,
            passes: Vec::new(),
            geometry,
            present: manifest.frame.present.clone(),
            orbit: manifest.frame.orbit.clone(),
            index: 0,
            triangles,
            trace,
            last: None,
        };
        for (number, pass) in manifest.pass.iter().enumerate() {
            let built = graph
                .pass(gpu, &world, &manifest, pass)
                .map_err(|message| format!("pass {} ({}): {message}", number + 1, pass.kind))?;
            graph.passes.push(built);
        }
        Ok(graph)
    }

    fn geometry(gpu: &Gpu, base: &Path, draws: &[DrawCfg], world: Option<(&WorldCfg, &Trace)>) -> Result<Geometry, String> {
        let device = &gpu.device;
        let (mut vertices, mut indices, mut instances) = (Vec::<f32>::new(), Vec::<u32>::new(), Vec::<f32>::new());
        let mut list = Vec::new();
        let mut textures = vec![Self::texture(gpu, &crate::mesh::Image { width: 1, height: 1, rgba: vec![255; 4] })];
        // Append an asset to the shared buffers and say where its primitives went.
        let mut append = |path: &Path, links: &[String], axes: LinkAxes, scale: f32, textures: &mut Vec<wgpu::TextureView>| -> Result<Vec<Part>, String> {
            let mut mesh = Mesh::load_linked(path, links, axes)?;
            if scale != 1.0 {
                for vertex in mesh.vertices.chunks_exact_mut(crate::mesh::VERTEX_SCALARS) {
                    vertex[..3].iter_mut().for_each(|c| *c *= scale);
                }
            }
            eprintln!(
                "mesh {}: {} triangles, {} primitives, {} images, bounds {:.2?} .. {:.2?}",
                path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
                mesh.indices.len() / 3,
                mesh.primitives.len(),
                mesh.images.len(),
                mesh.min.map(|c| c * scale),
                mesh.max.map(|c| c * scale),
            );
            let texture_base = textures.len();
            for image in &mesh.images {
                textures.push(Self::texture(gpu, image));
            }
            let vertex_base = (vertices.len() / crate::mesh::VERTEX_SCALARS) as i32;
            let index_base = indices.len() as u32;
            let parts = mesh
                .primitives
                .iter()
                .map(|primitive| Part {
                    first_index: index_base + primitive.first_index,
                    index_count: primitive.index_count,
                    base_vertex: vertex_base + primitive.base_vertex,
                    color: primitive.color,
                    metallic: primitive.metallic,
                    roughness: primitive.roughness,
                    material: primitive.texture.map_or(0, |texture| texture_base + texture),
                    link: primitive.link,
                })
                .collect();
            vertices.extend(mesh.vertices);
            indices.extend(mesh.indices);
            Ok(parts)
        };
        let mut place = |part: &Part, pose: [f32; 7], slot: Option<(usize, Option<usize>)>| {
            list.push(Draw {
                first_index: part.first_index,
                index_count: part.index_count,
                base_vertex: part.base_vertex,
                instance: (instances.len() / INSTANCE_SCALARS) as u32,
                material: part.material,
                slot,
                visible: true,
            });
            // Position, scalar-first quaternion, color, metallic and roughness, then last frame's pose.
            instances.extend(pose);
            instances.extend(part.color);
            instances.extend([part.metallic, part.roughness]);
            instances.extend(pose);
        };
        let resolve = |file: &str| -> PathBuf { if Path::new(file).is_absolute() { file.into() } else { base.join(file) } };
        for draw in draws {
            let parts = append(&resolve(&draw.mesh), &[], LinkAxes::YUp, draw.scale.unwrap_or(1.0), &mut textures)?;
            for part in &parts {
                place(part, draw.pose.unwrap_or(REST), None);
            }
        }
        if let Some((config, trace)) = world {
            // Entities that name the same mesh share its vertices.
            let mut loaded: BTreeMap<u32, Vec<Part>> = BTreeMap::new();
            for (slot, entity) in trace.entities.iter().enumerate() {
                let Some(mesh) = config.mesh.get(&entity.mesh.to_string()) else {
                    eprintln!("entity {} (slot {}): no [world.mesh.{}]; not drawn", entity.id, slot + 1, entity.mesh);
                    continue;
                };
                if !loaded.contains_key(&entity.mesh) {
                    let axes = match mesh.axes.as_deref().unwrap_or("y-up") {
                        "y-up" => LinkAxes::YUp,
                        "z-up" => LinkAxes::ZUp,
                        other => return Err(format!("[world.mesh.{}]: unknown axes `{other}`", entity.mesh)),
                    };
                    if mesh.links.len() > trace.max_links {
                        return Err(format!(
                            "[world.mesh.{}] names {} links; the trace has {} link rows",
                            entity.mesh,
                            mesh.links.len(),
                            trace.max_links
                        ));
                    }
                    let parts = append(&resolve(&mesh.file), &mesh.links, axes, mesh.scale.unwrap_or(1.0), &mut textures)?;
                    loaded.insert(entity.mesh, parts);
                }
                for part in &loaded[&entity.mesh] {
                    place(part, REST, Some((slot, part.link)));
                }
            }
        }
        let buffer = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("base color"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let materials = (0..textures.len()).map(|_| None).collect();
        if indices.is_empty() {
            return Err("nothing to draw: no [[draw]] entry and no entity with a mesh".into());
        }
        Ok(Geometry {
            vertices: buffer("vertices", bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX),
            indices: buffer("indices", bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX),
            instances: buffer("instances", bytemuck::cast_slice(&instances), wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST),
            instance_data: instances,
            draws: list,
            textures,
            sampler,
            materials,
        })
    }

    fn texture(gpu: &Gpu, image: &crate::mesh::Image) -> wgpu::TextureView {
        let levels = mip_chain(image);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("base color"),
            size: wgpu::Extent3d { width: image.width, height: image.height, depth_or_array_layers: 1 },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, (width, height, pixels)) in levels.iter().enumerate() {
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(*height) },
                wgpu::Extent3d { width: *width, height: *height, depth_or_array_layers: 1 },
            );
        }
        texture.create_view(&Default::default())
    }

    fn pass_size(&self, pass: &PassCfg) -> Result<(u32, u32), String> {
        let mut size = None;
        for name in pass.outputs.keys().chain(pass.depth.iter()) {
            let target = self.targets.get(name).ok_or(format!("unknown target `{name}`"))?;
            if size.is_some_and(|size| size != target.size) {
                return Err("the targets of one pass must have the same size".into());
            }
            size = Some(target.size);
        }
        Ok(size.unwrap_or((self.width, self.height)))
    }

    fn bind(&self, gpu: &Gpu, layout: &wgpu::BindGroupLayout, used: &BTreeSet<u32>, writes: &[String], world: &World) -> wgpu::BindGroup {
        let mut entries = Vec::new();
        for &binding in used {
            let resource = match binding {
                FRAME => self.frame.as_entire_binding(),
                SCENE => self.scene.as_entire_binding(),
                b if (ONCE..ONCE_PREV).contains(&b) => self.once[(b - ONCE) as usize].0.as_entire_binding(),
                b if (ONCE_PREV..TARGET).contains(&b) => self.once[(b - ONCE_PREV) as usize].1.as_entire_binding(),
                b => {
                    let (previous, index) = if b >= TARGET_PREV { (true, b - TARGET_PREV) } else { (false, b - TARGET) };
                    let name = world.targets.iter().find(|(_, info)| info.index == index).expect("target").0;
                    let target = &self.targets[name];
                    wgpu::BindingResource::TextureView(if previous { &target.previous.as_ref().expect("history").1 } else { &target.view })
                }
            };
            entries.push(wgpu::BindGroupEntry { binding, resource });
        }
        for name in writes {
            entries.push(wgpu::BindGroupEntry {
                binding: STORE + world.targets[name].index,
                resource: wgpu::BindingResource::TextureView(&self.targets[name].view),
            });
        }
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
    }

    fn module(gpu: &Gpu, label: &str, source: String) -> wgpu::ShaderModule {
        if let Ok(directory) = std::env::var("RUMOCA_RENDER_DUMP") {
            let _ = std::fs::write(Path::new(&directory).join(format!("{label}.wgsl")), &source);
        }
        gpu.trusted_module(label, source)
    }

    fn pass(&mut self, gpu: &Gpu, world: &World, manifest: &Manifest, pass: &PassCfg) -> Result<Pass, String> {
        let device = &gpu.device;
        let (pass_width, pass_height) = self.pass_size(pass)?;
        let size_line = format!("    let pass_size = vec2<i32>({pass_width}, {pass_height});\n");
        let kernel_of = |name: &Option<String>, role: &str| -> Result<String, String> {
            let name = name.clone().ok_or(format!("the pass needs `{role}`"))?;
            if !world.kernels.contains_key(&name) {
                return Err(format!("unknown kernel `{name}`"));
            }
            Ok(name)
        };
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let built = match pass.kind.as_str() {
            "once" => {
                let name = kernel_of(&pass.kernel, "kernel")?;
                let mut module = Module::new(world, Stage::Once);
                module.fill(&name, &manifest.kernel[&name])?;
                let kernel = &world.kernels[&name];
                let source = format!(
                    "{}\n{}\n@compute @workgroup_size(1)\nfn once() {{\n{size_line}{}    for (var i = 0u; i < {}u; i++) {{ buf_{name}[i] = solved_y[i]; }}\n}}\n",
                    kernel.source,
                    module.declarations(&[], Some(&name)),
                    module.body,
                    kernel.y_count
                );
                let shader = Self::module(gpu, &format!("once_{name}"), source);
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("once"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("once"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let mut used = module.used.clone();
                used.insert(ONCE + world.once[&name]);
                let bind = self.bind(gpu, &pipeline.get_bind_group_layout(0), &used, &[], world);
                Pass::Compute { pipeline, bind, groups: (1, 1) }
            }
            "pixel" => {
                let name = kernel_of(&pass.kernel, "kernel")?;
                let mut module = Module::new(world, Stage::Pixel);
                module.fill(&name, &manifest.kernel[&name])?;
                let mut writes = Vec::new();
                let mut stores = String::new();
                for (target, outputs) in &pass.outputs {
                    let info = world.targets.get(target).ok_or(format!("unknown target `{target}`"))?;
                    writes.push((target.clone(), info.format));
                    stores += &format!("    textureStore(out_{target}, px, {});\n", module.packed(&name, outputs)?);
                }
                if writes.is_empty() {
                    return Err("a pixel pass needs `outputs`".into());
                }
                let source = format!(
                    "{}\n{}\n@compute @workgroup_size(8, 8)\nfn pixel(@builtin(global_invocation_id) at: vec3<u32>) {{\n\
                     {size_line}    if (i32(at.x) >= pass_size.x || i32(at.y) >= pass_size.y) {{ return; }}\n    let px = vec2<i32>(at.xy);\n{}{stores}}}\n",
                    world.kernels[&name].source,
                    module.declarations(&writes, None),
                    module.body,
                );
                let shader = Self::module(gpu, &format!("pixel_{name}"), source);
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("pixel"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("pixel"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let names: Vec<String> = writes.iter().map(|(name, _)| name.clone()).collect();
                let bind = self.bind(gpu, &pipeline.get_bind_group_layout(0), &module.used, &names, world);
                Pass::Compute { pipeline, bind, groups: (pass_width.div_ceil(8), pass_height.div_ceil(8)) }
            }
            "raster" => {
                let vertex_name = kernel_of(&pass.vertex, "vertex")?;
                let fragment_name = kernel_of(&pass.fragment, "fragment")?;
                // Fragment first: it decides what crosses between the stages.
                let mut fragment = Module::new(world, Stage::Fragment);
                fragment.fill(&fragment_name, &manifest.kernel[&fragment_name])?;
                let mut link = String::new();
                let mut location = 0;
                let mut vertex_copies = String::new();
                for (output, &width) in &fragment.varyings {
                    let (slot, extent) = world.kernels[&vertex_name]
                        .output_span(output)
                        .ok_or(format!("vertex kernel `{vertex_name}` has no output `{output}`"))?;
                    if extent < width {
                        return Err(format!("vertex output `{output}` has {extent} scalars; the fragment reads {width}"));
                    }
                    link += &format!("    @location({location}) v_{output}: vec4<f32>,\n");
                    let scalars: Vec<String> = (0..4).map(|i| if i < extent { format!("solved_y[{}]", slot + i) } else { "0.0".into() }).collect();
                    vertex_copies += &format!("    out.v_{output} = vec4<f32>({});\n", scalars.join(", "));
                    location += 1;
                }
                if fragment.wants_uv {
                    link += &format!("    @location({location}) a_uv: vec2<f32>,\n");
                    vertex_copies += "    out.a_uv = in.uv;\n";
                    location += 1;
                }
                if fragment.wants_color {
                    link += &format!("    @location({location}) a_color: vec3<f32>,\n");
                    vertex_copies += "    out.a_color = in.vcolor;\n";
                    location += 1;
                }
                for (field, kind, from) in [
                    ("pose_r", "vec3<f32>", "in.pose_r"),
                    ("pose_q", "vec4<f32>", "in.pose_q"),
                    ("prev_r", "vec3<f32>", "in.prev_r"),
                    ("prev_q", "vec4<f32>", "in.prev_q"),
                    ("color", "vec4<f32>", "in.color"),
                    ("material", "vec2<f32>", "in.material"),
                ] {
                    if fragment.flats.contains(field) {
                        link += &format!("    @location({location}) @interpolate(flat) i_{field}: {kind},\n");
                        vertex_copies += &format!("    out.i_{field} = {from};\n");
                        location += 1;
                    }
                }
                let mut colors = Vec::new();
                let mut results = String::new();
                let mut assigns = String::new();
                for (target, outputs) in &pass.outputs {
                    let index = colors.len();
                    results += &format!("    @location({index}) c{index}: vec4<f32>,\n");
                    assigns += &format!("    out.c{index} = {};\n", fragment.packed(&fragment_name, outputs)?);
                    colors.push(target.clone());
                }
                if colors.is_empty() {
                    return Err("a raster pass needs `outputs`".into());
                }
                let fragment_source = format!(
                    "{}\n{}\nstruct RumocaLink {{\n    @builtin(position) frag: vec4<f32>,\n{link}}}\nstruct RumocaResult {{\n{results}}}\n\
                     @fragment\nfn fragment(in: RumocaLink) -> RumocaResult {{\n{size_line}{}    var out: RumocaResult;\n{assigns}    return out;\n}}\n",
                    world.kernels[&fragment_name].source,
                    fragment.declarations(&[], None),
                    fragment.body,
                );

                let mut vertex = Module::new(world, Stage::Vertex);
                vertex.fill(&vertex_name, &manifest.kernel[&vertex_name])?;
                let (clip, clip_extent) = world.kernels[&vertex_name]
                    .output_span("clip")
                    .ok_or(format!("vertex kernel `{vertex_name}` needs an output `clip[4]`"))?;
                if clip_extent != 4 {
                    return Err("the vertex kernel's `clip` must have 4 scalars".into());
                }
                let vertex_source = format!(
                    "{}\n{}\nstruct RumocaVertex {{\n    @location(0) position: vec3<f32>,\n    @location(1) normal: vec3<f32>,\n    @location(2) uv: vec2<f32>,\n    @location(7) vcolor: vec3<f32>,\n\
                     @location(3) pose_r: vec3<f32>,\n    @location(4) pose_q: vec4<f32>,\n    @location(5) color: vec4<f32>,\n    @location(6) material: vec2<f32>,\n    @location(8) prev_r: vec3<f32>,\n    @location(9) prev_q: vec4<f32>,\n}}\n\
                     struct RumocaLink {{\n    @builtin(position) frag: vec4<f32>,\n{link}}}\n\
                     @vertex\nfn vertex(in: RumocaVertex) -> RumocaLink {{\n{size_line}{}    var out: RumocaLink;\n\
                     out.frag = vec4<f32>(solved_y[{clip}], solved_y[{}], solved_y[{}], solved_y[{}]);\n{vertex_copies}    return out;\n}}\n",
                    world.kernels[&vertex_name].source,
                    vertex.declarations(&[], None),
                    vertex.body,
                    clip + 1,
                    clip + 2,
                    clip + 3,
                );
                let vertex_shader = Self::module(gpu, &format!("vertex_{vertex_name}"), vertex_source);
                let fragment_shader = Self::module(gpu, &format!("fragment_{fragment_name}"), fragment_source);
                let color_targets: Vec<Option<wgpu::ColorTargetState>> =
                    colors.iter().map(|name| Some(world.targets[name].format.into())).collect();
                let vertex_attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 7 => Float32x3];
                let instance_attributes =
                    wgpu::vertex_attr_array![3 => Float32x3, 4 => Float32x4, 5 => Float32x4, 6 => Float32x2, 8 => Float32x3, 9 => Float32x4];
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("raster"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &vertex_shader,
                        entry_point: Some("vertex"),
                        buffers: &[
                            wgpu::VertexBufferLayout {
                                array_stride: (crate::mesh::VERTEX_SCALARS * 4) as u64,
                                step_mode: wgpu::VertexStepMode::Vertex,
                                attributes: &vertex_attributes,
                            },
                            wgpu::VertexBufferLayout {
                                array_stride: (INSTANCE_SCALARS * 4) as u64,
                                step_mode: wgpu::VertexStepMode::Instance,
                                attributes: &instance_attributes,
                            },
                        ],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &fragment_shader,
                        entry_point: Some("fragment"),
                        targets: &color_targets,
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                    depth_stencil: pass.depth.as_ref().map(|_| wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: true,
                        depth_compare: wgpu::CompareFunction::Less,
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    multiview: None,
                    cache: None,
                });
                let mut used = vertex.used.clone();
                used.extend(&fragment.used);
                let bind = self.bind(gpu, &pipeline.get_bind_group_layout(0), &used, &[], world);
                if fragment.wants_texture {
                    let layout = pipeline.get_bind_group_layout(1);
                    let geometry = self.geometry.as_mut().ok_or("a raster pass needs `[[draw]]` entries")?;
                    for (index, view) in geometry.textures.iter().enumerate() {
                        geometry.materials[index] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("material"),
                            layout: &layout,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&geometry.sampler) },
                            ],
                        }));
                    }
                }
                Pass::Raster {
                    pipeline,
                    bind,
                    colors,
                    depth: pass.depth.clone(),
                    clear: pass.clear.unwrap_or([0.0, 0.0, 0.0, 0.0]),
                    textured: fragment.wants_texture,
                }
            }
            other => return Err(format!("unknown pass kind `{other}`")),
        };
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("the GPU rejected the pass:\n{error}"));
        }
        Ok(built)
    }

    pub fn scene_value(&mut self, name: &str) -> Option<&mut [f32]> {
        let &(start, extent) = self.scene_slots.get(name)?;
        Some(&mut self.scene_values[start..start + extent])
    }

    pub fn present_view(&self) -> &wgpu::TextureView {
        &self.targets[&self.present].view
    }

    pub fn present_size(&self) -> (u32, u32) {
        self.targets[&self.present].size
    }

    /// Encode one frame. Call `finish_frame` after submitting.
    pub fn encode(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, time: f32) {
        let frame: [u32; 4] = [self.width, self.height, time.to_bits(), self.index];
        gpu.queue.write_buffer(&self.frame, 0, bytemuck::cast_slice(&frame));
        gpu.queue.write_buffer(&self.scene, 0, bytemuck::cast_slice(&self.scene_values));
        for pass in &self.passes {
            match pass {
                Pass::Compute { pipeline, bind, groups } => {
                    let mut compute = encoder.begin_compute_pass(&Default::default());
                    compute.set_pipeline(pipeline);
                    compute.set_bind_group(0, bind, &[]);
                    compute.dispatch_workgroups(groups.0, groups.1, 1);
                }
                Pass::Raster { pipeline, bind, colors, depth, clear, textured } => {
                    let attachments: Vec<_> = colors
                        .iter()
                        .map(|name| {
                            Some(wgpu::RenderPassColorAttachment {
                                view: &self.targets[name].view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color { r: clear[0], g: clear[1], b: clear[2], a: clear[3] }),
                                    store: wgpu::StoreOp::Store,
                                },
                            })
                        })
                        .collect();
                    let mut raster = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("raster"),
                        color_attachments: &attachments,
                        depth_stencil_attachment: depth.as_ref().map(|name| wgpu::RenderPassDepthStencilAttachment {
                            view: &self.targets[name].view,
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    let Some(geometry) = &self.geometry else { continue };
                    raster.set_pipeline(pipeline);
                    raster.set_bind_group(0, bind, &[]);
                    raster.set_vertex_buffer(0, geometry.vertices.slice(..));
                    raster.set_vertex_buffer(1, geometry.instances.slice(..));
                    raster.set_index_buffer(geometry.indices.slice(..), wgpu::IndexFormat::Uint32);
                    let mut bound = usize::MAX;
                    for draw in geometry.draws.iter().filter(|draw| draw.visible) {
                        if *textured && bound != draw.material {
                            if let Some(material) = &geometry.materials[draw.material] {
                                raster.set_bind_group(1, material, &[]);
                            }
                            bound = draw.material;
                        }
                        raster.draw_indexed(
                            draw.first_index..draw.first_index + draw.index_count,
                            draw.base_vertex,
                            draw.instance..draw.instance + 1,
                        );
                    }
                }
            }
        }
        // Keep this frame's history for the next one.
        for target in self.targets.values() {
            if let Some((previous, _)) = &target.previous {
                encoder.copy_texture_to_texture(
                    target.texture.as_image_copy(),
                    previous.as_image_copy(),
                    wgpu::Extent3d { width: target.size.0, height: target.size.1, depth_or_array_layers: 1 },
                );
            }
        }
        for (current, previous) in &self.once {
            encoder.copy_buffer_to_buffer(current, 0, previous, 0, current.size());
        }
    }

    /// Place the world's entities for `time`. Call once per frame, before `encode`.
    pub fn advance(&mut self, gpu: &Gpu, time: f32) {
        let (Some(trace), Some(geometry)) = (&self.trace, &mut self.geometry) else { return };
        let now = trace.at(f64::from(time));
        let before = self.last.take().unwrap_or_else(|| now.clone());
        for draw in &mut geometry.draws {
            let Some((entity, link)) = draw.slot else { continue };
            draw.visible = now.shows(entity, link);
            let at = draw.instance as usize * INSTANCE_SCALARS;
            geometry.instance_data[at..at + 7].copy_from_slice(&now.pose(entity, link));
            // A link that was not there last frame has not moved.
            let previous = if before.shows(entity, link) { before.pose(entity, link) } else { now.pose(entity, link) };
            geometry.instance_data[at + 13..at + 20].copy_from_slice(&previous);
        }
        gpu.queue.write_buffer(&geometry.instances, 0, bytemuck::cast_slice(&geometry.instance_data));
        self.last = Some(now);
    }

    pub fn render(&mut self, gpu: &Gpu, time: f32) {
        self.advance(gpu, time);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode(gpu, &mut encoder, time);
        gpu.queue.submit([encoder.finish()]);
        self.index += 1;
    }

    /// The presented target as RGBA float pixels, top row first.
    pub fn read(&self, gpu: &Gpu) -> Result<(u32, u32, Vec<f32>), String> {
        self.read_target(gpu, &self.present)
    }

    /// Any color target as RGBA float pixels, top row first.
    pub fn read_target(&self, gpu: &Gpu, name: &str) -> Result<(u32, u32, Vec<f32>), String> {
        let target = self.targets.get(name).ok_or(format!("no target `{name}`"))?;
        if target.texture.format() == wgpu::TextureFormat::Depth32Float {
            return Err(format!("target `{name}` is a depth target"));
        }
        let (width, height) = target.size;
        let half = target.texture.format() == wgpu::TextureFormat::Rgba16Float;
        let bytes = if half { 8 } else { 16 };
        let row = (width * bytes).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            target.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(height) },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (send, receive) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        gpu.wait();
        receive.recv().map_err(|e| e.to_string())?.map_err(|e| format!("readback failed: {e}"))?;
        let data = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height as usize {
            let line = &data[y * row as usize..y * row as usize + (width * bytes) as usize];
            if half {
                pixels.extend(line.chunks_exact(2).map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]]))));
            } else {
                pixels.extend(line.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
            }
        }
        Ok((width, height, pixels))
    }
}

fn half_to_f32(half: u16) -> f32 {
    let sign = if half & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((half >> 10) & 0x1f);
    let fraction = f32::from(half & 0x3ff);
    sign * match exponent {
        0 => fraction * 2f32.powi(-24),
        31 => if fraction == 0.0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15),
    }
}
