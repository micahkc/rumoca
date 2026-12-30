//! A compiled Modelica kernel: the generated WGSL plus its named slot table.
//!
//! The slot table is read from the `const rumoca_p_*` / `rumoca_y_*` lines the
//! `wgsl-pixel` target emits. A checked description from the compiler should
//! replace this text scan once the frame-graph target exists.

use std::collections::BTreeMap;

pub struct Kernel {
    pub source: String,
    pub p_count: usize,
    pub y_count: usize,
    inputs: BTreeMap<String, usize>,
    outputs: BTreeMap<String, usize>,
}

/// Inputs the host fills per invocation rather than from the scene.
const PER_PIXEL: [&str; 4] = ["row", "col", "width", "height"];

/// The generator's identifier rule: `]` is dropped, other punctuation becomes `_`.
pub fn sanitize(name: &str) -> String {
    name.chars()
        .filter(|c| *c != ']')
        .map(|c| if c.is_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

impl Kernel {
    pub fn parse(source: &str) -> Result<Self, String> {
        let mut inputs = BTreeMap::new();
        let mut outputs = BTreeMap::new();
        let (mut p_count, mut y_count) = (None, None);
        for line in source.lines() {
            let Some(rest) = line.trim().strip_prefix("const rumoca_") else { continue };
            let Some((name, value)) = rest.trim_end_matches(';').split_once('=') else { continue };
            let Ok(value) = value.trim().parse::<usize>() else { continue };
            match name.trim() {
                "p_count" => p_count = Some(value),
                "y_count" => y_count = Some(value),
                "work_cells" => {}
                slot => {
                    if let Some(input) = slot.strip_prefix("p_") {
                        inputs.insert(input.to_string(), value);
                    } else if let Some(output) = slot.strip_prefix("y_") {
                        outputs.insert(output.to_string(), value);
                    }
                }
            }
        }
        if !source.contains("fn rumoca_evaluate(time: f32) -> u32") {
            return Err("the kernel file has no rumoca_evaluate; compile it with the wgsl-pixel target".into());
        }
        Ok(Self {
            source: source.to_string(),
            p_count: p_count.ok_or("the kernel does not declare rumoca_p_count")?,
            y_count: y_count.ok_or("the kernel does not declare rumoca_y_count")?,
            inputs,
            outputs,
        })
    }

    /// Scalars reserved for the input starting at `slot`: up to the next input.
    fn extent(&self, slot: usize) -> usize {
        let next = self.inputs.values().copied().filter(|other| *other > slot).min();
        next.unwrap_or(self.p_count) - slot
    }

    /// Lay scene values out in slot order. Every scene key must name an input
    /// and fill it exactly; inputs the scene leaves out stay zero and are reported.
    pub fn bind(&self, scene: &BTreeMap<String, Vec<f32>>) -> Result<Vec<f32>, String> {
        let mut values = vec![0.0; self.p_count.max(1)];
        let mut bound = std::collections::BTreeSet::new();
        for (name, value) in scene {
            let slot = *self
                .inputs
                .get(&sanitize(name))
                .ok_or_else(|| format!("scene value {name} is not an input of this kernel"))?;
            let extent = self.extent(slot);
            if value.len() != extent {
                return Err(format!("scene value {name} has {} scalars; the kernel input has {extent}", value.len()));
            }
            values[slot..slot + extent].copy_from_slice(value);
            bound.insert(slot);
        }
        let missing: Vec<&str> = self
            .inputs
            .iter()
            .filter(|(name, slot)| !bound.contains(*slot) && !PER_PIXEL.contains(&name.as_str()))
            .map(|(name, _)| name.as_str())
            .collect();
        if !missing.is_empty() {
            eprintln!("note: {} kernel inputs left at zero: {}", missing.len(), missing.join(" "));
        }
        Ok(values)
    }

    /// First slot and scalar count of the input `name`.
    pub fn input(&self, name: &str) -> Option<(usize, usize)> {
        let slot = *self.inputs.get(&sanitize(name))?;
        Some((slot, self.extent(slot)))
    }

    /// First slot and scalar count of the output `name`.
    pub fn output_span(&self, name: &str) -> Option<(usize, usize)> {
        let slot = *self.outputs.get(&sanitize(name))?;
        let next = self.outputs.values().copied().filter(|other| *other > slot).min();
        Some((slot, next.unwrap_or(self.y_count) - slot))
    }

    pub fn input_names(&self) -> impl Iterator<Item = &str> {
        self.inputs.keys().map(String::as_str)
    }

    fn output(&self, name: &str) -> Result<usize, String> {
        self.outputs
            .get(name)
            .copied()
            .ok_or_else(|| format!("the kernel has no output {name}; a pixel kernel must publish rgb[3]"))
    }

    /// The kernel followed by the compute entry point that feeds it one pixel.
    pub fn pixel_shader(&self) -> Result<String, String> {
        let r = self.output("rgb")?;
        let (g, b) = (r + 1, r + 2);
        let mut per_pixel = String::new();
        let sources = [
            ("row", "f32(at.y) + 1.0"),
            ("col", "f32(at.x) + 1.0"),
            ("width", "f32(frame.width)"),
            ("height", "f32(frame.height)"),
        ];
        for (name, expression) in sources {
            if let Some(slot) = self.inputs.get(name) {
                per_pixel += &format!("    p[{slot}] = {expression};\n");
            }
        }
        // Alpha carries the kernel's own fault report: 1 for a clean invocation.
        Ok(format!(
            r#"{kernel}

struct RumocaFrame {{ width: u32, height: u32, time: f32, pad: u32 }}
@group(0) @binding(0) var<uniform> frame: RumocaFrame;
@group(0) @binding(1) var<storage, read> scene: array<f32>;
@group(0) @binding(2) var image: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn pixel(@builtin(global_invocation_id) at: vec3<u32>) {{
    if (at.x >= frame.width || at.y >= frame.height) {{ return; }}
    for (var i = 0u; i < {p_count}u; i++) {{ p[i] = scene[i]; }}
{per_pixel}    let faults = rumoca_evaluate(frame.time);
    textureStore(image, vec2<i32>(at.xy),
        vec4<f32>(solved_y[{r}], solved_y[{g}], solved_y[{b}], select(1.0, 0.0, faults != 0u)));
}}
"#,
            kernel = self.source,
            p_count = self.p_count,
        ))
    }
}
