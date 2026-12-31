//! rumoca-render: a thin GPU host for Modelica rendering kernels.
//!
//! The host owns the device, the buffers and the frame loop. Every pixel value
//! comes from `rumoca_evaluate`, which rumoca generates from a Modelica model
//! with the `wgsl-function` target. The host binds named input slots and
//! dispatches; it contains no shading.

mod frame;
mod gpu;
mod kernel;
mod mesh;
mod window;
mod world;

use std::{collections::BTreeMap, fs, path::PathBuf, process::ExitCode, time::Instant};

struct Args {
    kernel: PathBuf,
    frame: Option<PathBuf>,
    kernels: PathBuf,
    set: Vec<(String, Vec<f32>)>,
    start_index: u32,
    show: Option<String>,
    scene: Option<PathBuf>,
    width: u32,
    height: u32,
    sized: bool,
    out: Option<PathBuf>,
    raw: Option<PathBuf>,
    frames: u32,
    window: bool,
    triangles: Option<PathBuf>,
    links: Vec<String>,
    link_axes_z_up: bool,
    /// For a live world drawn without a window: where its clock starts, and the step per frame.
    at: f64,
    dt: f64,
}

fn parse() -> Result<Args, String> {
    let mut args = Args {
        kernel: PathBuf::new(),
        frame: None,
        kernels: PathBuf::from("out/kernels"),
        set: Vec::new(),
        start_index: 0,
        show: None,
        scene: None,
        width: 640,
        height: 480,
        sized: false,
        out: None,
        raw: None,
        frames: 1,
        window: false,
        triangles: None,
        links: Vec::new(),
        link_axes_z_up: false,
        at: 0.0,
        dt: 1.0 / 60.0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--kernel" => args.kernel = value()?.into(),
            "--scene" => args.scene = Some(value()?.into()),
            "--frame" => args.frame = Some(value()?.into()),
            "--kernels" => args.kernels = value()?.into(),
            "--show" => args.show = Some(value()?),
            "--start-index" => args.start_index = value()?.parse().map_err(|_| "bad start index")?,
            "--set" => {
                let v = value()?;
                let (name, numbers) = v.split_once('=').ok_or("--set expects NAME=V1,V2,...")?;
                let numbers: Result<Vec<f32>, _> = numbers.split(',').map(|n| n.trim().parse::<f32>()).collect();
                args.set.push((name.to_string(), numbers.map_err(|_| "--set expects numbers")?));
            }
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--size expects WxH")?;
                args.width = w.parse().map_err(|_| "bad width")?;
                args.height = h.parse().map_err(|_| "bad height")?;
                args.sized = true;
            }
            "--out" => args.out = Some(value()?.into()),
            "--raw" => args.raw = Some(value()?.into()),
            "--frames" => args.frames = value()?.parse().map_err(|_| "bad frame count")?,
            "--window" => args.window = true,
            "--at" => args.at = value()?.parse().map_err(|_| "bad --at")?,
            "--dt" => args.dt = value()?.parse().map_err(|_| "bad --dt")?,
            "--triangles" => args.triangles = Some(value()?.into()),
            "--links" => args.links = value()?.split(',').map(str::to_owned).collect(),
            "--axes" => {
                args.link_axes_z_up = match value()?.as_str() {
                    "z-up" => true,
                    "y-up" => false,
                    other => return Err(format!("--axes {other}: expected y-up or z-up")),
                }
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if args.triangles.is_some() {
        return Ok(args);
    }
    if args.kernel.as_os_str().is_empty() && args.frame.is_none() {
        return Err("usage: rumoca-render --frame F.toml [--kernels DIR] [--set NAME=V,..] [--size WxH] [--start-index I] [--show TARGET] [--out F.png] [--raw F.f32] [--frames N] [--window]\n\
                    \x20          a live world without a window: [--at SECONDS] [--dt SECONDS]; an --out holding {} is written every frame\n\
                    \x20      rumoca-render --kernel K.wgsl [--scene S.json] [--size WxH] [--out F.png] [--raw F.f32] [--frames N] [--window]\n\
                    \x20      rumoca-render --triangles MESH.glb --out DIR [--links NODE,NODE,... [--axes y-up|z-up]]"
            .into());
    }
    Ok(args)
}

/// Scene values keyed by Modelica name. An array is given nested and stored
/// flattened in row-major order, the order of its slots in the kernel.
fn load_scene(path: &PathBuf) -> Result<BTreeMap<String, Vec<f32>>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let object = json.as_object().ok_or("scene must be a JSON object")?;
    let mut scene = BTreeMap::new();
    for (name, value) in object {
        let mut values = Vec::new();
        flatten(name, value, &mut values)?;
        scene.insert(name.clone(), values);
    }
    Ok(scene)
}

fn flatten(name: &str, value: &serde_json::Value, out: &mut Vec<f32>) -> Result<(), String> {
    match value {
        serde_json::Value::Number(n) => {
            out.push(n.as_f64().ok_or("non-finite scene value")? as f32);
            Ok(())
        }
        serde_json::Value::Array(items) => items.iter().try_for_each(|item| flatten(name, item, out)),
        _ => Err(format!("scene value {name} must be a number or nested array")),
    }
}

/// Write a mesh as plain arrays, for hosts that cast rays instead of rasterizing:
/// `vertices.f32` (position, normal, texture coordinate, color per vertex, ENU),
/// `indices.u32`, each image as `image_K.rgba8`, and `mesh.json` describing them.
fn dump_triangles(source: &PathBuf, out: &PathBuf, links: &[String], z_up: bool) -> Result<(), String> {
    let axes = if z_up { mesh::LinkAxes::ZUp } else { mesh::LinkAxes::YUp };
    let mesh = mesh::Mesh::load_linked(source, links, axes)?;
    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let write = |name: &str, bytes: &[u8]| fs::write(out.join(name), bytes).map_err(|e| format!("{name}: {e}"));
    write("vertices.f32", bytemuck::cast_slice(&mesh.vertices))?;
    write("indices.u32", bytemuck::cast_slice(&mesh.indices))?;
    for (index, image) in mesh.images.iter().enumerate() {
        write(&format!("image_{index}.rgba8"), &image.rgba)?;
    }
    let primitives: Vec<serde_json::Value> = mesh
        .primitives
        .iter()
        .map(|p| {
            serde_json::json!({ "first_index": p.first_index, "index_count": p.index_count, "base_vertex": p.base_vertex,
                "color": p.color, "metallic": p.metallic, "roughness": p.roughness, "texture": p.texture, "link": p.link })
        })
        .collect();
    let images: Vec<serde_json::Value> = mesh.images.iter().map(|i| serde_json::json!({ "width": i.width, "height": i.height })).collect();
    let summary = serde_json::json!({ "vertex_scalars": mesh::VERTEX_SCALARS, "vertices": mesh.vertices.len() / mesh::VERTEX_SCALARS,
        "indices": mesh.indices.len(), "min": mesh.min, "max": mesh.max, "primitives": primitives, "images": images });
    write("mesh.json", serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?.as_bytes())?;
    println!("{}", serde_json::json!({ "triangles": mesh.indices.len() / 3, "vertices": mesh.vertices.len() / mesh::VERTEX_SCALARS, "images": mesh.images.len() }));
    Ok(())
}

/// Render a frame graph headlessly: warm up, time `frames` frames, read back.
fn run_frame(args: &Args, manifest: &PathBuf) -> Result<(), String> {
    if args.window {
        return window::run(window::Content::Frame {
            manifest: manifest.clone(),
            kernels: args.kernels.clone(),
            set: args.set.clone(),
            size: args.sized.then_some((args.width, args.height)),
        });
    }
    let gpu = pollster::block_on(gpu::Gpu::headless())?;
    eprintln!("adapter: {}", gpu.adapter_name);
    let started = Instant::now();
    let mut graph = frame::FrameGraph::load(&gpu, manifest, &args.kernels, &args.set, args.sized.then_some((args.width, args.height)))?;
    gpu.wait();
    let setup = started.elapsed();
    // `--frames N` renders frame indices start..start+N; the last one is read back.
    graph.index = args.start_index;
    // A live world is stepped `--dt` per frame from `--at`; anything else is drawn at 60 frames per second.
    let live = graph.is_live();
    let every = args.out.as_ref().map(|path| path.to_string_lossy().into_owned()).filter(|path| path.contains("{}"));
    if live {
        graph.render(&gpu, args.at)?;
        gpu.wait();
    }
    let started = Instant::now();
    for frame in 0..args.frames {
        let time = if live { args.at + f64::from(frame + 1) * args.dt } else { f64::from(graph.index) / 60.0 };
        graph.render(&gpu, time)?;
        if let Some(pattern) = &every {
            let (width, height, pixels) = graph.read(&gpu)?;
            write_png(&PathBuf::from(pattern.replace("{}", &format!("{frame:05}"))), width, height, &pixels)?;
        }
    }
    gpu.wait();
    let per_frame = started.elapsed().as_secs_f64() / f64::from(args.frames.max(1));
    // `--show a,b,c --raw P` writes P.a, P.b, P.c; the first one is the image reported.
    let shown: Vec<&str> = args.show.as_deref().map_or(Vec::new(), |list| list.split(',').collect());
    for name in shown.iter().skip(1) {
        let (_, _, extra) = graph.read_target(&gpu, name)?;
        if let Some(path) = &args.raw {
            let file = format!("{}.{name}", path.display());
            fs::write(file, bytemuck::cast_slice::<f32, u8>(&extra)).map_err(|e| e.to_string())?;
        }
    }
    let (width, height, pixels) = match shown.first() {
        Some(target) => graph.read_target(&gpu, target)?,
        None => graph.read(&gpu)?,
    };
    println!(
        "{{\"width\":{width},\"height\":{height},\"triangles\":{},\"frames\":{},\"setup_ms\":{:.1},\"frame_ms\":{:.4},\"fps\":{:.1}}}",
        graph.triangles,
        args.frames,
        setup.as_secs_f64() * 1e3,
        per_frame * 1e3,
        1.0 / per_frame
    );
    if let Some(path) = &args.raw {
        let file = if shown.len() > 1 { format!("{}.{}", path.display(), shown[0]).into() } else { path.clone() };
        fs::write(file, bytemuck::cast_slice::<f32, u8>(&pixels)).map_err(|e| e.to_string())?;
    }
    if let (Some(path), None) = (&args.out, &every) {
        write_png(path, width, height, &pixels)?;
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args = parse()?;
    if let Some(source) = &args.triangles {
        return dump_triangles(source, args.out.as_ref().ok_or("--triangles needs --out DIR")?, &args.links, args.link_axes_z_up);
    }
    if let Some(manifest) = &args.frame {
        return run_frame(&args, manifest);
    }
    let source = fs::read_to_string(&args.kernel)
        .map_err(|e| format!("{}: {e}", args.kernel.display()))?;
    let kernel = kernel::Kernel::parse(&source)?;
    let scene = match &args.scene {
        Some(path) => load_scene(path)?,
        None => BTreeMap::new(),
    };
    let inputs = kernel.bind(&scene)?;

    if args.window {
        return window::run(window::Content::Pixel { kernel, inputs, width: args.width, height: args.height });
    }

    let gpu = pollster::block_on(gpu::Gpu::headless())?;
    eprintln!("adapter: {}", gpu.adapter_name);
    let started = Instant::now();
    let pass = gpu::PixelPass::new(&gpu, &kernel, args.width, args.height)?;
    let compile = started.elapsed();
    pass.upload(&gpu, &inputs, 0.0);

    // One warm-up dispatch so the measured frames exclude first-use costs.
    pass.dispatch(&gpu);
    gpu.wait();
    let started = Instant::now();
    for _ in 0..args.frames {
        pass.dispatch(&gpu);
    }
    gpu.wait();
    let per_frame = started.elapsed().as_secs_f64() / f64::from(args.frames.max(1));
    let pixels = pass.read(&gpu)?;

    println!(
        "{{\"width\":{},\"height\":{},\"frames\":{},\"pipeline_ms\":{:.3},\"frame_ms\":{:.4},\"mpix_per_s\":{:.1}}}",
        args.width,
        args.height,
        args.frames,
        compile.as_secs_f64() * 1e3,
        per_frame * 1e3,
        f64::from(args.width) * f64::from(args.height) / per_frame / 1e6
    );
    if let Some(path) = &args.raw {
        fs::write(path, bytemuck::cast_slice::<f32, u8>(&pixels)).map_err(|e| e.to_string())?;
    }
    if let Some(path) = &args.out {
        write_png(path, args.width, args.height, &pixels)?;
    }
    Ok(())
}

/// Presentation only: clamp and encode. The kernel's values are untouched in `--raw`.
fn write_png(path: &PathBuf, width: u32, height: u32, rgba: &[f32]) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|e| e.to_string())?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let bytes: Vec<u8> = rgba.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(&bytes).map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rumoca-render: {message}");
            ExitCode::FAILURE
        }
    }
}
