//! glTF geometry as resident vertex and index data.
//!
//! Loading is asset plumbing: node transforms are baked into vertices, glTF's
//! Y-up axes are mapped to ENU, and missing normals are filled from faces.
//! Nothing here decides how a surface looks.
//!
//! A mesh may name link nodes. Geometry under a link node is kept in that
//! node's own frame and tagged with the link's row, so a host can place it
//! with the link pose a model publishes.

use std::path::Path;

/// Scalars per vertex: position, normal, texture coordinate, linear color.
pub const VERTEX_SCALARS: usize = 11;

pub struct Primitive {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Index into `Mesh::images` of the base color texture.
    pub texture: Option<usize>,
    /// Row of the link this geometry moves with; `None` moves with the body.
    pub link: Option<usize>,
    /// KHR_materials_unlit: the base color is what the surface shows, such as a photograph of it.
    pub unlit: bool,
    /// The material keeps its own color wherever the mesh is placed: its name ends in "(as is)".
    /// A place's tint is for the paint, not for the glass and the tires.
    pub fixed: bool,
}

/// How a link node's own axes relate to the body frame its pose describes.
#[derive(Clone, Copy, PartialEq)]
pub enum LinkAxes {
    /// glTF axes: x forward, y up, z right. The usual authored asset.
    YUp,
    /// The node frame is the body frame, as in a tree exported from robot kinematics.
    ZUp,
}

pub struct Image {
    pub width: u32,
    pub height: u32,
    /// sRGB-encoded RGBA, 8 bits per channel.
    pub rgba: Vec<u8>,
    /// The asset's sampler clamps at the edges instead of repeating: a tile of a larger picture.
    pub clamp: bool,
}

#[derive(Default)]
pub struct Mesh {
    pub vertices: Vec<f32>,
    pub indices: Vec<u32>,
    pub primitives: Vec<Primitive>,
    pub images: Vec<Image>,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

type Mat4 = [[f32; 4]; 4];

fn multiply(a: &Mat4, b: &Mat4) -> Mat4 {
    // Column-major, as glTF stores them: result = a * b.
    let mut out = [[0.0; 4]; 4];
    for (column, out_column) in out.iter_mut().enumerate() {
        for (row, cell) in out_column.iter_mut().enumerate() {
            *cell = (0..4).map(|k| a[k][row] * b[column][k]).sum();
        }
    }
    out
}

fn point(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|row| m[0][row] * p[0] + m[1][row] * p[1] + m[2][row] * p[2] + m[3][row])
}

fn direction(m: &Mat4, d: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|row| m[0][row] * d[0] + m[1][row] * d[1] + m[2][row] * d[2])
}

/// glTF (x right, y up, z toward the viewer) to east, north, up.
fn enu(v: [f32; 3]) -> [f32; 3] {
    [v[0], -v[2], v[1]]
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if length > 0.0 { [v[0] / length, v[1] / length, v[2] / length] } else { [0.0, 0.0, 1.0] }
}

fn rgba8(image: &gltf::image::Data) -> Option<Image> {
    use gltf::image::Format;
    let pixels = &image.pixels;
    let rgba: Vec<u8> = match image.format {
        Format::R8G8B8A8 => pixels.clone(),
        Format::R8G8B8 => pixels.chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
        Format::R8 => pixels.iter().flat_map(|&c| [c, c, c, 255]).collect(),
        Format::R8G8 => pixels.chunks_exact(2).flat_map(|c| [c[0], c[0], c[0], c[1]]).collect(),
        _ => return None,
    };
    Some(Image { width: image.width, height: image.height, rgba, clamp: false })
}

impl Mesh {
    /// Load with the named nodes as links, in link-row order.
    pub fn load_linked(path: &Path, links: &[String], axes: LinkAxes) -> Result<Self, String> {
        let (document, buffers, images) =
            gltf::import(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut mesh = Mesh { min: [f32::MAX; 3], max: [f32::MIN; 3], ..Default::default() };
        // Keep image indices stable; an image in a format this loader does not
        // convert is replaced by one white texel.
        mesh.images = images
            .iter()
            .map(|image| rgba8(image).unwrap_or(Image { width: 1, height: 1, rgba: vec![255; 4], clamp: false }))
            .collect();
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let scene = document.default_scene().or_else(|| document.scenes().next());
        let scene = scene.ok_or_else(|| format!("{}: no scene", path.display()))?;
        let mut found = vec![false; links.len()];
        for node in scene.nodes() {
            mesh.node(&node, &identity, &buffers, links, axes, None, &mut found);
        }
        if let Some(missing) = found.iter().position(|found| !found) {
            return Err(format!("{}: no node named `{}`", path.display(), links[missing]));
        }
        if mesh.indices.is_empty() {
            return Err(format!("{}: no triangles", path.display()));
        }
        Ok(mesh)
    }

    #[allow(clippy::too_many_arguments)]
    fn node(
        &mut self,
        node: &gltf::Node,
        parent: &Mat4,
        buffers: &[gltf::buffer::Data],
        links: &[String],
        axes: LinkAxes,
        link: Option<usize>,
        found: &mut [bool],
    ) {
        // A link node starts a new frame: its own transform is what the pose replaces.
        let named = node.name().and_then(|name| links.iter().position(|link| link == name));
        let (world, link) = match named {
            Some(row) => {
                found[row] = true;
                ([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], Some(row))
            }
            None => (multiply(parent, &node.transform().matrix()), link),
        };
        if let Some(source) = node.mesh() {
            for primitive in source.primitives() {
                if primitive.mode() == gltf::mesh::Mode::Triangles {
                    self.primitive(&primitive, &world, buffers, link, axes);
                }
            }
        }
        for child in node.children() {
            self.node(&child, &world, buffers, links, axes, link, found);
        }
    }

    fn primitive(&mut self, primitive: &gltf::Primitive, world: &Mat4, buffers: &[gltf::buffer::Data], link: Option<usize>, axes: LinkAxes) {
        let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(|data| &data.0[..]));
        let Some(positions) = reader.read_positions() else { return };
        let enu = |v: [f32; 3]| if link.is_some() && axes == LinkAxes::ZUp { v } else { enu(v) };
        let positions: Vec<[f32; 3]> = positions.map(|p| enu(point(world, p))).collect();
        let indices: Vec<u32> = match reader.read_indices() {
            Some(indices) => indices.into_u32().collect(),
            None => (0..positions.len() as u32).collect(),
        };
        let mut normals: Vec<[f32; 3]> = match reader.read_normals() {
            Some(normals) => normals.map(|n| unit(enu(direction(world, n)))).collect(),
            None => Vec::new(),
        };
        if normals.len() != positions.len() {
            // Area-weighted face normals.
            normals = vec![[0.0; 3]; positions.len()];
            for triangle in indices.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|k| positions[triangle[k] as usize]);
                let (e1, e2) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
                let face = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
                for &vertex in triangle {
                    for axis in 0..3 {
                        normals[vertex as usize][axis] += face[axis];
                    }
                }
            }
            normals.iter_mut().for_each(|n| *n = unit(*n));
        }
        let coordinates: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
            Some(coordinates) => coordinates.into_f32().collect(),
            None => vec![[0.0; 2]; positions.len()],
        };
        let colors: Vec<[f32; 3]> = match reader.read_colors(0) {
            Some(colors) => colors.into_rgb_f32().collect(),
            None => Vec::new(),
        };
        let material = primitive.material();
        let pbr = material.pbr_metallic_roughness();
        let base_vertex = (self.vertices.len() / VERTEX_SCALARS) as i32;
        for (index, position) in positions.iter().enumerate() {
            for axis in 0..3 {
                self.min[axis] = self.min[axis].min(position[axis]);
                self.max[axis] = self.max[axis].max(position[axis]);
            }
            self.vertices.extend_from_slice(position);
            self.vertices.extend_from_slice(&normals[index]);
            self.vertices.extend_from_slice(&coordinates.get(index).copied().unwrap_or([0.0; 2]));
            self.vertices.extend_from_slice(&colors.get(index).copied().unwrap_or([1.0; 3]));
        }
        let base_texture = pbr.base_color_texture().map(|info| info.texture());
        if let Some(texture) = &base_texture {
            use gltf::texture::WrappingMode::ClampToEdge;
            if texture.sampler().wrap_s() == ClampToEdge && texture.sampler().wrap_t() == ClampToEdge {
                if let Some(image) = texture.source().and_then(|source| self.images.get_mut(source.index())) {
                    image.clamp = true;
                }
            }
        }
        self.primitives.push(Primitive {
            first_index: self.indices.len() as u32,
            index_count: indices.len() as u32,
            base_vertex,
            color: pbr.base_color_factor(),
            metallic: pbr.metallic_factor(),
            roughness: pbr.roughness_factor(),
            texture: base_texture.and_then(|texture| texture.source()).map(|image| image.index()),
            link,
            unlit: material.unlit(),
            fixed: material.name().is_some_and(|name| name.ends_with("(as is)")),
        });
        self.indices.extend(indices);
    }
}
