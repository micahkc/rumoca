//! The scene a model publishes through `Rumoca.Simulation.Systems.Render`.
//!
//! The contract is the Render system's outputs: for each entity slot an `id`,
//! a `meshId`, a root `pose[7]`, a count `nLinks` and `linkPose[maxLinks,7]`.
//! Poses are ENU metres followed by a scalar-first unit quaternion. This
//! module reads those outputs from a simulation result and gives the poses at
//! a time. It knows nothing about which model produced them.

use std::collections::BTreeMap;
use std::path::Path;

pub type Pose = [f32; 7];

pub const REST: Pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

pub struct Entity {
    pub id: u32,
    pub mesh: u32,
}

pub struct Trace {
    pub entities: Vec<Entity>,
    pub max_links: usize,
    times: Vec<f64>,
    /// Per row: for each entity its root pose, then `max_links` link poses.
    poses: Vec<f32>,
    /// Per row and entity: active link rows.
    active: Vec<u32>,
    pub repeat: bool,
}

/// The poses of every entity at one instant.
#[derive(Clone)]
pub struct Snapshot {
    poses: Vec<Pose>,
    active: Vec<u32>,
    stride: usize,
}

impl Snapshot {
    /// The pose of an entity's body, or of one of its links.
    pub fn pose(&self, entity: usize, link: Option<usize>) -> Pose {
        self.poses[entity * self.stride + link.map_or(0, |link| link + 1)]
    }

    pub fn shows(&self, entity: usize, link: Option<usize>) -> bool {
        link.is_none_or(|link| (link as u32) < self.active[entity])
    }
}

fn fields(line: &str) -> Vec<String> {
    // Names hold commas inside brackets, so a header field may be quoted.
    let mut out = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(std::mem::take(&mut field)),
            c => field.push(c),
        }
    }
    out.push(field);
    out
}

impl Trace {
    /// Read the outputs of the Render system named `prefix` from a result file.
    pub fn load(path: &Path, prefix: &str, repeat: bool) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut lines = text.lines();
        let header = fields(lines.next().ok_or(format!("{}: empty", path.display()))?);
        let columns: BTreeMap<&str, usize> = header.iter().enumerate().map(|(i, name)| (name.as_str(), i)).collect();
        let column = |name: String| columns.get(name.as_str()).copied();
        let need = |name: String| column(name.clone()).ok_or(format!("{}: no column `{name}`", path.display()));
        let time = need("time".into())?;
        let mut count = 0;
        while column(format!("{prefix}.id[{}]", count + 1)).is_some() {
            count += 1;
        }
        if count == 0 {
            return Err(format!("{}: no `{prefix}.id[1]`; is `{prefix}` a Rumoca.Simulation.Systems.Render?", path.display()));
        }
        let mut max_links = 0;
        while column(format!("{prefix}.linkPose[1,{},1]", max_links + 1)).is_some() {
            max_links += 1;
        }
        // Column of every scalar, in the order a row is stored.
        let stride = 1 + max_links;
        let mut pose_columns = Vec::with_capacity(count * stride * 7);
        let mut scalar_columns = Vec::with_capacity(count * 3);
        for entity in 1..=count {
            for axis in 1..=7 {
                pose_columns.push(need(format!("{prefix}.pose[{entity},{axis}]"))?);
            }
            for link in 1..=max_links {
                for axis in 1..=7 {
                    pose_columns.push(need(format!("{prefix}.linkPose[{entity},{link},{axis}]"))?);
                }
            }
            scalar_columns.push(need(format!("{prefix}.id[{entity}]"))?);
            scalar_columns.push(need(format!("{prefix}.meshId[{entity}]"))?);
            scalar_columns.push(if max_links > 0 { need(format!("{prefix}.nLinks[{entity}]"))? } else { usize::MAX });
        }
        let (mut times, mut poses, mut active) = (Vec::new(), Vec::new(), Vec::new());
        let mut entities = Vec::new();
        for (number, line) in lines.enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let values: Vec<&str> = line.split(',').collect();
            let at = |column: usize| -> Result<f64, String> {
                values
                    .get(column)
                    .and_then(|value| value.trim().parse::<f64>().ok())
                    .ok_or(format!("{}: row {}: bad value in column {}", path.display(), number + 2, column + 1))
            };
            let now = at(time)?;
            // An event writes the instant twice; the later row is the state after it.
            if times.last().is_some_and(|&last| now <= last) {
                times.pop();
                poses.truncate(poses.len() - pose_columns.len());
                active.truncate(active.len() - count);
            }
            times.push(now);
            for &column in &pose_columns {
                poses.push(at(column)? as f32);
            }
            for entity in 0..count {
                let links = scalar_columns[entity * 3 + 2];
                active.push(if links == usize::MAX { 0 } else { at(links)?.round().max(0.0) as u32 });
                // A mesh is asked for once, at the first row that names one.
                let (id, mesh) = (at(scalar_columns[entity * 3])?.round() as u32, at(scalar_columns[entity * 3 + 1])?.round() as u32);
                if entities.len() <= entity {
                    entities.push(Entity { id, mesh });
                } else if entities[entity].mesh == 0 {
                    entities[entity].mesh = mesh;
                }
            }
        }
        if times.is_empty() {
            return Err(format!("{}: no rows", path.display()));
        }
        Ok(Self { entities, max_links, times, poses, active, repeat })
    }

    pub fn duration(&self) -> f64 {
        self.times[self.times.len() - 1] - self.times[0]
    }

    /// Poses at `time` seconds after the first row, interpolated between rows.
    pub fn at(&self, time: f64) -> Snapshot {
        let stride = 1 + self.max_links;
        let count = self.entities.len();
        let span = self.duration();
        let local = if self.repeat && span > 0.0 { time.rem_euclid(span) } else { time.clamp(0.0, span) };
        let now = self.times[0] + local;
        let after = self.times.partition_point(|&t| t <= now).min(self.times.len() - 1);
        let before = after.saturating_sub(1);
        let fraction = if after == before { 0.0 } else { ((now - self.times[before]) / (self.times[after] - self.times[before])).clamp(0.0, 1.0) as f32 };
        let width = count * stride * 7;
        let (a, b) = (&self.poses[before * width..(before + 1) * width], &self.poses[after * width..(after + 1) * width]);
        let poses = a
            .chunks_exact(7)
            .zip(b.chunks_exact(7))
            .map(|(a, b)| {
                // Positions blend linearly; rotations along the shorter arc, renormalized.
                let same = a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6];
                let sign = if same < 0.0 { -1.0 } else { 1.0 };
                let mut pose: Pose = std::array::from_fn(|i| {
                    if i < 3 { a[i] + fraction * (b[i] - a[i]) } else { a[i] + fraction * (sign * b[i] - a[i]) }
                });
                let length = pose[3..].iter().map(|c| c * c).sum::<f32>().sqrt();
                if length > 0.0 {
                    pose[3..].iter_mut().for_each(|c| *c /= length);
                } else {
                    pose[3..].copy_from_slice(&REST[3..]);
                }
                pose
            })
            .collect();
        // Which links exist does not blend: take the earlier row's.
        let active = self.active[before * count..(before + 1) * count].to_vec();
        Snapshot { poses, active, stride }
    }
}
