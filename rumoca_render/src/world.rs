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

/// A model stepped as the frames are drawn: `rumoca sim --serve-stdio`, one session.
///
/// The session is rumoca's own solver and the same model a batch run would simulate. Each frame
/// the host advances it to the frame's time and reads the Render system's outputs, and any model
/// variables the manifest maps to scene values. Scene values the manifest maps to model inputs are
/// written when they change.
pub struct Live {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: std::io::BufReader<std::process::ChildStdout>,
    log: std::path::PathBuf,
    pub entities: Vec<Entity>,
    pub max_links: usize,
    /// Every variable read each frame: poses, link counts, then mapped variables.
    names: Vec<String>,
    /// For each mapped variable after the poses and counts: the scene scalar it fills.
    reads: Vec<usize>,
    /// Model inputs and the scene scalar each takes its value from.
    writes: Vec<(String, usize)>,
    written: Vec<f32>,
    pub time: f64,
    pub engine: String,
}

/// What starting a session needs: the command line after `rumoca`, and where to run it.
pub struct LiveStart<'a> {
    pub program: &'a Path,
    pub arguments: Vec<String>,
    pub folder: &'a Path,
    pub render: &'a str,
    /// Model variable and the scene scalar it fills.
    pub reads: Vec<(String, usize)>,
    /// Model input and the scene scalar it follows.
    pub writes: Vec<(String, usize)>,
}

impl Live {
    pub fn start(start: LiveStart) -> Result<Self, String> {
        use std::process::{Command, Stdio};
        std::fs::create_dir_all(start.folder).map_err(|e| format!("{}: {e}", start.folder.display()))?;
        let log = start.folder.join("session.log");
        let errors = std::fs::File::create(&log).map_err(|e| format!("{}: {e}", log.display()))?;
        // The folder is empty of models on purpose: rumoca loads the Modelica files it finds where it runs.
        let mut child = Command::new(start.program)
            .args(&start.arguments)
            .current_dir(start.folder)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(errors)
            .spawn()
            .map_err(|e| format!("{}: {e}", start.program.display()))?;
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let stdout = std::io::BufReader::new(child.stdout.take().ok_or("no stdout")?);
        let mut live = Self {
            child,
            stdin,
            stdout,
            log,
            entities: Vec::new(),
            max_links: 0,
            names: Vec::new(),
            reads: Vec::new(),
            writes: start.writes,
            written: Vec::new(),
            time: 0.0,
            engine: String::new(),
        };
        let hello = live.event()?;
        live.engine = hello["engine"]["engine"].as_str().unwrap_or("?").to_string();
        let names = live.call(serde_json::json!({"command": "variable_names"}))?;
        let known: std::collections::BTreeSet<&str> =
            names["names"].as_array().map(|names| names.iter().filter_map(|name| name.as_str()).collect()).unwrap_or_default();
        let prefix = start.render;
        let mut count = 0;
        while known.contains(format!("{prefix}.id[{}]", count + 1).as_str()) {
            count += 1;
        }
        if count == 0 {
            return Err(format!("the model has no `{prefix}.id[1]`; is `{prefix}` a Rumoca.Simulation.Systems.Render?"));
        }
        while known.contains(format!("{prefix}.linkPose[1,{},1]", live.max_links + 1).as_str()) {
            live.max_links += 1;
        }
        let ids: Vec<String> = (1..=count).flat_map(|entity| [format!("{prefix}.id[{entity}]"), format!("{prefix}.meshId[{entity}]")]).collect();
        let values = live.call(serde_json::json!({"command": "values", "names": ids}))?;
        for entity in 0..count {
            let whole = |index: usize| values["values"][index].as_f64().unwrap_or(0.0).round() as u32;
            live.entities.push(Entity { id: whole(entity * 2), mesh: whole(entity * 2 + 1) });
        }
        for entity in 1..=count {
            for axis in 1..=7 {
                live.names.push(format!("{prefix}.pose[{entity},{axis}]"));
            }
            for link in 1..=live.max_links {
                for axis in 1..=7 {
                    live.names.push(format!("{prefix}.linkPose[{entity},{link},{axis}]"));
                }
            }
        }
        for entity in 1..=count {
            if live.max_links > 0 {
                live.names.push(format!("{prefix}.nLinks[{entity}]"));
            }
        }
        for (name, slot) in start.reads {
            if !known.contains(name.as_str()) {
                return Err(format!("the model has no variable `{name}`"));
            }
            live.names.push(name);
            live.reads.push(slot);
        }
        let inputs = live.call(serde_json::json!({"command": "input_names"}))?;
        for (name, _) in &live.writes {
            if !inputs["names"].as_array().is_some_and(|names| names.iter().any(|input| input.as_str() == Some(name))) {
                return Err(format!("the model has no input `{name}`"));
            }
        }
        Ok(live)
    }

    fn event(&mut self) -> Result<serde_json::Value, String> {
        use std::io::BufRead;
        let mut line = String::new();
        let read = self.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
        if read == 0 {
            let log = std::fs::read_to_string(&self.log).unwrap_or_default();
            let tail: Vec<&str> = log.lines().filter(|line| !line.contains("warning[")).rev().take(12).collect();
            return Err(format!("the simulation session ended:\n{}", tail.into_iter().rev().collect::<Vec<_>>().join("\n")));
        }
        let event: serde_json::Value = serde_json::from_str(&line).map_err(|e| format!("session reply: {e}"))?;
        if event["event"] == "error" {
            return Err(format!("simulation: {} {}", event["code"].as_str().unwrap_or(""), event["message"].as_str().unwrap_or("")));
        }
        Ok(event)
    }

    fn call(&mut self, command: serde_json::Value) -> Result<serde_json::Value, String> {
        use std::io::Write;
        writeln!(self.stdin, "{command}").and_then(|()| self.stdin.flush()).map_err(|e| format!("simulation session: {e}"))?;
        self.event()
    }

    /// Write changed inputs, advance to `time` (never backwards) and read this instant's poses.
    pub fn advance(&mut self, time: f64, scene: &mut [f32]) -> Result<Snapshot, String> {
        let now: Vec<f32> = self.writes.iter().map(|&(_, slot)| scene[slot]).collect();
        if now != self.written {
            let inputs: Vec<serde_json::Value> =
                self.writes.iter().zip(&now).map(|((name, _), value)| serde_json::json!([name, f64::from(*value)])).collect();
            self.call(serde_json::json!({"command": "set_inputs", "inputs": inputs}))?;
            self.written = now;
        }
        if time > self.time {
            let reply = self.call(serde_json::json!({"command": "advance_to", "time": time}))?;
            self.time = reply["time"].as_f64().unwrap_or(time);
        }
        let reply = self.call(serde_json::json!({"command": "values", "names": self.names}))?;
        let values = reply["values"].as_array().ok_or("session reply without values")?;
        let number = |index: usize| values[index].as_f64().unwrap_or(0.0);
        let stride = 1 + self.max_links;
        let count = self.entities.len();
        let poses: Vec<Pose> = (0..count * stride)
            .map(|row| {
                let mut pose: Pose = std::array::from_fn(|axis| number(row * 7 + axis) as f32);
                let length = pose[3..].iter().map(|c| c * c).sum::<f32>().sqrt();
                if length > 0.0 {
                    pose[3..].iter_mut().for_each(|c| *c /= length);
                } else {
                    pose[3..].copy_from_slice(&REST[3..]);
                }
                pose
            })
            .collect();
        let after = count * stride * 7;
        let active: Vec<u32> = (0..count).map(|entity| if self.max_links > 0 { number(after + entity).round().max(0.0) as u32 } else { 0 }).collect();
        let after = after + if self.max_links > 0 { count } else { 0 };
        for (index, &slot) in self.reads.iter().enumerate() {
            scene[slot] = number(after + index) as f32;
        }
        Ok(Snapshot { poses, active, stride })
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        use std::io::Write;
        let _ = writeln!(self.stdin, "{{\"command\":\"close\"}}");
        let _ = self.stdin.flush();
        for _ in 0..40 {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
