//! The fixed-step solvers (fixed-step integrator proposal) through `rumoca sim`: selection by name
//! and step, conservation through the common host, events, and refusals.

use std::process::{Command, Output};

use tempfile::tempdir;

const OSCILLATOR: &str = "model FixedStepOscillator
  Real x(start = 1, fixed = true);
  Real v(start = 0, fixed = true);
  Real H = 0.5 * (x ^ 2 + v ^ 2);
equation
  der(x) = v;
  der(v) = -x;
end FixedStepOscillator;
";

const ANNOTATED: &str = "model FixedStepAnnotated
  Real x(start = 1, fixed = true);
  Real v(start = 0, fixed = true);
  Real H = 0.5 * (x ^ 2 + v ^ 2);
equation
  der(x) = v;
  der(v) = -x;
  annotation(__rumoca(Solver(FixedStep = 0.05)),
    experiment(StopTime = 10, Solver = \"implicit-midpoint\"));
end FixedStepAnnotated;
";

const BOUNCE: &str = "model FixedStepBounce
  Real theta(start = 1, fixed = true);
  Real w(start = 0, fixed = true);
  Real H = 0.5 * w ^ 2 + 9.81 * (1 - cos(theta));
equation
  der(theta) = w;
  der(w) = -9.81 * sin(theta);
  when theta < -0.5 then
    reinit(w, -pre(w));
  end when;
end FixedStepBounce;
";

/// Run `rumoca sim` on `source` and return the process output and the CSV.
fn sim(model: &str, source: &str, args: &[&str]) -> (Output, String) {
    let dir = tempdir().unwrap();
    let file = dir.path().join(format!("{model}.mo"));
    std::fs::write(&file, source).unwrap();
    let csv = dir.path().join("out.csv");
    let output = Command::new(env!("CARGO_BIN_EXE_rumoca"))
        .arg("sim")
        .arg(&file)
        .args(["--model", model, "--output"])
        .arg(&csv)
        .args(args)
        .output()
        .unwrap();
    let table = std::fs::read_to_string(&csv).unwrap_or_default();
    (output, table)
}

fn column(table: &str, name: &str) -> Vec<f64> {
    let mut lines = table.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let index = header.iter().position(|cell| *cell == name).unwrap();
    lines
        .map(|row| row.split(',').nth(index).unwrap().parse().unwrap())
        .collect()
}

fn max_relative_drift(energy: &[f64]) -> f64 {
    energy
        .iter()
        .map(|value| (value - energy[0]).abs() / energy[0])
        .fold(0.0, f64::max)
}

#[test]
fn implicit_midpoint_conserves_quadratic_energy_through_the_host() {
    // 10^5 steps of 0.1, sampled every 10 steps so samples sit on the grid.
    let (output, table) = sim(
        "FixedStepOscillator",
        OSCILLATOR,
        &[
            "--solver",
            "implicit-midpoint",
            "--fixed-step",
            "0.1",
            "--t-end",
            "10000",
            "--dt",
            "1",
            "--rtol",
            "1e-12",
            "--atol",
            "1e-12",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let drift = max_relative_drift(&column(&table, "H"));
    assert!(drift < 1e-10, "relative energy drift {drift:e}");
}

#[test]
fn fixed_rk4_runs_at_the_same_step_and_drifts() {
    let (output, table) = sim(
        "FixedStepOscillator",
        OSCILLATOR,
        &[
            "--solver",
            "fixed-rk4",
            "--fixed-step",
            "0.1",
            "--t-end",
            "10000",
            "--dt",
            "1",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let drift = max_relative_drift(&column(&table, "H"));
    assert!(drift > 1e-4, "RK4 drift {drift:e}");
}

#[test]
fn the_model_annotation_selects_the_method_and_its_step() {
    let (output, table) = sim("FixedStepAnnotated", ANNOTATED, &["--dt", "0.5"]);
    assert!(output.status.success(), "{output:?}");
    let drift = max_relative_drift(&column(&table, "H"));
    assert!(drift < 1e-10, "relative energy drift {drift:e}");
}

#[test]
fn a_state_event_is_located_and_the_step_sequence_restarts() {
    let (output, table) = sim(
        "FixedStepBounce",
        BOUNCE,
        &[
            "--solver",
            "implicit-midpoint",
            "--fixed-step",
            "0.01",
            "--t-end",
            "20",
            "--dt",
            "0.1",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let theta = column(&table, "theta");
    let lowest = theta.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        lowest > -0.5 - 1e-3,
        "the stop holds: lowest angle {lowest}"
    );
    // Elastic reversals keep the swing: energy stays near its start.
    let drift = max_relative_drift(&column(&table, "H"));
    assert!(drift < 1e-3, "relative energy drift {drift:e}");
}

#[test]
fn a_fixed_step_method_without_a_step_is_refused() {
    let (output, _) = sim(
        "FixedStepOscillator",
        OSCILLATOR,
        &["--solver", "implicit-midpoint", "--t-end", "1"],
    );
    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--fixed-step"), "{stderr}");
}
