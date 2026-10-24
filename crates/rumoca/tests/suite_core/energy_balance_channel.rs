//! The energy balance channel (energy balance proposal) through `rumoca sim` and
//! `rumoca compile --emit-standard-modelica`: near zero on correct models,
//! large on a KCL sign error, and portable as ordinary Modelica.

use std::process::{Command, Output};

use tempfile::tempdir;

/// A four-section lossless LC ladder written node by node, with `iC2`'s KCL
/// sign as a placeholder so the correct and the buggy model share one text.
fn ladder(name: &str, kcl_two: &str) -> String {
    format!(
        "model {name}
  Real i1(start = 0, fixed = true); Real i2(start = 0, fixed = true);
  Real i3(start = 0, fixed = true); Real i4(start = 0, fixed = true);
  Real v1(start = 1, fixed = true); Real v2(start = 0, fixed = true);
  Real v3(start = 0, fixed = true); Real v4(start = 0, fixed = true);
  Real iC1; Real iC2; Real iC3; Real iC4;
equation
  der(i1) = -v1;
  der(i2) = v1 - v2;
  der(i3) = v2 - v3;
  der(i4) = v3 - v4;
  iC1 = i1 - i2;
  iC2 = {kcl_two};
  iC3 = i3 - i4;
  iC4 = i4;
  der(v1) = iC1;
  der(v2) = iC2;
  der(v3) = iC3;
  der(v4) = iC4;
  annotation(__rumoca(Energy(
    stored = 0.5 * (i1 ^ 2 + i2 ^ 2 + i3 ^ 2 + i4 ^ 2 + v1 ^ 2 + v2 ^ 2 + v3 ^ 2 + v4 ^ 2))));
end {name};
"
    )
}

const DAMPED_DRIVEN: &str = "model DampedDriven
  parameter Real b = 0.2;
  Real x(start = 1, fixed = true);
  Real v(start = 0, fixed = true);
  Real F = sin(2 * time);
equation
  der(x) = v;
  der(v) = -x - b * v + F;
  annotation(__rumoca(Energy(stored = 0.5 * (x ^ 2 + v ^ 2), supply = F * v,
    dissipation = b * v ^ 2)));
end DampedDriven;
";

fn rumoca(source: &str, model: &str, args: &[&str]) -> (Output, Option<String>) {
    let dir = tempdir().unwrap();
    let file = dir.path().join(format!("{model}.mo"));
    std::fs::write(&file, source).unwrap();
    let csv = dir.path().join("out.csv");
    let mut command = Command::new(env!("CARGO_BIN_EXE_rumoca"));
    command.args(args).arg(&file).args(["--model", model]);
    if args.first() == Some(&"sim") {
        command.arg("--output").arg(&csv);
    }
    let output = command.output().unwrap();
    (output, std::fs::read_to_string(&csv).ok())
}

/// The largest |energy_residual| relative to the initial stored energy.
fn relative_residual(source: &str, model: &str, extra: &[&str]) -> f64 {
    let mut args = vec![
        "sim", "--solver", "bdf", "--rtol", "1e-8", "--atol", "1e-10",
    ];
    args.extend_from_slice(extra);
    let (output, table) = rumoca(source, model, &args);
    assert!(output.status.success(), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Energy balance: max |H(t) - H(0)"),
        "{stderr}"
    );
    let table = table.expect("csv written");
    let mut lines = table.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let at = |name: &str| header.iter().position(|cell| *cell == name).unwrap();
    let (residual, ledger) = (at("energy_residual"), at("energy_ledger"));
    let rows: Vec<Vec<f64>> = lines
        .map(|row| row.split(',').map(|cell| cell.parse().unwrap()).collect())
        .collect();
    let initial = rows[0][ledger].abs();
    rows.iter()
        .map(|row| row[residual].abs())
        .fold(0.0, f64::max)
        / initial
}

/// The residual measures the solver as well as the model: BDF dissipates a
/// little energy even at rtol 1e-8 (about 2e-6 of it on this ladder in 60 s),
/// so "near zero" is 1e-5, three decades under the sign error's 1e-2.
#[test]
fn the_residual_stays_near_zero_on_correct_models() {
    let lossless = relative_residual(&ladder("Ladder", "i2 - i3"), "Ladder", &["--t-end", "60"]);
    assert!(lossless < 1e-5, "lossless ladder residual {lossless:e}");
    let driven = relative_residual(DAMPED_DRIVEN, "DampedDriven", &["--t-end", "30"]);
    assert!(driven < 1e-5, "damped driven residual {driven:e}");
}

#[test]
fn the_residual_flags_one_flipped_kcl_sign() {
    // Ten periods of the ladder's slowest mode is about 60 s; the bug shows
    // long before.
    let buggy = relative_residual(&ladder("Buggy", "i2 + i3"), "Buggy", &["--t-end", "60"]);
    assert!(buggy > 1e-2, "buggy ladder residual {buggy:e}");
}

#[test]
fn standard_modelica_carries_the_expansion() {
    let (output, _) = rumoca(
        DAMPED_DRIVEN,
        "DampedDriven",
        &["compile", "--emit-standard-modelica"],
    );
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        text.contains("der(energy_ledger) = (F * v) - (b * v ^ 2);"),
        "{text}"
    );
    assert!(
        text.contains("energy_residual = (0.5 * (x ^ 2 + v ^ 2)) - energy_ledger;"),
        "{text}"
    );
}
