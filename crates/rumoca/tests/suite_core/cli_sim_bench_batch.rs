//! `rumoca sim bench --batch` times every solver through the prepared batch run,
//! writes the last run's trajectory, and reports the numerical work it counted.

use std::process::Command;

use tempfile::tempdir;

const SOURCE: &str = "model BenchBatchFixture
  Real x(start = 1, fixed = true);
  Real v(start = 0, fixed = true);
equation
  der(x) = v;
  der(v) = -x;
  annotation(experiment(StopTime = 3));
end BenchBatchFixture;
";

fn bench(solver: &str, extra: &[&str]) -> (std::process::Output, std::path::PathBuf) {
    let dir = tempdir().unwrap().keep();
    let file = dir.join("BenchBatchFixture.mo");
    std::fs::write(&file, SOURCE).unwrap();
    let csv = dir.join("trajectory.csv");
    let output = Command::new(env!("CARGO_BIN_EXE_rumoca"))
        .args(["sim", "bench"])
        .arg(&file)
        .args(["--model", "BenchBatchFixture", "--solver", solver])
        .args([
            "--iterations",
            "1",
            "--warmups",
            "0",
            "--json",
            "--trajectory",
        ])
        .arg(&csv)
        .args(extra)
        .output()
        .unwrap();
    (output, csv)
}

fn counts(output: &std::process::Output) -> serde_json::Value {
    assert!(output.status.success(), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    report["last_run_counts"].clone()
}

#[test]
fn a_batch_rk_bench_counts_its_work_and_writes_the_trajectory() {
    let (output, csv) = bench("rk-like", &["--batch"]);
    let counts = counts(&output);
    assert_eq!(counts["integrator"], "rk45", "{counts}");
    let steps = counts["solver_steps"].as_u64().unwrap();
    assert!(steps > 0, "{counts}");
    // Dormand-Prince takes at least six new stages per accepted step.
    assert!(
        counts["derivative_evaluations"].as_u64().unwrap() >= 6 * steps,
        "{counts}"
    );
    assert_eq!(counts["newton_matrix_setups"], 0, "{counts}");
    let table = std::fs::read_to_string(&csv).unwrap();
    assert!(table.starts_with("time,x,v"), "{table}");
    let last = table.lines().last().unwrap();
    let time: f64 = last.split(',').next().unwrap().parse().unwrap();
    assert!((time - 3.0).abs() < 1e-12, "{last}");
}

#[test]
fn a_bdf_bench_counts_its_newton_matrices() {
    let (output, _csv) = bench("bdf", &[]);
    let counts = counts(&output);
    assert_eq!(counts["integrator"], "bdf", "{counts}");
    assert!(
        counts["newton_matrix_setups"].as_u64().unwrap() > 0,
        "{counts}"
    );
    assert!(
        counts["jacobian_vector_products"].as_u64().unwrap() > 0,
        "{counts}"
    );
}

#[test]
fn a_live_session_bench_refuses_a_trajectory() {
    let (output, _csv) = bench("rk-like", &[]);
    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--batch"), "{stderr}");
}
