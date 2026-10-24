use super::*;

/// A manufactured right-hand side with an exact Jacobian-vector product.
struct Manufactured<F, J> {
    f: F,
    jvp: J,
}

impl<F, J> Rhs for Manufactured<F, J>
where
    F: Fn(f64, &[f64], &mut [f64]),
    J: Fn(f64, &[f64], &[f64], &mut [f64]),
{
    fn derivatives(&self, time: f64, state: &[f64], out: &mut [f64]) -> Result<(), StepFailure> {
        (self.f)(time, state, out);
        Ok(())
    }

    fn jacobian_vector_product(
        &self,
        time: f64,
        state: &[f64],
        seed: &[f64],
        out: &mut [f64],
    ) -> Result<(), StepFailure> {
        (self.jvp)(time, state, seed, out);
        Ok(())
    }
}

/// `x' = A x` for a dense `A`.
fn linear(a: Vec<Vec<f64>>) -> impl Rhs {
    let product = move |x: &[f64], out: &mut [f64]| {
        for (row, value) in a.iter().zip(out.iter_mut()) {
            *value = row.iter().zip(x).map(|(a, x)| a * x).sum();
        }
    };
    let jvp = product.clone();
    Manufactured {
        f: move |_t: f64, x: &[f64], out: &mut [f64]| product(x, out),
        jvp: move |_t: f64, _x: &[f64], v: &[f64], out: &mut [f64]| jvp(v, out),
    }
}

/// The lossless 10-section LC ladder of the energy benchmark, L = C = 1:
/// `x = [i[1..10], v[1..10]]`, `H = |x|^2 / 2`.
fn ladder() -> Vec<Vec<f64>> {
    let n = 10;
    let mut a = vec![vec![0.0; 2 * n]; 2 * n];
    a[0][n] = -1.0;
    for k in 1..n {
        a[k][n + k - 1] = 1.0;
        a[k][n + k] = -1.0;
    }
    for k in 0..n - 1 {
        a[n + k][k] = 1.0;
        a[n + k][k + 1] = -1.0;
    }
    a[2 * n - 1][n - 1] = 1.0;
    a
}

fn pendulum() -> impl Rhs {
    Manufactured {
        f: |_t: f64, x: &[f64], out: &mut [f64]| {
            out[0] = x[1];
            out[1] = -9.81 * x[0].sin();
        },
        jvp: |_t: f64, x: &[f64], v: &[f64], out: &mut [f64]| {
            out[0] = v[1];
            out[1] = -9.81 * x[0].cos() * v[0];
        },
    }
}

fn stepper(method: Method, step: f64, width: usize) -> FixedStepper {
    let mut stepper = FixedStepper::new(method, step, 1e-12, vec![1e-12; width]);
    stepper.restart(0.0);
    stepper
}

/// Integrate `steps` grid steps from `x0` and report the state after each.
fn integrate(
    rhs: &impl Rhs,
    method: Method,
    step: f64,
    x0: &[f64],
    steps: usize,
    mut each: impl FnMut(&[f64]),
) -> Vec<f64> {
    let mut stepper = stepper(method, step, x0.len());
    let (mut time, mut state) = (0.0, x0.to_vec());
    let stop = steps as f64 * step;
    for _ in 0..steps {
        (time, state) = stepper.advance(rhs, time, &state, stop).expect("step");
        each(&state);
    }
    assert!((time - stop).abs() <= 1e-9 * stop, "{time} vs {stop}");
    state
}

fn energy(x: &[f64]) -> f64 {
    0.5 * x.iter().map(|v| v * v).sum::<f64>()
}

#[test]
fn midpoint_conserves_the_oscillator_energy_over_a_million_steps() {
    let rhs = linear(vec![vec![0.0, 1.0], vec![-1.0, 0.0]]);
    let h0 = energy(&[1.0, 0.0]);
    let mut worst = 0.0_f64;
    integrate(
        &rhs,
        Method::ImplicitMidpoint,
        0.1,
        &[1.0, 0.0],
        1_000_000,
        |x| {
            worst = worst.max((energy(x) - h0).abs() / h0);
        },
    );
    assert!(worst < 1e-10, "relative energy drift {worst:e}");
}

#[test]
fn midpoint_conserves_the_ladder_energy_over_a_million_steps() {
    let rhs = linear(ladder());
    let mut x0 = vec![0.0; 20];
    x0[10] = 1.0;
    let h0 = energy(&x0);
    let mut worst = 0.0_f64;
    integrate(&rhs, Method::ImplicitMidpoint, 0.5, &x0, 1_000_000, |x| {
        worst = worst.max((energy(x) - h0).abs() / h0);
    });
    assert!(worst < 1e-10, "relative energy drift {worst:e}");
}

#[test]
fn rk4_drifts_where_midpoint_does_not() {
    // The control for the two conservation tests: same oscillator, same step,
    // an explicit fixed-step method of higher order loses energy steadily.
    let rhs = linear(vec![vec![0.0, 1.0], vec![-1.0, 0.0]]);
    let last = integrate(&rhs, Method::Rk4, 0.1, &[1.0, 0.0], 100_000, |_| {});
    let drift = (energy(&last) - 0.5).abs() / 0.5;
    assert!(drift > 1e-4, "RK4 drift {drift:e}");
}

/// Observed order from the final-state error at four successive halvings.
fn observed_orders(method: Method) -> Vec<f64> {
    let rhs = pendulum();
    let horizon = 2.0;
    let reference = integrate(
        &rhs,
        Method::Rk4,
        horizon / 64_000.0,
        &[1.0, 0.0],
        64_000,
        |_| {},
    );
    let errors: Vec<f64> = [40, 80, 160, 320, 640]
        .iter()
        .map(|&steps| {
            let last = integrate(
                &rhs,
                method,
                horizon / steps as f64,
                &[1.0, 0.0],
                steps,
                |_| {},
            );
            (last[0] - reference[0])
                .abs()
                .max((last[1] - reference[1]).abs())
        })
        .collect();
    errors
        .windows(2)
        .map(|pair| (pair[0] / pair[1]).log2())
        .collect()
}

#[test]
fn midpoint_converges_at_second_order_on_the_pendulum() {
    for order in observed_orders(Method::ImplicitMidpoint) {
        assert!((order - 2.0).abs() < 0.1, "observed order {order}");
    }
}

#[test]
fn rk4_converges_at_fourth_order_on_the_pendulum() {
    for order in observed_orders(Method::Rk4) {
        assert!((order - 4.0).abs() < 0.15, "observed order {order}");
    }
}

#[test]
fn a_step_shortened_by_a_boundary_restarts_the_grid_there() {
    let rhs = linear(vec![vec![0.0, 1.0], vec![-1.0, 0.0]]);
    let mut stepper = stepper(Method::ImplicitMidpoint, 0.1, 2);
    let (time, state) = stepper.advance(&rhs, 0.0, &[1.0, 0.0], 0.25).expect("step");
    assert!((time - 0.1).abs() < 1e-15);
    let (time, state) = stepper.advance(&rhs, time, &state, 0.25).expect("step");
    let (time, state) = stepper.advance(&rhs, time, &state, 0.25).expect("step");
    assert_eq!(time, 0.25, "the boundary shortens the third step");
    let (time, _) = stepper.advance(&rhs, time, &state, 10.0).expect("step");
    assert!(
        (time - 0.35).abs() < 1e-15,
        "the grid restarts at 0.25: {time}"
    );
}

#[test]
fn newton_failure_is_an_error_not_a_smaller_step() {
    // x' = x^2 from x = 1 blows up at t = 1; a step of 2 has no real stage.
    let rhs = Manufactured {
        f: |_t: f64, x: &[f64], out: &mut [f64]| out[0] = x[0] * x[0],
        jvp: |_t: f64, x: &[f64], v: &[f64], out: &mut [f64]| out[0] = 2.0 * x[0] * v[0],
    };
    let mut stepper = stepper(Method::ImplicitMidpoint, 2.0, 1);
    let failure = stepper
        .advance(&rhs, 0.0, &[1.0], 10.0)
        .expect_err("no real stage");
    assert!(
        matches!(
            failure,
            StepFailure::NewtonDiverged { .. } | StepFailure::LinearAlgebra(_)
        ),
        "{failure:?}"
    );
}
