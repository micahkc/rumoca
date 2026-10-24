//! The fixed-step methods, independent of the FMI plugin boundary so they can
//! be checked against manufactured problems.
//!
//! # References
//!
//! Implicit midpoint and its preservation of quadratic invariants: E. Hairer,
//! C. Lubich and G. Wanner, "Geometric Numerical Integration", 2nd ed.,
//! Springer 2006, sections II.1.1 and IV.2.1. The simplified Newton iteration
//! and its contraction-based stopping test: E. Hairer and G. Wanner, "Solving
//! Ordinary Differential Equations II", 2nd rev. ed., Springer 1996,
//! section IV.8.

use crate::hermite::HermiteInterval;
use crate::newton::NewtonMatrix;

/// Newton stops when the weighted RMS of `h·Δk` is at most this (MID-M5).
const NEWTON_TOLERANCE: f64 = 0.01;
/// Newton iterations allowed before the matrix is refreshed or the step fails.
const NEWTON_MAX_ITERATIONS: usize = 10;
/// A contraction rate above this refreshes the Newton matrix (MID-M4).
const NEWTON_SLOW_CONTRACTION: f64 = 0.5;

/// What a method needs from the model: state derivatives and their
/// directional derivative.
pub(crate) trait Rhs {
    fn derivatives(&self, time: f64, state: &[f64], out: &mut [f64]) -> Result<(), StepFailure>;

    fn jacobian_vector_product(
        &self,
        time: f64,
        state: &[f64],
        seed: &[f64],
        out: &mut [f64],
    ) -> Result<(), StepFailure>;

    /// Record that a Newton matrix was formed and factored.
    fn note_newton_matrix(&self) {}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Method {
    ImplicitMidpoint,
    Rk4,
}

impl Method {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::ImplicitMidpoint => "implicit-midpoint",
            Self::Rk4 => "fixed-rk4",
        }
    }
}

#[derive(Debug)]
pub(crate) enum StepFailure {
    /// The model refused an evaluation; the adapter knows the typed cause.
    Model,
    /// Newton did not converge even with a freshly formed matrix (MID-M6).
    NewtonDiverged {
        time: f64,
    },
    LinearAlgebra(String),
    NonFinite {
        time: f64,
    },
    /// The next grid point is not after the current time.
    NoProgress {
        from_time: f64,
        to_time: f64,
    },
}

/// One fixed-step integration: its grid, the cached derivative at the current
/// point, the midpoint stage and Newton matrix it reuses, and the last
/// accepted step's continuous extension.
pub(crate) struct FixedStepper {
    method: Method,
    step: f64,
    relative_tolerance: f64,
    absolute_tolerances: Vec<f64>,
    origin: f64,
    taken: u64,
    slope: Option<(u64, Vec<f64>)>,
    stage: Option<Vec<f64>>,
    newton: Option<NewtonMatrix>,
    interval: Option<HermiteInterval>,
}

impl FixedStepper {
    pub(crate) fn new(
        method: Method,
        step: f64,
        relative_tolerance: f64,
        absolute_tolerances: Vec<f64>,
    ) -> Self {
        Self {
            method,
            step,
            relative_tolerance,
            absolute_tolerances,
            origin: 0.0,
            taken: 0,
            slope: None,
            stage: None,
            newton: None,
            interval: None,
        }
    }

    pub(crate) fn width(&self) -> usize {
        self.absolute_tolerances.len()
    }

    /// Restart the step sequence at `time` and forget all history (MID-E2,
    /// MID-E3).
    pub(crate) fn restart(&mut self, time: f64) {
        self.origin = time;
        self.taken = 0;
        self.slope = None;
        self.stage = None;
        self.newton = None;
        self.interval = None;
    }

    pub(crate) fn interval(&self) -> Option<&HermiteInterval> {
        self.interval.as_ref()
    }

    /// Take one step from `(time, state)`: to the next grid point, or to
    /// `latest` when that comes first (MID-M7). A step that ends at `latest`
    /// off the grid restarts the grid there.
    pub(crate) fn advance(
        &mut self,
        rhs: &impl Rhs,
        time: f64,
        state: &[f64],
        latest: f64,
    ) -> Result<(f64, Vec<f64>), StepFailure> {
        let grid = self.origin + (self.taken + 1) as f64 * self.step;
        let roundoff = 16.0 * f64::EPSILON * latest.abs().max(1.0);
        let (end, on_grid) = if grid >= latest - roundoff {
            (latest, (grid - latest).abs() <= roundoff)
        } else {
            (grid, true)
        };
        let step = end - time;
        // `step <= 0.0` alone would admit NaN.
        if step.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || time + step == time {
            return Err(StepFailure::NoProgress {
                from_time: time,
                to_time: end,
            });
        }
        let start_slope = self.slope_at(rhs, time, state)?;
        let next = match self.method {
            Method::ImplicitMidpoint => self.midpoint_step(rhs, time, state, step, &start_slope)?,
            Method::Rk4 => rk4_step(rhs, time, state, step, &start_slope)?,
        };
        if !next.iter().all(|value| value.is_finite()) {
            return Err(StepFailure::NonFinite { time: end });
        }
        let mut end_slope = vec![0.0; next.len()];
        rhs.derivatives(end, &next, &mut end_slope)?;
        self.interval = Some(HermiteInterval::new(
            time,
            end,
            state.to_vec(),
            start_slope,
            next.clone(),
            end_slope.clone(),
        ));
        self.slope = Some((end.to_bits(), end_slope));
        if on_grid && end != latest {
            self.taken += 1;
        } else {
            self.origin = end;
            self.taken = 0;
        }
        Ok((end, next))
    }

    fn slope_at(
        &mut self,
        rhs: &impl Rhs,
        time: f64,
        state: &[f64],
    ) -> Result<Vec<f64>, StepFailure> {
        if let Some((bits, slope)) = self.slope.take()
            && bits == time.to_bits()
        {
            return Ok(slope);
        }
        let mut slope = vec![0.0; state.len()];
        rhs.derivatives(time, state, &mut slope)?;
        Ok(slope)
    }

    /// Solve `k = f(t + h/2, y + (h/2) k)` and return `y + h k` (MID-M2..M6).
    fn midpoint_step(
        &mut self,
        rhs: &impl Rhs,
        time: f64,
        state: &[f64],
        step: f64,
        start_slope: &[f64],
    ) -> Result<Vec<f64>, StepFailure> {
        let predictor = self.stage.take().unwrap_or_else(|| start_slope.to_vec());
        for attempt in 0..2 {
            let stale = self
                .newton
                .as_ref()
                .is_none_or(|matrix| !matrix.formed_for(step));
            if attempt == 1 || stale {
                let middle = along(state, 0.5 * step, &predictor);
                self.newton = Some(NewtonMatrix::assemble(
                    rhs,
                    time + 0.5 * step,
                    &middle,
                    step,
                )?);
                rhs.note_newton_matrix();
            }
            let mut stage = predictor.clone();
            if self.newton_iterate(rhs, time, state, step, &mut stage)? {
                let next = along(state, step, &stage);
                self.stage = Some(stage);
                return Ok(next);
            }
        }
        Err(StepFailure::NewtonDiverged { time })
    }

    /// Simplified Newton on the stage residual with the current matrix.
    /// `Ok(false)` asks for a refreshed matrix.
    fn newton_iterate(
        &self,
        rhs: &impl Rhs,
        time: f64,
        state: &[f64],
        step: f64,
        stage: &mut [f64],
    ) -> Result<bool, StepFailure> {
        let Some(matrix) = self.newton.as_ref() else {
            return Ok(false);
        };
        let mut correction = vec![0.0; state.len()];
        let mut previous: Option<f64> = None;
        for _ in 0..NEWTON_MAX_ITERATIONS {
            let middle = along(state, 0.5 * step, stage);
            rhs.derivatives(time + 0.5 * step, &middle, &mut correction)?;
            for (delta, value) in correction.iter_mut().zip(stage.iter()) {
                *delta -= value;
            }
            matrix.solve_in_place(&mut correction)?;
            for (value, delta) in stage.iter_mut().zip(&correction) {
                *value += delta;
            }
            let norm = self.weighted_rms(state, step, &correction);
            if let Some(converged) = newton_verdict(norm, previous) {
                return Ok(converged);
            }
            previous = Some(norm);
        }
        Ok(false)
    }

    /// RMS of `step·delta` weighted by `atol + rtol·|y|`.
    fn weighted_rms(&self, state: &[f64], step: f64, delta: &[f64]) -> f64 {
        let sum = state
            .iter()
            .zip(delta)
            .zip(&self.absolute_tolerances)
            .map(|((value, delta), absolute)| {
                let weight = absolute + self.relative_tolerance * value.abs();
                (step * delta / weight).powi(2)
            })
            .sum::<f64>();
        (sum / state.len().max(1) as f64).sqrt()
    }
}

/// Whether simplified Newton has converged (`Some(true)`), must stop for a
/// refreshed matrix (`Some(false)`), or should iterate again (`None`), from
/// this correction's weighted norm and the previous one's.
fn newton_verdict(norm: f64, previous: Option<f64>) -> Option<bool> {
    if !norm.is_finite() {
        return Some(false);
    }
    if norm <= f64::EPSILON {
        return Some(true);
    }
    let rate = norm / previous?;
    if rate >= 1.0 {
        return Some(false);
    }
    if rate / (1.0 - rate) * norm <= NEWTON_TOLERANCE {
        return Some(true);
    }
    (rate > NEWTON_SLOW_CONTRACTION).then_some(false)
}

fn rk4_step(
    rhs: &impl Rhs,
    time: f64,
    state: &[f64],
    step: f64,
    k1: &[f64],
) -> Result<Vec<f64>, StepFailure> {
    let width = state.len();
    let mut k2 = vec![0.0; width];
    let mut k3 = vec![0.0; width];
    let mut k4 = vec![0.0; width];
    rhs.derivatives(time + 0.5 * step, &along(state, 0.5 * step, k1), &mut k2)?;
    rhs.derivatives(time + 0.5 * step, &along(state, 0.5 * step, &k2), &mut k3)?;
    rhs.derivatives(time + step, &along(state, step, &k3), &mut k4)?;
    Ok((0..width)
        .map(|i| state[i] + step / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
        .collect())
}

/// `state + scale * slope`.
fn along(state: &[f64], scale: f64, slope: &[f64]) -> Vec<f64> {
    state
        .iter()
        .zip(slope)
        .map(|(value, rate)| value + scale * rate)
        .collect()
}

#[cfg(test)]
mod tests;
