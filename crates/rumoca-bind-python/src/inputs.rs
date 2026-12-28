//! Time-varying `simulate(inputs=...)`: every input spec becomes zero-order-hold
//! breakpoints of one [`InputSchedule`], which the batch run applies as input
//! events at their exact times.
//!
//! An input spec is one of
//! - a number: held constant over the run;
//! - a `(times, values)` pair of equal-length sequences: a zero-order-hold
//!   table, holding `values[i]` on `[times[i], times[i+1])`, the first value
//!   before `times[0]`, and the last value after the final time;
//! - a callable `f(t) -> float`: sampled on the output grid and held between
//!   samples (resolution is the output `dt`).

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyMapping, PySequence};
use rumoca_sim::{InputBreakpoint, InputSchedule};

use crate::error::{ApiError, ApiResult};

/// The run window a schedule is built for.
pub(crate) struct InputWindow {
    pub(crate) t_start: f64,
    pub(crate) t_end: f64,
    /// Sampling interval for callable inputs (the output interval).
    pub(crate) sample_dt: f64,
}

/// Build the schedule for `inputs`, checking every name against the model's
/// scalar input names (`known`).
pub(crate) fn input_schedule(
    inputs: &Bound<'_, PyAny>,
    known: &[String],
    window: &InputWindow,
) -> ApiResult<InputSchedule> {
    let mapping = inputs.downcast::<PyMapping>().map_err(|_| {
        ApiError::Py(PyTypeError::new_err(
            "inputs must be a mapping of input name to a number, a (times, values) pair, \
             or a callable f(t)",
        ))
    })?;
    // (time, name, value), in input-major order so a stable sort keeps a
    // deterministic name order within one instant.
    let mut changes: Vec<(f64, String, f64)> = Vec::new();
    for item in mapping.items()?.iter()? {
        let (name, spec): (String, Bound<'_, PyAny>) = item?.extract()?;
        check_input_name(&name, known)?;
        let series = input_series(&name, &spec, window)?;
        // Drop repeats so a held value never costs an input event.
        let mut previous: Option<f64> = None;
        for (time, value) in series {
            if previous.is_some_and(|p| p.to_bits() == value.to_bits()) {
                continue;
            }
            previous = Some(value);
            changes.push((time, name.clone(), value));
        }
    }
    changes.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut breakpoints: Vec<InputBreakpoint> = Vec::new();
    for (time, name, value) in changes {
        match breakpoints.last_mut() {
            Some(last) if last.time.to_bits() == time.to_bits() => last.values.push((name, value)),
            _ => breakpoints.push(InputBreakpoint {
                time,
                values: vec![(name, value)],
            }),
        }
    }
    InputSchedule::new(breakpoints).map_err(|reason| ApiError::Py(PyValueError::new_err(reason)))
}

fn check_input_name(name: &str, known: &[String]) -> ApiResult<()> {
    if known.iter().any(|k| k == name) {
        return Ok(());
    }
    Err(ApiError::Py(PyKeyError::new_err(
        crate::unknown_scalar_message("input", name, known),
    )))
}

/// The `(time, value)` changes one input spec requests, in increasing time.
fn input_series(
    name: &str,
    spec: &Bound<'_, PyAny>,
    window: &InputWindow,
) -> ApiResult<Vec<(f64, f64)>> {
    if spec.is_callable() {
        return sample_callable(name, spec, window);
    }
    if let Ok(value) = spec.extract::<f64>() {
        return Ok(vec![(window.t_start, value)]);
    }
    if let Some((times, values)) = table_pair(spec) {
        return table_series(name, times, values, window);
    }
    Err(ApiError::Py(PyTypeError::new_err(format!(
        "input {name:?}: expected a number, a (times, values) pair, or a callable f(t); \
         got {}",
        spec.get_type().name()?
    ))))
}

/// A `(times, values)` pair of numeric sequences (tuple, list, or arrays).
fn table_pair(spec: &Bound<'_, PyAny>) -> Option<(Vec<f64>, Vec<f64>)> {
    let pair = spec.downcast::<PySequence>().ok()?;
    if pair.len().ok()? != 2 {
        return None;
    }
    let times = pair.get_item(0).ok()?.extract::<Vec<f64>>().ok()?;
    let values = pair.get_item(1).ok()?.extract::<Vec<f64>>().ok()?;
    Some((times, values))
}

fn table_series(
    name: &str,
    times: Vec<f64>,
    values: Vec<f64>,
    window: &InputWindow,
) -> ApiResult<Vec<(f64, f64)>> {
    let invalid =
        |reason: String| ApiError::Py(PyValueError::new_err(format!("input {name:?}: {reason}")));
    if times.len() != values.len() {
        return Err(invalid(format!(
            "times and values differ in length ({} vs {})",
            times.len(),
            values.len()
        )));
    }
    if times.is_empty() {
        return Err(invalid("the table is empty".to_string()));
    }
    if let Some(pair) = times.windows(2).find(|w| !(w[1] > w[0])) {
        return Err(invalid(format!(
            "times must strictly increase ({} then {})",
            pair[0], pair[1]
        )));
    }
    let mut series: Vec<(f64, f64)> = times.into_iter().zip(values).collect();
    // Hold the first value before the table starts, so the input is defined
    // at initialization.
    if series[0].0 > window.t_start {
        series.insert(0, (window.t_start, series[0].1));
    }
    Ok(series)
}

/// Sample `f(t)` at `t_start + k*dt` for every grid point before `t_end`.
fn sample_callable(
    name: &str,
    f: &Bound<'_, PyAny>,
    window: &InputWindow,
) -> ApiResult<Vec<(f64, f64)>> {
    let dt = window.sample_dt;
    if !(dt.is_finite() && dt > 0.0) {
        return Err(ApiError::Py(PyValueError::new_err(format!(
            "input {name:?}: a callable input needs a positive output dt, got {dt}"
        ))));
    }
    let mut series = Vec::new();
    for k in 0u64.. {
        let t = window.t_start + k as f64 * dt;
        if k > 0 && t >= window.t_end {
            break;
        }
        let value = f.call1((t,))?.extract::<f64>().map_err(|_| {
            ApiError::Py(PyTypeError::new_err(format!(
                "input {name:?}: the callable must return a float (at t={t})"
            )))
        })?;
        series.push((t, value));
    }
    Ok(series)
}
