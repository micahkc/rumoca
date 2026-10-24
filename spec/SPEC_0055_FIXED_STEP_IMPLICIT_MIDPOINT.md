# SPEC_0055: Fixed-Step Implicit Midpoint Integrator

## Status
PROPOSED

## Summary
Opt-in fixed-step implicit midpoint, with classical RK4 as its explicit
baseline, are FMI 3 ME numerical plugins selected by name; they restart their
step sequence at every event and never replace a default.

## Motivation
- Variable-step DP5 and BDF drift in energy on conservative models at long
  horizons; the energy benchmark (`examples/benchmarks/energy/`) measures how
  much.
- Implicit midpoint is symplectic and conserves every quadratic invariant to
  Newton tolerance. Whether that buys wall clock on Modelica-class models is
  unmeasured; this plugin exists to measure it.
- No fixed-step integrator reaches `rumoca sim` today. `fixed_step::fixed_step_rk4`
  (`rumoca-solver/src/fmi_me/fixed_step.rs`) is a test-only importer drive, the
  browser GPU path's RK4 lives in JavaScript, and `rust-fixed-ode` integrates
  nothing.

## Specification

### 1. Method

One step from `(t, y)` with fixed `h` solves for the stage `k`:

```text
k = f(t + h/2, y + (h/2) k),        y_next = y + h k
```

| Rule | Owner/Where | Brief Justification |
|---|---|---|
| MID-M1: the plugins implement only `MeIntegratorBackend`; the methods live in a core generic over an `Rhs` trait so they are tested on manufactured problems | `rumoca-solver-fixed` (`stepper.rs`, `me_integrator.rs`) | SPEC_0038: a solver supplies numerical advance/reset only |
| MID-M2: Newton on the stage residual `k - f(t + h/2, y + (h/2) k)`, started from the previous step's `k` | plugin | Previous stage is an O(h) predictor |
| MID-M3: the Newton matrix `I - (h/2) J` is assembled column by column from `MeDerivativeHandle::directional_derivative_into` and factored densely (`nalgebra` LU) | `newton.rs` | Reuse the existing Jacobian product; no finite differences. Coloring by `state_jacobian_columns` is future work |
| MID-M4: the factored Newton matrix is reused across steps, including steps within 1e-6 relative of its own `h` (grid-time roundoff grows with `t`), and refreshed only when contraction exceeds 0.5, Newton exhausts ten iterations, or a reset occurs | `newton.rs`, `stepper.rs` | A linear model forms one matrix per run; each formation is counted as a Newton setup |
| MID-M5: Newton stops when the RMS of `h·Δk` weighted by `atol + rtol·|y|` is at most 0.01; `rtol`/`atol` therefore set the Newton tolerance, not a step size | plugin | The Newton tolerance is the conservation floor the gates check |
| MID-M6: Newton failure after refresh is `MeNumericalFailure::AdvanceExhausted`; the plugin never halves `h` | plugin | Fixed step is the contract; a silent change hides failure |
| MID-M7: steps land on the grid `origin + n·h`; a boundary (`latest_accepted_time`) before the next grid point shortens that step and restarts the grid at the boundary | `stepper.rs::advance` | The host owns stop, event, and yield boundaries; a fixed grid does not drift |
| MID-M8: continuous extension is cubic Hermite through `(t, y, f(t, y))` and `(t + h, y_next, f(t + h, y_next))`, declared order 3 | `hermite.rs` | Root location and output sampling need more than linear interpolation |
| MID-M9: classical RK4 shares the grid, events, and continuous extension; its `f(t + h, y_next)` is the next step's first stage | `stepper.rs::rk4_step` | An explicit fixed-step control at equal step count |

**Why Hermite costs one derivative:** `f(t, y)` at the left end is the previous
step's right end, so each midpoint step adds one evaluation at `y_next`
(RK4 gets it free). Samples between grid points are interpolated, so an
energy read off-grid carries O(h⁴) interpolation error; output at a multiple
of `h` reads the method's own values.

### 2. Events

| Rule | Owner/Where | Brief Justification |
|---|---|---|
| MID-E1: state events are located by the host on the accepted step's continuous extension, as for every plugin | common host | SPEC_0044 owns root location |
| MID-E2: after `truncate_reset` or `initialize` the step sequence restarts at the new point with the full `h` | plugin | The task: restart after an event; no symplecticity across events |
| MID-E3: the Newton matrix is refreshed after every reset | plugin | Event iteration may change the dynamics |

### 3. Selection

| Rule | Owner/Where | Brief Justification |
|---|---|---|
| MID-S1: the canonical names are `implicit-midpoint` and `fixed-rk4`, matched exactly and before the rk-like substring test; plain `midpoint` and `rk4` stay rk-like | `rumoca-core::SOLVER_NAMES`, `SimSolverMode::FixedStep(FixedStepMethod)` | No existing selection changes meaning |
| MID-S2: the step is `SimOptions::fixed_step`, from `--fixed-step <h>` on `sim` and `sim bench`, else `annotation(__rumoca(Solver(FixedStep = h)))`, else a typed refusal naming both; it reaches the plugin as its setup step hint | `rumoca` CLI, `rumoca-sim/src/me_backend.rs::plugin_for_host` | Reuse the existing vendor annotation; no default step |
| MID-S3: `auto` never selects it; a prepared simulation runs BDF unless the request names a fixed-step method | `rumoca-sim/src/diffsol.rs::integrator_for` | Opt-in only |
| MID-S4: batch runs, FMI-component runs, and live sessions all reach it through the prepared host; native and WASM CPU builds link it through `rumoca-sim`'s `solver-fixed` feature, part of `native-solvers` and `wasm-solvers` | `rumoca-sim/Cargo.toml` | One pure-Rust plugin, no platform code |
| MID-S6: trajectory sensitivities refuse it, as they refuse BDF | `rumoca/src/cli/point_inspection.rs` | Sensitivities advance on the Dormand-Prince plugin only |
| MID-S5: the GPU WGSL driver and `rust-fixed-ode` are unchanged | — | Neither hosts an ME plugin; out of scope |

### 4. Gates

| Gate | Where |
|---|---|
| Harmonic oscillator and 10-section LC ladder conserve `H` to relative 1e-10 over 10⁶ steps; RK4 at the same step drifts | `rumoca-solver-fixed/src/stepper/tests.rs` |
| Pendulum global error converges at order 2 ± 0.1 (midpoint) and 4 ± 0.15 (RK4) over four halvings | same |
| A boundary shortens one step and restarts the grid; Newton failure is a typed error, not a smaller step | same |
| Through `rumoca sim`: oscillator conserved to 1e-10 over 10⁵ steps, the annotation selects method and step, a hard-stop event is located, a missing step is refused | `rumoca/tests/suite_core/fixed_step_solvers.rs` |
| Fixed-step names resolve exactly; `midpoint`, `rk4`, `rk-like`, `bdf`, `auto` resolve as before | `rumoca-solver/src/solver.rs`, `rumoca-core` solver-name tests |

## Rationale

**Why a new crate.** The two existing plugins each own a crate
(`rumoca-solver-{diffsol,rk45}`) that may depend only on `rumoca-solver`
(SPEC_0041 "Concrete solver backends"); `rumoca-solver-fixed` keeps that
boundary and adds only `nalgebra`, which `rumoca-solver` already uses.

**Why not Gauss–Legendre or Störmer–Verlet now.** Midpoint is the one-stage
member of the Gauss family and needs no separable structure; higher-order
Gauss and Verlet wait on the benchmark result and on SPEC proposals for a
Hamiltonian surface.

## References
- Hairer, Lubich, Wanner, *Geometric Numerical Integration*, 2nd ed., §IV.2 (quadratic invariants), §VI.3
- SPEC_0038 (FMI ME solver boundary), SPEC_0044 (host contracts), SPEC_0041 (solver crate row)
- `examples/benchmarks/energy/RESULTS.md` (baseline that motivates this)
