# Fixed-Step Implicit Midpoint: Results (SPEC_0055)

`--solver implicit-midpoint --fixed-step h` (and `fixed-rk4`, its explicit
control at equal step count) run through the same FMI ME host as DP5 and BDF.
The benchmark of `RESULTS_TASK1.md` was rerun with both fixed-step methods at
16…4096 steps per period (Newton tolerance `rtol = atol = 1e-10`), output on
the step grid. 476 runs; midpoint failures: Kepler at 16 and 32 steps/orbit
(Newton cannot solve the periapsis stage; refused, as specified, not
shrunk); RK4 diverges on the ladder at 16 steps/period (ωh ≈ 5 is outside its
stability region); 4096-step long runs hit the 120 s cap.

Regenerate: `python3 examples/benchmarks/energy/run_energy_bench.py`, tables
from `target/energy-bench/summary.csv` (`summarize.py`).

## The question: at what accuracy does midpoint beat DP5/BDF on wall clock (10⁴ periods)?

**On energy, by one to three orders of magnitude, on quadratic-energy models;
on state accuracy, never.**

Cheapest run reaching an **energy drift** `max |H − H₀| / H₀`:

| model | target | DP5 | BDF | midpoint | RK4 |
|---|---|---|---|---|---|
| LC ladder | 1e-2 | 31.5 s | 106 s | **0.63 s** (16/period) | 35.3 s |
| LC ladder | 1e-4 … 1e-9 | 77.4 s (1e-4 only) | — | **0.63 s** | — |
| rotational chain | 1e-2 | 14 s | 35.8 s | **0.50 s** | 16.2 s |
| rotational chain | 1e-4 … 1e-9 | 35 s (1e-4 only) | — | **0.50 s** | 64 s (1e-4 only) |
| pendulum | 1e-2 | 1.15 s | 1.14 s | **0.48 s** | 1.3 s |
| pendulum | 1e-4 | **2.57 s** | 6.85 s | 2.77 s | 5.49 s |
| pendulum | 1e-6 | — | — | **10.7 s** | 14.7 s |
| pendulum | 1e-9 | — | — | **20.7 s** | 39.8 s |
| Kepler | 1e-4 | **3.92 s** | — | 52.5 s | 23.5 s |
| stop pendulum | 1e-4 | **3.66 s** | — | 13.9 s | 6.98 s |

Cheapest run reaching a **state error** `max |x − x_ref| / max |x_ref|`:

| model | target | DP5 | BDF | midpoint | RK4 |
|---|---|---|---|---|---|
| LC ladder | 1e-2 | **31.5 s** | 67 s | — | 71.2 s |
| LC ladder | 1e-4 | **77.4 s** | — | — | — |
| rotational chain | 1e-2 | **14 s** | 35.8 s | — | 32 s |
| pendulum | 1e-1 | **4.14 s** | — | 74.5 s | 5.49 s |
| pendulum | 1e-2 | — | — | — | **14.7 s** |
| stop pendulum | 1e-2 | **5.47 s** | — | 98.9 s | 13.6 s |
| Kepler | 1e-1 | — | — | — | **47.2 s** |

At 10 periods the picture is the same: midpoint wins energy on the linear
models (drift 1e-14 at 16 steps/period, 0.7 ms) and loses state error to
every other method (it needs 2048 steps/period for 1e-1 on the ladder).

## Why

- **Midpoint conserves quadratic invariants exactly at any step**, so on the
  ladder and the chain energy drift is 1e-14…1e-13 from 16 steps/period up.
  DP5 drifts linearly in time at ∝ tol; BDF dissipates (task 1).
- **It is only second order, and phase error is what state error measures.**
  The ladder's fastest mode at 1024 steps/slowest-period still accumulates
  ~(ωh)³/12 radians per step, O(1) after 10⁷ steps, so state error stays at
  ~1 while energy is exact. DP5 (order 5) and even fixed RK4 (order 4) win
  on trajectories.
- **Steps cost the same for everyone.** Midpoint is 1.6–4.0 µs/step (2.1–3.6
  RHS evaluations per step, up to 7.9 where events or Kepler's periapsis force
  matrix refreshes; one Newton matrix per run on linear models), DP5 2.6–5.4,
  BDF 2.2–4.1, RK4 1.8–3.5. The common FMI host dominates per-step cost, so
  only step count matters.
- **Nonlinear H**: pendulum energy error stays bounded (oscillating, 2e-4 at
  64 steps/period, no secular growth) until the Newton tolerance takes over:
  at 512 steps/period it creeps linearly to 3e-7 over 5·10⁶ steps — an inexact
  stage solve is not exactly symplectic. Kepler's periapsis needs small fixed
  steps everywhere, so adaptive DP5 wins energy too.

## Damped and event models

- **Damped**: no advantage. Against the reference energy, DP5 reaches 1e-6 on
  the damped ladder in 3.7 s; midpoint needs > 120 s. (The *discrete balance*
  is still exact under midpoint — see task 3 — but that is a different
  quantity from accuracy.)
- **Events** (elastic stop): the step sequence restarts at each of ~1.5·10⁴
  bounces and the Newton matrix is reformed there; energy error is no longer
  bounded across events (8e-1 at 16 steps/period, 3e-2 at 64), and DP5 is
  2–4× cheaper at every energy target it reaches.

## Surprises

1. **The Newton matrix was being reformed every other step** in the first
   sweep: grid-time roundoff at t ≈ 4·10⁵ makes steps differ from h by ~2e-9
   relative, and the reuse test was bitwise, then 1e-9. Reuse within 1e-6
   fixed it (a simplified-Newton matrix need not be exact); the reported
   midpoint numbers are from the rerun.
2. **Energy read between grid points is not conserved**: off-grid output is the
   cubic Hermite continuous extension, with O(h⁴) error (7.8e-6 on the ladder
   at h = 0.1 vs 9.5e-15 on-grid). The harness samples on the grid; a user
   plotting energy at an arbitrary `--dt` will see the interpolant.
3. **Fixed-step RK4 beats DP5 on the nonlinear pendulum's state error at long
   horizon** (1e-2 in 14.7 s; DP5 never gets there inside the tolerance range)
   — DP5's error per step is controlled, but its phase error still accumulates.
4. **"Fixed step exists elsewhere" was not true**: no `rumoca sim` path had a
   fixed-step integrator; `rust-fixed-ode` integrates nothing. Midpoint is
   reachable from batch runs, FMI-component runs, live sessions, and native and
   WASM CPU builds (`solver-fixed` is in `native-solvers` and `wasm-solvers`).

## Recommendation for tasks 4–6

- **Task 4 (`lagrangian()` / `hamiltonian()`): not as a speed play.** The
  benchmark says the payoff of structure is a conserved invariant, not a
  faster accurate trajectory, and second order is the bottleneck. If structure
  is pursued, the higher-value next step is a 2-stage Gauss–Legendre method
  (order 4, still symplectic, same Newton machinery, about a day in
  `rumoca-solver-fixed`), and only then a surface that tells the compiler H —
  which task 3's annotation already does for verification. The extension is
  worth it for modelling convenience and automatic energy channels, not for
  simulation cost.
- **Task 5 (invariant state selection): yes, cheap and independent.** Kepler is
  where every method struggled here (and where the host rejected DP5/BDF steps
  at loose tolerance, task 1); equinoctial states are the classic fix.
- **Task 6 (SO(3) group-valued states): defer.** Its stated motivation is
  stale — `CircleChart` already completes a full turn on the physical branch
  through runtime chart switching (SPEC_0053 §2a), and `GyroscopicEffects` is
  at high parity in the MultiBody ledger. A Lie-group integrator would carry
  the same order-2 limit as midpoint unless it is higher order.
- **Bigger lever than any of these:** the per-step host cost (2–5 µs on
  models whose RHS costs ~0.1 µs) bounds every solver; profiling the common
  ME host step (sampler validation, indicator scan, output cursor) would speed
  all four methods.
