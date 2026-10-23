# Energy Benchmark: Baseline Results (DP5, BDF)

Run 2026-10-23 on `origin/main` `a551bd07b` plus this branch's bench
instrumentation; release build, Linux x86-64, 22 cores, one run at a time.
Regenerate with `python3 examples/benchmarks/energy/run_energy_bench.py`
(about 75 minutes) and `summarize.py` for the tables. 224 runs: 219 ok,
5 failed (below), 0 timeouts at a 120 s budget.

`tol` is `rtol = atol`. Errors are relative (see README). "Drift" is
`max |H(t) − H(0)| / H(0)` over the run.

## Long horizon (10⁴ periods), conservative models

Energy drift / wall clock:

| tol | pendulum dp5 | pendulum bdf | ladder dp5 | ladder bdf | chain dp5 | chain bdf | Kepler dp5 | Kepler bdf |
|---|---|---|---|---|---|---|---|---|
| 1e-4 | 1.0 / 0.27 s | 18 (blow-up) / 1.5 s | 0.89 / 4.5 s | 0.98 / 5.6 s | 0.86 / 2.1 s | 0.97 / 3.3 s | failed | 1.4 / 0.09 s |
| 1e-6 | 4.2e-2 / 0.74 s | 6.5e-2 / 1.6 s | 0.37 / 12 s | 0.94 / 14 s | 0.23 / 5.4 s | 0.63 / 9.1 s | 2.8e-2 / 1.2 s | failed |
| 1e-8 | 4.3e-4 / 1.5 s | 9.7e-4 / 3.8 s | 5.0e-3 / 32 s | 0.11 / 44 s | 2.7e-3 / 14 s | 2.7e-2 / 23 s | 1.7e-4 / 2.5 s | 2.7e-2 / 6.5 s |
| 1e-10 | 4.2e-6 / 4.1 s | 7.6e-5 / 6.9 s | 5.0e-5 / 77 s | 1.3e-3 / 110 s | 2.8e-5 / 35 s | 2.8e-4 / 56 s | 2.3e-6 / 6.2 s | 5.4e-4 / 13 s |

Cheapest run reaching a state error target over 10⁴ periods:

| model | 1e-2 | 1e-4 | 1e-6 |
|---|---|---|---|
| LC ladder | dp5 31 s (1e-8); bdf 67 s (1e-9) | dp5 77 s (1e-10); bdf not reached | neither |
| rotational chain | dp5 14 s (1e-8); bdf 36 s (1e-9) | dp5 35 s (1e-10); bdf not reached | neither |
| pendulum, Kepler | neither (phase error ≥ 0.03 at 1e-10) | neither | neither |

## What the baseline shows

- **Drift is secular and proportional to tolerance.** DP5 drift falls by
  10× per decade of tolerance and grows linearly in time (plots
  `energy_drift_*`). BDF drift is 2–25× worse than DP5 at equal tolerance
  (up to 235× on Kepler) and on the linear models it is numerical
  dissipation (energy only decreases): it removes 94–98% of the ladder's and
  52–97% of the chain's energy at 1e-3…1e-6.
- **Holding energy to 1e-3 over 10⁴ periods costs** DP5 at 1e-8–1e-9:
  1.5 s (pendulum), 23 s (chain), 50 s (ladder). BDF needs 1e-10 or never
  gets there inside 120 s.
- **The cost is per step, not per right-hand side.** On these models a step
  costs 2.6–5.4 µs (DP5, 6–8 RHS per step) and 2.2–4.1 µs (BDF, 1–1.9 RHS and
  ≤ 0.48 Newton setups per step). The common FMI host's per-step work
  (endpoint sampler validation, indicator scan, output cursor) dominates, so
  a fixed-step method wins only by taking fewer steps, not by cheaper ones.
- **Short horizons favor DP5 everywhere.** At 10 periods DP5 is 2.1–4.0× faster
  than BDF at equal state error (1e-4 and 1e-6) on every model (`error_vs_wall_*`); BDF never
  wins on these nonstiff problems.
- **Damped models behave like ordinary accuracy problems.** Against the
  reference energy, DP5 reaches 1e-6 state error on the damped ladder over 10⁴
  periods in 3.7 s; the drift metric is meaningless there (energy decays).
- **The event model adds nothing special.** The elastic stop pendulum drifts
  like the plain pendulum (DP5 4.0e-6 at 1e-10; BDF stalls at 2e-4). Event
  location itself is accurate; phase error accumulates through bounces.

## Failures and surprises

1. **Kepler over 10⁴ orbits fails at loose tolerances** (DP5 1e-3…1e-5, BDF
   1e-5, 1e-6): the host rejects a step because the plugin's continuous
   extension disagrees with the accepted endpoint, e.g. `accepted-interval
   right endpoint sampler state 3 is 63.21, but the checked point carries
   63.30`. The short horizon passes. Not investigated further; it is a
   real Rumoca failure on a valid model, reproducible with
   `rumoca sim bench … EnergyBench.Kepler --solver rk-like --batch --rtol 1e-3 --t-end 62831.85`.
2. **BDF blows up at loose tolerance** on the pendulum (1e-3, 1e-4: energy ×18–70,
   state error 10⁵ — it starts rotating over the top), the stop pendulum (1e-4)
   and Kepler (1e-3, 1e-4). It reports success.
3. **`L * der(x[k]) = …` inside a `for` equation is ~33× slower per RHS than
   `der(x[k]) = … / L`** (0.45 s vs 0.013 s for identical work, 14,473 RHS).
   The slice form is ~10× slower; the scalar form is fine. The ladder model is
   written in the solved form so this does not skew the comparison. Separate
   performance bug.
4. **No fixed-step simulation exists**, so the brief's fixed-step sweep is
   empty for DP5/BDF. `rust-fixed-ode` is a fixed-*size* RHS evaluator that
   integrates nothing; the only fixed-step integrators are the test-only
   `fmi_me::fixed_step::fixed_step_rk4` importer drive and the browser GPU RK4.
5. BDF's Jacobian work is small: 3–15 Jacobian-vector products and 11–100
   Newton matrix setups per 10-period run; it reuses one Jacobian across
   many setups.

## What changed in the tree to measure this

- `MeDerivativeHandle` counts RHS evaluations and Jacobian-vector products;
  diffsol reports Newton matrix setups (`fmi_me::evaluation_counts`).
- `PreparedSimulation::run_with(PreparedIntegrator)` runs DP5 or BDF on one
  prepared component through the same batch host.
- `rumoca sim bench` gains `--batch`, `--trajectory <csv>`,
  `--max-wall-seconds`, and `last_run_counts` in its JSON report. Without the
  new flags it behaves as before.
