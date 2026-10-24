# Energy Benchmark

Measures how Rumoca's integrators treat stored energy on small conservative and
lightly damped models, at short (10 periods) and long (10⁴ periods) horizons.

| Model | File | States | Period used for the horizon | Reference |
|---|---|---|---|---|
| `pendulum` | `EnergyBench.Pendulum` | θ, ω (θ₀ = 1 rad) | 2.139 s (exact) | Jacobi elliptic functions |
| `lc_ladder` | `EnergyBench.LCLadder` | 10 currents, 10 voltages | 42.04 s (slowest mode) | modal solution |
| `rot_chain` | `RotationalChain` (MSL Rotational) | 5 angles, 5 speeds | 22.07 s (slowest mode) | modal solution |
| `kepler` | `EnergyBench.Kepler` | x, y, vx, vy (e = 0.6) | 2π | Kepler's equation |
| `damped_pendulum` | `EnergyBench.DampedPendulum` | θ, ω, b = 0.01 | as pendulum | DOP853, tol 1e-13 |
| `damped_lc_ladder` | `EnergyBench.DampedLCLadder` | R = 0.002 per inductor | as ladder | modal solution |
| `stop_pendulum` | `EnergyBench.StopPendulum` | elastic stop at θ = −0.5 | as pendulum | DOP853 per segment, tol 1e-13 |

References are computed in `references.py`, independently of Rumoca.

## Run

```bash
cargo build --release -p rumoca
python3 examples/benchmarks/energy/run_energy_bench.py            # everything
python3 examples/benchmarks/energy/run_energy_bench.py --plots-only
```

Needs `numpy`, `scipy`, `matplotlib`, and the MSL 4.1.0 under
`target/msl/ModelicaStandardLibrary-4.1.0` (as `cargo xtask` downloads it) or
`--msl DIR` / `RUMOCA_MSL`. Results land in `target/energy-bench/`:

| Output | Contents |
|---|---|
| `summary.csv` | one row per model, horizon, solver, tolerance: hot wall clock, steps, roots, RHS evaluations, Jacobian-vector products, Newton matrix setups, max relative state error, max relative energy drift, max energy error against the reference |
| `energy/*.csv` | `t, (H − H₀)/H₀, (H_ref − H₀)/H₀` per run |
| `plots/error_vs_wall_<model>.png` | state error and energy drift against wall clock |
| `plots/energy_drift_<model>.png` | energy drift against time, long horizon, tol 1e-6 and 1e-9 |

Solvers: `dp5` (`rk-like`) and `bdf` sweep `rtol = atol` over 1e-3…1e-10;
`midpoint` (`implicit-midpoint`) and `rk4` (`fixed-rk4`) sweep 16…4096 steps
per period with the Newton tolerance at 1e-10, sampled every whole number of
steps so energy is read at step points, not from the interpolant.

`run_energy_balance.py` runs the `EnergyBench.Balanced.*` models, the annotated
rotational chain, and `models/MslEnergyBalance.mo` (MSL examples) with the
energy balance channel and writes `balance.csv`. Results notes:
`RESULTS_TASK1.md` (baseline), `RESULTS_TASK2.md` (fixed-step midpoint),
`RESULTS_TASK3.md` (energy balance channel).

Each point is one `rumoca sim bench --batch` call: compile and prepare once,
then time hot runs of the prepared component (best of five when a run takes
under 0.5 s), so wall clock is integration plus the common FMI host, not
compilation. `rtol = atol = tol`. A run over `--max-wall` seconds (default 60)
is recorded as a timeout and tighter tolerances for that series are skipped.

Errors are relative: state error is `max |x − x_ref| / max |x_ref|` over the
output grid (2000 points; grid points within 1e-6 of an event are dropped),
energy drift is `max |H − H₀| / H₀`.
