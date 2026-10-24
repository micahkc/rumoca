# Energy Balance Channel: Results (SPEC_0056)

A model declares `annotation(__rumoca(Energy(stored = H, supply = P_in,
dissipation = P_d)))`; before flattening this expands into one quadrature state
`energy_ledger` (`der = supply − dissipation`, initialised to `H`) and
`energy_residual = H − energy_ledger`, i.e. `H(t) − H(0) − ∫(supply − dissipation) dt`.
Both appear in every simulation output (CSV, HTML report), and `rumoca sim`
prints the worst residual relative to the peak stored energy.
`--emit-standard-modelica` writes the expansion as ordinary Modelica.

Regenerate with `python3 examples/benchmarks/energy/run_energy_balance.py`
(`rtol = 1e-8`, `atol = 1e-10`; midpoint at the listed step, sampled on its grid).

## Residual, max |r| / peak stored energy

| model | horizon [s] | DP5 | BDF | implicit midpoint (step) |
|---|---|---|---|---|
| Pendulum | 21.4 | 1.8e-07 | 1.4e-06 | 1.9e-05 (0.01) |
| DampedPendulum (`dissipation = b ω²`) | 21.4 | 1.5e-07 | 9.0e-07 | 1.9e-05 (0.01) |
| StopPendulum (elastic stop, a bounce every ~1.4 s) | 21.4 | 1.5e-07 | 2.4e-07 | 1.9e-05 (0.01) |
| LCLadder, 10 sections | 420 | 2.8e-07 | 2.1e-05 | 3.4e-15 (0.05) |
| DampedLCLadder (`dissipation = R Σ i²`) | 420 | 2.0e-07 | 1.5e-05 | 2.3e-15 (0.05) |
| Kepler, e = 0.6 | 62.8 | 7.9e-08 | 7.2e-06 | 2.1e-04 (0.005) |
| LCLadderKCL (node-by-node) | 120 | 1.3e-07 | 4.3e-06 | 5.1e-15 (0.05) |
| RotationalChain (MSL Rotational) | 221 | 2.7e-07 | 1.0e-05 | 3.6e-15 (0.05) |
| MSL CauerLowPassAnalog (step source, 2 resistors) | 60 | 1.1e-08 | 2.5e-07 | 7.3e-15 (0.01) |
| MSL SeriesResonance (2 driven RLC circuits) | 1 | 1.0e-07 | 2.4e-06 | 8.0e-09 (1e-4) |
| MSL ChuaCircuit (chaotic, nonlinear resistor) | 5000 | 2.6e-08 | 9.1e-07 | 1.5e-14 (0.05) |
| **LCLadderKCL with one KCL sign flipped** | 120 | **4.9e+40** | **4.9e+40** | **4.8e+40** |

## What it shows

- **Correct models stay near zero; the residual is the solver's energy error.**
  DP5 sits at 1e-8–3e-7, BDF at 2e-7–2e-5 (its numerical dissipation, the same
  effect task 1 measured), so the channel is an energy-accuracy meter as well
  as a model oracle.
- **Implicit midpoint makes the discrete balance exact whenever H is
  quadratic** (3e-15–2e-14), including with linear dissipation (damped
  ladder), sources (Cauer filter), and a nonlinear dissipative element in a
  chaotic circuit (Chua): the balance, not the trajectory, is what midpoint
  preserves. With non-quadratic H (pendulum, Kepler) it is an ordinary
  O(h²) error. SeriesResonance's 8e-9 is the midpoint quadrature of its
  time-varying sources.
- **The injected bug is unmistakable and early.** Flipping one KCL sign
  (`iC2 = i2 + i3`) makes the residual exceed 1e-6 at t = 0.17 s and 1e-2 at
  t = 0.77 s, while the voltages first exceed 10× their start at t = 9.5 s.
  Under every solver. (Any single sign error in a lossless network breaks its
  skew structure, so it also eventually destabilises; the channel catches it
  ~12× sooner and names the cause as an energy imbalance.)

## Surprises

1. **No MSL `Electrical.Analog.Examples` model is lossless**; all have resistors
   and sources. The wrappers state supply (`−v·i` of each source) and
   dissipation (`Σ v·i` of resistive elements), which tests more than a
   lossless one would.
2. **MSL needs the distribution directory as the source root**
   (`.../ModelicaStandardLibrary-4.1.0`), not `Modelica 4.1.0`: with the latter,
   `Modelica.Constants` cannot resolve `ModelicaServices` (ER002). The rotational
   chain happened to work because it never touches `Modelica.Constants`.
3. **Normalising by H(0) is useless for driven circuits**, which start empty
   (the first CLI version printed 3e300); the report normalises by the peak
   stored energy.
4. The annotation must be expanded *before* the class annotation (an annotation
   ends a Modelica composition), so the generated elements open with `public`.
5. A test asserting `< 1e-6` failed at 2.1e-6 on the lossless ladder under BDF
   `rtol = 1e-8` — BDF's own dissipation, not a defect; the gate is `< 1e-5`,
   three decades below the sign error.

## Changes

- `rumoca-phase-autodiff/src/energy.rs`: recognition, refusals EN-R1..R4,
  text expansion; chained after `jacobian()` in `expand_source`, so the session,
  stored document, and `--emit-standard-modelica` all see it.
- `rumoca` CLI: the residual summary line after `sim`.
- Tests: `rumoca-phase-autodiff/src/tests/energy.rs` (text, nesting, every
  refusal) and `rumoca/tests/suite_core/energy_balance_channel.rs` (near zero
  on a lossless ladder and a damped driven oscillator, > 1e-2 on the sign
  error, `--emit-standard-modelica` carries it).
