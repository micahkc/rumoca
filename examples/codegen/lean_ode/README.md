# `lean-ode` (custom target, readiness 0)

Lean 4 export of the explicit ODE `ẋ = rhs t x u p` from the checked **Solve IR**
(`solve_blocks.continuous.derivative_rhs.scalar_plan`, the same source as
`c-ode`/`rust-ode`/`casadi-ode`/`jax-ode`).

Output is a Lake package: `lakefile.toml`, `Rumoca/Scalar.lean` (shared prelude), `<Model>.lean`.

- `rhs` is generic over `Rumoca.Scalar α`. A `Float` instance ships; a Mathlib `ℝ`
  instance (not written yet; needs Mathlib) makes the same definition provable over reals.
- Also emits `stateNames`/`inputNames`/`paramNames`, `defaultX`/`defaultP`, and a generic `rk4Step`.

```sh
rumoca compile Model.mo --model Model --target examples/codegen/lean_ode --output out
cd out && lake build
```

Unsupported (fails closed at the capability gate): algebraic variables (residual
projection), events, initialization, clocks, `LoadIndexedP`, `LinearSolveComponent`.
`dynamic_derivative_subscripts = true` because the template only reads the fully
scalarized plan (checked numerically on a `for`-loop model).

Examples (`examples/`): `PendOde.mo` with `PendOdeProof.lean` / `PendOdeCheck.lean`, and
`Mix.mo` with `MixCheck.lean` (executable `Float` path).
