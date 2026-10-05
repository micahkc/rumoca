# `lean-dae` (prototype, external target)

Lean 4 + Mathlib **specification** of a Modelica model, from the checked **DAE IR**.
Intended for proofs (invariants, energy/Lyapunov arguments, linking to Mathlib ODE theory),
not for execution.

Emitted per model (namespace = model name), over `ℝ`:

| Definition | Meaning |
|---|---|
| `structure Params / Inputs / States / Algebraics` | variables by role, Modelica names kept (`«a.b»` when needed); descriptions/units become doc comments |
| `Params.Bound p : Prop` | parameter/constant bindings (`p.g = 9.81 ∧ …`) |
| `Initial p x₀ : Prop` | `fixed = true` start values of states |
| `Equations t p u x dx y : Prop` | every continuous equation, residual `0 = a - b` printed as `a = b` |
| `IsSolution p u x y : Prop` | `∃ dx, ∀ t, (each state component HasDerivAt its dx) ∧ Equations t …` |

Arrays: `Fin n → ℝ`, `Matrix (Fin m) (Fin n) ℝ`; Modelica `v[k]` → `v (k-1)`; `for i in 1:n` → `∀ i : Fin n`.
Scalar·vector `•`, dot `⬝ᵥ`, mat·vec `*ᵥ`, `x^2` with a literal exponent is the monoid power `x ^ 2`
(non-literal exponents use `Real.rpow`). `atan2` = `Complex.arg`, see `Rumoca/Prelude.lean`.

```sh
rumoca compile Model.mo --model Model --target path/to/lean-dae --output out
cd out && lake exe cache get && lake build
# or: copy out/Rumoca/ and out/Model.lean into an existing Mathlib project
```

Fails closed (render-time `unsupported-feature:lean-dae-*`) on: functions, events/when,
discrete/Integer/Boolean variables, initial equations, slices, dynamic multi-dim subscripts,
array-valued builtins other than transpose/cross/skew/sum/zeros/identity.

Not modelled: `noEvent`/`smooth`/`homotopy` are erased (they do not change the mathematical
equation); `min`/`max`/`if` are exact (non-smooth) real functions.
