# `lean-dae` (custom target, readiness 0)

Lean 4 + Mathlib **specification** of a Modelica model, from the checked **DAE IR**.
Intended for proofs (invariants, energy/Lyapunov arguments, reachability certificates),
not for execution.

Emitted per model (namespace = model name), over `ℝ`:

| Definition | Meaning |
|---|---|
| `structure Params / Inputs / States / Algebraics` | variables by role, Modelica names kept (`«a.b»` when needed); descriptions/units become doc comments |
| `paramNames / inputNames / stateNames / algebraicNames : List String` | Modelica names in declaration order |
| `Params.Bound p : Prop` | parameter/constant bindings (`p.g = 9.81 ∧ …`) |
| `Initial p x₀ : Prop` | `fixed = true` start values of states |
| `Equations t p u x dx y : Prop` | every continuous equation, residual `0 = a - b` printed as `a = b` |
| `IsSolution p u x y : Prop` | `∃ dx, ∀ t, (each state component HasDerivAt its dx) ∧ Equations t …` |
| `IsSolutionOn p u x y T : Prop` | `∃ dx`, each state component `ContinuousOn (Icc 0 T)`, and `∀ t ∈ Ico 0 T`, each component `HasDerivWithinAt … (Ici t) t` and `Equations t …` (right derivatives admit step inputs; matches dynacert's `System.IsSolution`) |
| `theorem IsSolution.isSolutionOn` | `IsSolution p u x y → IsSolutionOn p u x y T` (generated term proof) |

Arrays: `Fin n → ℝ`, `Matrix (Fin m) (Fin n) ℝ`; Modelica `v[k]` → `v (k-1)`; `for i in 1:n` → `∀ i : Fin n`.
Scalar·vector `•`, dot `⬝ᵥ`, mat·vec `*ᵥ`, `x^2` with a literal exponent is the monoid power `x ^ 2`
(non-literal exponents use `Real.rpow`). `atan2` = `Complex.arg`, see `Rumoca/Prelude.lean`.
Real literals are printed as decimals (`0.2`), which Lean reads exactly via `OfScientific`.

The generated `lakefile.toml` / `lean-toolchain` pin Lean `v4.29.1` and Mathlib
`5e932f97dd25535344f80f9dd8da3aab83df0fe6` (the dynacert / gnc_lean toolchain).

```sh
rumoca compile Model.mo --model Model --target examples/codegen/lean_dae --output out
cd out && lake exe cache get && lake build
# or: copy out/Rumoca/ and out/Model.lean into an existing Mathlib project
```

Without Lake, against an existing Mathlib build (run inside `out/`):

```sh
D=path/to/project/.lake/packages
LP=$(for p in $D/*; do printf "%s:" $p/.lake/build/lib/lean; done)
mkdir -p olean/Rumoca
LEAN_PATH=$LP lean Rumoca/Prelude.lean -o olean/Rumoca/Prelude.olean
LEAN_PATH=$LP:olean lean Model.lean -o olean/Model.olean
```

Fails closed (render-time `unsupported-feature:lean-dae-*`) on: functions, events/when,
discrete/Integer/Boolean variables, initial equations, slices, dynamic multi-dim subscripts,
array-valued builtins other than transpose/cross/skew/sum/zeros/identity, matrix
concatenation `[a, b; c, d]` (write `{{a, b}, {c, d}}`).

Not modelled: `noEvent`/`smooth`/`homotopy` are erased (they do not change the mathematical
equation); `min`/`max`/`if` are exact (non-smooth) real functions.

Vendor annotations (`__Name(...)`, see `docs/user-guide/src/codegen/custom-targets.md`) are
available to the template but not emitted; the companion `sympy_dae` target exposes them.

## Examples

`examples/` holds models and proofs checked with the toolchain above:

- `MSDError.mo` — mass-spring-damper tracking error with `__Dynacert` annotations.
- `ClosedLoop.mo` — plant + PD controller with algebraic variables (from cp_reach).
- `Pend.mo` + `PendEnergy.lean` — undamped, unforced pendulum: energy is constant along every
  solution (`lean PendEnergy.lean` after building `Pend.lean` as above).
