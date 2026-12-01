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

Functions: each Modelica function the model calls becomes one `noncomputable def`, named by
its full Modelica path (`LieGroups.SO3.Quat.log_map`), in its own module
`Rumoca/Fn/<path>.lean` (`Rumoca.Fn.LieGroups.SO3.Quat.log_map`). The module depends only on
the function, so every model that calls the function gets the same text, and a lemma about it
is proved once. Call sites in `Equations` stay calls (`LieGroups.SO3.Quat.to_DCM x.q`). A body
is the `let` chain of its assignments in source order. A value that is assigned again gets a
subscript (`R`, `R₁`, `R₂`, …). `if` statements become conditional expressions. Element-wise
output assignment `v[k] := e` is `Rumoca.upd1 v k e` (`upd2` for matrices). A `for` loop is a
`List.foldl` over `List.finRange n` (or `List.range'`), carrying the assigned value. Functions
with several outputs, external functions, and loops that carry more than one value fail closed.
These modules are written by a per-function `[[files]]` entry (`each = "function"`, see
`target.toml`).

Arrays: `Fin n → ℝ`, `Matrix (Fin m) (Fin n) ℝ`; Modelica `v[k]` → `v (k-1)`; `for i in 1:n` → `∀ i : Fin n`.
A slice `v[a:s:b]` with literal bounds is `Rumoca.slice v (a-1) s k` (`k` elements; also on the
left of an equation). `fill(c, n)` is `fun _ : Fin n => c`. `v.^n` is `fun ι => v ι ^ n`.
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
# then each Rumoca/Fn/**.lean module, callees first, the same way
LEAN_PATH=$LP:olean lean Model.lean -o olean/Model.olean
```

Parameters may be Integer, Boolean, String or enumeration: they are `ℤ`, `Bool`, `String`
and `ℕ` (the 1-based ordinal of the literal) fields of `Params`. Integer and enumeration
parameters are read as reals where an equation or binding uses them (`(p.n : ℝ)`), and a
Boolean binding is stated as `(p.b = true ↔ …)`.

Fails closed (render-time `unsupported-feature:lean-dae-*`) on: events/when,
discrete/Integer/Boolean variables (other than parameters), initial equations, slices with non-literal bounds or on
matrices, array-valued builtins other than transpose/cross/skew/sum/zeros/identity/fill, matrix
concatenation `[a, b; c, d]` (write `{{a, b}, {c, d}}`), and the function forms listed above.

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
