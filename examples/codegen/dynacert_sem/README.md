# `dynacert-sem` (custom target, readiness 0)

The model as a DynaCert deep embedding: `def model : Dynacert.Sem.ODE n m k` over the
expression tree `Dynacert.Sem.Expr` (DynaCert 2.0, `lean/Dynacert/Sem/Expr.lean`), together
with the shallow `lean-dae` model and an agreement lemma connecting the two.

Written files: `Rumoca/Prelude.lean`, `<Model>.lean` (the `lean-dae` model; the templates are
symlinks to `../lean_dae`), `Rumoca/Fn/…` (functions), and `<Model>/Sem.lean`:

| Definition | Meaning |
|---|---|
| `stateNames`, `inputNames`, `paramNames` | Modelica names in index order: `Expr.state i`, `Expr.input j`, `Expr.param l` (declaration order of Real scalars) |
| `paramValues : Fin k → ℚ` | each parameter's binding (or start value, MLS §4.4.4), evaluated exactly in ℚ by Lean (decimal literals are exact) |
| `bind_<name>`, `paramBindings` | for a parameter whose binding mentions other parameters (`dxy = 0.12/m`), the binding over the parameters |
| `par_<name>`, `derivedParamNames` | a parameter whose value is not rational (`sqrt(2)`): substituted, no index |
| `alg_<name>`, `algNames` | an algebraic variable, substituted, in dependency order (later definitions refer to earlier ones by name) |
| `model` | `ẋ = f(p, x, w)` from the equations `der(x) = e` |
| `start`, `fixed` | start values (over the parameters) and `fixed` flags of the states |
| `toParams`, `toInputs`, `toStates`, `toAlgebraics` | deep vectors → shallow `lean-dae` structures |
| `agrees` | `∀ t p x w, <Model>.Equations t (toParams p) (toInputs w) (toStates x) (toStates (model.rhs p x w)) (toAlgebraics p x w)` |
| `paramValues_bound`, `start_initial` | `Params.Bound (toParams paramValues)` and `Initial (toParams p) (toStates start)` |

The three theorems are proved by a fixed script (`simp only [defs, Expr.eval, …]`, then per
conjunct `with_reducible rfl`, `push_cast; ring` or `norm_num`).

Non-Real parameters (Integer, Boolean, String, enumeration) get no index: they are fixed at
their bindings, an `if` whose conditions depend only on them is decided, and an Integer or
enumeration parameter inside a Real expression is its value.

Fails closed (`unsupported-feature:dynacert-sem-*`) on: equations other than `der(x) = e`
and `y = e` (`implicit-equation`); an algebraic loop or a needed definition outside the grammar
(`if` on states, `abs`, `min`/`max`, function calls, `time`, non-integer powers other than
`^0.5`) (`expression`, `algebraic-loop`); arrays (`array`). An algebraic variable that no
state derivative needs and that is not expressible is omitted with a comment, and then no
`agrees` is emitted.

Check (inside a Lean project that has `Dynacert.Sem`, e.g. DynaCert 2.0's `lean/`):

```sh
rumoca compile Model.mo --model Model --target examples/codegen/dynacert_sem --output out
cd out && lean Model.lean -o Model.olean && LEAN_PATH=$LEAN_PATH:. lean Model/Sem.lean
```
