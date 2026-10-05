# `sympy-dae` (custom target, readiness 0)

SymPy view of a Modelica model from the checked **DAE IR**, rendered equation-for-equation
with [`lean_dae`](../lean_dae/README.md) and with the same fail-closed feature set
(`unsupported-feature:sympy-dae-*`). Output: one module `<Model>.py`.

| Name | Meaning |
|---|---|
| `MODEL_NAME` | Modelica model name |
| `MODEL_ANNOTATIONS` | vendor annotations of the model class (`{"__Dynacert": {...}}`) |
| `P`, `U`, `X`, `DX`, `Y` | Modelica name → SymPy symbol (parameters/constants, inputs, states, state derivatives `der_<name>`, algebraics/outputs); `t` is time |
| `SYMBOLS` | `P`, `U`, `X`, `Y` merged |
| `PARAM_NAMES`, `INPUT_NAMES`, `STATE_NAMES`, `ALGEBRAIC_NAMES` | Modelica names in declaration order (same as Lean `paramNames` …) |
| `PARAM_BINDINGS` | Lean `Params.Bound`: name → SymPy expression |
| `INITIAL` | Lean `Initial`: state name → `fixed = true` start expression |
| `EQUATIONS` | Lean `Equations`: entry `k` is conjunct `k`; a residual is `Eq(lhs, rhs)` (residual `a - b` → `Eq(a, b)`, otherwise `Eq(e, 0)`); a structured family is a list of `Eq`, one per binder value (row-major) |
| `PARAMETERS`, `INPUTS`, `STATES`, `ALGEBRAICS` | per-variable records: `name`, `role`, `shape`, `symbol`, `binding` (SymPy, parameters only, as in Lean), `binding_values` (floats), `start` (SymPy, fixed states only, as in Lean), `start_values` (floats), `fixed`, `unit`, `description`, `vendor_annotations` |

Conventions:

- Arrays are column `Matrix`es (rank 1) or `Matrix` (rank 2) of real symbols named
  `x[1]`, `A[1,2]` (Modelica 1-based names; Python indexing is 0-based).
- Real literals are exact: `0.2` → `Rational("0.2")`, from the same decimal text Lean reads
  with `OfScientific`; integer literals are `Integer`.
- `if` → `Piecewise`, `min`/`max` → `Min`/`Max`, `abs` → `Abs`, `log10(x)` → `log(x, 10)`,
  `atan2(y, x)` → `atan2(y, x)` (SymPy gives `nan` at the origin where Lean's `Complex.arg`
  gives `0`), `noEvent`/`smooth`/`homotopy` erased as in Lean.

```sh
rumoca compile Model.mo --model Model --target examples/codegen/sympy_dae --output out
cd out && python3 -c 'import Model; print(Model.EQUATIONS)'
```
