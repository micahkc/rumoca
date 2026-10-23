# Custom Targets

When the built-in targets do not fit, write your own. There are two levels:

## Raw Jinja Templates

For one-off generation, pass a `.jinja` file directly. `--phase` chooses
which IR the template receives (default `dae`):

```bash
rumoca compile Model.mo --target my_template.jinja --phase flat -o out.txt
```

The template gets the canonical stage projection as its context. The
repository example `examples/codegen/custom_checked_variables.jinja` shows
this workflow.

To learn the available fields, dump the matching IR as JSON first:

```bash
rumoca compile Model.mo --emit flat-json | head -50
```

## Target Directories (`target.toml`)

For anything reusable, create a directory containing a `target.toml`
manifest and the templates it references, then pass the directory:

```bash
rumoca compile Model.mo --target path/to/my_target -o out/
```

The manifest declares which IR stage the target consumes and which
templates render which output files. The target — not individual templates —
owns the IR choice, so a bundle stays consistent.

The repository ships a complete worked example:
`examples/codegen/checked_dae_report/target.toml` renders a readable report
from the canonical checked DAE projection.

The repository also ships three symbolic DAE/Solve targets used for formal
verification work (see each directory's `README.md`):

- `examples/codegen/lean_dae/` — Lean 4 + Mathlib specification of the checked
  DAE (`Equations`, `IsSolution`, `IsSolutionOn`, bindings, initial values).
- `examples/codegen/sympy_dae/` — SymPy module with the same equations, in the
  same order, with exact `Rational` literals.
- `examples/codegen/lean_ode/` — executable Lean 4 export of the Solve IR
  right-hand side.

## Vendor Annotations

Annotation entries whose name starts with `__` (MLS §18.1 vendor annotations,
e.g. `__MyTool(...)`) are preserved for DAE templates as plain JSON-shaped
data (SPEC_0022 ANN-018):

- `variable.attributes.vendor_annotations` — the entries written on the
  variable's declaring component;
- `model_annotations` (also `dae.model_annotations`) — the entries written on
  the compiled model class. Solve-IR targets that expose `dae` read
  `dae.model_annotations`.

```modelica
Real x annotation(__V(a = 1, b(c = "x", d = {1, 2}), flag, e = true, ref = {px, py}));
```

becomes

```json
{"__V": {"a": 1, "b": {"c": "x", "d": [1, 2]}, "flag": true, "e": true, "ref": ["px", "py"]}}
```

A class modification becomes an object; literals become numbers (integers
stay integers), strings, and booleans; `{...}` becomes a list; a component
reference becomes its dotted name; a negated number stays a number; a bare
name (or an empty modification `name()`) becomes `true`; any other expression
becomes its Modelica source text. A component inherited through `extends`
carries the annotations of its declaration. Annotations on a record or model
component are not copied to its fields. The compiler assigns these entries no
meaning.

## Physical Attributes and Connection Provenance

`variable.attributes.physical` carries declaration facts that a physical
analysis (energy, passivity, unit checks) needs and that the DAE equations
alone do not show:

- `flow`, `stream` — the connector prefixes (MLS §9.3);
- `quantity`, `display_unit` — the predefined-type attributes (MLS §4.9.1);
- `type_name` — the declared type, e.g. `Modelica.Units.SI.Force`, or `Real`.

Equations that connections generate carry the origin
`{"generated": "connection_equation"}` (potential equalities) or
`{"generated": "flow_balance_equation"}` (flow sums) in their `provenance`.
Their span lies in the `connect(...)` that produced them (at its first
endpoint), including for members of a connector-level `connect(a, b)`, so the
equations of one `connect` share a span. Pair a flow balance with its potentials through the members'
`component_reference` (the same connector instance) and `physical.flow`.

## Design Rule: Language Knowledge Lives in Targets

Rumoca's compiler phases are deliberately target-agnostic: no Rust code
special-cases C, CUDA, Python, or MLIR. Everything language-specific belongs
in `target.toml` metadata and templates. If a custom target needs
information the IR does not expose, that is a compiler feature request — not
something to hack around in a template.
