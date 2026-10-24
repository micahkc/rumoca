# SPEC_0056: Energy Balance Channel

## Status
PROPOSED

## Summary
A model may declare its stored energy, supplied power, and dissipated power in
`annotation(__rumoca(Energy(...)))`; expansion before flattening adds an
ordinary-Modelica residual `H(t) − H(0) − ∫(supply − dissipation) dt` that
every simulation output carries.

## Motivation
- A wrong sign in one connection or constitutive equation usually still
  simulates; the power balance is the cheapest oracle that notices.
- Solver energy drift (SPEC_0055 benchmark) needs a per-model channel, not a
  hand-written formula per experiment.
- Expanding to ordinary Modelica keeps the channel portable: another tool
  simulates the same residual from `--emit-standard-modelica`.

## Specification

### 1. Surface

```modelica
model LCLadder
  ...
  annotation(__rumoca(Energy(stored = H, supply = P_in, dissipation = P_R)));
end LCLadder;
```

| Rule | Owner/Where | Brief Justification |
|---|---|---|
| EN-S1: `Energy(...)` is read inside the existing `__rumoca(...)` vendor annotation, the place `Solver(FixedStep = ...)` already lives | `rumoca-compile/src/experiment.rs` reader convention | One vendor namespace (MLS 18.1) |
| EN-S2: `stored` is required; `supply` and `dissipation` default to `0` | expansion | A lossless isolated model declares only `stored` |
| EN-S3: each argument is a scalar Real expression in the annotated class's scope | expansion | It is copied into equations of that class |
| EN-S4: only a `model` or `block` class's own annotation is read, never a base class's; a wrapper `extends` the library model and annotates itself | expansion | Annotating MSL examples needs no MSL edit |
| EN-S5: recognition is after parsing, never in the grammar; a file without `Energy` parses and expands bit-identically | `rumoca-phase-parse` untouched | Same contract as JAC-S4 |

### 2. Expansion

The annotated class gains, before its `end`:

```modelica
  Real energy_ledger "H(0) + integral of (supply - dissipation)";
  Real energy_residual "H(t) - H(0) - integral of (supply - dissipation)";
initial equation
  energy_ledger = <stored>;
equation
  der(energy_ledger) = <supply> - <dissipation>;
  energy_residual = <stored> - energy_ledger;
```

| Rule | Owner/Where | Brief Justification |
|---|---|---|
| EN-E1: expansion runs on document text before resolution, after SPEC_0051's, through the same `may_expand`/`expand_source` pair the `expanded_document_source` hook calls | `rumoca-phase-autodiff/src/energy.rs`, `lib.rs::expand_source` | One expansion pipeline; spans stay offsets into the carried text |
| EN-E1a: argument values are copied as source text, parenthesized; the generated elements are inserted before the class's `annotation` keyword under `public`, because an annotation ends a composition | `energy.rs::argument_text`, `annotation_keyword` | The equations read what the author wrote, in the class's scope |
| EN-E2: `compile --emit-standard-modelica` writes the expansion | `rumoca/src/standard_modelica.rs` | Portable and compiled programs are one artifact (JAC-E3) |
| EN-E3: the ledger is one quadrature state integrated by the selected solver at its tolerance | expansion | Output-grid quadrature would dominate the residual |
| EN-E4: no DAE IR field, Solve field, or runtime hook is added | — | The DAE stays lean; the channel is two ordinary variables |
| EN-E5: `rumoca sim` prints `max |energy_residual|` and its ratio to the peak `|energy_ledger|` when the variable exists; the HTML report plots it like any variable | `rumoca/src/cli.rs::report_energy_balance` | Visible without a separate tool; the peak, since a driven circuit may start empty |

**Why a ledger state, not `H0` and an integral:** one state whose initial
value is `H(0)` carries both terms, and the residual is a single subtraction.

### 3. Refusal set

Each refuses with `energy refusal [<id>] at <file>:<line>:<column>: …`,
reported where the file's parse diagnostics go (as JAC-E6). The rules are
variants of `rumoca-phase-autodiff`'s `Rule`; `Rule::surface` picks the prefix.

| Id | Refuses |
|---|---|
| EN-R1 | `Energy` without `stored`, an unknown argument name, or a positional argument |
| EN-R2 | `Energy` on a class that is not a `model` or `block` |
| EN-R3 | more than one `Energy` in one class annotation |
| EN-R4 | a declared name `energy_ledger` or `energy_residual` in the annotated class |

### 4. Gates

| Gate | Where |
|---|---|
| Generated text, nested classes, an untouched plain source, and every refusal-set row | `rumoca-phase-autodiff/src/tests/energy.rs` |
| `--emit-standard-modelica` writes the expansion | `rumoca/tests/suite_core/energy_balance_channel.rs` |
| A lossless ladder and a damped, driven oscillator keep the relative residual below 1e-5 under BDF at `rtol = 1e-8` (the residual includes the solver's own energy error, about 2e-6 here); the same ladder with one KCL sign flipped exceeds 1e-2 | same |
| The benchmark models and three MSL `Electrical.Analog.Examples` wrappers (none is lossless, so each states supply and dissipation) under DP5, BDF, and implicit midpoint | `examples/benchmarks/energy/run_energy_balance.py`, recorded in its results note |

## Rationale

**Why an annotation, not a declaration form.** An annotation needs no grammar
change and other tools ignore it (MLS 18). A declaration (`Energy E(stored = H)`)
needs a class restriction and a resolution rule, as SPEC_0051 argued for its
call form.

**Why expansion, not a runtime post-process.** Integrating supply and
dissipation from output samples makes the residual measure the output grid.
As a state, it measures the model and the solver. Under SPEC_0055's implicit
midpoint and a quadratic `H` with linear dissipation, the discrete balance is
exact, so the residual stays at Newton tolerance.

## References
- MLS 3.7 §18.1 (vendor annotations)
- SPEC_0051 (expansion before flattening, refusal discipline)
- SPEC_0055 (implicit midpoint)
