use std::fs;
use std::path::{Path, PathBuf};

use rumoca::Compiler;
use tempfile::tempdir;

fn write_text(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directory");
    }
    fs::write(path, content).expect("write file");
}

fn examples_template_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/codegen")
}

fn checked_report_target_root() -> PathBuf {
    examples_template_root().join("checked_dae_report")
}

fn render_checked_report(dae: &rumoca_compile::compile::Dae, model_name: &str) -> String {
    let target = rumoca_compile::codegen::targets::TargetBundle::load(
        checked_report_target_root()
            .to_str()
            .expect("checked report target path should be utf8"),
    )
    .expect("load checked report target");
    let manifest = target
        .parse_manifest()
        .expect("parse checked report target");
    let rendered = rumoca_compile::codegen::targets::render_dae_target_files(
        &target, &manifest, dae, model_name,
    )
    .expect("render checked report target");
    assert_eq!(rendered.len(), 1, "report target has one output owner");
    rendered
        .into_iter()
        .next()
        .expect("one report output exists")
        .content
}

fn setup_mock_source_roots(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let main_root = root.join("MainLib");
    let helper_root = root.join("HelperTypes");
    let service_root = root.join("ServiceTypes");

    write_text(
        &main_root.join("package.mo"),
        r#"
package MainLib
  model Example
    parameter Real r = HelperTypes.defaultR + ServiceTypes.bias;
    Real x(start=1);
  equation
    der(x) = -r * x;
  end Example;
end MainLib;
"#,
    );

    write_text(
        &helper_root.join("package.mo"),
        r#"
package HelperTypes
  constant Real defaultR = 10;
end HelperTypes;
"#,
    );

    write_text(
        &service_root.join("package.mo"),
        r#"
package ServiceTypes
  constant Real bias = 1;
end ServiceTypes;
"#,
    );

    (main_root, helper_root, service_root)
}

#[test]
fn all_direct_example_templates_render_in_ci() {
    let source = r#"
model ExampleTemplateSmoke
  Real x(start = 1);
  parameter Real k = 2;
equation
  der(x) = -k * x;
end ExampleTemplateSmoke;
"#;

    let result = Compiler::new()
        .model("ExampleTemplateSmoke")
        .compile_str(source, "ExampleTemplateSmoke.mo")
        .expect("compile example-template smoke model");
    let mut template_names = Vec::new();
    for entry in fs::read_dir(examples_template_root()).expect("read examples template root") {
        let path = entry.expect("read examples template entry").path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("jinja") {
            continue;
        }
        let name = path
            .file_name()
            .expect("example template should have a file name")
            .to_string_lossy()
            .to_string();
        let rendered = result
            .render_template(path.to_string_lossy().as_ref())
            .unwrap_or_else(|err| panic!("render example template {name}: {err}"));
        assert!(
            !rendered.trim().is_empty(),
            "example template {name} rendered empty output"
        );
        assert!(
            !rendered.contains("{{") && !rendered.contains("{%"),
            "example template {name} leaked a Jinja placeholder"
        );
        template_names.push(name);
    }
    template_names.sort();
    assert_eq!(template_names, vec!["custom_checked_variables.jinja"]);
}

#[test]
fn checked_dae_report_uses_canonical_variables_and_systems() {
    let source = r#"
model SympyDecay
  Real x(start = 1);
  parameter Real k = 0.5;
equation
  der(x) = -k * x;
end SympyDecay;
"#;
    let result = Compiler::new()
        .model("SympyDecay")
        .compile_str(source, "SympyDecay.mo")
        .expect("compile checked report regression model");
    let report = render_checked_report(&result.dae, "SympyDecay");

    // The first literal is pinned to `dae_backend::TEMPLATE_SCHEMA_VERSION`:
    // the report template renders `dae.schema.version`, so every change to the
    // projected template shape bumps that constant and this literal with it.
    for expected in [
        "checked-dae-report 7",
        "model SympyDecay",
        "parameter k real",
        "state x real",
        "continuous_owners 1",
    ] {
        assert!(
            report.contains(expected),
            "checked report should contain {expected:?}, got:\n{report}"
        );
    }
}

#[test]
fn checked_dae_report_preserves_event_owners() {
    let source = r#"
model ReportEvent
  Real x(start = 0);
  discrete Integer selected(start = 0);
equation
  der(x) = 1;
  when x >= 0.5 then
    selected = 1;
  end when;
end ReportEvent;
"#;
    let result = Compiler::new()
        .model("ReportEvent")
        .compile_str(source, "ReportEvent.mo")
        .expect("compile checked event model");
    let report = render_checked_report(&result.dae, "ReportEvent");

    assert!(
        report.contains("b1c_owners 1"),
        "checked report must consume the atomic B.1c owner, got:\n{report}"
    );
    assert!(
        report.contains("conditions "),
        "checked report must consume the condition system, got:\n{report}"
    );
}

#[test]
fn compile_fails_when_transitive_root_source_roots_are_not_loaded() {
    let temp = tempdir().expect("tempdir");
    let (main_root, _helper_root, _service_root) = setup_mock_source_roots(temp.path());
    let source = r#"
model Wrapper
  extends MainLib.Example;
end Wrapper;
"#;

    let result = Compiler::new()
        .model("Wrapper")
        .source_root(main_root.to_string_lossy().as_ref())
        .compile_str(source, "Wrapper.mo");

    assert!(result.is_err(), "missing transitive roots must fail");
    let error = format!("{:?}", result.expect_err("error expected"));
    assert!(
        error.contains("HelperTypes") || error.contains("ServiceTypes"),
        "error should name an unresolved transitive root, got: {error}"
    );
}

#[test]
fn checked_dae_report_renders_with_all_source_roots_loaded() {
    let temp = tempdir().expect("tempdir");
    let (main_root, helper_root, service_root) = setup_mock_source_roots(temp.path());
    let source = r#"
model Wrapper
  import HelperTypes;
  import ServiceTypes;
  extends MainLib.Example;
end Wrapper;
"#;

    let result = Compiler::new()
        .model("Wrapper")
        .source_root(main_root.to_string_lossy().as_ref())
        .source_root(helper_root.to_string_lossy().as_ref())
        .source_root(service_root.to_string_lossy().as_ref())
        .compile_str(source, "Wrapper.mo")
        .expect("compile wrapper model");
    let report = render_checked_report(&result.dae, "Wrapper");

    assert!(report.contains("model Wrapper"));
    assert!(report.contains("parameter r real"));
    assert!(report.contains("state x real"));
}

#[test]
fn checked_dae_report_preserves_msl_resistor_units() {
    let source = r#"
package Modelica
  package Units
    package SI
      type Resistance = Real(final quantity = "ElectricResistance", final unit = "Ohm", final displayUnit = "Ohm");
      type Voltage = Real(final unit = "V");
      type Current = Real(final unit = "A");
    end SI;
  end Units;

  package Electrical
    package Analog
      package Basic
        model Resistor
          parameter Modelica.Units.SI.Resistance R = 1;
          Modelica.Units.SI.Voltage v;
          Modelica.Units.SI.Current i;
        equation
          v = R * i;
        end Resistor;
      end Basic;
    end Analog;
  end Electrical;
end Modelica;

model MslResistorExample
  extends Modelica.Electrical.Analog.Basic.Resistor;
equation
  i = 1;
end MslResistorExample;
"#;

    let result = Compiler::new()
        .model("MslResistorExample")
        .compile_str(source, "MslResistorExample.mo")
        .expect("compile MSL resistor wrapper");
    let report = render_checked_report(&result.dae, "MslResistorExample");

    assert!(
        report.contains("parameter R real unit=Ohm"),
        "checked report should preserve the resistor unit, got:\n{report}"
    );
}

fn render_example_target(
    dae: &rumoca_compile::compile::Dae,
    target_dir: &str,
    model_name: &str,
) -> Vec<(String, String)> {
    let root = examples_template_root().join(target_dir);
    let target = rumoca_compile::codegen::targets::TargetBundle::load(
        root.to_str().expect("example target path should be utf8"),
    )
    .unwrap_or_else(|err| panic!("load {target_dir}: {err}"));
    let manifest = target
        .parse_manifest()
        .unwrap_or_else(|err| panic!("parse {target_dir}: {err}"));
    rumoca_compile::codegen::targets::render_dae_target_files(&target, &manifest, dae, model_name)
        .unwrap_or_else(|err| panic!("render {target_dir}: {err:#}"))
        .into_iter()
        .map(|file| (file.path, file.content))
        .collect()
}

fn compile_example_model(file: &str, model_name: &str) -> rumoca::CompilationResult {
    let path = examples_template_root().join(file);
    let source = fs::read_to_string(&path).expect("read example model");
    Compiler::new()
        .model(model_name)
        .compile_str(&source, &format!("{model_name}.mo"))
        .unwrap_or_else(|err| panic!("compile {model_name}: {err}"))
}

fn rendered_file<'a>(files: &'a [(String, String)], path: &str) -> &'a str {
    files
        .iter()
        .find(|(file, _)| file == path)
        .map(|(_, content)| content.as_str())
        .unwrap_or_else(|| panic!("missing rendered file {path}"))
}

/// SPEC_0022 ANN-018: vendor annotations reach DAE templates as JSON-shaped
/// data, per variable and per model.
#[test]
fn vendor_annotations_reach_the_dae_template_context() {
    let result = compile_example_model("lean_dae/examples/MSDError.mo", "MSDError");
    let rendered = result
        .render_template_str(
            "{{ model_annotations }}|{{ dae.model_annotations }}\
             {% for v in dae.variables %}|{{ v.name }}={{ v.attributes.vendor_annotations }}{% endfor %}",
        )
        .expect("render vendor annotation template");
    assert_eq!(
        rendered,
        r#"{"__Dynacert": {"method": "lti"}}|{"__Dynacert": {"method": "lti"}}|m={}|c={}|k={}|kp={}|kd={}|d={"__Dynacert": {"disturbance": {"bound": 1.0}}}|e={"__Dynacert": {"certify": true}}|ev={"__Dynacert": {"certify": true}}"#
    );
}

#[test]
fn lean_dae_example_target_renders_the_dynacert_interface() {
    let result = compile_example_model("lean_dae/examples/MSDError.mo", "MSDError");
    let files = render_example_target(&result.dae, "lean_dae", "MSDError");
    assert!(
        rendered_file(&files, "lakefile.toml")
            .contains("rev = \"5e932f97dd25535344f80f9dd8da3aab83df0fe6\"")
    );
    assert_eq!(
        rendered_file(&files, "lean-toolchain").trim(),
        "leanprover/lean4:v4.29.1"
    );
    let model = rendered_file(&files, "MSDError.lean");
    for expected in [
        "def stateNames : List String := [\"e\", \"ev\"]",
        "def inputNames : List String := [\"d\"]",
        "def paramNames : List String := [\"m\", \"c\", \"k\", \"kp\", \"kd\"]",
        "def algebraicNames : List String := []",
        "  ∧ dx.ev = (u.d - p.c * x.ev - p.k * x.e - p.kp * x.e - p.kd * x.ev) / p.m",
        "def IsSolutionOn (p : Params)",
        "      HasDerivWithinAt (fun s => (x s).ev) (dx t).ev (Set.Ici t) t ∧",
        "theorem IsSolution.isSolutionOn",
    ] {
        assert!(
            model.contains(expected),
            "missing {expected:?} in:\n{model}"
        );
    }
}

/// A bare decimal on the scalar side of `•` elaborates as `Float` in Lean, so
/// the scalar must carry an `ℝ` ascription.
#[test]
fn lean_dae_scalar_smul_operand_is_ascribed_real() {
    let source = r#"
model SmulLit
  parameter Real k = 2;
  Real x[3](each start = 1);
  Real eR[3];
equation
  eR = 0.5*{x[1], x[2], x[3]};
  der(x) = -eR + x/2.0 - x/k + (-0.25)*x;
end SmulLit;
"#;
    let result = Compiler::new()
        .model("SmulLit")
        .compile_str(source, "SmulLit.mo")
        .unwrap_or_else(|err| panic!("compile SmulLit: {err}"));
    let files = render_example_target(&result.dae, "lean_dae", "SmulLit");
    let model = rendered_file(&files, "SmulLit.lean");
    for expected in [
        "y.eR = (0.5 : ℝ) • ![x.x 0, x.x 1, x.x 2]",
        "(2.0 : ℝ)⁻¹ • x.x",
        "(p.k : ℝ)⁻¹ • x.x",
        "(-0.25 : ℝ) • x.x",
    ] {
        assert!(
            model.contains(expected),
            "missing {expected:?} in:\n{model}"
        );
    }
}

/// Functions, slices, `fill` and `.^` for the symbolic DAE targets: one shared
/// Lean module per function (named by its Modelica path, call sites kept as
/// calls), and Python functions behind a swappable `call` in the SymPy view.
const SYMBOLIC_FEATURES_SOURCE: &str = r#"
package Lib
  function scale
    input Real v[3];
    input Real k;
    output Real w[3];
  algorithm
    w := k*v;
  end scale;
  function blockdiag
    input Real a[3];
    output Real J[6,6];
  protected
    Real eps = 1e-8;
    Real n;
  algorithm
    J := zeros(6, 6);
    n := sqrt(a*a);
    for i in 1:3 loop
      J[i, i] := if n < eps then 1 else a[i]/n;
      J[i + 3, i + 3] := scale(a, 2)[i];
    end for;
  end blockdiag;
end Lib;
model SymFeatures
  input Real d;
  Real x[6](each start = 0, each fixed = true);
  Real J[6,6];
  Real y[2];
  Real e;
equation
  J = Lib.blockdiag(x[4:6]);
  der(x) = -x + fill(d, 6);
  y = x[2:3];
  e = sum(x.^2);
end SymFeatures;
"#;

#[test]
fn lean_dae_example_target_emits_shared_function_modules() {
    let result = Compiler::new()
        .model("SymFeatures")
        .compile_str(SYMBOLIC_FEATURES_SOURCE, "SymFeatures.mo")
        .unwrap_or_else(|err| panic!("compile SymFeatures: {err}"));
    let files = render_example_target(&result.dae, "lean_dae", "SymFeatures");
    let blockdiag = rendered_file(&files, "Rumoca/Fn/Lib/blockdiag.lean");
    for expected in [
        "import Rumoca.Fn.Lib.scale",
        "noncomputable def Lib.blockdiag (a : Fin 3 → ℝ) :\n    Matrix (Fin 6) (Fin 6) ℝ :=",
        "  let eps : ℝ := 0.00000001",
        "(List.finRange 3).foldl (fun (J₁ : Matrix (Fin 6) (Fin 6) ℝ) (i : Fin 3) =>",
        "Rumoca.upd2 J₁ (((i : ℕ) + 1 : ℕ)) (((i : ℕ) + 1 : ℕ)) (if n < eps then 1 else a i / n)",
        "((Lib.scale a 2) i)",
    ] {
        assert!(
            blockdiag.contains(expected),
            "missing {expected:?} in:\n{blockdiag}"
        );
    }
    let scale = rendered_file(&files, "Rumoca/Fn/Lib/scale.lean");
    assert!(scale.contains("noncomputable def Lib.scale (v : Fin 3 → ℝ) (k : ℝ) :"));
    let model = rendered_file(&files, "SymFeatures.lean");
    for expected in [
        "import Rumoca.Fn.Lib.blockdiag",
        "y.J = Lib.blockdiag (Rumoca.slice x.x 3 1 3)",
        "dx.x = -x.x + (fun _ : Fin 6 => u.d)",
        "y.y = Rumoca.slice x.x 1 1 2",
        "y.e = (∑ ι, (fun ι => x.x ι ^ 2) ι)",
    ] {
        assert!(
            model.contains(expected),
            "missing {expected:?} in:\n{model}"
        );
    }
    assert!(
        !files
            .iter()
            .any(|(_, text)| text.contains("{{") || text.contains("{%"))
    );
}

#[test]
fn sympy_dae_example_target_emits_functions_behind_call() {
    let result = Compiler::new()
        .model("SymFeatures")
        .compile_str(SYMBOLIC_FEATURES_SOURCE, "SymFeatures.mo")
        .unwrap_or_else(|err| panic!("compile SymFeatures: {err}"));
    let files = render_example_target(&result.dae, "sympy_dae", "SymFeatures");
    let module = rendered_file(&files, "SymFeatures.py");
    for expected in [
        "    \"Lib.blockdiag\": _fn",
        "    for b_i in range(1, 4, 1):",
        "call(\"Lib.scale\", p_a, Integer(2))",
        "call(\"Lib.blockdiag\", _slice(X[\"x\"], 3, 1, 3))",
        "_fill(U[\"d\"], (6, ))",
        "_epow(X[\"x\"], Integer(2))",
        "def equations(call=_call):",
        "EQUATIONS = equations()",
    ] {
        assert!(
            module.contains(expected),
            "missing {expected:?} in:\n{module}"
        );
    }
}

#[test]
fn sympy_dae_example_target_mirrors_lean_dae_equations() {
    let result = compile_example_model("lean_dae/examples/MSDError.mo", "MSDError");
    let files = render_example_target(&result.dae, "sympy_dae", "MSDError");
    let module = rendered_file(&files, "MSDError.py");
    for expected in [
        "MODEL_ANNOTATIONS = {\"__Dynacert\": {\"method\": \"lti\"}}",
        "\"vendor_annotations\": {\"__Dynacert\": {\"certify\": True}},",
        "\"vendor_annotations\": {\"__Dynacert\": {\"disturbance\": {\"bound\": 1.0}}},",
        "    \"c\": Rational(\"0.2\"),",
        "    Eq(DX[\"e\"], X[\"ev\"], evaluate=False),",
        "STATE_NAMES = [\"e\", \"ev\"]",
    ] {
        assert!(
            module.contains(expected),
            "missing {expected:?} in:\n{module}"
        );
    }
    assert!(!module.contains("{{") && !module.contains("{%"));
}

#[test]
fn symbolic_example_targets_fail_closed_on_events() {
    let source = r#"
model Bouncing
  Real h(start = 1, fixed = true);
  Real v(start = 0, fixed = true);
equation
  der(h) = v;
  der(v) = -9.81;
  when h < 0 then
    reinit(v, -0.8 * pre(v));
  end when;
end Bouncing;
"#;
    let result = Compiler::new()
        .model("Bouncing")
        .compile_str(source, "Bouncing.mo")
        .expect("compile event model");
    for target_dir in ["lean_dae", "sympy_dae", "dynacert_sem"] {
        let root = examples_template_root().join(target_dir);
        let target = rumoca_compile::codegen::targets::TargetBundle::load(
            root.to_str().expect("example target path should be utf8"),
        )
        .expect("load target");
        let manifest = target.parse_manifest().expect("parse target");
        let error = rumoca_compile::codegen::targets::render_dae_target_files(
            &target,
            &manifest,
            &result.dae,
            "Bouncing",
        )
        .expect_err("event model must be rejected");
        assert!(
            format!("{error:#}").contains("unsupported-feature"),
            "{target_dir}: {error:#}"
        );
    }
}

/// Integer, Boolean, String and enumeration parameters are typed fields of
/// `Params` (lean-dae) and symbols (sympy-dae), never a render error.
const NON_REAL_PARAMETERS: &str = r#"
model NonRealParams
  type E = enumeration(A, B, C);
  parameter String id = "x-1";
  parameter String unusedId = "never referenced";
  parameter Integer n = 2;
  parameter Boolean useD = true;
  parameter E e = E.B;
  parameter Real c = if useD then 0.5 else 0;
  parameter Real k = n * 1.5;
  Real x(start = 1, fixed = true);
  Real v(start = 0, fixed = true);
equation
  der(x) = v;
  der(v) = -x - c*v + (if e == E.B then 1 else 0);
end NonRealParams;
"#;

fn compile_source(source: &str, model_name: &str) -> rumoca::CompilationResult {
    Compiler::new()
        .model(model_name)
        .compile_str(source, &format!("{model_name}.mo"))
        .unwrap_or_else(|err| panic!("compile {model_name}: {err}"))
}

#[test]
fn symbolic_example_targets_accept_non_real_parameters() {
    let result = compile_source(NON_REAL_PARAMETERS, "NonRealParams");
    let files = render_example_target(&result.dae, "lean_dae", "NonRealParams");
    let model = rendered_file(&files, "NonRealParams.lean");
    for expected in [
        "  id : String",
        "  unusedId : String",
        "  n : ℤ",
        "  useD : Bool",
        "  e : ℕ",
        "  p.id = \"x-1\"",
        "  ∧ (p.n : ℝ) = 2",
        "  ∧ (p.useD = true ↔ true)",
        "  ∧ (p.e : ℝ) = 2",
        "  ∧ p.c = (if p.useD then 0.5 else 0)",
        "  ∧ p.k = (p.n : ℝ) * 1.5",
        "(if (p.e : ℝ) = 2 then 1 else 0)",
    ] {
        assert!(
            model.contains(expected),
            "missing {expected:?} in:\n{model}"
        );
    }
    let files = render_example_target(&result.dae, "sympy_dae", "NonRealParams");
    let module = rendered_file(&files, "NonRealParams.py");
    for expected in [
        "\"id\": Symbol(\"id\")",
        "\"n\": Symbol(\"n\", integer=True)",
        "\"e\": Symbol(\"e\", integer=True)",
        "\"id\": \"x-1\",",
        "\"scalar\": \"string\",",
        "Eq(P[\"e\"], Integer(2))",
    ] {
        assert!(
            module.contains(expected),
            "missing {expected:?} in:\n{module}"
        );
    }
}

#[test]
fn dynacert_sem_example_target_substitutes_algebraics() {
    let result = compile_example_model("lean_dae/examples/ClosedLoop.mo", "ClosedLoop");
    let files = render_example_target(&result.dae, "dynacert_sem", "ClosedLoop");
    // the shallow model the agreement lemma refers to is rendered alongside
    assert!(rendered_file(&files, "ClosedLoop.lean").contains("def Equations"));
    let sem = rendered_file(&files, "ClosedLoop/Sem.lean");
    for expected in [
        "import Dynacert.Sem.Model",
        "import ClosedLoop",
        "def stateNames : List String := [\"x\", \"v\"]",
        "def inputNames : List String := [\"x_ref\", \"v_ref\", \"u_ff\", \"d\"]",
        "def paramNames : List String := [\"m\", \"c\", \"k\", \"kp\", \"kd\"]",
        "def algNames : List String := [\"e\", \"ev\", \"F\"]",
        "def paramValues : Fin 5 → ℚ := ![(1.0 : ℚ), (0.2 : ℚ), (1.0 : ℚ), (2.0 : ℚ), (0.8 : ℚ)]",
        "def alg_e : Expr :=\n  (.sub (.state 0) (.input 0))",
        "def alg_F : Expr :=\n  (.sub (.sub (.input 2) (.mul (.param 3) alg_e)) (.mul (.param 4) alg_ev))",
        "def model : ODE 2 4 5 where",
        "  f := ![(.state 1), (.div (.sub (.sub (.add alg_F (.input 3)) (.mul (.param 1) (.state 1))) (.mul (.param 2) (.state 0))) (.param 0))]",
        "theorem agrees (t : ℝ)",
        "theorem paramValues_bound",
    ] {
        assert!(sem.contains(expected), "missing {expected:?} in:\n{sem}");
    }
}

#[test]
fn dynacert_sem_numbers_parameters_with_exact_values_and_bindings() {
    let source = r#"
model Derived
  parameter Boolean useD = true;
  parameter Integer n = 2;
  parameter Real m = 2.0;
  parameter Real dxy = 0.12/m;
  parameter Real c = if useD then 0.5 else 0;
  parameter Real r = sqrt(2);
  Real x(start = 1, fixed = true);
equation
  der(x) = -(dxy + c + n + r)*x;
end Derived;
"#;
    let result = compile_source(source, "Derived");
    let files = render_example_target(&result.dae, "dynacert_sem", "Derived");
    let sem = rendered_file(&files, "Derived/Sem.lean");
    for expected in [
        "def paramNames : List String := [\"m\", \"dxy\", \"c\"]",
        "def paramValues : Fin 3 → ℚ := ![(2.0 : ℚ), ((0.12 : ℚ) / (2.0 : ℚ)), (0.5 : ℚ)]",
        "def bind_dxy : Expr :=\n  (.div (.const 0.12) (.param 0))",
        "def paramBindings : List (ℕ × Expr) := [(1, bind_dxy)]",
        "def derivedParamNames : List String := [\"r\"]",
        "def par_r : Expr :=\n  (.sqrt (.const 2))",
        "(.const 2)",
        "useD := true",
        "n := 2",
    ] {
        assert!(sem.contains(expected), "missing {expected:?} in:\n{sem}");
    }
}

fn dynacert_sem_error(source: &str, model_name: &str) -> String {
    let result = compile_source(source, model_name);
    let root = examples_template_root().join("dynacert_sem");
    let target = rumoca_compile::codegen::targets::TargetBundle::load(
        root.to_str().expect("example target path should be utf8"),
    )
    .expect("load target");
    let manifest = target.parse_manifest().expect("parse target");
    let error = rumoca_compile::codegen::targets::render_dae_target_files(
        &target,
        &manifest,
        &result.dae,
        model_name,
    )
    .expect_err("model must be rejected");
    format!("{error:#}")
}

#[test]
fn dynacert_sem_rejects_what_the_expr_grammar_cannot_state() {
    let implicit = dynacert_sem_error(
        r#"
model Implicit
  Real x(start = 1, fixed = true);
  Real y;
equation
  der(x) = -y;
  x = y*y*y + y;
end Implicit;
"#,
        "Implicit",
    );
    assert!(
        implicit.contains("dynacert-sem-implicit-equation"),
        "{implicit}"
    );
    let switching = dynacert_sem_error(
        r#"
model Switching
  Real x(start = 1, fixed = true);
  Real y;
equation
  y = if x > 0 then -x else x;
  der(x) = y;
end Switching;
"#,
        "Switching",
    );
    assert!(
        switching.contains("dynacert-sem-expression") && switching.contains("`y`"),
        "{switching}"
    );
    let timed = dynacert_sem_error(
        r#"
model Timed
  Real x(start = 1, fixed = true);
equation
  der(x) = -x + sin(time);
end Timed;
"#,
        "Timed",
    );
    assert!(timed.contains("time"), "{timed}");
}

#[test]
fn dynacert_sem_omits_unused_inexpressible_algebraics() {
    let source = r#"
model Unused
  Real x(start = 1, fixed = true);
  Real a "unused by der";
  Real b;
equation
  b = 2*x;
  a = abs(x);
  der(x) = -b;
end Unused;
"#;
    let result = compile_source(source, "Unused");
    let files = render_example_target(&result.dae, "dynacert_sem", "Unused");
    let sem = rendered_file(&files, "Unused/Sem.lean");
    assert!(sem.contains("def alg_b : Expr"), "{sem}");
    assert!(
        sem.contains("-- `a` is not substituted: builtin abs"),
        "{sem}"
    );
    assert!(sem.contains("No agreement lemma"), "{sem}");
}
